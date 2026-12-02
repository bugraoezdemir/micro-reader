"""Zeiss ZVI (backends/zvi.py on the Rust module zvi): files written here (channels, z, time,
tiles, 8 and 16 bit, a missing plane) read back exactly; the refusals; OpenSlide's Zeiss
samples, when present: sizes and metadata, a z stack's neighbouring planes, a mosaic's
neighbouring tiles agreeing where they overlap at their stage offset."""
from __future__ import annotations

import os
import struct
import sys

import numpy as np
import pytest

import micro_reader                                                # noqa: E402
from micro_reader import UnsupportedFormatError                    # noqa: E402
from micro_reader.backends import zvi as zvi_backend               # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from _cfb_writer import write_cfb                                  # noqa: E402

pytestmark = pytest.mark.skipif(not zvi_backend._CORE, reason="micro-reader-core without ZviModel")


def i4(v):
    return struct.pack("<Hi", 3, v)


def r8(v):
    return struct.pack("<Hd", 5, v)


def bstr(s):
    raw = (s + "\0").encode("utf-16-le")
    return struct.pack("<HI", 8, len(raw)) + raw


EMPTY = struct.pack("<H", 0)


def contents(w, h, fmt, count, bits):
    return i4(0x30001003) + i4(0) + EMPTY + EMPTY + i4(w) + i4(h) + i4(0) + i4(fmt) + i4(count) + i4(bits)


def tags(pairs):
    body = b"".join(value + i4(tag) + i4(0) for tag, value in pairs)
    return i4(0x20001000) + i4(len(pairs)) + body


def write_zvi(path, planes, fmt=4, bits=12, scaling=(0.5, 0.5, 2.0), unit=76, extra_tags=None, depth=1,
              colours=(0xFF0000, 0x00FF00)):
    """`planes`: {(tile, t, c, z): (h, w) array}."""
    first = next(iter(planes.values()))
    h, w = first.shape
    bpp = first.dtype.itemsize
    streams = {"Image/Contents": contents(w, h, fmt, len(planes), bits)}
    for n, ((tile, t, c, z), a) in enumerate(planes.items()):
        streams[f"Image/Item({n})/Contents"] = (contents(w, h, fmt, 1, bits) + b"\x00" * 30
                                                + struct.pack("<6I", w, h, depth, bpp, fmt, bits)
                                                + a.astype(a.dtype.newbyteorder("<")).tobytes())
        pairs = [(2819, i4(z)), (2820, i4(c)), (2821, i4(t)), (2822, i4(tile)), (2817, i4(tile)), (2818, i4(0)),
                 (1284, bstr(f"ch{c}")), (1282, i4(colours[c % 2])), (16777488, i4(400 + c)), (16777489, i4(500 + c)),
                 (2073, r8(100.0 * tile)), (2074, r8(-5.0)), (2564, r8(10.0 * (c + 1)))]
        pairs += (extra_tags or {}).get(n, [])
        streams[f"Image/Item({n})/Tags/Contents"] = tags(pairs)
    sc = i4(0x20001002) + bstr("Scaling1") + i4(0)
    for f in scaling:
        sc += r8(f) + i4(unit) + EMPTY + r8(0.0) + r8(0.0)
    streams["Image/Scaling/Contents"] = sc
    write_cfb(path, streams)


@pytest.mark.parametrize("dtype,fmt", [(np.uint16, 4), (np.uint8, 3)])
def test_channels_planes_and_time_read_back(tmp_path, dtype, fmt):
    rng = np.random.default_rng(1)
    data = rng.integers(0, 250, (2, 2, 3, 9, 11)).astype(dtype)          # t, c, z, y, x
    planes = {(0, t, c, z): data[t, c, z] for t in range(2) for c in range(2) for z in range(3)}
    p = str(tmp_path / "a.zvi")
    write_zvi(p, planes, fmt=fmt)
    with micro_reader.open(p) as f:
        im = f.images[0]
        assert (f.backend, f.format, len(f.images), im.index, im.shape, im.dtype) == (
            "zvi", "zeiss-zvi", 1, {"series": 0}, data.shape, np.dtype(dtype))
        np.testing.assert_array_equal(im.read(), data)
        np.testing.assert_array_equal(np.asarray(im[1, 0:2, 1:3, 2:7, 3:9]), data[1, 0:2, 1:3, 2:7, 3:9])
        md = im.metadata
        assert {k: (v.value, v.unit) for k, v in md.pixel_sizes.items()} == {
            "x": (0.5, "micrometer"), "y": (0.5, "micrometer"), "z": (2.0, "micrometer")}
        assert [(c.name, c.color, c.excitation_wavelength.value, c.emission_wavelength.value) for c in md.channels] == [
            ("ch0", "#0000FF", 400, 500), ("ch1", "#00FF00", 401, 501)]
        assert im._extra["exposure_ms"] == [10.0, 20.0]


def test_tiles_and_a_missing_plane(tmp_path):
    a = np.arange(6 * 7, dtype=np.uint16).reshape(6, 7)
    planes = {(0, 0, 0, 0): a, (0, 0, 1, 0): a + 1, (1, 0, 0, 0): a + 2}      # tile 1 lacks channel 1
    p = str(tmp_path / "tiles.zvi")
    write_zvi(p, planes, scaling=(1.0, 1.0, 1.0), unit=0)
    with micro_reader.open(p) as f:
        assert [im.index for im in f.images] == [{"tile": 0}, {"tile": 1}]
        assert f.images[1]._extra["stage_position_um"] == (100.0, -5.0) and f.images[1]._extra["column"] == 1
        np.testing.assert_array_equal(f.images[0].read()[0, :, 0], [a, a + 1])
        np.testing.assert_array_equal(f.images[1].read()[0, :, 0], [a + 2, np.zeros_like(a)])
        assert f.images[0].metadata.pixel_sizes == {}                   # unit code 0: no unit known


def test_refusals(tmp_path):
    a = np.zeros((4, 4), np.uint16)
    cases = [
        (dict(fmt=8), "pixel format 8"),
        (dict(depth=2), "depth 2"),
        (dict(extra_tags={1: [(2823, i4(1))]}), "index tag 2823 varies"),
    ]
    for k, (kw, words) in enumerate(cases):
        p = str(tmp_path / f"r{k}.zvi")
        write_zvi(p, {(0, 0, 0, 0): a, (0, 0, 1, 0): a}, **kw)
        with pytest.raises(UnsupportedFormatError, match=words) as info:
            micro_reader.open(p)
        assert str(info.value).count(repr(p)) == 1 and "unsupported:" not in str(info.value)


ROOT = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                    "formats", "zvi", "openslide-testdata-zeiss")


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


@pytest.mark.skipif(not os.path.isdir(ROOT), reason="ZVI samples not present")
def test_openslide_samples():
    stacked = os.path.join(ROOT, "Zeiss-1-Stacked.zvi")
    if os.path.exists(stacked):
        with micro_reader.open(stacked) as f:
            im = f.images[0]
            assert (len(f.images), im.shape, im.dtype) == (1, (1, 3, 13, 1040, 1388), np.dtype("uint16"))
            md = im.metadata
            assert [c.name for c in md.channels] == ["Hoechst 33342", "Cy3", "FITC"]
            assert (md.pixel_sizes["x"].value, md.pixel_sizes["z"].value) == (0.0645, 0.25)
            a = np.asarray(im[0, 0, 5:7]).astype(float)
            assert corr(a[0], a[1]) > 0.9                               # neighbouring planes alike
    mosaic = os.path.join(ROOT, "Zeiss-4-Mosaic.zvi")
    if os.path.exists(mosaic):
        with micro_reader.open(mosaic) as f:
            assert len(f.images) == 126 and f.images[0].shape == (1, 3, 1, 1040, 1388)
            px = f.images[0].metadata.pixel_sizes["x"].value
            tiles = {(im._extra["column"], im._extra["row"]): im for im in f.images}
            good = 0
            for c in range(3, 7):                                       # tiles in the tissue
                im, nb = tiles[(c, 5)], tiles[(c + 1, 5)]
                (x0, y0), (x1, y1) = im._extra["stage_position_um"], nb._extra["stage_position_um"]
                sx, sy = round((x1 - x0) / px), round((y1 - y0) / px)
                a, b = (np.asarray(t[0, 0, 0]).astype(float) for t in (im, nb))
                h = a.shape[0]
                good += corr(a[max(0, sy):h + min(0, sy), sx:], b[max(0, -sy):h - max(0, sy), :a.shape[1] - sx]) > 0.5
            assert good >= 3
