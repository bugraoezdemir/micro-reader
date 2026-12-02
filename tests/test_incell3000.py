"""IN Cell 3000 frames (backends/incell3000.py on the Rust module incell3000): files coded here
(single values, runs with partial last words, a run across planes, the trailing table) read back
exactly; the refusals; the BBBC013 samples against their TIFF conversions, when present."""
from __future__ import annotations

import glob
import os
import struct

import numpy as np
import pytest

import micro_reader                                                # noqa: E402
from micro_reader import CorruptFileError                          # noqa: E402
from micro_reader.backends import incell3000 as frm_backend        # noqa: E402

pytestmark = pytest.mark.skipif(not frm_backend._CORE, reason="micro-reader-core without FrmModel")

RUN = 0x8000


def encode(values, max_run=0x7FFF):
    """The stream coding: runs of values within 31 of their lowest (three 5-bit offsets per
    word, a last word's values in its lowest bits), else one word per value."""
    words, i, values = [], 0, [int(v) for v in values]
    while i < len(values):
        j, lo, hi = i, values[i], values[i]
        while j < len(values) and j - i < max_run:
            low, high = min(lo, values[j]), max(hi, values[j])
            if high - low > 31:
                break
            lo, hi, j = low, high, j + 1
        if j - i >= 4:
            run = values[i:j]
            words += [RUN | len(run), lo]
            for k in range(0, len(run), 3):
                w = 0
                for v in run[k:k + 3]:
                    w = (w << 5) | (v - lo)
                words.append(w)
            i = j
        else:
            assert values[i] < RUN
            words.append(values[i])
            i += 1
    return struct.pack(f"<{len(words)}H", *words)


def write_frm(path, planes, table=(), size=None):
    planes = np.asarray(planes, np.uint16)
    size = planes.shape[-1] if size is None else size
    data = encode(list(planes.ravel()) + list(table))
    head = bytearray(128)
    struct.pack_into("<4H4fI", head, 0, 128, size, 0x0502, 1, 17.5, 17.25, 0.0, 3.0, 128 + len(data))
    body = bytes(head) + data
    with open(path, "wb") as fh:
        fh.write(body + b"\0" * (-len(body) % 512))


def _planes(rng, c=2, n=48):
    base = rng.integers(0, 4000, (c, n, n)).astype(np.uint16)
    smooth = (rng.integers(0, 32, (c, n, n)) + 500).astype(np.uint16)
    mask = rng.random((c, n, n)) < 0.7
    return np.where(mask, smooth, base)


def test_planes_read_back_exactly(tmp_path):
    rng = np.random.default_rng(3)
    planes = _planes(rng)
    p = str(tmp_path / "well.frm")
    write_frm(p, planes, table=range(400, 420))
    with micro_reader.open(p) as f:
        assert (f.backend, f.format) == ("incell3000", "incell-3000")
        im = f.images[0]
        assert (im.axes, im.shape, im.dtype) == ("tczyx", (1, 2, 1, 48, 48), np.uint16)
        np.testing.assert_array_equal(im.read()[0, :, 0], planes)
        np.testing.assert_array_equal(im[0, 1, 0, 5:40, 3:17], planes[1, 5:40, 3:17])
        meta = im.metadata
        assert meta.pixel_sizes == {} and len(meta.channels) == 2
        assert im._extra["trailing_values"] == 20
        assert im._extra["header_words"] == (0x0502, 1)


def test_a_run_across_planes_and_partial_last_words(tmp_path):
    # one value range over both planes: the coder's runs cross from plane 1 into plane 2;
    # runs of 1 to 5 values mod 3 leave partial last words
    n = 10
    flat = (np.arange(2 * n * n) % 7 + 900).astype(np.uint16)
    flat[[3, 50, 107, 151]] = 30000                       # breaks between runs
    planes = flat.reshape(2, n, n)
    p = str(tmp_path / "cross.frm")
    write_frm(p, planes)
    with micro_reader.open(p) as f:
        np.testing.assert_array_equal(f.images[0].read()[0, :, 0], planes)
        np.testing.assert_array_equal(f.images[0][0, 1:2, 0], planes[1:2])


def test_a_truncated_file_and_a_run_past_the_data_are_refused(tmp_path):
    rng = np.random.default_rng(5)
    p = str(tmp_path / "short.frm")
    write_frm(p, _planes(rng, n=16))
    data = open(p, "rb").read()
    length = struct.unpack_from("<I", data, 24)[0]
    open(p, "wb").write(data[:length - 40])
    with pytest.raises(CorruptFileError, match="short.frm"):
        micro_reader.open(p)
    q = str(tmp_path / "run.frm")
    head = bytearray(128)
    struct.pack_into("<4H4fI", head, 0, 128, 4, 0x0502, 1, 0, 0, 0, 0, 128 + 6)
    open(q, "wb").write(bytes(head) + struct.pack("<3H", RUN | 9, 10, 0))
    with pytest.raises(CorruptFileError, match="past the coded data"):
        micro_reader.open(q)


def test_without_the_suffix_it_is_not_taken(tmp_path):
    rng = np.random.default_rng(7)
    p = str(tmp_path / "well.bin")
    write_frm(p, _planes(rng, n=8))
    assert not frm_backend.sniff(open(p, "rb").read(1024), p)


ROOT = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                    "plates", "incell3000", "ome-bbbc013", "frm")


@pytest.mark.skipif(not os.path.isdir(ROOT), reason="BBBC013 samples not present")
def test_bbbc013_equals_its_tiff_conversions():
    tifffile = pytest.importorskip("tifffile")
    tiffs = sorted(glob.glob(os.path.join(ROOT, "*.tif*")))
    assert tiffs
    for tif in tiffs:
        frm = os.path.splitext(tif)[0] + ".frm"
        with micro_reader.open(frm) as f:
            im = f.images[0]
            assert im.shape == (1, 2, 1, 640, 640)
            np.testing.assert_array_equal(im.read()[0, 0, 0], tifffile.imread(tif))
            assert im._extra["trailing_values"] == 1200
