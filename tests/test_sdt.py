"""Becker & Hickl SDT (backends/sdt.py on the Rust module sdt): files written here (raw and
ZIP blocks, two channels, a block that is no image, both block header revisions) read
back; the OME sample against a whole decode with Python's own zlib of its first pixels."""
from __future__ import annotations

import glob
import io
import os
import struct
import warnings
import zipfile
import zlib

import numpy as np
import pytest

import micro_reader                                              # noqa: E402
from _route import RUST
from micro_reader.backends import sdt as sdt_backend             # noqa: E402

pytestmark = pytest.mark.skipif(not sdt_backend._CORE, reason="micro-reader-core without SdtModel")

MI_LEN = 512


def _measurement(height, width, bins, tac_r=5e-8, tac_g=4):
    b = bytearray(MI_LEN)
    b[0:8], b[9:19] = b"10:55:10", b"2024-06-18"
    struct.pack_into("<f", b, 64, tac_r)
    struct.pack_into("<h", b, 68, tac_g)
    struct.pack_into("<h", b, 82, bins)
    b[117:124] = b"SPC-150"
    struct.pack_into("<ii", b, 173, width, height)               # scan_x, scan_y
    struct.pack_into("<ii", b, 309, width, height)               # image_x, image_y
    return bytes(b)


def write_sdt(path, blocks, *, rev15=True, bins=8):
    """*blocks*: [(array y x bins or a 1-D decay, "raw" | "zip")]; one measurement each."""
    info = b"*IDENTIFICATION\r\n  ID        : SPC FCS Data File\r\n*END\r\n"
    n = len(blocks)
    head_len, info_off = 42, 42
    mi_off = info_off + len(info)
    data_off = mi_off + n * MI_LEN
    measurements, bodies = b"", []
    for a, _ in blocks:
        h, w = a.shape[:2] if a.ndim == 3 else (0, 0)            # a decay: no image size
        measurements += _measurement(h, w, a.shape[-1])
    pos = data_off
    out = bytearray()
    for k, (a, coding) in enumerate(blocks):
        raw = np.ascontiguousarray(a, "<u2").tobytes()
        if coding == "zip":
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("data_block", raw)
            payload = buf.getvalue()
        else:
            payload = raw
        btype = (0x60 if a.ndim == 3 else 0x00) | 0x9 | (0x1000 if coding == "zip" else 0)
        data = pos + 22
        nxt = data + len(payload)
        if rev15:
            hdr = struct.pack("<BBIIHhII", 0, 0, data, nxt, btype, k, 0, len(raw))
        else:
            hdr = struct.pack("<hiiHhII", k, data, nxt, btype, k, 0, len(raw))
        out += hdr + payload
        pos = nxt
    revision = 0x28F if rev15 else 0x28C
    header = struct.pack("<hihihihIihhHIHH", revision, info_off, len(info), 0, 0, data_off, n, 0,
                         mi_off, n, MI_LEN, 0x5555, 0, 0, 0x55AA)
    assert len(header) == head_len
    with open(path, "wb") as f:
        f.write(header + info + measurements + bytes(out))
    return path


RNG = np.random.default_rng(9)


@pytest.mark.parametrize("coding", ["raw", "zip"])
@pytest.mark.parametrize("rev15", [True, False])
def test_round_trip(tmp_path, coding, rev15, monkeypatch):
    a = RNG.integers(0, 50, (5, 7, 12)).astype("<u2")
    b = RNG.integers(0, 50, (5, 7, 12)).astype("<u2")
    path = write_sdt(tmp_path / "a.sdt", [(a, coding), (b, coding)], rev15=rev15)
    monkeypatch.setattr(sdt_backend, "GROUP_BYTES", 5 * 7 * 2 * 2 * 5)   # groups of 5 bins
    f = micro_reader.open(str(path))
    assert f.backend == "sdt" and f.format == "sdt" and len(f.images) == 12
    for k in (0, 4, 5, 11, 3):
        im = f.images[k]
        assert im.index["lifetime"] == k and im.shape == (1, 2, 1, 5, 7)
        got = np.asarray(im[:])
        np.testing.assert_array_equal(got[0, 0, 0], a[:, :, k])
        np.testing.assert_array_equal(got[0, 1, 0], b[:, :, k])
        np.testing.assert_array_equal(np.asarray(im[:, 1:2, :, 1:4, 2:6])[0, 0, 0], b[1:4, 2:6, k])
    q = f.images[3].metadata.index_values["lifetime"]
    assert q.unit == "nanosecond" and q.value == pytest.approx(3 * 5e-8 / (4 * 12) * 1e9)


def test_a_block_that_is_no_image_is_left_out(tmp_path):
    a = RNG.integers(0, 50, (2, 3, 4)).astype("<u2")
    decay = RNG.integers(0, 50, (4,)).astype("<u2")
    path = write_sdt(tmp_path / "d.sdt", [(a, "raw"), (decay, "raw")])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        f = micro_reader.open(str(path))
    assert any("not an image of histograms" in str(x.message) for x in w)
    assert len(f.images) == 4 and f.images[0].shape == (1, 1, 1, 2, 3)


def test_not_an_sdt(tmp_path):
    (tmp_path / "x.sdt").write_bytes(bytes(100))
    with pytest.raises((micro_reader.UnsupportedFormatError, micro_reader.CorruptFileError)):
        micro_reader.open(str(tmp_path / "x.sdt"))


SAMPLES = sorted(glob.glob(os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                                        "formats", "sdt", "**", "*.sdt"), recursive=True))


@pytest.mark.parametrize("path", SAMPLES or [None])
def test_samples_first_pixels(path):
    if path is None:
        pytest.skip("no SDT samples")
    f = micro_reader.open(path)
    src = f.images[0]
    # the first image set's lifetime bins, one image each (both routes list them so)
    first_set = [im for im in f.images if dict(im.index).get("series", 0) == 0]
    if RUST:
        h, w, bins = src.shape[-2], src.shape[-1], len(first_set)
    else:
        model = f._model
        b = f._blocks[0]
        h, w, bins = int(b["height"]), int(b["width"]), int(b["bins"])
    d = open(path, "rb").read()
    # the reference, parsed here: the first data block, zip-compressed or raw (y, x, bins)
    blk = struct.unpack_from("<I", d, 14)[0]
    data = struct.unpack_from("<I", d, blk + 2)[0] | d[blk] << 32
    if data + 30 > len(d):
        data = struct.unpack_from("<I", d, blk + 2)[0]       # older headers: no high byte
    if data + 30 > len(d):
        pytest.skip("the test's own parser does not find this file's first data block")
    if d[data:data + 4] == b"PK\x03\x04":
        nl, el = struct.unpack_from("<HH", d, data + 26)
        raw = zlib.decompressobj(-15).decompress(d[data + 30 + nl + el:data + 30 + nl + el + 4_000_000], 8 << 20)
    else:
        raw = d[data:data + min(h * w * bins * 2, 8 << 20)]
    ref = np.frombuffer(raw[:len(raw) // (2 * bins) * 2 * bins], "<u2").reshape(-1, bins)
    # 64 bins from bin 500 on, or the last 64 of a shorter decay
    lo = max(0, min(500, bins - 64))
    hi = min(bins, lo + 64)
    out = np.empty((hi - lo, h, w), "<u2")
    if RUST:
        # the public API: data block 0 is channel 0 of each bin's image
        for j, k in enumerate(range(lo, hi)):
            out[j] = np.asarray(first_set[k][(0,) * (first_set[k].ndim - 2)])
    else:
        model.read_bins(0, lo, hi, out.reshape(-1).view(np.uint8))
    n = ref.shape[0]
    np.testing.assert_array_equal(out.reshape(hi - lo, -1)[:, :n].T, ref[:, lo:hi])
    if not RUST:
        assert src.shape == (1, len(f._groups[0]), 1, h, w)
