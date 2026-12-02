"""Hamamatsu DCIMG (backends/dcimg.py on the Rust module dcimg): files written here in the
old and the new layout (padded rows, frame footers, the overwritten first pixels put
back, the crop record at the reference's place and elsewhere) read back; the OME samples
against their bytes, with no time stamp left in the fixed line."""
from __future__ import annotations

import glob
import os
import struct
import warnings

import numpy as np
import pytest

import micro_reader                                              # noqa: E402
from micro_reader.backends import dcimg as dcimg_backend         # noqa: E402

pytestmark = pytest.mark.skipif(not dcimg_backend._CORE, reason="micro-reader-core without DcimgModel")

HEADER = 112
STAMP = np.array([0, 65535, 0, 65535], "<u2")


def write_new(path, frames, *, y0=0, line_crop_at=712, footer=32, pad=0, version=0x1000000, crop=True):
    """New layout: frames (t, y, x) u16; each frame's footer holds the true first 4
    pixels of the camera's line (1023 - y0) at byte 12, which the frame shows as STAMP."""
    t, h, w = frames.shape
    row = w * 2 + pad
    img = row * h
    off = 1024
    line = 0 if version == 0x2000000 else 1023 - y0
    fh = bytearray(HEADER)
    fh[0:6] = b"DCIMG\0"
    struct.pack_into("<I", fh, 8, version)
    struct.pack_into("<I", fh, 0x28, HEADER)
    s = bytearray(off)
    struct.pack_into("<IIIII", s, 60, t, 2, 0, w, h)
    struct.pack_into("<II", s, 80, row, img)
    struct.pack_into("<Q", s, 96, off)
    struct.pack_into("<I", s, 124, footer)
    if crop:
        struct.pack_into("<4H", s, line_crop_at, 0, w, y0, h)
    body = bytearray()
    for k in range(t):
        a = np.zeros((h, row // 2), "<u2")
        a[:, :w] = frames[k]
        fr = bytearray(a.tobytes())
        foot = bytearray(footer)
        if footer == 32 and 0 <= line < h:
            struct.pack_into("<4H", foot, 12, *frames[k, line, :4].tolist())
            fr[line * row:line * row + 8] = STAMP.tobytes()
        body += fr + foot
    with open(path, "wb") as f:
        f.write(bytes(fh) + bytes(s) + bytes(body))
    return path


def write_old(path, frames, *, line=3):
    """Old layout (version 7): the true first pixels in the session footer."""
    t, h, w = frames.shape
    row, img = w * 2, w * 2 * h
    off = 128
    fh = bytearray(HEADER)
    fh[0:6] = b"DCIMG\0"
    struct.pack_into("<I", fh, 8, 7)
    struct.pack_into("<I", fh, 0x28, HEADER)
    session_data = off + img * t
    s = bytearray(off)
    struct.pack_into("<IIIIIII", s, 32, t, 2, 0, w, row, h, img)
    struct.pack_into("<I", s, 68, off)
    struct.pack_into("<Q", s, 72, session_data)
    data = bytearray()
    for k in range(t):
        fr = bytearray(np.ascontiguousarray(frames[k], "<u2").tobytes())
        fr[line * row:line * row + 8] = STAMP.tobytes()
        data += fr
    second = 64
    off4 = 200
    foot = bytearray(off4 + 8 * t)
    struct.pack_into("<Q", foot, 8, second)
    struct.pack_into("<I", foot, 40, off4 + 8 * t)
    struct.pack_into("<Q", foot, second + 88, off4)
    struct.pack_into("<I", foot, second + 100, line * row)
    for k in range(t):
        struct.pack_into("<4H", foot, off4 + 8 * k, *frames[k, line, :4].tolist())
    with open(path, "wb") as f:
        f.write(bytes(fh) + bytes(s) + bytes(data) + bytes(foot))
    return path


RNG = np.random.default_rng(11)


def _frames(path):
    f = micro_reader.open(str(path))
    assert f.backend == "dcimg" and f.format == "dcimg"
    assert all(im.index["sequence"] == k for k, im in enumerate(f.images))
    return f, np.stack([np.asarray(im[:])[0, 0, 0] for im in f.images])


@pytest.mark.parametrize("crop_at, pad, version", [(712, 0, 0x1000000), (688, 6, 0x1000000), (680, 0, 0x2000000)])
def test_new_layout(tmp_path, crop_at, pad, version):
    frames = RNG.integers(100, 200, (3, 40, 24)).astype("<u2")
    y0 = 1023 - 17                                            # the camera's line is line 17
    path = write_new(tmp_path / "n.dcimg", frames, y0=y0, line_crop_at=crop_at, pad=pad, version=version)
    f, got = _frames(path)
    np.testing.assert_array_equal(got, frames)
    np.testing.assert_array_equal(np.asarray(f.images[1][:, :, :, 10:20, 1:5])[0, 0, 0], frames[1, 10:20, 1:5])


def test_new_layout_without_kept_pixels(tmp_path):
    frames = RNG.integers(100, 200, (2, 8, 16)).astype("<u2")
    path = write_new(tmp_path / "u.dcimg", frames, footer=16)
    _f, got = _frames(path)
    np.testing.assert_array_equal(got, frames)


def test_no_crop_record_warns_and_reads_as_stored(tmp_path):
    frames = RNG.integers(100, 200, (2, 30, 16)).astype("<u2")
    path = write_new(tmp_path / "c.dcimg", frames, y0=1023 - 5, crop=False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _f, got = _frames(path)
    assert any("crop record was not found" in str(x.message) for x in w)
    # line 1023 - 0 is past the frame: nothing put back; the stamp written at line 1023 - y0
    # (line 5 here: the writer stamps the line its y0 names) stays
    assert got[0, 5, :4].tolist() == STAMP.tolist()


def test_old_layout(tmp_path):
    frames = RNG.integers(100, 200, (4, 12, 20)).astype("<u2")
    path = write_old(tmp_path / "o.dcimg", frames, line=3)
    _f, got = _frames(path)
    np.testing.assert_array_equal(got, frames)


ROOT = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")), "formats", "dcimg")


def _one_per_folder():
    out, seen = [], set()
    for p in sorted(glob.glob(os.path.join(ROOT, "**", "*.dcimg"), recursive=True)):
        if os.path.dirname(p) not in seen:
            seen.add(os.path.dirname(p))
            out.append(p)
    return out


@pytest.mark.parametrize("path", _one_per_folder() or [None])
def test_samples(path):
    if path is None:
        pytest.skip("no DCIMG samples")
    import micro_reader_core as core
    info = core.DcimgModel(path).info()
    f = micro_reader.open(path)
    im = f.images[0]
    got = np.asarray(im[:])[0, 0, 0]
    h, w = got.shape
    with open(path, "rb") as fh:
        d = fh.read(1 << 16)
    assert got.std() > 0
    line = info["fixed_line"]
    if line is not None:
        first = got[line, :4]
        assert not (first.min() == 0 and first.max() == 65535)      # no time stamp left
        assert abs(int(np.median(first)) - int(np.median(got[line, 4:12]))) < 200
