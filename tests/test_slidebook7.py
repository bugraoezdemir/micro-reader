"""3i SlideBook 7 (backends/slidebook7.py on the Rust module slidebook7): slides written here
(several time points and channels, one file per channel holding every time point, 3i's text
escapes) read back exactly; the refusals; the slidebook-python test slide, when present,
against SlideBook's own stored histograms."""
from __future__ import annotations

import glob
import os
import warnings

import numpy as np
import pytest

import micro_reader                                                # noqa: E402
from micro_reader import CorruptFileError, UnsupportedFormatError  # noqa: E402
from micro_reader.backends import slidebook7 as sb_backend         # noqa: E402

pytestmark = pytest.mark.skipif(not sb_backend._CORE, reason="micro-reader-core without SlideBook7Model")


def block(name, fields):
    return "StartClass:\n  ClassName: " + name + "\n" + "".join(f"  {k}: {v}\n" for k, v in fields.items()) + f"EndClass: {name}\n"


def write_slide(root, groups, montage=False, compressed=False):
    """`groups`: [(name, data (t, c, z, y, x) uint16)]; files one per channel and time point,
    or (z = 1, several t) one per channel holding every time point."""
    root.mkdir(parents=True, exist_ok=True)
    record = root / ("slide.sldyz" if compressed else "slide.sldy")
    record.write_text("---\n" + block("CSlideRecord70", {"mNumImages": len(groups)}) + "...\n")
    for g, (name, data) in enumerate(groups):
        t, c, z, y, x = data.shape
        d = root / "slide.dir" / f"{name}{g}.imgdir"
        d.mkdir(parents=True)
        (d / "ImageRecord.yaml").write_text("---\n" + block("CImageRecord70", {
            "mWidth": x, "mHeight": y, "mNumPlanes": z, "mNumChannels": c, "mNumTimepoints": 1 if z == 1 else t,
            "mName": name.replace(" ", "_#32;"), "mUniqueId": f"{name}{g}", "mImageGroupIndex": g, "mInfo": "a_#32;test"})
            + block("CLensDef70", {"mName": "63x_#32;oil", "mMicronPerPixel": 0.2, "mActualMagnification": 63})
            + block("COptovarDef70", {"mMagnification": 2}) + "...\n")
        chans = "".join(block("CChannelRecord70", {"mNumPlanes": z})
                        + block("CExposureRecord70", {"mInterplaneSpacing": 0.5, "mXFactor": 1, "mExposureTime": 10 * (k + 1)})
                        + block("CChannelDef70", {"mName": f"ch_#32;{k}"}) for k in range(c))
        (d / "ChannelRecord.yaml").write_text("---\n" + chans + "...\n")
        positions = "1,2,0" + (",5,6,0" if montage else "")
        (d / "StagePositionData.yaml").write_text(f"---\nStructArrayValues: [\n{positions}\n ]\n...\n")
        for k in range(c):
            if z == 1 and t > 1:
                save(d / f"ImageData_Ch{k}_TP0000000", np.ascontiguousarray(data[:, k, 0]), compressed)
            else:
                for tt in range(t):
                    save(d / f"ImageData_Ch{k}_TP{tt:07d}", np.ascontiguousarray(data[tt, k]), compressed)
    return str(root / ("slide.sldyz" if compressed else "slide.sldy"))


def rle(plane):
    """3i's run-length coding: a run as (0x8000 | count, value), a single value below 0x8000 as itself."""
    v, out, j = plane.ravel(), [], 0
    while j < v.size:
        n = 1
        while j + n < v.size and v[j + n] == v[j] and n < 0x7fff:
            n += 1
        out += [v[j]] if n == 1 and v[j] < 0x8000 else [0x8000 | n, v[j]]
        j += n
    return np.array(out, "<u2").tobytes()


def save(stem, data, compressed):
    """A plain .npy, or a .npyz: NumPy header (minor version = compression), (position, length)
    per plane, the planes' blocks; `compressed` 5 (run-length) or another code (blocks left empty)."""
    if not compressed:
        np.save(f"{stem}.npy", data)
        return
    planes = data.reshape((-1,) + data.shape[-2:])
    text = "{'descr': '<u2', 'fortran_order': False, 'shape': %r, }" % (tuple(data.shape),)
    head_len = -(-(10 + len(text) + 1) // 64) * 64
    head = b"\x93NUMPY" + bytes([1, compressed]) + (head_len - 10).to_bytes(2, "little") + text.encode().ljust(head_len - 11) + b"\n"
    blocks = [rle(p) if compressed == 5 else b"" for p in planes]
    pos, table = len(head) + 16 * len(planes), b""
    for blk in blocks:
        table += pos.to_bytes(8, "little") + len(blk).to_bytes(8, "little")
        pos += len(blk)
    with open(f"{stem}.npyz", "wb") as fh:
        fh.write(head + table + b"".join(blocks))


def test_groups_channels_and_time_points_read_back_exactly(tmp_path):
    rng = np.random.default_rng(9)
    a = rng.integers(0, 65535, (3, 2, 4, 6, 9)).astype(np.uint16)
    b = rng.integers(0, 65535, (1, 3, 2, 5, 5)).astype(np.uint16)
    p = write_slide(tmp_path / "s", [("Capture one", a), ("Second", b)])
    with micro_reader.open(p) as f:
        assert (f.backend, f.format, len(f.images)) == ("slidebook7", "slidebook7", 2)
        im = f.images[0]
        assert (im.shape, im.dtype) == ((3, 2, 4, 6, 9), np.uint16)
        np.testing.assert_array_equal(im.read(), a)
        np.testing.assert_array_equal(np.asarray(im[1:3, 1:2, 1:3, 2:5, 3:8]), a[1:3, 1:2, 1:3, 2:5, 3:8])
        np.testing.assert_array_equal(f.images[1].read(), b)
        m = im.metadata
        assert {k: q.value for k, q in m.pixel_sizes.items()} == {"x": 0.1, "y": 0.1, "z": 0.5}   # 0.2 / optovar 2
        assert [c.name for c in m.channels] == ["ch 0", "ch 1"]
        assert (im._extra["name"], im._extra["info"], im._extra["lens"]) == ("Capture one", "a test", "63x oil")
        assert im._extra["exposure_times"] == [10.0, 20.0]


def test_one_file_per_channel_holding_every_time_point(tmp_path):
    data = np.arange(5 * 2 * 1 * 3 * 4, dtype=np.uint16).reshape(5, 2, 1, 3, 4)
    p = write_slide(tmp_path / "s", [("Lapse", data)])
    with micro_reader.open(p) as f:
        im = f.images[0]
        assert im.shape == (5, 2, 1, 3, 4)
        np.testing.assert_array_equal(im.read(), data)
        np.testing.assert_array_equal(np.asarray(im[3:5, 1:2]), data[3:5, 1:2])


def test_refusals(tmp_path):
    data = np.zeros((1, 1, 2, 3, 3), np.uint16)
    with pytest.raises(UnsupportedFormatError, match="montage of 2 stage positions"):
        micro_reader.open(write_slide(tmp_path / "m", [("M", data)], montage=True))
    for code, word in ((3, "lz4"), (4, "JetRaw")):
        with pytest.raises(UnsupportedFormatError, match=word):
            micro_reader.open(write_slide(tmp_path / f"c{code}", [("C", data)], compressed=code))
    p = write_slide(tmp_path / "s", [("S", data)])
    os.remove(os.path.join(os.path.dirname(p), "slide.dir", "S0.imgdir", "ImageData_Ch0_TP0000000.npy"))
    with pytest.raises((CorruptFileError, OSError)):
        micro_reader.open(p)


def test_run_length_compressed_slides(tmp_path):
    rng = np.random.default_rng(5)
    a = rng.integers(0, 4, (2, 2, 3, 7, 9)).astype(np.uint16) * 20000          # runs and values above 0x8000
    a[0, 0, 0, :3] = 7
    p = write_slide(tmp_path / "r", [("R", a)], compressed=5)
    assert p.endswith(".sldyz")
    with micro_reader.open(p) as f:
        im = f.images[0]
        assert im._extra["compression"] == 5
        np.testing.assert_array_equal(im.read(), a)
        np.testing.assert_array_equal(np.asarray(im[1, 1, 1:3, 2:5, 3:8]), a[1, 1, 1:3, 2:5, 3:8])
    lapse = np.arange(4 * 1 * 1 * 3 * 4, dtype=np.uint16).reshape(4, 1, 1, 3, 4)    # every time point in one file
    with micro_reader.open(write_slide(tmp_path / "l", [("L", lapse)], compressed=5)) as f:
        np.testing.assert_array_equal(f.images[0].read(), lapse)


def test_a_copy_missing_time_points_reads_those_present(tmp_path):
    a = np.arange(4 * 1 * 2 * 3 * 3, dtype=np.uint16).reshape(4, 1, 2, 3, 3)
    p = write_slide(tmp_path / "s", [("S", a)])
    folder = os.path.join(os.path.dirname(p), "slide.dir", "S0.imgdir")
    for t in (2, 3):
        os.remove(os.path.join(folder, f"ImageData_Ch0_TP{t:07d}.npy"))
    with pytest.warns(micro_reader.MissingImagesWarning, match="lists 4 time points, its folder holds files for 2"):
        f = micro_reader.open(p)
    with f:
        im = f.images[0]
        assert im.shape == (2, 1, 2, 3, 3) and im._extra["listed_timepoints"] == 4
        np.testing.assert_array_equal(im.read(), a[:2])


DATA = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                    "formats", "slidebook7")
ROOT = os.path.join(DATA, "github-slidebook-python")
SLIDES = sorted(glob.glob(os.path.join(DATA, "*", "*.sldy")) + glob.glob(os.path.join(DATA, "*", "*.sldyz")))


@pytest.mark.parametrize("path", SLIDES or [None], ids=lambda p: os.path.basename(p) if p else "none")
def test_every_sample_against_slidebooks_histograms(path):
    """Each channel and time point against SlideBook's stored histogram (value // 4 in 16384
    bins; bins 0 and 16383 left out: SlideBook's quirks there). Trimmed copies warn."""
    if path is None:
        pytest.skip("no SlideBook 7 samples")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", micro_reader.MissingImagesWarning)
        f = micro_reader.open(path)
    checked = 0
    with f:
        for im in f.images:
            folder = im._info["folder"]
            for t in range(im.shape[0]):
                for c in range(im.shape[1]):
                    h = os.path.join(folder, f"HistogramData_Ch{c}_TP{t:07}.npy")
                    if not os.path.exists(h):
                        continue
                    stored = np.load(h, allow_pickle=False).astype(np.int64).ravel()
                    counted = np.bincount((np.asarray(im[t, c]).ravel() // 4).astype(np.int64), minlength=16384)[:16384]
                    np.testing.assert_array_equal(np.delete(stored - counted, [0, 16383]), 0)
                    checked += 1
    assert checked


@pytest.mark.skipif(not os.path.isdir(ROOT), reason="slidebook-python's test slide not present")
def test_the_test_slide_against_slidebooks_histograms():
    with micro_reader.open(os.path.join(ROOT, "sldy.sldy")) as f:
        im = f.images[0]
        assert im.shape == (1, 8, 4, 1024, 1024)
        assert [c.name for c in im.metadata.channels] == ["405A", "405B", "488A", "488B", "561A", "561B", "640A", "640B"]
        assert im.metadata.pixel_sizes["x"].value == pytest.approx(0.1625, abs=1e-6)
        a = im.read()[0]
    folder = os.path.join(ROOT, "sldy.dir", "StageScan1643299934.imgdir")
    for c in range(8):
        # SlideBook counts value // 4 in 16384 bins; channels 1-7 count one empty volume more
        # in bin 0, and channel 4 leaves its 3 saturated pixels (65535) out of the last bin
        stored = np.load(os.path.join(folder, f"HistogramData_Ch{c}_TP0000000.npy"), allow_pickle=False).astype(np.int64)
        counted = np.bincount((a[c].ravel() // 4).astype(np.int64), minlength=16384)[:16384]
        np.testing.assert_array_equal(np.delete(stored - counted, [0, 16383]), 0)
