"""3i SlideBook 7 (backends/slidebook7.py on the Rust module slidebook7): slides written here
(several time points and channels, one file per channel holding every time point, 3i's text
escapes) read back exactly; the refusals; the slidebook-python test slide, when present,
against SlideBook's own stored histograms."""
from __future__ import annotations

import os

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
    (root / "slide.sldy").write_text("---\n" + block("CSlideRecord70", {"mNumImages": len(groups)}) + "...\n")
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
                np.save(d / f"ImageData_Ch{k}_TP0000000.npy", np.ascontiguousarray(data[:, k, 0]))
            else:
                for tt in range(t):
                    np.save(d / f"ImageData_Ch{k}_TP{tt:07d}.npy", np.ascontiguousarray(data[tt, k]))
        if compressed:
            (d / "ImageData_Ch0_TP0000000.npyz").write_bytes(b"\x93NUMPY\x01\x01")
    return str(root / "slide.sldy")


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
    with pytest.raises(UnsupportedFormatError, match="compressed"):
        micro_reader.open(write_slide(tmp_path / "c", [("C", data)], compressed=True))
    p = write_slide(tmp_path / "s", [("S", data)])
    os.remove(os.path.join(os.path.dirname(p), "slide.dir", "S0.imgdir", "ImageData_Ch0_TP0000000.npy"))
    with pytest.raises((CorruptFileError, OSError)):
        micro_reader.open(p)


ROOT = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                    "formats", "slidebook7", "github-slidebook-python")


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
