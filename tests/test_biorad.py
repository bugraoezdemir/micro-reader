"""Bio-Rad PIC (backends/biorad.py on the Rust module biorad): files written here (8 and 16
bit, a z stack with its AXIS notes, pictures of an unnamed axis) read back exactly; a short
file; ITK's test image, when present."""
from __future__ import annotations

import os
import struct

import numpy as np
import pytest

import micro_reader                                                # noqa: E402
from micro_reader import CorruptFileError                          # noqa: E402
from micro_reader.backends import biorad as biorad_backend         # noqa: E402

pytestmark = pytest.mark.skipif(not biorad_backend._CORE, reason="micro-reader-core without BioRadModel")


def note(text, more, kind=20):
    return struct.pack("<hihHhhh80s", 1, more, 0, 0x8000, kind, 0, 0, text.encode("ascii"))


def write_pic(path, data, notes=()):
    npic, ny, nx = data.shape
    head = struct.pack("<hhhhhihh32shHHHHHhhf6x", nx, ny, npic, 0, 255, 1 if notes else 0,
                       1 if data.dtype == np.uint8 else 0, 0, b"test", 0, 7, 12345, 0, 255, 7, 0, 40, 1.5)
    assert len(head) == 76
    body = data.astype(data.dtype.newbyteorder("<")).tobytes()
    tail = b"".join(note(t, int(k + 1 < len(notes))) for k, t in enumerate(notes))
    with open(path, "wb") as fh:
        fh.write(head + body + tail)
    return str(path)


def test_a_z_stack_with_its_axes(tmp_path):
    data = np.random.default_rng(2).integers(0, 4000, (5, 6, 7)).astype(np.uint16)
    p = write_pic(tmp_path / "z.pic", data, ["AXIS_2 001 0.000000e+00 2.500000e-01 microns",
                                             "AXIS_3 001 0.000000e+00 2.500000e-01 microns",
                                             "AXIS_4 001 0.000000e+00 1.000000e+00 microns",
                                             "LENS_MAGNIFICATION 40.000000"])
    with micro_reader.open(p) as f:
        im = f.images[0]
        assert (f.backend, f.format, len(f.images), im.shape, im.dtype) == ("biorad", "bio-rad-pic", 1, (1, 1, 5, 6, 7),
                                                                            np.dtype("uint16"))
        np.testing.assert_array_equal(im.read()[0, 0], data)
        np.testing.assert_array_equal(np.asarray(im[0, 0, 1:4, 2:5, 3:6]), data[1:4, 2:5, 3:6])
        assert {k: v.value for k, v in im.metadata.pixel_sizes.items()} == {"x": 0.25, "y": 0.25, "z": 1.0}
        assert im._extra["lens"] == 40 and im._extra["notes"][-1] == (20, "LENS_MAGNIFICATION 40.000000")


def test_pictures_of_an_unnamed_axis(tmp_path):
    data = np.arange(3 * 4 * 5, dtype=np.uint8).reshape(3, 4, 5)
    p = write_pic(tmp_path / "s.pic", data)
    with micro_reader.open(p) as f:
        assert [im.index for im in f.images] == [{"series": 0, "sequence": k} for k in range(3)]
        for k, im in enumerate(f.images):
            np.testing.assert_array_equal(im.read()[0, 0, 0], data[k])
            assert im.metadata.pixel_sizes == {}


def test_a_short_file(tmp_path):
    p = write_pic(tmp_path / "t.pic", np.zeros((2, 4, 4), np.uint8))
    with open(p, "r+b") as fh:
        fh.truncate(76 + 20)
    with pytest.raises(CorruptFileError, match="pictures"):
        micro_reader.open(p)


SAMPLE = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                      "formats", "biorad-pic", "itk-testdata-ipfs", "biorad.pic")


@pytest.mark.skipif(not os.path.exists(SAMPLE), reason="Bio-Rad PIC sample not present")
def test_itks_test_image():
    with micro_reader.open(SAMPLE) as f:
        im = f.images[0]
        assert (len(f.images), im.shape, im.dtype) == (1, (1, 1, 1, 512, 768), np.dtype("uint8"))
        raw = np.fromfile(SAMPLE, np.uint8, 512 * 768, offset=76).reshape(512, 768)
        np.testing.assert_array_equal(im.read()[0, 0, 0], raw)
        assert im._extra["name"] == "dl001p01" and im._extra["lens"] == 20
        assert [t for _, t in im._extra["notes"]][-1] == "LENS_MAGNIFICATION 20.000000"
