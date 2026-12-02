"""Princeton Instruments SPE (backends/spe.py on the Rust module spe): SPE 3.0 files written
here (regions of different sizes, a frame stride past them, each pixel format) and an older
file read back exactly; the refusals; the spe2py test files and a Zenodo record, when present:
spe2py's shapes, and the regions' offsets checked by binning one acquisition like the other."""
from __future__ import annotations

import glob
import os

import numpy as np
import pytest

import micro_reader                                                # noqa: E402
from micro_reader import CorruptFileError                          # noqa: E402
from micro_reader.backends import spe as spe_backend               # noqa: E402

pytestmark = pytest.mark.skipif(not spe_backend._CORE, reason="micro-reader-core without SpeModel")

FORMATS = {np.dtype("<u2"): "MonochromeUnsigned16", np.dtype("<u4"): "MonochromeUnsigned32",
           np.dtype("<f4"): "MonochromeFloating32"}
TYPES = {np.dtype("<f4"): 0, np.dtype("<i4"): 1, np.dtype("<i2"): 2, np.dtype("<u2"): 3, np.dtype("<u4"): 8}


def header(version, dtype, x=0, y=0, frames=1, footer_at=0):
    h = bytearray(4100)
    h[42:44] = int(x).to_bytes(2, "little")
    h[656:658] = int(y).to_bytes(2, "little")
    h[108:110] = TYPES[np.dtype(dtype)].to_bytes(2, "little")
    h[1446:1450] = int(frames).to_bytes(4, "little")
    h[678:686] = int(footer_at).to_bytes(8, "little")
    h[1992:1996] = np.float32(version).tobytes()
    return h


def write_spe3(path, regions, extra=0):
    """`regions`: arrays (t, y, x) of one dtype and t; `extra` bytes of per-frame metadata."""
    dt = regions[0].dtype.newbyteorder("<")
    t = regions[0].shape[0]
    blocks = "".join(f'<DataBlock type="Region" count="1" width="{r.shape[2]}" height="{r.shape[1]}" '
                     f'size="{r[0].nbytes}" stride="{r[0].nbytes}" />' for r in regions)
    size = sum(r[0].nbytes for r in regions)
    footer = (f'<SpeFormat version="3.0"><DataFormat><DataBlock type="Frame" count="{t}" pixelFormat="{FORMATS[dt]}" '
              f'size="{size}" stride="{size + extra}">{blocks}</DataBlock></DataFormat></SpeFormat>')
    data = b"".join(b"".join(r[k].astype(dt).tobytes() for r in regions) + b"\xee" * extra for k in range(t))
    with open(path, "wb") as fh:
        fh.write(bytes(header(3.0, dt, frames=t, footer_at=4100 + len(data))) + data + footer.encode())


@pytest.mark.parametrize("dtype", ["<u2", "<u4", "<f4"])
def test_regions_read_back_exactly(tmp_path, dtype):
    rng = np.random.default_rng(4)
    a = (rng.random((3, 6, 9)) * 1000).astype(dtype)
    b = (rng.random((3, 2, 5)) * 1000).astype(dtype)
    p = str(tmp_path / "two.spe")
    write_spe3(p, [a, b], extra=12)
    with micro_reader.open(p) as f:
        assert (f.backend, f.format, len(f.images)) == ("spe", "spe", 2)
        assert [im.shape for im in f.images] == [(3, 1, 1, 6, 9), (3, 1, 1, 2, 5)]
        np.testing.assert_array_equal(f.images[0].read()[:, 0, 0], a)
        np.testing.assert_array_equal(f.images[1].read()[:, 0, 0], b)
        np.testing.assert_array_equal(f.images[1][2:3, 0, 0, 1:2, 1:4], b[2:3, 1:2, 1:4])
        assert f.images[0]._extra["footer"].startswith("<SpeFormat")


def test_an_older_file_takes_the_header(tmp_path):
    data = np.arange(2 * 3 * 4, dtype="<i2").reshape(2, 3, 4) - 10
    p = str(tmp_path / "old.spe")
    with open(p, "wb") as fh:                       # the header says 7 frames; 2 are there
        fh.write(bytes(header(2.5, "<i2", x=4, y=3, frames=7)) + data.tobytes())
    with micro_reader.open(p) as f:
        im = f.images[0]
        assert (im.shape, im.dtype) == ((2, 1, 1, 3, 4), np.int16)
        np.testing.assert_array_equal(im.read()[:, 0, 0], data)
        assert im._extra["footer"] is None


def test_a_footer_past_the_end_and_frames_past_the_footer_are_refused(tmp_path):
    p = str(tmp_path / "far.spe")
    with open(p, "wb") as fh:
        fh.write(bytes(header(3.0, "<u2", frames=1, footer_at=10 ** 9)))
    with pytest.raises(CorruptFileError, match="footer"):
        micro_reader.open(p)
    q = str(tmp_path / "many.spe")
    write_spe3(q, [np.zeros((2, 4, 4), "<u2")])
    raw = bytearray(open(q, "rb").read())
    text = raw[4100 + 64:].replace(b'count="2"', b'count="9"', 1)
    open(q, "wb").write(bytes(raw[:4100 + 64]) + bytes(text))
    with pytest.raises(CorruptFileError, match="do not fit"):
        micro_reader.open(q)


ROOT = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")), "formats", "spe")
needs_samples = pytest.mark.skipif(not os.path.isdir(os.path.join(ROOT, "github-spe2py")), reason="SPE samples not present")


@needs_samples
def test_spe2pys_shapes_and_every_sample_reads():
    expect = {"full_sensor_image.spe": [(1, 1024, 1024)], "small_roi.spe": [(1, 638, 705)],
              "one_dimensional_spectrum.spe": [(1, 1, 1024)], "step_and_glue.spe": [(1, 1024, 1567)],
              "two_rectangular_rois_different_binning.spe": [(1, 638, 705), (1, 55, 80)],
              "ten_frames_two_rois_different_binning.spe": [(10, 177, 626), (10, 46, 256)]}
    for name, shapes in expect.items():
        with micro_reader.open(os.path.join(ROOT, "github-spe2py", name)) as f:
            assert [(im.shape[0],) + im.shape[3:] for im in f.images] == shapes, name
    for p in sorted(glob.glob(os.path.join(ROOT, "*", "*.spe"))):
        with micro_reader.open(p) as f:
            for im in f.images:
                assert np.isfinite(im.read().astype(np.float64)).all()


@needs_samples
def test_region_offsets_by_binning_one_acquisition_like_the_other():
    def region(name, r):
        with micro_reader.open(os.path.join(ROOT, "github-spe2py", name)) as f:
            return f.images[r].read()[0, 0, 0].astype(np.float64)

    for r, (by, bx) in ((0, (1, 1)), (1, (2, 4))):
        a = region("two_rectangular_rois_noBinning.spe", r)
        b = region("two_rectangular_rois_different_binning.spe", r)
        h, w = a.shape[0] // by, a.shape[1] // bx
        binned = a[:h * by, :w * bx].reshape(h, by, w, bx).sum(axis=(1, 3))
        aligned = np.corrcoef(binned.ravel(), b.ravel())[0, 1]
        shifted = np.corrcoef(binned[1:].ravel(), b[:-1].ravel())[0, 1]
        assert aligned > 0.99 and aligned > shifted, (r, aligned, shifted)
