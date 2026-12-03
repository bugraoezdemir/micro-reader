"""NIfTI-1 / NIfTI-2 and Analyze 7.5 (backends/nifti.py on the Rust module nifti): files
written with nibabel (single files and pairs, gzip, either byte order, RGB, five
dimensions) read back against nibabel's stored values; the OME samples, when present."""
from __future__ import annotations

import glob
import os

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")

import micro_reader                                                # noqa: E402
from micro_reader.backends import nifti as nifti_backend          # noqa: E402

pytestmark = pytest.mark.skipif(not nifti_backend._CORE, reason="micro-reader-core without NiftiModel")


def _stored(path):
    """nibabel's stored values (unscaled) as t c z y x."""
    img = nib.load(path)
    r = np.asanyarray(img.dataobj.get_unscaled())
    r = r.reshape(r.shape + (1,) * (5 - r.ndim))
    return np.transpose(r, (3, 4, 2, 1, 0))


@pytest.mark.parametrize("kind, name", [
    ("Nifti1Image", "a.nii"), ("Nifti1Image", "a.nii.gz"), ("Nifti2Image", "a.nii"),
    ("Nifti1Pair", "a.hdr"), ("Nifti2Pair", "a.hdr"), ("AnalyzeImage", "a.hdr")])
@pytest.mark.parametrize("order", ["<", ">"])
def test_round_trip(tmp_path, kind, name, order):
    rng = np.random.default_rng(0)
    data = rng.integers(-300, 300, (12, 10, 5, 3)).astype(np.dtype("int16").newbyteorder(order))
    cls = getattr(nib, kind)
    img = cls(data, np.diag([0.5, 0.5, 2.0, 1.0]))
    img.header.set_zooms((0.5, 0.5, 2.0, 1.5))
    if kind != "AnalyzeImage":
        img.header.set_xyzt_units("mm", "sec")
    path = str(tmp_path / name)
    nib.save(img, path)
    with micro_reader.open(path) as f:
        assert f.backend == "nifti"
        im = f.images[0]
        assert im.shape == (3, 1, 5, 10, 12)
        np.testing.assert_array_equal(np.asarray(im[:]), _stored(path))
        np.testing.assert_array_equal(np.asarray(im[1:3, :, 1:4, 2:7, 3:9]), _stored(path)[1:3, :, 1:4, 2:7, 3:9])
        if kind == "AnalyzeImage":
            assert im.metadata.pixel_sizes == {}                   # Analyze has no units
        else:
            assert im.metadata.pixel_sizes["z"] == micro_reader.Quantity(2.0, "millimeter")
            assert im.metadata.pixel_sizes["t"] == micro_reader.Quantity(1.5, "second")


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("order", ["<", ">"])
def test_complex_values(tmp_path, dtype, order):
    rng = np.random.default_rng(2)
    data = (rng.random((6, 5, 3)) + 1j * rng.random((6, 5, 3))).astype(np.dtype(dtype).newbyteorder(order))
    path = str(tmp_path / "c.nii")
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)
    with micro_reader.open(path) as f:
        im = f.images[0]
        assert im.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(np.asarray(im[:]), _stored(path))


def test_rgb_and_components(tmp_path):
    rgb = np.zeros((6, 4, 2), dtype=[("R", "u1"), ("G", "u1"), ("B", "u1")])
    rng = np.random.default_rng(1)
    for c in "RGB":
        rgb[c] = rng.integers(0, 255, rgb.shape)
    nib.save(nib.Nifti1Image(rgb, np.eye(4)), str(tmp_path / "rgb.nii"))
    with micro_reader.open(str(tmp_path / "rgb.nii"), samples="keep") as f:
        im = f.images[0]
        assert im.axes == "tczyxs" and im.shape == (1, 1, 2, 4, 6, 3)
        got = np.asarray(im[:])
        np.testing.assert_array_equal(got[0, 0, ..., 1], rgb["G"].T)
    vec = rng.random((5, 4, 3, 1, 2)).astype(np.float32)          # x y z t components
    nib.save(nib.Nifti1Image(vec, np.eye(4)), str(tmp_path / "v.nii"))
    with micro_reader.open(str(tmp_path / "v.nii")) as f:
        im = f.images[0]
        assert im.shape == (1, 2, 3, 4, 5)
        np.testing.assert_array_equal(np.asarray(im[:]), _stored(str(tmp_path / "v.nii")))


def test_scaling_is_metadata(tmp_path):
    img = nib.Nifti1Image(np.arange(24, dtype=np.int16).reshape(2, 3, 4), np.eye(4))
    img.header.set_slope_inter(2.0, 10.0)
    path = str(tmp_path / "s.nii")
    nib.save(img, path)
    with micro_reader.open(path) as f:
        im = f.images[0]
        np.testing.assert_array_equal(np.asarray(im[:]), _stored(path))    # stored values
        assert im._extra["slope"] == 2.0 and im._extra["inter"] == 10.0


SAMPLES = sorted(glob.glob(os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                                        "formats", "nifti", "**", "*.*"), recursive=True))
SAMPLES = [s for s in SAMPLES if s.endswith((".nii", ".nii.gz", ".hdr"))]


@pytest.mark.parametrize("path", SAMPLES or [None])
def test_samples_match_nibabel(path):
    if path is None:
        pytest.skip("no NIfTI samples")
    with micro_reader.open(path) as f:
        np.testing.assert_array_equal(np.asarray(f.images[0][:]), _stored(path))
