"""Gatan Digital Micrograph DM3 / DM4 (backends/gatan.py on the Rust module gatan):
written files (tests/_dm_writer.py) read back with their calibrations, the thumbnail
left out, stacks by their third axis' unit; the OME samples, when present with ncempy,
against ncempy."""
from __future__ import annotations

import glob
import os

import numpy as np
import pytest

import micro_reader                                                # noqa: E402
from micro_reader.backends import gatan as gatan_backend          # noqa: E402

from _dm_writer import write_dm                                    # noqa: E402

pytestmark = pytest.mark.skipif(not gatan_backend._CORE, reason="micro-reader-core without GatanModel")


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("dtype", ["uint16", "float32", "int8"])
def test_image_round_trip(tmp_path, version, dtype):
    rng = np.random.default_rng(0)
    data = (rng.random((30, 41)) * 100).astype(dtype)
    path = str(tmp_path / f"a.dm{version}")
    write_dm(path, [(data, [(0.5, 0, "nm"), (0.5, 0, "nm")])], version=version)
    with micro_reader.open(path) as f:
        assert f.backend == "gatan"
        assert len(f.images) == 1                                  # the thumbnail is not read (RGB)
        im = f.images[0]
        assert im.shape == (1, 1, 1, 30, 41) and im.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(np.asarray(im[0, 0, 0]), data)
        np.testing.assert_array_equal(np.asarray(im[0, 0, 0, 3:9, 5:20]), data[3:9, 5:20])
        assert im.metadata.pixel_sizes["x"] == micro_reader.Quantity(0.5, "nanometer")


@pytest.mark.parametrize("unit, axis", [("µm", "z"), ("s", "t"), ("", "sequence")])
def test_third_axis_by_its_unit(tmp_path, unit, axis):
    data = np.arange(4 * 6 * 7, dtype=np.uint16).reshape(4, 6, 7)
    path = str(tmp_path / "s.dm4")
    write_dm(path, [(data, [(1.0, 0, "µm"), (1.0, 0, "µm"), (2.0, 0, unit)])])
    with micro_reader.open(path) as f:
        if axis == "sequence":
            assert len(f.images) == 4
            assert f.images[2].index == {"series": 1, "sequence": 2}
            np.testing.assert_array_equal(np.asarray(f.images[2][0, 0, 0]), data[2])
            return
        im = f.images[0]
        got = np.asarray(im[:])
        np.testing.assert_array_equal(got[:, 0, 0] if axis == "t" else got[0, 0], data)
        assert im.metadata.pixel_sizes[axis].value == pytest.approx(2.0)


SAMPLES = sorted(glob.glob(os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                                        "formats", "gatan", "**", "SmallMontage000[0-2].dm4"), recursive=True))


@pytest.mark.parametrize("path", SAMPLES or [None])
def test_samples_match_ncempy(path):
    if path is None:
        pytest.skip("no Gatan samples")
    dm = pytest.importorskip("ncempy.io.dm")
    ref = dm.dmReader(path)
    with micro_reader.open(path) as f:
        im = f.images[0]
        np.testing.assert_array_equal(np.asarray(im[0, 0, 0]), ref["data"])
        assert im.metadata.pixel_sizes["x"].value == pytest.approx(float(ref["pixelSize"][-1]))


ALL = sorted(glob.glob(os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                                    "formats", "gatan", "**", "*.dm[34]"), recursive=True))


@pytest.mark.parametrize("path", ALL or [None], ids=lambda p: os.path.basename(p) if p else "none")
def test_every_sample_holds_ncempys_values(path):
    """Every DM file of every source (rosettasciio's set covers each data type, 1-D to 3-D,
    complex): the values, in stored order, equal ncempy's; files ncempy cannot read are
    left out."""
    if path is None:
        pytest.skip("no Gatan samples")
    dm = pytest.importorskip("ncempy.io.dm")
    try:
        ref = np.asarray(dm.dmReader(path)["data"])
    except OSError:
        pytest.skip("ncempy cannot read this data type")
    with micro_reader.open(path) as f:
        got = [np.asarray(im[:]) for im in f.images]
    flat = np.concatenate([g.reshape(-1) for g in got])
    assert (flat.size == ref.size and np.array_equal(flat, ref.reshape(-1))) or any(
        g.size == ref.size and np.array_equal(g.reshape(-1), ref.reshape(-1)) for g in got)
