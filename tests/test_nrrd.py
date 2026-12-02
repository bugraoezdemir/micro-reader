"""NRRD (backends/nrrd.py on the Rust module nrrd): files written with pynrrd (raw, gzip,
text; attached and detached; colour, list and unmarked axes) read back against the
array written; the OME samples, when present, against pynrrd."""
from __future__ import annotations

import glob
import os

import numpy as np
import pytest

nrrd = pytest.importorskip("nrrd")

import micro_reader                                                # noqa: E402
from micro_reader.backends import nrrd as nrrd_backend            # noqa: E402

pytestmark = pytest.mark.skipif(not nrrd_backend._CORE, reason="micro-reader-core without NrrdModel")


def _as_image(data_f, roles):
    """pynrrd's array (fastest axis first) in the image's axis order (t c z y x [s])."""
    axes = "tczyx" + ("s" if "s" in roles else "")
    order = [roles.index(a) for a in axes if a in roles]
    out = np.transpose(data_f, order)
    for pos, a in enumerate(axes):
        if a not in roles:
            out = np.expand_dims(out, pos)
    return out


@pytest.mark.parametrize("encoding", ["raw", "gzip", "ascii"])
@pytest.mark.parametrize("detached", [False, True])
def test_volume_round_trip(tmp_path, encoding, detached):
    rng = np.random.default_rng(0)
    data = rng.integers(-500, 500, (20, 16, 6), dtype=np.int16)    # x y z, fastest first
    header = {"encoding": encoding, "endian": "big", "space": "left-posterior-superior",
              "space directions": np.diag([0.5, 0.5, 2.0]), "space units": ["mm", "mm", "mm"]}
    path = str(tmp_path / ("v.nhdr" if detached else "v.nrrd"))
    nrrd.write(path, data, header, detached_header=detached)
    with micro_reader.open(path) as f:
        assert f.backend == "nrrd"
        im = f.images[0]
        assert im.axes == "tczyx" and im.shape == (1, 1, 6, 16, 20)
        np.testing.assert_array_equal(np.asarray(im[:]), _as_image(data, ["x", "y", "z"]))
        np.testing.assert_array_equal(np.asarray(im[0, 0, 2:5, 3:9, 1:4]), _as_image(data, ["x", "y", "z"])[0, 0, 2:5, 3:9, 1:4])
        assert im.metadata.pixel_sizes["z"] == micro_reader.Quantity(2.0, "millimeter")


def test_colour_samples_and_list_axes(tmp_path):
    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 255, (3, 10, 8), dtype=np.uint8)
    nrrd.write(str(tmp_path / "rgb.nrrd"), rgb, {"kinds": ["RGB-color", "domain", "domain"]})
    with micro_reader.open(str(tmp_path / "rgb.nrrd"), samples="keep") as f:
        im = f.images[0]
        assert im.axes == "tczyxs" and im.shape == (1, 1, 1, 8, 10, 3)
        np.testing.assert_array_equal(np.asarray(im[:]), _as_image(rgb, ["s", "x", "y"]))
    dwi = rng.random((12, 10, 4, 5)).astype(np.float32)
    nrrd.write(str(tmp_path / "dwi.nrrd"), dwi, {"kinds": ["space", "space", "space", "list"]})
    with micro_reader.open(str(tmp_path / "dwi.nrrd")) as f:
        im = f.images[0]
        assert im.shape == (1, 5, 4, 10, 12)
        np.testing.assert_array_equal(np.asarray(im[:, 1:3]), _as_image(dwi, ["x", "y", "z", "c"])[:, 1:3])


def test_unmarked_fourth_axis_is_a_sequence(tmp_path):
    data = np.arange(4 * 5 * 3 * 2, dtype=np.uint16).reshape(4, 5, 3, 2, order="F")
    nrrd.write(str(tmp_path / "q.nrrd"), data)
    with micro_reader.open(str(tmp_path / "q.nrrd")) as f:
        assert len(f.images) == 2
        assert f.images[1].index == {"series": 0, "sequence": 1}
        np.testing.assert_array_equal(np.asarray(f.images[1][:]), _as_image(data[..., 1], ["x", "y", "z"]))


def test_bzip2_refused(tmp_path):
    nrrd.write(str(tmp_path / "b.nrrd"), np.zeros((4, 4), np.uint8), {"encoding": "bzip2"})
    with pytest.raises(micro_reader.UnsupportedFormatError, match="encoding"):
        micro_reader.open(str(tmp_path / "b.nrrd"))


SAMPLES = sorted(glob.glob(os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                                        "formats", "nrrd", "**", "*.n*"), recursive=True))
SAMPLES = [s for s in SAMPLES if s.endswith((".nhdr", ".nrrd", ".nrrd.gz"))]


@pytest.mark.parametrize("path", SAMPLES or [None])
def test_samples_match_pynrrd(path):
    if path is None:
        pytest.skip("no NRRD samples")
    ref, _ = nrrd.read(path, index_order="F")
    with micro_reader.open(path) as f:
        roles = list(f._model.roles)
        np.testing.assert_array_equal(np.asarray(f.images[0][:]), _as_image(ref, roles))
