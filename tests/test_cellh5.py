"""CellH5 (backends/cellh5.py on the Rust module cellh5): files written with h5py read back
the same pixels, channel names and colours, voxel sizes and time step; the IDR sample,
when present, reads as h5py reads it."""
from __future__ import annotations

import glob
import os

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

import micro_reader                                                # noqa: E402
from micro_reader.backends import cellh5 as cellh5_backend        # noqa: E402

pytestmark = pytest.mark.skipif(not cellh5_backend._CORE, reason="micro-reader-core without CellH5Model")

CHANNEL = np.dtype([("channel_name", "S50"), ("description", "S100"), ("is_physical", "?"),
                    ("voxel_size", "<f8", (3,)), ("color", "S7")])
TIME = np.dtype([("frame", "<i4"), ("timestamp_abs", "<i4"), ("timestamp_rel", "<i4")])


def _write(path, data, *, chunks=(1, 1, 1, 16, 20), shuffle=False, stamps=None, voxel=(0.5, 0.5, 2.0),
           skip_chunk=False):
    with h5py.File(path, "w") as f:
        ch = np.zeros(data.shape[0], CHANNEL)
        for c in range(data.shape[0]):
            ch[c] = (f"ch{c}".encode(), b"", True, voxel, [b"#FF0000", b"#00ff00"][c % 2])
        f.create_dataset("definition/image/channel", data=ch)
        f.create_group("definition/feature")
        g = f.create_group("sample/0/plate/P1/experiment/W001/position/1/image")
        ds = g.create_dataset("channel", shape=data.shape, dtype=data.dtype, chunks=chunks,
                              compression="gzip", shuffle=shuffle)
        if skip_chunk:
            ds[:, 1:] = data[:, 1:]                        # time point 0 never written
        else:
            ds[...] = data
        t = np.zeros(data.shape[1], TIME)
        t["frame"] = np.arange(data.shape[1])
        t["timestamp_rel"] = stamps if stamps is not None else 0
        g.create_dataset("time_lapse", data=t, chunks=(data.shape[1],), compression="gzip")


def _data(shape=(2, 3, 2, 40, 50), dtype="u2"):
    return np.random.default_rng(0).integers(0, 4000, shape).astype(dtype)


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("dtype", ["u1", "u2", "<f4"])
def test_pixels_read_as_written(tmp_path, shuffle, dtype):
    data = _data(dtype=dtype)
    path = str(tmp_path / "a.ch5")
    _write(path, data, shuffle=shuffle)
    with micro_reader.open(path) as f:
        assert f.backend == "cellh5" and len(f.images) == 1
        im = f.images[0]
        assert im.axes == "ctzyx" and im.shape == data.shape and im.name == "P1 W001 1"
        np.testing.assert_array_equal(np.asarray(im[:]), data)
        np.testing.assert_array_equal(np.asarray(im[1, 2, 1, 7:33, 3:41]), data[1, 2, 1, 7:33, 3:41])


def test_metadata(tmp_path):
    data = _data()
    path = str(tmp_path / "a.ch5")
    _write(path, data, stamps=[0, 30, 60])
    with micro_reader.open(path) as f:
        md = f.images[0].metadata
        assert [c.name for c in md.channels] == ["ch0", "ch1"]
        assert [c.color for c in md.channels] == ["#FF0000", "#00FF00"]
        assert md.pixel_sizes["x"].value == 0.5 and md.pixel_sizes["z"].value == 2.0
        assert md.pixel_sizes["t"].value == 30.0


def test_stamps_that_do_not_rise_give_no_time_step(tmp_path):
    path = str(tmp_path / "a.ch5")
    _write(path, _data(), stamps=[0, 0, 1], voxel=(0, 0, 0))
    with micro_reader.open(path) as f:
        assert f.images[0].metadata.pixel_sizes == {}


def test_chunks_never_written_read_as_zero(tmp_path):
    data = _data()
    path = str(tmp_path / "a.ch5")
    _write(path, data, skip_chunk=True)
    with micro_reader.open(path) as f:
        a = np.asarray(f.images[0][:])
        assert not a[:, 0].any()
        np.testing.assert_array_equal(a[:, 1:], data[:, 1:])


SAMPLES = glob.glob(os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                                 "formats", "cellh5", "*", "*.ch5"))


@pytest.mark.parametrize("path", SAMPLES or [None])
def test_samples_read_as_h5py_reads_them(path, request):
    if path is None:
        pytest.skip("no CellH5 samples")
    if os.path.basename(path) == "_all_positions.ch5":
        # a known gap on both routes: a CellH5 file whose positions are all external links
        # (here to another machine's paths; one target lies beside it) is not followed
        request.applymarker(pytest.mark.xfail(raises=micro_reader.UnsupportedFormatError, strict=True,
                                              reason="CellH5 positions held as HDF5 external links are not followed"))
    with micro_reader.open(path) as f, h5py.File(path, "r") as h:
        for im in f.images:
            plate, well, pos = im.name.split(" ")
            ds = h[f"sample/0/plate/{plate}/experiment/{well}/position/{pos}/image/channel"]
            np.testing.assert_array_equal(np.asarray(im[:, :2]), ds[:, :2])
