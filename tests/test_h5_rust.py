"""The h5py stand-in on the Rust HDF5 parser (backends/_h5_rust.py, Workplan MR5) against
h5py on written files: groups, links, attributes, datasets, layouts, filters and data
must read the same; what it does not model is handed to h5py."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from micro_reader.backends import _h5_rust                        # noqa: E402

pytestmark = pytest.mark.skipif(not _h5_rust.available(), reason="micro-reader-core without H5Model")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import h5_parity                                                  # noqa: E402

h5_parity.DATA = True


def _write(path, track=False, libver=None):
    kw = {"libver": libver} if libver else {}
    with h5py.File(path, "w", track_order=track, **kw) as f:
        f.attrs["text"] = "a string"                              # vlen str
        f.attrs["fixed"] = np.bytes_(b"um")
        f.attrs["chars"] = np.array([b"u", b"m"], dtype="S1")     # Imaris style
        f.attrs["number"] = 3.5
        f.attrs["ints"] = np.arange(4, dtype=">i4")
        f.attrs["flag"] = True
        f.attrs["strings"] = np.array(["x", "yz"], dtype=h5py.string_dtype())
        g = f.create_group("DataSet/ResolutionLevel 0")
        g.attrs["ImageSizeX"] = np.array([b"1", b"6"], dtype="S1")
        data = np.arange(4 * 20 * 30, dtype="<u2").reshape(4, 20, 30)
        g.create_dataset("plain", data=data)
        g.create_dataset("chunked", data=data, chunks=(2, 8, 8), compression="gzip", shuffle=True,
                         fletcher32=True)
        g.create_dataset("partial", shape=(4, 20, 30), dtype="<i2", chunks=(1, 10, 10), fillvalue=-7)
        g["partial"][1, :10, :10] = 5
        g.create_dataset("big_endian", data=data.astype(">f4"), chunks=(4, 10, 10))
        g.create_dataset("scaled", data=data, chunks=(2, 10, 10), scaleoffset=0)
        g.create_dataset("lzf", data=data, chunks=(2, 10, 10), compression="lzf")
        g.create_dataset("scalar", data=7)
        g.create_dataset("json", data='{"processingInformation": 1}', dtype=h5py.string_dtype())
        g.create_dataset("table", data=np.array([(1, 2.5, b"ab")],
                                                dtype=[("a", "<i8"), ("b", "<f8"), ("c", "S2")]))
        g.create_dataset("flags", data=np.array([True, False, True]))
        f["soft"] = h5py.SoftLink("/DataSet/ResolutionLevel 0/plain")
        f["broken"] = h5py.SoftLink("/nowhere")
        f["hard"] = g["plain"]
        f["out"] = h5py.ExternalLink("other.h5", "/x")
        for k in range(20):                                       # many links: dense storage
            f.create_group(f"many/g{k:02d}").attrs["k"] = k


@pytest.mark.parametrize("track", [False, True], ids=["by_name", "creation_order"])
@pytest.mark.parametrize("libver", [None, "latest"], ids=["default", "latest"])
def test_the_stand_in_reads_what_h5py_reads(tmp_path, track, libver):
    path = str(tmp_path / "a.h5")
    _write(path, track, libver)
    with h5py.File(str(tmp_path / "other.h5"), "w") as o:
        o.create_dataset("x", data=np.arange(5))
    py, _ = h5_parity.side(h5py.File, path)
    rs, _ = h5_parity.side(_h5_rust.File, path)
    assert isinstance(rs, dict) and "h5py" not in rs.pop("standin")
    py.pop("standin")
    if h5py.version.hdf5_version_tuple < (2, 0, 0):
        # HDF5 1.x reports the scale-offset filter's (6) client values from index 16 on with
        # leftover bytes, the filter's name ("scal", "eoff", "set"), for any file; HDF5 2.0
        # reports the zeros stored there, as the stand-in does (checked 2026-12-02: one file
        # read by h5py 3.11 / HDF5 1.14.2 and by h5py 3.16 / HDF5 2.0.0)
        for side in (py, rs):
            for d in side.values():
                if isinstance(d, dict) and "filters" in d:
                    d["filters"] = [(c, fl, tuple(v[:16]) if c == 6 else v) for c, fl, v in d["filters"]]
    if track and not _h5py_root_in_creation_order(tmp_path):
        # older h5py (3.11 here) lists the root group by name even when its creation order is
        # tracked (its subgroups by creation order); the stand-in follows current h5py
        for side in (py, rs):
            pairs = sorted(zip(side["/"]["keys"], side["/"]["links"]), key=lambda p: p[0])
            side["/"]["keys"], side["/"]["links"] = [k for k, _ in pairs], [link for _, link in pairs]
    assert rs == py


def _h5py_root_in_creation_order(tmp_path):
    """Whether this h5py lists a root group whose creation order is tracked in that order."""
    path = str(tmp_path / "order.h5")
    with h5py.File(path, "w", track_order=True) as f:
        f.create_group("b")
        f.create_group("a")
    with h5py.File(path, "r") as f:
        return list(f.keys()) == ["b", "a"]


def test_links_paths_and_values(tmp_path):
    path = str(tmp_path / "a.h5")
    _write(path)
    with h5py.File(str(tmp_path / "other.h5"), "w") as o:
        o.create_dataset("x", data=np.arange(5))
    with _h5_rust.File(path, "r") as f:
        assert isinstance(f, _h5_rust.Group) and isinstance(f["DataSet"], _h5_rust.Group)
        assert isinstance(f.get("out", getlink=True), _h5_rust.ExternalLink)
        assert isinstance(f.get("soft", getlink=True), _h5_rust.SoftLink)
        assert "broken" not in f and f.get("broken") is None
        assert f["out"][()].tolist() == [0, 1, 2, 3, 4]
        assert f["soft"][1, 2, 3] == 1 * 600 + 2 * 30 + 3
        assert f["DataSet/ResolutionLevel 0/json"][()] == b'{"processingInformation": 1}'
        assert f["DataSet/ResolutionLevel 0/partial"].fillvalue == -7
        assert f.attrs["text"] == "a string" and isinstance(f.attrs["fixed"], np.bytes_)


def test_a_file_it_refuses_opens_with_h5py(tmp_path):
    path = str(tmp_path / "not.h5")
    with open(path, "wb") as fh:
        fh.write(b"\x89HDF\r\n\x1a\n" + b"\xff" * 100)            # an unknown superblock
    with pytest.raises(OSError):
        h5py.File(path, "r")
    with pytest.raises(OSError):
        _h5_rust.File(path, "r")


def test_backends_take_the_stand_in(tmp_path, monkeypatch):
    from micro_reader.backends import _hdf5
    monkeypatch.setenv("MICRO_READER_HDF5", "rust")
    assert _hdf5.h5py_module() is _h5_rust
    monkeypatch.setenv("MICRO_READER_HDF5", "python")
    assert _hdf5.h5py_module() is h5py
