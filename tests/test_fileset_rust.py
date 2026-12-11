"""File sets on the Rust plane set (micro_reader_core.PlaneSet, crate micro-reader-formats
``tiff::fileset``; Workplan MR56 stage 4) against the Python path: companion sets of one
plane per file and of multi-page members, missing members, the companion's checks of its
members (UUIDs, page sizes) with the same errors, regions across members, read_many.

On the Rust route (``MICRO_READER_FILE=rust``) the "rust" side is the reader crate's
``File`` (which reads every set on the plane set) and the reference the Python route's
file sets (``micro_reader._registry.open`` with ``MICRO_READER_TIFF=python``)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

import micro_reader                                                  # noqa: E402
from micro_reader import _fileset                                    # noqa: E402
from micro_reader.backends import _tiff_rust                         # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_companion import _write                                    # noqa: E402
from _route import RUST                                              # noqa: E402

pytestmark = pytest.mark.skipif(not _tiff_rust.available() or not hasattr(_tiff_rust._core, "PlaneSet"),
                                reason="micro-reader-core without PlaneSet")


def _opener(route):
    """``micro_reader.open``; on the Rust route the reference (*route* "python") is the
    Python route's file sets, in conftest's native axes."""
    if RUST and route == "python":
        from micro_reader._registry import open as python_open
        return lambda path, **kw: python_open(path, **{"axes": "native", **kw})
    return micro_reader.open


@pytest.fixture
def counted(monkeypatch):
    """How many plane-image reads ran on the Rust plane set (on the Rust route every read
    is the crate's: counted once)."""
    if RUST:
        return {"rust": 1}
    seen = {"rust": 0}
    read = _fileset.PlaneImage._rust_read

    def counting(self, block):
        found = read(self, block)
        seen["rust"] += found is not None
        return found
    monkeypatch.setattr(_fileset.PlaneImage, "_rust_read", counting)
    return seen


def _both(path, monkeypatch, read):
    """*read(file)* on the Python path and on the Rust route: (python, rust)."""
    out = []
    for route in ("python", "rust"):
        monkeypatch.setenv("MICRO_READER_TIFF", route)
        with _opener(route)(path) as f:
            out.append(read(f))
    return out


@pytest.mark.parametrize("layout", ["planes", "stacks"])
def test_a_set_reads_the_same(tmp_path, monkeypatch, counted, layout):
    path, _data = _write(str(tmp_path), layout=layout, images=2)

    def read(f):
        return [(im.shape, str(im.dtype), np.asarray(im[...]), np.asarray(im[1, :, 1:3, 3:17, 5:21]))
                for im in f.images]
    a, b = _both(path, monkeypatch, read)
    assert counted["rust"] > 0
    for x, y in zip(a, b):
        assert x[:2] == y[:2]
        np.testing.assert_array_equal(x[2], y[2])
        np.testing.assert_array_equal(x[3], y[3])


def test_missing_members_read_as_zeros(tmp_path, monkeypatch, counted):
    path, _data = _write(str(tmp_path), images=1, layout="stacks", skip={(0, 1)})
    with pytest.warns(micro_reader.MissingImagesWarning):
        a, b = _both(path, monkeypatch, lambda f: np.asarray(f.images[0][...]))
    np.testing.assert_array_equal(a, b)
    assert not b[1].any() and counted["rust"] > 0


def test_a_member_carrying_the_companions_uuid_belongs_alike(tmp_path, monkeypatch, counted):
    """Yokogawa CQ1 writes its MIP and Sum projections' TIFFs with the companion's
    own XML inside (its UUID) and lists another UUID for them: both routes read them."""
    path, data = _write(str(tmp_path), own="companion", points_to=None)
    a, b = _both(path, monkeypatch, lambda f: np.asarray(f.images[0][...]))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(b[0, 1, 2], data[(0, 0, 1, 2)])
    assert counted["rust"] > 0


@pytest.mark.parametrize("kwargs, error, words", [
    (dict(own="other", points_to=None), micro_reader.CorruptFileError, "is not part of the set"),
    (dict(member_shape=(20, 25)), micro_reader.CorruptFileError, "expects"),
])
def test_the_companions_checks_fail_alike(tmp_path, monkeypatch, kwargs, error, words):
    path, _data = _write(str(tmp_path), **kwargs)
    found = []
    for route in ("python", "rust"):
        monkeypatch.setenv("MICRO_READER_TIFF", route)
        with pytest.raises(error, match=words) as e:
            _opener(route)(path)
        found.append((type(e.value), str(e.value)))
    assert found[0] == found[1]


def test_read_many_across_members(tmp_path, monkeypatch):
    path, data = _write(str(tmp_path), layout="planes")
    monkeypatch.setenv("MICRO_READER_TIFF", "rust")
    with micro_reader.open(path) as f:
        im = f.images[0]
        out = np.zeros((2, 3, 10, 12), im.dtype)
        micro_reader.read_many([(im, (0, c, slice(None), slice(5, 15), slice(2, 14)), out[c]) for c in range(2)])
    for c in range(2):
        for z in range(3):
            np.testing.assert_array_equal(out[c, z], data[(0, 0, c, z)][5:15, 2:14])


@pytest.mark.parametrize("wrong", [None, "larger", "float", "rgb"])
def test_check_members_asks_the_plane_set(tmp_path, monkeypatch, wrong):
    """``File.check_members`` on the Rust route: the plane set checks each member, none
    opens in Python, and the count and the error are the Python path's."""
    import test_metaxpress as mx
    htd, _data = mx._write(str(tmp_path), wells=[(0, 0)], sites=[[True, True]])
    if wrong:
        tifffile.imwrite(os.path.join(str(tmp_path), f"{mx.STEM}_A01_s2_w2.TIF"),
                         {"larger": np.zeros((2 * mx.Y, mx.X), "u2"), "float": np.full((mx.Y, mx.X), 0.5, "f4"),
                          "rgb": np.zeros((mx.Y, mx.X, 3), "u1")}[wrong])
    opened = {"n": 0}
    acquire = _fileset.Members.acquire

    def counting(self, path):
        opened["n"] += 1
        return acquire(self, path)
    monkeypatch.setattr(_fileset.Members, "acquire", counting)
    found = []
    for route in ("python", "rust"):
        monkeypatch.setenv("MICRO_READER_TIFF", route)
        opened["n"] = 0
        with _opener(route)(htd) as f:
            try:
                found.append(f.check_members())
            except micro_reader.CorruptFileError as exc:
                found.append(str(exc))
        if route == "python":
            assert opened["n"] > 0
    assert opened["n"] == 0                                  # the Rust route opened none in Python
    assert found[0] == found[1]
    assert found[0] == 4 if wrong is None else "1 of 4 member files" in found[0]
