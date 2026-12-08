"""The Leica model in Rust (micro_reader_core.LeicaFiles, Workplan RP3 / MR56) against the
Python reference (backends/lif.py, _lif_metadata.py) on written files: images, names,
indices, metadata, coordinate systems, mosaics and pixels.

On the Rust route (``MICRO_READER_FILE=rust``) the "rust" side is the reader crate's
``File`` and the reference the Python route's LIF reader (``micro_reader._registry.open``
with ``MICRO_READER_LIF=python``)."""
from __future__ import annotations

import uuid

import numpy as np
import pytest

import micro_reader
from micro_reader.backends import _lif_model, lif

from _lif_writer import folder, image, write_lif
from _route import RUST, python_route_only

pytestmark = pytest.mark.skipif(not _lif_model.available(), reason="micro-reader-core without LeicaFiles")

T0 = 0x1d53e3b64eca2c0
RUN = str(uuid.uuid1(node=0xeccd6d7240e6, clock_seq=0x04b5))


def _data(shape, dtype="u2"):
    return np.arange(int(np.prod(shape)), dtype=dtype).reshape(shape)


CASES = {
    "plain": [image("a", _data((2, 3, 8, 10)), "czyx")],
    "placed_session": [
        image("a", _data((1, 6, 8)), "cyx", unique_id=RUN, timestamps=[T0, T0 + 10 ** 7],
              setting={"StagePosX": 1e-4, "StagePosY": 2e-4, "SystemSerialNumber": "S1"}),
        folder("f", [image("b", _data((1, 6, 8)), "cyx", unique_id=RUN, timestamps=[T0 + 10 ** 8],
                           setting={"StagePosX": 3e-4, "StagePosY": 0.0, "SystemSerialNumber": "S1"})])],
    "tiles": [image("scan", _data((3, 6, 8)), "myx", tiles=[(0, 0, 1e-4, 0.0), (1, 0, 1.6e-4, 0.0),
                                                             (2, 0, 2.2e-4, 0.0)])],
    "tiles_flipped": [image("scan", _data((2, 6, 8)), "myx", tiles=[(0, 0, 1e-4, 0.0), (1, 0, 2e-4, 0.0)],
                            tile_flags={"FlipX": "1"})],
    "rgb": [image("rgb", _data((6, 8, 3), "u1"), "yxs", rgb=True)],
    "lengths": [image("z", _data((4, 6, 8)), "zyx", lengths={"z": -3e-6, "x": 7e-6})],
}


def _opener(mode):
    """``micro_reader.open``; on the Rust route the reference (*mode* "python") is the
    Python route's LIF reader, in conftest's native axes."""
    if RUST and mode == "python":
        from micro_reader._registry import open as python_open
        return lambda path, **kw: python_open(path, axes="native", **kw)
    return micro_reader.open


def _route(path, mode, monkeypatch, tiles="separate"):
    monkeypatch.setenv("MICRO_READER_LIF", mode)
    with _opener(mode)(path, samples="keep", tiles=tiles) as f:
        cls = type(f).__name__
        out = []
        for im in f.images:
            src = getattr(im, "source", im)
            parts = [(t[0].index, t[1], t[2]) for t in getattr(src, "tiles", [])]
            out.append((im.name, im.axes, im.shape, str(im.dtype), im.index, parts,
                        repr(im.metadata), im[...].tobytes()))
        return cls, out, repr(f.coordinate_systems)


@pytest.mark.parametrize("name", list(CASES))
def test_rust_facts_and_layouts_are_the_python_ones(tmp_path, monkeypatch, name):
    path = str(tmp_path / f"{name}.lif")
    write_lif(path, CASES[name])
    py_cls, python, py_systems = _route(path, "python", monkeypatch)
    rs_cls, rust, rs_systems = _route(path, "rust", monkeypatch)
    assert (py_cls, rs_cls) == ("_LifFile", "File" if RUST else "ModelFile")
    assert rust == python and rs_systems == py_systems


def test_a_tile_scan_composes_the_same_on_both_routes(tmp_path, monkeypatch):
    path = str(tmp_path / "tiles.lif")
    write_lif(path, CASES["tiles"])
    assert _route(path, "rust", monkeypatch, "mosaic")[1:] == _route(path, "python", monkeypatch, "mosaic")[1:]


@python_route_only("no per-format switch: the crate reads every format")
def test_rust_is_the_default_and_python_the_reference(tmp_path, monkeypatch):
    path = str(tmp_path / "a.lif")
    write_lif(path, CASES["plain"])
    monkeypatch.delenv("MICRO_READER_LIF", raising=False)
    monkeypatch.delenv("MICRO_READER_ROUTE", raising=False)
    with lif.open(path) as f:
        assert type(f).__name__ == "ModelFile"
    monkeypatch.setenv("MICRO_READER_LIF", "python")
    with lif.open(path) as f:
        assert type(f) is lif._LifFile
