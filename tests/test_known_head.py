"""The head ``micro_reader.open`` reads is read once and handed to the single-file Rust
models (``_parts.head_scope`` / ``known_head``): MRC, DV and KLB parse their headers from it
instead of opening the file again (a stat, an open and a close: 0.1-0.5 ms each on NFS)."""
import os

import numpy as np
import pytest

import micro_reader
from _route import RUST
from micro_reader import _parts, _registry

core = pytest.importorskip("micro_reader_core")

from test_dv import write_dv  # noqa: E402
from test_klb import write_klb  # noqa: E402
from test_mrc import write_mrc  # noqa: E402


def _files(tmp_path):
    rng = np.random.default_rng(7)
    mrc, dv, klb = tmp_path / "a.mrc", tmp_path / "a.dv", tmp_path / "a.klb"
    write_mrc(mrc, rng.integers(0, 3000, (3, 20, 24), dtype=np.int16))
    write_dv(dv, rng.integers(0, 3000, (2, 2, 3, 16, 18), dtype=np.uint16))
    write_klb(klb, rng.integers(0, 3000, (1, 2, 5, 40, 36), dtype=np.uint16))
    return {"MrcModel": str(mrc), "DvModel": str(dv), "KlbModel": str(klb)}


def _head(path, n):
    with open(path, "rb") as fh:
        return fh.read(n), os.fstat(fh.fileno()).st_size


@pytest.mark.parametrize("cls", ["MrcModel", "DvModel", "KlbModel"])
@pytest.mark.parametrize("n", [_parts.KEPT_HEAD_BYTES, 1024, 300])
def test_a_model_from_the_head_equals_one_from_the_file(tmp_path, cls, n):
    """The head covers the header (and DV's extended header, KLB's block table), or only
    part of it: the rest is read from the file. Either way the model is the same."""
    path = _files(tmp_path)[cls]
    model = getattr(core, cls)
    head, size = _head(path, n)
    assert model(path, head, size).image() == model(path).image()


@pytest.mark.parametrize("fmt, cls", [("MRC", "MrcModel"), ("DV", "DvModel"), ("KLB", "KlbModel")])
def test_open_hands_the_head_to_the_model(tmp_path, monkeypatch, fmt, cls):
    """``micro_reader.open`` passes the head it read and the file's size; pixels as on the
    Python route. On the Rust route the crate's ``open`` reads the head once and hands it to
    the format (``read_kept_head``): no Python model is made, so only the pixels are checked."""
    path = _files(tmp_path)[cls]
    if RUST:
        with micro_reader.open(path) as f:
            rust = np.asarray(f.images[0][...])
        monkeypatch.setenv(f"MICRO_READER_{fmt}", "python")
        with _registry.open(path, axes="native") as f:
            np.testing.assert_array_equal(rust, np.asarray(f.images[0][...]))
        return
    real = getattr(core, cls)
    calls = []

    def spy(p, *given):
        calls.append(len(given))
        return real(p, *given)

    monkeypatch.setenv(f"MICRO_READER_{fmt}", "rust")
    monkeypatch.setattr(core, cls, spy)
    with micro_reader.open(path) as f:
        rust = np.asarray(f.images[0][...])
    assert calls and calls[0] == 2             # (head, size)
    monkeypatch.setenv(f"MICRO_READER_{fmt}", "python")
    with micro_reader.open(path) as f:
        np.testing.assert_array_equal(rust, np.asarray(f.images[0][...]))


def test_no_head_kept_outside_open(tmp_path):
    path = _files(tmp_path)["MrcModel"]
    _parts.read_head(path)
    assert _parts.known_head(path) is None
    with _parts.head_scope():
        head = _parts.read_head(path)
        assert len(head) == _parts.HEAD_BYTES
        kept, size = _parts.known_head(path)
        assert kept[:_parts.HEAD_BYTES] == head and size == os.path.getsize(path)
    assert _parts.known_head(path) is None
