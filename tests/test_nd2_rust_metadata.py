"""The ND2 model in Rust (micro_reader_core.Nd2Files, Workplan RP2 / MR56) against the
Python reference (backends/nd2.py, _nd2_metadata.py), on written files: images, labels,
pixel sizes, channels, positions, warnings, the stored RGB order and the frame interval
must be the same. Where the Python code fails on a value of an unexpected type (a TypeError),
the model refuses the file's metadata by name (CorruptFileError).

On the Rust route (``MICRO_READER_FILE=rust``) the "rust" side is the reader crate's
``File`` and the reference the Python route's ND2 reader (``micro_reader._registry.open``
with ``MICRO_READER_ND2=python``)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import micro_reader
from micro_reader.backends import _nd2_model, nd2

from _nd2_writer import write_nd2
from _route import RUST, python_route_only

pytestmark = pytest.mark.skipif(not _nd2_model.available(), reason="micro-reader-core without Nd2Files")

CAMERA = {"dStgLgCT11": -1.0, "dStgLgCT12": 0.0, "dStgLgCT21": 0.0, "dStgLgCT22": -1.0}
BGR = [("Blue", 0xFF0000), ("Green", 0x00FF00), ("Red", 0x0000FF)]


def _frames(n, channels=2, samples=1, dtype="u2", h=6, w=8):
    return np.arange(n * h * w * channels * samples, dtype=dtype).reshape(n, h, w, channels, samples)


def _z_text(exp):
    exp["uLoopPars"]["dZStep"] = "0.5"             # text: Python's abs() raises TypeError


def _periods_apart(exp):
    exp["uLoopPars"]["pPeriod"]["i0000000001"]["dPeriod"] = 300.0


def _avg_period(exp):
    exp["uLoopPars"]["dAvgPeriodDiff"] = 94.0


CASES = {
    "t_p_z_placed": dict(frames=_frames(12), loops=[("T", 2), ("P", 3), ("Z", 2)], picture=CAMERA,
                         point_names=["A01_0000", "A01_0001", "B02_0000"]),
    "ne_periods": dict(frames=_frames(5), loops=[("NE", 5)], ne_periods=[2, 3]),
    "ne_periods_differ": dict(frames=_frames(5), loops=[("NE", 5)], ne_periods=[2, 3],
                              edit={"NE": _periods_apart}, stamps=[0.0] * 5),
    "t_avg_period": dict(frames=_frames(3), loops=[("T", 3)], edit={"T": _avg_period},
                         stamps=[0.0] * 3),
    "invalid_position": dict(frames=_frames(4), loops=[("T", 2), ("P", 2)], valid_positions=[1, 0, 1],
                             picture=CAMERA),
    "rgb_bgr": dict(frames=_frames(3, channels=1, samples=3, dtype="u1"), loops=[("Z", 3)],
                    sample_names=BGR),
    "rgb_unstated": dict(frames=_frames(2, channels=1, samples=3, dtype="u1"), loops=[("Z", 2)]),
    "uncalibrated": dict(frames=_frames(2), loops=[("P", 2)], picture=dict(CAMERA, bCalibrated=False)),
    "singular_matrix": dict(frames=_frames(2), loops=[("P", 2)], picture=dict(CAMERA, dStgLgCT22=0.0)),
    "named_channels": dict(frames=_frames(2, channels=3), loops=[("T", 2)],
                           plane_fields={0: {"sDescription": "DAPI", "uiColor": 0xFF0000},
                                         2: {"sDescription": "", "uiColor": -1}}),
    "one_frame": dict(frames=_frames(1, channels=3), loops=[]),
    "missing_frame": dict(frames=_frames(4), loops=[("T", 4)], missing=(3,)),
    # a value of a type the Python code fails on: TypeError there, refused by name here
    "z_step_text": dict(frames=_frames(2), loops=[("Z", 2)], edit={"Z": _z_text}),
}


import _nd2_writer                                    # noqa: E402

_LOOP = _nd2_writer._loop                             # the writer's own, before any patch


def _write(tmp_path, name, monkeypatch):
    case = dict(CASES[name])
    edit = case.pop("edit", {})
    real = _LOOP

    def loop(kind, *args, **kwargs):
        exp = real(kind, *args, **kwargs)
        if kind in edit:
            edit[kind](exp)
        return exp
    monkeypatch.setattr(_nd2_writer, "_loop", loop)
    path = str(tmp_path / f"{name}.nd2")
    write_nd2(path, case.pop("frames"), case.pop("loops"), **case)
    return path


#: the class of a file the Rust model reads: the Python route's, or the Rust route's File
ON_THE_MODEL = "File" if RUST else "ModelFile"


def _opener(route):
    """``micro_reader.open``; on the Rust route the reference (*route* "python") is the
    Python route's ND2 reader, in conftest's native axes."""
    if RUST and route == "python":
        from micro_reader._registry import open as python_open
        return lambda path: python_open(path, axes="native")
    return micro_reader.open


def _label(image):
    """The image's label (naming's ``_label``; the crate's image info on the Rust route)."""
    return getattr(image, "_label", None)


def _side(route, path, monkeypatch):
    monkeypatch.setenv("MICRO_READER_ND2", route)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _opener(route)(path) as f:
            out = {"type": type(f).__name__, "systems": [s.id for s in f.coordinate_systems],
                   "images": []}
            for image in f.images:
                entry = [image.name, image.axes, image.shape, str(image.dtype), _label(image),
                         image.sample_order, image.read_unit]
                try:
                    entry.append(repr(image.metadata))
                except Exception as exc:                 # noqa: BLE001 - compared by type
                    entry.append(type(exc).__name__)
                out["images"].append(entry)
    out["warnings"] = sorted({str(w.message) for w in caught})
    return out


@pytest.mark.parametrize("name", list(CASES))
def test_rust_model_is_the_python_reader(tmp_path, name, monkeypatch):
    path = _write(tmp_path, name, monkeypatch)
    python = _side("python", path, monkeypatch)
    rust = _side("rust", path, monkeypatch)
    assert python.pop("type") != rust.pop("type") == ON_THE_MODEL
    if name == "z_step_text":
        assert [im[-1] for im in python["images"]] == ["TypeError"]
        assert [im[-1] for im in rust["images"]] == ["CorruptFileError"]
        for side in (python, rust):
            for im in side["images"]:
                im.pop()
    assert rust == python
    if name == "ne_periods_differ":
        assert any("periods of different intervals" in w for w in python["warnings"])
    if name == "t_avg_period":
        assert "94.0" in repr(python["images"][0])


def test_the_model_refuses_a_z_step_python_fails_on(tmp_path, monkeypatch):
    """A z step of text (Python's abs() raises TypeError): the metadata is refused by name."""
    from micro_reader_core import Nd2Files
    model = Nd2Files(_write(tmp_path, "z_step_text", monkeypatch))
    with pytest.raises(ValueError, match="its metadata cannot be read"):
        model.metadata(0)
    model = Nd2Files(_write(tmp_path, "t_p_z_placed", monkeypatch))
    assert model.placed() is True
    assert [im["label"] for im in model.info()["images"]] == ["A01_0000", "A01_0001", "B02_0000"]


@python_route_only("no per-format switch: the crate reads every format")
def test_rust_is_the_default_and_python_the_reference(tmp_path, monkeypatch):
    path = _write(tmp_path, "one_frame", monkeypatch)
    monkeypatch.delenv("MICRO_READER_ND2", raising=False)
    monkeypatch.delenv("MICRO_READER_ROUTE", raising=False)
    with micro_reader.open(path) as f:
        assert isinstance(f, _nd2_model.ModelFile)
    monkeypatch.setenv("MICRO_READER_ND2", "python")
    with micro_reader.open(path) as f:
        assert isinstance(f, nd2._Nd2File)
