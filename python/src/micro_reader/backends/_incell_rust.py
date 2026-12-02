"""IN Cell plates on the Rust model (Workplan RP5, decision MR-17):
``micro_reader_core.incell_plate`` reads the ``.xdce`` -- the plate, the channels, the
pixel size, every ``<Image>`` -- keeps the fields with files, lays out the plate and
splits ragged fields into their parts. This module only wraps it; the planes are read
from their TIFFs as on the Python route. The default since the speed session (decision
MR-16, task MR48): ``MICRO_READER_INCELL=rust``.
"""
from __future__ import annotations

import warnings

from .._base import File
from .._errors import MissingImagesWarning, PlateLayoutWarning
from .._fileset import Members
from .._metadata import Channel, Quantity
from .._plate import Plate, Well, row_label
from . import incell
from . import _rust_error

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python reader
    _core = None

WARNINGS = {"missing": MissingImagesWarning, "layout": PlateLayoutWarning}


def available() -> bool:
    return _core is not None and hasattr(_core, "incell_plate")


def _q(v):
    return None if v is None else Quantity(float(v[0]), v[1])


def build(file: File, path: str) -> None:
    """Fill ``_InCellFile`` *file* from the model."""
    try:
        m = _core.incell_plate(path)
    except ValueError as exc:
        raise _rust_error.error(exc) from None
    file.path = path
    file._members = Members()
    for kind, text in m["warnings"]:
        if kind == "missing":
            warnings.warn(WARNINGS[kind](text), stacklevel=5)
    first = m["first"]
    dtype, unit, shape_yx = file._members.plane_info(first)
    info = {"pixel_sizes": {a: _q(v) for a, v in m["pixel_sizes"].items()},
            "channels": {k: Channel(name=n, excitation_wavelength=_q(ex), emission_wavelength=_q(em))
                         for k, (n, ex, em) in m["channels"].items()}}
    images = []

    def make(img, name, index):
        label = name if img["part"] is None else f"{name} part {img['part']}"
        index = index if img["part"] is None else {**index, "part": img["part"]}
        return incell._InCellImage(file._members, len(images), {tuple(k): v for k, v in img["planes"].items()},
                                   tuple(img["shape"]) + tuple(shape_yx), dtype, label, unit, index,
                                   readable=img["readable"], info=info, channels=list(img["channels"]),
                                   dz=img["dz"])

    for f in m["fields"]:
        index = {"plate": 0, "acquisition": 0, "well": f["well"], "field": f["field"]}
        whole = make(f["whole"], f["name"], index)
        if f["parts"]:
            whole._parts = []
            for p in f["parts"]:
                part = make(p, f["name"], index)
                part._whole = whole
                whole._parts.append(part)
        images.append(whole)
    for kind, text in m["warnings"]:
        if kind == "layout":
            warnings.warn(WARNINGS[kind](text), stacklevel=5)
    plate = Plate(name=m["name"], row_names=tuple(row_label(r) for r in range(m["rows"])),
                  column_names=tuple(str(k + 1) for k in range(m["columns"])),
                  wells=tuple(Well(r, c, f"{row_label(r)}{c + 1}") for r, c in m["wells"]))
    File.__init__(file, path, images, plates=[plate])
