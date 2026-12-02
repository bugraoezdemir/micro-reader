"""MetaXpress plates on the Rust model (Workplan RP5, decision MR-17):
``micro_reader_core.metaxpress_plate`` reads the ``.HTD``, finds the plate's TIFFs in
its ``TimePoint_`` / ``ZStep_`` folders, keeps the sites with files and lays out the
plate. This module only wraps it; the planes and their pixel sizes are read from the
TIFFs as on the Python route. The default since the speed session (decision MR-16, task
MR48): ``MICRO_READER_METAXPRESS=rust``.
"""
from __future__ import annotations

import warnings

from .._base import File
from .._errors import MissingImagesWarning, PlateLayoutWarning
from .._fileset import Members
from .._plate import Plate, Well, row_label
from . import metaxpress
from . import _rust_error

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python reader
    _core = None

WARNINGS = {"missing": MissingImagesWarning, "layout": PlateLayoutWarning}


def available() -> bool:
    return _core is not None and hasattr(_core, "metaxpress_plate")


def build(file: File, path: str) -> None:
    """Fill ``_MetaXpressFile`` *file* from the model."""
    try:
        m = _core.metaxpress_plate(path)
    except ValueError as exc:
        raise _rust_error.error(exc) from None
    file.path = path
    file._members = Members()
    for kind, text in m["warnings"]:
        if kind == "missing":
            warnings.warn(WARNINGS[kind](text), stacklevel=5)
    first = m["first"]
    dtype, unit, shape_yx = file._members.plane_info(first)
    shape = tuple(m["shape"]) + tuple(shape_yx)
    names = list(m["channel_names"])
    images = [metaxpress._MetaXpressImage(
        file._members, k, {tuple(p): f for p, f in planes.items()}, shape, dtype, name, unit,
        {"plate": 0, "acquisition": 0, "well": well, "field": field}, channel_names=names, first=first)
        for k, (name, well, field, planes) in enumerate(m["fields"])]
    for kind, text in m["warnings"]:
        if kind == "layout":
            warnings.warn(WARNINGS[kind](text), stacklevel=5)
    plate = Plate(name=m["name"], row_names=tuple(row_label(r) for r in range(m["rows"])),
                  column_names=tuple(str(k + 1) for k in range(m["columns"])),
                  wells=tuple(Well(r, c, f"{row_label(r)}{c + 1}") for r, c in m["wells"]))
    File.__init__(file, path, images, plates=[plate])
