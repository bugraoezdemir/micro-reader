"""CellVoyager (CV7000 / CV8000) measurements on the Rust model (Workplan RP5, decision
MR-17): ``micro_reader_core.cv7000_plate`` reads the ``.mrf``, ``.mlf`` and ``.mes``,
merges the timelines, keeps the fields with files, splits ragged fields into their
parts and makes each image's metadata. This module only wraps it; the planes are read
from their TIFFs as on the Python route. The default since the speed session (decision
MR-16, task MR48): ``MICRO_READER_CV7000=rust``.
"""
from __future__ import annotations

import os
import warnings

from .._base import File
from .._errors import MissingImagesWarning, PlateLayoutWarning
from .._fileset import Members, PlaneImage
from .._metadata import Channel, Metadata, Quantity
from .._plate import Plate, Well, row_label, well_system
from . import _rust_error

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python reader
    _core = None

WARNINGS = {"missing": MissingImagesWarning, "layout": PlateLayoutWarning, "user": UserWarning}


def available() -> bool:
    return _core is not None and hasattr(_core, "cv7000_plate")


def _q(v):
    return None if v is None else Quantity(float(v[0]), v[1])


class RustCVImage(PlaneImage):
    def __init__(self, *args, facts: dict, system: str, **kwargs):
        super().__init__(*args, **kwargs)
        self._facts, self._system = facts, system

    def _read_metadata(self):
        f = self._facts
        position = {a: _q(v) for a, v in f["position"].items()}
        return Metadata(pixel_sizes={a: _q(v) for a, v in f["pixel_sizes"].items()}, position=position,
                        coordinate_system=self._system if position else None,
                        channels=tuple(Channel(name=n, color=c, excitation_wavelength=_q(ex), emission_wavelength=_q(em))
                                       for n, c, ex, em in f["descriptions"]))


def build(file: File, path: str) -> None:
    """Fill ``_CVFile`` *file* from the model."""
    try:
        m = _core.cv7000_plate(path)
    except ValueError as exc:
        raise _rust_error.error(exc) from None
    file.path = path
    file._members = Members()
    for kind, text in m["warnings"]:
        warnings.warn(WARNINGS[kind](text), stacklevel=5)
    hint = tuple(m["shape_hint"]) if m["shape_hint"] is not None else None
    dtype, unit, shape_yx = file._members.plane_info(m["first"], hint)
    plates = [Plate(name=m["name"], row_names=tuple(row_label(r) for r in range(m["rows"])),
                    column_names=tuple(str(k + 1) for k in range(m["columns"])),
                    wells=tuple(Well(r, c, f"{row_label(r)}{c + 1}") for r, c in m["wells"]))]
    images = []

    def make(img, name, index, system):
        label = name if img["part"] is None else f"{name} part {img['part']}"
        index = index if img["part"] is None else {**index, "part": img["part"]}
        return RustCVImage(file._members, len(images), {tuple(k): v for k, v in img["planes"].items()},
                           tuple(img["shape"]) + tuple(shape_yx), dtype, label, unit, index,
                           readable=img["readable"], facts=img, system=system)

    for f in m["fields"]:
        index = {"plate": 0, "acquisition": 0, "well": f["well"], "field": f["field"]}
        system = well_system(plates, 0, f["well"])
        whole = make(f["whole"], f["name"], index, system)
        if f["parts"]:
            whole._parts = []
            for p in f["parts"]:
                part = make(p, f["name"], index, system)
                part._whole = whole
                whole._parts.append(part)
        images.append(whole)
    File.__init__(file, path, images, plates=plates)
    file._folder = os.path.dirname(os.path.abspath(path))
