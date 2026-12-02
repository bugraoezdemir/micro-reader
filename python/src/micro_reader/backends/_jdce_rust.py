"""ImageXpress HCS.ai (``.jdce``) plates on the Rust model (Workplan RP5, decision
MR-17): ``micro_reader_core.jdce_plate`` reads the JSON index and its CSV plane lists,
keeps the fields with files, lays out the plate and makes each field's metadata (pixel
sizes, steps, the first pixel relative to its well's centre). This module only wraps it;
the planes are read from their TIFFs as on the Python route. The default since the speed
session (decision MR-16, task MR48): ``MICRO_READER_JDCE=rust``.
"""
from __future__ import annotations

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

WARNINGS = {"missing": MissingImagesWarning, "layout": PlateLayoutWarning}


def available() -> bool:
    return _core is not None and hasattr(_core, "jdce_plate")


def _q(v):
    return None if v is None else Quantity(float(v[0]), v[1])


class RustJdceImage(PlaneImage):
    def __init__(self, *args, facts: dict, channels: tuple, system: str, **kwargs):
        super().__init__(*args, **kwargs)
        self._facts, self._channels, self._system = facts, channels, system

    def _read_metadata(self):
        position = {a: _q(v) for a, v in self._facts["position"].items()}
        return Metadata(pixel_sizes={a: _q(v) for a, v in self._facts["pixel_sizes"].items()},
                        position=position, coordinate_system=self._system if position else None,
                        channels=self._channels)


def build(file: File, path: str) -> None:
    """Fill ``_JdceFile`` *file* from the model."""
    try:
        m = _core.jdce_plate(path)
    except ValueError as exc:
        raise _rust_error.error(exc) from None
    for kind, text in m["warnings"]:
        warnings.warn(WARNINGS[kind](text), stacklevel=5)
    plates = [Plate(name=m["name"], row_names=tuple(row_label(r) for r in range(m["rows"])),
                    column_names=tuple(str(k + 1) for k in range(m["columns"])),
                    wells=tuple(Well(r, c, f"{row_label(r)}{c + 1}") for r, c in m["wells"]))]
    channels = tuple(Channel(name=n, emission_wavelength=_q(em), excitation_wavelength=_q(ex))
                     for n, em, ex in m["channels"])
    file._members = Members()
    images = []
    try:
        for f in m["fields"]:
            planes = {tuple(k): v for k, v in f["planes"].items()}
            dtype, read_unit, shape_yx = file._members.plane_info(next(iter(planes.values())))
            images.append(RustJdceImage(
                file._members, len(images), planes, tuple(m["shape"]) + tuple(shape_yx), dtype, f["name"],
                read_unit, {"plate": 0, "acquisition": 0, "well": f["well"], "field": f["field"]},
                facts=f, channels=channels, system=well_system(plates, 0, f["well"])))
    except BaseException:
        file._members.close()
        raise
    File.__init__(file, path, images, plates=plates)
