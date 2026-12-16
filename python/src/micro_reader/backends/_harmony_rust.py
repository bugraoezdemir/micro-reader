"""Harmony and Columbus plates on the Rust model (Workplan RP5, decision MR-17):
``micro_reader_core.harmony_plate`` reads the index -- the Maps, the plate, every
``<Image>`` -- keeps the fields with files (one warning for what is missing), lays out
the plate and makes each field's metadata. This module only wraps it: the planes are
read from their TIFFs as on the Python route (``_fileset.PlaneImage``). The default since
the speed session (decision MR-16, task MR48): ``MICRO_READER_HARMONY=rust``.
"""
from __future__ import annotations

import warnings

from .._base import File
from .._errors import CorruptFileError, MissingImagesWarning, PlateLayoutWarning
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
    return _core is not None and hasattr(_core, "harmony_plate")


def _q(v):
    return None if v is None else Quantity(float(v[0]), v[1])


class RustHarmonyImage(PlaneImage):
    """One field; its metadata as the model made it."""

    def __init__(self, *args, facts: dict, system: str, **kwargs):
        super().__init__(*args, **kwargs)
        self._facts, self._system = facts, system

    def _read_metadata(self):
        f = self._facts
        position = {a: _q(v) for a, v in f["position"].items()}
        return Metadata(pixel_sizes={a: _q(v) for a, v in f["pixel_sizes"].items()}, position=position,
                        coordinate_system=self._system if position else None,
                        channels=tuple(Channel(name=n, emission_wavelength=_q(em), excitation_wavelength=_q(ex))
                                       for n, em, ex in f["channels"]))

    def _read_plane_positions(self):
        from .._metadata import per_timepoint
        found = self._facts.get("timepoints") or []
        return per_timepoint(self.metadata, [{a: _q(v) for a, v in p.items()} for p in found])


def build(file: File, path: str, columbus: bool) -> None:
    """Fill ``_HarmonyFile`` *file* from the model."""
    try:
        m = _core.harmony_plate(path, columbus)
    except ValueError as exc:
        raise _rust_error.error(exc) from None
    for kind, text in m["warnings"]:
        warnings.warn(WARNINGS[kind](text), stacklevel=5)
    file.path = path
    if columbus:
        file.backend = "columbus"
    file.format = m["format"]
    pages = m["pages"]
    file._members = Members(pages=pages)
    t, c, z, ny, nx = m["shape"]
    first = m["first"]
    if pages:
        dtype, unit, got = file._members.page_info(*first)
        if tuple(got) != (ny, nx):
            raise CorruptFileError(f"{first[0]!r} page {first[1]}: {got[0]} x {got[1]}, the "
                                   f"index {path!r} says {ny} x {nx}")
    else:
        dtype, unit, _ = file._members.plane_info(first, (ny, nx))
    plates = [Plate(name=m["plate_name"], row_names=tuple(row_label(r) for r in range(m["rows"])),
                    column_names=tuple(str(k + 1) for k in range(m["columns"])),
                    wells=tuple(Well(r, col, f"{row_label(r)}{col + 1}") for r, col in m["wells"]))]
    images = []
    for f in m["fields"]:
        images.append(RustHarmonyImage(
            file._members, len(images), {tuple(k): (tuple(v) if isinstance(v, (list, tuple)) else v)
                                         for k, v in f["planes"].items()},
            (t, c, z, ny, nx), dtype, f["name"], unit,
            {"plate": 0, "acquisition": 0, "well": f["well"], "field": f["field"]},
            facts=f, system=well_system(plates, 0, f["well"])))
    File.__init__(file, path, images, plates=plates)

