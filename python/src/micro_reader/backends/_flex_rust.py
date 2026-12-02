"""Opera Flex plates on the Rust model (Workplan RP5, decision MR-17):
``micro_reader_core.flex_plate`` reads every ``.flex`` file's FlexXML (TIFF tag 65200)
on the Rust TIFF parser, groups them into plates by barcode, lays out the fields and
makes their metadata. This module only wraps it; the pages are read on the TIFF route
as before. The default since the speed session (decision MR-16, task MR48):
``MICRO_READER_FLEX=rust``.
"""
from __future__ import annotations

import warnings

from .._base import File
from .._errors import PlateLayoutWarning
from .._fileset import Members, PlaneImage
from .._metadata import Channel, Metadata, Quantity
from .._plate import Plate, Well, row_label, well_system
from . import flex
from . import _rust_error

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python reader
    _core = None


def available() -> bool:
    return _core is not None and hasattr(_core, "flex_plate")


def _q(v):
    return None if v is None else Quantity(float(v[0]), v[1])


class RustFlexImage(PlaneImage):
    def __init__(self, *args, facts: dict, system: str, **kwargs):
        super().__init__(*args, **kwargs)
        self._facts, self._system = facts, system

    def _read_metadata(self):
        f = self._facts
        position = {a: _q(v) for a, v in f["position"].items()}
        return Metadata(pixel_sizes={a: _q(v) for a, v in f["pixel_sizes"].items()}, position=position,
                        coordinate_system=self._system if position else None,
                        channels=tuple(Channel(name=n) for n in f["names"]))


def build(file: File, path: str, multifile: bool) -> None:
    """Fill ``_FlexFile`` *file* from the model."""
    try:
        m = _core.flex_plate(path, multifile)
    except ValueError as exc:
        raise _rust_error.error(exc) from None
    for _kind, text in m["warnings"]:
        warnings.warn(PlateLayoutWarning(text), stacklevel=5)
    plates = [Plate(name=name, row_names=tuple(row_label(r) for r in range(rows)),
                    column_names=tuple(str(k + 1) for k in range(columns)),
                    wells=tuple(Well(r, c, f"{row_label(r)}{c + 1}") for r, c in wells))
              for name, rows, columns, wells in m["plates"]]
    file._members = Members(limit=flex.OPEN_MEMBERS, pages=True)
    images = []
    try:
        for f in m["fields"]:
            planes = {tuple(k): tuple(v) for k, v in f["planes"].items()}
            dtype, unit, shape_yx = file._members.page_info(*planes[(0, 0, 0)])
            images.append(RustFlexImage(
                file._members, len(images), planes, tuple(f["shape"]) + tuple(shape_yx), dtype, f["name"], unit,
                {"plate": f["plate"], "acquisition": 0, "well": f["well"], "field": f["field"]},
                facts=f, system=well_system(plates, f["plate"], f["well"])))
    except BaseException:
        file._members.close()
        raise
    File.__init__(file, path, images, plates=plates)
