"""Cellomics plates on the Rust model (Workplan RP5, decision MR-17):
``micro_reader_core.cellomics_plate`` finds the plate's ``.C01`` files and their wells,
fields and channels, lays out each plate and names what is missing;
``cellomics_plane`` inflates a plane. This module only wraps them. The default since the
speed session (decision MR-16, task MR48): ``MICRO_READER_CELLOMICS=rust``.
"""
from __future__ import annotations

import warnings

import numpy as np

from .._base import File
from .._errors import MissingImagesWarning, PlateLayoutWarning
from .._io import DecodeCache
from .._plate import Plate, Well, row_label
from . import cellomics
from . import _rust_error

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python reader
    _core = None

WARNINGS = {"missing": MissingImagesWarning, "layout": PlateLayoutWarning}


def available() -> bool:
    return _core is not None and hasattr(_core, "cellomics_plate")


def _error(exc: ValueError):
    return _rust_error.error(exc)


class RustCellomicsImage(cellomics._CellomicsImage):
    def _plane(self, c: int) -> np.ndarray:
        path = self._files[c]
        plane = self._cache.get(path)
        if plane is None:
            y, x = self.shape[3:5]
            try:
                data = _core.cellomics_plane(path, (y, x), self.dtype.itemsize == 2, self.name)
            except ValueError as exc:
                raise _error(exc) from None
            plane = np.frombuffer(data, self.dtype).reshape(y, x)
            self._cache.put(path, plane)
        return plane


def build(file: File, path: str, multifile: bool) -> None:
    """Fill ``_CellomicsFile`` *file* from the model."""
    try:
        m = _core.cellomics_plate(path, multifile)
    except ValueError as exc:
        raise _error(exc) from None
    for kind, text in m["warnings"]:
        if kind == "layout":
            warnings.warn(WARNINGS[kind](text), stacklevel=5)
    file._cache = DecodeCache(cellomics.DECODE_CACHE_BYTES)
    dtype = np.dtype("<u2" if m["sixteen"] else "u1")
    shape_yx = tuple(m["shape_yx"])
    sizes = dict(m["sizes"])
    plates = [Plate(name=name, row_names=tuple(row_label(r) for r in range(rows)),
                    column_names=tuple(str(k + 1) for k in range(columns)),
                    wells=tuple(Well(r, c, f"{row_label(r)}{c + 1}") for r, c in wells))
              for name, rows, columns, wells in m["plates"]]
    images = [RustCellomicsImage(k, list(files), shape_yx, dtype, sizes, name,
                                 {"plate": p, "acquisition": 0, "well": w, "field": f}, file._cache)
              for k, (name, p, w, f, files) in enumerate(m["fields"])]
    for kind, text in m["warnings"]:
        if kind == "missing":
            warnings.warn(WARNINGS[kind](text), stacklevel=5)
    File.__init__(file, path, images, plates=plates)
