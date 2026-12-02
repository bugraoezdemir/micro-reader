"""scanR plates on the Rust model (Workplan RP5, decision MR-17):
``micro_reader_core.scanr_plate`` reads the descriptor and either plans the plate of its
OME companion (``data/metadata.ome.xml``: wells and fields from the images' file names)
or, for an older plate, makes the whole plate from the descriptor, the data file names
and the acquisition log. This module only wraps it; the companion is read as every
companion (``MICRO_READER_COMPANION`` picks its route), the planes on the TIFF route, and
whether 16-bit pixels carry a stored top bit is seen on the first plane, as before.
The default since the speed session (decision MR-16, task MR48): ``MICRO_READER_SCANR=rust``.
"""
from __future__ import annotations

import os
import warnings

from .._base import File
from .._errors import MissingImagesWarning, PlateLayoutWarning, StoredValuesWarning
from .._fileset import Members
from .._metadata import Quantity, quantity
from .._plate import Plate, Well, row_label
from . import scanr
from .companion import _CompanionFile
from . import _rust_error

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python reader
    _core = None

WARNINGS = {"missing": MissingImagesWarning, "layout": PlateLayoutWarning}


def _descriptor(text: str) -> bool:
    """Whether a layout warning is the descriptor's (``_layout_of``), not the plate's."""
    return "the descriptor gives no plate format" in text or "but its description says" in text


def available() -> bool:
    return _core is not None and hasattr(_core, "scanr_plate")


class RustScanrFile(_CompanionFile):
    backend = scanr.NAME
    format = "scanr"


class RustOldScanrFile(scanr._OldScanrFile):
    def __init__(self, path: str, m: dict):             # noqa: D107 - the model's plate
        self.path = path
        # in the Python reader's order: the descriptor's layout, the missing fields, the
        # stored top bit, then the plate's layout (``layout``)
        warned = [(k, t) for k, t in m["warnings"]]
        for kind, text in warned:
            if kind == "layout" and _descriptor(text):
                warnings.warn(WARNINGS[kind](text), stacklevel=4)
        self._members = Members()
        first = m["first"]
        dtype, unit, shape_yx = self._members.plane_info(first)
        for kind, text in warned:
            if kind == "missing":
                warnings.warn(WARNINGS[kind](text), stacklevel=4)
        flagged = scanr._flagged(first, dtype)
        if flagged:
            warnings.warn(StoredValuesWarning(
                f"{path!r}: the plate's pixels are 12-bit values stored with the top bit set "
                f"(0x8000 + value, e.g. {os.path.basename(first)!r}); read without it, as the "
                "measured values"), stacklevel=3)
        size = m["pixel_size"]
        sizes = {a: quantity(size, "micrometer") for a in "xy"} if size else {}
        images = []
        for f in m["fields"]:
            position = {a: Quantity(float(v[0]), v[1]) for a, v in f["position"].items()}
            images.append(scanr._OldScanrImage(
                self._members, len(images), {tuple(k): v for k, v in f["planes"].items()},
                tuple(m["shape"]) + tuple(shape_yx), dtype, f["name"], unit,
                {"plate": 0, "acquisition": 0, "well": f["well"], "field": f["field"]},
                sizes=sizes, channels=list(m["channels"]), position=position, flagged=flagged))
        self._placed = any(image._stage for image in images)
        for kind, text in warned:
            if kind == "layout" and not _descriptor(text):
                warnings.warn(WARNINGS[kind](text), stacklevel=4)
        plate = Plate(name=m["name"], row_names=tuple(row_label(r) for r in range(m["rows"])),
                      column_names=tuple(str(k + 1) for k in range(m["columns"])),
                      wells=tuple(Well(r, c, f"{row_label(r)}{c + 1}") for r, c in m["wells"]))
        File.__init__(self, path, images, plates=[plate])


def open_file(path: str):
    """``scanr.open`` on the Rust model."""
    try:
        m = _core.scanr_plate(path)
    except ValueError as exc:
        raise _rust_error.error(exc) from None
    if m["kind"] == "companion":
        plan = dict(m["plan"])
        plan["wells"] = set(map(tuple, plan["wells"]))
        plan["places"] = {n: tuple(at) for n, at in plan["places"].items()}
        return RustScanrFile(path, plates=True, companion=m["companion"], plan=[plan])
    return RustOldScanrFile(path, m)
