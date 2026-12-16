"""OME companion files on the Rust model (Workplan RP5, decision MR-17):
``micro_reader_core.CompanionModel`` parses the companion -- its series, their planes'
member files and IFDs, the members' UUIDs and pages, the plates -- and ``RustCore`` gives
it the interface of ``companion.Core``, so the companion backend, a member opened on its
own, OME-TIFF plates and ScanR use it unchanged. The metadata is made by the OME logic
OME-TIFF shares (``_tiff_metadata.ome_image_metadata``), from the Rust summary of the XML
(``ome_summary``), as on the TIFF route. The default since the speed session (decision MR-16,
task MR48): ``MICRO_READER_COMPANION=rust``.
"""
from __future__ import annotations

import os
import warnings
import xml.etree.ElementTree as ET

import numpy as np

from .._errors import CompanionWarning
from . import companion
from ._tiff_metadata import _RustImage
from . import _rust_error

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python reader
    _core = None


def available() -> bool:
    return _core is not None and hasattr(_core, "CompanionModel")


class _Root:
    """What the backends ask of the OME root: its UUID."""

    def __init__(self, uuid):
        self._uuid = uuid

    def get(self, name, default=None):
        return self._uuid if name == "UUID" and self._uuid is not None else default


class RustSeries(companion._Series):
    """A series of the Rust model; ``element`` is the Rust summary of its OME Image (or,
    when the summary is refused, the ElementTree element)."""

    def __init__(self, info: dict, element, members: list, annotations):
        dtype = np.dtype(info["dtype"]) if info["dtype"] else None
        super().__init__(info["number"], element, info["name"], dict(info["sizes"]), info["order"], dtype,
                         info["samples"])
        self.planes = {tuple(k): (members[m], ifd) for k, (m, ifd) in info["planes"].items()}
        self._attrs = info["plane_attrs"]
        self._annotations = annotations

    def plane_elements(self) -> list:
        return self._attrs

    def plane_at(self, plane: tuple):
        with self._lock:
            if self._plane_at is None:
                self._plane_at = {(int(a.get("TheT", 0)), int(a.get("TheC", 0)), int(a.get("TheZ", 0))): a
                                  for a in self._attrs}
            return self._plane_at.get(tuple(plane))

    def annotations(self, core) -> dict:
        if self._annotations is not None:
            return self._annotations
        return super().annotations(core)


class RustCore(companion.Core):
    def __init__(self, path: str, own_planes: bool = False):              # noqa: D107 - Core's
        self.path = path
        self.own_planes = own_planes
        try:
            model = _core.CompanionModel(path, own_planes)
        except ValueError as exc:
            raise _rust_error.error(exc) from None
        if model.fallback is not None:
            declared, where, used = model.fallback
            warnings.warn(CompanionWarning(
                f"{path!r}: its XML declares {declared!r} but its bytes are not ({where}); read "
                f"as {used!r}"), stacklevel=5)
        self._model = model
        self.uuid = model.uuid
        self.folder = os.path.dirname(os.path.abspath(path))
        summary = _core.ome_summary(model.xml) if hasattr(_core, "ome_summary") else None
        if summary is not None:
            images, annotations = summary
            elements = [_RustImage(refs, pixels, attrs, well) for _starts, refs, pixels, attrs, well in images]
            self.root = _Root(model.uuid)
        else:                                          # the summary refused: ElementTree's elements
            self.root = ET.fromstring(model.xml)
            elements = [e for e in self.root if companion._local(e.tag) == "Image"]
            annotations = None
        members = list(model.members)
        self.series = [RustSeries(info, elements[info["number"]], members, annotations)
                       for info in model.series()]
        self.member_uuid = dict(zip(members, model.member_uuid))
        self.member_pages = {m: [(self.series[s], tuple(plane), ifd) for s, plane, ifd in pages]
                             for m, pages in zip(members, model.member_pages)}
        self.moved = list(model.moved)
        self.by_uuid = {u: p for p, u in self.member_uuid.items() if u}
        self.by_path = {os.path.normcase(os.path.abspath(p)): p for p in self.member_pages}

    def plates(self) -> list:
        try:
            found = self._model.plates()
        except ValueError as exc:
            raise _rust_error.error(exc) from None
        return [{**p, "wells": set(map(tuple, p["wells"])), "places": {n: tuple(at) for n, at in p["places"].items()}}
                for p in found]

