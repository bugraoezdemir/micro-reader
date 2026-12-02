"""DICOM whole-slide images (VL Whole Slide Microscopy Image), read in Rust.

The first format micro-reader reads through its Rust model (Workplan WP20 and
WP18, task DCM4): micro-reader-core parses the files and builds the images,
levels, metadata and positions (crate micro-reader-formats, module
``dicom::slide``), and plans every read for the engine. This module only wraps
that model in micro-reader's File and Image.

- What opens (decision DCM-7 = a): a folder opens every whole-slide series in
  it and one level down; a DICOMDIR the series of the instances it lists; one
  instance the series it belongs to.
- Images: per series its main pyramid, its extended-focus pyramid (DCM-5 = a,
  named "extended focus"), then its label, overview, macro, thumbnail and map
  images, named by their role.
- Coordinates (DCM-6 = a): one slide system per Frame of Reference; an image
  turned or mirrored on the slide has an affine edge into it
  (``File.coordinate_transformations``), in millimetres, the file's unit. The
  first pixel's recorded slide position is ``metadata.stage_position``: whether
  DICOM means its corner or its centre is not verified yet (Workplan DCM6).
- Metadata (DCM-8 = a): nothing the de-identification profile lists, except UIDs.
  What has no field in micro-reader's metadata yet (UIDs, transfer syntaxes, the
  specimen-label flags of DCM-9) is in the image's ``_extra`` dict, and the role
  in ``_role``, until image roles are public (Workplan MR2).
"""
from __future__ import annotations

import logging
import os
import warnings
from typing import Optional

import numpy as np

from .. import _engine, _memory, _parts, _pool
from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._io import ThreadHandles
from .._metadata import Channel, Metadata, Quantity
from . import _rules

NAME = "dicom"
log = logging.getLogger(__name__)

try:
    import micro_reader_core as _core
except ImportError:                                   # not installed: DICOM is refused
    _core = None

_DICOM_CORE = _core is not None and hasattr(_core, "dicom_open")


def _need_core(path: str) -> None:
    if not _DICOM_CORE:
        raise UnsupportedFormatError(
            f"{path!r} is DICOM, which micro-reader reads with micro-reader-core "
            "(pip install micro-reader-core>=0.0.2)")


@_rules.rule
def sniff(head: bytes, path: str) -> bool:
    """Any DICOM file with a preamble: whole-slide images open, the others are
    refused by name (they come with Workplan DCM7)."""
    return len(head) >= 132 and head[128:132] == b"DICM"


def sniff_folder(path: str) -> bool:
    return _DICOM_CORE and _core.dicom_holds_slides(path)


@_rules.rule
def may_own(folder: str, name: str, folders) -> bool:
    """For ``group_files``, without reading: names DICOM files carry (``.dcm``, no
    extension at all as 3DHISTECH writes them, DICOMDIR)."""
    low = name.lower()
    return low.endswith(".dcm") or "." not in low


#: the last folder whose series main files were asked for: (folder, mtime) -> {path: main}
_mains: dict = {}


def owner(path: str, head):
    """A whole-slide instance other than its series' first file is a part of that
    series, so every instance opens it (DCM-7 = a) and ``group_files`` lists one
    group per series; a folder holding whole-slide instances (or a DICOMDIR) is a
    dataset of its own."""
    if not _DICOM_CORE:
        return None
    if head is None:                                   # a folder
        if os.path.isdir(path) and _core.dicom_holds_slides(path):
            return _parts.Part(path, path)
        return None
    if not _core.dicom_is_slide_head(head):
        return None
    folder = os.path.dirname(os.path.abspath(path))
    try:
        key = (folder, os.stat(folder).st_mtime_ns)
    except OSError:
        return None
    known = _mains.get(key)
    if known is None:
        _mains.clear()
        known = _mains[key] = {}
    own = os.path.normcase(os.path.abspath(path))
    if own not in known:
        try:
            main = _core.dicom_series_main(path)
        except ValueError:                             # unreadable: opened alone, and refused there
            main = None
        known[own] = main
    main = known[own]
    if main is None or os.path.normcase(os.path.abspath(main)) == own:
        return None
    return _parts.Part(main, main)


def _quantity(pair) -> Optional[Quantity]:
    return None if pair is None else Quantity(float(pair[0]), pair[1])


class _DicomImage(Image):
    """One resolution level of one image of the model."""

    def __init__(self, dfile: "_DicomFile", k: int, level: int, info: dict, index: dict):
        lv = info["levels"][level]
        tile = tuple(lv["tile"])
        samples = info["axes"].endswith("s")
        unit = (1, 1) + tile + ((lv["shape"][4],) if samples else ())
        super().__init__(k, info["axes"], lv["shape"], info["dtype"], index=index, read_unit=unit)
        self._file, self._k, self._level, self._info = dfile, k, level, info
        self._codecs = None
        self._closed = False
        if level == 0:
            if info.get("main_scan"):
                self._main_scan = True
            elif info.get("own_name"):
                self._own_name = info["own_name"]
            #: until image roles are public (MR2): "label", "overview", ... or None
            self._role = info.get("role")
            #: what micro-reader's metadata has no field for yet (DCM-8, DCM-9)
            self._extra = dict(info["metadata"]["extra"])

    def _engine_codecs(self) -> list:
        if self._codecs is None:
            self._codecs = [_engine.codec(c["kind"], c["itemsize"], c["samples"],
                                          colour=c["colour"], big_endian=c["big_endian"])
                            for c in self._info["levels"][self._level]["codecs"]]
        return self._codecs

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this DICOM image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        eng = _engine.engine()
        if eng is None:
            raise UnsupportedFormatError(
                f"{self._file.path!r}: DICOM is read by micro-reader-core's engine, which "
                "MICRO_READER_ENGINE=0 or MICRO_READER_NO_NATIVE turned off")
        samples = len(block) == 5
        region = [(s.start, s.stop) for s in block[:4]] + [(block[4].start, block[4].stop) if samples else (0, 1)]
        strides = list(out.strides[:4]) + [out.strides[4] if samples else out.itemsize]
        data, n, missing = self._file._model.plan(self._k, self._level, region, strides)
        if missing:
            out[...] = 0                               # tiles not stored read as 0
        if n == 0:
            return out, 0
        rows = np.frombuffer(data, dtype=np.int64).reshape(n, _core.PLAN_COLUMNS).copy()
        rows[:, 0] = self._file._engine_files(eng)[rows[:, 0]]
        rows[:, 13] += out.__array_interface__["data"][0]
        tile = self._info["levels"][self._level]["tile"]
        segment = tile[0] * tile[1] * (block[4].stop if samples else 1) * self.dtype.itemsize
        threads = _pool.decode_threads()
        hold = min(_memory.memory_limit(), min(threads, n) * (segment + (4 << 20)))
        try:
            with _memory.reserve(hold, "DICOM tiles decoded by the read engine"):
                read = eng.read(rows, self._engine_codecs(), [], out, threads)
        except (ValueError, OSError) as exc:           # the engine names the file and offset
            raise CorruptFileError(str(exc)) from exc
        return out, read

    def _read_metadata(self):
        md = self._info["metadata"]
        channels = tuple(Channel(name=c["name"], color=c["color"],
                                 emission_wavelength=_quantity(c["emission"]),
                                 excitation_wavelength=_quantity(c["excitation"]))
                         for c in md["channels"])
        system = md["coordinate_system"]
        return Metadata(
            pixel_sizes={a: _quantity(q) for a, q in md["pixel_sizes"].items()},
            position={a: _quantity(q) for a, q in md["position"].items()} if system is not None else {},
            coordinate_system=self._file._system_ids[system] if system is not None else None,
            channels=channels or Metadata.unknown(1).channels,
            stage_position={a: _quantity(q) for a, q in md["stage_position"].items()})

    def _member_paths(self) -> set:
        return set(self._file._model.files)

    def close(self) -> None:
        self._closed = True


class _DicomFile(File):
    backend = NAME
    format = "dicom-wsi"

    def __init__(self, model, resolutions: str):
        from .._spatial import system_id
        self._model = model
        self._handles = [ThreadHandles(p) for p in model.files]
        self._numbers = None
        n = len(model.systems)
        self._system_ids = [system_id("slide") if n == 1 else system_id("slide", str(k + 1))
                            for k in range(n)]
        self._edges = {}
        images = []
        for k, info in enumerate(model.images()):
            base_index = dict(info["index"])
            levels = [_DicomImage(self, k, lv, info,
                                  dict(base_index, resolution=lv) if (lv or resolutions == "all")
                                  else dict(base_index))
                      for lv in range(len(info["levels"]))]
            for level in levels:
                level._resolutions = levels
            self._edges[id(levels[0])] = info["edges"]
            images.extend(levels if resolutions == "all" else levels[:1])
        for position, image in enumerate(images):
            image._position = position
        super().__init__(model.path, images)
        for w in model.warnings:
            warnings.warn(UserWarning(w), stacklevel=4)
        for note in model.notes:
            log.debug("DICOM: left out %s", note)

    def _engine_files(self, eng) -> np.ndarray:
        numbers = self._numbers
        if numbers is None or numbers[0] is not eng:
            numbers = self._numbers = (eng, np.array([h.engine_file(eng) for h in self._handles], np.int64))
        return numbers[1]

    def _declare_coordinate_systems(self):
        from .._spatial import CoordinateSystem
        return tuple(CoordinateSystem(s) for s in self._system_ids)

    def _declare_coordinate_transformations(self):
        from .._spatial import image_key
        from .bdv import _edge
        out, seen = [], set()
        for image in self.images:
            native = getattr(image, "source", image)
            edges = self._edges.get(id(native.resolutions[0]))
            key = image_key(image)
            if not edges or key in seen:
                continue
            seen.add(key)
            for e in edges:
                edge = _edge(np.array(e["matrix"] + [[0.0, 0.0, 0.0, 1.0]]), image.axes, key,
                             self._system_ids[e["system"]])
                if edge is not None:
                    out.append(edge)
        return tuple(out)

    def _mosaic_levels(self, series, images):
        return None

    def close(self) -> None:
        super().close()
        for h in self._handles:
            h.close()


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _DicomFile:  # noqa: A001 - backend protocol
    _need_core(path)
    if tiles == "mosaic":
        pass                                           # slide tiles are storage: read stitched either way
    try:
        model = _core.dicom_open(path)
    except _core.DicomParseError as exc:
        kind = getattr(exc, "kind", "")
        if kind == "unsupported":
            raise UnsupportedFormatError(str(exc)) from None
        raise CorruptFileError(str(exc)) from None
    return _DicomFile(model, resolutions)
