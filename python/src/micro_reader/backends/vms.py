"""Hamamatsu VMS slides (``.vms``), read in Rust (crate micro-reader-formats, module
``vms``): a key file naming a grid of large JPEG files, a map file and a macro image.

- Images: the scan, its levels the JPEG grid (full resolution) and the map file, then
  the macro image (named by its role). OpenSlide also offers the grid decoded at 1/2, 1/4
  and 1/8 scale; those are not stored, and are left out here.
- Tiles: each JPEG is cut at its restart markers (one restart interval by one MCU row),
  as OpenSlide and NDPI do, the tiles' starts taken from the optimisation file where it
  is right and found by scanning otherwise.
- Pixel size: ``PhysicalWidth`` / ``PhysicalHeight`` (nm) over the full resolution's size.
- What opens: the ``.vms``. Its JPEG files are not yet parts of it: opened alone, each
  is a plain JPEG.
"""
from __future__ import annotations

import numpy as np

from .. import _engine, _memory, _pool
from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._io import ThreadHandles
from .._metadata import Metadata, Quantity
from . import _rules

NAME = "vms"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: VMS is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "VmsModel")


@_rules.rule
def sniff(head: bytes, path: str) -> bool:
    return path.lower().endswith(".vms") and b"Virtual Microscope Specimen" in head


class _VmsImage(Image):
    def __init__(self, vfile: "_VmsFile", k: int, level: int, info: dict, index: dict):
        rows, cols, tr, tc = info["levels"][level]
        super().__init__(k, "czyxs", (1, 1, rows, cols, 3), np.uint8, index=index,
                         read_unit=(1, 1, min(tr, rows), min(tc, cols), 3))
        self._file, self._k, self._level, self._info = vfile, k, level, info
        self._closed = False
        if level == 0:
            if info["name"] == "scan":
                self._main_scan = True
            else:
                self._own_name = info["name"]
            self._role = None if info["name"] == "scan" else info["name"]
            #: what micro-reader's metadata has no field for: the VMS keys
            self._extra = dict(info["keys"])

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this VMS image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        out = np.full(tuple(s.stop - s.start for s in block), 255, dtype=np.uint8)
        if block[0].start > 0 or block[1].start > 0:
            return out, 0
        eng = _engine.engine()
        if eng is None:
            raise UnsupportedFormatError(
                f"{self._file.path!r}: VMS is read by micro-reader-core's engine, which "
                "MICRO_READER_ENGINE=0 or MICRO_READER_NO_NATIVE turned off")
        view = out[0, 0]
        try:
            data, n = self._file._model.plan(self._k, self._level, (block[2].start, block[2].stop),
                                             (block[3].start, block[3].stop),
                                             (block[4].start, block[4].stop), list(view.strides))
        except ValueError as exc:
            raise CorruptFileError(f"{self._file.path!r}: {str(exc).split(': ', 1)[-1]}") from None
        if n == 0:
            return out, 0
        rows = np.frombuffer(data, dtype=np.int64).reshape(n, _core.PLAN_COLUMNS).copy()
        rows[:, 0] = self._file._engine_files(eng)[rows[:, 0]]
        rows[:, 13] += view.__array_interface__["data"][0]
        codecs = [_engine.codec("jpeg", 1, 3, jpeg_header=True), _engine.codec("jpeg", 1, 3)]
        segment = int(rows[:, 5].max() * rows[:, 6].max()) * 3
        threads = _pool.decode_threads()
        hold = min(_memory.memory_limit(), min(threads, n) * (segment + (4 << 20)))
        try:
            with _memory.reserve(hold, "VMS tiles decoded by the read engine"):
                read = eng.read(rows, codecs, self._file._tables, out, threads)
        except (ValueError, OSError) as exc:           # the engine names the file and offset
            raise CorruptFileError(str(exc)) from exc
        return out, read

    def _read_metadata(self):
        sizes = {}
        mpp = self._info["mpp"]
        if mpp and self._level >= 0:
            scale = self._info["levels"][0][1] / self._info["levels"][self._level][1]
            for axis, v in zip("xy", mpp):
                if v:
                    sizes[axis] = Quantity(float(v) * scale, "micrometer")
        return Metadata(pixel_sizes=sizes, channels=Metadata.unknown(1).channels)

    def _member_paths(self) -> set:
        return set(self._file._model.files)

    def close(self) -> None:
        self._closed = True


class _VmsFile(File):
    backend = NAME
    format = "vms"

    def __init__(self, path: str, model, resolutions: str):
        self._model = model
        self._handles = [ThreadHandles(p) for p in model.files]
        self._tables = [bytes(t) for t in model.tables()]
        self._numbers = None
        images = []
        for k, info in enumerate(model.images()):
            index = {"series": k}
            levels = [_VmsImage(self, k, lv, info, dict(index, resolution=lv) if (lv or resolutions == "all")
                                else dict(index)) for lv in range(len(info["levels"]))]
            for level in levels:
                level._resolutions = levels
            images.extend(levels if resolutions == "all" else levels[:1])
        for position, image in enumerate(images):
            image._position = position
        super().__init__(path, images)

    def _engine_files(self, eng) -> np.ndarray:
        numbers = self._numbers
        if numbers is None or numbers[0] is not eng:
            numbers = self._numbers = (eng, np.array([h.engine_file(eng) for h in self._handles], np.int64))
        return numbers[1]

    def _mosaic_levels(self, series, images):
        return None

    def close(self) -> None:
        super().close()
        for h in self._handles:
            h.close()


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _VmsFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is a Hamamatsu VMS slide, which micro-reader reads "
                                     "with micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.VmsModel(path)
    except ValueError as exc:
        text = str(exc)
        kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
        raise kind(f"{path!r}: {text.split(': ', 1)[-1]}") from None
    except OSError as exc:
        raise CorruptFileError(f"{path!r}: {exc}") from None
    return _VmsFile(path, model, resolutions)
