"""MedScan Trestle slides (pyramidal tiled TIFF with overlapping tiles), read in Rust
(crate micro-reader-formats, module ``trestle``).

tifffile reads a Trestle file's pages but does not place its tiles: each level's tiles
overlap their neighbours by the ``OverlapsXY`` of the image description, and read as a
plain tiled TIFF the image comes out torn at every tile edge. Here each level's tiles
advance by the tile size less the overlap, later ones (row by row) covering earlier
ones, as OpenSlide places them; a level's size is the page's less its overlaps.

- Images: the slide as a pyramid of its pages, then the macro image (``<name>.Full``).
- Pixel size: XResolution / YResolution, which Trestle writes as µm per pixel.
- Where no tile lies: the ``Background Color`` of the description, else white.
"""
from __future__ import annotations

import numpy as np

from .. import _engine, _memory, _pool
from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._io import ThreadHandles
from .._metadata import Metadata, Quantity

NAME = "trestle"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the TIFF backend reads it
    _core = None

_CORE = _core is not None and hasattr(_core, "TrestleModel")


def sniff(head: bytes, path: str) -> bool:
    """A TIFF whose first page's Software starts with "MedScan" (asked of the Rust
    reader, which reads that page only)."""
    return _CORE and head[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+") and _core.trestle_is(path)


class _TrestleImage(Image):
    def __init__(self, tfile: "_TrestleFile", k: int, level: int, shape: tuple, tile: tuple, index: dict,
                 name: str = None):
        super().__init__(k, "czyxs", (1, 1) + shape + (3,), np.uint8, index=index,
                         read_unit=(1, 1) + tile + (3,))
        self._file, self._k, self._level = tfile, k, level
        self._closed = False
        if level == 0:
            if name is None:
                self._main_scan = True
                self._extra = dict(tfile._model.keys)
            else:
                self._own_name = name
            self._role = name

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this Trestle image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        fill = self._file._model.background or (255, 255, 255)
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=np.uint8)
        out[...] = np.asarray(fill, np.uint8)[block[4]]
        if block[0].start > 0 or block[1].start > 0:
            return out, 0
        eng = _engine.engine()
        if eng is None:
            raise UnsupportedFormatError(
                f"{self._file.path!r}: Trestle is read by micro-reader-core's engine, which "
                "MICRO_READER_ENGINE=0 or MICRO_READER_NO_NATIVE turned off")
        view = out[0, 0]
        level = -1 if self._k > 0 else self._level
        data, n = self._file._model.plan(level, (block[2].start, block[2].stop), (block[3].start, block[3].stop),
                                         (block[4].start, block[4].stop), list(view.strides))
        if n == 0:
            return out, 0
        rows = np.frombuffer(data, dtype=np.int64).reshape(n, _core.PLAN_COLUMNS).copy()
        rows[:, 0] = self._file._engine_files(eng)[rows[:, 0]]
        rows[:, 13] += view.__array_interface__["data"][0]
        codecs = [_engine.codec("jpeg", 1, 3), _engine.codec("jpeg", 1, 3)]
        segment = int(rows[:, 5].max() * rows[:, 6].max()) * 3
        threads = _pool.decode_threads()
        hold = min(_memory.memory_limit(), min(threads, n) * (segment + (4 << 20)))
        try:
            with _memory.reserve(hold, "Trestle tiles decoded by the read engine"):
                read = eng.read(rows, codecs, self._file._tables, out, threads)
        except (ValueError, OSError) as exc:           # the engine names the file and offset
            raise CorruptFileError(str(exc)) from exc
        return out, read

    def _read_metadata(self):
        sizes = {}
        if self._k == 0:
            mpp = self._file._model.mpp
            scale = self._file._model.levels[0][1] / self._file._model.levels[self._level][1]
            for axis, v in zip("xy", mpp):
                if v:
                    sizes[axis] = Quantity(float(v) * scale, "micrometer")
        return Metadata(pixel_sizes=sizes, channels=Metadata.unknown(1).channels)

    def _member_paths(self) -> set:
        return set(self._file._model.files)

    def close(self) -> None:
        self._closed = True


class _TrestleFile(File):
    backend = NAME
    format = "trestle"

    def __init__(self, path: str, model, resolutions: str):
        self._model = model
        self._handles = [ThreadHandles(p) for p in model.files]
        self._tables = [bytes(t) for t in model.tables()]
        self._numbers = None
        levels = [_TrestleImage(self, 0, k, (rows, cols), (th, tw),
                                {"series": 0, "resolution": k} if (k or resolutions == "all") else {"series": 0})
                  for k, (rows, cols, th, tw, _ox, _oy) in enumerate(model.levels)]
        for level in levels:
            level._resolutions = levels
        images = levels if resolutions == "all" else levels[:1]
        if model.macro_size is not None:
            rows, cols = model.macro_size
            macro = _TrestleImage(self, 1, 0, (rows, cols), (rows, cols), {"series": 1}, name="macro")
            macro._resolutions = [macro]
            images = images + [macro]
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


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _TrestleFile:  # noqa: A001 - backend protocol
    try:
        model = _core.TrestleModel(path)
    except ValueError as exc:
        text = str(exc)
        kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
        raise kind(f"{path!r}: {text.split(': ', 1)[-1]}") from None
    except OSError as exc:
        raise CorruptFileError(f"{path!r}: {exc}") from None
    return _TrestleFile(path, model, resolutions)
