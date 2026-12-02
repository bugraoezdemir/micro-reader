"""Abberior / Imspector OBF files (``.obf``; ``.msr`` files in OBF form), read in Rust
(crate micro-reader-formats, module ``obf``; the layout as Bio-Formats' OBFReader).

- Images: one per stack (``series``), named by the stack. Stacks micro-reader does not
  read (lifetime histograms; dimensions whose labels are not X, Y, Z, T or C) are left
  out with a warning.
- Axes: the stack's dimensions by their labels, in the stored order (the first, X,
  fastest): e.g. ``tzyx``.
- Values: zlib-compressed or raw stacks, also chunked (stack version 6) and with flush
  points; samples an acquisition stopped before writing read as 0 (with a warning).
- Pixel size: length / size per dimension in its SI unit (metres as micrometres,
  seconds).
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, MissingImagesWarning, UnsupportedFormatError
from .._metadata import Metadata, quantity

NAME = "obf"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: OBF is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "ObfModel")


def sniff(head: bytes, path: str) -> bool:
    """An OBF file by its ``OMAS_BF`` header."""
    return _CORE and _core.obf_is(head[:16])


def _error(path, exc):
    text = str(exc)
    kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
    while text.startswith(("unsupported: ", "malformed: ", "truncated: ", "io: ")):   # Rust marks unsupported twice
        text = text.split(": ", 1)[1]
    return kind(text if text.startswith(repr(path)) else f"{path!r}: {text}")


class _ObfImage(Image):
    def __init__(self, ofile: "_ObfFile", k: int, stack: dict):
        dims = [(a, int(n)) for a, n in zip(stack["axes"], stack["sizes"]) if a != "-"]
        axes = "".join(a for a, _ in reversed(dims))
        shape = tuple(n for _, n in reversed(dims))
        super().__init__(k, axes, shape, np.dtype(stack["dtype"]), name=stack["name"], index={"series": k})
        self._file, self._k, self._stack = ofile, k, stack
        self._own_name = stack["name"] or None           # the stack's name (naming rule 2)
        self._closed = False
        self._plane = shape[-1] * shape[-2] * self.dtype.itemsize
        self._extra = {key: stack[key] for key in ("labels", "lengths", "offsets", "compressed", "version",
                                                   "samples_written", "description")}

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this OBF image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        outer, ys, xs = block[:-2], block[-2], block[-1]
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        nx = self.shape[-1]
        whole = (ys.stop - ys.start, xs.stop - xs.start) == self.shape[-2:]
        if whole and outer and all((s.stop - s.start) == n for s, n in zip(outer[1:], self.shape[1:-2])):
            # whole planes, the outer axes but the first full: one run of planes, one read
            per = int(np.prod(self.shape[1:-2], dtype=np.int64))
            try:
                self._file._model.read(self._k, outer[0].start * per * self._plane, out.reshape(-1).view(np.uint8))
            except (ValueError, OSError) as exc:
                raise _error(self._file.path, exc) from None
            return out, out.nbytes
        rows = np.empty((ys.stop - ys.start, nx), dtype=self.dtype)
        # plane number of an outer index: the outer axes in C order (the first stored
        # dimension after Y is the fastest of them)
        strides = np.cumprod((1,) + self.shape[:-2][::-1][:-1], dtype=np.int64)[::-1] if outer else ()
        for idx in itertools.product(*(range(s.start, s.stop) for s in outer)):
            plane = int(sum(i * st for i, st in zip(idx, strides)))
            start = plane * self._plane + ys.start * nx * self.dtype.itemsize
            try:
                self._file._model.read(self._k, start, rows.reshape(-1).view(np.uint8))
            except (ValueError, OSError) as exc:
                raise _error(self._file.path, exc) from None
            out[tuple(i - s.start for i, s in zip(idx, outer))] = rows[:, xs]
        return out, out.nbytes

    def _read_metadata(self):
        sizes = {}
        for axis, (value, unit) in self._stack["sizes_per_axis"].items():
            if axis in self.axes and self.shape[self.axes.index(axis)] > 1 or axis in "xy":
                q = quantity(value, unit)
                if q is not None:
                    sizes[axis] = q
        n = self.shape[self.axes.index("c")] if "c" in self.axes else 1
        return Metadata(pixel_sizes=sizes, channels=Metadata.unknown(n).channels)

    def close(self) -> None:
        self._closed = True


class _ObfFile(File):
    backend = NAME
    format = "obf"

    def __init__(self, path: str, model):
        self._model = model
        info = model.info()
        for why in info["skipped"]:
            warnings.warn(MissingImagesWarning(f"a stack is left out: {why}"), stacklevel=4)
        for s in info["stacks"]:
            total = int(np.prod(s["sizes"], dtype=np.int64))
            if s["samples_written"] < total:
                warnings.warn(MissingImagesWarning(
                    f"{path!r}: stack {s['name']!r} holds {s['samples_written']} of its {total} samples "
                    "(an acquisition stopped early?): the others read as 0"), stacklevel=4)
        super().__init__(path, [_ObfImage(self, k, s) for k, s in enumerate(info["stacks"])])

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _ObfFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is an OBF file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.ObfModel(path)
    except (ValueError, OSError) as exc:
        raise _error(path, exc) from None
    return _ObfFile(path, model)
