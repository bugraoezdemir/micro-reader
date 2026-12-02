"""KLB on the Rust model (Workplan RP6, decision MR-17): ``micro_reader_core.KlbModel``
reads the header and the block table, makes the pixel sizes and does the reads: the blocks
a read touches are read and decoded (bzip2 and zlib in micro-reader-codecs) on Rust's
threads without the GIL, kept in its block cache (the Python reader's size) and put into
place. This module reserves the memory the blocks not cached need, as the Python reader
does per block. The default since the speed session (decision MR-16, task MR48):
``MICRO_READER_KLB=rust``.
"""
from __future__ import annotations

import os

import numpy as np

from .. import _memory
from .._base import Image
from .._metadata import Channel, Metadata, Quantity
from . import klb
from . import _rust_error

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python reader
    _core = None


def available() -> bool:
    return _core is not None and hasattr(_core, "KlbModel")


class RustKlbImage(Image):
    """The whole file: axes 'tczyx', one read unit per block."""

    def __init__(self, path: str, model, image: dict):
        shape, block = tuple(int(n) for n in image["shape"]), tuple(int(n) for n in image["block"])
        super().__init__(0, "tczyx", shape, np.dtype(image["dtype"]), name=os.path.basename(path),
                         read_unit=block)
        self._path, self._model = path, model
        self._file_dtype = np.dtype(image["dtype"]).newbyteorder("<")
        self._compression = int(image["compression"])
        self._sizes = {a: Quantity(float(v), u) for a, (v, u) in image["sizes"].items()}
        self._block_bytes = int(np.prod(block, dtype=np.int64)) * self._file_dtype.itemsize
        self._closed = False

    def _read_metadata(self):
        return Metadata(pixel_sizes=self._sizes, channels=(Channel(),) * self.shape[1])

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this KLB image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        ranges = tuple((s.start, s.stop) for s in block)
        out = np.empty(tuple(s.stop - s.start for s in block), self.dtype)
        need = self._model.uncached(ranges) * self._block_bytes
        with _memory.reserve(need, f"{self._path!r}: KLB blocks"):
            try:
                read = self._model.read(ranges, out.reshape(-1).view(np.uint8))
            except ValueError as exc:
                raise _rust_error.error(exc) from None
        return out, int(read)

    def close(self) -> None:
        self._closed = True
        self._model.clear()


def open_file(path: str):
    """``klb.open`` on the Rust model."""
    from .. import _parts
    known = _parts.known_head(path)      # the file's head and size, read by micro_reader.open
    if known is None:
        os.path.getsize(path)                          # a missing file: FileNotFoundError, as before
    try:
        model = _core.KlbModel(path, *(known or ()))   # with the head: no stat, open or close again
    except ValueError as exc:
        raise _rust_error.error(exc) from None
    return klb._KlbFile(path, [RustKlbImage(path, model, model.image())])
