"""AmiraMesh / Avizo lattices (``.am``), read in Rust (crate micro-reader-formats, module
``amira``).

- Images: one per ``Lattice`` field (``series``), named by the field; surfaces and other
  AmiraMesh objects are refused.
- Axes: t (1), c (the field's components), z, y, x.
- Encodings: raw (either byte order), HxZip, HxByteRLE and ASCII; a compressed field is
  decoded whole on its first read and kept.
- Pixel size: the top-level ``BoundingBox`` of a uniform lattice (the first and last
  voxels' centres) in the unit of ``Units { Coordinates }``; none when the header names
  no unit (none is assumed).
"""
from __future__ import annotations

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._metadata import Metadata, quantity

NAME = "amira"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: AmiraMesh is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "AmiraModel")


def sniff(head: bytes, path: str) -> bool:
    """An AmiraMesh / Avizo header by its first line."""
    return _CORE and _core.amira_is(head[:16])


def _error(path, exc):
    text = str(exc)
    kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
    while text.startswith(("unsupported: ", "malformed: ", "truncated: ", "io: ")):   # Rust marks unsupported twice
        text = text.split(": ", 1)[1]
    return kind(text if text.startswith(repr(path)) else f"{path!r}: {text}")


class _AmiraImage(Image):
    def __init__(self, afile: "_AmiraFile", k: int, info: dict):
        field = info["fields"][k]
        x, y, z = (int(v) for v in info["dims"])
        c = int(field["components"])
        super().__init__(k, "tczyx", (1, c, z, y, x), np.dtype(field["dtype"]), name=field["name"],
                         index={"series": k})
        self._file, self._k, self._info, self._field = afile, k, info, field
        self._label = field["name"]                      # tells a file's fields apart (naming rule 3)
        self._closed = False
        self._extra = dict(info["facts"], encoding=field["encoding"])

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this AmiraMesh image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        _ts, cs, zs, ys, xs = block
        c = self.shape[1]
        buf = np.empty((zs.stop - zs.start,) + self.shape[3:] + (c,), dtype=self.dtype)
        try:
            self._file._model.read(self._k, zs.start, zs.stop, buf.reshape(-1).view(np.uint8))
        except (ValueError, OSError) as exc:
            raise _error(self._file.path, exc) from None
        # z y x c -> t c z y x
        out = np.moveaxis(buf[:, ys, xs, cs], -1, 0)[None]
        return np.ascontiguousarray(out), out.nbytes

    def _read_metadata(self):
        sizes = {}
        for axis, (value, unit) in self._info["sizes"].items():
            q = quantity(value, unit)
            if q is not None:
                sizes[axis] = q
        return Metadata(pixel_sizes=sizes, channels=Metadata.unknown(self.shape[1]).channels)

    def close(self) -> None:
        self._closed = True


class _AmiraFile(File):
    backend = NAME
    format = "amiramesh"

    def __init__(self, path: str, model):
        self._model = model
        info = model.info()
        super().__init__(path, [_AmiraImage(self, k, info) for k in range(len(info["fields"]))])

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _AmiraFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is an AmiraMesh file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.AmiraModel(path)
    except (ValueError, OSError) as exc:
        raise _error(path, exc) from None
    return _AmiraFile(path, model)
