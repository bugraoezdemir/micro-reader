"""Bio-Rad PIC (``.pic``: Bio-Rad MRC-600 / 1024 / Radiance confocal images), read in Rust
(crate micro-reader-formats, module ``biorad``).

- 8- or 16-bit pictures. A z stack (the notes' AXIS_4 a distance) is one image (z, y, x);
  pictures along an axis the file does not name are one image each (index ``sequence``).
- Pixel sizes from the AXIS notes (micrometres) when given. The notes, lens, magnification
  factor and the file's own name are in the image's ``_extra`` dict.
- Not yet: Radiance's multi-file sets (one ``.pic`` per channel with a ``lse.xml``) are read
  one file at a time.
"""
from __future__ import annotations

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._metadata import Metadata, quantity

NAME = "biorad"
SUFFIXES = (".pic",)

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: refused
    _core = None

_CORE = _core is not None and hasattr(_core, "BioRadModel")


def sniff(head: bytes, path: str) -> bool:
    """A ``.pic`` file with Bio-Rad's file id (12345 at byte 54)."""
    return _CORE and path.lower().endswith(SUFFIXES) and _core.biorad_is(head[:76])


def _error(path, exc):
    text = str(exc)
    kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
    while text.startswith(("unsupported: ", "malformed: ", "truncated: ", "io: ")):   # Rust marks unsupported twice
        text = text.split(": ", 1)[1]
    return kind(text if text.startswith(repr(path)) else f"{path!r}: {text}")


class _BioRadImage(Image):
    def __init__(self, bfile: "_BioRadFile", k: int, info: dict):
        npic, ny, nx = (int(v) for v in info["shape"])
        stack = info["z_stack"] or npic == 1
        z = npic if stack else 1
        index = {"series": 0} if stack else {"series": 0, "sequence": k}
        super().__init__(k, "tczyx", (1, 1, z, ny, nx), np.dtype("uint8" if info["itemsize"] == 1 else "<u2"),
                         index=index)
        self._file, self._first, self._info = bfile, (0 if stack else k), info
        self._closed = False
        self._extra = {"name": info["name"], "lens": info["lens"], "mag_factor": info["mag_factor"],
                       "merged": info["merged"], "notes": info["notes"]}

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this Bio-Rad PIC image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        _ts, _cs, zs, ys, xs = block                      # t and c are 0..1
        planes = np.empty((zs.stop - zs.start,) + self.shape[3:], dtype=self.dtype)
        try:
            self._file._model.read(self._first + zs.start, self._first + zs.stop, planes.reshape(-1).view(np.uint8))
        except (ValueError, OSError) as exc:
            raise _error(self._file.path, exc) from None
        return planes[:, ys, xs][None, None], planes.nbytes

    def _read_metadata(self):
        sizes = {}
        for axis, v in zip("xyz", self._info["pixel_sizes"]):
            if v is not None and (axis != "z" or self.shape[2] > 1):
                sizes[axis] = quantity(v, "micrometer")
        return Metadata(pixel_sizes=sizes, channels=Metadata.unknown(1).channels)

    def close(self) -> None:
        self._closed = True


class _BioRadFile(File):
    backend = NAME
    format = "bio-rad-pic"

    def __init__(self, path: str, model):
        self._model = model
        info = model.info()
        npic = int(info["shape"][0])
        n = 1 if (info["z_stack"] or npic == 1) else npic
        super().__init__(path, [_BioRadImage(self, k, info) for k in range(n)])

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _BioRadFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is a Bio-Rad PIC file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.BioRadModel(path)
    except (ValueError, OSError) as exc:
        raise _error(path, exc) from None
    return _BioRadFile(path, model)
