"""FITS (Flexible Image Transport System: ``.fits``, ``.fit``, ``.fts``), read in Rust (crate
micro-reader-formats, module ``fits``).

- One image per HDU holding image data (the primary HDU and ``IMAGE`` extensions; tables are
  stepped over): NAXIS1 x, NAXIS2 y, NAXIS3 z, NAXIS4 t, whatever CTYPEn says.
- Values as stored, big-endian in the file: unsigned integers stored by the standard's BZERO
  convention (BITPIX 16 with BZERO 32768, ...) read as unsigned; any other BZERO / BSCALE is
  in the header, not applied.
- No pixel size: FITS gives world coordinates (CDELTn, CTYPEn: often degrees on the sky), not
  micrometres. Every header card is in the image's ``_extra`` dict (``cards``).
"""
from __future__ import annotations

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._metadata import Metadata

NAME = "fits"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: FITS is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "FitsModel")


def sniff(head: bytes, path: str) -> bool:
    """The first card ``SIMPLE  =`` with the logical T."""
    return _CORE and _core.fits_is(head[:80])


def _error(path, exc):
    text = str(exc)
    kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
    while text.startswith(("unsupported: ", "malformed: ", "truncated: ", "io: ")):   # Rust marks unsupported twice
        text = text.split(": ", 1)[1]
    return kind(text if text.startswith(repr(path)) else f"{path!r}: {text}")


class _FitsImage(Image):
    def __init__(self, ffile: "_FitsFile", k: int, info: dict):
        dims = [int(d) for d in info["dims"]] + [1, 1, 1]
        x, y, z, t = dims[:4]
        super().__init__(k, "tczyx", (t, 1, z, y, x), np.dtype("=" + info["dtype"]), index={"series": k})
        self._file, self._k = ffile, k
        self._closed = False
        self._extra = {"hdu": info["hdu"], "name": info["name"], "bitpix": info["bitpix"],
                       "unsigned": info["unsigned"], "cards": [tuple(c) for c in info["cards"]]}

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this FITS image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        ts, _cs, zs, ys, xs = block                       # c is 0..1
        nz = self.shape[2]
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        planes = np.empty((zs.stop - zs.start,) + self.shape[3:], dtype=self.dtype)
        for t in range(ts.start, ts.stop):
            try:
                self._file._model.read(self._k, t * nz + zs.start, t * nz + zs.stop, planes.reshape(-1).view(np.uint8))
            except (ValueError, OSError) as exc:
                raise _error(self._file.path, exc) from None
            out[t - ts.start, 0] = planes[:, ys, xs]
        return out, planes.nbytes * (ts.stop - ts.start)

    def _read_metadata(self):
        return Metadata(channels=Metadata.unknown(1).channels)

    def close(self) -> None:
        self._closed = True


class _FitsFile(File):
    backend = NAME
    format = "fits"

    def __init__(self, path: str, model):
        self._model = model
        self.hdus = list(model.hdus())
        super().__init__(path, [_FitsImage(self, k, info) for k, info in enumerate(model.images())])

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _FitsFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is a FITS file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.FitsModel(path)
    except (ValueError, OSError) as exc:
        raise _error(path, exc) from None
    if not model.images():
        raise UnsupportedFormatError(f"{path!r}: a FITS file without image data micro-reader reads (HDUs: "
                                     f"{', '.join(model.hdu_labels())})")
    return _FitsFile(path, model)
