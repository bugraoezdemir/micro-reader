"""Andor SIF (``.sif``: Andor Technology Multi-Channel File), read in Rust (crate
micro-reader-formats, module ``sif``).

- One image per file: its frames along t, the subimages (tracks) stacked along y, float32 as
  stored. A spectrum is one row (y = 1).
- No pixel size: the file has none. Exposure, cycle and accumulation times, the detector
  temperature, the axis names (e.g. "Wavelength", "Counts"), the subimages' areas and binning
  and the frames' timestamps are in the image's ``_extra`` dict. The wavelength calibration
  is not read yet. Data after the frames (a background, a reference) is not read.
"""
from __future__ import annotations

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._metadata import Metadata

NAME = "sif"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: .sif is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "SifModel")


def sniff(head: bytes, path: str) -> bool:
    """The ``Andor Technology Multi-Channel File`` magic line."""
    return _CORE and _core.sif_is(head[:40])


def _error(path, exc):
    text = str(exc)
    kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
    while text.startswith(("unsupported: ", "malformed: ", "truncated: ", "io: ")):   # Rust marks unsupported twice
        text = text.split(": ", 1)[1]
    return kind(text if text.startswith(repr(path)) else f"{path!r}: {text}")


class _SifImage(Image):
    def __init__(self, sfile: "_SifFile", info: dict):
        t, y, x = (int(v) for v in info["shape"])
        super().__init__(0, "tczyx", (t, 1, 1, y, x), np.dtype(info["dtype"]), index={"series": 0})
        self._file, self._info = sfile, info
        self._closed = False
        self._extra = dict(info["facts"])

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this SIF image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        ts, _cs, _zs, ys, xs = block                      # c and z are 0..1
        frames = np.empty((ts.stop - ts.start,) + self.shape[3:], dtype=self.dtype)
        try:
            self._file._model.read(ts.start, ts.stop, frames.reshape(-1).view(np.uint8))
        except (ValueError, OSError) as exc:
            raise _error(self._file.path, exc) from None
        out = frames[:, ys, xs][:, None, None]
        return out, frames.nbytes

    def _read_metadata(self):
        return Metadata(channels=Metadata.unknown(1).channels)

    def close(self) -> None:
        self._closed = True


class _SifFile(File):
    backend = NAME
    format = "andor-sif"

    def __init__(self, path: str, model):
        self._model = model
        super().__init__(path, [_SifImage(self, model.image())])

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _SifFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is an Andor SIF file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.SifModel(path)
    except (ValueError, OSError) as exc:
        raise _error(path, exc) from None
    return _SifFile(path, model)
