"""Hamamatsu DCIMG files (``.dcimg``: camera frame streams), read in Rust (crate
micro-reader-formats, module ``dcimg``; the layout as lens-biophotonics' dcimg).

- Images: one per frame (index ``sequence``: nothing in the file says whether the frames
  are time points or planes), axes ``tczyx`` of one plane, uint8 or uint16.
- Values: as stored, except the first 4 pixels (8 bytes) of the line the camera
  overwrites with a time stamp: their values kept elsewhere in the file are put back
  (as the reference does).
- Pixel size: none (DCIMG files do not record one).
"""
from __future__ import annotations

import warnings

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._metadata import Metadata

NAME = "dcimg"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: DCIMG is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "DcimgModel")


def sniff(head: bytes, path: str) -> bool:
    """A DCIMG file by its magic."""
    return _CORE and _core.dcimg_is(head[:8])


def _error(path, exc):
    text = str(exc)
    kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
    while text.startswith(("unsupported: ", "malformed: ", "truncated: ", "io: ")):   # Rust marks unsupported twice
        text = text.split(": ", 1)[1]
    return kind(text if text.startswith(repr(path)) else f"{path!r}: {text}")


class _DcimgImage(Image):
    def __init__(self, dfile: "_DcimgFile", t: int, info: dict):
        shape = (1, 1, 1, int(info["height"]), int(info["width"]))
        super().__init__(t, "tczyx", shape, np.dtype(info["dtype"]), index={"series": 0, "sequence": t})
        self._file, self._t = dfile, t
        self._closed = False
        if t == 0:
            self._extra = dict(info)

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this DCIMG image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        ys, xs = block[3], block[4]
        rows = np.empty((ys.stop - ys.start, self.shape[4]), self.dtype)
        try:
            self._file._model.read(self._t, ys.start, ys.stop, rows.reshape(-1).view(np.uint8))
        except (ValueError, OSError) as exc:
            raise _error(self._file.path, exc) from None
        out = np.ascontiguousarray(rows[:, xs])[None, None, None]
        return out, out.nbytes

    def _read_metadata(self):
        return Metadata(channels=Metadata.unknown(1).channels)

    def close(self) -> None:
        self._closed = True


class _DcimgFile(File):
    backend = NAME
    format = "dcimg"

    def __init__(self, path: str, model):
        self._model = model
        info = model.info()
        for why in info.pop("warnings", []):
            warnings.warn(why, UserWarning, stacklevel=4)
        super().__init__(path, [_DcimgImage(self, t, info) for t in range(int(info["frames"]))])

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _DcimgFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is a Hamamatsu DCIMG file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.DcimgModel(path)
    except (ValueError, OSError) as exc:
        raise _error(path, exc) from None
    return _DcimgFile(path, model)
