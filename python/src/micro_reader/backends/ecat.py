"""ECAT 7 (``.v``: CTI / Siemens PET image files), read in Rust (crate
micro-reader-formats, module ``ecat``).

- Axes: t, c (1), z, y, x: one matrix per frame, its planes z; every frame must have the same
  size and data type. Gated files, several bed positions, VAX floats and the non-image
  file types (sinograms, attenuation, normalisation) are refused.
- Values are the stored ones: each frame's ``scale_factor`` and the main header's
  calibration factor are not applied (micro-reader does not process pixels).
- Pixel size: the subheader's voxel size (cm, given in micrometres); t when the frames
  start at an even step.
"""
from __future__ import annotations

import builtins

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._metadata import Metadata, quantity

NAME = "ecat"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: ECAT is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "EcatModel")


def sniff(head: bytes, path: str) -> bool:
    """An ECAT 7 main header by its ``MATRIX7`` magic."""
    return _CORE and _core.ecat_is(head[:16])


def _error(path, exc):
    text = str(exc)
    kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
    while text.startswith(("unsupported: ", "malformed: ", "truncated: ", "io: ")):   # Rust marks unsupported twice
        text = text.split(": ", 1)[1]
    return kind(text if text.startswith(repr(path)) else f"{path!r}: {text}")


class _EcatImage(Image):
    def __init__(self, efile: "_EcatFile", info: dict):
        t, z, y, x = (int(v) for v in info["shape"])
        super().__init__(0, "tczyx", (t, 1, z, y, x), np.dtype(info["dtype"]), index={"series": 0})
        self._file, self._info = efile, info
        self._closed = False
        self._extra = dict(info["facts"], frames=list(info["frames"]))

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this ECAT image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        ts, _cs, zs, ys, xs = block                       # c is 0..1
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        full = ys == slice(0, self.shape[3]) and xs == slice(0, self.shape[4])
        buf = None if full else np.empty((zs.stop - zs.start,) + self.shape[3:], dtype=self.dtype)
        for t in range(ts.start, ts.stop):
            target = out[t - ts.start, 0] if full else buf
            try:
                self._file._model.read(t, zs.start, zs.stop, target.reshape(-1).view(np.uint8))
            except (ValueError, OSError) as exc:
                raise _error(self._file.path, exc) from None
            if not full:
                out[t - ts.start, 0] = buf[:, ys, xs]
        return out, out.nbytes

    def _read_metadata(self):
        sizes = {}
        for axis, (value, unit) in self._info["sizes"].items():
            if axis == "z" and self.shape[2] < 2:
                continue
            if axis == "t" and self.shape[0] < 2:
                continue
            q = quantity(value, unit)
            if q is not None:
                sizes[axis] = q
        return Metadata(pixel_sizes=sizes, channels=Metadata.unknown(1).channels)

    def close(self) -> None:
        self._closed = True


class _EcatFile(File):
    backend = NAME
    format = "ecat7"

    def __init__(self, path: str, model):
        self._model = model
        super().__init__(path, [_EcatImage(self, model.image())])

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _EcatFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is an ECAT 7 file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.EcatModel(path)
    except (ValueError, OSError) as exc:
        raise _error(path, exc) from None
    return _EcatFile(path, model)
