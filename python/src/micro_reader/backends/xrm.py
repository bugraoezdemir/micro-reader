"""Zeiss / Xradia XRM, TXRM and TXM (X-ray microscopy and micro-CT), read in Rust (crate
micro-reader-formats, module ``xrm``).

- ``.xrm`` and ``.txrm`` hold projections: one image per projection (index ``sequence``),
  each y, x. A projection is neither a plane of a volume nor a time point; its angle
  (degrees) and stage position (µm) are in the image's ``_extra`` dict.
- ``.txm`` holds a reconstructed volume: one image, its slices along z.
- Values as stored (uint16 or float32); the pixel size from ``ImageInfo/pixelsize`` (µm),
  also along z for a volume. A flat-field reference image is noted (``has_reference``),
  not read.
"""
from __future__ import annotations

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._metadata import Metadata, quantity

NAME = "xrm"
SUFFIXES = (".xrm", ".txrm", ".txm")

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: XRM is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "XrmModel")


def sniff(head: bytes, path: str) -> bool:
    """A Compound File Binary container with an XRM suffix (the ``ImageInfo`` streams are
    checked when the file is opened)."""
    return _CORE and path.lower().endswith(SUFFIXES) and _core.xrm_is(head[:8])


def _error(path, exc):
    text = str(exc)
    kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
    while text.startswith(("unsupported: ", "malformed: ", "truncated: ", "io: ")):   # Rust marks unsupported twice
        text = text.split(": ", 1)[1]
    return kind(text if text.startswith(repr(path)) else f"{path!r}: {text}")


def _at(values, k):
    return float(values[k]) if k < len(values) else None


class _XrmImage(Image):
    def __init__(self, xfile: "_XrmFile", info: dict, k: int, volume: bool):
        h, w = int(info["height"]), int(info["width"])
        z = int(info["images"]) if volume else 1
        index = {"series": 0} if volume else {"series": 0, "sequence": k}
        super().__init__(k, "tczyx", (1, 1, z, h, w), np.dtype("<" + info["dtype"]).newbyteorder("="), index=index)
        self._file, self._info, self._k, self._volume = xfile, info, k, volume
        self._closed = False
        if volume:
            self._extra = {"data_type": info["data_type"], "has_reference": info["has_reference"]}
        else:
            self._extra = {"data_type": info["data_type"], "has_reference": info["has_reference"],
                           "angle": _at(info["angles"], k), "x_position": _at(info["x_positions"], k),
                           "y_position": _at(info["y_positions"], k), "z_position": _at(info["z_positions"], k)}

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this XRM image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        _ts, _cs, zs, ys, xs = block                      # t and c are 0..1
        k0, k1 = (zs.start, zs.stop) if self._volume else (self._k, self._k + 1)
        planes = np.empty((k1 - k0,) + self.shape[3:], dtype=self.dtype)
        try:
            self._file._model.read(k0, k1, planes.reshape(-1).view(np.uint8))
        except (ValueError, OSError) as exc:
            raise _error(self._file.path, exc) from None
        out = planes[:, ys, xs][None, None]
        return out, planes.nbytes

    def _read_metadata(self):
        sizes = {}
        size = self._info["pixel_size"]
        if size is not None:
            for axis in ("x", "y") + (("z",) if self._volume and self.shape[2] > 1 else ()):
                sizes[axis] = quantity(size, "micrometer")
        return Metadata(pixel_sizes=sizes, channels=Metadata.unknown(1).channels)

    def close(self) -> None:
        self._closed = True


class _XrmFile(File):
    backend = NAME
    format = "zeiss-xrm"

    def __init__(self, path: str, model):
        self._model = model
        info = model.info()
        if path.lower().endswith(".txm"):
            images = [_XrmImage(self, info, 0, True)]
        else:
            images = [_XrmImage(self, info, k, False) for k in range(int(info["images"]))]
        super().__init__(path, images)

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _XrmFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is a Zeiss XRM file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.XrmModel(path)
    except (ValueError, OSError) as exc:
        raise _error(path, exc) from None
    return _XrmFile(path, model)
