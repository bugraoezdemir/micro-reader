"""Zeiss AxioVision ZVI (``.zvi``), read in Rust (crate micro-reader-formats, module ``zvi``),
from a layout worked out from the files themselves (no public specification).

- One image per tile (index ``tile``; a file without tiles is one image, index ``series``),
  axes ``t c z y x``; 8- and 16-bit grey, and 8- and 16-bit colour (axes ``t c z y x s``,
  R, G, B; stored B, G, R). Channels ranked by the numbers the items give (kept in
  ``_extra["channel_numbers"]``). A plane the file lacks reads as zeros.
- Metadata: pixel sizes from the image's scaling (micrometres; z only for a z stack), channel
  names, colours, excitation and emission wavelengths. The tiles' stage positions and grid
  places, the exposure times and the valid bits are in the image's ``_extra`` dict.
- *tiles* changes nothing yet: the tiles of a mosaic are separate images (where the stored
  stage position sits in a tile is not known).
- Refused (no sample): 32-bit and floating-point pixel formats, items holding several
  planes, index tags other than z, channel, time and tile that vary.
"""
from __future__ import annotations

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._metadata import Channel, Metadata, quantity

NAME = "zvi"
SUFFIXES = (".zvi",)

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: refused
    _core = None

_CORE = _core is not None and hasattr(_core, "ZviModel")


def sniff(head: bytes, path: str) -> bool:
    """A ``.zvi`` file that is a Compound File Binary container."""
    return _CORE and path.lower().endswith(SUFFIXES) and _core.zvi_is(head[:8])


def _error(path, exc):
    text = str(exc)
    kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
    while text.startswith(("unsupported: ", "malformed: ", "truncated: ", "io: ")):   # Rust marks unsupported twice
        text = text.split(": ", 1)[1]
    return kind(text if text.startswith(repr(path)) else f"{path!r}: {text}")


class _ZviImage(Image):
    def __init__(self, zfile: "_ZviFile", k: int, info: dict, tiled: bool):
        one = info["images"][k]
        index = {"tile": k} if tiled else {"series": 0}
        shape = tuple(int(v) for v in info["shape"])
        samples = int(info["samples"])
        axes, shape = ("tczyx", shape) if samples == 1 else ("tczyxs", shape + (samples,))
        super().__init__(k, axes, shape, np.dtype(info["dtype"]), index=index)
        self._file, self._k, self._info = zfile, k, info
        self._closed = False
        self._extra = {"tile": one["tile"], "column": one["column"], "row": one["row"], "stage_position_um": one["stage"],
                       "planes": one["planes"], "valid_bits": info["valid_bits"], "pixel_format": info["pixel_format"],
                       "exposure_ms": [c["exposure_ms"] for c in info["channels"]], "acquired_ole_date": info["acquired"],
                       "channel_numbers": info["channel_numbers"]}

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this ZVI image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        ts, cs, zs, ys, xs = block[:5]
        planes = np.empty((ts.stop - ts.start, cs.stop - cs.start, zs.stop - zs.start) + self.shape[3:],
                          dtype=self.dtype)
        try:
            self._file._model.read(self._k, ts.start, ts.stop, cs.start, cs.stop, zs.start, zs.stop,
                                   planes.reshape(-1).view(np.uint8))
        except (ValueError, OSError) as exc:
            raise _error(self._file.path, exc) from None
        return planes[(slice(None),) * 3 + (ys, xs) + tuple(block[5:])], planes.nbytes

    def _read_metadata(self):
        sx, sy, sz = self._info["pixel_sizes"]
        sizes = {}
        for axis, v in (("x", sx), ("y", sy)) + ((("z", sz),) if self.shape[2] > 1 else ()):
            if v is not None:
                sizes[axis] = quantity(v, "micrometer")
        channels = tuple(Channel(name=c["name"], color=c["color"],
                                 excitation_wavelength=None if c["excitation"] is None else quantity(c["excitation"], "nanometer"),
                                 emission_wavelength=None if c["emission"] is None else quantity(c["emission"], "nanometer"))
                         for c in self._info["channels"])
        return Metadata(pixel_sizes=sizes, channels=channels)

    def close(self) -> None:
        self._closed = True


class _ZviFile(File):
    backend = NAME
    format = "zeiss-zvi"

    def __init__(self, path: str, model):
        self._model = model
        info = model.info()
        n = len(info["images"])
        super().__init__(path, [_ZviImage(self, k, info, n > 1) for k in range(n)])

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _ZviFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is a Zeiss ZVI file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.ZviModel(path)
    except (ValueError, OSError) as exc:
        raise _error(path, exc) from None
    return _ZviFile(path, model)
