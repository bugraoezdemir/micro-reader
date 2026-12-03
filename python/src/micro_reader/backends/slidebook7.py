"""3i SlideBook 7 (``.sldy``, or ``.sldyz`` with compressed data, and its ``.dir`` folder), read in Rust (crate
micro-reader-formats, module ``slidebook7``).

- One image per image group (capture), in the order of their index: t, c, z, y, x, uint16 as
  stored in the group's NumPy files (one per channel and time point).
- Pixel size from the lens (µm per pixel, divided by the optovar's magnification, times the
  exposure's x factor), z from the interplane spacing, channel names from the channel
  definitions, as 3i's own reader computes them. The capture's info text, lens, exposure
  times and stage positions are in the image's ``_extra`` dict.
- Compressed data (``.npyz``): zstd and run-length are read; zlib, lz4 and JetRaw are
  refused (3i's own reader leaves them out too).
- A slide copy with fewer time-point files than its record lists reads the time points
  present, with a ``MissingImagesWarning``.
- Not read yet (no sample): montages of several stage positions.
"""
from __future__ import annotations

import warnings

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, MissingImagesWarning, UnsupportedFormatError
from .._metadata import Channel, Metadata, quantity

NAME = "slidebook7"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: .sldy is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "SlideBook7Model")


def sniff(head: bytes, path: str) -> bool:
    """The ``.sldy`` (``.sldyz``: compressed data) suffix and a ``CSlideRecord70`` record."""
    return _CORE and path.lower().endswith((".sldy", ".sldyz")) and _core.sldy_is(head)


def _error(path, exc):
    text = str(exc)
    kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
    while text.startswith(("unsupported: ", "malformed: ", "truncated: ", "io: ")):   # Rust marks unsupported twice
        text = text.split(": ", 1)[1]
    return kind(text if text.startswith(repr(path)) else f"{path!r}: {text}")


class _SlideBookImage(Image):
    def __init__(self, sfile: "_SlideBookFile", g: int, info: dict):
        super().__init__(g, "tczyx", tuple(int(v) for v in info["shape"]), np.dtype(np.uint16), index={"series": g})
        self._file, self._g, self._info = sfile, g, info
        self._closed = False
        self._extra = {k: info[k] for k in ("name", "unique_id", "info", "lens", "magnification",
                                            "exposure_times", "stage_positions", "compression",
                                            "listed_timepoints")}

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this SlideBook image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        ts, cs, zs, ys, xs = block
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        planes = np.empty((zs.stop - zs.start,) + self.shape[3:], dtype=self.dtype)
        for t in range(ts.start, ts.stop):
            for c in range(cs.start, cs.stop):
                try:
                    self._file._model.read(self._g, c, t, zs.start, zs.stop, planes.reshape(-1).view(np.uint8))
                except (ValueError, OSError) as exc:
                    raise _error(self._file.path, exc) from None
                out[t - ts.start, c - cs.start] = planes[:, ys, xs]
        return out, planes.nbytes * (ts.stop - ts.start) * (cs.stop - cs.start)

    def _read_metadata(self):
        info = self._info
        sizes = {}
        if info["pixel_size"] is not None:
            sizes["x"] = sizes["y"] = quantity(info["pixel_size"], "micrometer")
        if info["plane_spacing"] is not None and self.shape[2] > 1:
            sizes["z"] = quantity(info["plane_spacing"], "micrometer")
        names = list(info["channel_names"]) + [None] * self.shape[1]
        channels = [Channel(name=names[c] or None) for c in range(self.shape[1])]
        return Metadata(pixel_sizes=sizes, channels=channels)

    def close(self) -> None:
        self._closed = True


class _SlideBookFile(File):
    backend = NAME
    format = "slidebook7"

    def __init__(self, path: str, model):
        self._model = model
        groups = model.groups()
        for info in groups:
            if info["listed_timepoints"] is not None:
                warnings.warn(MissingImagesWarning(
                    f"{path!r}: capture {info['name']!r} lists {info['listed_timepoints']} time points, its folder "
                    f"holds files for {info['shape'][0]}: reading those"), stacklevel=4)
        super().__init__(path, [_SlideBookImage(self, g, info) for g, info in enumerate(groups)])

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _SlideBookFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is a SlideBook 7 slide, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.SlideBook7Model(path)
    except (ValueError, OSError) as exc:
        raise _error(path, exc) from None
    return _SlideBookFile(path, model)
