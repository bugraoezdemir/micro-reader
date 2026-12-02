"""PicoQuant PTU (TTTR FLIM scans: ``.ptu``), read in Rust (crate micro-reader-formats,
module ``ptu``): the photon records are counted into an image histogram as ptufile
counts them (frames, planes, lines, pixels, channels, delay-time bins).

- Images: one per delay-time bin (index ``lifetime``, its delay in the image's
  ``metadata.index_values``), axes ``tczyx``, uint16 photon counts. Bins run up to the
  largest delay time a photon has; channels from the first to the last with photons;
  incomplete first and last frames are left out (as ptufile leaves them out).
- Pixel size: ``ImgHdr_PixResol`` (µm), ``ImgHdr_PixResolZ`` for z-stacks; the time
  step: the acquisition time over the frames, when there are several.
- Not read: T2 records, point and line measurements, images without line markers.

Counting a bin means a pass over all photon records, so bins are counted in groups
(as many as fit 64 MB) and the last group is kept for the next bins' reads.
"""
from __future__ import annotations

import threading

import numpy as np

from .. import _memory
from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._metadata import Metadata, Quantity
from . import _rules

NAME = "ptu"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: PTU is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "PtuModel")

#: the bytes one group of counted bins may hold
GROUP_BYTES = 64 << 20


@_rules.rule
def sniff(head: bytes, path: str) -> bool:
    """A PicoQuant TTTR file ("PQTTTR")."""
    return head[:8] == b"PQTTTR\x00\x00"


class _PtuImage(Image):
    def __init__(self, pfile: "_PtuFile", k: int, shape: tuple):
        t, z, y, x, c, _h = shape
        super().__init__(k, "tczyx", (t, c, z, y, x), np.uint16, index={"series": 0, "lifetime": k},
                         read_unit=(t, c, z, y, x))
        self._file, self._k = pfile, k
        self._closed = False
        if k == 0:
            self._extra = pfile._extra

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this PTU image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        counts, k0 = self._file._group(self._k)
        t, c, z, y, x = block
        part = counts[t, z, y, x, c, self._k - k0]          # t z y x c
        out = np.ascontiguousarray(part.transpose(0, 4, 1, 2, 3))
        return out, out.nbytes

    def _read_metadata(self):
        return self._file._metadata(self._k)

    def close(self) -> None:
        self._closed = True


class _PtuFile(File):
    backend = NAME
    format = "ptu"

    def __init__(self, path: str, model):
        self._model = model
        self._shape = tuple(int(n) for n in model.shape)
        self._tags = model.tags()
        self._info = model.info()
        self._lock = threading.Lock()
        self._counted = None                            # (first bin, counts t z y x c bins)
        self._extra = {k: v for k, v in self._tags.items()
                       if isinstance(v, (bool, int, float, str)) and not k.startswith("$")}
        images = [_PtuImage(self, k, self._shape) for k in range(self._shape[5])]
        super().__init__(path, images)

    def _group(self, k: int):
        """The counts of a group of bins holding bin *k*: (array, its first bin)."""
        with self._lock:
            counted = self._counted
            if counted is not None and counted[0] <= k < counted[0] + counted[1].shape[5]:
                return counted[1], counted[0]
            t, z, y, x, c, h = self._shape
            per_bin = t * z * y * x * c * 2
            n = max(1, min(h - k, GROUP_BYTES // max(per_bin, 1)))
            with _memory.reserve(per_bin * n, "PTU photon counts of a group of delay-time bins"):
                counts = np.zeros((t, z, y, x, c, n), np.uint16)
                try:
                    self._model.histogram([(0, t), (0, z), (0, y), (0, x), (0, c), (k, k + n)], counts)
                except ValueError as exc:
                    raise CorruptFileError(f"{self.path!r}: {str(exc).split(': ', 1)[-1]}") from None
            self._counted = (k, counts)
            return counts, k

    def _metadata(self, k: int) -> Metadata:
        tags, info = self._tags, self._info
        sizes = {}
        res = tags.get("ImgHdr_PixResol")
        if isinstance(res, (int, float)) and res > 0:
            sizes["x"] = Quantity(float(res), "micrometer")
            sizes["y"] = Quantity(float(res), "micrometer")
        resz = tags.get("ImgHdr_PixResolZ")
        if self._shape[1] > 1 and isinstance(resz, (int, float)) and resz > 0:
            sizes["z"] = Quantity(float(resz), "micrometer")
        gres = float(tags.get("MeasDesc_GlobalResolution") or 0.0)
        frames = int(info["frames"])
        if self._shape[0] > 1 and frames > 0 and gres > 0:
            frame = (int(info["acquisition_time"]) // frames) * gres
            sizes["t"] = Quantity(frame * self._shape[1], "second")
        values = {}
        bin_time = tags.get("MeasDesc_Resolution")
        if isinstance(bin_time, (int, float)) and bin_time > 0:
            values["lifetime"] = Quantity(k * float(bin_time) * 1e9, "nanosecond")
        meta = Metadata.unknown(self._shape[4])
        return Metadata(pixel_sizes=sizes, channels=meta.channels, index_values=values)

    def _mosaic_levels(self, series, images):
        return None

    def close(self) -> None:
        super().close()
        self._counted = None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _PtuFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is a PicoQuant PTU file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.PtuModel(path)
    except ValueError as exc:
        text = str(exc)
        kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
        raise kind(f"{path!r}: {text.split(': ', 1)[-1]}") from None
    except OSError as exc:
        raise CorruptFileError(f"{path!r}: {exc}") from None
    return _PtuFile(path, model)
