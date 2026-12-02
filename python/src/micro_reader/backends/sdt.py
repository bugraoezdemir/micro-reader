"""Becker & Hickl SDT files (``.sdt``: TCSPC / FLIM photon counts), read in Rust (crate
micro-reader-formats, module ``sdt``; the layout as sdtfile's).

- Images: one per histogram bin (index ``lifetime``, the bin's time in the image's
  ``metadata.index_values``), axes ``tczyx``: the image blocks along c when they have one
  shape and type, else each block its own ``series``. Blocks that are no image of
  histograms (single decays, FCS, MCS) and LZ4 blocks are left out with a warning.
- Values: the stored counts (u16, u32 or f64).
- Pixel size: none (SDT files do not record one).

A block decodes as one stream, so bins are read in groups (as many as fit
``GROUP_BYTES``), and the last group is kept for the next bins' reads.
"""
from __future__ import annotations

import threading
import warnings

import numpy as np

from .. import _memory
from .._base import File, Image
from .._errors import CorruptFileError, MissingImagesWarning, UnsupportedFormatError
from .._metadata import Metadata, Quantity

NAME = "sdt"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: SDT is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "SdtModel")

#: the bytes one group of bins may hold
GROUP_BYTES = 256 << 20


def sniff(head: bytes, path: str) -> bool:
    """An SDT header (its validity word or checksum, and an SPC file ID)."""
    return _CORE and _core.sdt_is(bytes(head[:1024]))


def _error(path, exc):
    text = str(exc)
    kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
    while text.startswith(("unsupported: ", "malformed: ", "truncated: ", "io: ")):   # Rust marks unsupported twice
        text = text.split(": ", 1)[1]
    return kind(text if text.startswith(repr(path)) else f"{path!r}: {text}")


class _SdtImage(Image):
    def __init__(self, sfile: "_SdtFile", series: int, blocks: list, k: int, several: bool):
        first = sfile._blocks[blocks[0]]
        shape = (1, len(blocks), 1, int(first["height"]), int(first["width"]))
        index = {"series": series, "lifetime": k}
        super().__init__(series * int(first["bins"]) + k, "tczyx", shape, np.dtype(first["dtype"]), index=index,
                         read_unit=shape)
        self._file, self._series, self._k = sfile, series, k
        self._closed = False

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this SDT image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        counts, k0 = self._file._group(self._series, self._k)
        _t, cs, _z, ys, xs = block
        part = counts[cs, self._k - k0, ys, xs]                # c y x
        out = np.ascontiguousarray(part[None, :, None])
        return out, out.nbytes

    def _read_metadata(self):
        b = self._file._blocks[self._file._groups[self._series][0]]
        values = {}
        if b["bin_time"] > 0:
            values["lifetime"] = Quantity(self._k * float(b["bin_time"]) * 1e9, "nanosecond")
        return Metadata(channels=Metadata.unknown(self.shape[1]).channels, index_values=values)

    def close(self) -> None:
        self._closed = True


class _SdtFile(File):
    backend = NAME
    format = "sdt"

    def __init__(self, path: str, model):
        self._model = model
        info = model.info()
        for why in info["skipped"]:
            warnings.warn(MissingImagesWarning(f"a data block is left out: {why}"), stacklevel=4)
        self._blocks = info["blocks"]
        self._extra = {"info": info["info"], "measurements": info["measurements"], "revision": info["revision"]}
        key = lambda b: (b["height"], b["width"], b["bins"], b["dtype"])          # noqa: E731
        if len({key(b) for b in self._blocks}) == 1:
            self._groups = [list(range(len(self._blocks)))]   # one image set, blocks along c
        else:
            self._groups = [[k] for k in range(len(self._blocks))]
        self._lock = threading.Lock()
        self._cached = None                                 # (series, first bin, counts c bins y x)
        images = []
        for s, group in enumerate(self._groups):
            bins = int(self._blocks[group[0]]["bins"])
            images += [_SdtImage(self, s, group, k, len(self._groups) > 1) for k in range(bins)]
        super().__init__(path, images)

    def _group(self, series: int, k: int):
        """The counts of a group of bins holding bin *k* of image set *series*: (array c
        bins y x, its first bin)."""
        with self._lock:
            c = self._cached
            if c is not None and c[0] == series and c[1] <= k < c[1] + c[2].shape[1]:
                return c[2], c[1]
            blocks = self._groups[series]
            b = self._blocks[blocks[0]]
            h, w, bins = int(b["height"]), int(b["width"]), int(b["bins"])
            dtype = np.dtype(b["dtype"])
            per_bin = len(blocks) * h * w * dtype.itemsize
            n = max(1, min(bins - k, GROUP_BYTES // max(per_bin, 1)))
            with _memory.reserve(per_bin * n, "SDT photon counts of a group of histogram bins"):
                counts = np.empty((len(blocks), n, h, w), dtype)
                for j, blk in enumerate(blocks):
                    try:
                        self._model.read_bins(blk, k, k + n, counts[j].reshape(-1).view(np.uint8))
                    except (ValueError, OSError) as exc:
                        raise _error(self.path, exc) from None
            self._cached = (series, k, counts)
            return counts, k

    def _mosaic_levels(self, series, images):
        return None

    def close(self) -> None:
        super().close()
        self._cached = None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _SdtFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is a Becker & Hickl SDT file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.SdtModel(path)
    except (ValueError, OSError) as exc:
        raise _error(path, exc) from None
    return _SdtFile(path, model)
