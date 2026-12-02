"""Princeton Instruments / Teledyne SPE (``.spe``: WinView, WinSpec, LightField), read in Rust
(crate micro-reader-formats, module ``spe``).

- One image per region of interest, its frames along t; the values as stored (uint16, uint32,
  int16, int32 or float32). SPE 3.0 files take their layout from the XML footer (regions,
  frame stride); older ones one region from the binary header.
- No pixel size is set. The SPE 3.0 XML footer (exposure, sensor mapping of the regions,
  wavelength calibration) is kept as text in the image's ``_extra`` dict, not interpreted.
"""
from __future__ import annotations

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._metadata import Metadata

NAME = "spe"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: .spe is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "SpeModel")


def sniff(head: bytes, path: str) -> bool:
    """The ``.spe`` suffix and a known data type at byte 108 (SPE has no magic; the header
    version, beyond the sniffed bytes, is checked when the file is opened)."""
    return (_CORE and path.lower().endswith(".spe") and len(head) >= 110
            and int.from_bytes(head[108:110], "little", signed=True) in (0, 1, 2, 3, 8))


def _error(path, exc):
    text = str(exc)
    kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
    while text.startswith(("unsupported: ", "malformed: ", "truncated: ", "io: ")):   # Rust marks unsupported twice
        text = text.split(": ", 1)[1]
    return kind(text if text.startswith(repr(path)) else f"{path!r}: {text}")


class _SpeImage(Image):
    def __init__(self, sfile: "_SpeFile", r: int, info: dict):
        y, x = (int(v) for v in info["regions"][r])
        super().__init__(r, "tczyx", (int(info["frames"]), 1, 1, y, x), np.dtype("<" + info["dtype"]).newbyteorder("="),
                         index={"series": r})
        self._file, self._r = sfile, r
        self._closed = False
        self._extra = {"spe_version": info["version"], "region": r, "footer": info["footer"]}

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this SPE image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        ts, _cs, _zs, ys, xs = block                      # c and z are 0..1
        frames = np.empty((ts.stop - ts.start,) + self.shape[3:], dtype=self.dtype)
        try:
            self._file._model.read(self._r, ts.start, ts.stop, frames.reshape(-1).view(np.uint8))
        except (ValueError, OSError) as exc:
            raise _error(self._file.path, exc) from None
        out = frames[:, ys, xs][:, None, None]
        return out, frames.nbytes

    def _read_metadata(self):
        return Metadata(channels=Metadata.unknown(1).channels)

    def close(self) -> None:
        self._closed = True


class _SpeFile(File):
    backend = NAME
    format = "spe"

    def __init__(self, path: str, model):
        self._model = model
        info = model.info()
        super().__init__(path, [_SpeImage(self, r, info) for r in range(len(info["regions"]))])

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _SpeFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is an SPE file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.SpeModel(path)
    except (ValueError, OSError) as exc:
        raise _error(path, exc) from None
    return _SpeFile(path, model)
