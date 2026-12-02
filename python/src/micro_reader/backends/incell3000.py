"""GE / Amersham IN Cell Analyzer 3000 frames (``.frm``), read in Rust (crate
micro-reader-formats, module ``incell3000``).

- One image per file: its planes along c (two in every known file), y, x; uint16, the
  stored values. The layout was worked out from the public BBBC013 set (no specification or
  permissively licensed reader was found): its TIFF conversions are reproduced exactly.
- No metadata beyond the shape: the header holds no pixel size, channel name or well; the
  file name is not read for them. The header's unexplained words and values are in the
  image's ``_extra`` dict, with the length of the table that follows the planes (not image
  data).
"""
from __future__ import annotations

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._metadata import Metadata

NAME = "incell3000"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: .frm is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "FrmModel")


def sniff(head: bytes, path: str) -> bool:
    """The ``.frm`` suffix and a 128-byte header with a width and a data length (the format
    has no magic number)."""
    return _CORE and path.lower().endswith(".frm") and _core.frm_is(head[:28])


def _error(path, exc):
    text = str(exc)
    kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
    while text.startswith(("unsupported: ", "malformed: ", "truncated: ", "io: ")):   # Rust marks unsupported twice
        text = text.split(": ", 1)[1]
    return kind(text if text.startswith(repr(path)) else f"{path!r}: {text}")


class _FrmImage(Image):
    def __init__(self, ffile: "_FrmFile", info: dict):
        c, y, x = (int(v) for v in info["shape"])
        super().__init__(0, "tczyx", (1, c, 1, y, x), np.dtype(info["dtype"]), index={"series": 0})
        self._file, self._info = ffile, info
        self._closed = False
        self._extra = dict(info["facts"])

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this IN Cell 3000 image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        _ts, cs, _zs, ys, xs = block                      # t and z are 0..1
        planes = np.empty((cs.stop - cs.start,) + self.shape[3:], dtype=self.dtype)
        try:
            self._file._model.read(cs.start, cs.stop, planes.reshape(-1).view(np.uint8))
        except (ValueError, OSError) as exc:
            raise _error(self._file.path, exc) from None
        out = planes[:, ys, xs][None, :, None]
        return out, planes.nbytes

    def _read_metadata(self):
        return Metadata(channels=Metadata.unknown(self.shape[1]).channels)

    def close(self) -> None:
        self._closed = True


class _FrmFile(File):
    backend = NAME
    format = "incell-3000"

    def __init__(self, path: str, model):
        self._model = model
        super().__init__(path, [_FrmImage(self, model.image())])

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _FrmFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is an IN Cell 3000 frame, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.FrmModel(path)
    except (ValueError, OSError) as exc:
        raise _error(path, exc) from None
    return _FrmFile(path, model)
