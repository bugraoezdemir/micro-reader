"""SPIDER (electron microscopy images, volumes and stacks: ``.spi``, ``.stk``, ``.spider``,
``.dat`` and others), read in Rust (crate micro-reader-formats, module ``spider``).

- A simple file is one image (z, y, x; a 2D image has z = 1). A stack is one image per stacked
  image (index ``sequence``): its images (e.g. particles) are neither planes nor time points.
- float32 as stored (big or little endian, found from the header); pixel size from PIXSIZ
  (ångström) when given. The per-image statistics SPIDER stores (min, max, mean, sd) and the
  image number are in the image's ``_extra`` dict.
- Fourier files and indexed stacks are refused (not read yet).
"""
from __future__ import annotations

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._metadata import Metadata, quantity

NAME = "spider"
#: SPIDER has no magic and uses many extensions (often the project's own): the header test is
#: weak on its own, so these suffixes are asked for
SUFFIXES = (".spi", ".spider", ".stk", ".dat", ".vol")      # not .img / .hed: Analyze and IMAGIC

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: SPIDER is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "SpiderModel")


def sniff(head: bytes, path: str) -> bool:
    """A SPIDER suffix and a header whose integer words are whole in one byte order."""
    return _CORE and path.lower().endswith(SUFFIXES) and _core.spider_is(head[:1024])


def _error(path, exc):
    text = str(exc)
    kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
    while text.startswith(("unsupported: ", "malformed: ", "truncated: ", "io: ")):   # Rust marks unsupported twice
        text = text.split(": ", 1)[1]
    return kind(text if text.startswith(repr(path)) else f"{path!r}: {text}")


class _SpiderImage(Image):
    def __init__(self, sfile: "_SpiderFile", k: int, info: dict):
        z, y, x = (int(v) for v in info["shape"])
        index = {"series": 0, "sequence": k} if info["stack"] else {"series": 0}
        super().__init__(k, "tczyx", (1, 1, z, y, x), np.dtype(np.float32), index=index)
        self._file, self._k, self._info = sfile, k, info
        self._closed = False
        one = info["images"][k]
        self._extra = {"number": one["number"], "stats": one["stats"], "title": info["title"],
                       "big_endian": info["big_endian"]}

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this SPIDER image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        _ts, _cs, zs, ys, xs = block                      # t and c are 0..1
        planes = np.empty((zs.stop - zs.start,) + self.shape[3:], dtype=self.dtype)
        try:
            self._file._model.read(self._k, zs.start, zs.stop, planes.reshape(-1).view(np.uint8))
        except (ValueError, OSError) as exc:
            raise _error(self._file.path, exc) from None
        return planes[:, ys, xs][None, None], planes.nbytes

    def _read_metadata(self):
        sizes = {}
        if self._info["pixel_size"] is not None:
            for axis in ("x", "y") + (("z",) if self.shape[2] > 1 else ()):
                sizes[axis] = quantity(self._info["pixel_size"], "angstrom")
        return Metadata(pixel_sizes=sizes, channels=Metadata.unknown(1).channels)

    def close(self) -> None:
        self._closed = True


class _SpiderFile(File):
    backend = NAME
    format = "spider"

    def __init__(self, path: str, model):
        self._model = model
        info = model.info()
        super().__init__(path, [_SpiderImage(self, k, info) for k in range(len(info["images"]))])

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _SpiderFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is a SPIDER file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.SpiderModel(path)
    except (ValueError, OSError) as exc:
        raise _error(path, exc) from None
    return _SpiderFile(path, model)
