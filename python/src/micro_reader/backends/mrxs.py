"""3DHISTECH MIRAX slides (.mrxs), read in Rust (Workplan MR34; crate micro-reader-formats,
module ``mrxs``): micro-reader-core parses the slide and plans every read for the engine;
this module wraps that model in micro-reader's File and Image.

- What opens: the ``.mrxs`` file, its folder of the same name (``Slidedat.ini``,
  ``Index.dat``, ``Data*.dat``), or any file in that folder: the slide (docs/COMPOSITE.md).
- Images: the scan, a pyramid of the slide's zoom levels, then the associated images
  OpenSlide names: macro (``ScanDataLayer_SlideThumbnail``), label (``_SlideBarcode``) and
  thumbnail (``_SlidePreview``), each named by its role.
- Brightfield slides are RGB; fluorescence slides have one channel per filter (its name
  and colour from Slidedat.ini; each filter is a component of the stored images,
  ``STORING_CHANNEL_NUMBER`` 0, 1, 2 for blue, green, red). Where no camera image lies,
  a brightfield scan is the slide's fill colour, a fluorescence scan 0.
- Tiles are placed at the camera positions the slide records, later ones over earlier
  ones, as OpenSlide places them; at zoom levels whose positions fall between pixels they
  are rounded to the nearest pixel (OpenSlide resamples), so only the first level is
  pixel for pixel OpenSlide's. Pixel sizes: the first level's ``MICROMETER_PER_PIXEL_X``
  / ``_Y``.
"""
from __future__ import annotations

import os
import re
from typing import Optional

import numpy as np

from .. import _engine, _memory, _parts, _pool
from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._io import ThreadHandles
from .._metadata import Channel, Metadata, Quantity
from . import _rules

NAME = "mrxs"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: MIRAX is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "MrxsModel")
DATA_FILE = re.compile(r"^data\d+\.dat$", re.I)


def _need_core(path: str) -> None:
    if not _CORE:
        raise UnsupportedFormatError(
            f"{path!r} is a MIRAX slide, which micro-reader reads with micro-reader-core "
            "(pip install micro-reader-core)")


@_rules.rule
def sniff(head: bytes, path: str) -> bool:
    return path.lower().endswith(".mrxs")


@_rules.rule
def may_own(folder: str, name: str, folders) -> bool:
    """For ``group_files``, without reading: the files a slide's folder holds."""
    low = name.lower()
    return low in ("slidedat.ini", "index.dat") or bool(DATA_FILE.match(low))


def _slide_of(folder: str) -> Optional[str]:
    """The ``.mrxs`` of the slide folder *folder* (holding Slidedat.ini), or None."""
    if not os.path.isfile(os.path.join(folder, "Slidedat.ini")):
        return None
    return os.path.abspath(folder.rstrip("\\/")) + ".mrxs"


@_rules.rule
def owner(path: str, head):
    """The slide folder and the files in it are parts of the ``.mrxs`` beside it."""
    path = os.path.abspath(path)
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    expected = _slide_of(folder)
    if expected is None:
        return None
    parent, stem = os.path.dirname(expected), os.path.basename(expected)
    return _parts.Part(_parts.find(parent, stem), expected)


def _quantity(v, unit="micrometer") -> Optional[Quantity]:
    return Quantity(float(v), unit) if v else None


class _MrxsImage(Image):
    """One resolution level of one image of the slide."""

    def __init__(self, mfile: "_MrxsFile", k: int, level: int, info: dict, index: dict):
        lv = info["levels"][level]
        tile = tuple(lv["tile"])
        samples = info["axes"].endswith("s")
        unit = (1, 1) + tile + ((lv["shape"][4],) if samples else ())
        super().__init__(k, info["axes"], lv["shape"], info["dtype"], index=index, read_unit=unit)
        self._file, self._k, self._level, self._info = mfile, k, level, info
        self._closed = False
        if level == 0:
            if info["name"] == "scan":
                self._main_scan = True
            else:
                self._own_name = info["name"]
            #: until image roles are public (MR2): "macro", "label", "thumbnail" or None
            self._role = None if info["name"] == "scan" else info["name"]

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this MIRAX image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        samples = len(block) == 5
        fill = np.array(list(self._info["fill"]), np.uint8)       # bytes from the model
        if samples:
            out[...] = fill[block[4]]
        else:
            out[...] = fill[block[0]][:, None, None, None]
        eng = _engine.engine()
        if eng is None:
            raise UnsupportedFormatError(
                f"{self._file.path!r}: MIRAX is read by micro-reader-core's engine, which "
                "MICRO_READER_ENGINE=0 or MICRO_READER_NO_NATIVE turned off")
        region = [(s.start, s.stop) for s in block[:4]] + [(block[4].start, block[4].stop) if samples else (0, 1)]
        strides = list(out.strides[:4]) + [out.strides[4] if samples else out.itemsize]
        data, n = self._file._model.plan(self._k, self._level, region, strides)
        if n == 0:
            return out, 0
        rows = np.frombuffer(data, dtype=np.int64).reshape(n, _core.PLAN_COLUMNS).copy()
        rows[:, 0] = self._file._engine_files(eng)[rows[:, 0]]
        rows[:, 13] += out.__array_interface__["data"][0]
        codec = _engine.codec(self._file._model.codec(self._k, self._level), 1, 3)
        segment = int(rows[:, 5].max() * rows[:, 6].max()) * 3
        threads = _pool.decode_threads()
        hold = min(_memory.memory_limit(), min(threads, n) * (segment + (4 << 20)))
        try:
            with _memory.reserve(hold, "MIRAX images decoded by the read engine"):
                read = eng.read(rows, [codec], [], out, threads)
        except (ValueError, OSError) as exc:           # the engine names the file and offset
            raise CorruptFileError(str(exc)) from exc
        return out, read

    def _read_metadata(self):
        info = self._info
        sizes = {}
        if info["pixel_sizes"]:
            x, y = info["pixel_sizes"]
            down = info["levels"][self._level]["downsample"]
            for axis, v in (("x", x), ("y", y)):
                q = _quantity(v * down)
                if q is not None:
                    sizes[axis] = q
        channels = tuple(Channel(name=name or None, color=color) for name, color, _ in info["channels"])
        return Metadata(pixel_sizes=sizes, channels=channels or Metadata.unknown(1).channels)

    def _member_paths(self) -> set:
        return set(self._file._model.files)

    def close(self) -> None:
        self._closed = True


class _MrxsFile(File):
    backend = NAME
    format = "mrxs"

    def __init__(self, path: str, model, resolutions: str):
        self._model = model
        self._handles = [ThreadHandles(p) for p in model.files]
        self._numbers = None
        images = []
        for k, info in enumerate(model.images()):
            index = {"series": k}
            levels = [_MrxsImage(self, k, lv, info, dict(index, resolution=lv) if (lv or resolutions == "all")
                                 else dict(index))
                      for lv in range(len(info["levels"]))]
            for level in levels:
                level._resolutions = levels
            images.extend(levels if resolutions == "all" else levels[:1])
        for position, image in enumerate(images):
            image._position = position
        super().__init__(path, images)

    def _engine_files(self, eng) -> np.ndarray:
        numbers = self._numbers
        if numbers is None or numbers[0] is not eng:
            numbers = self._numbers = (eng, np.array([h.engine_file(eng) for h in self._handles], np.int64))
        return numbers[1]

    def _mosaic_levels(self, series, images):
        return None

    def _model_component(self, channel: int) -> int:
        """The R, G or B component (0, 1, 2) of the stored images that fluorescence
        channel *channel* is (tools/mrxs_parity.py compares it with OpenSlide's)."""
        return self._model.images()[0]["channels"][channel][2]

    def close(self) -> None:
        super().close()
        for h in self._handles:
            h.close()


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _MrxsFile:  # noqa: A001 - backend protocol
    _need_core(path)
    try:
        model = _core.MrxsModel(path)
    except ValueError as exc:
        text = str(exc)
        if text.startswith("unsupported"):
            raise UnsupportedFormatError(f"{path!r}: {text.split(': ', 1)[-1]}") from None
        raise CorruptFileError(f"{path!r}: {text.split(': ', 1)[-1]}") from None
    except OSError as exc:
        raise CorruptFileError(f"{path!r}: {exc}") from None
    return _MrxsFile(path, model, resolutions)
