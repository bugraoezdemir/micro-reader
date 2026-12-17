"""CZI read through micro-reader's Rust model (Workplan WP20, task RP1).

micro-reader-core opens the file (``micro_reader_core.CziModel``): its structure,
images, levels, parts, the embedded label and slide preview, metadata, and the read
engine's plan for every read. This module only wraps that model in micro-reader's
File and Image, the same as ``czi.py``'s Python reader gives them, which stays the
reference in tests (decision V-3 = a) and reads what the model leaves to it
(``needs_python``: compressed subblocks larger than the whole memory budget, JPEG XR
without jxrlib).
"""
from __future__ import annotations

import os
import warnings

import numpy as np

from .. import _engine, _memory, _pool
from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._io import ThreadHandles
from .._metadata import Channel, Metadata, Quantity

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python reader
    _core = None

def _raw_task_bytes() -> int:
    """Uncompressed pieces go to the engine in row bands of this size (czi.py's,
    read at each read: tests change it)."""
    from . import czi
    return czi.RAW_TASK_BYTES


def _stream_bytes() -> int:
    """The smallest decoded size the engine does not decode whole: above the whole memory
    budget (asked at each read: tests change it). The engine decodes a compressed subblock
    whole, holding its share of the budget, as it does TIFF segments (Workplan MR56 stage
    3); one larger than the whole budget is read in parts by the Python reader."""
    return _memory.memory_limit() + 1


def _engine_read(eng, rows, codecs, out, threads) -> int:
    """The engine reads a plan's rows (one place, so tests can count them)."""
    return eng.read(rows, codecs, [], out, threads)


def available() -> bool:
    return _core is not None and hasattr(_core, "CziModel") and _engine.engine() is not None


def _q(pair):
    return None if pair is None else Quantity(float(pair[0]), pair[1])


def _error(exc) -> Exception:
    kind = getattr(exc, "kind", "")
    cls = UnsupportedFormatError if kind == "unsupported" else CorruptFileError
    return cls(getattr(exc, "message", str(exc)))


class _RustCziImage(Image):
    """One readable of the model: a level-0 image, a resolution level, or a part."""

    def __init__(self, czi: "_RustCziFile", rid: int, position: int, name: str, index: dict):
        info = czi._model.readable(rid)
        self._czi, self._rid, self._info = czi, rid, info
        self._samples = info["samples"]
        self._file_dtype = np.dtype(info["dtype"])
        self._channel_ids = info["channel_ids"]
        self._codecs = None
        self._closed = False
        x, y = info["origin"]
        self._xy = (x, y)
        if info["zoom"] is not None:
            self.zoom = info["zoom"]
        if info["attachment"]:
            self._attachment = True
        super().__init__(position, info["axes"], info["shape"], self._file_dtype, name=name, index=index)

    def _engine_codecs(self) -> list:
        if self._codecs is None:
            from . import czi
            # raw reads skip as many bytes as czi.py's reader does (tests set it)
            self._codecs = [_engine.codec(c["kind"], c["itemsize"], c["samples"], colour=c["colour"],
                                          big_endian=c["big_endian"], bgr=c["bgr"],
                                          **({"gap": czi.SEPARATE_READ_BYTES} if c["kind"] == "raw" else {}))
                            for c in self._info["codecs"]]
        return self._codecs

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this CZI image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        planes, ys, xs = block[:3], block[3], block[4]
        ss = block[5] if self._samples > 1 else None
        shape = tuple(s.stop - s.start for s in block[:5]) + ((self._samples,) if ss is not None else ())
        out = np.zeros(shape, dtype=self.dtype)
        eng = _engine.engine()
        strides = list(out.strides) + ([] if ss is not None else [out.itemsize])
        try:
            data, n, left = self._czi._model.plan(
                self._rid, [(s.start, s.stop) for s in planes], (ys.start, ys.stop), (xs.start, xs.stop),
                strides, _raw_task_bytes(), _stream_bytes(), _engine.has("HAS_JXRLIB"))
        except _core.FormatError as exc:
            raise _error(exc) from None
        finally:
            self._czi._warn_late()
        if left:
            raise CorruptFileError(f"{self._czi.path!r}: {left} pieces the read engine cannot read")
        read = 0
        if n:
            rows = np.frombuffer(data, dtype=np.int64).reshape(n, _core.PLAN_COLUMNS).copy()
            rows[:, 0] = self._czi._engine_file(eng)
            rows[:, 13] += out.__array_interface__["data"][0]
            tile = self._info["tile"]
            segment = tile[0] * tile[1] * self._samples * self._file_dtype.itemsize
            threads = _pool.decode_threads()
            hold = min(_memory.memory_limit(), min(threads, n) * (segment + (4 << 20)))
            try:
                with _memory.reserve(hold, "CZI subblocks decoded by the read engine"):
                    read = _engine_read(eng, rows, self._engine_codecs(), out, threads)
            except (ValueError, OSError) as exc:          # the engine names file and offset
                raise CorruptFileError(str(exc)) from exc
        if ss is not None and (ss.start, ss.stop) != (0, self._samples):
            out = out[..., ss]
        return out, read

    @property
    def origin(self) -> tuple:
        """``(y, x)`` of the series' corner in the file's own pixel coordinates."""
        x, y = self._xy
        return (y, x)

    def read_region(self, *args, y: int = None, x: int = None, height: int = None,
                    width: int = None, **planes) -> np.ndarray:
        """As ``czi._CziImage.read_region``: a rectangle in the file's own pixel
        coordinates; parts outside the series' box are background (0)."""
        if args or None in (y, x, height, width):
            raise TypeError("read_region takes keywords only: read_region(y=, x=, height=, "
                            "width=, **planes) (micro-reader 0.4.2; it took (x, y, width, "
                            "height) by position before)")
        if width < 0 or height < 0:
            raise ValueError(f"negative region size {width} x {height}")
        ox, oy = self._xy
        ny, nx = self.shape[self.axes.index("y")], self.shape[self.axes.index("x")]
        y0, y1 = min(max(y - oy, 0), ny), min(max(y + height - oy, 0), ny)
        x0, x1 = min(max(x - ox, 0), nx), min(max(x + width - ox, 0), nx)
        y1, x1 = max(y0, y1), max(x0, x1)
        inside = self.read(**planes, y=slice(y0, y1), x=slice(x0, x1))
        if (y1 - y0, x1 - x0) == (height, width):
            return inside
        at = -3 if self._samples > 1 and not isinstance(planes.get("s"), (int, np.integer)) else -2
        shape = list(inside.shape)
        shape[at], shape[at + 1] = height, width
        out = np.zeros(shape, inside.dtype)
        index = [slice(None)] * out.ndim
        index[at] = slice(y0 + oy - y, y1 + oy - y)
        index[at + 1] = slice(x0 + ox - x, x1 + ox - x)
        out[tuple(index)] = inside
        return out

    def _read_metadata(self):
        from ._czi_metadata import STAGE
        try:
            md = self._czi._model.metadata(self._rid)
        finally:
            # reading a subblock's tags checks it as a read does, and may find damage
            self._czi._warn_late()
        position = {a: _q(q) for a, q in md["position"].items()}
        channels = tuple(Channel(name=c["name"], color=c["color"],
                                 emission_wavelength=_q(c["emission"]),
                                 excitation_wavelength=_q(c["excitation"]))
                         for c in md["channels"])
        return Metadata(pixel_sizes={a: _q(q) for a, q in md["pixel_sizes"].items()},
                        position=position, channels=channels,
                        coordinate_system=STAGE if md["coordinate_system"] is not None else None)

    def _read_plane_positions(self):
        from ._czi_metadata import STAGE
        return self._czi._model.plane_positions(self._rid, STAGE)

    def close(self) -> None:
        self._closed = True


class _RustCziFile(File):
    backend = "czi"

    def __init__(self, path: str, model, resolutions: str = "base", plates: bool = False):
        from .._stack import ChannelStack
        self.path = path
        self._model = model
        self._handles = ThreadHandles(path)
        self._number = None
        self.decode_cache = None
        for w in model.warnings:
            if w.startswith("DAMAGED CZI FILE"):
                from .czi import DamagedFileWarning
                warnings.warn(DamagedFileWarning(w), stacklevel=4)
            else:
                warnings.warn(w, stacklevel=4)
        listed = resolutions == "all"
        images = []
        for info in model.images():
            index = dict(info["index"])
            if listed:
                index["resolution"] = 0
            if info["parts"]:
                parts = [_RustCziImage(self, rid, len(images), name, dict(pindex))
                         for rid, name, pindex in info["parts"]]
                image = ChannelStack(len(images), parts, [(parts[k], j) for k, j in info["part_order"]],
                                     info["name"], index)
                if info["attachment"]:
                    for each in [image] + parts:
                        each._attachment = True
                levels = [image]
            else:
                levels = []
                for k, rid in enumerate(info["levels"]):
                    level_index = dict(index, resolution=k) if (k or listed) else dict(index)
                    name = info["name"] if k == 0 or info["attachment"] else f"{info['name']} resolution {k}"
                    levels.append(_RustCziImage(self, rid, len(images), name, level_index))
                image = levels[0]
                if len(levels) > 1:
                    for level in levels:
                        level._resolutions = levels
            if info["own_name"]:
                for level in levels:
                    level._own_name = info["own_name"]
            image._label = info["label"]
            images.extend(levels if listed else [image])
        for n, image in enumerate(images):
            image._position = n
        plate = self._plate(model.plate) if model.plate else None
        super().__init__(path, images, plates=[plate] if plate else [])

    @property
    def damage(self) -> dict:
        """The damage report, {} for a sound file: found at open, or by a read (a large
        file is checked on a sample at open, and each subblock when it is read)."""
        return self._model.damage or {}

    def _warn_late(self) -> None:
        """Warns of damage a read found, once."""
        w = self._model.take_late_warning()
        if w:
            from .czi import DamagedFileWarning
            warnings.warn(DamagedFileWarning(w), stacklevel=5)

    @property
    def _level0(self) -> list:
        """The full-resolution subblock entries, as czi.py's reader keeps them (for
        tests that look at what a file stores)."""
        from types import SimpleNamespace
        entries = _core.czi_structure(self.path)["entries"]
        level0 = [e for e in entries if e["level0"]] or entries
        return [SimpleNamespace(**e) for e in level0]

    def _plate(self, layout):
        from .._plate import Plate, Well, layout as layout_names
        wells = [(r, c) for r, c, _ in layout["wells"]]
        row_names, column_names = layout_names(layout["rows"], layout["columns"], wells, self.path)
        return Plate(name="", row_names=row_names, column_names=column_names,
                     wells=tuple(Well(r, c, name) for r, c, name in layout["wells"]))

    def _engine_file(self, eng) -> int:
        number = self._number
        if number is None or number[0] is not eng:
            number = self._number = (eng, self._handles.engine_file(eng))
        return number[1]

    def _declare_coordinate_systems(self):
        from .._spatial import CoordinateSystem
        from ._czi_metadata import STAGE
        return (CoordinateSystem(STAGE),)

    def _mosaic_levels(self, series: int, images: list):
        return self._model.mosaic_series.get(series)

    def canvas(self, **key):
        """As ``czi._CziFile.canvas``: all series composed on one canvas."""
        from .czi import KEY_DIMS
        unknown = set(key) - set(KEY_DIMS)
        if unknown:
            raise KeyError(f"canvas: unknown indices {sorted(unknown)}; "
                           f"it takes {sorted(KEY_DIMS)}")
        several = [level for level in self._model.levels if level in KEY_DIMS]
        missing = [level for level in several if level not in key]
        if missing:
            raise ValueError(f"{self.path!r} has several {' and '.join(missing)}s: "
                             f"canvas({missing[0]}=...) picks one")
        try:
            rid = self._model.canvas([(k, int(v)) for k, v in key.items()])
        except _core.FormatError as exc:
            raise ValueError(getattr(exc, "message", str(exc))) from None
        return _RustCziImage(self, rid, len(self.images), f"{os.path.basename(self.path)} canvas", dict(key))

    def close(self) -> None:
        super().close()
        self._handles.close()


def open_model(path: str, tiles: str, plates: bool):
    """The model of *path*, or None when the Python reader must read it; raises the
    model's refusals as micro-reader's errors."""
    try:
        model = _core.CziModel(path, tiles=tiles, plates=plates)
    except _core.FormatError as exc:
        raise _error(exc) from None
    if model.needs_python(_stream_bytes(), _engine.has("HAS_JXRLIB")) is not None:
        return None
    return model
