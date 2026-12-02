"""Leica images on the Rust model (Workplan RP3, MR56): micro-reader-core builds the
images of a Leica file (LIF, LOF, LIFEXT, XLIF, XLEF, XLCF) with the files it references,
their metadata and every read plan (crate micro-reader-formats, module ``lif::model``);
this module only wraps them in micro-reader's File, Image and Mosaic and hands the plans
to the read engine.

What the model decides, in Rust: the images (series, tiles, rotations, lambda scans; an
index only where some image has more than one), names, axes, the canvas of a tile scan
(``tiles="mosaic"``), the metadata (pixel sizes, channel names from the hardware setting,
LUT colours, wavelengths, stage and tile positions) and the coordinate system of each
series (one stage frame per session). Memory blocks in files and XLIF blocks of LOF frame
files are read by the engine; XLIF blocks of TIFF, JPEG, PNG or BMP frame files (decoded
whole in Rust and cached), layouts the engine does not express and reads with the engine
switched off are read in Rust without it (``LeicaFiles.read``).
"""
from __future__ import annotations

import warnings

import numpy as np

from .. import _engine, _pool
from .._base import File, Image
from .._errors import CorruptFileError
from .._io import ThreadHandles
from .._metadata import Channel, Metadata, Quantity
from .._mosaic import Mosaic
from .._spatial import CoordinateSystem
from . import _rust_error

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python reader
    _core = None


def available() -> bool:
    return _core is not None and hasattr(_core, "LeicaFiles")


def _engine_read(eng, rows, codecs, out, threads) -> int:
    """The engine reads a plan's rows (one place, so tests can count them)."""
    return eng.read(rows, codecs, [], out, threads)


def open(path: str, tiles: str = "separate") -> "ModelFile":  # noqa: A001 - backend protocol name
    try:
        model = _core.LeicaFiles(path, tiles == "mosaic")
    except ValueError as exc:
        raise _rust_error.error(exc) from None
    return ModelFile(path, model, model.info(), tiles)


def _q(t):
    return None if t is None else Quantity(t[0], t[1])


def _metadata(found: dict) -> Metadata:
    return Metadata(
        pixel_sizes={a: Quantity(v, u) for a, v, u in found["pixel_sizes"]},
        position={a: Quantity(v, u) for a, v, u in found["position"]},
        channels=tuple(Channel(name=name, color=color, emission_wavelength=_q(em))
                       for name, color, em in found["channels"]),
        index_values={a: Quantity(v, u) for a, v, u in found["index_values"]},
        coordinate_system=found["system"])


class ModelImage(Image):
    """One tile / rotation / wavelength of one Leica image."""

    exact_reads = True                  # Leica pixels are stored uncompressed

    def __init__(self, mfile: "ModelFile", k: int, e: dict, tile: bool = False, position: int = 0):
        super().__init__(position, e["axes"], tuple(e["shape"]), np.dtype(e["dtype"]), name=e["name"],
                         index=dict(e["index"]))
        #: the element's Name, set in LAS X (``_naming``: Leica names every image)
        self._own_name = e["name"] or None
        self._file, self._k, self._tile, self._info = mfile, k, tile, e
        self._closed = False

    @property
    def tile_position(self):
        """Deprecated: use ``image.metadata.position`` (the tile's position, as for every
        format). This tile's raw (FieldX, FieldY, PosX, PosY) from the TileScanInfo
        attachment; None for an image without tiles."""
        warnings.warn("LifImage.tile_position is deprecated: use image.metadata.position",
                      DeprecationWarning, stacklevel=2)
        try:
            return self._file._model.tile_position(self._k, self._tile)
        except ValueError as exc:
            raise _rust_error.error(exc) from None

    def _read_metadata(self):
        try:
            return _metadata(self._file._model.metadata(self._k, self._tile))
        except ValueError as exc:
            raise _rust_error.error(exc) from None

    def _read_block(self, block):
        from . import lif
        if self._closed:
            raise ValueError("this LIF image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        eng = _engine.engine()
        make = np.zeros if self._info["frames"] else np.empty    # frame gaps read as 0
        out = make(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        if eng is None or self._info["engine"] is not None:
            # TIFF / JPEG / PNG / BMP frame files, layouts the engine does not express, or
            # the engine switched off: read in Rust without it
            try:
                counted = self._file._model.read(
                    self._k, self._tile, [(s.start, s.stop) for s in block], list(out.strides),
                    out.reshape(-1).view(np.uint8), lif.RAW_TASK_BYTES, lif.SEPARATE_READ_BYTES,
                    _pool.decode_threads())
            except ValueError as exc:
                raise _rust_error.error(exc) from None
            except OSError as exc:
                raise CorruptFileError(str(exc)) from None
            return out, counted
        try:
            data, n, (item, values, row_bytes), extra, counted = self._file._model.plan(
                self._k, self._tile, [(s.start, s.stop) for s in block], list(out.strides),
                lif.RAW_TASK_BYTES, lif.SEPARATE_READ_BYTES)
        except ValueError as exc:
            raise _rust_error.error(exc) from None
        if n:
            rows = np.frombuffer(data, dtype=np.int64).reshape(n, _core.PLAN_COLUMNS).copy()
            rows[:, 0] = self._file._engine_files(eng, extra)[rows[:, 0]]
            rows[:, 13] += out.__array_interface__["data"][0]
            extra_args = {"gap": lif.SEPARATE_READ_BYTES}
            if row_bytes:
                extra_args["row_bytes"] = row_bytes
            codecs = [_engine.codec("raw", item, values, **extra_args)]
            try:
                _engine_read(eng, rows, codecs, out, _pool.decode_threads())
            except (ValueError, OSError) as exc:          # the engine names file and offset
                raise CorruptFileError(str(exc)) from exc
        return out, counted

    def close(self) -> None:
        self._closed = True


class ModelMosaic(Mosaic):
    """A tile scan's tiles on one canvas (``tiles="mosaic"``); its metadata is the first
    tile's, placed at the canvas corner (the scan's first pixel)."""

    def __init__(self, mfile: "ModelFile", k: int, e: dict, tiles: list, position: int):
        super().__init__(position, tiles, e["name"], dict(e["index"]))
        self._own_name = e["name"] or None
        self._file, self._k = mfile, k

    def _read_metadata(self):
        try:
            return _metadata(self._file._model.metadata(self._k, False))
        except ValueError as exc:
            raise _rust_error.error(exc) from None


class ModelFile(File):
    backend = "lif"

    def __init__(self, path: str, model, info: dict, tiles: str):
        self._model, self._info, self._tiles_option = model, info, tiles
        self.format = info["format"]
        self._handles: dict = {}                       # path -> ThreadHandles
        self._numbers = None
        tile_images = [ModelImage(self, k, e, tile=True) for k, e in enumerate(info["tiles"])]
        self._tile_images = tile_images
        images = []
        for k, e in enumerate(info["images"]):
            if e["mosaic"] is None:
                images.append(ModelImage(self, k, e, position=len(images)))
            else:
                parts = [(tile_images[t], y, x) for t, y, x in e["mosaic"]]
                images.append(ModelMosaic(self, k, e, parts, len(images)))
        super().__init__(path, images)

    def _engine_files(self, eng, extra) -> np.ndarray:
        """The engine's numbers of the model's files and of *extra* (LOF frame files)."""
        paths = list(self._info["files"]) + list(extra)
        numbers = np.empty(len(paths), np.int64)
        for k, p in enumerate(paths):
            h = self._handles.get(p)
            if h is None:
                h = self._handles.setdefault(p, ThreadHandles(p))
            numbers[k] = h.engine_file(eng)
        return numbers

    def _mosaic_levels(self, series: int, images: list):
        # tiles="mosaic" needs the tiles' stage positions and pixel sizes; a scan's flags are
        # the same for all its tiles, so the first tells
        md = getattr(images[0], "source", images[0]).metadata
        placed = all(a in md.position and a in md.pixel_sizes for a in "xy")
        return 0 if placed else None

    def _declare_coordinate_systems(self):
        return tuple(CoordinateSystem(i) for i in dict.fromkeys(self._info["systems"]) if i)

    def _member_files(self) -> set:
        """The referenced files (XLEF / XLCF / XLIF) and frame files the images come from
        (``group_files``)."""
        return set(self._info["sources"]) - {self.path}

    #: TIFF frame files open: none (decoded in Rust and closed again)
    _tiffs: list = []

    def close(self) -> None:
        super().close()
        handles, self._handles = self._handles, {}
        for h in handles.values():
            h.close()


__all__ = ["ModelFile", "ModelImage", "ModelMosaic", "available", "open"]
