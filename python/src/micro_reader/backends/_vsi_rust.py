"""cellSens VSI read through Rust (Workplan RP4, decision MR-17: the whole model in
Rust): ``micro_reader_core.VsiModel`` parses the ``.vsi``'s metadata tree, pairs its
volumes with the ETS files of its image folder, reconciles their dimension slots,
names the images and gathers the facts their metadata is made from; it reads the ETS
headers and tile tables and plans the reads, which the engine runs (raw, JPEG, lossless
JPEG, JPEG 2000, PNG tiles). This module only wraps the model's images; the macro
picture is the TIFF route's, as on the Python route. The default since the speed session
(decision MR-16, task MR48): ``MICRO_READER_VSI=rust``.
"""
from __future__ import annotations

import os
import struct
import warnings

import numpy as np

from .. import _engine, _memory, _parts, _pool
from .._errors import CompositeWarning, CorruptFileError, UnsupportedFormatError
from .._io import ThreadHandles
from . import vsi
from . import _rust_error

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python reader
    _core = None

#: ETS compression -> the engine's codec
CODECS = {0: "raw", 2: "jpeg", 5: "jpeg", 3: "jpeg2k", 8: "png"}


def available() -> bool:
    return _core is not None and hasattr(_core, "VsiModel")


def _error(exc: ValueError):
    return _rust_error.error(exc)


class _Ets:
    """What an image needs of its ETS (the model holds the tables)."""

    def __init__(self, model, k: int, info: dict):
        self.model, self.k, self.path = model, k, info["ets_path"]
        self.components = info["components"]
        self.dtype = np.dtype(info["dtype"])
        self.levels = info["levels"]
        self.tile = tuple(info["tile"])
        self.compression = info["compression"]
        n = min(self.components, 40 // self.dtype.itemsize)
        self.fill = np.frombuffer(struct.pack("<10I", *info["background"]),
                                  self.dtype.newbyteorder("<"), count=n).copy()
        self._handles = ThreadHandles(self.path)

    def close(self) -> None:
        self._handles.close()


class RustVsiImage(vsi._VsiImage):
    def _facts(self):
        return self._rust_facts

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this VSI image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        eng = _engine.engine()
        if eng is None:
            raise UnsupportedFormatError(
                f"{self._ets.path!r}: VSI on the Rust route is read by micro-reader-core's engine, which "
                "MICRO_READER_ENGINE=0 or MICRO_READER_NO_NATIVE turned off")
        ets = self._ets
        ts, cs, zs, ys, xs = block[:5]
        ss = block[5] if self._rgb else slice(0, 1)
        out = np.empty(tuple(s.stop - s.start for s in block), self.dtype)
        view = out if self._rgb else out[..., None]
        planes = [(t, c, z, (t - ts.start) * view.strides[0] + (c - cs.start) * view.strides[1]
                   + (z - zs.start) * view.strides[2])
                  for t in range(ts.start, ts.stop) for c in range(cs.start, cs.stop)
                  for z in range(zs.start, zs.stop)]
        data, n = ets.model.plan(ets.k, self._level, planes, (ys.start, ys.stop), (xs.start, xs.stop),
                                 (ss.start, ss.stop), list(view.strides[3:6]))
        th, tw = ets.tile
        covered = len(planes) * ((ys.stop - 1) // th - ys.start // th + 1) * ((xs.stop - 1) // tw - xs.start // tw + 1)
        if n < covered:
            # tiles the file does not store take the fill value; only then is the block filled
            # first (a whole slide region filled for nothing cost a third of its read)
            fill = np.zeros(ets.components, self.dtype)
            fill[:len(self._fill)] = self._fill[:ets.components]
            view[...] = fill[ss]
        if n == 0:
            return out, 0
        rows = np.frombuffer(data, dtype=np.int64).reshape(n, _core.PLAN_COLUMNS).copy()
        rows[:, 0] = ets._handles.engine_file(eng)
        rows[:, 13] += view.__array_interface__["data"][0]
        item = ets.dtype.itemsize
        codec = _engine.codec(CODECS[ets.compression], item, ets.components)
        segment = th * tw * ets.components * item
        threads = _pool.decode_threads()
        hold = min(_memory.memory_limit(), min(threads, n) * (segment + (4 << 20)))
        try:
            with _memory.reserve(hold, "ETS tiles decoded by the read engine"):
                read = eng.read(rows, [codec], [], view, threads)
        except (ValueError, OSError) as exc:            # the engine names the file and offset
            raise _rust_error.error(exc) from exc
        return out, read


def open_file(path: str):
    """``vsi.open`` on the Rust model."""
    stem = os.path.splitext(os.path.basename(path))[0]
    bare = _parts.read_head(path)[:3] == b"SIS"
    folder = None if bare else _parts.find(os.path.dirname(path), "_" + stem + "_")
    try:
        model = _core.VsiModel(path, folder if folder and os.path.isdir(folder) else None)
    except ValueError as exc:
        raise _error(exc) from None
    for text in model.warnings:
        warnings.warn(CompositeWarning(text), stacklevel=4)
    owned, images = [], []
    try:
        for k, info in enumerate(model.images()):
            ets = _Ets(model, k, info)
            owned.append(ets)
            slots = dict(info["slots"])
            t, c, z = info["extents"]
            levels = [RustVsiImage(len(images), info["name"], ets, level, tuple(info["size"]), slots,
                                   {"t": t, "c": c, "z": z}, None, ets.fill) for level in range(ets.levels)]
            for level in levels:
                level._resolutions = levels
                level._rust_facts = info["facts"]
            for level_k, level in enumerate(levels):
                level.index = {"series": len(images), "resolution": level_k}
            if not model.bare:
                levels[0]._own_name = info["own_name"]
            images.append(levels[0])
        if model.bare:
            return vsi._VsiFile(path, images, owned, "ets")
        macro = vsi._macro(path, len(images))
        if macro is not None:
            owned.append(macro._file)
            images.append(macro)
        if not images:
            raise CorruptFileError(f"{path!r}: no image (no ETS file matches the metadata)")
    except BaseException:
        for item in owned:
            item.close()
        raise
    return vsi._VsiFile(path, images, owned)
