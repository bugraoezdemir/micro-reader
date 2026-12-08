"""OIR files read through the Rust model (Workplan RP4): the blocks, continuation files,
planes, frame, channel order and the facts the metadata is made from parsed in Rust
(``micro_reader_core.OirModel``), reads planned in Rust and run on the engine.

``RustOirImage`` is ``_OirImage`` with its structure from the model, so no XML is parsed
in Python; one logic (``_OirImage._read_metadata``) turns the facts into metadata on both
routes. A plane whose pixel blocks do not end on whole samples is read as ``_OirImage``
reads it. The default since the speed session (decision MR-16, task MR48):
``MICRO_READER_OIR=rust``.
"""
from __future__ import annotations

import itertools
import os

import numpy as np

from .. import _engine, _parts, _pool
from .._errors import UnsupportedFormatError
from .._io import ThreadHandles
from . import oir
from . import _rust_error

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python reader
    _core = None


def available() -> bool:
    return _core is not None and hasattr(_core, "OirModel")


class RustOirImage(oir._OirImage):
    def __init__(self, path: str):                     # noqa: D107 - the Python reader's, from the model
        try:
            model = _core.OirModel(path)
        except ValueError as exc:
            err = _rust_error.error(exc)
            if isinstance(err, UnsupportedFormatError):
                raise UnsupportedFormatError(f"{path!r}: {err}") from None
            raise err from None
        info = model.info()
        if not info["has_frames"] or not info["has_pairs"]:
            stem = os.path.splitext(os.path.basename(path))[0]
            pixels = _parts.find(os.path.dirname(path), stem + ".hdf5")
            if not info["has_pairs"] and pixels is not None:
                raise UnsupportedFormatError(
                    f"{path!r}: a FluoView overview map, its pixels in "
                    f"{os.path.basename(pixels)!r}: not read yet")
            raise UnsupportedFormatError(f"{path!r}: OIR file without image data")
        if info["missing"]:
            oir._continuations(path)                    # its MissingImagesWarning
        self._model = model
        self._paths = list(model.paths)
        self._luts = dict(info["luts"])
        self._lit = dict(info["lit"])
        self._lsm = info["has_lsm"]
        self._facts = (model.facts(), list(info["z_steps"]))
        width, height, depth = info["width"], info["height"], info["depth"]
        self._file_dtype = np.dtype({1: "<u1", 2: "<u2", 4: "<f4"}[depth])
        self._row_bytes = width * depth
        lambdas, times, zs = list(info["lambdas"]), list(info["times"]), list(info["zs"])
        self._channel_ids = list(info["channels"])
        self._ids = (lambdas, times, zs)
        self._handles = [ThreadHandles(p) for p in self._paths]
        self._numbers = None
        self._closed = False
        self._lam = 0
        shape = (len(times), len(self._channel_ids), len(zs), height, width)
        oir.Image.__init__(self, 0, "tczyx", shape, self._file_dtype, name=os.path.basename(path))

    @property
    def _planes(self):
        """The planes as ``_OirImage`` keeps them (for the planes the engine does not read)."""
        planes = self.__dict__.get("_planes_cache")
        if planes is None:
            planes = {}
            for key, blocks in self._model.planes().items():
                parts = [(f, o, n) for f, o, n, _s in blocks]
                planes[tuple(key)] = (parts, list(itertools.accumulate([0] + [n for _, _, n in parts])))
            self.__dict__["_planes_cache"] = planes
        return planes

    def _frame_position(self, lam: int, t: int, z: int, axis: str):
        return self._model.frame_position(lam, t, z, axis)

    def _engine_files(self, eng) -> np.ndarray:
        numbers = self._numbers
        if numbers is None or numbers[0] is not eng:
            numbers = self._numbers = (eng, np.array([h.engine_file(eng) for h in self._handles], np.int64))
        return numbers[1]

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this OIR image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        eng = _engine.engine()
        if eng is None:
            return super()._read_block(block)
        ts, cs, zs, ys, xs = block
        out = np.zeros(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        try:
            data, n = self._model.plan(self._lam, (ts.start, ts.stop), (cs.start, cs.stop), (zs.start, zs.stop),
                                       (ys.start, ys.stop), (xs.start, xs.stop), list(out.strides))
        except ValueError as exc:
            if str(exc).startswith("unsupported"):        # blocks off whole samples
                return super()._read_block(block)
            raise
        if n == 0:
            return out, 0
        rows = np.frombuffer(data, dtype=np.int64).reshape(n, _core.PLAN_COLUMNS).copy()
        rows[:, 0] = self._engine_files(eng)[rows[:, 0]]
        rows[:, 13] += out.__array_interface__["data"][0]
        # codec 1: the bytes of a sample a block boundary splits (``Oir::plan``)
        codecs = [_engine.codec("raw", self._file_dtype.itemsize, 1, gap=oir.SEPARATE_READ_BYTES),
                  _engine.codec("raw", 1, 1, gap=oir.SEPARATE_READ_BYTES)]
        try:
            read = eng.read(rows, codecs, [], out, _pool.decode_threads())
        except (ValueError, OSError) as exc:           # the engine names the file and offset
            raise _rust_error.error(exc) from exc
        return out, read
