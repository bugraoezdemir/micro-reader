"""Leica files read through the Rust model (Workplan RP3): the structure parsed
in Rust (``micro_reader_core.LifModel``: containers, memory blocks, references,
every image element and its sample layout) and reads of memory blocks in files
planned in Rust and run on the engine.

The rest of the Leica backend stays as it is: ``RustLifFile`` is ``_LifFile``
with its images, their sample layouts and what the metadata reads of their elements
(``LifModel.facts``, the dict ``_lif_metadata.facts`` takes with ElementTree) from the
Rust model, so no XML is parsed in Python; one logic turns the facts into metadata on
both routes. A layout the model refused is made again from the element's XML with
``_Layout``, so the error is the Python reader's own. ``RustLifImage`` reads through
the engine when its block is in a file and its samples lie on whole pixels
(``LifModel.needs_python`` is None), else as ``_LifImage`` does (XLIF frame files
among them). The default since it matches the Python reader on every Leica file
(decision V-3); ``MICRO_READER_LIF=python`` keeps the Python reader.
"""
from __future__ import annotations

import itertools
import xml.etree.ElementTree as ET

import numpy as np

from .. import _engine, _pool
from .._errors import CorruptFileError
from . import lif
from .lif import _ElementFacts, _FileBlock, _FrameBlock, _Layout, _LifFile, _LifImage

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python reader
    _core = None


def available() -> bool:
    return _core is not None and hasattr(_core, "LifModel")


def _engine_read(eng, rows, codecs, out, threads) -> int:
    """The engine reads a plan's rows (one place, so tests can count them)."""
    return eng.read(rows, codecs, [], out, threads)


class RustLifImage(_LifImage):
    """One tile / rotation of one Leica image, read through the engine where it can be."""

    def _engine_entry(self):
        k = getattr(self._block, "_entry", None)
        model = getattr(self._block, "_model", None)
        if k is None or model is None or _engine.engine() is None or model.needs_python(k) is not None:
            return None
        return model, k

    def _read_block(self, block):
        found = None if self._closed else self._engine_entry()
        if found is None:
            return super()._read_block(block)
        model, k = found
        lay = self._layout
        n = len(lay.axes)
        plane_spans, ys, xs = block[:n], block[n], block[n + 1]
        ss = block[n + 2] if lay.samples > 1 else slice(0, 1)
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        view = out if lay.samples > 1 else out[..., None]
        address = view.__array_interface__["data"][0]
        planes = []
        for key in itertools.product(*(range(s.start, s.stop) for s in plane_spans)):
            base = self._offset
            for axis, j in zip(lay.axes, key):
                base += lay.channel_offsets[j] if axis == "c" else j * lay.stride.get(axis, 0)
            dst = sum((j - s.start) * st for j, s, st in zip(key, plane_spans, view.strides))
            planes.append((base, dst))
        samples = [lay.sample_offsets[j] for j in range(ss.start, ss.stop)]
        strides = list(view.strides[n:n + 3])
        data, rows_n = model.plan(k, planes, (ys.start, ys.stop), (xs.start, xs.stop), samples, strides)
        if rows_n:
            eng = _engine.engine()
            rows = np.frombuffer(data, dtype=np.int64).reshape(rows_n, _core.PLAN_COLUMNS).copy()
            rows[:, 0] = self._block.handles.engine_file(eng)
            rows[:, 13] += address
            item, values = model.codec(k)
            codecs = [_engine.codec("raw", item, values, gap=lif.SEPARATE_READ_BYTES)]
            try:
                _engine_read(eng, rows, codecs, view, _pool.decode_threads())
            except (ValueError, OSError) as exc:          # the engine names file and offset
                raise CorruptFileError(str(exc)) from exc
        return out, self._counted(len(planes), ys, xs)

    def _counted(self, planes: int, ys, xs) -> int:
        """Values read, as ``_LifImage._read_rows`` counts them (per plane and row piece)."""
        lay = self._layout
        sy, sx, item = lay.stride["y"], lay.stride["x"], lay.dtype.itemsize
        per_task = max(1, lif.RAW_TASK_BYTES // max(1, sy))
        width = xs.stop - xs.start
        lowest = min(lay.sample_offsets)
        row_span = (width - 1) * sx + (max(lay.sample_offsets) - lowest) + item
        total = 0
        for y0 in range(ys.start, ys.stop, per_task):
            rows = min(ys.stop, y0 + per_task) - y0
            skipped = (sy - row_span) * (rows - 1)
            if rows == 1 or skipped <= (rows - 1) * lif.SEPARATE_READ_BYTES:
                total += ((rows - 1) * sy + row_span) // item
            else:
                total += rows * row_span // item
        return total * planes


class RustLifFile(_LifFile):
    """``_LifFile`` with its images collected from the Rust model."""

    image_class = RustLifImage

    def _collect(self, path: str, seen: frozenset) -> list:
        try:
            model = _core.LifModel(path)
        except ValueError as exc:
            raise CorruptFileError(str(exc)) from None
        self.format = model.format
        self._sources.extend(model.sources)
        self._model = model
        out = []
        for k, (name, where, block) in enumerate(model.entries(False)):
            if block[0] == "file":
                b = _FileBlock(self._handles_for(block[1]), block[2], block[3])
                b._entry, b._model = k, model
            else:
                b = _FrameBlock(self, [tuple(f) for f in block[1]], block[2], where)
            out.append((name, None, b, where))          # no XML element: the model's facts
        return out

    def _layout(self, k: int, element, where: str, block) -> _Layout:
        d = self._model.layout(k)
        if d is None:                       # refused: the Python reader's own error
            return _Layout(ET.fromstring(self._model.xml(k)), where, block.by_tags)
        lay = _Layout.__new__(_Layout)
        lay.dtype = np.dtype(d["dtype"])
        lay.size, lay.stride = dict(d["size"]), dict(d["stride"])
        lay.samples = d["samples"]
        lay.sample_offsets, lay.channel_offsets = list(d["sample_offsets"]), list(d["channel_offsets"])
        lay.axes = list(lif.PLANE_AXES)
        return lay

    def _facts(self, k: int, element) -> _ElementFacts:
        model = self._model
        return _ElementFacts(take=lambda: model.facts(k))


__all__ = ["RustLifFile", "RustLifImage", "available"]
