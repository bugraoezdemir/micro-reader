"""ND2 read through the Rust model (Workplan RP2): the structure parsed in Rust
(``micro_reader_core.Nd2Model``: chunk map, metadata, attributes, loops, every
frame's data range) and reads planned in Rust and run on the engine.

The rest of the ND2 backend stays as it is: ``RustNd2Parser`` is ``Nd2Parser``
with its structure, metadata, XY points, sample order and frame intervals from Rust
(the decoded picture metadata and experiment become Python dicts only when asked
for: plates and run files read them), and ``RustNd2Image`` reads through the engine
when the file allows (``Nd2Model.needs_python`` is None), else as ``_Nd2Image`` does.
Where the Rust metadata declines a value of a type the Python code would fail on,
the Python code runs, so its error stays the same. The default since
it matches the Python parser on every real ND2 (decision V-3);
``MICRO_READER_ND2=python`` keeps the Python parser.
"""
from __future__ import annotations

import builtins
import struct
import warnings

import numpy as np

from .. import _engine, _memory, _pool
from .._errors import CorruptFileError
from .._metadata import Channel, Metadata, Quantity
from . import _nd2_structure as structure
from .nd2 import Nd2Parser, _Nd2Image

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python parser
    _core = None


def available() -> bool:
    return _core is not None and hasattr(_core, "Nd2Model")


def _engine_read(eng, rows, codecs, out, threads) -> int:
    """The engine reads a plan's rows (one place, so tests can count them)."""
    return eng.read(rows, codecs, [], out, threads)


class RustNd2Parser(Nd2Parser):
    """``Nd2Parser`` with its structure from the Rust model."""

    def _read_structure(self, path: str) -> None:
        try:
            self._model = _core.Nd2Model(path)
        except ValueError as exc:
            raise CorruptFileError(f"{path!r}: {exc}") from None
        d = self._model.structure(False)
        a = d["attributes"]
        self.attrs = structure.Attributes(
            height=a["height"], width=a["width"], width_bytes=a["width_bytes"], components=a["components"],
            channels=a["channels"], bits_in_memory=a["bits_in_memory"], compression=a["compression"],
            sequence_count=a["sequence_count"])
        self.loops = [structure.Loop(kind, count, level) for kind, count, level in d["loops"]]
        self._trees = None
        self.frames = dict(d["frames"])
        self._codecs = None

    def _decoded(self):
        if self._trees is None:
            self._trees = self._model.trees()
        return self._trees

    @property
    def picture(self) -> dict:
        """The decoded picture metadata, as ``Nd2Parser.picture`` (made on demand)."""
        return self._decoded()[0]

    @property
    def experiment(self) -> dict:
        return self._decoded()[1]

    def stored_order(self, samples: int):
        order = self._model.sample_order(samples)
        return tuple(order) if order is not None else None

    def placed(self) -> bool:
        there = self._model.placed()
        return super().placed() if there is None else there

    def point_names(self) -> list:
        names = self._model.point_names()
        return super().point_names() if names is None else names

    def time_step(self, position: int):
        return self._model.time_step(self.path, position)

    def frame_data(self, number: int):
        return self._model.frame_data(number)

    def _stamp(self, fh, number: int) -> float:
        fh.seek(self._model.stamp_at(number))
        return struct.unpack("<d", fh.read(8))[0]

    def engine_ready(self) -> bool:
        """Whether reads go through the engine: an engine, and frames it can read."""
        from ._czi_rust import _stream_bytes             # the memory budget's streaming size
        stream = _stream_bytes()
        return _engine.engine() is not None and self._model.needs_python(stream) is None

    def engine_file(self, eng) -> int:
        # the handles' own number: a run closes members past its open-file limit, and
        # ThreadHandles.engine_file opens the file again in the engine after a close
        return self.handles.engine_file(eng)

    def engine_codecs(self) -> list:
        if self._codecs is None:
            from . import nd2
            kind, item, samples = self._model.codec()
            # raw reads skip as many bytes between rows as nd2.py's reader does (tests set it)
            extra = {"gap": nd2.SEPARATE_READ_BYTES} if kind == "raw" else {}
            self._codecs = [_engine.codec(kind, item, samples, **extra)]
        return self._codecs


class RustNd2Image(_Nd2Image):
    """One XY position, read through the engine where the file allows."""

    def _read_metadata(self):
        f = self._f
        shape = dict(zip(self.axes, self.shape))
        m = f._model.metadata(self._p, shape.get("c", 1), shape["y"], shape["x"], f.time_step(self._p))
        if m is None:                                   # a value Python fails on: its error
            return super()._read_metadata()
        for _ in range(m["periods_warnings"]):
            warnings.warn(f"{f.path!r}: the time loop has periods of different intervals: the "
                          "t step is their mean, and no one step describes the series",
                          stacklevel=3)
        units = {"x": "micrometer", "y": "micrometer", "z": "micrometer", "t": "millisecond"}
        sizes = {axis: Quantity(value, units[axis]) for axis, value in m["sizes"]}
        nm = (lambda v: None if v is None else Quantity(v, "nanometer"))
        channels = tuple(Channel(name=name, color=color, emission_wavelength=nm(em),
                                 excitation_wavelength=nm(ex))
                         for name, color, em, ex in m["channels"])
        position, system = {}, None
        if m["position"] is not None:
            from ._nd2_metadata import STAGE
            x, y = m["position"]
            position = {"x": Quantity(x, "micrometer"), "y": Quantity(y, "micrometer")}
            system = STAGE
        return Metadata(pixel_sizes=sizes, position=position, channels=channels,
                        coordinate_system=system)

    def _read_block(self, block):
        f = self._f
        if self._closed or not f.engine_ready():
            return super()._read_block(block)
        ts, cs, zs, ys, xs = block[:5]
        ss = block[5] if self._rgb else slice(0, 1)
        out_shape = tuple(s.stop - s.start for s in block)
        out = np.zeros(out_shape, dtype=self.dtype)
        view = out if self._rgb else out[..., None]          # always (..., s)
        stored = None
        if f._stored is not None:
            stored = [int(x) for x in f._stored]
        strides = list(view.strides)
        data, n = f._model.plan(self._p, (ts.start, ts.stop), (cs.start, cs.stop), (zs.start, zs.stop),
                                (ys.start, ys.stop), (xs.start, xs.stop), (ss.start, ss.stop), strides, stored)
        read = 0
        if n:
            eng = _engine.engine()
            rows = np.frombuffer(data, dtype=np.int64).reshape(n, _core.PLAN_COLUMNS).copy()
            rows[:, 0] = f.engine_file(eng)
            rows[:, 13] += view.__array_interface__["data"][0]
            a = f.attrs
            threads = _pool.decode_threads()
            frame = a.height * a.width_bytes
            hold = min(_memory.memory_limit(), min(threads, n) * (frame + (4 << 20))) \
                if a.compression == "lossless" else 0
            try:
                with _memory.reserve(hold, "ND2 frames decoded by the read engine"):
                    read = _engine_read(eng, rows, f.engine_codecs(), view, threads)
            except (ValueError, OSError) as exc:          # the engine names file and offset
                raise CorruptFileError(str(exc)) from exc
            if a.compression != "lossless":
                # counted as nd2.py's reader counts: every component of the rows (whole
                # rows) or of the columns (narrow reads) of each frame read
                from . import nd2
                width = xs.stop - xs.start
                skipped = a.width_bytes - width * f.pixel_bytes
                whole = width * 2 >= a.width or skipped <= nd2.SEPARATE_READ_BYTES
                frames = len({(int(r[1])) for r in rows})
                read = frames * (ys.stop - ys.start) * (a.width if whole else width) * a.components
        return out, read


__all__ = ["RustNd2Parser", "RustNd2Image", "available", "builtins"]
