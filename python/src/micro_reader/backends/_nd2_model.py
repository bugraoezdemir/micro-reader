"""ND2 images on the Rust model (Workplan RP2, MR56): micro-reader-core builds the images
of an ND2 file -- or of the NIS-Elements well-plate run it belongs to -- and plans every
read (crate micro-reader-formats, module ``nd2::model``); this module only wraps them in
micro-reader's File and Image and hands the plans to the read engine.

What the model decides, in Rust: the checks of opening and their warnings, the images
(XY positions; RGB samples in R, G, B(, A) order), their names and labels, the plate of a
file whose XY points are named after wells and of a well-plate run (layout from the
NIS-Elements job, else the smallest standard plate), each image's metadata and per read
the engine's rows. Legacy ND2 (JPEG 2000) is ``_nd2_legacy``'s.

With the engine switched off after opening (tests compare the routes), reads go to the
file opened on the Python route.
"""
from __future__ import annotations

import os
import types
import warnings

import numpy as np

from .. import _engine, _memory, _pool
from .._base import File, Image
from .._errors import CorruptFileError
from .._io import ThreadHandles
from .._metadata import Channel, Metadata, Quantity
from .._plate import Plate, Well
from .._spatial import CoordinateSystem
from . import _rust_error

#: the Rust model's warning kinds
_WARNINGS = {"user": UserWarning}

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python route
    _core = None


def available() -> bool:
    return _core is not None and hasattr(_core, "Nd2Files")


def _engine_read(eng, rows, codecs, out, threads) -> int:
    """The engine reads a plan's rows (one place, so tests can count them)."""
    return eng.read(rows, codecs, [], out, threads)


def open(path: str, plates: bool, multifile: bool) -> "ModelFile":  # noqa: A001 - backend protocol name
    try:
        model = _core.Nd2Files(path, plates, multifile)
    except ValueError as exc:
        raise _rust_error.error(exc) from None
    info = model.info()
    for kind, text in info["warnings"]:
        warnings.warn(_rust_error.WARNINGS.get(kind, _WARNINGS.get(kind, UserWarning))(text), stacklevel=3)
    return ModelFile(path, model, info, (plates, multifile))


class ModelImage(Image):
    """One XY position of a file, or one field of a well-plate run."""

    def __init__(self, mfile: "ModelFile", k: int, e: dict):
        unit = e["read_unit"]
        index = e["index"]
        super().__init__(k, e["axes"], tuple(e["shape"]), np.dtype(e["dtype"]), name=e["name"],
                         read_unit=tuple(unit) if unit else None,
                         index=dict(index) if index else None)
        if e["label"]:
            self._label = e["label"]
        self._file, self._k, self._info = mfile, k, e
        self._closed = False
        if mfile.format == "nd2-run":
            # the files of a run's field (File.files: every member of the run)
            self._member_paths = self._run_member_paths
        order = e["sample_order"]
        self._sample_order = tuple(order) if order and len(self.axes) == 6 else None

    @property
    def sample_order(self):
        """The order the file stores the RGB samples in, e.g. ``("B", "G", "R")`` (Nikon
        colour cameras); None when the file does not state it or the image has one sample.
        Reads always give R, G, B(, A) on the ``s`` axis."""
        return self._sample_order

    def _read_block(self, block):
        from . import nd2
        if self._closed:
            raise ValueError("this ND2 image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        eng = _engine.engine()
        if eng is None:                                   # switched off after the file opened
            return self._file._older_image(self._k)._read_block(block)
        out = np.zeros(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        try:
            data, n, codecs, counted, lossless = self._file._model.plan(
                self._k, [(s.start, s.stop) for s in block], list(out.strides), nd2.SEPARATE_READ_BYTES)
        except ValueError as exc:
            raise _rust_error.error(exc) from None
        if not n:
            return out, 0
        rows = np.frombuffer(data, dtype=np.int64).reshape(n, _core.PLAN_COLUMNS).copy()
        rows[:, 13] += out.__array_interface__["data"][0]
        specs = []
        threads = _pool.decode_threads()
        segment = self._info["segment_bytes"]
        band = 0
        for kind, item, samples, row_bytes in codecs:
            extra = {"gap": nd2.SEPARATE_READ_BYTES} if kind == "raw" else {}
            if row_bytes:
                extra["row_bytes"] = row_bytes
            if kind == "jpeg2k" and _memory.should_stream(segment):
                # a frame too large to decode whole: each read decodes its own region,
                # in bands of rows within the budget (legacy ND2)
                band = extra["area"] = max(1, min(8 << 20, _memory.memory_limit() // 4))
            specs.append(_engine.codec(kind, item, samples, **extra))
        hold = 0
        if band:
            hold = min(_memory.memory_limit(), min(threads, n) * band)
        elif lossless:
            hold = min(_memory.memory_limit(), min(threads, n) * (segment + (4 << 20)))
        used = sorted({int(f) for f in rows[:, 0]})
        files = self._file._enter(eng, used)
        try:
            rows[:, 0] = files[rows[:, 0]]
            with _memory.reserve(hold, "ND2 frames decoded by the read engine"):
                read = _engine_read(eng, rows, specs, out, threads)
        except (ValueError, OSError) as exc:              # the engine names file and offset
            raise CorruptFileError(str(exc)) from exc
        finally:
            self._file._leave(used)
        return out, read if lossless else counted

    def _read_metadata(self):
        try:
            m = self._file._model.metadata(self._k)
        except ValueError as exc:
            raise _rust_error.error(exc) from None
        except OSError as exc:
            raise CorruptFileError(str(exc)) from None
        for _ in range(m["periods_warnings"]):
            warnings.warn(f"{self._file._info['files'][0]!r}: the time loop has periods of different "
                          "intervals: the t step is their mean, and no one step describes the series",
                          stacklevel=3)
        units = {"x": "micrometer", "y": "micrometer", "z": "micrometer", "t": "millisecond"}
        sizes = {axis: Quantity(value, units[axis]) for axis, value in m["sizes"]}

        def nm(v):
            return None if v is None else Quantity(v, "nanometer")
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

    def _run_member_paths(self) -> set:
        paths = self._file._info["files"]
        return {os.path.normcase(os.path.abspath(paths[k])) for k in self._info["files"]}

    def close(self) -> None:
        self._closed = True


class ModelFile(File):
    backend = "nd2"

    def __init__(self, path: str, model, info: dict, options: tuple):
        from ._nd2_run import _OpenLimit
        self.format = info["format"]
        self._model, self._info, self._options = model, info, options
        self._members = [types.SimpleNamespace(handles=ThreadHandles(p)) for p in info["files"]]
        self._limit = _OpenLimit() if len(self._members) > 1 else None
        self._older_file = None
        images = [ModelImage(self, k, e) for k, e in enumerate(info["images"])]
        plates = [Plate(name=p["name"], row_names=tuple(p["row_names"]),
                        column_names=tuple(p["column_names"]),
                        wells=tuple(Well(r, c, f"{p['row_names'][r]}{p['column_names'][c]}")
                                    for r, c in p["wells"]))
                  for p in info["plates"]]
        super().__init__(path, images, plates=plates)

    def _enter(self, eng, used) -> np.ndarray:
        """The engine's numbers of the files *used* by a read, which stay open until
        ``_leave``; a run keeps at most ``_nd2_run.OPEN_FILES`` open between reads."""
        numbers = np.zeros(len(self._members), np.int64)
        for k in used:
            member = self._members[k]
            if self._limit is not None:
                self._limit.enter(member)
            numbers[k] = member.handles.engine_file(eng)
        return numbers

    def _leave(self, used) -> None:
        if self._limit is not None:
            for k in used:
                self._limit.leave(self._members[k])

    def _older_image(self, k: int):
        """Image *k* on the Python route (the engine was switched off after opening)."""
        if self._older_file is None:
            from . import nd2
            plates, multifile = self._options
            self._older_file = nd2.open_python(self.path, plates=plates, multifile=multifile)
        return self._older_file.images[k]

    def _declare_coordinate_systems(self):
        from ._nd2_metadata import STAGE
        try:
            placed = self._model.placed()
        except ValueError as exc:
            raise _rust_error.error(exc) from None
        return (CoordinateSystem(STAGE),) if placed else ()

    def close(self) -> None:
        super().close()
        for member in self._members:
            member.handles.close()
        if self._older_file is not None:
            self._older_file.close()
