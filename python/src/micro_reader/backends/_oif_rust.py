"""Olympus OIF / OIB read through Rust (Workplan RP4): the file set -- an OIF's storage
folder or an OIB's compound file and ``OibInfo.txt`` -- the settings, the plane TIFFs'
layouts and read plans made in Rust (``micro_reader_core.OifModel``), the planes read on
the engine. Which plane is which, the sizes and the metadata are one logic on both
routes (backends/oif.py). A plane TIFF that is not stored raw is decoded by tifffile, as
on the Python route. The default since the speed session (decision MR-16, task MR48):
``MICRO_READER_OIF=rust``.
"""
from __future__ import annotations

import os
import warnings

import numpy as np

from .. import _engine, _parts, _pool
from .._errors import CorruptFileError
from .._io import ThreadHandles
from . import oif
from . import _rust_error

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python reader
    _core = None


def available() -> bool:
    return _core is not None and hasattr(_core, "OifModel")


def _error(exc: ValueError):
    return _rust_error.error(exc)


class _Bytes:
    """Positioned reads of a file of the set, through the model (``_PlaneFile``)."""

    def __init__(self, model, name: str):
        self._model, self._name = model, name

    def read(self, offset: int, size: int) -> bytes:
        try:
            return self._model.read(self._name, offset, size)
        except ValueError as exc:
            raise _error(exc) from None


class RustFiles:
    """``_OibFiles`` / ``_OifFiles`` on the Rust model."""

    def __init__(self, path: str):
        self.path = path
        folder = None
        if not (path.lower().endswith(".oib") or _parts.read_head(path)[:8] == oif._cfb.MAGIC):
            folder = _parts.find(os.path.dirname(path), os.path.basename(path) + oif.STORAGE_SUFFIX)
            if folder is None or not os.path.isdir(folder):
                raise CorruptFileError(f"{path!r}: its storage folder "
                                       f"{os.path.basename(path) + oif.STORAGE_SUFFIX!r} is missing")
        try:
            self.model = _core.OifModel(path, folder)
        except ValueError as exc:
            raise _error(exc) from None
        self.format = self.model.format
        self._names = self.model.names()
        self._handles: dict = {}
        self._numbers: dict = {}

    def names(self) -> list:
        return list(self._names)

    def read(self, name: str) -> bytes:
        return self._read(name, 0, self.model.size(name))

    def _read(self, name, offset, size):
        try:
            return self.model.read(name, offset, size)
        except ValueError as exc:
            raise _error(exc) from None

    def size(self, name: str) -> int:
        return self.model.size(name)

    def pieces(self, name: str, offset: int, size: int):
        return [(_Bytes(self.model, name), offset, size)]

    def head(self) -> dict:
        return self.model.head()

    def engine_files(self, eng, numbers) -> np.ndarray:
        """The engine's numbers of the set's files *numbers* (opened when first read)."""
        files = None
        out = np.empty(len(numbers), np.int64)
        for i, k in enumerate(numbers):
            k = int(k)
            got = self._numbers.get((id(eng), k))
            if got is None:
                if files is None:
                    files = self.model.files()
                handles = self._handles.get(k)
                if handles is None:
                    handles = self._handles[k] = ThreadHandles(files[k])
                got = self._numbers[(id(eng), k)] = handles.engine_file(eng)
            out[i] = got
        return out

    def close(self) -> None:
        for h in self._handles.values():
            h.close()
        self._handles.clear()
        self._numbers.clear()
        forget = getattr(self.model, "forget", None)     # the files the model keeps open
        if forget is not None:
            forget()


class RustLayout:
    """``_Layout`` from the Rust model; a plane the model cannot lay out (not a classic
    TIFF of one sample) is parsed by tifffile, as on the Python route."""

    def __new__(cls, files, name: str):
        try:
            d = files.model.layout(name)
        except ValueError as exc:
            if str(exc).startswith("unsupported: "):
                try:
                    return oif._Layout(files, name)
                except ImportError:
                    # tifffile is test-only (Workplan MR56 stage 6): the Rust reason
                    raise _error(exc) from None
            raise _error(exc) from None
        self = object.__new__(cls)
        self.rows, self.cols = d["rows"], d["cols"]
        self.dtype = np.dtype(d["dtype"])
        self.raw = d["raw"]
        self.offsets, self.counts = tuple(d["offsets"]), tuple(d["counts"])
        self.rows_per_strip = d["rows_per_strip"]
        return self

    def __init__(self, files, name: str):              # set in __new__
        pass


class RustOifImage(oif._OifImage):
    def _read_plane(self, name: str, ys: slice, xs: slice, dest: np.ndarray) -> int:
        layout = self._layout(name)
        if not layout.raw and isinstance(layout, RustLayout):
            # a compressed plane TIFF, decoded in Rust (Workplan MR56 stage 6)
            try:
                data = self._files.model.decode_plane(name)
            except ValueError as exc:
                if not str(exc).startswith("unsupported"):
                    raise _error(exc) from None
            else:
                plane = np.frombuffer(data, layout.dtype.newbyteorder("=")).reshape(layout.rows, layout.cols)
                dest[...] = plane[ys, xs]
                return layout.rows * layout.cols
        return super()._read_plane(name, ys, xs, dest)

    def _layout(self, name: str):
        layout = self._layouts.get(name)
        if layout is None:
            layout = RustLayout(self._files, name)
            if (layout.rows, layout.cols, layout.dtype) != (self._first.rows, self._first.cols, self._first.dtype):
                raise CorruptFileError(f"{self._path!r}: plane {name!r} is "
                                       f"{layout.rows} x {layout.cols} {layout.dtype}, the "
                                       f"first {self._first.rows} x {self._first.cols} "
                                       f"{self._first.dtype}")
            with self._lock:
                self._layouts[name] = layout
        return layout

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        eng = _engine.engine()
        if eng is None:
            return super()._read_block(block)
        ts, cs, zs, ys, xs = block
        out = np.zeros(tuple(s.stop - s.start for s in block), self.dtype)
        raw, other = [], []
        for t in range(ts.start, ts.stop):
            for c in range(cs.start, cs.stop):
                for z in range(zs.start, zs.stop):
                    name = self._planes.get((t, c, z))
                    if name is None:
                        continue                     # missing plane (warned at open): zeros
                    dst = (t - ts.start) * out.strides[0] + (c - cs.start) * out.strides[1] \
                        + (z - zs.start) * out.strides[2]
                    (raw if self._layout(name).raw else other).append((name, dst, (t, c, z)))
        read = 0
        if raw:
            model = self._files.model
            try:
                data, n = model.plan([(name, dst) for name, dst, _ in raw], (ys.start, ys.stop),
                                     (xs.start, xs.stop), [out.strides[3], out.strides[4]])
            except ValueError as exc:
                if not str(exc).startswith("unsupported"):
                    raise _error(exc) from None
                other += raw                           # strips off whole samples: tifffile
                n = 0
            if n:
                rows = np.frombuffer(data, dtype=np.int64).reshape(n, _core.PLAN_COLUMNS).copy()
                rows[:, 0] = self._files.engine_files(eng, rows[:, 0])
                rows[:, 13] += out.__array_interface__["data"][0]
                big = self._first.dtype.byteorder == ">"
                codecs = [_engine.codec("raw", self.dtype.itemsize, 1, big_endian=big)]
                try:
                    read += eng.read(rows, codecs, [], out, _pool.decode_threads())
                except (ValueError, OSError) as exc:  # the engine names the file and offset
                    raise _rust_error.error(exc) from exc
        for name, _dst, (t, c, z) in other:
            read += self._read_plane(name, ys, xs, out[t - ts.start, c - cs.start, z - zs.start])
        return out, read

    def _read_metadata(self):
        m = self._model_facts
        sizes = {}
        for axis, (value, unit) in zip("xy", m["pixel"]):
            q = oif.quantity(value, unit)
            if q:
                sizes[axis] = q
        for axis, n, step in (("z", self.shape[2], m["z_step"]), ("t", self.shape[0], m["t_step"])):
            if step is not None and n >= 2:
                q = oif.quantity(*step)
                if q:
                    sizes[axis] = q
        channels = tuple(
            oif.Channel(name=name, color=oif.color_hex(rgb) if rgb else None,
                        emission_wavelength=oif.quantity(em, "nanometer") if em else None,
                        excitation_wavelength=oif.quantity(ex, "nanometer") if ex else None)
            for name, rgb, em, ex in m["channels"][:self.shape[1]])
        index_values = {"emission": self._emission} if self._emission else {}
        return oif.Metadata(pixel_sizes=sizes, channels=channels, index_values=index_values)


def open_file(path: str):
    """``oif.open`` on the Rust model (decision MR-17)."""
    files = RustFiles(path)
    try:
        try:
            m = files.model.model()
        except ValueError as exc:
            raise _error(exc) from None
        t, c, z, n_bands = m["sizes"]
        missing, expected = m["missing"]
        if missing:
            warnings.warn(oif.MissingImagesWarning(
                f"{path!r}: {missing} of {expected} planes are missing: they read as zeros"), stacklevel=4)
        first = RustLayout(files, m["first"])
        emission_of = None
        if m["band_start"] is not None and m["band_step"] is not None:
            start = oif.quantity(*m["band_start"], positive=False)
            step = oif.quantity(*m["band_step"])
            if start and step:
                emission_of = lambda band: oif.Quantity(start.value + band * step.to(start.unit).value,  # noqa: E731
                                                       start.unit)
        images = []
        for band, planes in m["bands"]:
            image = RustOifImage(files, path, None, {"t": t, "c": c, "z": z}, dict(planes), first,
                                 number=len(images), emission=emission_of(band) if emission_of else None)
            image._model_facts = m
            if n_bands > 1:
                image.index = {"series": 0, "emission": band}
            images.append(image)
    except BaseException:
        files.close()
        raise
    return oif._OifFile(path, files, images)
