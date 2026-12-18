"""HDF5 images on the Rust model (Workplan MR5, MR56): micro-reader-core reads the file and
the files it links to (crate micro-reader-formats, module ``hdf5``), tells its layout
apart, builds its images and metadata and plans every read; this module only wraps them in
micro-reader's File and Image and hands the plans to the read engine. No h5py.

The backends that open files here on the ``MICRO_READER_HDF5=rust`` route: ``hdf5``
(Luxendo files, Fiji HDF5), ``ilastik``, ``ims``, ``luxendo`` and ``bdv`` (BigDataViewer:
its placements, edges and mosaics are worked out in Rust too; a mosaic is drawn from its
tile images here, as every mosaic is). Reads with the engine switched off go to the file
opened on the Python route (h5py).
"""
from __future__ import annotations

import collections
import threading
import types
import warnings

import numpy as np

from .. import _engine, _memory, _pool
from .._base import File, Image
from .._mosaic import Mosaic
from .._errors import CompositeWarning, CorruptFileError, MissingImagesWarning
from .._io import ThreadHandles
from .._metadata import Channel, Metadata, Quantity
from .._spatial import CoordinateSystem, Transformation, image_key, system_id
from . import _rust_error

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: h5py
    _core = None

_WARNINGS = {"missing": MissingImagesWarning, "composite": CompositeWarning}

#: a BigDataViewer dataset's systems (backends/bdv.py: GLOBAL, REGISTERED)
_BDV_SYSTEMS = {"global": system_id("global"), "registered": system_id("global", "registered")}
#: the systems a model's edges go into
_EDGE_SYSTEMS = dict(_BDV_SYSTEMS, sample=system_id("sample"))


def available() -> bool:
    return _core is not None and hasattr(_core, "H5Files")


def _engine_read(eng, rows, codecs, out, threads) -> int:
    """The engine reads a plan's rows (one place, so tests can count them)."""
    return eng.read(rows, codecs, [], out, threads)


def open(path: str, backend: str, tiles: str, resolutions: str, older):  # noqa: A001 - backend protocol name
    """The images of *path* as *backend* ("hdf5", "ilastik", "ims", "luxendo") reads them;
    *older*: the backend's Python open (reads with the engine switched off)."""
    try:
        model = _core.H5Files(path, backend, tiles == "mosaic", resolutions == "all")
    except ValueError as exc:
        raise _rust_error.error(exc) from None
    except OSError as exc:
        raise CorruptFileError(f"{path!r}: {exc}") from None
    info = model.info()
    for kind, text in info["warnings"]:
        warnings.warn(_WARNINGS.get(kind, UserWarning)(text), stacklevel=4)
    return ModelFile(path, model, info, backend, older)


def _q(t):
    return None if t is None else Quantity(t[0], t[1])


def _metadata_of(mfile: "ModelFile", k: int):
    """Image *k*'s metadata from the model, or None (a level: level 0's, scaled)."""
    try:
        found = mfile._model.metadata(k)
    except ValueError as exc:
        raise _rust_error.error(exc) from None
    if found is None:
        return None
    for kind, text in found["notes"]:
        warnings.warn(_WARNINGS.get(kind, UserWarning)(text), stacklevel=5)
    return Metadata(
        pixel_sizes={a: Quantity(v, u) for a, v, u in found["pixel_sizes"]},
        position={a: Quantity(v, u) for a, v, u in found["position"]},
        stage_position={a: Quantity(v, u) for a, v, u in found["stage_position"]},
        channels=tuple(Channel(name=name, color=color, emission_wavelength=_q(em), excitation_wavelength=_q(ex))
                       for name, color, em, ex in found["channels"]),
        coordinate_system=system_id(found["system"]) if found["system"] else None)


class ModelImage(Image):
    def __init__(self, mfile: "ModelFile", k: int, e: dict):
        unit = e["read_unit"]
        super().__init__(k, e["axes"], tuple(e["shape"]), np.dtype(e["dtype"]), name=e["name"],
                         read_unit=tuple(unit) if unit else None, index=dict(e["index"]))
        if e["own_name"]:
            self._own_name = e["own_name"]
        if e["label"]:
            self._label = e["label"]
        if e["members"] is not None:
            # a Luxendo experiment's stack files, a BigDataViewer XML's pixel files
            # (group_files)
            kind = set if mfile.format.startswith("bdv") else list
            self._member_paths = lambda members=kind(e["members"]): members
        self._file, self._k, self._info = mfile, k, e
        self._closed = False

    def _read_metadata(self):
        return _metadata_of(self._file, self._k)

    def _read_block(self, block):
        if self._closed:
            what = "BigDataViewer" if self._file.format.startswith("bdv") else "HDF5"
            raise ValueError(f"this {what} image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        eng = _engine.engine()
        if eng is None:                                  # switched off after the file opened
            return self._file._older_image(self)._read_block(block)
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        try:
            data, n, codecs, paths, datasets = self._file._model.plan(
                self._k, [(s.start, s.stop) for s in block], list(out.strides), out.reshape(-1).view(np.uint8))
        except ValueError as exc:
            raise _rust_error.error(exc) from None
        except OSError as exc:
            raise CorruptFileError(str(exc)) from None
        if not n:
            return out, 0
        rows = np.frombuffer(data, dtype=np.int64).reshape(n, _core.PLAN_COLUMNS).copy()
        rows[:, 13] += out.__array_interface__["data"][0]
        specs = [self._file._codec(c) for c in codecs]
        # each thread decodes a chunk at a time: its share of the memory budget
        per = np.array([c["samples"] * c["itemsize"] if c["kind"] != "raw" else 0 for c in codecs], np.int64)
        segment = int((rows[:, 5] * rows[:, 6] * per[rows[:, 3]]).max())
        threads = _pool.decode_threads()
        hold = min(_memory.memory_limit(), min(threads, n) * (segment + (4 << 20))) if segment else 0
        used = sorted({int(f) for f in rows[:, 0]})
        numbers, used = self._file._engine_files(eng, paths, used)
        rows[:, 0] = numbers[rows[:, 0]]
        try:
            with _memory.reserve(hold, "HDF5 chunks decoded by the read engine"):
                read = _engine_read(eng, rows, specs, out, threads)
        except (ValueError, OSError) as exc:              # the engine names file and offset
            raise CorruptFileError(f"{', '.join(datasets)}: {exc}") from exc
        finally:
            self._file._leave(used)
        return out, read

    def close(self) -> None:
        self._closed = True


class ModelMosaic(Mosaic):
    """A BigDataViewer mosaic (``tiles="mosaic"``): its tiles, model images, on one
    canvas where the model put them; its metadata is the model's (the first tile's,
    placed at the canvas corner)."""

    def __init__(self, mfile: "ModelFile", k: int, e: dict, tiles: list):
        super().__init__(0, tiles, e["name"], dict(e["index"]))
        self._file, self._k, self._info = mfile, k, e
        self._own_name = None
        self._members = set(e["members"] or ())

    def _read_metadata(self):
        return _metadata_of(self._file, self._k)

    def _member_paths(self) -> set:
        return set(self._members)


class ModelFile(File):
    def __init__(self, path: str, model, info: dict, backend: str, older):
        self.backend = backend
        self.format = info["format"]
        self._model, self._older, self._older_file = model, older, None
        self._placed = info["placed"]
        #: a Luxendo experiment's link files that said which files should exist
        self.link_files = list(info["link_files"])
        #: the files whose handles are open (``_open``, least recently used first)
        self._files = types.SimpleNamespace(_open=collections.OrderedDict(), _lock=threading.Lock())
        self._handles: dict = {}
        self._specs: dict = {}
        every = [None if e.get("mosaic") else ModelImage(self, k, e) for k, e in enumerate(info["images"])]
        for k, e in enumerate(info["images"]):
            if e.get("mosaic"):                          # its tiles come after it
                every[k] = ModelMosaic(self, k, e, [(every[t], y, x) for t, y, x in e["mosaic"]])
        for image in every:
            pyramid = image._info["pyramid"]
            if len(pyramid) > 1:
                image._resolutions = [every[j] for j in pyramid]
        listed = [image for image in every if image._info["listed"]]
        self._every = every
        #: the images as opened (open(axes=...) replaces self.images)
        self._native = list(listed)
        for n, image in enumerate(listed):
            image._position = n
        super().__init__(info["path"] if backend == "luxendo" else path, listed)

    def _codec(self, c: dict):
        from ._hdf5 import ChunkReader
        key = (c["kind"], c["itemsize"], c["samples"], c["big_endian"], tuple((f, tuple(p)) for f, p in c["hdf5"]),
               c["hdf5_mask"], ChunkReader.CONTIGUOUS_GAP)
        spec = self._specs.get(key)
        if spec is None:
            extra = {"big_endian": c["big_endian"]}
            if c["kind"] == "raw":
                # rows this close are read as one span (the Python reader's rule; tests set it)
                from ._hdf5 import ChunkReader
                extra["gap"] = ChunkReader.CONTIGUOUS_GAP
            if c["kind"] == "hdf5":
                extra.update(hdf5=tuple((f, tuple(p)) for f, p in c["hdf5"]), hdf5_mask=c["hdf5_mask"])
            spec = self._specs[key] = _engine.codec(c["kind"], c["itemsize"], c["samples"], **extra)
        return spec

    def _engine_files(self, eng, paths, used) -> np.ndarray:
        """The engine's numbers of the files *used* by a read (numbers into *paths*): they
        stay open until ``_leave``; between reads at most ``luxendo.open_files()`` are kept
        open (a Luxendo experiment has thousands), the least recently used closed first."""
        numbers = np.zeros(len(paths), np.int64)
        with self._files._lock:
            for k in used:
                p = paths[k]
                member = self._handles.get(p)
                if member is None:
                    member = self._handles[p] = types.SimpleNamespace(handles=ThreadHandles(p), users=0)
                member.users += 1
                self._files._open[p] = member
                self._files._open.move_to_end(p)
        for k in used:
            numbers[k] = self._handles[paths[k]].handles.engine_file(eng)
        return numbers, [paths[k] for k in used]

    def _leave(self, used_paths) -> None:
        from . import luxendo
        with self._files._lock:
            for p in used_paths:
                self._handles[p].users -= 1
            limit = luxendo.open_files()
            for p in list(self._files._open):
                if len(self._files._open) <= limit:
                    break
                member = self._files._open[p]
                if member.users == 0:
                    del self._files._open[p]
                    member.handles.close()

    def _older_image(self, image):
        """*image* on the Python route (the engine was switched off after opening)."""
        if self._older_file is None:
            self._older_file = self._older()
        listed = [im for every in self._older_file.images for im in (every.resolutions or [every])]
        same = [im for im in listed if im.index == image.index]
        return same[0] if same else self._older_file.images[image._position]

    def _declare_coordinate_systems(self):
        if self.format.startswith("bdv"):
            # BigDataViewer's global space (plan 4.8), when an image is placed in it or
            # has an edge into it, then its registered twin (3.7, 9.16); from the XML alone
            try:
                found = self._model.systems([image._k for image in self._native])
            except ValueError as exc:
                raise _rust_error.error(exc) from None
            return tuple(CoordinateSystem(_BDV_SYSTEMS[s], estimated=s == "registered") for s in found)
        # Luxendo: its affine_to_sample's sample frame
        system = "sample" if self.format == "luxendo" else "stage"
        return (CoordinateSystem(system_id(system)),) if self._placed else ()

    def _declare_coordinate_transformations(self):
        # BigDataViewer's views and registrations; a turned or mirrored Luxendo stack's
        # edge into the sample frame
        if not (self.format.startswith("bdv") or (self.format == "luxendo" and self._placed)):
            return super()._declare_coordinate_transformations()
        # one edge per image into each system, over the image's axes as they are now
        # (after open(axes=...)); levels share their image's edges
        by_key = {}
        for image in self._native:
            by_key.setdefault(image_key(image), image._k)
        edges, seen = [], set()
        for image in self.images:
            key = image_key(image)
            if key in seen or key not in by_key:
                continue
            seen.add(key)
            try:
                found = self._model.edges(by_key[key], image.axes)
            except ValueError as exc:
                raise _rust_error.error(exc) from None
            for system, edge in found:
                output = _EDGE_SYSTEMS[system]
                if edge is None:
                    warnings.warn(UserWarning(
                        f"{self.path}: {image.name!r} has no edge into {output!r}: its views "
                        f"leave the plane its axes {image.axes!r} keep (open it with x, y and z, "
                        "e.g. squeeze=False, for the edge)"), stacklevel=3)
                elif edge[0] == "translation":
                    edges.append(Transformation("translation", key, output, {"translation": list(edge[1][0])}))
                else:
                    edges.append(Transformation("affine", key, output, {"affine": [list(r) for r in edge[1]]}))
        return tuple(edges)

    def _mosaic_levels(self, series: int, images: list):
        if not self.format.startswith("bdv"):
            return super()._mosaic_levels(series, images)
        # the same checks as tiles="mosaic" (_mosaic_refusal), on the native images
        bases = []
        for image in images:
            image = getattr(image, "source", image)
            base = image.resolutions[0] if image.resolutions else image
            if not isinstance(base, ModelImage) or base._file is not self:
                return None
            bases.append(base._k)
        return 0 if self._model.mosaic_possible(bases) else None

    def close(self) -> None:
        super().close()
        handles, self._handles = self._handles, {}
        for member in handles.values():
            member.handles.close()
        if self._older_file is not None:
            self._older_file.close()
