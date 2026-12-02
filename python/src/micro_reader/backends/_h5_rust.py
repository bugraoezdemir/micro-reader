"""A stand-in for h5py's reading API on the Rust HDF5 parser (Workplan MR5, stage 3b):
``micro_reader_core.H5Model`` reads one object at a time (links, attributes, dataset
layout, filters, fill value, chunk index), and these classes give what the HDF5
backends ask of h5py -- ``File``, ``Group``, ``Dataset``, their ``attrs``, the link
classes, ``visititems``, and the low-level calls ``_hdf5.Layout`` makes (filters,
chunk positions, contiguous offset, storage size).

Values follow h5py's rules: a scalar attribute is a numpy scalar (fixed strings
``numpy.bytes_``), others arrays in the file's byte order; variable-length strings are
``str`` in attributes and ``bytes`` in datasets; an enum of FALSE / TRUE is bool;
groups list their links by name, or in creation order when the group tracks it;
``visititems`` walks hard links by name, each object once.

What it does not model -- an attribute of a null dataspace or a reference type, a
dataset of variable-length sequences, a virtual dataset, a selection with steps or
lists, a filter micro-reader does not decode -- is handed to h5py for that object
(``_Delegate``), so the backends see exactly what h5py gives. A file the Rust parser
refuses opens with h5py itself. The default since the speed session (Workplan MR48, 2026-12-02);
``MICRO_READER_HDF5=python`` goes back to the Python route.

Offsets are absolute: the Rust parser adds the user block itself, so the user block
reported here is 0 and ``_hdf5.Layout`` checks no shift.
"""
from __future__ import annotations

import abc
import os
import posixpath
import threading

import numpy as np

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: h5py
    _core = None

#: h5py's layout numbers (``dcpl.get_layout()``)
LAYOUTS = {"compact": 0, "contiguous": 1, "chunked": 2, "virtual": 3}


def available() -> bool:
    return _core is not None and hasattr(_core, "H5Model")


def _h5py():
    import h5py
    return h5py


class _Delegate(Exception):
    """What the stand-in does not model: h5py reads it."""


# -- the classes backends test against (h5py's own are registered as subclasses) ------

class HLObject(abc.ABC):
    pass


class Group(HLObject):
    pass


class Dataset(HLObject):
    pass


class HardLink(abc.ABC):
    pass


class SoftLink(abc.ABC):
    pass


class ExternalLink(abc.ABC):
    pass


class _HardLink(HardLink):
    pass


class _SoftLink(SoftLink):
    def __init__(self, path):
        self.path = path

    def __repr__(self):
        return f'<SoftLink to "{self.path}">'


class _ExternalLink(ExternalLink):
    def __init__(self, filename, path):
        self.filename, self.path = filename, path

    def __repr__(self):
        return f'<ExternalLink to "{self.path}" in file "{self.filename}">'


def _register():
    try:
        h5py = _h5py()
    except ImportError:
        return
    Group.register(h5py.Group)
    Dataset.register(h5py.Dataset)
    HLObject.register(h5py.HLObject if hasattr(h5py, "HLObject") else h5py.Group)
    HardLink.register(h5py.HardLink)
    SoftLink.register(h5py.SoftLink)
    ExternalLink.register(h5py.ExternalLink)


_register()


# -- element types ---------------------------------------------------------------------

def _order(size, big):
    return "|" if size == 1 else (">" if big else "<")


def dtype_of(t) -> np.dtype:
    """numpy's dtype of an element type (``H5Model`` tuples) as h5py makes it."""
    kind = t[0]
    if kind == "int":
        _, size, signed, big = t
        return np.dtype(f"{_order(size, big)}{'i' if signed else 'u'}{size}")
    if kind == "float":
        _, size, big = t
        if size not in (2, 4, 8):
            raise _Delegate(f"a float of {size} bytes")
        return np.dtype(f"{_order(size, big)}f{size}")
    if kind == "string":
        _, size, _pad, cset = t
        return np.dtype(f"S{size}", metadata={"h5py_encoding": "utf-8" if cset == 1 else "ascii"})
    if kind == "vlen-str":
        return np.dtype("O", metadata={"vlen": str if t[2] == 1 else bytes})
    if kind == "enum":
        _, size, base, members = t
        b = dtype_of(base)
        values = {name: int(np.frombuffer(v, b)[0]) for name, v in members}
        if b.itemsize == 1 and b.kind == "i" and values == {"FALSE": 0, "TRUE": 1}:
            return np.dtype("bool")
        return np.dtype(b, metadata={"enum": values})
    if kind == "compound":
        _, size, members = t
        return np.dtype({"names": [m[0] for m in members], "formats": [dtype_of(m[2]) for m in members],
                         "offsets": [m[1] for m in members], "itemsize": size})
    if kind == "array":
        _, dims, base = t
        return np.dtype((dtype_of(base), tuple(dims)))
    if kind == "opaque":
        return np.dtype(f"V{t[1]}")
    raise _Delegate(f"an element type {kind}")


def _vlen_str(t) -> bool:
    return t[0] == "vlen-str"


def _plain(t) -> bool:
    """Elements numpy reads straight from their bytes (no heap references inside)."""
    kind = t[0]
    if kind in ("int", "float", "string", "opaque"):
        return True
    if kind == "enum":
        return _plain(t[2])
    if kind == "array":
        return _plain(t[2])
    if kind == "compound":
        return all(_plain(m[2]) for m in t[2])
    return False


# -- attributes ------------------------------------------------------------------------

class AttributeManager:
    """``obj.attrs``: names in creation order when the object tracks it, else by name."""

    def __init__(self, obj):
        self._obj = obj
        info = obj._info
        found = info.get("_attrs_ordered")              # once per object (shared info)
        if found is None:
            attrs = info["attrs"]
            key = (lambda a: a[5]) if info["attrs_tracked"] else \
                (lambda a: a[0].encode("utf-8", "surrogateescape"))
            found = info["_attrs_ordered"] = {a[0]: a for a in sorted(attrs, key=key)}
        self._attrs = found

    def __contains__(self, name):
        return name in self._attrs

    def __iter__(self):
        return iter(list(self._attrs))

    def __len__(self):
        return len(self._attrs)

    def keys(self):
        return list(self._attrs)

    def values(self):
        return [self[k] for k in self._attrs]

    def items(self):
        return [(k, self[k]) for k in self._attrs]

    def get(self, name, default=None):
        return self[name] if name in self._attrs else default

    def __getitem__(self, name):
        if name not in self._attrs:
            raise KeyError(f"Unable to synchronously open attribute (can't locate attribute: '{name}')")
        try:
            return _attr_value(self._attrs[name])
        except _Delegate:
            return self._obj._real().attrs[name]


def _attr_value(a):
    name, t, shape, data, strings, _corder = a
    if shape is None:
        raise _Delegate("an attribute of a null dataspace")
    shape = tuple(shape)
    if _vlen_str(t):
        values = [s.decode("utf-8", "surrogateescape") for s in strings]
        if not shape:
            return values[0]
        out = np.empty(len(values), dtype=dtype_of(t))
        out[:] = values
        return out.reshape(shape)
    if not _plain(t):
        raise _Delegate("an attribute of variable-length or reference elements")
    dt = dtype_of(t)
    n = int(np.prod(shape, dtype=np.int64)) if shape else 1
    if dt.subdtype is not None:
        base, sub = dt.subdtype
        full = shape + sub
        arr = np.frombuffer(data, base, int(np.prod(full, dtype=np.int64))).reshape(full).copy()
        return arr[()] if full == () else arr
    arr = np.frombuffer(data, dt, n).reshape(shape).copy()
    return arr[()] if not shape else arr


# -- low-level views for _hdf5.Layout -----------------------------------------------------

class _StoreInfo:
    __slots__ = ("chunk_offset", "filter_mask", "byte_offset", "size")

    def __init__(self, chunk_offset, filter_mask, byte_offset, size):
        self.chunk_offset, self.filter_mask = chunk_offset, filter_mask
        self.byte_offset, self.size = byte_offset, size


class _DatasetPlist:
    def __init__(self, info):
        self._info = info

    def get_nfilters(self):
        return len(self._info["filters"])

    def get_filter(self, i):
        fid, flags, values = self._info["filters"][i]
        return fid, flags, tuple(values), b""

    def get_external_count(self):
        return self._info["external"]

    def get_layout(self):
        return LAYOUTS[self._info["layout"]]


class _DatasetID:
    def __init__(self, ds):
        self._ds = ds

    def get_create_plist(self):
        return _DatasetPlist(self._ds._info)

    def get_storage_size(self):
        info = self._ds._info
        if info["layout"] == "chunked":
            return sum(c[2] for c in self._ds._chunks())
        if info["layout"] == "contiguous":
            return info["size"] if info["address"] is not None else 0
        return info["size"] if info["layout"] == "compact" else 0

    def get_offset(self):
        info = self._ds._info
        return info["address"] if info["layout"] == "contiguous" else None

    def chunk_iter(self, callback):
        for offset, address, size, mask in self._ds._chunks():
            callback(_StoreInfo(offset, mask, address, size))

    def get_chunk_info_by_coord(self, origin):
        found = self._ds._chunk_map().get(tuple(origin))
        if found is None:
            return _StoreInfo(None, 0, None, 0)
        address, size, mask = found
        return _StoreInfo(tuple(origin), mask, address, size)

    def read_direct_chunk(self, origin):
        found = self._ds._chunk_map().get(tuple(origin))
        if found is None:
            raise OSError("chunk not allocated")
        address, size, mask = found
        return mask, self._ds.file._model_read(address, size)


class _FilePlist:
    def get_userblock(self):
        return 0                    # offsets here are absolute: the parser adds the user block


class _FileID:
    def get_create_plist(self):
        return _FilePlist()


# -- objects -----------------------------------------------------------------------------

class _Object:
    def __init__(self, file, addr, name, info):
        self.file, self._addr, self.name, self._info = file, addr, name, info

    @property
    def attrs(self):
        return AttributeManager(self)

    @property
    def parent(self):
        return self.file[posixpath.dirname(self.name) or "/"]

    def _real(self):
        """The h5py object of the same name (what the stand-in hands to h5py)."""
        return self.file._real()[self.name]

    def __eq__(self, other):
        return isinstance(other, _Object) and other.file is self.file and other._addr == self._addr

    def __hash__(self):
        return hash((id(self.file), self._addr))

    def __bool__(self):
        return True


class _Group(_Object, Group):
    def _links(self):
        links = self._info["links"]
        if self._info["links_tracked"]:
            return sorted(links, key=lambda link: link[5])
        return links                                      # by name, as the parser lists them

    def _link(self, name):
        for link in self._info["links"]:
            if link[0] == name:
                return link
        return None

    def _resolve(self, path):
        """The object at *path* (relative to this group, or absolute), or None when a
        name is missing or a link is broken."""
        if path in ("", "."):
            return self
        group = self.file if path.startswith("/") else self
        parts = [p for p in path.split("/") if p not in ("", ".")]
        obj = group
        for k, part in enumerate(parts):
            if not isinstance(obj, _Group):
                return None
            link = obj._link(part)
            if link is None:
                return None
            name = posixpath.join(obj.name, part)
            obj = obj.file._follow(link, name, obj, depth=0)
            if obj is None:
                return None
        return obj

    def __getitem__(self, name):
        obj = self._resolve(name)
        if obj is None:
            raise KeyError(f"Unable to synchronously open object (object '{name}' doesn't exist)")
        return obj

    def __contains__(self, name):
        return self._resolve(name) is not None

    def get(self, name, default=None, getclass=False, getlink=False):
        if getlink:
            parent, last = posixpath.split(name)
            group = self._resolve(parent) if parent else self
            link = group._link(last) if isinstance(group, _Group) else None
            if link is None:
                return default
            kind = link[1]
            if kind == "soft":
                return _SoftLink(link[3])
            if kind == "external":
                return _ExternalLink(link[4], link[3])
            return _HardLink()
        obj = self._resolve(name)
        return default if obj is None else obj

    def __iter__(self):
        return iter([link[0] for link in self._links()])

    def __len__(self):
        return len(self._info["links"])

    def keys(self):
        return [link[0] for link in self._links()]

    def values(self):
        return [self[k] for k in self.keys()]

    def items(self):
        return [(k, self[k]) for k in self.keys()]

    def visititems(self, func):
        """*func*(name, object) for every object under this group reached through hard
        links, by name, depth first, each once (h5py's ``visititems``); stops at the
        first value that is not None."""
        seen = {self._addr}

        def walk(group, prefix):
            for link in group._info["links"]:            # the name index, as H5Ovisit
                if link[1] != "hard" or link[2] in seen:
                    continue
                seen.add(link[2])
                name = prefix + link[0]
                obj = group.file._object(link[2], posixpath.join(group.name, link[0]))
                found = func(name, obj)
                if found is not None:
                    return found
                if isinstance(obj, _Group):
                    found = walk(obj, name + "/")
                    if found is not None:
                        return found
            return None
        return walk(self, "")

    def visit(self, func):
        return self.visititems(lambda name, _obj: func(name))

    def __repr__(self):
        return f'<HDF5 group "{self.name}" ({len(self)} members)>'


class _Dataset(_Object, Dataset):
    def __init__(self, file, addr, name, info):
        super().__init__(file, addr, name, info)
        self._lock = threading.Lock()
        self._chunk_list = None
        self._map = None
        self._layout = None

    @property
    def id(self):
        return _DatasetID(self)

    @property
    def shape(self):
        s = self._info["shape"]
        return None if s is None else tuple(int(n) for n in s)

    @property
    def dtype(self):
        try:
            return dtype_of(self._info["type"])
        except _Delegate:
            return self._real().dtype

    @property
    def ndim(self):
        return len(self.shape or ())

    @property
    def size(self):
        s = self.shape
        return None if s is None else int(np.prod(s, dtype=np.int64))

    @property
    def nbytes(self):
        return (self.size or 0) * self.dtype.itemsize

    @property
    def chunks(self):
        c = self._info["chunk"]
        return tuple(int(n) for n in c) if self._info["layout"] == "chunked" else None

    @property
    def fillvalue(self):
        if _vlen_str(self._info["type"]):
            return b""                      # h5py's for variable-length strings
        try:
            dt = dtype_of(self._info["type"])
        except _Delegate:
            return self._real().fillvalue
        fill = self._info["fill"]
        if fill is not None and _plain(self._info["type"]) and len(fill) >= dt.itemsize:
            return np.frombuffer(fill, dt, 1)[0]
        return np.zeros(1, dt)[0]

    def __len__(self):
        s = self.shape
        if not s:
            raise TypeError("Attempt to take len() of scalar dataset")
        return s[0]

    def _chunks(self):
        with self._lock:
            if self._chunk_list is None:
                info = self._info
                # the origins come as tuples of ints already
                self._chunk_list = [] if info["layout"] != "chunked" else                     self.file._model.chunks(info["btree"], len(info["chunk"]))
            return self._chunk_list

    def _chunk_map(self):
        with self._lock:
            if self._map is None:
                info = self._info
                if info["layout"] != "chunked":
                    self._map = {}
                elif self._chunk_list is not None:
                    self._map = {o: (a, n, m) for o, a, n, m in self._chunk_list}
                else:                                   # made in Rust (no list on the way)
                    self._map = self.file._model.chunk_map(info["btree"], len(info["chunk"]))
            return self._map

    def __getitem__(self, sel):
        try:
            return self._read(sel)
        except _Delegate:
            return self._real()[sel]

    def _read(self, sel):
        info, shape = self._info, self.shape
        if shape is None or info["layout"] == "virtual":
            raise _Delegate("a null dataspace or a virtual dataset")
        slices, drop, scalar = _selection(sel, shape)
        t = info["type"]
        if _vlen_str(t):
            return self._read_vlen(slices, drop, scalar)
        if not _plain(t):
            raise _Delegate("elements with heap references")
        dt = dtype_of(t)
        box = tuple(s.stop - s.start for s in slices)
        if info["layout"] == "compact":
            n = int(np.prod(shape, dtype=np.int64)) if shape else 1
            out = np.frombuffer(info["compact"], dt, n).reshape(shape)[slices].copy()
        elif info["layout"] == "contiguous" and info["address"] is None:
            out = np.full(box, self.fillvalue, dtype=dt)
        else:
            out = np.empty(box, dtype=dt)
            if out.size:
                self.file._read_into(self, slices, out)
        return _finish(out, drop, scalar)

    def _read_vlen(self, slices, drop, scalar):
        info, shape = self._info, self.shape
        n = int(np.prod(shape, dtype=np.int64)) if shape else 1
        size = self.file._model.vlen_size()
        if info["layout"] == "compact":
            raw = info["compact"]
        elif info["layout"] == "contiguous" and info["address"] is not None and info["size"] >= n * size:
            raw = self.file._model_read(info["address"], n * size)
        else:
            raise _Delegate("variable-length strings outside compact or contiguous storage")
        values = self.file._model.vlen(bytes(raw), n)
        arr = np.empty(n, dtype=dtype_of(info["type"]))
        arr[:] = [bytes(v) for v in values]
        out = arr.reshape(shape)[slices]
        return _finish(out, drop, scalar)

    def read_direct(self, dest, source_sel=None, dest_sel=None):
        data = self[source_sel if source_sel is not None else ()]
        dest[dest_sel if dest_sel is not None else ()] = data

    def __repr__(self):
        return f'<HDF5 dataset "{posixpath.basename(self.name)}": shape {self.shape}, type "{self.dtype.str}">'


def _selection(sel, shape):
    """(slices, axes to drop, scalar read) of basic indexing; else _Delegate."""
    if not shape:
        if sel == () or sel is Ellipsis:
            return (), [], sel == ()
        raise _Delegate("a selection of a scalar dataset")
    if not isinstance(sel, tuple):
        sel = (sel,)
    if sel == ():
        sel = (Ellipsis,)
    if sum(1 for s in sel if s is Ellipsis) > 1:
        raise _Delegate("several Ellipses")
    if Ellipsis in [s for s in sel if s is Ellipsis]:
        k = next(i for i, s in enumerate(sel) if s is Ellipsis)
        fill = len(shape) - (len(sel) - 1)
        sel = sel[:k] + (slice(None),) * fill + sel[k + 1:]
    if len(sel) > len(shape):
        raise _Delegate("too many indices")
    sel = sel + (slice(None),) * (len(shape) - len(sel))
    slices, drop = [], []
    for axis, (s, n) in enumerate(zip(sel, shape)):
        if isinstance(s, (int, np.integer)) and not isinstance(s, (bool, np.bool_)):
            i = int(s)
            i = i + n if i < 0 else i
            if not 0 <= i < n:
                raise _Delegate("an index out of range")       # h5py's own error
            slices.append(slice(i, i + 1))
            drop.append(axis)
        elif isinstance(s, slice):
            start, stop, step = s.indices(n)
            if step != 1:
                raise _Delegate("a slice with a step")
            slices.append(slice(start, max(start, stop)))
        else:
            raise _Delegate("an index of another kind")
    return tuple(slices), drop, False


def _finish(out, drop, scalar):
    if drop:
        out = out[tuple(0 if a in drop else slice(None) for a in range(out.ndim))]
    if isinstance(out, np.ndarray) and out.ndim == 0 and (scalar or drop):
        return out[()]
    return out


class File(_Group):
    """``h5py.File(path, "r")`` on the Rust parser; a file it refuses, any mode but
    "r", or one it cannot read opens with h5py itself."""

    def __new__(cls, name, mode="r", *args, **kwargs):
        path = os.fspath(name)
        if mode != "r" or args or kwargs or not available():
            return _h5py().File(name, mode, *args, **kwargs)
        try:
            model = _core.H5Model(path)
            info = model.object(model.root)
        except (ValueError, OSError):
            return _h5py().File(name, mode)             # refused here: h5py's view and errors
        self = object.__new__(cls)
        self._init(path, model, info)
        return self

    def __init__(self, *args, **kwargs):
        pass

    def _init(self, path, model, info):
        self.filename = path
        self.mode = "r"
        self._model = model
        self._lock = threading.Lock()
        self._objects: dict = {}
        self._external: dict = {}
        self._h5py = None
        self._reader = None
        self._closed = False
        _Object.__init__(self, self, model.root, "/", info)

    @property
    def file(self):
        return self

    @file.setter
    def file(self, value):
        pass

    @property
    def id(self):
        return _FileID()

    def _object(self, addr, name):
        with self._lock:
            info = self._objects.get(addr)
            if info is None:
                try:
                    info = self._objects[addr] = self._model.object(addr)
                except ValueError:
                    info = None
        if info is None:
            # an object the parser refuses (chunk indexes of layout version 4, ...):
            # h5py's object of the same name (its classes count as the stand-in's)
            return self._real()[name]
        if info["kind"] == "group":
            return _Group(self, addr, name, info)
        if info["kind"] == "dataset":
            return _Dataset(self, addr, name, info)
        if info["kind"] == "datatype":
            return Datatype(self, addr, name, info)
        return _Other(self, addr, name, info)

    def _follow(self, link, name, group, depth):
        """The object a link of *group* leads to (named *name*), or None (broken)."""
        _, kind, addr, target, filename = link[:5]
        if kind == "hard":
            return self._object(addr, name)
        if depth > 16:
            return None
        if kind == "soft":
            base = group if not target.startswith("/") else self
            return base._resolve(target) if target else None
        if kind == "external":
            other = self._open_external(filename)
            return None if other is None else other._resolve(target)
        return None

    def _open_external(self, filename):
        with self._lock:
            if filename in self._external:
                return self._external[filename]
        candidates = [filename] if os.path.isabs(filename) else \
            [os.path.join(os.path.dirname(os.path.abspath(self.filename)), filename), filename]
        found = None
        for c in candidates:
            if os.path.isfile(c):
                try:
                    found = File(c, "r")
                except OSError:
                    found = None
                break
        with self._lock:
            self._external[filename] = found
        return found

    def _model_read(self, offset, size):
        with open(self.filename, "rb") as fh:
            fh.seek(offset)
            return fh.read(size)

    def _read_into(self, ds, slices, out):
        """*out* = *ds*[*slices*] (basic slices) for contiguous and chunked data, decoded
        here (``_hdf5.ChunkReader``): every filter micro-reader decodes, at any chunk
        size; others go to h5py."""
        from . import _hdf5
        with self._lock:
            if self._reader is None:
                self._reader = _hdf5.ChunkReader(self.filename)
        reader = self._reader
        if ds._layout is None:
            ds._layout = _hdf5.Layout(ds)
        layout = ds._layout
        jobs: list = []
        if layout.offset is not None:
            reader._plan_contiguous(layout, slices, out, jobs)
        elif layout.chunks and layout.native:
            reader._plan_chunks(("h5rust", self.filename, ds.name), layout, slices, out, jobs)
        else:
            raise _Delegate("a filter micro-reader does not decode")
        reader.run(jobs)

    def _real(self):
        with self._lock:
            if self._h5py is None:
                self._h5py = _h5py().File(self.filename, "r")
            return self._h5py

    def close(self):
        if self._closed:
            return
        self._closed = True
        for other in self._external.values():
            if other is not None:
                other.close()
        if self._h5py is not None:
            self._h5py.close()
        if self._reader is not None:
            self._reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __bool__(self):
        return not self._closed

    def __repr__(self):
        return f'<HDF5 file "{os.path.basename(self.filename)}" (mode r)>'


class Datatype(_Object):
    """A committed datatype (h5py's ``Datatype``): its name and attributes."""

    def __repr__(self):
        return f'<HDF5 named type "{posixpath.basename(self.name)}">'


class _Other(_Object):
    """An object of another kind."""

    def __repr__(self):
        return f'<HDF5 object "{self.name}">'


__all__ = ["File", "Group", "Dataset", "HardLink", "SoftLink", "ExternalLink", "available"]
