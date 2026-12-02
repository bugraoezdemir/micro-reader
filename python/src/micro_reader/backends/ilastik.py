"""ilastik HDF5 (``[hdf5]`` extra, h5py): datasets that carry an ``axistags``
attribute -- ilastik's exports (``exported_data``: raw data, probabilities,
segmentations), its input data files, and tools that write the same layout
(steinbock's ``img``).

``axistags`` is vigra's JSON description of the dataset's axes, outermost
first::

    {"axes": [{"key": "z", "typeFlags": 2, "resolution": 0, "description": ""},
              {"key": "y", ...}, {"key": "x", ...}, {"key": "c", "typeFlags": 1, ...}]}

Each such dataset is one image (index ``series``, in name order), with the
dataset's own axis order (``zyxc``, ``tzyxc``, ``cyx``, ...: ``as_axes``
gives another).  An ilastik project (``.ilp``) is not an image and is
refused by the ``ims`` backend's catch-all.

**Pixel sizes.**  The ``resolution`` of an axis is its pixel size; ilastik
since 2025-09 ("Read and write pixel sizes with h5") writes the units next to
the axistags, as a JSON attribute ``axis_units`` (``{"x": "µm", "t": "sec",
"c": ""}``, as its input file spelled them).  An axis gets a pixel size when
its resolution is positive and its unit is known; a resolution without a unit
(older files, ``""``, ``"pixel"``) gives none (docs/METADATA.md: never guess).

Pixels are read through ``_hdf5.ChunkReader``: chunks decoded in parallel,
contiguous datasets read as runs of bytes.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._metadata import Metadata, quantity
from . import _hdf5

NAME = "ilastik"
#: vigra axis keys micro-reader takes (vigra also knows e.g. frequency-domain
#: keys, which no image file of ilastik carries)
AXIS_KEYS = "tczyx"


def sniff(head: bytes, path: str) -> bool:
    core = _hdf5.rust_rules()
    if core is not None:
        return core.hdf5_sniff(NAME, bytes(head), path)
    return _hdf5.is_hdf5(head) and _hdf5.kind(path) == NAME


def parse_axistags(text, ndim: int, where: str) -> str:
    """The axis letters of an ``axistags`` attribute, outermost first."""
    try:
        tags = json.loads(text)
        keys = [str(axis["key"]).lower() for axis in tags["axes"]]
    except (TypeError, ValueError, KeyError) as exc:
        raise CorruptFileError(f"{where}: axistags is not vigra's JSON ({exc})") from exc
    stray = [k for k in keys if k not in AXIS_KEYS]
    if stray:
        raise UnsupportedFormatError(f"{where}: axistags has axes {stray}; micro-reader "
                                     f"reads {list(AXIS_KEYS)}")
    if len(set(keys)) != len(keys):
        raise CorruptFileError(f"{where}: axistags names an axis twice ({keys})")
    if len(keys) != ndim:
        raise CorruptFileError(f"{where}: axistags names {len(keys)} axes ({''.join(keys)}) "
                               f"for a {ndim}-D dataset")
    return "".join(keys)


def pixel_sizes(tags_text, units_text) -> dict:
    """axis -> Quantity from an ``axistags`` attribute's resolutions and an
    ``axis_units`` attribute (either may be missing or unreadable: then the
    axes it would describe have no pixel size)."""
    try:
        units = json.loads(units_text) if units_text is not None else {}
        resolutions = {str(a["key"]).lower(): a.get("resolution")
                       for a in json.loads(tags_text)["axes"]}
    except (TypeError, ValueError, KeyError, AttributeError):
        return {}
    if not isinstance(units, dict):
        return {}
    sizes = {}
    for axis in "xyzt":
        q = quantity(resolutions.get(axis), units.get(axis) or None)
        if q is not None:
            sizes[axis] = q
    return sizes


class _IlastikImage(Image):
    """One dataset, in its own axis order."""

    def __init__(self, position: int, path: str, name: str, ds, reader: _hdf5.ChunkReader):
        where = f"{os.path.basename(path)}:{name}"
        tags = _hdf5.attr_text(ds.attrs, "axistags")
        axes = parse_axistags(tags, ds.ndim, where)
        if ds.dtype.kind not in "biuf":
            raise UnsupportedFormatError(f"{where}: pixel type {ds.dtype} is not an image type")
        self._sizes = pixel_sizes(tags, _hdf5.attr_text(ds.attrs, "axis_units"))
        self._ds = ds
        self._key = name
        self._reader = reader
        self._closed = False
        super().__init__(position, axes, ds.shape, ds.dtype,
                         name=name if name != "exported_data" else os.path.basename(path),
                         read_unit=ds.chunks, index={"series": position})

    def _read_metadata(self):
        n = self.shape[self.axes.index("c")] if "c" in self.axes else 1
        return replace(Metadata.unknown(n), pixel_sizes=self._sizes)

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this ilastik image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        jobs = []
        read = self._reader.plan(self._key, self._ds, block, out, jobs)
        return out, read + self._reader.run(jobs)

    def close(self) -> None:
        self._closed = True


class _IlastikFile(File):
    backend = NAME
    format = NAME

    def __init__(self, path, images, h5, reader):
        super().__init__(path, images)
        self._h5 = h5
        self._reader = reader

    def close(self) -> None:
        super().close()
        self._reader.close()
        self._h5.close()


def open(path: str, tiles: str = "separate", resolutions: str = "base"):  # noqa: A001 - backend protocol
    """Every dataset with ``axistags`` as an image (*tiles*, *resolutions*:
    nothing to do, ilastik files have neither)."""
    from .. import _routes
    if _routes.rust("HDF5"):
        # the model in Rust (Workplan MR5, MR56): no h5py
        from . import _h5_model
        if _h5_model.available():
            return _h5_model.open(path, NAME, tiles, resolutions, lambda: open_python(path, tiles, resolutions))
    return open_python(path, tiles, resolutions)


def open_python(path: str, tiles: str = "separate", resolutions: str = "base") -> _IlastikFile:
    """The file on the Python route (h5py): the reference in tests."""
    h5py = _hdf5.h5py_module("reading ilastik HDF5 files")
    try:
        h5 = h5py.File(path, "r")
    except OSError as exc:
        raise CorruptFileError(f"{path!r}: {exc}") from exc
    reader = _hdf5.ChunkReader(path)
    try:
        names = _hdf5.axistags_datasets(h5)
        if not names:
            raise UnsupportedFormatError(f"{path!r}: no dataset with ilastik axistags")
        images = [_IlastikImage(n, path, name, h5[name], reader) for n, name in enumerate(names)]
    except BaseException:
        reader.close()
        h5.close()
        raise
    return _IlastikFile(path, images, h5, reader)
