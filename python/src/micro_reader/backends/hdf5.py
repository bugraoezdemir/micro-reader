"""HDF5 stacks described by an ``element_size_um`` attribute (``[hdf5]`` extra,
h5py): Luxendo / Bruker light-sheet files and Fiji's HDF5 plugin (Vibez).

**Luxendo** (``.lux.h5``, github.com/Luxendo/luxendo-image): one stack per file
-- one time point, channel, camera and objective -- in the dataset ``Data``
(z, y, x), lower resolutions as ``Data_<a>_<b>_<c>``, ``element_size_um``
(z, y, x) and a JSON ``metadata`` dataset (``processingInformation``: channel,
voxel size, ...; ``metaData``: lasers, filter wheels).  One image, ``tczyx``
with t = c = 1.  Channel name: ``channel_description``; excitation: the one
laser switched on; emission: the centre of the detection filter's band
(``BP 459-499``, ``BP 525/50``).  No position: the stage positions and the
transform to sample coordinates disagree on the axes, unchecked on overlapping
stacks.  This backend reads a ``.lux.h5`` alone: one outside an experiment
folder, or opened with ``multifile=False``; in an experiment folder it opens
the whole experiment (the ``luxendo`` backend).

**Fiji HDF5** (the Vibez plugin, ``File > Save As > HDF5``): datasets with
``element_size_um`` (z, y, x).  Datasets named ``t<n>/channel<n>`` (the
plugin's default) make one ``tczyx`` image; any other such dataset is an image
of its own (index ``series``), ``zyx`` or ``yx`` -- more axes have no recorded
order and are refused.  An ``element_size_um`` of exactly 1, 1, 1 is what Fiji
writes for an image without calibration: no pixel sizes then (never 1.0).
"""
from __future__ import annotations

import json
import os
import re
import warnings

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, MissingImagesWarning, UnsupportedFormatError
from .._metadata import Channel, Metadata, quantity
from .._spatial import CoordinateSystem, image_key, system_id
from . import _hdf5

NAME = "hdf5"
FORMATS = ("luxendo", "fiji-hdf5")
LEVEL = re.compile(r"^Data_(\d+)_(\d+)_(\d+)$")
TIME_CHANNEL = re.compile(r"^/?t(\d+)/channel(\d+)$")
#: a band-pass filter as filter wheels name it: "BP 459-499" (edges) or "BP 525/50" (centre / width)
BAND = re.compile(r"(\d+(?:\.\d+)?)\s*([-/])\s*(\d+(?:\.\d+)?)")


def sniff(head: bytes, path: str) -> bool:
    core = _hdf5.rust_rules()
    if core is not None:
        return core.hdf5_sniff(NAME, bytes(head), path)
    return _hdf5.is_hdf5(head) and _hdf5.kind(path) in FORMATS


def _sizes(ds) -> dict:
    """``element_size_um`` (z, y, x) as pixel sizes of the dataset's spatial
    axes; empty when absent, not positive, or exactly 1, 1, 1 (uncalibrated)."""
    raw = ds.attrs.get("element_size_um")
    if raw is None:
        return {}
    # str() first: a float32 attribute (Luxendo, Fiji) gives 0.26, not 0.25999999
    values = [float(str(v)) for v in np.asarray(raw).ravel()]
    if not values or all(v == 1.0 for v in values):
        return {}
    axes = "zyx"[-min(len(values), 3):]
    out = {}
    for axis, value in zip(axes, values[-3:]):
        q = quantity(value, "micrometer")
        if q is not None:
            out[axis] = q
    return out


class _StackImage(Image):
    """Datasets laid out as [t][c] (None: missing), each (z, y, x) or (y, x)."""

    def __init__(self, position, name, index, axes, datasets, shape, dtype, reader, key,
                 metadata):
        self._datasets = datasets
        self._reader = reader
        self._key = key
        self._meta = metadata
        self._missing = any(ds is None for row in datasets for ds in row)
        self._closed = False
        present = next(ds for row in datasets for ds in row if ds is not None)
        unit = present.chunks
        if unit is not None and "t" in axes:
            unit = (1, 1) + tuple(unit)
        super().__init__(position, axes, shape, dtype, name=name, read_unit=unit, index=index)

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this HDF5 image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        out = (np.zeros if self._missing else np.empty)(
            tuple(s.stop - s.start for s in block), dtype=self.dtype)
        read, jobs = 0, []
        if "t" not in self.axes:                         # one dataset, its own axes
            read += self._reader.plan(self._key, self._datasets[0][0], block, out, jobs)
            return out, read + self._reader.run(jobs)
        ts, cs, *spatial = block
        for t in range(ts.start, ts.stop):
            for c in range(cs.start, cs.stop):
                ds = self._datasets[t][c]
                if ds is None:
                    continue                             # missing: zeros
                dest = out[t - ts.start, c - cs.start]
                if ds.ndim == 2:                         # a plane: the image's z of 1
                    read += self._reader.plan((self._key, t, c), ds, tuple(spatial[1:]),
                                              dest[0], jobs)
                else:
                    read += self._reader.plan((self._key, t, c), ds, tuple(spatial), dest, jobs)
        return out, read + self._reader.run(jobs)

    def _read_metadata(self):
        return self._meta

    def close(self) -> None:
        self._closed = True


# -- Luxendo --------------------------------------------------------------------

def _luxendo_metadata(h5, ds) -> Metadata:
    try:
        text = h5["metadata"][()]
        info = json.loads(text.decode() if isinstance(text, bytes) else text)
    except (KeyError, ValueError, TypeError, AttributeError):
        info = {}
    process = info.get("processingInformation", {}) if isinstance(info, dict) else {}
    sizes = _sizes(ds)
    if not sizes:                                        # the JSON says the same, in words
        voxel = process.get("voxel_size_um") or {}
        for axis, key in (("x", "width"), ("y", "height"), ("z", "depth")):
            q = quantity(voxel.get(key), "micrometer")
            if q is not None:
                sizes[axis] = q
    meta = info.get("metaData", {}) if isinstance(info, dict) else {}
    lasers = [l for l in meta.get("lasers", []) if isinstance(l, dict) and l.get("on")
              and str(l.get("name", "")).upper() != "LED"]
    excitation = quantity(lasers[0].get("wavelength_nm"), "nanometer") if len(lasers) == 1 else None
    emission = None
    branch = (info.get("imagingBranch") or {}).get("detection", {}) if isinstance(info, dict) else {}
    wheels = {w.get("name"): w.get("selection") for w in meta.get("filterwheels", [])
              if isinstance(w, dict)}
    selected = [wheels.get(name) for name in branch.get("filterwheels", []) if wheels.get(name)]
    if len(selected) == 1:
        m = BAND.search(str(selected[0]))
        if m:
            a, sep, b = float(m.group(1)), m.group(2), float(m.group(3))
            emission = quantity((a + b) / 2 if sep == "-" else a, "nanometer")
    name = process.get("channel_description") or None
    return Metadata(pixel_sizes=sizes, channels=(Channel(
        name=name, emission_wavelength=emission, excitation_wavelength=excitation),))


#: how far a Luxendo scale may be from the pixel size and still be it: the JSON's values
#: are float32 ones (0.39000002), the file's element size may be read as either
SAME_SCALE = 1e-6


def _number(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def luxendo_info(h5) -> dict:
    """A ``.lux.h5``'s JSON ``metadata`` ({} when absent or not a JSON object)."""
    try:
        text = h5["metadata"][()]
        info = json.loads(text.decode() if isinstance(text, bytes) else text)
    except (KeyError, ValueError, TypeError, AttributeError):
        return {}
    return info if isinstance(info, dict) else {}


def luxendo_stage(info: dict):
    """A stack's affine (4 x 4) from pixel index (x, y, z) into Luxendo's sample frame,
    in micrometres: its JSON's ``affine_to_sample``, every entry composed in its order
    (the rule for affines: all of them are read, micro-reader issue #40 point 2).
    Luxendo writes three: the centring (-1023.5 for 2048 pixels), the voxel scale (x
    negative for a mirrored camera) with the stage's translation, and the stage's
    rotation (45 or 90 degrees on a MuVi SPIM, none on others).  The result is the
    affine Luxendo's own BigDataViewer export (bdv.xml) gives each view.  None when the
    JSON gives no affine or a malformed one."""
    process = info.get("processingInformation")
    entries = process.get("affine_to_sample") if isinstance(process, dict) else None
    if not isinstance(entries, list) or not entries:
        return None
    found = []
    for e in entries:
        m = e.get("matrix") if isinstance(e, dict) else None
        t = e.get("translation") if isinstance(e, dict) else None
        if not (isinstance(m, list) and isinstance(t, list) and len(m) == 3 and len(t) == 3):
            return None
        a = np.eye(4)
        for r in range(3):
            if not (isinstance(m[r], list) and len(m[r]) == 3):
                return None
            row = [_number(v) for v in m[r]] + [_number(t[r])]
            if any(v is None for v in row):
                return None
            a[r] = row
        if not np.isfinite(a).all():
            return None
        found.append(a)
    out = np.eye(4)
    for a in found:
        out = a @ out
    return out


def luxendo_placement(stage, sizes: dict):
    """Where a stack lies in the sample frame: ``("position", {axis: Quantity})``, its
    first pixel's centre, when *stage* only scales by the pixel sizes and shifts; else
    ``("edge", matrix)``, the affine (4 x 4) from the image's own coordinates (pixel
    index times pixel size) into the sample frame: a turned stack (the stage's
    rotation) or a mirrored camera (a negative x scale, the second camera of a MuVi
    SPIM).  None without x, y and z pixel sizes in micrometres."""
    px = []
    for axis in "xyz":
        q = sizes.get(axis)
        if q is None or q.unit != "micrometer":
            return None
        px.append(q.value)
    own = np.eye(4)
    for r in range(3):
        for c in range(3):
            v = stage[r, c] / px[c]
            own[r, c] = np.sign(v) if abs(abs(v) - 1) <= SAME_SCALE else 0.0 if abs(v) <= SAME_SCALE else v
        own[r, 3] = stage[r, 3] + 0.0
    if np.array_equal(own[:3, :3], np.eye(3)):
        position = {a: quantity(own[r, 3], "micrometer", positive=False) for r, a in enumerate("xyz")}
        return "position", {a: q for a, q in position.items() if q is not None}
    return "edge", own


def luxendo_placed(meta: Metadata, stage):
    """*meta* placed by *stage* (``luxendo_placement``) and the stack's edge, or None."""
    found = None if stage is None else luxendo_placement(stage, dict(meta.pixel_sizes))
    if found is None:
        return meta, None
    if found[0] == "edge":
        return meta, found[1]
    return Metadata(pixel_sizes=dict(meta.pixel_sizes), channels=meta.channels, position=found[1],
                    coordinate_system=system_id("sample")), None


def _luxendo(h5, path, reader, resolutions) -> list:
    base = h5["Data"]
    if base.ndim != 3:
        raise UnsupportedFormatError(f"{path!r}: Luxendo Data with {base.ndim} axes (z, y, x expected)")
    levels = sorted((n for n in h5 if LEVEL.match(n)),
                    key=lambda n: -int(np.prod(h5[n].shape)))
    meta, edge = luxendo_placed(_luxendo_metadata(h5, base), luxendo_stage(luxendo_info(h5)))
    listed = resolutions == "all"
    pyramid = []
    for r, name in enumerate(["Data"] + levels):
        ds = h5[name]
        index = {"series": 0, "resolution": r} if (listed or r) else {"series": 0}
        pyramid.append(_StackImage(0, os.path.basename(path), index, "tczyx", [[ds]],
                                   (1, 1) + ds.shape, ds.dtype.newbyteorder("="), reader, name,
                                   meta if r == 0 else None))
    for image in pyramid:
        image._resolutions = pyramid
        if image is not pyramid[0]:
            image._meta = None                           # scaled from level 0 by the base class
    pyramid[0]._edge, pyramid[0]._placed = edge, edge is not None or meta.coordinate_system is not None
    images = pyramid if listed else pyramid[:1]
    for n, image in enumerate(images):
        image._position = n
    return images


def stage_systems(bases) -> tuple:
    """Luxendo's sample frame, when a Luxendo stack of *bases* (images as opened, full
    resolution) is placed in it (``_placed``: a position or an edge)."""
    placed = any(getattr(im, "_placed", False) for im in bases)
    return (CoordinateSystem(system_id("sample")),) if placed else ()


def stage_edges(file, bases) -> tuple:
    """The edges into the sample frame of *file*'s turned or mirrored Luxendo stacks
    (``_edge`` of *bases*, the images as opened), over each image's axes as they are
    now (after ``open(axes=...)``)."""
    from .bdv import _edge
    found = {}
    for base in bases:
        if getattr(base, "_edge", None) is not None:
            found.setdefault(image_key(base), base._edge)
    edges, seen = [], set()
    for image in file.images:
        key = image_key(image)
        matrix = found.get(key)
        if key in seen or matrix is None:
            continue
        seen.add(key)
        edge = _edge(matrix, image.axes, key, system_id("sample"))
        if edge is None:
            warnings.warn(UserWarning(
                f"{file.path}: {image.name!r} has no edge into 'sample': it leaves the plane its "
                f"axes {image.axes!r} keep (open it with x, y and z, e.g. squeeze=False, for "
                "the edge)"), stacklevel=3)
        else:
            edges.append(edge)
    return tuple(edges)


# -- Fiji HDF5 (Vibez) ----------------------------------------------------------

def _datasets_with_sizes(h5) -> list:
    h5py = _hdf5.h5py_module()
    found = []
    h5.visititems(lambda n, o: found.append(n) if isinstance(o, h5py.Dataset)
                  and "element_size_um" in o.attrs else None)
    return sorted(found)


def _fiji(h5, path, reader) -> list:
    names = _datasets_with_sizes(h5)
    where = os.path.basename(path)
    matched = {n: TIME_CHANNEL.match(n) for n in names}
    if names and all(matched.values()):
        grid = {(int(m.group(1)), int(m.group(2))): n for n, m in matched.items()}
        times = sorted({t for t, _ in grid})
        channels = sorted({c for _, c in grid})
        shapes = {h5[n].shape for n in names}
        dtypes = {h5[n].dtype.newbyteorder("=") for n in names}
        if len(shapes) == 1 and len(dtypes) == 1 and len(next(iter(shapes))) in (2, 3):
            shape = next(iter(shapes))
            spatial = "zyx"[-len(shape):]
            datasets = [[h5[grid[(t, c)]] if (t, c) in grid else None for c in channels]
                        for t in times]
            absent = sum(ds is None for row in datasets for ds in row)
            if absent:
                warnings.warn(MissingImagesWarning(
                    f"{where}: {absent} of {len(times) * len(channels)} t / channel datasets "
                    "are missing: read as zeros"), stacklevel=4)
            first = h5[names[0]]
            meta = Metadata(pixel_sizes=_sizes(first),
                            channels=tuple(Channel() for _ in channels))
            full = (len(times), len(channels)) + (shape if len(shape) == 3 else (1,) + shape)
            return [_StackImage(0, where, {"series": 0}, "tczyx", datasets, full,
                                dtypes.pop(), reader, "fiji", meta)]
    images = []
    for n, name in enumerate(names):
        ds = h5[name]
        if ds.ndim not in (2, 3):
            raise UnsupportedFormatError(
                f"{where}: dataset {name!r} has {ds.ndim} axes; a Fiji HDF5 dataset records "
                "no axis order beyond z, y, x")
        meta = Metadata(pixel_sizes=_sizes(ds), channels=(Channel(),))
        images.append(_StackImage(n, f"{where} {name}", {"series": n}, "zyx"[-ds.ndim:], [[ds]],
                                  ds.shape, ds.dtype.newbyteorder("="), reader, name, meta))
    if len(images) > 1:                     # datasets of one file: named by their paths (_naming)
        for image, name in zip(images, names):
            image._own_name = name
    return images


class _Hdf5File(File):
    backend = NAME

    def __init__(self, path, images, h5, reader, fmt):
        self.format = fmt
        #: the images as opened, full resolution (a Luxendo stack's place: stage_systems)
        self._bases = [im.resolutions[0] if im.resolutions else im for im in images]
        super().__init__(path, images)
        self._h5 = h5
        self._reader = reader

    def _declare_coordinate_systems(self):
        return stage_systems(self._bases) if self.format == "luxendo" else ()

    def _declare_coordinate_transformations(self):
        return stage_edges(self, self._bases) if self.format == "luxendo" else ()

    def close(self) -> None:
        super().close()
        self._reader.close()
        self._h5.close()


def open(path: str, tiles: str = "separate", resolutions: str = "base"):  # noqa: A001 - backend protocol
    from .. import _routes
    if _routes.rust("HDF5"):
        # the model in Rust (Workplan MR5, MR56): layout, images, metadata, reads; no h5py
        from . import _h5_model
        if _h5_model.available():
            return _h5_model.open(path, NAME, tiles, resolutions, lambda: open_python(path, tiles, resolutions))
    return open_python(path, tiles, resolutions)


def open_python(path: str, tiles: str = "separate", resolutions: str = "base") -> _Hdf5File:
    """The file on the Python route (h5py): the reference in tests."""
    h5py = _hdf5.h5py_module("reading HDF5 files")
    try:
        h5 = h5py.File(path, "r")
    except OSError as exc:
        raise CorruptFileError(f"{path!r}: {exc}") from exc
    reader = _hdf5.ChunkReader(path)
    try:
        fmt = _hdf5.classify(h5)
        if fmt == "luxendo":
            images = _luxendo(h5, path, reader, resolutions)
        elif fmt == "fiji-hdf5":
            images = _fiji(h5, path, reader)
        else:
            raise UnsupportedFormatError(f"{path!r}: not a Luxendo or Fiji HDF5 file")
    except BaseException:
        reader.close()
        h5.close()
        raise
    return _Hdf5File(path, images, h5, reader, fmt)
