"""Luxendo / Bruker light-sheet experiments (TruLive3D, InVi, MuVi, LCS SPIM): an
experiment *folder* read as one file (``[hdf5]`` extra; github.com/Luxendo/
luxendo-image; docs_private/COMPOSITE.md, "Luxendo experiment folders").

The spec fixes the places, not the names::

    <experiment>/                       a timestamp, renamed by users
        raw/
            stack_0-Zstack_channel_0-Cyan_obj_bottom/     one per stack, channel, objective
                Cam_long_00000.lux.h5    one stack per camera and time point (``hdf5`` reads one)
                Cam_long_00000.json      its JSON, the same as the file's ``metadata``
        processed/                      Image Processor output: not part of it, opens alone
        main_raw.lux.h5                 link files: datasets that are external links into raw/
        imaris.ims, ims/stacks/imaris_<n>.ims, bdv.xml + bdv.h5   (seen next to it, not in the spec)

- **Any part opens the experiment** (``owner``): the experiment folder, ``raw/``,
  a stack / channel folder, a ``.lux.h5`` or ``.json`` in one, a link file.  The
  walk up stops at the folder holding ``raw/``.  ``multifile=False``: a
  ``.lux.h5`` or a link file reads alone, by its own backend.
- **Pixels always come from raw/**: every ``.lux.h5`` in raw/'s folders.  Each
  file's place is what its own JSON (the ``metadata`` dataset the microscope writes
  into it) says: ``stack`` (with its grid position), ``channel``, ``objective``,
  ``camera`` and ``time_point``.  Folder and file names are never read for it (Bugra,
  2026-12-14): every file's JSON is read when the experiment opens.  A file whose JSON
  lacks its stack, channel, camera or time point is refused.  Of two files at one place,
  the one whose JSON stamps its acquisition later is read and one ``CompositeWarning``
  counts the others: a stack acquired again, which Luxendo saves beside the first as
  ``<name>_R_<n>.lux.h5``.  Without a time stamp on each, or with the same one, they are
  refused; names never decide it.  One image per stack, grid position, objective and camera, ``tczyx`` --
  ``t`` the JSON's time point, ``c`` the channels by Luxendo channel number.  A time
  point and channel the other files say should be there but no file gives reads as
  zeros (one ``MissingImagesWarning``).  Every file's JSON is checked again when it is
  first read (it may have changed since), and its size and type: a file that does not
  fit its place raises ``CorruptFileError`` naming it.
- **Link files say what should exist**, never where pixels come from: the first of
  ``main_raw.lux.h5`` (``main_processed.lux.h5``, ``main.lux.h5``), the experiment
  folder's ``.ims`` files, the ``ims/stacks`` ones, a ``bdv.xml`` with its ``.h5``
  that links any raw file.  A file one names that raw/ lacks has no JSON to place it:
  it is left out and counted in one ``MissingImagesWarning``.  A ``bdv.xml`` whose
  ``.h5`` is missing (BioImage Archive S-BIAD3686) is passed over with a
  ``CompositeWarning``.
- A stack scanned as a grid of tiles states it in its JSON as
  ``"stack": "<stack>-x<column>-y<row>"`` (``"0-x01-y00"``).  The index (decision
  ZS-6, Bugra 2026-12-14): ``series`` the stack, ``tile`` its grid position row by
  row (when a stack has several), ``view`` the objective and camera (when there are
  several).  ``tiles="mosaic"`` is refused for grid tiles.
- Pixel sizes, channel names and wavelengths as one ``.lux.h5`` gives them
  (``hdf5``); the time step from the first and last stack's time stamps; the place
  from the JSON's ``affine_to_sample``, all of it, in the system ``sample``.
- The ``.lux.h5`` files are opened when read, at most ``open_files()`` kept open
  between reads.
"""
from __future__ import annotations

import builtins
import datetime
import json
import os
import re
import threading
import warnings
import xml.etree.ElementTree as ET
from collections import OrderedDict
from typing import Optional

import numpy as np

from .. import _parts
from .._base import File, Image
from .._errors import CompositeWarning, CorruptFileError, MissingImagesWarning, UnsupportedFormatError
from .._metadata import Channel, Metadata, quantity
from . import _hdf5
from .._spatial import system_id
from .hdf5 import SAME_SCALE, LEVEL, _luxendo_metadata, luxendo_placement, luxendo_stage, stage_edges, stage_systems
from . import _rules

NAME = "luxendo"
RAW = "raw"
SUFFIX = ".lux.h5"
#: a stack as the JSON states it: "2", or "0-x01-y00" for grid tile (column 1, row 0)
STATED_STACK = re.compile(r"^\s*(\d+)(?:-x(\d+)-y(\d+))?\s*$", re.IGNORECASE)
#: the spec's link files in the experiment folder, asked first
MAIN_FILES = ("main_raw.lux.h5", "main_processed.lux.h5", "main.lux.h5")
#: link files in the experiment folder (and Imaris ones in ims/stacks/)
LINK_SUFFIXES = (".ims", ".h5", ".xml")
#: .lux.h5 files kept open at once (a long time series has thousands): None follows the
#: process setting, ``micro_reader_core.set_open_hdf5_files`` (issue #40, point 3)
OPEN_FILES = None
#: that setting's default, for a micro-reader-core without ``open_hdf5_files``
DEFAULT_OPEN_FILES = 64
#: groups looked at in a link file before giving up (a link file is small)
MAX_LINK_GROUPS = 1_000_000


def open_files() -> int:
    """The .lux.h5 files kept open between reads: ``OPEN_FILES``, else the process
    setting the Rust route uses too (``micro_reader_core.set_open_hdf5_files``)."""
    if OPEN_FILES is not None:
        return OPEN_FILES
    try:
        from micro_reader_core import open_hdf5_files
    except ImportError:                             # a core older than 0.2.3
        return DEFAULT_OPEN_FILES
    return open_hdf5_files()


# -- which files belong ------------------------------------------------------------

def _holds_stacks(folder: str) -> bool:
    try:
        with os.scandir(folder) as entries:
            return any(e.name.lower().endswith(SUFFIX) and e.is_file() for e in entries)
    except OSError:
        return False


def _is_raw(folder: str) -> bool:
    """*folder* is an experiment's ``raw/``: named so, holding a folder of stacks."""
    if os.path.basename(folder).lower() != RAW:
        return False
    try:
        with os.scandir(folder) as entries:
            subfolders = sorted(e.path for e in entries if e.is_dir())
    except OSError:
        return False
    return any(_holds_stacks(s) for s in subfolders)


def _is_root(folder: str) -> bool:
    raw = os.path.join(folder, RAW)
    return os.path.isdir(raw) and _is_raw(raw)


def experiment_folder(path: str) -> Optional[str]:
    """The experiment *path* is a part of (the folder holding ``raw/``), or None."""
    path = os.path.abspath(path)
    if os.path.isdir(path):
        if _is_root(path):
            return path
        parent = os.path.dirname(path)
        if _is_raw(path):
            return parent
        if os.path.basename(parent).lower() == RAW and _holds_stacks(path) and _is_raw(parent):
            return os.path.dirname(parent)
        return None
    folder, name = os.path.split(path)
    low = name.lower()
    if low.endswith(SUFFIX) or low.endswith(".json"):
        raw = os.path.dirname(folder)
        if os.path.basename(raw).lower() == RAW and (
                low.endswith(SUFFIX) or os.path.exists(path[:-len(".json")] + SUFFIX)):
            return os.path.dirname(raw)
    if low.endswith(LINK_SUFFIXES) and _is_root(folder):
        return folder
    if low.endswith(".ims") and os.path.basename(folder).lower() == "stacks":
        ims = os.path.dirname(folder)
        if _is_ims_folder(os.path.basename(ims)) and _is_root(os.path.dirname(ims)):
            return os.path.dirname(ims)
    return None


def _is_ims_folder(name: str) -> bool:
    return name.lower() == "ims" or name.lower().endswith("_ims")


def may_own(folder: str, name: str, folders) -> bool:
    """``group_files``' cheap test (names and cached listings only)."""
    core = _hdf5.rust_rules()
    if core is not None:
        now, named = core.luxendo_may_own(folder, name)
        return now or (named is not None and named in folders.names(folder))
    low = name.lower()
    if low.endswith(SUFFIX) or low.endswith(".json"):
        return folders.base(folder, 1).lower() == RAW
    if low.endswith(LINK_SUFFIXES):
        return RAW in folders.names(folder) or (
            folders.base(folder).lower() == "stacks" and _is_ims_folder(folders.base(folder, 1)))
    return False


def owner(path: str, head):
    """Any part of an experiment (module docstring) -> the experiment folder.
    A ``.lux.h5`` or link file is a ``member``: ``multifile=False`` reads it
    alone."""
    from . import _rust_owner
    part = _rust_owner.owner("luxendo", "MICRO_READER_HDF5", path, head)   # the Rust rule, on the Rust route
    if part is not _rust_owner.PYTHON:
        return part
    root = experiment_folder(path)
    if root is None:
        return None
    member = os.path.isfile(path) and not path.lower().endswith(".json")
    return _parts.Part(root, root, member=member)


@_rules.rule
def sniff(head: bytes, path: str) -> bool:
    return False                                     # an experiment is a folder


def sniff_folder(path: str) -> bool:
    core = _hdf5.rust_rules()
    if core is not None:
        return core.luxendo_sniff_folder(path)
    return experiment_folder(path) == os.path.abspath(path)


# -- what the JSON says -------------------------------------------------------------

def _int(value) -> Optional[int]:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _text(value) -> Optional[str]:
    return str(value).strip() if value is not None and str(value).strip() else None


def _stack(value) -> tuple:
    """A stack as the JSON states it -> (stack, grid position (column, row) or None);
    (None, None) when it says none."""
    found = STATED_STACK.match(str(value)) if value is not None else None
    if found is None:
        return _int(value), None
    return int(found.group(1)), ((int(found.group(2)), int(found.group(3))) if found.group(2) else None)


def _shown(stack, grid) -> str:
    """A stack and its grid position as Luxendo names them: ``0``, ``0-x01-y00``."""
    return f"{stack}-x{grid[0]:02d}-y{grid[1]:02d}" if grid else str(stack)


def _same(a, b) -> bool:
    return str(a).lower() == str(b).lower()


# -- one stack folder's files of one camera -----------------------------------------

class _Group:
    """The files of one stack, grid position, objective, camera and channel: ``files``
    {time point: path}, by what each file's own JSON says."""

    def __init__(self, folder: str, identity: dict):
        self.folder = folder                         # its first file's folder in raw/ (messages only)
        self.files: dict = {}
        self.identity = identity
        self.shape = self.dtype = None
        self.levels: dict = {}                       # level name -> shape
        self.chunks: dict = {}                       # dataset name -> its chunks (None: contiguous)
        self.metadata: Optional[Metadata] = None
        #: its first file's affine from pixel index into the sample frame (luxendo_stage)
        self.stage = None

    def key(self) -> tuple:
        i = self.identity
        return (i["stack"], i.get("grid") or (), str(i["objective"]).lower(), str(i["camera"]).lower())

    def channel(self) -> int:
        return self.identity["channel"]


def _info(h5) -> dict:
    """The JSON ``metadata`` dataset of a ``.lux.h5`` ({} when absent or not JSON)."""
    try:
        text = h5["metadata"][()]
        info = json.loads(text.decode() if isinstance(text, bytes) else text)
    except (KeyError, ValueError, TypeError, AttributeError, OSError):
        return {}
    return info if isinstance(info, dict) else {}


def _stated(info: dict) -> dict:
    """What a file's JSON says of its place (missing keys left out)."""
    process = info.get("processingInformation") or {}
    stack, grid = _stack(process.get("stack"))
    out = {"time_point": _int(process.get("time_point")), "stack": stack,
           "grid": f"x{grid[0]:02d}-y{grid[1]:02d}" if grid else None,
           "channel": _int(process.get("channel")),
           "channel_description": _text(process.get("channel_description")),
           "objective": _text(process.get("objective")), "camera": _text(process.get("camera"))}
    return {k: v for k, v in out.items() if v is not None}


def _place(path: str, info: dict) -> tuple:
    """A stack file's place, from what its own JSON (the ``metadata`` dataset the
    microscope writes into it) says, never from its folder's or file's name (Bugra,
    2026-12-14) -> (time point, identity)."""
    stated = _stated(info)
    for key in ("stack", "channel", "camera", "time_point"):
        if key not in stated:
            raise UnsupportedFormatError(
                f"{path!r}: its metadata gives no {key} (processingInformation.{key}): a Luxendo "
                "stack's place is read from its metadata only")
    grid = _stack((info.get("processingInformation") or {}).get("stack"))[1]
    return stated["time_point"], {
        "stack": stated["stack"], "grid": grid, "channel": stated["channel"],
        "channel_description": stated.get("channel_description"),
        # a microscope with one detection objective may name none
        "objective": stated.get("objective") or "", "camera": stated["camera"]}


def _identify(group: _Group, h5) -> None:
    """What a group's first file holds (its place is already read)."""
    path = group.files[min(group.files)]
    if "Data" not in h5 or not hasattr(h5["Data"], "shape") or h5["Data"].ndim != 3:
        raise CorruptFileError(f"{path!r}: not a Luxendo stack (no 3-D Data dataset)")
    base = h5["Data"]
    group.shape, group.dtype = base.shape, base.dtype.newbyteorder("=")
    group.levels = {n: h5[n].shape for n in h5 if LEVEL.match(n)}
    group.chunks = {n: h5[n].chunks for n in ["Data"] + list(group.levels)}
    group.metadata = _luxendo_metadata(h5, base)
    group.stage = luxendo_stage(_info(h5))


# -- link files: what should exist -------------------------------------------------

def _linked(filename: str):
    """An external link's file -> (stack folder, file name) in raw/, or None."""
    parts = [p for p in re.split(r"[\\/]+", filename) if p not in ("", ".")]
    for k in range(len(parts) - 1, -1, -1):
        if parts[k].lower() == RAW:
            rest = parts[k + 1:]
            return (rest[0], rest[1]) if len(rest) == 2 else None
    return None


def _links(path: str) -> list:
    """The raw stack files an HDF5 link file's external links name (followed
    nowhere: the files are not opened)."""
    h5py = _hdf5.h5py_module("reading Luxendo experiments")
    found, seen = [], [0]

    def walk(group):
        for name in group:
            seen[0] += 1
            if seen[0] > MAX_LINK_GROUPS:
                return
            link = group.get(name, getlink=True)
            if isinstance(link, h5py.ExternalLink):
                target = _linked(link.filename)
                if target is not None:
                    found.append(target)
            elif isinstance(link, h5py.HardLink):
                obj = group.get(name)
                if isinstance(obj, h5py.Group):
                    walk(obj)
    try:
        with h5py.File(path, "r") as h5:
            walk(h5)
    except (OSError, KeyError) as exc:
        warnings.warn(CompositeWarning(f"{path!r}: cannot be read as a link file ({exc}): "
                                       "not used"), stacklevel=4)
        return []
    return found


def _bdv_target(xml: str) -> Optional[str]:
    """The ``.h5`` a BigDataViewer XML names (None: not one)."""
    try:
        tree = ET.parse(xml)
    except (ET.ParseError, OSError):
        return None
    loader = tree.getroot().find(".//ImageLoader")
    hdf5 = loader.find("hdf5") if loader is not None else None
    if hdf5 is None or not (hdf5.text or "").strip():
        return None
    return os.path.join(os.path.dirname(xml), hdf5.text.strip())


def _link_files(root: str) -> list:
    """Sources of what should exist, in order; each a list of link files read
    together (the ``ims/stacks`` files: one per stack)."""
    with os.scandir(root) as entries:
        files = sorted(e.path for e in entries if e.is_file())
    by_name = {os.path.basename(p).lower(): p for p in files}
    sources = [[by_name[n]] for n in MAIN_FILES if n in by_name]
    sources.append([p for p in files if p.lower().endswith(".ims")])
    stacks = []
    with os.scandir(root) as entries:
        folders = sorted(e.path for e in entries if e.is_dir() and _is_ims_folder(e.name))
    for folder in folders:
        inner = os.path.join(folder, "stacks")
        if os.path.isdir(inner):
            stacks += sorted(os.path.join(inner, n) for n in os.listdir(inner)
                             if n.lower().endswith(".ims"))
    sources.append(stacks)
    for xml in (p for p in files if p.lower().endswith(".xml")):
        target = _bdv_target(xml)
        if target is None:
            continue
        if not os.path.exists(target):
            sources.append([("missing", xml, target)])
        else:
            sources.append([target])
    return [s for s in sources if s]


def _expected(root: str) -> tuple:
    """{(stack folder, file name)} the first usable link source names, and
    that source's files (empty: none)."""
    for source in _link_files(root):
        if isinstance(source[0], tuple):
            _, xml, target = source[0]
            warnings.warn(CompositeWarning(
                f"{xml!r} names {os.path.basename(target)!r}, which is missing: the time "
                "points and channels come from raw/ alone"), stacklevel=4)
            continue
        found = set()
        for path in source:
            found.update(_links(path))
        if found:
            return found, source
    return set(), []


# -- reading -----------------------------------------------------------------------

class _Files:
    """The experiment's ``.lux.h5`` files open at once: at most ``limit`` not
    being read, the least recently used closed first.  A file's JSON and
    datasets are checked against its place when it is first opened."""

    def __init__(self, reader: _hdf5.ChunkReader, limit: Optional[int] = None):
        self._h5py = _hdf5.h5py_module("reading Luxendo experiments")
        self._reader = reader
        #: None: open_files(), read at every eviction (the setting may change)
        self._limit = limit
        self._open: OrderedDict = OrderedDict()
        self._use: dict = {}
        self._checked: set = set()
        self._lock = threading.Lock()

    def acquire(self, path: str, check) -> object:
        with self._lock:
            h5 = self._open.get(path)
            if h5 is None:
                try:
                    h5 = self._h5py.File(path, "r")
                except OSError as exc:
                    raise CorruptFileError(f"{path!r}: {exc}") from exc
                self._open[path] = h5
            self._open.move_to_end(path)
            self._use[path] = self._use.get(path, 0) + 1
            try:
                if path not in self._checked:
                    check(h5)
                    self._checked.add(path)
            except BaseException:
                self._use[path] -= 1
                raise
            self._evict()
            return h5

    def release(self, paths) -> None:
        with self._lock:
            for path in paths:
                self._use[path] -= 1
            self._evict()

    def _evict(self) -> None:
        limit = open_files() if self._limit is None else self._limit
        for path in list(self._open):
            if len(self._open) <= limit:
                return
            if self._use.get(path, 0) == 0:
                h5 = self._open.pop(path)
                self._reader.forget(h5.filename)
                h5.close()

    def close(self) -> None:
        with self._lock:
            for h5 in self._open.values():
                h5.close()
            self._open.clear()


class _ExperimentImage(Image):
    """One stack / objective / camera, one resolution level: ``grid[t][c]``
    is the stack file's path, or None (missing: zeros)."""

    def __init__(self, position, name, index, grid, channels, t0, level, shape, dtype,
                 files: _Files, reader, metadata, chunks=None):
        self._grid = grid
        self._channels = channels                    # per c: the group's identity
        self._t0 = t0
        self._level = level
        self._files = files
        self._reader = reader
        self._meta = metadata
        self._missing = any(p is None for row in grid for p in row)
        self._closed = False
        super().__init__(position, "tczyx", shape, dtype, name=name, index=index,
                         read_unit=(1, 1, *chunks) if chunks else None)

    def _check(self, t: int, c: int):
        expected, base = self._channels[c], self.shape[2:]

        def check(h5):
            path = h5.filename
            stated = _stated(_info(h5))
            place = {**{k: expected[k] for k in ("stack", "channel", "objective", "camera")
                        if expected.get(k) is not None}, "time_point": t + self._t0}
            if expected.get("grid"):
                place["grid"] = "x{:02d}-y{:02d}".format(*expected["grid"])
            for key, value in place.items():
                if key in stated and not _same(stated[key], value):
                    raise CorruptFileError(
                        f"{path!r}: its metadata says {key} {stated[key]!r}, its place in the "
                        f"experiment {value!r}")
            ds = h5.get(self._level)
            if ds is None or not hasattr(ds, "shape") or tuple(ds.shape) != tuple(base) or \
                    ds.dtype.newbyteorder("=") != self.dtype:
                found = "none" if ds is None else f"{getattr(ds, 'shape', '?')} {getattr(ds, 'dtype', '?')}"
                raise CorruptFileError(
                    f"{path!r}: {self._level} is {found}, the experiment's {tuple(base)} "
                    f"{self.dtype}")
        return check

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this Luxendo image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        ts, cs, zs, ys, xs = block
        out = (np.zeros if self._missing else np.empty)(
            tuple(s.stop - s.start for s in block), dtype=self.dtype)
        read, jobs, held = 0, [], []
        try:
            for t in range(ts.start, ts.stop):
                for c in range(cs.start, cs.stop):
                    path = self._grid[t][c]
                    if path is None:
                        continue                     # missing: zeros
                    h5 = self._files.acquire(path, self._check(t, c))
                    held.append(path)
                    read += self._reader.plan((path, self._level), h5[self._level],
                                              (zs, ys, xs), out[t - ts.start, c - cs.start], jobs)
            return out, read + self._reader.run(jobs)
        finally:
            self._files.release(held)

    def _read_metadata(self):
        return self._meta() if callable(self._meta) else self._meta

    def _member_paths(self) -> list:
        return [p for row in self._grid for p in row if p is not None]

    def close(self) -> None:
        self._closed = True


def _time_step(paths: list, t0_t1: tuple):
    """The mean time step between the first and the last of *paths* (their
    JSON's first time stamp), or None."""
    h5py = _hdf5.h5py_module()
    stamps = []
    for path in paths:
        sidecar = path[:-len(SUFFIX)] + ".json"
        info = {}
        try:
            with builtins.open(sidecar, encoding="utf-8") as fh:
                info = json.load(fh)
        except (OSError, ValueError):
            try:
                with h5py.File(path, "r") as h5:
                    info = _info(h5)
            except OSError:
                return None
        stamp = _first_stamp(info)
        if stamp is None:
            return None
        stamps.append(stamp)
    steps = t0_t1[1] - t0_t1[0]
    if len(stamps) != 2 or steps <= 0:
        return None
    return quantity((stamps[1] - stamps[0]).total_seconds() / steps, "second")


class _ExperimentFile(File):
    backend = NAME
    format = "luxendo"

    def __init__(self, path, images, files: _Files, reader, links: list):
        #: the images as opened, full resolution (a stack's place: stage_systems)
        self._bases = [im.resolutions[0] if im.resolutions else im for im in images]
        super().__init__(path, images)
        self._files = files
        self._reader = reader
        #: the link files that said which files should exist (empty: none)
        self.link_files = list(links)

    def _declare_coordinate_systems(self):
        return stage_systems(self._bases)

    def _declare_coordinate_transformations(self):
        return stage_edges(self, self._bases)

    def close(self) -> None:
        super().close()
        self._files.close()
        self._reader.close()


def _first_stamp(info: dict) -> Optional[datetime.datetime]:
    """When a stack file's acquisition began: its JSON's first time stamp (UTC where it
    names no zone, as the Rust route reads it), or None.  The microscope writes it as
    ``processingInformation.acquisition[0].time_stamps[0]``; a top-level ``acquisition`` is
    read where that has none."""
    for acquisition in ((info.get("processingInformation") or {}).get("acquisition"),
                        info.get("acquisition")):
        try:
            stamp = datetime.datetime.fromisoformat(acquisition[0]["time_stamps"][0])
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            continue
        return stamp if stamp.tzinfo else stamp.replace(tzinfo=datetime.timezone.utc)
    return None


def _scan(raw: str) -> list:
    """Every ``.lux.h5`` file in raw/'s folders: [(its folder, its path)]. Where a file
    lies only finds it; its place is what its own JSON says."""
    found = []
    with os.scandir(raw) as entries:
        folders = sorted((e.name, e.path) for e in entries if e.is_dir())
    for folder, folder_path in folders:
        with os.scandir(folder_path) as entries:
            names = sorted(e.name for e in entries if e.is_file() and e.name.lower().endswith(SUFFIX))
        found.extend((folder, os.path.join(folder_path, name)) for name in names)
    return found


def open(path: str, tiles: str = "separate", resolutions: str = "base"):  # noqa: A001
    from .. import _routes
    if _routes.rust("HDF5"):
        # the model in Rust (Workplan MR5, MR56): the experiment, its checks and reads; no h5py
        from . import _h5_model
        if _h5_model.available():
            return _h5_model.open(path, NAME, tiles, resolutions, lambda: open_python(path, tiles, resolutions))
    return open_python(path, tiles, resolutions)


def open_python(path: str, tiles: str = "separate", resolutions: str = "base") -> _ExperimentFile:
    """The experiment on the Python route (h5py): the reference in tests."""
    h5py = _hdf5.h5py_module("reading Luxendo experiments")
    root = experiment_folder(path)
    if root is None:
        raise UnsupportedFormatError(f"{path!r} is not a part of a Luxendo experiment (a folder "
                                     "holding raw/ with folders of .lux.h5 stacks)")
    raw = os.path.join(root, RAW)
    found = _scan(raw)
    if not found:
        raise CorruptFileError(f"{root!r}: no stack file of the experiment is there (raw/ "
                               "holds no .lux.h5)")

    def shown(path):
        return os.path.relpath(path, root).replace(os.sep, "/")

    # every file's place is what its own JSON says (stack, grid position, channel,
    # objective, camera, time point), never its folder's or file's name
    groups: dict = {}
    retaken = []                    # (the file left out, its group, its time point)
    stamp_of = {}                   # each file's first time stamp: it orders the takes
    for folder, path in found:
        try:
            with h5py.File(path, "r") as h5:
                info = _info(h5)
        except OSError as exc:
            raise CorruptFileError(f"{path!r}: {exc}") from exc
        t, identity = _place(path, info)
        stamp_of[path] = stamp = _first_stamp(info)
        group = _Group(folder, identity)
        group = groups.setdefault(group.key() + (group.channel(),), group)
        if t in group.files:
            # a stack acquired again (Luxendo saves it beside the first as _R_<n>): the take
            # its JSON stamps later is read, never what the names say
            other = group.files[t]
            earlier = stamp_of[other]
            if earlier is not None and stamp is not None and earlier != stamp:
                kept, left = (path, other) if stamp > earlier else (other, path)
                group.files[t] = kept
                retaken.append((left, group, t))
                continue
            why = ("the same acquisition time stamp" if earlier is not None and stamp is not None
                   else "no acquisition time stamp to tell which was acquired later")
            key = group.key()
            raise UnsupportedFormatError(
                f"{root!r}: channel {group.channel()} twice for stack {_shown(key[0], key[1])}, "
                f"objective {key[2]!r}, camera {key[3]!r}, time point {t}: "
                f"{shown(other)} and {shown(path)} (their metadata give {why})")
        group.files[t] = path
    if retaken:
        left, group, t = retaken[0]
        warnings.warn(CompositeWarning(
            f"{root!r}: {len(retaken)} stack files are left out: a file at the same place was "
            f"acquired later (by its metadata's time stamp) and is read instead (e.g. "
            f"{shown(group.files[t])!r} for {shown(left)!r})"), stacklevel=3)
    # the link files say which files should exist; one raw/ lacks has no JSON to say its
    # place, so it is only counted
    expected, links = _expected(root)
    on_disk = {f"{folder}/{os.path.basename(path)}".lower() for folder, path in found}
    lost = sorted(f"{folder}/{name}" for folder, name in expected
                  if f"{folder}/{name}".lower() not in on_disk)
    if lost:
        warnings.warn(MissingImagesWarning(
            f"{root!r}: {os.path.basename(links[0])!r} names {len(lost)} stack files that are "
            f"missing (e.g. {'raw/' + lost[0]!r}): a stack file's place is read from its own "
            "metadata, so they are left out"), stacklevel=3)

    reader = _hdf5.ChunkReader(root)
    try:
        for group in groups.values():
            first = group.files[min(group.files)]
            try:
                with h5py.File(first, "r") as h5:
                    _identify(group, h5)
            except OSError as exc:
                raise CorruptFileError(f"{first!r}: {exc}") from exc
        images = _images(root, list(groups.values()), tiles, resolutions, reader)
    except BaseException:
        reader.close()
        raise
    files = _Files(reader)
    for image in images:
        for member in image.resolutions:
            member._files = files
    return _ExperimentFile(root, images, files, reader, links)


def _images(root, groups, tiles, resolutions, reader) -> list:
    by_image: dict = {}
    for group in groups:
        by_image.setdefault(group.key(), []).append(group)
    # a stack's grid tiles row by row, as their tile index counts them
    keys = sorted(by_image,
                  key=lambda k: (k[0], k[1][::-1], k[2], k[3]))
    stacks = sorted({k[0] for k in keys})
    # per stack its grid positions, row by row
    tiles_of = {s: sorted({k[1] for k in keys if k[0] == s}, key=lambda g: g[::-1]) for s in stacks}
    tiled = any(len(t) > 1 for t in tiles_of.values())
    views = sorted({k[2:] for k in keys})
    if tiles == "mosaic" and tiled:
        raise UnsupportedFormatError(f"{root!r}: tiles='mosaic' is not built for Luxendo grid tiles "
                                     "yet: open them with tiles='separate' and place them by "
                                     "metadata.position or coordinate_transformations")
    name = os.path.basename(root)
    images, missing, total, example = [], 0, 0, None
    for key in keys:
        members = sorted(by_image[key], key=lambda g: (g.channel(), g.folder.lower()))
        on_disk = members
        shapes = {(g.shape, g.dtype) for g in on_disk}
        if len(shapes) != 1:
            raise UnsupportedFormatError(
                f"{root!r}: the channels of stack {_shown(key[0], key[1])}, objective {key[2]!r}, "
                f"camera {key[3]!r} differ in size or type: {sorted(map(str, shapes))}")
        shape, dtype = shapes.pop()
        times = set()
        for g in members:
            times.update(g.files)
        t0, t1 = min(times), max(times)
        grid = [[g.files.get(t) for g in members] for t in range(t0, t1 + 1)]
        for t, row in enumerate(grid):
            for g, p in zip(members, row):
                if p is None:
                    missing += 1
                    example = example or (
                        f"stack {_shown(key[0], key[1])}, channel {g.channel()}, objective "
                        f"{key[2]!r}, camera {key[3]!r}, time point {t + t0}")
        total += len(grid) * len(members)
        level_names = set.intersection(*(set(g.levels) for g in on_disk))
        levels = sorted(level_names, key=lambda n: -int(np.prod(on_disk[0].levels[n])))
        index = {"series": stacks.index(key[0])}
        if tiled:
            index["tile"] = tiles_of[key[0]].index(key[1])
        if len(views) > 1:
            index["view"] = views.index(key[2:])
        ident = on_disk[0].identity
        stack = _shown(ident["stack"], ident.get("grid"))
        label = name if len(keys) == 1 else \
            f"{name} st:{stack} obj:{ident['objective']} cam:{ident['camera']}"
        firsts = sorted(on_disk[0].files.items())
        span = (firsts[0][0], firsts[-1][0])
        channels = [dict(g.identity) for g in members]
        # where the stack lies: its first channel's affine (the others should agree)
        stage = on_disk[0].stage
        if stage is not None:
            for g in on_disk:
                if g.stage is not None and np.any(np.abs(stage[:3] - g.stage[:3])
                                                  > SAME_SCALE * np.maximum(np.abs(stage[:3]), 1)):
                    warnings.warn(CompositeWarning(
                        f"{root!r}: the channels of stack {_shown(key[0], key[1])}, objective "
                        f"{key[2]!r}, camera {key[3]!r} are placed differently (raw/{on_disk[0].folder} "
                        f"and raw/{g.folder}): the first one's place is used"), stacklevel=4)
                    break
        place = None if stage is None else luxendo_placement(stage, dict(on_disk[0].metadata.pixel_sizes))

        def metadata(on_disk=on_disk, members=members, firsts=firsts, span=span, place=place):
            meta = on_disk[0].metadata
            sizes = dict(meta.pixel_sizes)
            if span[1] > span[0]:
                step = _time_step([firsts[0][1], firsts[-1][1]], span)
                if step is not None:
                    sizes["t"] = step
            placed = place is not None and place[0] == "position"
            return Metadata(pixel_sizes=sizes, channels=tuple(
                g.metadata.channels[0] if g.metadata is not None
                else Channel(name=g.identity.get("channel_description")) for g in members),
                position=place[1] if placed else {}, coordinate_system=system_id("sample") if placed else None)

        listed = resolutions == "all"
        pyramid = []
        for r, level in enumerate(["Data"] + levels):
            level_shape = shape if r == 0 else on_disk[0].levels[level]
            level_index = dict(index, resolution=r) if (listed or r) else dict(index)
            pyramid.append(_ExperimentImage(
                len(images), label, level_index, grid, channels, t0, level,
                (len(grid), len(members)) + tuple(level_shape), dtype, None, reader,
                metadata if r == 0 else None, on_disk[0].chunks.get(level)))
        pyramid[0]._placed = place is not None
        pyramid[0]._edge = place[1] if place is not None and place[0] == "edge" else None
        for image in pyramid:
            image._resolutions = pyramid
            # _naming: the files' stack, objective and camera labels tell several apart
            image._label = f"st:{stack} obj:{ident['objective']} cam:{ident['camera']}"
        images.extend(pyramid if listed else pyramid[:1])
    for n, image in enumerate(images):
        image._position = n
    if missing:
        warnings.warn(MissingImagesWarning(
            f"{root!r}: {missing} of {total} stack files are missing ({example}; the other files' "
            "time points and channels say it should be there): read as zeros"), stacklevel=4)
    return images
