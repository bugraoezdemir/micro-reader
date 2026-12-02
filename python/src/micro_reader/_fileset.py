"""What every file-set backend needs (docs/HCS.md): a plate whose planes are
separate 2-D files (Harmony, MetaXpress, ...), listed by an index file.

- ``Members``: the member files, opened on demand by the TIFF backend; at
  most ``OPEN_MEMBERS`` at once (or the set's own limit), never one that a
  read is using; as plain pages when the index file says what every page is
  (OME companion files, docs/COMPANION.md).
- ``PlaneImage``: one field, its planes stacked to ``t c z y x`` (``+ s`` for
  pages of several samples, RGB); a missing plane reads as zeros.
- ``keep_fields``: the rule for missing files (Bugra, 2026-10-13): a field
  missing some planes is kept (zeros there), a field missing all of them is
  left out; one ``MissingImagesWarning`` says how many of each.
- ``ragged_field``: a field whose channels have different z samplings, as a
  ragged image (docs/AXES.md): its ``parts`` are the channels that share
  their z indices; the whole reads them on the deepest part's grid, each
  channel's planes at the slices nearest their own focus positions, zeros
  elsewhere.  A single plane always has a nearest slice (within half a
  step); a channel with several planes must lie on the grid (within
  ``GRID_TOLERANCE`` of a step), otherwise reading the whole raises: read
  its parts."""
from __future__ import annotations

import os
import threading
import warnings
from collections import OrderedDict

import numpy as np

from . import _routes
from ._base import Image
from ._errors import CorruptFileError, MissingImagesWarning, UnsupportedFormatError

#: member files kept open at once (each holds one OS handle per reading thread)
OPEN_MEMBERS = 32
#: how far (as a fraction of the z step) a ragged field's channel with
#: several planes may sit off the whole's grid
GRID_TOLERANCE = 0.1


class Members:
    """The file set's member files, opened on demand: at most *limit* at once
    (None: ``OPEN_MEMBERS``), and never one that a read is using.

    *pages*: open each member as plain pages (``tiff.open_pages``), for index
    files that say what every page is (a plane is then (path, IFD)); otherwise
    each member is one 2-D image. *check(path, file)*: run once per member, the
    first time it is opened; it raises when the member does not belong."""

    def __init__(self, limit: int = None, pages: bool = False, check=None, expect=None, rust_set=None):
        self._open: OrderedDict = OrderedDict()   # path -> [micro_reader File, users]
        self._lock = threading.Lock()
        self._limit, self._pages, self._check = limit, bool(pages), check
        self._checked: set = set()
        #: a companion's core (``check`` is its ``check_member``): what the Rust plane
        #: set checks every member against
        self._expect = expect
        self._set = rust_set                      # the Rust plane set (``rust``): given, or made
        self._set_off = False
        #: set file -> [ThreadHandles (the engine's file), reads holding it]
        self._handles: OrderedDict = OrderedDict()

    # -- the Rust plane set (Workplan MR56 stage 4) -----------------------------------

    def rust(self):
        """The members in Rust (``micro_reader_core.PlaneSet``: opened, checked and
        planned there) on the TIFF Rust route with the engine on; None otherwise, or after
        a member the engine cannot decode sent the set back to the Python path."""
        if self._set is None and not self._set_off:
            from . import _codecs
            from .backends import _tiff_rust
            if not self._rust_allowed():
                self._set_off = True
                return None
            checks = _checks(self._expect) if self._expect is not None else None
            self._set = _tiff_rust._core.PlaneSet(self._pages, OPEN_MEMBERS if self._limit is None else self._limit,
                                                  checks, bool(_codecs.has_libjpeg_turbo()))
        return self._set

    def _rust_allowed(self) -> bool:
        """Whether reads may run on a Rust plane set: the TIFF Rust route with the engine on."""
        from . import _engine
        from .backends import _tiff_rust
        return (_routes.rust("TIFF") and _engine.engine() is not None and _tiff_rust.available()
                and hasattr(_tiff_rust._core, "PlaneSet")
                and not (self._check is not None and self._expect is None))

    def share(self, rust_set) -> None:
        """Read on *rust_set*, a format model's plane set (its members already open
        there), when reads may run in Rust (``rust``)."""
        if self._set is None and not self._set_off and self._rust_allowed():
            self._set = rust_set

    def python(self) -> None:
        """Back to the Python path (a member the engine does not decode yet)."""
        self._set, self._set_off = None, True

    def hold(self, files) -> list:
        """Hold the set's *files* (indexes) for a read: their engine files stay open until
        ``release``. Returns what to release."""
        from ._io import ThreadHandles
        files = sorted(set(files))
        with self._lock:
            names = None
            for k in files:
                entry = self._handles.get(k)
                if entry is None:
                    names = names or self._set.files()
                    entry = self._handles[k] = [ThreadHandles(names[k]), 0]
                entry[1] += 1
                self._handles.move_to_end(k)
        return files

    def release_files(self, files) -> None:
        """End a read's hold (``hold``); then close the engine's files of members no read
        holds, past as many as members stay open."""
        limit = 2 * (OPEN_MEMBERS if self._limit is None else self._limit)
        with self._lock:
            for k in files:
                entry = self._handles.get(k)
                if entry is not None:
                    entry[1] -= 1
            for k in list(self._handles):
                if len(self._handles) <= limit:
                    break
                entry = self._handles[k]
                if entry[1] == 0:
                    del self._handles[k]
                    entry[0].close()

    def _engine_numbers(self, eng, files) -> dict:
        """{set file: the engine's number} of *files* (held: ``hold``)."""
        with self._lock:
            return {k: self._handles[k][0].engine_file(eng) for k in files}

    def acquire(self, path: str):
        from .backends import tiff
        with self._lock:
            entry = self._open.get(path)
            if entry is None:
                member = (tiff.open_pages(path) if self._pages
                          else tiff.open(path, "separate", "base", companion=False))
                if self._check is not None and path not in self._checked:
                    try:
                        self._check(path, member)
                    except BaseException:
                        member.close()
                        raise
                    self._checked.add(path)
                entry = self._open[path] = [member, 0]
            entry[1] += 1
            self._open.move_to_end(path)
            return entry

    def adopt(self, path: str, member) -> None:
        """Take over member *path* already opened (and checked) by the caller."""
        with self._lock:
            if path in self._open:
                member.close()
                return
            self._open[path] = [member, 0]
            self._checked.add(path)

    def release(self, entry) -> None:
        with self._lock:
            entry[1] -= 1
            for path in list(self._open):
                if len(self._open) <= (OPEN_MEMBERS if self._limit is None else self._limit):
                    break
                old = self._open[path]
                if old[1] == 0:
                    del self._open[path]
                    old[0].close()

    def plane_info(self, path: str, shape=None) -> tuple:
        """(dtype, read_unit) of the 2-D image in member *path*; checks its
        shape against *shape* (y, x) when given."""
        found = self._rust_info(path, None, 1, shape)
        if found is not None:
            return found
        entry = self.acquire(path)
        try:
            image = entry[0].images[0]
            if image.axes != "yx" or (shape is not None and image.shape != tuple(shape)):
                want = f"one {shape[0]} x {shape[1]} plane" if shape else "a 2-D plane"
                raise CorruptFileError(f"{path!r}: a {image.axes} {image.shape} image, "
                                       f"the file set expects {want}")
            return image.dtype, image.read_unit, image.shape
        finally:
            self.release(entry)

    def page_info(self, path: str, ifd: int, samples: int = 1) -> tuple:
        """(dtype, read_unit (y, x), shape (y, x)) of page *ifd* of member
        *path* (opened as pages); a page that is not one 2-D plane of
        *samples* samples raises."""
        found = self._rust_info(path, ifd, samples, None)
        if found is not None:
            return found
        entry = self.acquire(path)
        try:
            image, _k = _page(entry[0], ifd, path, samples)
            unit = _yx(image, image.read_unit) if image.read_unit is not None else None
            return image.dtype, unit, _yx(image, image.shape)
        finally:
            self.release(entry)

    def _rust_info(self, path, ifd, samples, shape):
        """``page_info`` / ``plane_info`` from the Rust plane set, or None (Python path)."""
        rs = self.rust()
        if rs is None:
            return None
        try:
            dtype, unit, yx = rs.info(path, None if ifd is None else int(ifd), samples,
                                      None if shape is None else tuple(shape))
        except ValueError as exc:
            if OLDER in str(exc):
                self.python()
                return None
            raise _set_error(exc) from None
        return np.dtype(dtype), (tuple(unit) if unit is not None else None), tuple(yx)

    def close(self) -> None:
        with self._lock:
            for member, _users in self._open.values():
                member.close()
            self._open.clear()
            for h, _users in self._handles.values():
                h.close()
            self._handles.clear()


#: a Rust plane set's answer when a member goes to the older route
OLDER = "[older route]"
#: a Rust plane set's companion check that fails on the UUIDs (companion.NotInItsSet)
NOT_IN_ITS_SET = "[not in its set] "


def _checks(core) -> dict:
    """A companion core's expectations per member, for the Rust plane set:
    {path: (listed UUID, companion UUID, companion path, [(IFD, rows, columns, dtype or
    None, samples)])} (``Core.check_member``)."""
    out = {}
    for path, pages in core.member_pages.items():
        out[path] = (core.member_uuid.get(path), core.uuid, core.path,
                     [(int(ifd), int(s.sizes["y"]), int(s.sizes["x"]),
                       None if s.dtype is None else str(np.dtype(s.dtype)), int(s.samples))
                      for s, _plane, ifd in pages])
    return out


def _set_error(exc: Exception) -> Exception:
    """The exception of a Rust plane set's refusal, as the Python path raises it."""
    from .backends import _rust_error
    text = str(exc)
    if NOT_IN_ITS_SET in text:
        from .backends.companion import NotInItsSet
        start = text.index(NOT_IN_ITS_SET) + len(NOT_IN_ITS_SET)
        return NotInItsSet(text[start:])
    return _rust_error.error(exc)


def _page(member, ifd: int, path: str, samples: int = 1):
    """(image, page in it) of IFD *ifd* of a member opened as pages: one plane
    (``yx``), or one of *samples* samples when above 1 (``yxs``, RGB: the
    index file says so)."""
    found = member.pages.get(int(ifd))
    if found is None:
        raise CorruptFileError(f"{path!r} has no page {ifd} (IFD)")
    image, k = found
    if samples == 1:
        if image.axes not in ("yx", "zyx"):
            raise UnsupportedFormatError(
                f"{path!r} page {ifd}: a {image.axes} image, not one plane (the file set's "
                f"index says one sample per pixel)")
    elif image.axes not in ("yxs", "zyxs") or image.shape[-1] != samples:
        raise CorruptFileError(
            f"{path!r} page {ifd}: a {image.axes} {tuple(image.shape)} image, not one plane of "
            f"{samples} samples (as the file set's index says)")
    return image, k


def _yx(image, values) -> tuple:
    """The (y, x) entries of *values* (a shape or read unit over *image*'s axes)."""
    return values[image.axes.index("y")], values[image.axes.index("x")]


def _read_page(member, ifd: int, ys, xs, path: str):
    """Rows *ys*, columns *xs* of page *ifd* of a member opened as pages."""
    image, k = _page(member, ifd, path)
    if image.axes == "yx":
        return image._read_block((ys, xs))
    plane, n = image._read_block((slice(k, k + 1), ys, xs))
    return plane[0], n


class PlaneImage(Image):
    """One field of a file set: 2-D member files stacked to t c z y x.
    *planes*: (t, c, z) position -> member path, or (member path, IFD) for
    members opened as pages (a missing plane reads as zeros).  The backend
    gives the metadata (``_read_metadata``).  A ragged whole whose parts share
    no grid is not *readable*.  *samples* above 1: pages of that many samples
    (RGB, members opened as pages), axes ``t c z y x s``; *shape* is still
    (t, c, z, y, x)."""

    def __init__(self, members: Members, position: int, planes: dict, shape, dtype,
                 name: str, read_unit, index: dict, readable: bool = True, samples: int = 1):
        s = (samples,) if samples > 1 else ()
        super().__init__(position, "tczyx" + "s" * len(s), tuple(shape) + s, dtype, name=name,
                         read_unit=None if read_unit is None
                         else (1, 1, 1) + tuple(read_unit) + s, index=index)
        self._members = members
        self._planes = planes
        self._readable = readable
        self._samples = samples
        self._closed = False
        self._set_image = None                  # its number in the Rust plane set

    def _rust_set(self):
        """The members' Rust plane set with this image added, or None (Python path)."""
        rs = self._members.rust()
        if rs is None or not self._readable:
            return None
        if self._set_image is None:
            planes = [(key,) + ((m[0], int(m[1])) if isinstance(m, tuple) else (m, None))
                      for key, m in self._planes.items()]
            self._set_image = rs.add_image(planes, int(self.shape[3]), int(self.shape[4]), str(self.dtype),
                                           self._samples, self.name)
        return rs

    def _rust_plan(self, rs, block, out):
        """The Rust plane set's plan of *block* into *out*: (rows with the set's file
        numbers, tables, out, codecs); the planes without a file filled with zeros and those
        missing segments with their member's no-data value first."""
        from .backends import tiff
        from .backends._tiff_model import codec_spec
        data, n, codecs, tables, zero, nodata = rs.plan(
            self._set_image, [(s.start, s.stop) for s in block], list(out.strides), tiff.RAW_TASK_BYTES)
        lead = out.shape[:3]
        for p in zero:
            out[np.unravel_index(p, lead)] = 0
        for p, value in nodata:
            out[np.unravel_index(p, lead)] = value
        from . import _engine
        rows = np.frombuffer(data, dtype=np.int64).reshape(n, _engine.NCOL).copy()
        if n:
            rows[:, 13] += out.__array_interface__["data"][0]
        return rows, tables, out, [codec_spec(c) for c in codecs]

    def _rust_read(self, block):
        """``_read_block`` on the Rust plane set; None when it sent the set back to the
        Python path."""
        from . import _engine
        rs = self._rust_set()
        if rs is None:
            return None
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        try:
            plan = self._rust_plan(rs, block, out)
        except ValueError as exc:
            if OLDER in str(exc):
                self._members.python()
                return None
            raise _set_error(exc) from None
        held = self._members.hold(plan[0][:, 0].tolist())
        try:
            return out, _engine.run_plans([(self, plan)], out)
        finally:
            self._members.release_files(held)

    def _engine_split(self, batch, rows, tables, out, specs) -> tuple:
        """The plan's rows into a batch of the engine's: its file numbers, codecs and
        tables as the batch numbers them."""
        if len(rows):
            numbers = self._members._engine_numbers(batch.engine, set(rows[:, 0].tolist()))
            codecs = [batch._codec(s) for s in specs]
            at = [batch._table(t) for t in tables]
            plane = int(self.shape[3]) * int(self.shape[4]) * self._samples * self.dtype.itemsize
            batch.max_segment = max(batch.max_segment, plane)
            for row in rows.tolist():
                row[0] = numbers[row[0]]
                row[3] = codecs[row[3]]
                if row[4] >= 0:
                    row[4] = at[row[4]]
                batch.rows.append(tuple(row))
                batch.owners.append(batch.owner)
        return np.empty((0, 0), np.int64), [], out, specs

    def _tasks(self, rows, tables, out, specs):
        """The plan as one task (run_plans gives a read of one uncompressed piece here)."""
        if not len(rows):
            return iter(())
        return iter([lambda: self._run_rows(rows, tables, out, specs)])

    def _run_rows(self, rows, tables, out, specs) -> int:
        from . import _engine, _memory, _pool
        eng = _engine.engine()
        rows = rows.copy()
        numbers = self._members._engine_numbers(eng, set(rows[:, 0].tolist()))
        rows[:, 0] = [numbers[k] for k in rows[:, 0].tolist()]
        with _memory.reserve(min(_memory.memory_limit(), 4 << 20), "file set rows read by the engine"):
            return eng.read(rows, specs, list(tables), out, _pool.decode_threads())

    def _read_block(self, block):
        if self._closed:
            # its members would reopen on acquire: a closed file set stays closed
            raise ValueError(f"{self.name!r} has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        if not self._readable:
            raise UnsupportedFormatError(
                f"{self.name!r} is ragged and its parts do not share a z grid: read its "
                f"parts (image.parts)")
        found = self._rust_read(block)
        if found is not None:
            return found
        (t0, t1), (c0, c1), (z0, z1) = ((s.start, s.stop) for s in block[:3])
        ys, xs = block[3], block[4]
        extra = tuple(block[5:])                # the samples, for pages of several
        out = np.empty((t1 - t0, c1 - c0, z1 - z0, ys.stop - ys.start, xs.stop - xs.start)
                       + tuple(s.stop - s.start for s in extra), dtype=self.dtype)
        if self._members._pages:
            return out, self._read_pages(out, (t0, t1), (c0, c1), (z0, z1), ys, xs, extra)
        read = 0
        for t in range(t0, t1):
            for c in range(c0, c1):
                for z in range(z0, z1):
                    member = self._planes.get((t, c, z))
                    if member is None:                  # a missing plane reads as zeros
                        out[t - t0, c - c0, z - z0] = 0
                        continue
                    path, ifd = member if isinstance(member, tuple) else (member, None)
                    entry = self._members.acquire(path)
                    try:
                        if ifd is None:
                            image = entry[0].images[0]
                            self._fits(path, image)
                            plane, n = image._read_block((ys, xs))
                        else:
                            plane, n = _read_page(entry[0], ifd, ys, xs, path)
                    finally:
                        self._members.release(entry)
                    out[t - t0, c - c0, z - z0] = plane
                    read += n
        return out, read

    def _plan_into(self, block, out, stack):
        if self._closed or not self._readable:
            return None                     # read_many reads it with _read_block
        rs = self._rust_set()
        if rs is not None:
            try:
                plan = self._rust_plan(rs, block, out)
                held = self._members.hold(plan[0][:, 0].tolist())
                stack.callback(self._members.release_files, held)
                return [(self, plan)]
            except ValueError as exc:
                if OLDER not in str(exc):
                    raise _set_error(exc) from None
                self._members.python()
        if not self._members._pages:
            return None
        entries: list = []
        stack.callback(self._release, entries)
        (t0, t1), (c0, c1), (z0, z1) = ((s.start, s.stop) for s in block[:3])
        return self._plan_pages(out, (t0, t1), (c0, c1), (z0, z1), block[3], block[4],
                                tuple(block[5:]), entries)

    def _release(self, entries) -> None:
        for entry in entries:
            self._members.release(entry)

    def _read_pages(self, out, ts, cs, zs, ys, xs, extra=()) -> int:
        """Fill *out* from members opened as pages: every plane's reads are
        planned straight into *out* first, then all of them run in one batch on
        the decode pool, as a multi-page TIFF's pages do (no copy per plane, the
        pool busy across planes). The members stay acquired until it is done."""
        from . import _engine
        entries: list = []
        try:
            return _engine.run_plans(self._plan_pages(out, ts, cs, zs, ys, xs, extra, entries),
                                     out)
        finally:
            self._release(entries)

    def _plan_pages(self, out, ts, cs, zs, ys, xs, extra, entries) -> list:
        """The plans of ``_read_pages``; each member acquired is added to
        *entries* (the caller releases them once the plans have run)."""
        plans = []
        for t in range(*ts):
            for c in range(*cs):
                for z in range(*zs):
                    dest = out[t - ts[0], c - cs[0], z - zs[0]]
                    member = self._planes.get((t, c, z))
                    if member is None:              # a missing plane reads as zeros
                        dest[...] = 0
                        continue
                    path, ifd = member
                    entry = self._members.acquire(path)
                    entries.append(entry)
                    image, k = _page(entry[0], ifd, path, self._samples)
                    self._fits(path, image, ifd)
                    if image.axes[0] != "z":
                        plan = image._plan_series((ys, xs) + extra, dest)
                    else:
                        plan = image._plan_series((slice(k, k + 1), ys, xs) + extra,
                                                  dest[None])
                    plans.append((image, plan))
        return plans

    def _fits(self, path: str, image, ifd=None) -> None:
        """Raise unless member *path* (its first image, or page *ifd*) is one
        plane of this image's size and type: the index decides what a plane
        is, a file that differs would be cropped or cast without a word.  Run
        on every read (a comparison; the member is open anyway)."""
        y, x = self.shape[3:5]
        if ifd is not None:
            fits = _yx(image, image.shape) == (y, x)
        else:
            fits = image.axes == "yx" and tuple(image.shape) == (y, x)
        if fits and image.dtype == self.dtype:
            return
        what = f"page {ifd}: " if ifd is not None else ""
        raise CorruptFileError(f"{path!r}: {what}a {image.axes} {tuple(image.shape)} "
                               f"{image.dtype} image, {self.name!r} expects one {y} x {x} "
                               f"{self.dtype} plane")

    def _member_paths(self) -> set:
        """The member files this image reads (``File._member_files``)."""
        return {m[0] if isinstance(m, tuple) else m for m in self._planes.values()}

    def _check_members(self, seen: set):
        """Tasks checking each member not in *seen* (see ``File.check_members``);
        each returns 1, or the error text of a member that does not fit."""
        for member in self._planes.values():
            path, ifd = member if isinstance(member, tuple) else (member, None)
            key = (path, ifd)
            if key in seen:
                continue
            seen.add(key)
            yield lambda path=path, ifd=ifd: self._check_one(path, ifd)

    def _check_one(self, path: str, ifd):
        rs = self._rust_set()
        if rs is not None:
            try:
                found = rs.check(self._set_image, path, None if ifd is None else int(ifd))
            except ValueError as exc:
                if OLDER not in str(exc):
                    raise _set_error(exc) from None
                self._members.python()
            else:
                return 1 if found is None else found
        entry = self._members.acquire(path)
        try:
            if ifd is None:
                self._fits(path, entry[0].images[0])
            else:
                self._fits(path, _page(entry[0], ifd, path, self._samples)[0], ifd)
        except (CorruptFileError, UnsupportedFormatError) as exc:
            return str(exc)
        finally:
            self._members.release(entry)
        return 1

    def close(self) -> None:
        self._closed = True                     # the file closes the members


def keep_fields(fields: dict, wanted, path: str, tally: dict = None) -> dict:
    """*fields*: field key -> {plane: member path, (member path, IFD), or None
    when the index lists a plane without a usable file}; *wanted*: every plane
    a field should have.  -> {field key: {plane: path or (path, IFD)}} for the
    fields with at least one file, after one MissingImagesWarning about what is
    missing (a file holding several planes counts once).  *tally*: add to it
    instead of warning, for a backend that calls this per image and warns once
    (``missing_warning``)."""
    kept, partial, empty, missing, example = {}, 0, 0, set(), None
    for key, listed in fields.items():
        files = {}
        for plane in wanted:
            p = listed.get(plane)
            file = p[0] if isinstance(p, tuple) else p
            if file and os.path.isfile(file):
                files[plane] = p
            else:
                missing.add(file or (key, plane))
                example = example or (os.path.basename(file) if file else f"{key}: no file listed")
        if not files:
            empty += 1
            continue
        partial += len(files) < len(wanted)
        kept[key] = files
    own = tally is None
    tally = {} if own else tally
    tally.setdefault("missing", set()).update(missing)
    tally["example"] = tally.get("example") or example
    for name, n in (("partial", partial), ("empty", empty), ("fields", len(fields))):
        tally[name] = tally.get(name, 0) + n
    if own:
        missing_warning(tally, path, stacklevel=5)
    if not kept:
        raise CorruptFileError(f"{path!r}: none of the fields it lists has any of its files")
    return kept


def missing_warning(tally: dict, path: str, stacklevel: int = 4) -> None:
    """The one MissingImagesWarning of ``keep_fields``' *tally*, when files are missing."""
    if not tally.get("missing"):
        return
    told = []
    if tally["partial"]:
        told.append(f"{tally['partial']} fields miss some planes, which read as zeros")
    if tally["empty"]:
        told.append(f"{tally['empty']} fields have no files and are left out")
    warnings.warn(MissingImagesWarning(
        f"{path!r}: {len(tally['missing'])} image files are missing (e.g. "
        f"{tally['example']!r}): " + "; ".join(told) + f" (of {tally['fields']} fields)"),
        stacklevel=stacklevel)


def check_times(wanted, path: str) -> None:
    """Refuse channels imaged at different timepoints (ragged t: not read yet).
    *wanted*: the (t, channel, z) planes of the plate."""
    channels = {c for _t, c, _z in wanted}
    for t in {t for t, _c, _z in wanted}:
        if {c for tt, c, _z in wanted if tt == t} != channels:
            raise UnsupportedFormatError(
                f"{path!r}: channels imaged at different timepoints are not read yet")


def z_parts(wanted) -> list:
    """The channels that share their z indices: [(z indices, [channel, ...])],
    by first channel.  *wanted*: the (t, channel, z) planes of the plate."""
    z_of: dict = {}
    for _t, c, z in wanted:
        z_of.setdefault(c, set()).add(z)
    groups: dict = {}
    for c in sorted(z_of):
        groups.setdefault(tuple(sorted(z_of[c])), []).append(c)
    return sorted(groups.items(), key=lambda g: g[1][0])


def z_step(z_at: dict, t, channel, zs) -> "float | None":
    """The z step of *channel*'s planes *zs* at timepoint *t*, from their focus
    positions *z_at* ((t, channel, z) -> z), or None for one plane."""
    if len(zs) < 2:
        return None
    a, b = z_at.get((t, channel, zs[0])), z_at.get((t, channel, zs[1]))
    return abs(b - a) if a is not None and b is not None and b != a else None


def ragged_field(make, files: dict, z_at: dict, times: list, parts: list, index: dict):
    """One field as an image, ragged when *parts* (``z_parts``) has several.

    *files*: (t, channel, z) -> member path; *z_at*: (t, channel, z) -> focus
    position (one length unit, any origin).  *make(planes, shape_tcz, channels,
    dz, index, readable)* builds an image of the backend (``PlaneImage``):
    *planes* maps (t, c, z) positions to member paths, *dz* is its z step in
    the focus positions' unit (None: one plane).  -> the whole, its
    ``_parts`` set when ragged."""
    channels = [c for _zs, members in parts for c in members]
    channels.sort()
    deepest = max(parts, key=lambda g: len(g[0]))
    t0 = times[0]
    grid_c, grid_zs = deepest[1][0], deepest[0]
    grid = [z_at.get((t0, grid_c, z)) for z in grid_zs]
    step = z_step(z_at, t0, grid_c, grid_zs)
    planes, readable = {}, True
    for zs, members in parts:
        for ch in members:              # each channel by its own focus positions
            slot = _slots(z_at, t0, ch, zs, grid, step, (zs, members) == deepest)
            if slot is None:
                readable = False
                continue
            for (t, c, z), p in files.items():
                if c == ch and z in slot:
                    planes[(times.index(t), channels.index(ch), slot[z])] = p
    whole = make(planes, (len(times), len(channels), len(grid_zs)), channels, step, index,
                 readable)
    if len(parts) > 1:
        whole._parts = []
        for k, (zs, members) in enumerate(parts):
            part = make({(times.index(t), members.index(c), zs.index(z)): p
                         for (t, c, z), p in files.items() if c in members},
                        (len(times), len(members), len(zs)), members,
                        z_step(z_at, t0, members[0], zs), {**index, "part": k}, True)
            part._whole = whole
            whole._parts.append(part)
    return whole


def _slots(z_at, t0, ch, zs, grid, step, on_grid) -> "dict | None":
    """{z index: slice of the whole} for channel *ch*'s planes *zs*, or None
    when they do not lie on the *grid* (the deepest part's focus positions)."""
    if on_grid or len(grid) == 1:
        return {z: n for n, z in enumerate(zs)}
    if None in grid or not step:
        return None
    slot = {}
    for z in zs:
        here = z_at.get((t0, ch, z))
        if here is None:
            return None
        n = min(range(len(grid)), key=lambda i: abs(grid[i] - here))
        # one plane: the nearest slice (within half a step of the grid);
        # several: they must lie on the grid
        if (abs(grid[n] - here) / step > (0.5 if len(zs) == 1 else GRID_TOLERANCE)
                or n in slot.values()):
            return None
        slot[z] = n
    return slot
