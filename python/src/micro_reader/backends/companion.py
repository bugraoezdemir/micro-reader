"""OME companion files (``*.companion.ome``): docs/COMPANION.md, CO-1.

A companion is an OME-XML file whose images keep their pixels in other files,
OME-TIFFs: each ``TiffData`` says which file (``UUID FileName``), which pages
(``IFD``, ``PlaneCount``) and from which plane on (``FirstZ`` / ``FirstC`` /
``FirstT``, counted in ``DimensionOrder``). Open the companion file.

- One micro-reader image per OME ``Image``, axes ``t c z y x``, indexed by
  ``series`` (its place among the companion's images), stacked lazily from the
  member files (the file-set layer, ``_fileset``). The members are read as
  plain pages: the companion alone says what each page is.
- Metadata: the companion's, through the OME-XML parser OME-TIFF uses. It
  wins; the members' own metadata only fills its gaps, with a
  ``CompanionWarning`` (never their bare TIFF resolution tags). The z step
  comes from ``PhysicalSizeZ``, else the planes' even ``PositionZ`` steps,
  else the members. Positions (``Plane`` PositionX / Y) are in the set's one
  ``stage`` system (plan 4.6), also for a member opened on its own.  A
  Viventis image (``Name="Position 1_Settings 1"``) without them keeps the
  acquisition's ``Settings/STAGE_PositionSettings.json`` entry as recorded in
  ``stage_position`` (``_viventis_stage``).
- Matching: a member belongs to the set when its own OME UUID is the one the
  companion lists for it, or its ``BinaryOnly`` stub points to this
  companion's UUID; it is an error when a check fails and none passes; without
  UUIDs to compare the file name decides. Every member must fit its entry
  (size, pixel type). Members are checked when first read, not all at open.
- Paths: as written, relative to the companion; an absolute path that does
  not exist falls back to the same name in the companion's folder, with a
  ``CompanionWarning``.
- Missing members: as for every file set (``_fileset.keep_fields``).
- Plates (``plates=True``, as for CZI): a companion with ``Plate`` / ``Well``
  / ``WellSample`` gives ``File.plates``, and the images in its wells are
  indexed ``plate`` / ``acquisition`` / ``well`` / ``field`` instead of
  ``series``.  A well's fields are its WellSamples (of one
  ``PlateAcquisition``) in ``Index`` order -- ``Index`` counts across the
  plate, so the field is the place in the well; the layout is the Plate's
  ``Rows`` x ``Columns``, else the smallest that holds every well it lists.
  Plates and wells are those that hold images; an image in no well keeps
  its ``series`` index.  Without ``plates=True`` a plate reads as before:
  one image per OME ``Image``.
- RGB (``SamplesPerPixel`` 3, one Channel standing for SizeC 3, as OME-TIFF
  writes it): axes ``t c z y x s``, c = SizeC / SamplesPerPixel, as an RGB
  OME-TIFF opens.
- A companion whose bytes are not in the encoding it declares (Prairie View:
  Windows ``µ`` under UTF-8) is read as cp1252, else latin-1, with a
  ``CompanionWarning``; one that is no XML either way is a ``CorruptFileError``.
- The parsed companion is cached per process (``CORE_CACHE`` companions, by
  path, modification time and size), apart from the pixel caches.

Not yet: channels of different SamplesPerPixel in one image, pixels inside
the XML (``BinData``), the members as separate images (docs/COMPANION.md,
"A"), WellSample positions as positions (the planes' PositionX / Y place the
images; an image whose planes give none keeps its WellSample's PositionX / Y
as recorded in ``stage_position``, as Harmony's stitched images need).
"""
from __future__ import annotations

import builtins
import codecs
import json
import math
import os
import re
import threading
import warnings
import xml.etree.ElementTree as ET
from collections import OrderedDict
from typing import NamedTuple
from .._types import replace

import numpy as np

from .. import _routes
from .. import _parts
from .._base import File
from .._errors import CompanionWarning, CorruptFileError, UnsupportedFormatError
from .._fileset import Members, PlaneImage, keep_fields, missing_warning
from .._metadata import Metadata, Quantity, quantity
from .._plate import Acquisition, Plate, Well, layout, row_label
from .._spatial import CoordinateSystem
from .tiff import PLAIN_PAGES
from ._tiff_metadata import (OME_DEFAULT_LENGTH, STAGE, _children, _EtImage, _local, _RustImage, ome_annotations,
                             ome_image_metadata, ome_plane_position, ome_timepoints, ome_well_samples,
                             tiff_metadata)
from . import _rules

NAME = "companion"
#: takes plates=True: a companion that describes a plate reads as one
PLATES = True
#: the index file of a set: a folder holding it opens it (docs/COMPOSITE.md)
SET_INDEX = True

#: member files kept open at once: a read region often spans a hundred planes
#: (one file each), and reopening a member costs more than keeping its handle
OPEN_MEMBERS = 128
#: parsed companions kept per process
CORE_CACHE = 8
#: how unevenly PositionZ may step (as a fraction of the step) and still give z
Z_STEP_TOLERANCE = 0.01

#: OME Pixels Type -> numpy dtype
OME_TYPES = {"int8": "i1", "int16": "i2", "int32": "i4", "uint8": "u1", "uint16": "u2",
             "uint32": "u4", "float": "f4", "double": "f8", "complex": "c8",
             "double-complex": "c16", "bit": "?"}


@_rules.rule
def may_index(name: str) -> bool:
    """``group_files``' cheap test (reads nothing): an OME companion file (``.companion.ome``)."""
    return name.lower().endswith(('.ome', '.ome.xml'))


@_rules.rule
def sniff(head: bytes, path: str) -> bool:
    name = path.lower()
    return name.endswith((".companion.ome", ".ome", ".ome.xml")) and b"<OME" in head


# -- the parsed companion ------------------------------------------------------

class _Series:
    """One OME ``Image`` of a companion: its sizes, plane order and planes."""

    def __init__(self, number: int, element, name: str, sizes: dict, order: str, dtype,
                 samples: int = 1):
        self.number, self.element, self.name = number, element, name
        #: {"t", "c", "z", "y", "x"} -> size; "c" counts planes (SizeC / samples)
        self.sizes = sizes
        #: samples per pixel (3: RGB pages)
        self.samples = samples
        #: the plane axes, fastest first (DimensionOrder without X Y), e.g. "zct"
        self.order = order
        self.dtype = dtype
        #: (t, c, z) -> (member path, IFD)
        self.planes: dict = {}
        self._meta = None
        self._plane_at = None
        self._lock = threading.Lock()

    def companion_metadata(self, core: "Core"):
        """What the companion says about this image (pixel sizes with the
        PositionZ z step, channels, the first plane's position), worked out once:
        member files opened on their own (CO-2) all share it."""
        with self._lock:
            if self._meta is None:
                element = self.element
                if isinstance(element, ET.Element):        # with its plate WellSample
                    element = _EtImage(element, _well_sample(core, element))
                meta = ome_image_metadata(element, dict(self.sizes), self.sizes["c"],
                                          {"series": self.number},
                                          lambda: self.annotations(core))
                meta = meta or Metadata.unknown(self.sizes["c"])
                if not meta.position and not meta.stage_position:
                    stage = _viventis_stage(core.path, self.element.get("Name"))
                    if stage:
                        meta = replace(meta, stage_position=stage)
                if "z" not in meta.pixel_sizes and self.sizes["z"] > 1:
                    step = _position_z_step(self)
                    if step is not None:
                        meta = replace(meta, pixel_sizes={**meta.pixel_sizes, "z": step})
                        warnings.warn(CompanionWarning(
                            f"{core.path!r} image {self.number}: no PhysicalSizeZ; the z step "
                            f"{step.value:g} {step.unit} is taken from the planes' PositionZ"),
                            stacklevel=4)
                self._meta = meta
            return self._meta

    def plane_at(self, plane: tuple):
        """The OME ``Plane`` element of (t, c, z), or None."""
        with self._lock:
            if self._plane_at is None:
                pixels = _children(self.element, "Pixels")[0]
                self._plane_at = {(int(e.get("TheT", 0)), int(e.get("TheC", 0)),
                                   int(e.get("TheZ", 0))): e
                                  for e in _children(pixels, "Plane")}
            return self._plane_at.get(tuple(plane))

    def annotations(self, core: "Core") -> dict:
        """{ID: [ModuloAlong attributes]} of the companion's XMLAnnotation elements."""
        return ome_annotations(core.root)

    def plane_elements(self) -> list:
        """The OME ``Plane`` elements of its Pixels (anything with ``get``)."""
        return _children(_children(self.element, "Pixels")[0], "Plane")

    def flat(self, t: int, c: int, z: int) -> int:
        at, i, step = {"t": t, "c": c, "z": z}, 0, 1
        for axis in self.order:
            i += at[axis] * step
            step *= self.sizes[axis]
        return i

    def place(self, i: int) -> tuple:
        at = {}
        for axis in self.order:
            at[axis] = i % self.sizes[axis]
            i //= self.sizes[axis]
        return at["t"], at["c"], at["z"]

    @property
    def n_planes(self) -> int:
        return self.sizes["t"] * self.sizes["c"] * self.sizes["z"]


class Core:
    """A companion file, parsed: its images (``series``), the UUID it lists
    for each member and the IFDs it uses of it, the path notes."""

    def __init__(self, path: str, own_planes: bool = False):
        self.path = path
        #: an OME-TIFF holding its own OME-XML: a TiffData that names no file refers to
        #: this file, as the OME-TIFF specification has it (tifffile writes them so;
        #: Workplan MR33). Off for companion files, which hold no pixels, and for every
        #: route but plates=True on such a TIFF (backends/tiff.py _ome_plate)
        self.own_planes = own_planes
        #: the OME-XML is an OME-TIFF's own (its first page), not a companion file's: the
        #: root's UUID is then that TIFF's, which holds pixels (``_tiffdata``)
        self.from_tiff = False
        try:
            self.root, self.from_tiff = _ome_root(path)
        except ET.ParseError as exc:
            raise CorruptFileError(f"{path!r}: not readable XML ({exc})") from None
        except OSError as exc:
            raise CorruptFileError(f"{path!r}: {exc}") from None
        if _local(self.root.tag) != "OME":
            raise CorruptFileError(f"{path!r}: not OME-XML (root {_local(self.root.tag)!r})")
        self.uuid = self.root.get("UUID")
        self.folder = os.path.dirname(os.path.abspath(path))
        #: member path -> the UUID the companion gives it (None: not given)
        self.member_uuid: dict = {}
        #: member path -> [(series, (t, c, z), IFD), ...] the companion reads from it
        self.member_pages: dict = {}
        #: (as written, as resolved) for absolute paths that did not exist
        self.moved: list = []
        self._files: dict = {}                    # path -> os.path.isfile, while parsing
        self.series = [self._series(n, e) for n, e in enumerate(
            e for e in self.root if _local(e.tag) == "Image")]
        if not self.series:
            raise CorruptFileError(f"{path!r}: the companion lists no images")
        #: lookups for a member file opened on its own (CO-2)
        self.by_uuid = {u: p for p, u in self.member_uuid.items() if u}
        self.by_path = {os.path.normcase(os.path.abspath(p)): p for p in self.member_pages}

    def _series(self, number: int, element) -> _Series:
        where = f"{self.path!r} image {number}"
        pixels = _children(element, "Pixels")
        if not pixels:
            raise CorruptFileError(f"{where}: no Pixels")
        p = pixels[0]
        if _children(p, "BinData"):
            raise UnsupportedFormatError(f"{where}: pixels inside the XML (BinData) are not read")
        try:
            sizes = {a: int(p.get(f"Size{a.upper()}", 1)) for a in "tczyx"}
        except ValueError:
            raise CorruptFileError(f"{where}: a Pixels size is not a whole number") from None
        if min(sizes.values()) < 1:
            raise CorruptFileError(f"{where}: a Pixels size below 1 ({sizes})")
        try:
            counts = {int(c.get("SamplesPerPixel", 1) or 1) for c in _children(p, "Channel")}
        except ValueError:
            raise CorruptFileError(f"{where}: a SamplesPerPixel is not a whole number") from None
        if len(counts) > 1:
            raise UnsupportedFormatError(f"{where}: channels of {sorted(counts)} samples per "
                                         "pixel in one image are not read")
        samples = counts.pop() if counts else 1
        if samples < 1 or sizes["c"] % samples:
            raise CorruptFileError(f"{where}: SizeC {sizes['c']} is no multiple of its "
                                   f"SamplesPerPixel {samples}")
        # OME counts each sample as a channel (SizeC 3 for one RGB Channel); the
        # planes, and FirstC, count channels of samples
        sizes["c"] //= samples
        order = (p.get("DimensionOrder") or "XYZCT").upper()
        if order[:2] != "XY" or sorted(order[2:]) != ["C", "T", "Z"]:
            raise CorruptFileError(f"{where}: DimensionOrder {order!r}")
        kind = (p.get("Type") or "").lower()
        dtype = np.dtype(OME_TYPES[kind]) if kind in OME_TYPES else None
        series = _Series(number, element, element.get("Name") or f"image{number}", sizes,
                         order[2:].lower(), dtype, samples)
        for data in _children(p, "TiffData"):
            self._tiffdata(series, data, where)
        return series

    def _tiffdata(self, series: _Series, data, where: str) -> None:
        uuid = _children(data, "UUID")
        name = uuid[0].get("FileName") if uuid else None
        if not name and self.own_planes:
            # this file's own planes: its path, and the UUID the XML gives this file
            name = os.path.basename(self.path)
            listed = ((uuid[0].text or "").strip() if uuid else "") or self.uuid
            member = os.path.normpath(os.path.abspath(self.path))
        elif not name:
            raise CorruptFileError(f"{where}: a TiffData names no file (a companion holds no "
                                   "pixels of its own)")
        else:
            listed = (uuid[0].text or "").strip() or None
            member = self._resolve(name)
            if (self.from_tiff and listed and listed == self.uuid
                    and not self._is_file(member)):
                # the OME-TIFF's own UUID under a file name that is not there: the file
                # was renamed after writing, and the UUID says the planes are its own
                # (issue #40; as Bio-Formats matches by UUID). A file of that name that is
                # there wins (CQ1's projections carry the main data's XML, UUID and all)
                member = os.path.normpath(os.path.abspath(self.path))
        try:
            first = series.flat(int(data.get("FirstT", 0)), int(data.get("FirstC", 0)),
                                 int(data.get("FirstZ", 0)))
            ifd = int(data.get("IFD", 0))
            if "PlaneCount" in data.attrib:
                count = int(data.get("PlaneCount"))
            elif "IFD" in data.attrib:
                count = 1                      # OME: one IFD when an IFD is given
            else:
                count = _page_count(member)    # OME: every IFD of the file
        except ValueError:
            raise CorruptFileError(f"{where}: a TiffData attribute is not a whole number") from None
        if first + count > series.n_planes:
            raise CorruptFileError(f"{where}: TiffData for {name!r} runs past the image's "
                                   f"{series.n_planes} planes")
        known = self.member_uuid.setdefault(member, listed)
        if listed and known and listed != known:
            raise CorruptFileError(f"{where}: {name!r} is listed with two UUIDs")
        for k in range(count):
            plane = series.place(first + k)
            if plane in series.planes:
                raise CorruptFileError(f"{where}: plane (t, c, z) {plane} is listed twice")
            series.planes[plane] = (member, ifd + k)
            self.member_pages.setdefault(member, []).append((series, plane, ifd + k))

    def plates(self) -> list:
        """The plates the companion describes, in document order: each a dict
        with its ``name``, ``rows`` / ``columns`` (the layout, ``layout``'s
        rule), ``acquisitions`` (names, one per ``PlateAcquisition``) and
        ``places`` {series number: (row, column, acquisition, field)}."""
        number = {s.element.get("ID"): s.number for s in self.series if s.element.get("ID")}
        out, placed = [], {}
        for p, plate in enumerate(e for e in self.root if _local(e.tag) == "Plate"):
            where = f"{self.path!r} plate {p}"
            runs = _children(plate, "PlateAcquisition")
            run_of = {ref.get("ID"): a for a, run in enumerate(runs)
                      for ref in _children(run, "WellSampleRef")}
            fields, wells = {}, set()
            for well in _children(plate, "Well"):
                try:
                    rc = (int(well.get("Row")), int(well.get("Column")))
                except (TypeError, ValueError):
                    raise CorruptFileError(f"{where}: a Well without a whole-number Row and "
                                           "Column") from None
                if min(rc) < 0 or rc in wells:
                    raise CorruptFileError(f"{where}: well (row, column) {rc} is "
                                           f"{'listed twice' if rc in wells else 'below 0'}")
                wells.add(rc)
                for k, ws in enumerate(_children(well, "WellSample")):
                    refs = _children(ws, "ImageRef")
                    if not refs:
                        continue                  # a field with no image
                    image = refs[0].get("ID")
                    if image not in number:
                        raise CorruptFileError(f"{where}: a WellSample refers to {image!r}, "
                                               "which the companion does not list")
                    if image in placed:
                        raise CorruptFileError(f"{where}: {image!r} is in two WellSamples")
                    if len(runs) > 1 and ws.get("ID") not in run_of:
                        raise CorruptFileError(f"{where}: WellSample {ws.get('ID')!r} is in "
                                               f"none of the plate's {len(runs)} acquisitions")
                    try:
                        order = int(ws.get("Index", k))
                    except ValueError:
                        raise CorruptFileError(f"{where}: a WellSample Index is not a whole "
                                               "number") from None
                    acquisition = run_of.get(ws.get("ID"), 0)
                    fields.setdefault((rc, acquisition), []).append((order, k, number[image]))
                    placed[image] = p
            places = {}
            for (rc, acquisition), listed in fields.items():
                for field, (_order, _k, series) in enumerate(sorted(listed)):
                    places[series] = (*rc, acquisition, field)
            size = {}
            for axis, attr in ((0, "Rows"), (1, "Columns")):
                try:
                    size[axis] = int(plate.get(attr) or 0)
                except ValueError:
                    raise CorruptFileError(f"{where}: Plate {attr} is not a whole number") from None
                size[axis] = size[axis] or max([rc[axis] + 1 for rc in wells] + [1])
            out.append({"name": plate.get("Name") or "", "rows": size[0], "columns": size[1],
                        "wells": wells,
                        "acquisitions": [run.get("Name") or "" for run in runs],
                        "places": places})
        return out

    def _is_file(self, path: str) -> bool:
        """``os.path.isfile``, asked once per path (a plate's XML names one file
        thousands of times)."""
        if path not in self._files:
            self._files[path] = os.path.isfile(path)
        return self._files[path]

    def _resolve(self, name: str) -> str:
        """A member path: as written, relative to the companion; an absolute
        path that does not exist falls back to its name in this folder."""
        path = name if os.path.isabs(name) else os.path.join(self.folder, name)
        path = os.path.normpath(path)
        if os.path.isabs(name) and not os.path.isfile(path):
            here = os.path.join(self.folder, os.path.basename(name.replace("\\", "/")))
            self.moved.append((name, here))
            return here
        return path

    def check_member(self, path: str, member) -> None:
        """Raise when member file *path* (opened as pages) is not part of this
        set, or has pages of another size or type.

        It belongs when any check passes (Bugra, 2026-10-14 and 2026-12-11):
        its own UUID is the one the companion lists for it, its ``BinaryOnly``
        stub points to this companion's UUID, or its own UUID is this
        companion's own. Viventis writes a member UUID that differs from the
        companion's entry, with a stub that points to the companion; Yokogawa
        CQ1 writes its MIP and Sum projections' TIFFs with the companion's XML
        inside (its UUID) while listing another UUID for them. It is refused
        only when a check fails and none passes; without the UUIDs to compare,
        its file name decides."""
        listed = self.member_uuid.get(path)
        own, points_to = _own_uuids(member)
        checks = [None if not (a and b) else a == b
                  for a, b in ((own, listed), (points_to, self.uuid))]
        # the third check only ever passes: a member is not refused for having a
        # UUID of its own
        if own and self.uuid and own == self.uuid:
            checks.append(True)
        if False in checks and True not in checks:
            told = []
            if checks[0] is False:
                told.append(f"its UUID is {own}, the companion lists {listed}")
            if checks[1] is False:
                told.append(f"it points to the companion {points_to}, this one is {self.uuid}")
            raise NotInItsSet(f"{path!r} is not part of the set {self.path!r} "
                                   f"describes: {'; '.join(told)}")
        from .._fileset import _page, _yx
        for series, _plane, ifd in self.member_pages.get(path, ()):
            image, _k = _page(member, ifd, path, series.samples)
            want = (series.sizes["y"], series.sizes["x"])
            got = _yx(image, image.shape)
            if got != want or (series.dtype is not None and image.dtype != series.dtype):
                raise CorruptFileError(
                    f"{path!r} page {ifd}: {got[0]} x {got[1]} "
                    f"{image.dtype}, the companion {self.path!r} expects {want[0]} x {want[1]} "
                    f"{series.dtype}")


#: the first bytes of a TIFF / BigTIFF, either byte order
TIFF_MAGIC = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
#: encodings tried in turn when a companion's bytes are not in the encoding
#: its XML declaration says: cp1252 first (what Windows software writes, and
#: what tifffile falls back to for a TIFF description), latin-1 for the few
#: bytes cp1252 leaves undefined
FALLBACK_ENCODINGS = ("cp1252", "latin-1")


def _ome_root(path: str):
    """(The OME-XML root of *path*, whether it came from a TIFF): a companion file's
    own XML, or -- when a ``BinaryOnly`` stub's ``MetadataFile`` is an OME-TIFF
    holding the full XML -- the XML of that TIFF's first page."""
    with builtins.open(path, "rb") as fh:
        magic = fh.read(4)
    if magic not in TIFF_MAGIC:
        return _xml_file_root(path), False
    import tifffile
    try:
        with tifffile.TiffFile(path, **PLAIN_PAGES) as tif:
            text = tif.pages.first.description or ""
    except tifffile.TiffFileError as exc:
        raise CorruptFileError(f"{path!r}: {exc}") from None
    if "<OME" not in text:
        raise CorruptFileError(f"{path!r}: a TIFF without OME-XML in its first page")
    return ET.fromstring(text), True


def _xml_file_root(path: str):
    """The root element of the XML file *path*.

    A file whose bytes are not in the encoding its declaration says (Prairie
    View writes ``µ`` as the one Windows byte 0xB5 into every unit attribute,
    under ``encoding="UTF-8"``) is decoded as cp1252, else latin-1
    (``FALLBACK_ENCODINGS``), with a ``CompanionWarning`` naming the file and
    the encoding used.  A file that is no XML in any of them raises the
    ``ET.ParseError`` of its declared encoding, as before."""
    try:
        return ET.parse(path).getroot()
    except ET.ParseError as exc:
        error = exc
    with builtins.open(path, "rb") as fh:
        raw = fh.read()
    if raw.startswith(codecs.BOM_UTF8):           # a BOM is no character of the text
        raw = raw[len(codecs.BOM_UTF8):]
    declared = _declared_encoding(raw)
    try:
        raw.decode(declared)
    except (UnicodeDecodeError, LookupError) as bad:
        where = f"byte {bad.start}" if isinstance(bad, UnicodeDecodeError) else "unknown"
    else:
        raise error                               # the bytes are fine: it is no XML
    for encoding in FALLBACK_ENCODINGS:
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        # the declaration is dropped: it names the encoding the bytes are not in
        text = re.sub(r"^\s*<\?xml[^>]*\?>", "", text)
        root = ET.fromstring(text)                # ParseError: no XML in this encoding either
        warnings.warn(CompanionWarning(
            f"{path!r}: its XML declares {declared!r} but its bytes are not ({where}); read "
            f"as {encoding!r}"), stacklevel=5)
        return root
    raise error


def _declared_encoding(raw: bytes) -> str:
    """The encoding an XML declaration at the start of *raw* names, else
    "utf-8" (the XML default)."""
    found = re.match(rb'\s*<\?xml[^>]*?encoding\s*=\s*["\']([A-Za-z0-9._-]+)["\']', raw)
    return found.group(1).decode("ascii").lower() if found else "utf-8"


def _page_count(path: str) -> int:
    """Pages of a member file (an OME TiffData without IFD or PlaneCount covers
    them all); 1 when the file is missing (it reads as zeros anyway)."""
    if not os.path.isfile(path):
        return 1
    import tifffile
    with tifffile.TiffFile(path, **PLAIN_PAGES) as tif:
        return len(tif.pages)


def _own_uuids(member) -> tuple:
    """(the UUID of a member's own OME-XML, the companion UUID its
    ``BinaryOnly`` stub points to), each None when absent; from its first
    page's description."""
    try:
        text = member._tif.pages.first.description or ""
    except Exception:                                    # noqa: BLE001 - no description
        return None, None
    if "<OME" not in text:
        return None, None
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return None, None
    stub = next((e for e in root if _local(e.tag) == "BinaryOnly"), None)
    return root.get("UUID"), (stub.get("UUID") if stub is not None else None)


def _core_class():
    """``Core``, or the Rust route's ``RustCore`` with ``MICRO_READER_COMPANION=rust``
    (the default since the speed session, decision MR-16)."""
    if _routes.rust("COMPANION"):
        from . import _companion_rust
        if _companion_rust.available():
            return _companion_rust.RustCore
    return Core


_cores: "OrderedDict[tuple, Core]" = OrderedDict()
_cores_lock = threading.Lock()


def load(path: str, own_planes: bool = False) -> Core:
    """The parsed companion at *path*, parsed once per process while it does not
    change (by path, modification time and size); the CORE_CACHE most recently
    used are kept. *own_planes*: see ``Core``."""
    path = os.path.abspath(path)
    try:
        stat = os.stat(path)
    except OSError as exc:
        raise CorruptFileError(f"{path!r}: {exc}") from None
    key = (os.path.normcase(path), stat.st_mtime_ns, stat.st_size, own_planes,
           _routes.route("COMPANION"))
    with _cores_lock:
        core = _cores.get(key)
        if core is not None:
            _cores.move_to_end(key)
            return core
    core = _core_class()(path, own_planes)
    with _cores_lock:
        _cores[key] = core
        while len(_cores) > CORE_CACHE:
            _cores.popitem(last=False)
    return core


#: (member, axes) -> what its own metadata gives: asked for per image, and the images of
#: a plate in one OME-TIFF share one member, whose whole OME-XML each answer parses
#: (0.65 s per image on a 2304-image plate)
_MEMBER_SIZES: dict = {}


from .._errors import NotInItsSet  # noqa: E402,F401 - the class lives in _errors (the Rust route raises it too)


# -- the Rust route (Workplan MR56 stage 4) --------------------------------------

def _rust_companion():
    """``micro_reader_core.CompanionFiles`` on the TIFF Rust route with the engine on (the
    companion's images, metadata and member views made in Rust); None otherwise."""
    if not _routes.rust("TIFF"):
        return None
    from .. import _engine
    from . import _tiff_rust
    if _engine.engine() is None or not _tiff_rust.available():
        return None
    return getattr(_tiff_rust._core, "CompanionFiles", None)


class _OlderRoute(Exception):
    """A member the read engine does not decode yet: the Python path reads the set."""


#: companions whose encoding fallback was told (by path, time and size): parsed again per
#: open on the Rust route, told once, as the Python route tells it when it parses
_TOLD: set = set()


def _rust_fallback(cf, source: str, stacklevel: int = 5) -> None:
    """The CompanionWarning of a companion read in another encoding than it declares,
    once per file (as it is changed)."""
    if cf.fallback is None:
        return
    try:
        st = os.stat(source)
        key = (os.path.normcase(os.path.abspath(source)), st.st_mtime_ns, st.st_size)
    except OSError:
        key = (source,)
    if key in _TOLD:
        return
    _TOLD.add(key)
    declared, where, used = cf.fallback
    warnings.warn(CompanionWarning(
        f"{source!r}: its XML declares {declared!r} but its bytes are not ({where}); read "
        f"as {used!r}"), stacklevel=stacklevel)


def _turbo() -> bool:
    from .. import _codecs
    return bool(_codecs.has_libjpeg_turbo())


def _rust_call(call, *args, **kwargs):
    """*call* on the Rust companion, its refusals as the Python path raises them."""
    from .._fileset import OLDER, _set_error
    try:
        return call(*args, **kwargs)
    except ValueError as exc:
        if OLDER in str(exc):
            raise _OlderRoute() from None
        raise _set_error(exc) from None


def _rust_warn(found, stacklevel: int = 4) -> None:
    from .._errors import MissingImagesWarning, PlateLayoutWarning
    kinds = {"missing": MissingImagesWarning, "layout": PlateLayoutWarning, "companion": CompanionWarning}
    for kind, text in found:
        warnings.warn(kinds.get(kind, UserWarning)(text), stacklevel=stacklevel)


def _rust_metadata(found):
    """The Rust companion's metadata (a dict) as micro-reader's, its warnings given."""
    from .._metadata import Channel, Quantity
    _rust_warn(found["warnings"], stacklevel=5)

    def q(pair):
        return None if pair is None else Quantity(pair[0], pair[1])
    return Metadata(
        pixel_sizes={a: Quantity(v, u) for a, v, u in found["pixel_sizes"]},
        position={a: Quantity(v, u) for a, v, u in found["position"]},
        coordinate_system=STAGE if found["system"] else None,
        channels=tuple(Channel(name=n, color=c, emission_wavelength=q(em), excitation_wavelength=q(ex))
                       for n, c, em, ex in found["channels"]),
        index_values={n: Quantity(v, u) for n, v, u in found["index_values"]},
        stage_position={a: Quantity(v, u) for a, v, u in found["stage_position"]})


class _RustCompanionImage(PlaneImage):
    """One image of the Rust companion: its planes read through the companion's plane
    set, its metadata from the companion (a member's block: from *start*)."""

    def __init__(self, *args, companion, number: int, start=(0, 0, 0), member: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self._companion, self._number, self._start, self._member = companion, number, tuple(start), member

    def _read_metadata(self):
        planes = None if self._member else [(p, int(ifd)) for p, ifd in self._planes.values()]
        found = _rust_call(self._companion.metadata, self._number, self._start,
                           int(self.shape[1]) if self._member else None, planes)
        return _rust_metadata(found)

    def _read_plane_positions(self):
        """Each timepoint's position, from the companion's planes (the crate's)."""
        from .._metadata import per_timepoint
        found = _rust_call(self._companion.metadata, self._number, self._start,
                           int(self.shape[1]) if self._member else None, None)
        nt = int(self.shape[0])
        timepoints = [{a: Quantity(v, u) for a, v, u in p} for p in found.get("timepoints", ())]
        return per_timepoint(self.metadata, (timepoints + [{} for _ in range(nt)])[:nt])


def _rust_images(cf, found, members, member: bool = False) -> list:
    images = []
    for e in found["images"]:
        planes = {tuple(k): (p, ifd) for k, p, ifd in e["planes"]}
        image = _RustCompanionImage(members, len(images), planes, tuple(e["shape"]), np.dtype(e["dtype"]), e["name"],
                                    None if e["unit"] is None else tuple(e["unit"]), dict(e["index"]),
                                    companion=cf, number=e["series"], start=e["start"], member=member,
                                    samples=e["samples"])
        if not member:
            image._own_name = e["own_name"]
        images.append(image.as_axes(squeeze=e["drop"]) if member and e["drop"] else image)
    return images


def _rust_plates(found) -> list:
    return [Plate(name=p["name"], row_names=tuple(p["row_names"]), column_names=tuple(p["column_names"]),
                  wells=tuple(Well(r, c, label) for r, c, label in p["wells"]),
                  acquisitions=tuple(Acquisition(k, name) for k, name in p["acquisitions"]))
            for p in found["plates"]]


def _rust_member_file(path: str, tif, cf, key: str, where: str):
    """``_member_file`` on the Rust companion *cf*; closes *tif* (the members open in Rust)."""
    found = _rust_call(cf.member_file, path, key, where)
    tif.close()
    _rust_warn(found["warnings"])
    members = Members(limit=4, pages=True, rust_set=cf.plane_set())
    return _MemberFile(path, _rust_images(cf, found, members, member=True), members, where)


# -- the images ----------------------------------------------------------------

class _CompanionImage(PlaneImage):
    """One OME ``Image`` of a companion, stacked from its member files."""

    def __init__(self, *args, core: Core, series: _Series, **kwargs):
        super().__init__(*args, **kwargs)
        self._core, self._series_info = core, series

    def _read_metadata(self):
        return _series_metadata(self._core, self._series_info, self.index,
                                members=self._members_sizes)

    def _read_plane_positions(self):
        return _series_plane_positions(self._core, self._series_info, self.metadata,
                                       getattr(self, "_start", (0, 0, 0)), int(self.shape[0]))

    def _members_sizes(self, axes: list) -> tuple:
        """({axis: size} the first readable member's own metadata gives for
        *axes*, that member's path); never the bare resolution tags."""
        from . import tiff
        for path, _ifd in sorted(self._planes.values(), key=lambda p: p[1]):
            if not os.path.isfile(path):
                continue
            key = (path, tuple(axes))
            if key in _MEMBER_SIZES:
                return _MEMBER_SIZES[key]
            try:
                member = tiff.open(path, "separate", "base", companion=False)
            except Exception:                            # noqa: BLE001 - e.g. multi-file OME
                continue
            try:
                image = member.images[0]
                n = image.shape[image.axes.index("c")] if "c" in image.axes else 1
                read = getattr(image, "_model_metadata", None)      # the Rust TIFF model's image
                own = (read(resolution_tags=False) if read is not None
                       else tiff_metadata(image, n, {}, resolution_tags=False))
            finally:
                member.close()
            found = ({} if own is None else
                     {a: own.pixel_sizes[a] for a in axes if a in own.pixel_sizes}), path
            if len(_MEMBER_SIZES) > 4096:
                _MEMBER_SIZES.clear()
            _MEMBER_SIZES[key] = found
            return found
        return {}, None


def _series_plane_positions(core: Core, s: _Series, metadata, start, nt: int):
    """Each timepoint's position of series *s* as an image beginning at *start* (t, c,
    z) with *nt* timepoints (issue #40, point 6), in *metadata*'s coordinates: from each
    timepoint's first plane, or, for a block beginning elsewhere, its plane at the
    block's first channel and z; None when no timepoint lies elsewhere.  The companion's
    own (the members fill sizes, never positions); Rust: ``companion_files``."""
    from .._metadata import per_timepoint
    if nt < 2:
        return None
    element = s.element
    im = element if isinstance(element, (_EtImage, _RustImage)) else _EtImage(element)
    sizes = s.companion_metadata(core).pixel_sizes
    found = ome_timepoints(im, sizes, dict(s.sizes))
    start = tuple(start)
    if found and start != (0, 0, 0):
        found = [{} for _ in range(max(s.sizes["t"] - start[0], 0))]
        for plane in s.plane_elements():
            t, c, z = (int(plane.get(k, 0)) for k in ("TheT", "TheC", "TheZ"))
            if (c, z) == start[1:] and 0 <= t - start[0] < len(found) and not found[t - start[0]]:
                found[t - start[0]] = ome_plane_position(plane, sizes, s.sizes)
    found = (found + [{} for _ in range(nt)])[:nt]
    return per_timepoint(metadata, found)


def _series_metadata(core: Core, s: _Series, index: dict, *, members=None, start=(0, 0, 0),
                     n_channels=None):
    """The metadata of series *s* as an image beginning at *start* (t, c, z)
    with *n_channels* channels (default: the whole series): the companion's
    (worked out once per series, ``_Series.companion_metadata``), the position
    of its own first plane, and (CO-1) the members' own metadata for what is
    still missing (*members(axes)* -> ({axis: size}, member path)), with a
    CompanionWarning."""
    meta = s.companion_metadata(core)
    n = s.sizes["c"] if n_channels is None else n_channels
    changes = {"channels": meta.channels[start[1]:start[1] + n]}
    if tuple(start) != (0, 0, 0):
        plane = s.plane_at(start)
        if plane is not None:
            position = ome_plane_position(plane, meta.pixel_sizes, s.sizes)
            changes.update(position=position, coordinate_system=STAGE if position else None)
    sizes = dict(meta.pixel_sizes)
    step = _delta_t_step(s) if "t" not in sizes and s.sizes["t"] > 1 else None
    if step is not None:
        sizes["t"] = step
        changes["pixel_sizes"] = sizes
    missing = [a for a in "xyzt" if a not in sizes and (a in "xy" or s.sizes[a] > 1)]
    if missing and members is not None:
        found, source = members(missing)
        sizes.update(found)
        if found:
            changes["pixel_sizes"] = sizes
            warnings.warn(CompanionWarning(
                f"{core.path!r} image {s.number}: the companion gives no "
                f"{', '.join(sorted(found))} size; taken from the member file "
                f"{os.path.basename(source)!r}"), stacklevel=3)
    return replace(meta, **changes)


def _well_sample(core, element):
    """The position attributes of the plate WellSample naming the OME Image *element*
    of *core*'s XML (``ome_well_samples``, worked out once per companion), or None."""
    found = getattr(core, "_well_samples", None)
    if found is None:
        found = core._well_samples = ome_well_samples(core.root)
    return found.get(element.get("ID"))


#: where Viventis keeps the stage positions of an acquisition, next to its position folders
VIVENTIS_STAGE = os.path.join("Settings", "STAGE_PositionSettings.json")


def _viventis_stage(path: str, image_name) -> dict:
    """The stage position Viventis records for the image named *image_name* of the
    companion at *path*, as recorded (micrometres; which point of the field it is, is not
    stated).  Viventis names the image ``<Name>_Settings <k>`` (``Position 1_Settings 1``)
    in the companion's OME-XML, and the acquisition's ``Settings/STAGE_PositionSettings.json``
    lists ``{"Name", "PositionX", "PositionY", "PositionZ"}`` per position (micro-reader
    issue #40, point 9).  The name comes from the OME-XML, not from the folder, so a renamed
    folder keeps its position; the folder only locates the Settings file (its parent's, else
    its own).  {} without such a name, the file or an entry of that name (Rust:
    ``companion_files::viventis_stage``)."""
    head, found, _ = (image_name or "").partition("_Settings")
    if not found or not head.strip():
        return {}
    folder = os.path.dirname(os.path.abspath(path))
    for where in (os.path.dirname(folder), folder):         # the first file that reads
        try:
            with builtins.open(os.path.join(where, VIVENTIS_STAGE), encoding="utf-8") as fh:
                text = fh.read()
            break
        except (OSError, UnicodeDecodeError):
            continue
    else:
        return {}
    try:
        entries = json.loads(text)
    except ValueError:
        return {}
    entry = next((e for e in entries if isinstance(e, dict) and isinstance(e.get("Name"), str)
                  and e["Name"].strip() == head.strip()), None) if isinstance(entries, list) else None
    if entry is None:
        return {}
    stage = {}
    for axis in "xyz":
        v = entry.get(f"Position{axis.upper()}")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            q = quantity(v, "micrometer", positive=False)
            if q is not None:
                stage[axis] = q
    return stage


def _delta_t_step(s: _Series):
    """The mean time step from the first and last time point's ``Plane@DeltaT``; None
    without them.  OME-XML records times per plane where ``TimeIncrement`` is absent."""
    n = s.sizes["t"]
    first, last = s.plane_at((0, 0, 0)), s.plane_at((n - 1, 0, 0))
    if first is None or last is None:
        return None
    try:
        span = float(last.get("DeltaT")) - float(first.get("DeltaT"))
    except (TypeError, ValueError):
        return None
    return quantity(span / (n - 1), first.get("DeltaTUnit") or "s")


def _position_z_step(s: _Series):
    """The z step from the planes' PositionZ at the first t and c, when they
    step evenly; None otherwise."""
    at = {}
    unit = None
    for plane in s.plane_elements():
        if int(plane.get("TheT", 0)) or int(plane.get("TheC", 0)):
            continue
        try:
            at[int(plane.get("TheZ", 0))] = float(plane.get("PositionZ"))
        except (TypeError, ValueError):
            continue
        unit = plane.get("PositionZUnit") or OME_DEFAULT_LENGTH
    if len(at) != s.sizes["z"] or len(at) < 2:
        return None
    zs = [at[k] for k in sorted(at)]
    steps = [b - a for a, b in zip(zs, zs[1:])]
    step = steps[0]
    if not step or not math.isfinite(step) or any(
            abs(d - step) > Z_STEP_TOLERANCE * abs(step) for d in steps):
        return None
    return quantity(abs(step), unit)


class _CompanionFile(File):
    backend = NAME
    format = "ome-companion"

    def _declare_coordinate_systems(self):
        return (CoordinateSystem(STAGE),)        # every Plane position (plan 4.6)

    def __init__(self, path: str, plates: bool = False, *, companion: str = None,
                 plan: list = None, own_planes: bool = False):
        """*path* (``File.path``) reads the companion file *companion* (default:
        *path*); *plan*: the plates as ``Core.plates`` gives them, from a backend
        that knows them from elsewhere (ScanR: backends/scanr.py); *own_planes*: an
        OME-TIFF whose TiffData without a file name are its own planes (``Core``)."""
        cls = _rust_companion()
        if cls is not None:
            try:
                self._rust_init(cls, path, plates, companion, plan, own_planes)
                return
            except _OlderRoute:
                pass                            # a member the engine does not decode yet
        core = load(companion or path, own_planes)
        if core.moved:
            written, used = core.moved[0]
            warnings.warn(CompanionWarning(
                f"{path!r}: {len(core.moved)} member paths are absolute and do not exist; read "
                f"from the companion's folder instead (e.g. {written!r} -> {used!r})"),
                stacklevel=3)
        self._members = Members(limit=OPEN_MEMBERS, pages=True, check=core.check_member, expect=core)
        images = []
        try:
            held, tally = [], {}                # (series, its planes) with files
            for s in core.series:
                wanted = [s.place(i) for i in range(s.n_planes)]
                try:
                    kept = keep_fields({s.number: s.planes}, wanted, path, tally)
                except CorruptFileError:
                    continue                    # none of its files: left out (warned)
                held.append((s, kept[s.number]))
            missing_warning(tally, path)        # one warning for all images
            if not held:
                above = _parts.only_file(os.path.dirname(os.path.dirname(os.path.abspath(path))),
                                         ".companion.ome")
                raise CorruptFileError(f"{path!r}: none of its images has any of its files"
                                       + (f"; {above!r} above it may be the set's companion"
                                          if above else ""))
            index, found = (_plate_index(core, [s for s, _ in held], plan) if plates
                            else ({}, []))
            held.sort(key=lambda h: (h[0].number not in index,
                                     tuple(index.get(h[0].number, {}).values()), h[0].number))
            for s, planes in held:
                member, ifd = next(iter(planes.values()))
                dtype, unit, shape_yx = self._members.page_info(member, ifd, s.samples)
                shape = (s.sizes["t"], s.sizes["c"], s.sizes["z"]) + tuple(shape_yx)
                images.append(_CompanionImage(
                    self._members, len(images), planes, shape, dtype, s.name, unit,
                    index.get(s.number, {"series": s.number}), core=core, series=s,
                    samples=s.samples))
                #: the OME Image's Name (_naming); a plate's fields build theirs
                images[-1]._own_name = (s.element.get("Name") or "").strip() or None
        except BaseException:
            self._members.close()
            raise
        super().__init__(path, images, plates=found)

    def _rust_init(self, cls, path, plates, companion, plan, own_planes) -> None:
        source = os.path.abspath(companion or path)
        cf = _rust_call(cls, source, own_planes, OPEN_MEMBERS, True, _turbo())
        _rust_fallback(cf, source)
        found = _rust_call(cf.file, path, plates, plan)
        _rust_warn(found["warnings"])
        self._members = Members(limit=OPEN_MEMBERS, pages=True, rust_set=cf.plane_set())
        File.__init__(self, path, _rust_images(cf, found, self._members), plates=_rust_plates(found))

    def close(self) -> None:
        super().close()
        self._members.close()


class OwnPlate(NamedTuple):
    """The plate of an OME-TIFF whose every plane is its own (``own_plate``), to put
    on the images the TIFF backend makes of it."""
    #: {series number: its plate index}
    index: dict
    plates: list
    #: {series number: (t, c, z, y, x)} of every series with planes
    shapes: dict


def own_plate(path: str):
    """``plates=True`` on an OME-TIFF whose own OME-XML has a ``Plate`` and lists only
    planes of the file itself (Harmony's stitched images, tifffile's one-file plates):
    the plate as an ``OwnPlate``, for the TIFF backend's own images of the file, which
    keep the resolution levels it stores (issue #40: read as a companion, the plate had
    one level, and Harmony stores three). None when a plane is in another file (CQ1's
    master: read as a companion) or no image is in a plate. One parse, shared with the
    companion route."""
    own = os.path.normcase(os.path.normpath(os.path.abspath(path)))
    cls = _rust_companion()
    if cls is not None:
        try:
            cf = cls(os.path.abspath(path), True, 4, False, _turbo())
        except ValueError:
            return None                     # XML the companion route cannot read
        if not cf.has_places() or any(os.path.normcase(os.path.normpath(m)) != own
                                      for m in cf.members):
            return None
        found = _rust_call(cf.file, path, True, None)
        _rust_warn(found["warnings"])
        return OwnPlate({e["series"]: dict(e["index"]) for e in found["images"]
                         if "well" in dict(e["index"])},
                        _rust_plates(found),
                        {e["series"]: tuple(e["shape"]) for e in found["images"]})
    try:
        core = load(path, own_planes=True)
    except (CorruptFileError, UnsupportedFormatError):
        return None
    if any(os.path.normcase(m) != own for m in core.member_pages):
        return None
    held = [s for s in core.series if s.planes]
    index, plates = _plate_index(core, held)
    if not index:
        return None
    return OwnPlate(index, plates, {s.number: (s.sizes["t"], s.sizes["c"], s.sizes["z"],
                                               s.sizes["y"], s.sizes["x"]) for s in held})


def _plate_index(core: Core, held, plan: list = None) -> tuple:
    """({series number: its plate index}, [Plate]) of the series *held* (those
    with files): plates, wells and acquisitions are those that hold one,
    numbered anew in order (wells by row, then column; acquisitions in the
    companion's order -- CQ1 lists one per planned well, most without files);
    fields keep the companion's numbers.  *plan*: the plates (``Core.plates``' form) when
    they come from elsewhere than the companion."""
    plates = core.plates() if plan is None else plan
    numbers = {s.number for s in held}
    index, found = {}, []
    for plate in plates:
        mine = {n: at for n, at in plate["places"].items() if n in numbers}
        if not mine:
            continue
        wells = sorted({at[:2] for at in mine.values()})
        well = {rc: w for w, rc in enumerate(wells)}
        runs = sorted({at[2] for at in mine.values()})
        run = {a: k for k, a in enumerate(runs)}
        p = len(found)
        for n, (r, c, acquisition, field) in mine.items():
            index[n] = {"plate": p, "acquisition": run[acquisition], "well": well[(r, c)],
                        "field": field}
        row_names, column_names = layout(plate["rows"], plate["columns"], plate["wells"],
                                         f"{core.path} plate {plate['name'] or p}")
        found.append(Plate(name=plate["name"], row_names=row_names, column_names=column_names,
                           wells=tuple(Well(r, c, f"{row_label(r)}{c + 1}") for r, c in wells),
                           acquisitions=tuple(Acquisition(run[a], plate["acquisitions"][a])
                                              for a in runs if a < len(plate["acquisitions"]))))
    return index, found


# -- CO-2: one member file, its metadata from its companion ----------------------

class _MemberImage(_CompanionImage):
    """The planes one member file holds, as a block of its companion image
    beginning at *start* (t, c, z)."""

    def __init__(self, *args, start: tuple, **kwargs):
        super().__init__(*args, **kwargs)
        self._start = start

    def _read_metadata(self):
        # the file opened wins; a BinaryOnly file has no metadata of its own, so
        # all of it comes from the companion (never from other members)
        return _series_metadata(self._core, self._series_info, self.index, start=self._start,
                                n_channels=self.shape[1])


class _MemberFile(File):
    """A member file opened on its own, its metadata from its companion."""
    backend = "tiff"
    format = "ome-tiff"

    def __init__(self, path: str, images, members: Members, companion: str):
        super().__init__(path, images)
        self._members = members
        #: the companion file the metadata came from
        self.companion = companion

    def _declare_coordinate_systems(self):
        return (CoordinateSystem(STAGE),)        # its companion's positions (plan 4.6)

    def close(self) -> None:
        super().close()
        self._members.close()


def _stub(tif):
    """(own UUID, companion as written, the companion UUID it points to) of a
    TIFF whose OME-XML is a ``BinaryOnly`` stub; None otherwise."""
    text = tif.ome_metadata or ""
    if "BinaryOnly" not in text:
        return None
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return None
    stub = next((e for e in root if _local(e.tag) == "BinaryOnly"), None)
    if stub is None or not stub.get("MetadataFile"):
        return None
    return root.get("UUID"), stub.get("MetadataFile"), stub.get("UUID")


def _has_channel_info(channel) -> bool:
    return any(v is not None for v in (channel.name, channel.color, channel.emission_wavelength,
                                       channel.excitation_wavelength))


class _NotFollowed(Exception):
    """A ``BinaryOnly`` stub's metadata file that cannot be used: *why*, and
    the file as the stub writes it (*written*)."""

    def __init__(self, why: str, written: str):
        super().__init__(why)
        self.why, self.written = why, written


def _follow(path: str, tif):
    """The metadata file TIFF *path*'s ``BinaryOnly`` stub points to, checked:
    (where, parsed core, the file's key in it); None when the file is not a
    stub.  ``_NotFollowed`` when the metadata file is missing, unreadable, does
    not list the file, describes another set or another size / type.

    - The stub's ``MetadataFile`` is followed as written, relative to the file;
      an absolute path that does not exist falls back to its name in the
      file's folder (with a CompanionWarning).
    - The file is found in the metadata file by its UUID, else by its path; it
      is recognised when either check passes (its UUID is the entry's, or its
      stub points to this metadata file's UUID), and its pages must fit their
      entries (size, type, one sample)."""
    found = _stub(tif)
    if found is None:
        return None
    own, written, points_to = found
    folder = os.path.dirname(os.path.abspath(path))
    where = os.path.normpath(written if os.path.isabs(written) else os.path.join(folder, written))
    if os.path.isabs(written) and not os.path.isfile(where):
        here = os.path.join(folder, os.path.basename(written.replace("\\", "/")))
        if os.path.isfile(here):
            warnings.warn(CompanionWarning(
                f"{path!r}: its companion {written!r} does not exist; {here!r} is used"),
                stacklevel=4)
            where = here
    if not os.path.isfile(where):
        raise _NotFollowed(f"is not there ({where!r})", written)
    try:
        core = load(where)
    except (CorruptFileError, UnsupportedFormatError) as exc:
        raise _NotFollowed(f"cannot be read ({exc})", written) from None
    key = core.by_uuid.get(own) if own else None
    if key is None:
        key = core.by_path.get(os.path.normcase(os.path.abspath(path)))
    if key is None:
        raise _NotFollowed("does not list it", written)
    listed = core.member_uuid.get(key)
    checks = [None if not (a and b) else a == b for a, b in ((own, listed), (points_to, core.uuid))]
    if False in checks and True not in checks:
        raise _NotFollowed("describes another set (its UUIDs do not match)", written)
    misfit = _misfit(tif, core, key)
    if misfit:
        raise _NotFollowed(misfit, written)
    return where, core, key


def _rust_follow(path: str, tif):
    """``_follow`` on the Rust route: None (not a stub), (False, why, written) or (True,
    where, CompanionFiles, key); False when the Python path follows it."""
    if _rust_companion() is None or type(tif).__name__ != "RustTiffFile":
        return False
    found = tif._model.follow(4, _turbo())
    if found is None:
        return None
    _rust_warn(found[-1], stacklevel=5)
    if found[0]:
        _rust_fallback(found[2], found[1], stacklevel=6)
    return found[:-1]


def metadata_file_of(path: str, tif):
    """``open(..., multifile=True)`` (the default) on a member of a set: the
    metadata file its ``BinaryOnly`` stub points to, checked as ``_follow``
    does -- the set opens as if that file were opened (docs/COMPANION.md,
    "multifile chooses between CO-1 and CO-2").  None when the file is not a
    stub.  A metadata file that cannot be followed is an error: the set cannot
    be opened, and ``multifile=False`` opens the file alone."""
    rust = _rust_follow(path, tif)
    if rust is not False:
        if rust is None:
            return None
        if not rust[0]:
            why, written = rust[1], rust[2]
            error = UnsupportedFormatError if why == "does not list it" else CorruptFileError
            raise error(f"{path!r} keeps its metadata in {written!r}, which {why}: the set it belongs to "
                        f"cannot be opened. multifile=False opens this file alone.")
        return rust[1]
    try:
        followed = _follow(path, tif)
    except _NotFollowed as exc:
        # a file its set does not list (a plate's calibration image) is not damaged
        error = UnsupportedFormatError if exc.why == "does not list it" else CorruptFileError
        raise error(
            f"{path!r} keeps its metadata in {exc.written!r}, which {exc.why}: the set it "
            f"belongs to cannot be opened. multifile=False opens this file alone.") from None
    return None if followed is None else followed[0]


def member_view(path: str, tif):
    """CO-2, ``open(..., multifile=False)`` (docs/COMPANION.md): the images of
    TIFF *path* (opened as *tif*) with their metadata from the metadata file
    its ``BinaryOnly`` stub points to (``_follow``).  Its planes must form one
    block of an image there; it opens as that block, axes ``t c z y x``
    without the size-1 axes the metadata says nothing about (no z / t size,
    no channel information).

    None when the file is not a stub (it opens as it is); None with a loud
    CompanionWarning when the metadata file cannot be followed (it opens with
    default pixel sizes). When it returns the images, it has taken over *tif*
    (kept as the member, or closed)."""
    rust = _rust_follow(path, tif)
    if rust is not False:
        if rust is None:
            return None
        if not rust[0]:
            warnings.warn(CompanionWarning(
                f"{path!r} keeps its metadata in the companion {rust[2]!r}, which {rust[1]}: it "
                f"opens with default pixel sizes. Open the companion file to read the whole set."),
                stacklevel=3)
            return None
        _ok, where, cf, key = rust
        try:
            return _rust_member_file(path, tif, cf, key, where)
        except _OlderRoute:
            pass
    try:
        followed = _follow(path, tif)
    except _NotFollowed as exc:
        warnings.warn(CompanionWarning(
            f"{path!r} keeps its metadata in the companion {exc.written!r}, which {exc.why}: it "
            f"opens with default pixel sizes. Open the companion file to read the whole set."),
            stacklevel=3)
        return None
    if followed is None:
        return None
    where, core, key = followed
    return _member_file(path, tif, core, key, where)


def _misfit(tif, core: Core, key: str):
    """Why member *key*'s pages (in the open *tif*) do not fit what *core*
    says of them, or None."""
    for s, _plane, ifd in core.member_pages[key]:
        page = tif.pages[ifd] if ifd < len(tif.pages) else None
        if page is None:
            return f"lists its page {ifd}, which it does not have"
        if ((page.imagelength, page.imagewidth) != (s.sizes["y"], s.sizes["x"])
                or page.samplesperpixel != s.samples
                or (s.dtype is not None and np.dtype(page.dtype) != s.dtype)):
            return "describes it with another size or pixel type"
    return None


def single_file_view(path: str, tif):
    """``open(..., multifile=False)``: an OME-TIFF whose own OME-XML lists
    planes in other files, opened with only the planes it holds -- as the
    block of its image they form, with the metadata of that XML (as a
    companion's member opens, CO-2).  None when its XML lists no other file
    (it opens as it is).  Its pages must fit the XML and form one block, else
    ``CorruptFileError`` / ``UnsupportedFormatError``."""
    cls = _rust_companion()
    if cls is not None and type(tif).__name__ == "RustTiffFile":
        try:
            cf = cls(path, False, 4, False, _turbo())
        except ValueError:
            return None                               # no usable XML: it opens as it is
        me = os.path.normcase(os.path.abspath(path))
        if all(os.path.normcase(p) == me for p in cf.members):
            return None                               # a single-file OME-TIFF
        key = cf.key_of(path, None) or (cf.key_of(path, cf.uuid) if cf.uuid else None)
        if key is None:
            raise CorruptFileError(f"{path!r}: its OME-XML lists planes in other files but none "
                                   "in this one")
        misfit = cf.misfit(key, tif._model.page_shapes())
        if misfit:
            raise CorruptFileError(f"{path!r}: its own OME-XML {misfit}")
        try:
            return _rust_member_file(path, tif, cf, key, path)
        except _OlderRoute:
            pass
    try:
        core = load(path)
    except (CorruptFileError, UnsupportedFormatError):
        return None                                   # no usable XML: it opens as it is
    me = os.path.normcase(os.path.abspath(path))
    if all(os.path.normcase(p) == me for p in core.member_pages):
        return None                                   # a single-file OME-TIFF
    key = core.by_path.get(me)
    if key is None:
        root_uuid = core.root.get("UUID")
        key = core.by_uuid.get(root_uuid) if root_uuid else None
    if key is None:
        raise CorruptFileError(f"{path!r}: its OME-XML lists planes in other files but none "
                               "in this one")
    misfit = _misfit(tif, core, key)
    if misfit:
        raise CorruptFileError(f"{path!r}: its own OME-XML {misfit}")
    return _member_file(path, tif, core, key, path)


def _member_file(path: str, tif, core: Core, key: str, where: str):
    """Member *key* of *core* (the file *path*, open as *tif*) as its own
    file: the block of its image its planes form, metadata from *core*
    (*where*: the file the metadata came from).  Takes over *tif*."""
    from . import tiff
    members = Members(limit=4, pages=True)
    if tiff.plain_pages(tif):
        # the file is open already and tifffile lists its pages as they are: no
        # second open (a member read again later, after closing, opens as pages)
        members.adopt(path, tiff.pages_file(tif, path))
    else:
        tif.close()
    images = []
    by_series: dict = {}
    for s, plane, ifd in core.member_pages[key]:
        by_series.setdefault(s, {})[plane] = ifd
    try:
        for s, mine in by_series.items():
            ts, cs, zs = (sorted({plane[k] for plane in mine}) for k in range(3))
            spans = [range(v[0], v[-1] + 1) for v in (ts, cs, zs)]
            if len(mine) != len(spans[0]) * len(spans[1]) * len(spans[2]):
                raise UnsupportedFormatError(
                    f"{path!r}: its pages are not one block of {s.name!r} in the OME-XML of "
                    f"{where!r}; open that file to read the set")
            start = (ts[0], cs[0], zs[0])
            planes = {(t - ts[0], c - cs[0], z - zs[0]): (path, ifd)
                      for (t, c, z), ifd in mine.items()}
            dtype, unit, shape_yx = members.page_info(path, next(iter(planes.values()))[1],
                                                      s.samples)
            image = _MemberImage(members, len(images), planes,
                                 tuple(len(r) for r in spans) + tuple(shape_yx), dtype, s.name,
                                 unit, {"series": len(images)}, core=core, series=s, start=start,
                                 samples=s.samples)
            meta = image.metadata
            drop = "".join(a for a, n, explicit in (
                ("t", len(spans[0]), "t" in meta.pixel_sizes),
                ("c", len(spans[1]), any(_has_channel_info(ch) for ch in meta.channels)),
                ("z", len(spans[2]), "z" in meta.pixel_sizes)) if n == 1 and not explicit)
            images.append(image.as_axes(squeeze=drop) if drop else image)
    except BaseException:
        members.close()
        raise
    return _MemberFile(path, images, members, where)


def open(path: str, tiles: str = "separate", resolutions: str = "base",  # noqa: A001 - backend protocol
         plates: bool = False) -> _CompanionFile:
    """The images of an OME companion file (*tiles* and *resolutions* change
    nothing: members are plain pages, without tiles or pyramids); *plates*:
    a companion that describes a plate reads as one; one that cannot (CQ1's MIP index
    does not list its own files as members) reads by its series."""
    try:
        return _CompanionFile(path, plates)
    except NotInItsSet:
        if not plates:
            raise
    return _CompanionFile(path, False)
