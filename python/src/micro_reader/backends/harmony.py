"""PerkinElmer / Revvity Harmony plates (Operetta, Opera Phenix; also exports
of other instruments in the same format, e.g. Yokogawa CV7000): docs/HCS.md.

A plate is a folder of TIFFs, one per plane, listed by an index file
(``Images/Index.idx.xml``, namespace ``.../PEHH/HarmonyV4`` or ``V5``).  Open
the index file: micro-reader reads the plate it describes.

- Each ``<Image>`` is one plane: its file (``URL``, relative to the index
  file; with a ``BufferNo``, the page of a multi-page TIFF -- Columbus
  exports, backends/columbus.py), its well (1-based ``Row`` / ``Col``), ``FieldID``, ``PlaneID``,
  ``TimepointID`` and ``ChannelID``.
- One micro-reader image per field, with axes ``t c z y x``: the timepoints,
  channels and planes of the plate, in the order of their IDs (IDs start at
  0 or 1 depending on the instrument).
- Indices: ``plate`` 0, ``acquisition`` 0 (one measurement per index file),
  ``well`` (the wells with images, row then column), ``field`` = FieldID - 1.
- The plate's name: the index's ``Name``, else its ``PlateID``, else the
  measurement folder's name (the folder above ``Images``; an index whose
  ``Name`` and ``PlateID`` are empty is common), as outputs are named.
- Missing planes (empty ``URL`` or no file; vendors list planes they did not
  write): a field missing some reads them as zeros, a field missing all is
  left out, with one ``MissingImagesWarning`` (``_fileset.keep_fields``).
- Metadata: pixel sizes (``ImageResolutionX/Y``; z from the planes'
  ``PositionZ``; all three calibrated by the channel's ``OrientationMatrix``,
  ``_calibration``; t from ``MeasurementTimeOffset``), channel names and
  main excitation / emission wavelengths, and the position of the field's
  first pixel RELATIVE TO ITS WELL'S CENTRE (``_HarmonyImage._field_position``).
- Coordinate systems: one per well (``well-B2``; plan 4.9), since positions
  are relative to the well's centre: ``metadata.coordinate_system`` names
  the field's well.

The measurement folder is also a composite (docs/COMPOSITE.md): next to
``Images/`` it holds ``Assaylayout/`` (the plate map), ``FFC_Profile/`` (the
flat-field model) and, once Harmony's analysis has run, ``Evaluation1/``,
``Evaluation2/``, ... (its results: ``PlateResults.xml``, ``ObjectList_*.xml``,
the ``.aas`` analysis script); their files, those folders, the other files in
the measurement folder and the measurement folder itself are parts of
``Images/Index.idx.xml`` and open it.
"""
from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET

import numpy as np

from .. import _routes
from .. import _parts
from .._base import File
from .._errors import CorruptFileError, UnsupportedFormatError
from .._fileset import Members, PlaneImage, keep_fields
from .._metadata import Channel, Metadata, quantity
from .._plate import Plate, Well, layout, row_label, well_system, well_systems
from . import _rules

NAME = "harmony"
#: the index file of a set: a folder holding it opens it (docs/COMPOSITE.md)
SET_INDEX = True


#: where a measurement folder keeps its index (letter case aside: the "hs"
#: archive of Harmony 5.2 / 6 writes ``images/index.xml``), and its side
#: folders (lower case): classic ``Assaylayout`` / ``FFC_Profile``, hs
#: ``flatfieldcorrection`` / ``index`` (measurement descriptions), and the
#: analysis results ``Evaluation<n>`` (``SIDE_FOLDER_PATTERN``)
IMAGES_FOLDERS = ("Images", "images")
INDEX_FILES = ("Index.idx.xml", "Index.xml", "index.xml", "index.idx.xml")
SIDE_FOLDERS = ("assaylayout", "ffc_profile", "flatfieldcorrection", "index")
SIDE_FOLDER_PATTERN = re.compile(r"evaluation\d+")
#: plane files: members of the index, opened as themselves (never parts)
PLANE_SUFFIXES = (".tif", ".tiff")
#: a plane's file name: r03c03f01p01-ch1sk1fk1fl1.tiff, r04c03f02p01-ch02t01.tiff
PLANE_NAME = re.compile(r"r\d+c\d+f\d+p\d+-ch\d+(?:sk\d+fk\d+fl\d+|t\d+)\.tiff?", re.IGNORECASE)


def _side_folder(name: str) -> bool:
    """Is a folder called *name* (any letter case) a measurement's side folder?"""
    name = name.lower()
    return name in SIDE_FOLDERS or SIDE_FOLDER_PATTERN.fullmatch(name) is not None


def _measurement_index(measurement: str):
    """The index file of the measurement folder *measurement*, or None (the
    spellings above only: ``owner`` runs on every open, so no folder listing)."""
    for folder in IMAGES_FOLDERS:
        images = os.path.join(measurement, folder)
        if os.path.isdir(images):
            for name in INDEX_FILES:
                path = os.path.join(images, name)
                if os.path.isfile(path):
                    return _spelled(path)
    return None


def _measurement_name(images: str) -> str:
    """The name of the measurement folder of the index in folder *images*: the
    folder above ``Images``, or *images* itself when the index sits among its
    planes (zenodo-15149351); ``""`` at a drive root."""
    folder = os.path.abspath(images)
    if os.path.basename(folder).lower() == "images":
        folder = os.path.dirname(folder)
    return os.path.basename(folder)


def _spelled(path: str) -> str:
    """*path* with its folder's and file's names as stored (a case-insensitive
    file system finds ``Index.xml`` for ``index.xml``)."""
    folder, name = os.path.split(path)
    measurement, images = os.path.split(folder)
    try:
        images = next((e for e in os.listdir(measurement) if e.lower() == images.lower()), images)
        folder = os.path.join(measurement, images)
        with os.scandir(folder) as entries:
            name = next((e.name for e in entries if e.name.lower() == name.lower()), name)
    except OSError:
        pass
    return os.path.join(folder, name)


@_rules.rule
def may_own(folder: str, name: str, folders) -> bool:
    """``group_files``' cheap test (reads nothing): a file in a side folder,
    in a measurement folder (next to ``Images``) or, unless it is a plane,
    in ``Images`` may be a part."""
    base = folders.base(folder).lower()
    return _side_folder(base) or "images" in folders.names(folder) or \
        (base == "images" and not name.lower().endswith(PLANE_SUFFIXES))


@_rules.rule
def owner(path: str, head):
    """A measurement folder, its side folders and their files, the other
    files in it (hs: the measurement's own description) and the files in
    ``Images`` that are not planes are parts of its index (module docstring)."""
    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    if os.path.isdir(path):
        if _side_folder(os.path.basename(path)):
            path = os.path.dirname(path)
        index = _measurement_index(path)
    elif _side_folder(os.path.basename(parent)):
        index = _measurement_index(os.path.dirname(parent))
    elif PLANE_NAME.fullmatch(os.path.basename(path)):
        # a plane: the plate, or itself with open(multifile=False); the index lies
        # beside it, one folder up (Images/r03c03/) or in the measurement's Images folder
        beside = next((p for folder in (parent, os.path.dirname(parent)) for p in
                       (os.path.join(folder, n) for n in INDEX_FILES) if os.path.isfile(p)), None)
        index = _spelled(beside) if beside is not None else _measurement_index(os.path.dirname(parent))
        return _parts.Part(index, index, member=True) if index is not None else None
    elif os.path.basename(parent).lower() == "images":
        if path.lower().endswith(PLANE_SUFFIXES):
            return None
        index = _measurement_index(os.path.dirname(parent))
        if index is not None and os.path.normcase(index) == os.path.normcase(path):
            return None                              # the index itself
    else:
        index = _measurement_index(parent)
    return _parts.Part(index, index) if index is not None else None


@_rules.rule
def may_index(name: str) -> bool:
    """``group_files``' cheap test (reads nothing): an index is an XML file (``Index.idx.xml``, ``Index.xml``)."""
    return name.lower().endswith(('.xml',))


#: the index namespace ends in ``HarmonyV<n>``: ``.../PEHH/HarmonyV4`` .. ``V6``,
#: Harmony 5.2's ``43B2A954-E3C3-47E1-B392-6635266B0DD3/HarmonyV7``
NAMESPACE = re.compile(rb'xmlns="[^"]*/HarmonyV\d+"')


@_rules.rule
def sniff(head: bytes, path: str) -> bool:
    return b"EvaluationInputData" in head and NAMESPACE.search(head) is not None


def _text(e, name):
    child = e.find(f"{{*}}{name}")
    return None if child is None or child.text is None else child.text.strip()


def _int(e, name):
    value = _text(e, name)
    try:
        return int(value)
    except (TypeError, ValueError):
        raise CorruptFileError(f"Harmony index: an <Image> without a whole-number <{name}>")


def _fill_from_maps(root) -> None:
    """Harmony 5.2 / 6 indexes (V6, V7) keep what every plane of a channel
    shares -- image size, pixel size, channel name, wavelengths -- once, in
    ``Maps/Map/Entry[@ChannelID]``, no longer in each ``<Image>``.  Each
    ``<Image>`` gets the entries of its channel it lacks (its own values
    win; among the Maps, the first that has a value)."""
    per_channel: dict = {}
    for entry in root.findall("{*}Maps/{*}Map/{*}Entry"):
        values = per_channel.setdefault(entry.get("ChannelID"), {})
        for child in entry:
            values.setdefault(child.tag.split("}", 1)[-1], child)
    if not per_channel:
        return
    for e in root.findall("{*}Images/{*}Image"):
        values = per_channel.get(_text(e, "ChannelID"))
        if values:
            have = {child.tag.split("}", 1)[-1] for child in e}
            e.extend(child for name, child in values.items() if name not in have)


def _value(e, name, positive=True):
    """A length / time / wavelength the index gives with its ``Unit``."""
    child = None if e is None else e.find(f"{{*}}{name}")
    if child is None:
        return None
    return quantity(child.text, child.get("Unit"), positive=positive)


def _calibration(e) -> tuple:
    """How much the channel's ``OrientationMatrix`` stretches x, y and z: the
    length of each of its first three columns (the absolute diagonal for
    Harmony's ``[[sx,0,0,tx],[0,sy,0,ty],[0,0,sz,tz]]``).  Harmony's stitched
    images have their pixel sizes calibrated so (micro-reader issue #40, point
    7: 1.186753 um x 0.997233, a 5 um z step x 1.33).  1 for every axis
    without a readable matrix."""
    none = (1.0, 1.0, 1.0)
    text = None if e is None else _text(e, "OrientationMatrix")
    if not text:
        return none
    try:
        rows = json.loads(text)
    except ValueError:
        return none
    # the first three cells of the first three rows, as the Rust model reads them
    if not (isinstance(rows, list) and len(rows) >= 3 and
            all(isinstance(r, list) and len(r) >= 3 for r in rows[:3])):
        return none
    try:
        s = np.linalg.norm(np.array([r[:3] for r in rows[:3]], dtype=float), axis=0)
    except (ValueError, TypeError):
        return none
    return tuple(float(v) for v in s) if np.all(np.isfinite(s) & (s > 0)) else none


def _scaled(q, by):
    return None if q is None else quantity(q.value * by, q.unit)


class _HarmonyImage(PlaneImage):
    """One field; metadata from its planes' ``<Image>`` entries."""

    def __init__(self, *args, entries: dict, system: str, **kwargs):
        super().__init__(*args, **kwargs)
        #: (t, c, z) position -> its <Image> element (also for missing planes)
        self._entries = entries
        #: the id of the coordinate system the position is in: its well's (4.9)
        self._system = system

    def _entry(self, t=None, c=None, z=None):
        """A listed plane's <Image> with these positions (None: any), or None."""
        for (tt, cc, zz), e in sorted(self._entries.items()):
            if (t is None or tt == t) and (c is None or cc == c) and (z is None or zz == z):
                return e
        return None

    def _step(self, name, a, b, positive):
        qa, qb = _value(self._entry(*a), name, False), _value(self._entry(*b), name, False)
        if qa and qb and qa.unit == qb.unit:
            d = qb.value - qa.value
            return quantity(abs(d) if positive else d, qa.unit)
        return None

    def _read_metadata(self):
        first = self._entry()
        sx, sy, sz = _calibration(first)
        sizes = {axis: _scaled(_value(first, name), s) for axis, name, s in
                 (("x", "ImageResolutionX", sx), ("y", "ImageResolutionY", sy))}
        nt, nc, nz = self.shape[:3]
        if nz > 1:
            sizes["z"] = _scaled(self._step("PositionZ", (0, 0, 0), (0, 0, 1), True), sz)
        if nt > 1:
            sizes["t"] = self._step("MeasurementTimeOffset", (0, 0, 0), (1, 0, 0), False)
        channels = []
        for c in range(nc):
            e = self._entry(c=c)
            channels.append(Channel() if e is None else Channel(
                name=_text(e, "ChannelName") or None,
                emission_wavelength=_value(e, "MainEmissionWavelength"),
                excitation_wavelength=_value(e, "MainExcitationWavelength")))
        position = self._field_position(first, sizes)
        return Metadata(pixel_sizes={a: q for a, q in sizes.items() if q}, position=position,
                        coordinate_system=self._system if position else None,
                        channels=tuple(channels))

    def _read_plane_positions(self):
        """Each timepoint's position (issue #40, point 6: autofocus moves z from one
        timepoint to the next): its first plane's x and y, its plane (c 0, z 0)'s z; None
        when no timepoint lies elsewhere."""
        from .._metadata import per_timepoint
        nt = self.shape[0]
        if nt < 2:
            return None
        sizes = self.metadata.pixel_sizes
        timepoints = []
        for t in range(nt):
            e = self._entry(t=t)
            if e is None:
                timepoints.append({})
                continue
            z0 = self._entry(t=t, c=0, z=0)
            timepoints.append(self._field_position(e, sizes, e if z0 is None else z0))
        return per_timepoint(self.metadata, timepoints)

    def _field_position(self, e, sizes, z0=None) -> dict:
        """The centre of the field's first pixel, relative to the WELL centre
        (Harmony gives no stage coordinates): ``PositionX`` / ``PositionY`` are
        the field's centre with y up (the index's ``OrientationMatrix``
        flips y); Bio-Formats reports x, -y.  So, in image coordinates (y
        down): x0 = X - (W - 1) / 2 * px, y0 = -Y - (H - 1) / 2 * py; z is
        the first plane's ``PositionZ``.  Checked against Bio-Formats 8.0.0
        on idr0034 (docs/HCS.md)."""
        out = {}
        h, w = self.shape[-2:]
        for axis, name, sign, n in (("x", "PositionX", 1, w), ("y", "PositionY", -1, h)):
            q, px = _value(e, name, positive=False), sizes.get(axis)
            if q is None or px is None:
                continue
            px = px.to(q.unit)
            out[axis] = quantity(sign * q.value - (n - 1) / 2 * px.value, q.unit, positive=False)
        plane0 = self._entry(t=0, c=0, z=0) if z0 is None else z0
        z = _value(e if plane0 is None else plane0, "PositionZ", positive=False)
        if z is not None:
            out["z"] = z
        return {a: q for a, q in out.items() if q is not None}


def _rust():
    """The Rust route (``MICRO_READER_HARMONY=rust``, also for Columbus; the default since the
    speed session, decision MR-16): ``_harmony_rust`` when micro-reader-core has the
    model, else None."""
    if _routes.rust("HARMONY"):
        from . import _harmony_rust
        if _harmony_rust.available():
            return _harmony_rust
    return None


class _HarmonyFile(File):
    backend = NAME
    format = "harmony"

    def __init__(self, path: str, columbus: bool = False):
        self._members = None
        try:
            self._open(path, columbus)
        except BaseException:
            # a plate refused part way (a page of another size): the member TIFFs it
            # opened are closed here, as no File is returned to close them
            if self._members is not None:
                self._members.close()
            raise

    def _open(self, path: str, columbus: bool) -> None:
        rust = _rust()
        if rust is not None:
            return rust.build(self, path, columbus)
        self.path = path
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError as exc:
            raise CorruptFileError(f"{path!r}: not readable XML ({exc})") from None
        _fill_from_maps(root)
        if columbus:
            # a Columbus export (backends/columbus.py): Harmony's index, in the
            # Columbus namespace; a URL's BufferNo names the page of a multi-page TIFF
            self.backend, self.format = "columbus", "columbus"
        else:
            version = root.tag.split("}", 1)[0].rsplit("/", 1)[-1]       # HarmonyV4 .. V7
            self.format = "harmony-" + version.replace("Harmony", "").lower()  # harmony-v4
        # members as pages when the index names them (URL BufferNo): Columbus
        # writes a well's planes into one TIFF
        pages = root.find("{*}Images/{*}Image/{*}URL[@BufferNo]") is not None
        self._members = Members(pages=pages)
        plates = root.findall("{*}Plates/{*}Plate")
        if len(plates) != 1:
            raise UnsupportedFormatError(
                f"{path!r}: {len(plates)} plates in one Harmony index; micro-reader reads "
                "one plate per index file for now")
        plate_e = plates[0]
        rows, columns = _int(plate_e, "PlateRows"), _int(plate_e, "PlateColumns")
        folder = os.path.dirname(os.path.abspath(path))

        listed: dict = {}                       # (row, col, field) -> {(tp, ch, pl): element}
        flims = set()
        for e in root.findall("{*}Images/{*}Image"):
            key = (_int(e, "Row") - 1, _int(e, "Col") - 1, _int(e, "FieldID"))
            plane = (_int(e, "TimepointID"), _int(e, "ChannelID"), _int(e, "PlaneID"))
            listed.setdefault(key, {})[plane] = e
            flims.add(_text(e, "FlimID"))
        if len(flims) > 1:
            raise UnsupportedFormatError(f"{path!r}: FLIM plates (several FlimID) are not read yet")
        if not listed:
            raise CorruptFileError(f"{path!r}: the Harmony index lists no images")
        tps = sorted({p[0] for field in listed.values() for p in field})
        chs = sorted({p[1] for field in listed.values() for p in field})
        pls = sorted({p[2] for field in listed.values() for p in field})
        wanted = [(t, c, z) for t in tps for c in chs for z in pls]

        def url(e):
            u = _text(e, "URL")
            if not u:
                return None
            if not pages:
                return os.path.join(folder, u)
            try:
                return os.path.join(folder, u), int(e.find("{*}URL").get("BufferNo") or 0)
            except ValueError:
                raise CorruptFileError(f"{path!r}: a URL BufferNo is not a whole number") from None

        kept = keep_fields({key: {plane: url(e) for plane, e in field.items()}
                            for key, field in listed.items()}, wanted, path)

        wells_rc = sorted({(r, c) for r, c, _f in kept})
        number = {rc: n for n, rc in enumerate(wells_rc)}
        first_key = next(iter(kept))
        first_e = listed[first_key][next(iter(kept[first_key]))]
        shape_yx = (_int(first_e, "ImageSizeY"), _int(first_e, "ImageSizeX"))
        first = next(iter(kept[first_key].values()))
        if pages:
            dtype, unit, got = self._members.page_info(*first)
            if tuple(got) != shape_yx:
                raise CorruptFileError(f"{first[0]!r} page {first[1]}: {got[0]} x {got[1]}, the "
                                       f"index {path!r} says {shape_yx[0]} x {shape_yx[1]}")
        else:
            dtype, unit, _ = self._members.plane_info(first, shape_yx)
        shape = (len(tps), len(chs), len(pls)) + shape_yx
        position = {(tp, ch, pl): (tps.index(tp), chs.index(ch), pls.index(pl))
                    for tp, ch, pl in wanted}
        plate_name = (_text(plate_e, "Name") or _text(plate_e, "PlateID")
                      or _measurement_name(folder) or "")
        base = plate_name or os.path.basename(path)
        row_names, column_names = layout(rows, columns, wells_rc, path)
        plates = [Plate(name=plate_name, row_names=row_names, column_names=column_names,
                        wells=tuple(Well(r, c, f"{row_label(r)}{c + 1}") for r, c in wells_rc))]
        images = []
        for (r, c, f) in sorted(kept, key=lambda k: (number[k[:2]], k[2])):
            images.append(_HarmonyImage(
                self._members, len(images),
                {position[p]: member for p, member in kept[(r, c, f)].items()}, shape, dtype,
                f"{base} well {row_label(r)}{c + 1} field {f - 1}", unit,
                {"plate": 0, "acquisition": 0, "well": number[(r, c)], "field": f - 1},
                # every listed plane's <Image> (metadata), whether its file is there or not
                entries={position[p]: e for p, e in listed[(r, c, f)].items() if p in position},
                system=well_system(plates, 0, number[(r, c)])))
        super().__init__(path, images, plates=plates)

    def _declare_coordinate_systems(self):
        """One system per well (plan 4.9): x / y relative to the well's
        centre, z as the instrument gives it (``_HarmonyImage._field_position``),
        so wells share no frame and no edge joins them."""
        return well_systems(self.plates)

    def close(self) -> None:
        super().close()
        self._members.close()


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _HarmonyFile:  # noqa: A001 - backend protocol
    """A Harmony plate from its index file (fields are not tiled, and Harmony
    stores no pyramids: *tiles* and *resolutions* change nothing)."""
    return _HarmonyFile(path)
