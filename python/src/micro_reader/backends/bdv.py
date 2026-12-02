"""BigDataViewer / BigStitcher (``[hdf5]`` extra, h5py): an XML file
(``SpimData``) describing the views, and an HDF5 file holding the pixels.

XML (the main file; it names the HDF5 file)::

    SpimData/BasePath                                  folder the paths are relative to
    SpimData/SequenceDescription/ImageLoader[@format="bdv.hdf5"]/hdf5   the HDF5 file
        .../ImageLoader/partition/path                 partitioned: one file per part
    SpimData/SequenceDescription/ViewSetups/ViewSetup  id, name, size (x y z),
        voxelSize (unit, size x y z), attributes (illumination, channel, tile, angle)
    SpimData/SequenceDescription/ViewSetups/Attributes[@name]   id -> name per attribute
    SpimData/SequenceDescription/Timepoints            range / pattern / list
    SpimData/SequenceDescription/MissingViews          views not acquired
    SpimData/ViewRegistrations/ViewRegistration        affine transforms per view

HDF5::

    s00/resolutions          per level, the downsampling factors (x, y, z)
    s00/subdivisions         per level, the chunk shape (x, y, z)
    t00000/s00/0/cells       one view at one time point and level, (z, y, x)

Images: one per tile, angle and illumination (indices ``tile``, ``view``,
``illumination``, each only when it takes several values), its channels the
``c`` axis and its time points the ``t`` axis: ``tczyx``.  With
``tiles="mosaic"`` the tiles of each angle and illumination are one image
(``_mosaic.Mosaic``): every level of the tiles placed on one canvas at their
nominal positions (below), a whole number of pixels from its corner, the later
tile on top where they overlap; nothing registered or blended.  Tiles that
cannot be placed so (no position, positions apart along z, different pixel
sizes) are refused: read them with ``tiles="separate"``.  Stored levels are
the image's ``resolutions``.  BigDataViewer stores unsigned 16-bit pixels as
signed 16-bit HDF5 data; they are read as ``uint16``.

Positions and edges (plan 4.8, 9.16): a view is placed by its nominal
transforms (the acquisition's grid or tile configuration and the calibration,
not a stitching or registration result: ``NOMINAL_TRANSFORMS``).  That
placement must be the same for every time point and channel the image holds,
or the image is placed nowhere.  When it only scales, by positive factors,
and shifts, the image gets a position in the coordinate system ``global``
(BigDataViewer's global space, in the image's voxel unit).  When it turns,
shears or mirrors, the image has no position but an affine edge into
``global`` (``File.coordinate_transformations``).  The transforms listed
before the nominal ones (stitching, ICP, bead registration) are estimated
from the content: they make an edge into ``global-registered``, a system
marked ``estimated`` (plan 3.7), never a position.  An edge starts at the
image's own coordinates (pixel index times voxel size), plus its position
when it has one.  The file declares ``global`` when an image is placed in it
or has an edge into it, and ``global-registered`` when an image has an edge
into that.

Opening the HDF5 file opens the XML next to it with the same name, when that
XML names the HDF5 file (BigDataViewer's and BigStitcher's own naming); a
partition file ``<name>-<tt>-<ss>.h5`` opens the XML ``<name>.xml`` beside it
that lists it, the whole dataset.  An HDF5 file without such an XML is read alone, with a ``CompositeWarning``:
its view setups, whose meaning only the XML gives, are the ``sequence``
index, without pixel sizes.  Other XMLs naming the file (a second
registration of the same data) are separate documents, read only when opened
themselves; the warning names those in the file's folder.
"""
from __future__ import annotations

import builtins
import os
import re
import warnings
import xml.etree.ElementTree as ET
from typing import Optional

import numpy as np

from .. import _routes
from .. import _parts
from .._base import File, Image
from .._mosaic import Mosaic
from .._errors import (CompositeWarning, CorruptFileError, MissingImagesWarning,
                       UnsupportedFormatError)
from .._metadata import Channel, Metadata, Quantity, quantity
from .._spatial import CoordinateSystem, Transformation, image_key, system_id
from . import _hdf5
from . import _rules

NAME = "bdv"
#: group_files: the XML is an index file naming the HDF5 file(s)
SET_INDEX = True
HDF5_SUFFIXES = (".h5", ".hdf5")
#: what an attribute of a view setup becomes (BigStitcher's "angle" is a
#: light-sheet view; channels are the c axis)
ATTRIBUTE_INDEX = {"tile": "tile", "angle": "view", "illumination": "illumination"}
#: XML read whole to find the HDF5 file it names (owner): BigStitcher projects
#: with many registrations are a few MB
MAX_XML_BYTES = 256 << 20
#: the coordinate system of every position: BigDataViewer's global space, the
#: one space a dataset's view transforms map all its views into
GLOBAL = system_id("global")
#: its estimated twin (plan 3.7): the global space after the registrations
#: (stitching, ICP, bead registration) listed before the nominal transforms
REGISTERED = system_id("global", "registered")
#: two views share a placement when their nominal matrices agree this closely
#: (relative, and absolute for zeros): the same numbers in the XML compose to
#: the same matrix, so only a real difference exceeds it
SAME_PLACEMENT = 1e-9
#: a nominal placement that turns or shears must give one global unit the
#: same length along x, y and z (``_lengths``), to this relative difference:
#: room for numbers printed to float32 precision, no more
ISOTROPIC = 1e-6
#: a placement whose determinant is this small next to its column lengths
#: (relative) flattens the image: no edge
SINGULAR = 1e-12
#: an edge whose linear part is this close to the identity is a translation
IDENTITY = 1e-12


@_rules.rule
def may_index(name: str) -> bool:
    """``group_files``' cheap test (reads nothing): an XML file."""
    return name.lower().endswith(".xml")


def sniff(head: bytes, path: str) -> bool:
    core = _hdf5.rust_rules()
    if core is not None:
        return core.hdf5_sniff(NAME, bytes(head), path)
    if path.lower().endswith(".xml"):
        return b"<SpimData" in head
    return _hdf5.is_hdf5(head) and _hdf5.kind(path) == NAME


# -- the HDF5 file opens its XML ------------------------------------------------

#: bdv-core's partition files (Partition.split): ``<name>-<tt>-<ss>.h5`` beside the
#: master ``<name>.h5``, one per group of time points and setups
PARTITION = re.compile(r"^(?P<stem>.+)-\d{2,}-\d{2,}\.h5$", re.IGNORECASE)


def _stems(name: str) -> list:
    """The XML names (lower case, without ``.xml``) an HDF5 file *name* may
    belong to: its own stem, and for a partition file the master's stem."""
    lower = name.lower()
    m = PARTITION.match(lower)
    return [os.path.splitext(lower)[0]] + ([m["stem"]] if m else [])


#: BigDataViewer's viewer settings beside a dataset XML: ``<name>.settings.xml``
SETTINGS = ".settings.xml"
#: ViewTransform names (lower case) that place a view where the acquisition
#: put it -- nominal, not registered (docs/PROCESSED.md, "Spatial operations"):
#: BigStitcher's calibration and grid / tile-configuration translations.  An
#: unnamed transform (bdv-core export, npy2bdv, Luxendo) counts as nominal;
#: any other name ("Stitching Transform", "Tile ICP Refinement", bead
#: registrations) is a registration and ends the nominal run.
NOMINAL_TRANSFORMS = frozenset({"calibration", "translation to regular grid",
                                "translation from tile configuration"})
#: an HDF5 file read alone: XMLs of its folder checked for naming it, for the
#: warning only (never read from)
MAX_NAMING_XMLS = 32


@_rules.rule
def may_own(folder: str, name: str, folders) -> bool:
    """``group_files``' cheap test: an HDF5 file with an XML of its name beside
    it (or, a partition file, of its master's name), or a viewer settings file
    beside its dataset XML."""
    lower = name.lower()
    if lower.endswith(SETTINGS):
        return lower[:-len(SETTINGS)] + ".xml" in folders.names(folder)
    return lower.endswith(HDF5_SUFFIXES) and \
        any(stem + ".xml" in folders.names(folder) for stem in _stems(lower))


def _listing(xml: str, path: str) -> bool:
    """Whether the BigDataViewer XML *xml* names the HDF5 file *path* (as its
    file or one of its partition files)."""
    try:
        if os.path.getsize(xml) > MAX_XML_BYTES:
            return False
        with builtins.open(xml, "rb") as fh:
            if b"<SpimData" not in fh.read(_parts.HEAD_BYTES):
                return False
        files = _Xml(xml).pixel_files()
    except (OSError, ET.ParseError, CorruptFileError, UnsupportedFormatError):
        return False
    mine = os.path.normcase(os.path.abspath(path))
    return any(os.path.normcase(os.path.abspath(p)) == mine for p in files)


def naming_xmls(path: str) -> list:
    """The BigDataViewer XMLs in *path*'s folder that name it (other than the
    one of its name, which would have opened it): e.g. a second registration
    of the same data (``kidney_v1.xml``).  For the warning of an HDF5 file read
    alone -- a look to write the message, never a source of metadata (the
    pointing rule, docs/COMPOSITE.md)."""
    folder = os.path.dirname(os.path.abspath(path))
    try:
        names = sorted(e.name for e in os.scandir(folder) if e.is_file()
                       and e.name.lower().endswith(".xml") and not e.name.lower().endswith(SETTINGS))
    except OSError:
        return []
    listing = _listing
    if _routes.rust("BDV"):
        try:
            import micro_reader_core as core
            listing = getattr(core, "bdv_listing", _listing)    # the XML read in Rust
        except ImportError:
            pass
    return [n for n in names[:MAX_NAMING_XMLS] if listing(os.path.join(folder, n), path)]


def owner(path: str, head: Optional[bytes]) -> Optional[_parts.Part]:
    """An HDF5 file is a part of the BigDataViewer XML of its name that names
    it -- a partition file ``<name>-<tt>-<ss>.h5`` of the XML ``<name>.xml``
    that lists it; ``<name>.settings.xml`` (viewer settings) of the dataset
    XML ``<name>.xml``."""
    from . import _rust_owner
    part = _rust_owner.owner("bdv", "MICRO_READER_BDV", path, head)   # the Rust rule, on the Rust route
    if part is not _rust_owner.PYTHON:
        return part
    if path.lower().endswith(SETTINGS):
        name = os.path.basename(path)[:-len(SETTINGS)] + ".xml"
        xml = _parts.find(os.path.dirname(path), name)
        if xml is None:
            return None
        try:
            with builtins.open(xml, "rb") as fh:
                return _parts.Part(xml, xml) if b"<SpimData" in fh.read(_parts.HEAD_BYTES) else None
        except OSError:
            return None
    if head is None or not path.lower().endswith(HDF5_SUFFIXES) or not _hdf5.is_hdf5(head):
        return None
    folder = os.path.dirname(path)
    for stem in _stems(os.path.basename(path)):
        xml = _parts.find(folder, stem + ".xml")
        if xml is not None and _listing(xml, path):
            return _parts.Part(xml, xml, standalone=True)
    return None


# -- the XML --------------------------------------------------------------------

def _text(node, tag: str, default=None):
    found = node.find(tag) if node is not None else None
    return found.text.strip() if found is not None and found.text else default


def _numbers(text: Optional[str]) -> list:
    return [float(v) for v in (text or "").split()]


def integer_pattern(text: str) -> list:
    """BigDataViewer's integer patterns: "0-9", "1,3,5", "0-20:5"."""
    out = []
    for part in (text or "").replace(" ", "").split(","):
        if not part:
            continue
        m = re.fullmatch(r"(-?\d+)(?:-(-?\d+)(?::(\d+))?)?", part)
        if not m:
            raise CorruptFileError(f"timepoint pattern {text!r}: cannot read {part!r}")
        first = int(m.group(1))
        last = int(m.group(2)) if m.group(2) is not None else first
        out.extend(range(first, last + 1, int(m.group(3) or 1)))
    return out


class _Setup:
    def __init__(self, node, where: str):
        self.id = int(_text(node, "id"))
        self.name = _text(node, "name")
        size = [int(v) for v in _numbers(_text(node, "size"))]
        self.size = tuple(reversed(size)) if len(size) == 3 else None      # z, y, x
        voxel = node.find("voxelSize")
        self.unit = _text(voxel, "unit")
        self.voxel = _numbers(_text(voxel, "size")) if voxel is not None else []   # x, y, z
        attrs = node.find("attributes")
        self.attributes = {child.tag: int(child.text) for child in (attrs if attrs is not None else [])
                           if child.text and child.text.strip().lstrip("-").isdigit()}


class _Xml:
    """What micro-reader needs from a SpimData XML."""

    def __init__(self, path: str):
        self.path = path
        try:
            self.root = ET.parse(path).getroot()
        except ET.ParseError as exc:
            raise CorruptFileError(f"{path!r}: not a readable XML file ({exc})") from exc
        if self.root.tag != "SpimData":
            raise UnsupportedFormatError(f"{path!r}: not a BigDataViewer XML (root {self.root.tag!r})")
        sequence = self.root.find("SequenceDescription")
        if sequence is None:
            raise CorruptFileError(f"{path!r}: SpimData without a SequenceDescription")
        self.sequence = sequence
        self.loader = sequence.find("ImageLoader")
        if self.loader is None:
            raise CorruptFileError(f"{path!r}: SpimData without an ImageLoader")
        self.format = self.loader.get("format", "")
        base = self.root.find("BasePath")
        here = os.path.dirname(os.path.abspath(path))
        if base is not None and base.text and base.text.strip():
            self.base = base.text.strip() if base.get("type") == "absolute" \
                else os.path.normpath(os.path.join(here, base.text.strip()))
        else:
            self.base = here

    def _resolve(self, node) -> str:
        ref = node.text.strip() if node is not None and node.text else ""
        if not ref:
            raise CorruptFileError(f"{self.path!r}: an ImageLoader path is empty")
        if node.get("type") == "absolute" and os.path.exists(ref):
            return ref
        if node.get("type") == "absolute":
            raise CorruptFileError(f"{self.path!r}: the HDF5 file {ref!r} is not found")
        return _parts.resolve(self.base, ref, self.path)

    def pixel_files(self) -> list:
        """The HDF5 file, and the partition files of a partitioned one."""
        if self.format != "bdv.hdf5":
            raise UnsupportedFormatError(
                f"{self.path!r}: BigDataViewer image loader {self.format!r}; micro-reader reads "
                "'bdv.hdf5' (an N5, OME-Zarr or file-list dataset: open its own files)")
        files = [self._resolve(self.loader.find("hdf5"))]
        #: partition files the XML lists that are not there (their views read as zeros)
        self.missing_files = []
        for partition in self.loader.findall("partition"):
            try:
                files.append(self._resolve(partition.find("path")))
            except CorruptFileError:
                self.missing_files.append(_text(partition, "path") or "?")
        return files

    def setups(self) -> list:
        node = self.sequence.find("ViewSetups")
        if node is None:
            raise CorruptFileError(f"{self.path!r}: SpimData without ViewSetups")
        return sorted((_Setup(s, self.path) for s in node.findall("ViewSetup")), key=lambda s: s.id)

    def attribute_names(self) -> dict:
        """{attribute: {id: name}} from the ``Attributes`` blocks."""
        out = {}
        node = self.sequence.find("ViewSetups")
        for block in node.findall("Attributes") if node is not None else []:
            names = {}
            for entry in block:
                ident = _text(entry, "id")
                if ident is not None and ident.lstrip("-").isdigit():
                    names[int(ident)] = _text(entry, "name")
            out[block.get("name")] = names
        return out

    def timepoints(self) -> list:
        node = self.sequence.find("Timepoints")
        if node is None:
            return [0]
        kind = node.get("type", "range")
        if kind == "range":
            return list(range(int(_text(node, "first", "0")), int(_text(node, "last", "0")) + 1))
        if kind == "pattern":
            return integer_pattern(_text(node, "integerpattern", ""))
        if kind == "list":                          # spimdata writes Timepoint; TimePoint seen too
            ids = [int(_text(t, "id")) for t in node.findall("Timepoint") + node.findall("TimePoint")
                   if _text(t, "id")]
            return sorted(ids) or integer_pattern(_text(node, "integerpattern", ""))
        raise UnsupportedFormatError(f"{self.path!r}: Timepoints of type {kind!r}")

    def missing(self) -> set:
        node = self.sequence.find("MissingViews")
        return {(int(m.get("timepoint")), int(m.get("setup")))
                for m in (node.findall("MissingView") if node is not None else [])}

    def transforms(self, timepoint: int, setup: int) -> Optional[list]:
        """The view's transforms as listed: [(name or None, 4 x 4)], the first
        listed applied last; None when the XML has none or one is malformed."""
        reg = self._registrations().get((timepoint, setup))
        if reg is None:
            return None
        out = []
        for vt in reg.findall("ViewTransform"):
            values = _numbers(_text(vt, "affine"))
            if len(values) != 12:
                return None
            out.append((_text(vt, "Name"),
                        np.vstack([np.reshape(values, (3, 4)), [0, 0, 0, 1]])))
        return out

    def _registrations(self) -> dict:
        """{(timepoint, setup): its ViewRegistration}, the first listed for a
        view; built once (an image's position looks up each of its views, and
        a BigStitcher project lists thousands)."""
        if getattr(self, "_by_view", None) is None:
            by_view = {}
            regs = self.root.find("ViewRegistrations")
            for reg in regs.findall("ViewRegistration") if regs is not None else []:
                key = (int(reg.get("timepoint", -1)), int(reg.get("setup", -1)))
                by_view.setdefault(key, reg)
            self._by_view = by_view
        return self._by_view

    def split(self, timepoint: int, setup: int) -> Optional[tuple]:
        """The view's transforms in two parts, each composed into one 4 x 4
        (pixel -> global coordinates): (nominal, placed, registered).
        *nominal* is the run of nominal transforms at the end of the list
        (applied first); *placed* says whether it places the view anywhere (a
        BigStitcher "calibration" alone, without a translation, only scales).
        *registered* is what is listed before the run (stitching, ICP, bead
        registration: estimated from the content, applied after the nominal
        run), None when nothing is.  None when the XML has no transforms for
        the view, or one is malformed."""
        listed = self.transforms(timepoint, setup)
        if listed is None:
            return None
        nominal, placed, n = np.eye(4), False, len(listed)
        for name, matrix in reversed(listed):
            if name is not None and name.lower() not in NOMINAL_TRANSFORMS:
                break
            nominal = matrix @ nominal
            placed = (placed or name is None or name.lower() != "calibration"
                      or bool(np.any(matrix[:3, 3])))
            n -= 1
        registered = None
        for _, matrix in listed[:n]:
            registered = matrix if registered is None else registered @ matrix
        return nominal, placed, registered

    def registration(self, timepoint: int, setup: int) -> Optional[np.ndarray]:
        """The view's NOMINAL placement (pixel -> global coordinates), 4 x 4:
        the run of nominal transforms at the end of the list (applied first),
        composed.  What is listed before it (stitching, ICP, bead
        registration) is a registration estimated from the content: not a
        position (pending history, docs/PROCESSED.md).  None when the XML has
        no transforms for the view, or places it nowhere (``split``)."""
        parts = self.split(timepoint, setup)
        return parts[0] if parts is not None and parts[1] else None


class _RustXml(_Xml):
    """``_Xml`` on the Rust model (Workplan RP6, decision MR-17; the default since the speed
    session: ``MICRO_READER_BDV=rust``): ``micro_reader_core.bdv_xml`` reads the SpimData
    XML; each part's refusal is raised when that part is asked for, as ``_Xml`` does. The
    transforms are composed here (``split``), as before."""

    def __init__(self, path: str, core):               # noqa: D107 - the model's XML
        self.path = path
        try:
            self._m = core.bdv_xml(path)
        except ValueError as exc:
            from . import _rust_error
            raise _rust_error.error(exc) from None
        self.format, self.base = self._m["format"], self._m["base"]

    def _part(self, key: str):
        value = self._m[key]
        if value[0] == "error":
            raise (UnsupportedFormatError if value[1] == "unsupported" else CorruptFileError)(value[2])
        return value[1]

    def pixel_files(self) -> list:
        files = list(self._part("pixel_files"))
        self.missing_files = list(self._m["missing_files"])
        return files

    def setups(self) -> list:
        out = []
        for m in self._part("setups"):
            s = _Setup.__new__(_Setup)
            s.id, s.name = int(m["id"]), m["name"]
            s.size = tuple(int(v) for v in m["size"]) if m["size"] is not None else None
            s.unit, s.voxel = m["unit"], [float(v) for v in m["voxel"]]
            s.attributes = {t: int(v) for t, v in m["attributes"]}
            out.append(s)
        return out

    def attribute_names(self) -> dict:
        return {name: {int(k): v for k, v in names} for name, names in self._m["attribute_names"]}

    def timepoints(self) -> list:
        return [int(t) for t in self._part("timepoints")]

    def missing(self) -> set:
        return {(int(t), int(s)) for t, s in self._part("missing")}

    def transforms(self, timepoint: int, setup: int) -> Optional[list]:
        listed = self._part("registrations").get((timepoint, setup))
        if listed is None:
            return None
        return [(name, np.vstack([np.reshape(values, (3, 4)), [0, 0, 0, 1]])) for name, values in listed]


def _xml(path: str) -> _Xml:
    """The XML on the route the switch picks."""
    if _routes.rust("BDV"):
        try:
            import micro_reader_core as core
        except ImportError:
            core = None
        if core is not None and hasattr(core, "bdv_xml"):
            return _RustXml(path, core)
    return _Xml(path)


# -- images ---------------------------------------------------------------------

def _cells(timepoint: int, setup: int, level: int) -> str:
    return f"t{timepoint:05d}/s{setup:02d}/{level}/cells"


class _BdvImage(Image):
    """One tile / view / illumination at one level: time points x channels."""

    def __init__(self, position: int, name: str, index: dict, datasets: list, shape: tuple,
                 dtype, view, reader: _hdf5.ChunkReader, key, metadata_of, members: set):
        self._datasets = datasets               # [t][c] -> h5py dataset or None (missing)
        self._view = view
        self._reader = reader
        self._key = key
        self._metadata_of = metadata_of
        self._members = members
        self._closed = False
        present = next((ds for row in datasets for ds in row if ds is not None), None)
        chunks = present.chunks if present is not None else None
        super().__init__(position, "tczyx", shape, dtype, name=name,
                         read_unit=(1, 1, *chunks) if chunks else None, index=index)

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this BigDataViewer image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        ts, cs, zs, ys, xs = block
        out = np.zeros(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        read, jobs = 0, []
        for t in range(ts.start, ts.stop):
            for c in range(cs.start, cs.stop):
                ds = self._datasets[t][c]
                if ds is None:
                    continue                     # a missing view: zeros
                read += self._reader.plan((self._key, t, c), ds, (zs, ys, xs),
                                          out[t - ts.start, c - cs.start], jobs, view=self._view)
        return out, read + self._reader.run(jobs)

    def _read_metadata(self):
        return self._metadata_of(self)

    def _member_paths(self) -> set:
        return set(self._members)

    def close(self) -> None:
        self._closed = True


class _BdvMosaic(Mosaic):
    """The tiles of one angle / illumination at one level on one canvas
    (``tiles="mosaic"``); its metadata is the first tile's, placed at the canvas
    corner."""

    def __init__(self, position, tiles, name, index, corner: dict, members: set):
        super().__init__(position, tiles, name, index)
        self._corner = corner                     # axis -> Quantity of the canvas corner
        self._members = members
        self._own_name = None

    def _read_metadata(self):
        from dataclasses import replace
        md = self._tiles[0][0].metadata
        return replace(md, position={**md.position, **self._corner})

    def _member_paths(self) -> set:
        return set(self._members)


class _PlacedViews:
    """The placement of a mosaic: its canvas corner, a position in ``GLOBAL``
    and no edge (the tiles' registrations do not carry over to the canvas)."""

    def __init__(self, position: dict):
        self._placement = _Placement(position)

    def placement(self) -> "_Placement":
        return self._placement


def _groups_of_tiles(pyramids: list) -> dict:
    """Tile pyramids grouped by their index without the tile (one mosaic each)."""
    groups: dict = {}
    for pyramid in pyramids:
        key = tuple((k, v) for k, v in pyramid[0].index.items() if k != "tile")
        groups.setdefault(key, []).append(pyramid)
    return groups


def _mosaic_refusal(members: list, what: str) -> Optional[str]:
    """Why the tile pyramids *members* cannot be one mosaic (``_mosaics``), or None.
    From the XML alone: the summary's hint asks it too (File._mosaic_levels, MR28)."""
    placed = [pyramid[0]._views.placement().position for pyramid in members]
    if any(not {"x", "y"} <= set(position) for position in placed):
        return (f"{what}: a tile has no position on the acquisition grid (its views turn, "
                f"shear or mirror, or disagree): read the tiles with tiles='separate'")
    for axis in sorted(set().union(*placed) - {"x", "y"}):
        values = {round(position[axis].to(placed[0][axis].unit).value, 9)
                  for position in placed if axis in position}
        if len(values) > 1 or any(axis not in position for position in placed):
            return (f"{what}: the tiles lie apart along {axis} ({sorted(values)}); a mosaic "
                    f"places tiles in y and x only: read them with tiles='separate'")
    sizes = [pyramid[0].metadata.pixel_sizes for pyramid in members]
    unit = placed[0]["x"].unit
    for axis in "yx":
        if any(axis not in size for size in sizes):
            return f"{what}: a tile has no pixel size along {axis}"
        values = {round(size[axis].to(unit).value, 12) for size in sizes}
        if len(values) != 1:
            return f"{what}: the tiles' pixel sizes along {axis} differ ({sorted(values)})"
    if len({len(pyramid) for pyramid in members}) != 1:
        return (f"{what}: the tiles store different numbers of levels "
                f"{sorted({len(p) for p in members})}")
    return None


def _mosaics(pyramids: list, where: str) -> list:
    """Each angle / illumination's tile pyramids as one pyramid of mosaics: every
    level's tiles at their nominal positions (``_place``), in pixels of that level
    from the canvas corner, rounded to whole pixels (as LIF tile scans are); drawn in
    tile order, the later on top.  Refused (UnsupportedFormatError, naming why) when a
    tile has no position along y and x, the tiles lie apart along another axis (the
    canvas is a y / x plane), or their pixel sizes or numbers of levels differ."""
    groups = _groups_of_tiles(pyramids)
    out = []
    for key, members in groups.items():
        members.sort(key=lambda pyramid: pyramid[0].index["tile"])
        label = " ".join(f"{k} {v}" for k, v in key if k != "series")
        what = f"{where}: tiles='mosaic'{f' ({label})' if label else ''}"
        refused = _mosaic_refusal(members, what)
        if refused is not None:
            raise UnsupportedFormatError(refused)
        placed = [pyramid[0]._views.placement().position for pyramid in members]
        sizes = [pyramid[0].metadata.pixel_sizes for pyramid in members]
        unit = placed[0]["x"].unit
        steps = [{round(size[axis].to(unit).value, 12) for size in sizes}.pop() for axis in "yx"]
        y0 = min(position["y"].to(unit).value for position in placed)
        x0 = min(position["x"].to(unit).value for position in placed)
        offsets = [((position["y"].to(unit).value - y0) / steps[0],
                    (position["x"].to(unit).value - x0) / steps[1]) for position in placed]
        corner = {"y": Quantity(y0, unit), "x": Quantity(x0, unit)}
        views = _PlacedViews({**placed[0], **corner})
        files = set().union(*(pyramid[0]._member_paths() for pyramid in members))
        mosaic_pyramid = []
        for level in range(len(members[0])):
            canvas = []
            for pyramid, (dy, dx) in zip(members, offsets):
                base, image = pyramid[0], pyramid[level]
                fy = base.shape[-2] / image.shape[-2]          # this level's downsampling
                fx = base.shape[-1] / image.shape[-1]
                canvas.append((image, round(dy / fy), round(dx / fx)))
            first = members[0][level]
            index = {k: v for k, v in first.index.items() if k != "tile"}
            name = f"{where} {label}".strip()
            mosaic = _BdvMosaic(0, canvas, name, index, corner, files)
            mosaic._views = views
            mosaic_pyramid.append(mosaic)
        for mosaic in mosaic_pyramid:
            mosaic._resolutions = mosaic_pyramid
        out.append(mosaic_pyramid)
    return out


def _pixel_type(datasets, declared: set, where: str):
    """(dtype the image has, view to apply to the stored values or None).
    bdv-core (Hdf5ImageLoader): a setup group's ``dataType`` attribute names the
    type; without it the file is of the original format, which stores
    unsigned 16-bit pixels as signed 16-bit data."""
    stored = {ds.dtype for ds in datasets}
    if len(stored) != 1 or len(declared) > 1:
        raise UnsupportedFormatError(f"{where}: views of one image differ in type "
                                     f"{sorted(map(str, stored | declared))}")
    dtype = stored.pop()
    name = next(iter(declared), None)
    if name is not None:
        try:
            want = np.dtype(name)
        except TypeError:
            raise UnsupportedFormatError(f"{where}: BigDataViewer dataType {name!r}") from None
        if want.itemsize != dtype.itemsize or want.kind not in "iuf":
            raise CorruptFileError(f"{where}: dataType {name!r} but the data is {dtype}")
        if want.kind == dtype.kind:
            return dtype.newbyteorder("="), None
        view = want.newbyteorder(dtype.byteorder)
        return view.newbyteorder("="), view
    if dtype.kind == "i" and dtype.itemsize == 2:             # original format: uint16 as int16
        view = _hdf5.unsigned(dtype)
        return view.newbyteorder("="), view
    return dtype.newbyteorder("="), None


def _data_type(h5, setup: int) -> Optional[str]:
    """A setup's ``dataType`` attribute (bdv-core 10.4.6 and later), or None."""
    group = h5.get(f"s{setup:02d}")
    return _hdf5.attr_text(group.attrs, "dataType") if group is not None else None


def _dataset(h5, name: str):
    """The dataset *name*, or None when it is not there -- also when it is an
    external link (partitioned files) to a file that is missing."""
    try:
        return h5[name] if name in h5 else None
    except (KeyError, OSError):
        return None


def _levels(h5, setup: int) -> int:
    name = f"s{setup:02d}/resolutions"
    return int(h5[name].shape[0]) if name in h5 else 1


class _Group:
    """The view setups of one image: one per channel."""

    def __init__(self, key: tuple, setups: list):
        self.key = key
        self.setups = setups


def _build(h5, path: str, xml: Optional[_Xml], resolutions: str, tiles: str,
           reader: _hdf5.ChunkReader, members: set) -> list:
    """The images of a BigDataViewer dataset (``xml`` None: the HDF5 file alone)."""
    where = os.path.basename(xml.path if xml else path)
    if xml is not None:
        setups = xml.setups()
        timepoints = xml.timepoints()
        missing = xml.missing()
        names = xml.attribute_names()
    else:
        # a setup behind a broken link is no setup (h5py: KeyError), as in classify
        ids = sorted(int(n[1:]) for n in h5 if _hdf5.SETUP.match(n)
                     and hasattr(h5.get(n), "keys") and "resolutions" in h5.get(n))
        setups = []
        for i in ids:
            s = _Setup.__new__(_Setup)
            s.id, s.name, s.size, s.unit, s.voxel = i, None, None, None, []
            s.attributes = {"sequence": i}
            setups.append(s)
        timepoints = sorted(int(n[1:]) for n in h5 if _hdf5.TIMEPOINT.match(n))
        missing, names = set(), {}
    if not setups or not timepoints:
        raise CorruptFileError(f"{where}: no view setups or no time points")

    # images: setups grouped by their non-channel attributes; channels stacked
    if xml is not None:
        dims = [a for a in ATTRIBUTE_INDEX if len({s.attributes.get(a, 0) for s in setups}) > 1]
        groups: dict = {}
        for s in setups:
            groups.setdefault(tuple(s.attributes.get(a, 0) for a in dims), []).append(s)
        for members_ in groups.values():
            members_.sort(key=lambda s: (s.attributes.get("channel", 0), s.id))
        if any(len({s.attributes.get("channel", 0) for s in m}) != len(m) for m in groups.values()):
            # setups that no attribute micro-reader knows tells apart (an old XML
            # without attributes: setups named "Angle 0", "Angle 60" -- a name is
            # no evidence): each setup is an image of its own, index "sequence"
            for s in setups:
                s.attributes["sequence"] = s.id
            dims = dims + ["sequence"]
            groups = {}
            for s in setups:
                groups.setdefault(tuple(s.attributes.get(a, 0) for a in dims), []).append(s)
        index_names = [ATTRIBUTE_INDEX.get(a, a) for a in dims]
        ranks = {a: sorted({s.attributes.get(a, 0) for s in setups}) for a in dims}
    else:
        dims, index_names, ranks = ["sequence"], ["sequence"], {"sequence": [s.id for s in setups]}
        groups = {(s.id,): [s] for s in setups}
    absent = []
    images_by_level = []
    for g, (gkey, group) in enumerate(sorted(groups.items())):
        index = {"series": 0}
        index.update({name: ranks[a].index(v) for name, a, v in zip(index_names, dims, gkey)})
        n_levels = {_levels(h5, s.id) for s in group}
        if len(n_levels) != 1:
            raise UnsupportedFormatError(f"{where}: the channels of {index} store "
                                         f"different numbers of levels {sorted(n_levels)}")
        views = _Views(xml, group, timepoints, missing)
        pyramid = []
        for level in range(n_levels.pop()):
            datasets = []
            for tp in timepoints:
                row = []
                for s in group:
                    name = _cells(tp, s.id, level)
                    ds = _dataset(h5, name) if (tp, s.id) not in missing else None
                    if ds is None and level == 0 and (tp, s.id) not in missing:
                        absent.append(name)
                    row.append(ds)
                datasets.append(row)
            present = [ds for row in datasets for ds in row if ds is not None]
            if not present:
                break                            # nothing stored at this level
            shapes = {ds.shape for ds in present}
            if len(shapes) != 1 or len(next(iter(shapes))) != 3:
                raise UnsupportedFormatError(f"{where}: the views of {index} at level {level} "
                                             f"have different shapes {sorted(shapes)}")
            zyx = shapes.pop()
            if level == 0 and xml is not None:
                sizes = {s.size for s in group if s.size}
                if sizes and sizes != {zyx}:
                    raise CorruptFileError(f"{where}: view setup size {sorted(sizes)} (z, y, x) "
                                           f"but the HDF5 data is {zyx}")
            declared = {d for d in (_data_type(h5, s.id) for s in group) if d}
            dtype, view = _pixel_type(present, declared, where)
            label = " ".join(f"{a} {v}" for a, v in zip(dims, gkey))
            name = f"{where} {label}".strip()
            level_index = dict(index, resolution=level) if (level or resolutions == "all") else dict(index)
            image = _BdvImage(0, name, level_index, datasets, (len(timepoints), len(group), *zyx),
                              dtype, view, reader, (g, level),
                              lambda im, views=views: _metadata(views, names, im),
                              members)
            image._views = views
            pyramid.append(image)
        if not pyramid:
            continue
        # the setup's own <name> (rule 2 of the image names: "Angle 45", "Fused"), when
        # every setup of the image (its channels) gives the same one (review cycle 1,
        # N-28: they were "view 7"); setups of one image named apart name no image, and
        # a name that is the setup's id ("0", BigStitcher's) says nothing, as for channels
        given = {s.name for s in group}
        own = given.pop() if len(given) == 1 else None
        if own is not None and own.strip() == str(group[0].id):
            own = None
        for image in pyramid:
            image._resolutions = pyramid
            image._own_name = own
        images_by_level.append(pyramid)
    if tiles == "mosaic" and "tile" in index_names and images_by_level:
        images_by_level = _mosaics(images_by_level, where)
    lost = getattr(xml, "missing_files", [])
    lost_text = (f"; {len(lost)} of the partition files the XML lists are missing (e.g. "
                 f"{lost[0]!r})" if lost else "")
    if absent and images_by_level:
        warnings.warn(MissingImagesWarning(
            f"{where}: {len(absent)} views are neither stored nor listed as missing (e.g. "
            f"{absent[0]!r}): read as zeros{lost_text}"), stacklevel=4)
    if not images_by_level:
        raise CorruptFileError(f"{where}: no view is stored in the HDF5 file{lost_text}")
    listed = resolutions == "all"
    images = [im for pyramid in images_by_level for im in (pyramid if listed else pyramid[:1])]
    for n, image in enumerate(images):
        image._position = n
    return images


def _pixel_sizes(setup: _Setup) -> dict:
    """A view setup's voxel size, {axis: Quantity}; an axis without a size
    or a known unit left out.  In the unit ``pixel`` (BigStitcher's for uncalibrated
    data) a size is relative, z five times x, and is kept in that unit unless all are 1."""
    if str(setup.unit).strip().lower() in ("pixel", "pixels"):
        given = {axis: float(v) for axis, v in zip("xyz", setup.voxel) if v}
        return {} if set(given.values()) <= {1.0} else \
            {axis: Quantity(v, "pixel") for axis, v in given.items()}
    sizes = {}
    for axis, value in zip("xyz", setup.voxel):
        q = quantity(value, setup.unit)
        if q is not None:
            sizes[axis] = q
    return sizes


def _scales_and_shifts(matrix: np.ndarray) -> bool:
    """Whether a placement only scales, by positive factors, and shifts: no
    rotation, shear or mirror (those are affine edges, not positions)."""
    linear = matrix[:3, :3]
    diagonal = np.diag(linear)
    return bool(np.allclose(linear, np.diag(diagonal)) and np.all(diagonal > 0))


def _same(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> bool:
    """Whether two placements agree (``SAME_PLACEMENT``); None only with None."""
    if a is None or b is None:
        return a is b
    return bool(np.allclose(a, b, rtol=SAME_PLACEMENT, atol=SAME_PLACEMENT))


def _shift(vector) -> np.ndarray:
    out = np.eye(4)
    out[:3, 3] = vector
    return out


def _lengths(linear: np.ndarray, sizes: dict) -> Optional[np.ndarray]:
    """How long one unit of BigDataViewer's global space is along x, y and z,
    in the image's voxel unit.  One pixel step along axis k is the voxel size
    v_k long and moves by column k of the nominal placement's linear part, in
    global units.  A placement that only scales gives each axis its own
    length, v_k / |s_k| (the rule positions use).  One that turns or shears
    mixes the axes, so the three lengths must agree (``ISOTROPIC``); their
    mean is used.  None when a voxel size is missing, the units differ, the
    placement is singular or the lengths disagree: then no edge can say
    where the image is in the image's units."""
    if set(sizes) != set("xyz") or len({q.unit for q in sizes.values()}) != 1:
        return None
    voxel = np.array([sizes[a].value for a in "xyz"], dtype=float)
    diagonal = bool(np.allclose(linear, np.diag(np.diag(linear))))
    steps = np.abs(np.diag(linear)) if diagonal else np.linalg.norm(linear, axis=0)
    if np.any(steps <= 0) or abs(np.linalg.det(linear)) <= SINGULAR * np.prod(steps):
        return None
    lengths = voxel / steps
    if diagonal:
        return lengths
    if lengths.max() - lengths.min() > ISOTROPIC * lengths.max():
        return None
    return np.full(3, lengths.mean())


class _Placement:
    """Where an image's views put it (plan 4.8, 9.16), from the XML alone.

    *position*: {axis: Quantity} in ``GLOBAL``, for a nominal placement that
    only scales and shifts.  *nominal*: the edge from the image into
    ``GLOBAL`` for a nominal placement that turns, shears or mirrors (then
    there is no position).  *registered*: the edge from the image into
    ``REGISTERED``: the nominal placement, then the registration (the
    estimated part).  Each edge is a 4 x 4 matrix over x, y, z, or None.  It
    maps the image's coordinates (pixel index times voxel size, plus the
    position when there is one, plan 3.21) into the global space, in the
    image's voxel unit."""

    __slots__ = ("position", "nominal", "registered")

    def __init__(self, position: Optional[dict] = None, nominal: Optional[np.ndarray] = None,
                 registered: Optional[np.ndarray] = None):
        self.position = position or {}
        self.nominal = nominal
        self.registered = registered


#: an image its views place nowhere
NOWHERE = _Placement()


def _place(xml: Optional[_Xml], group: list, timepoints: list, missing: set) -> _Placement:
    """Where the views of an image put it.  An image holds every time point
    of each of its channels, so its views (views listed as missing aside)
    must share one nominal placement (``_Xml.split``), or it is placed
    nowhere: one position or edge cannot hold for all of them.  The
    registered edge also needs one shared registration.  A stored view
    without transforms leaves the image unplaced.

    - a nominal placement that only scales, by positive factors, and shifts:
      the position of the first pixel (the shift, in pixels of the scale,
      times the voxel size);
    - one that turns, shears or mirrors: no position, an edge into
      ``GLOBAL`` (``_lengths`` gives the global space the image's unit);
    - a registration listed before the nominal run: an edge into
      ``REGISTERED``, also when the nominal run places the view nowhere (a
      calibration alone, as bead-registered angles have).

    Reads only the XML, so the file declares its systems and edges without
    reading any image's metadata."""
    if xml is None:
        return NOWHERE
    first, one_registration = None, True
    for tp in timepoints:
        for s in group:
            if (tp, s.id) in missing:
                continue
            parts = xml.split(tp, s.id)
            if parts is None:
                return NOWHERE
            if first is None:
                first = parts
            elif parts[1] != first[1] or not _same(parts[0], first[0]):
                return NOWHERE
            elif not _same(parts[2], first[2]):
                one_registration = False
    if first is None:
        return NOWHERE
    nominal, placed, registered = first
    sizes = _pixel_sizes(group[0])
    position = {}
    if placed and sizes and _scales_and_shifts(nominal):
        for k, axis in enumerate("xyz"):
            q = sizes.get(axis)
            if q is not None:
                position[axis] = Quantity(float(nominal[k, 3] * q.value / nominal[k, k]), q.unit)
    lengths = _lengths(nominal[:3, :3], sizes)
    if lengths is None:
        return _Placement(position)
    to_image_unit = np.diag([*lengths, 1.0])
    to_pixels = np.diag([*(1 / sizes[a].value for a in "xyz"), 1.0])
    if position:                             # an edge starts at the image as placed (3.21)
        to_pixels = to_pixels @ _shift([-position[a].value for a in "xyz"])
    edge = to_image_unit @ nominal @ to_pixels if placed and not position else None
    if registered is not None and one_registration:
        return _Placement(position, edge, to_image_unit @ registered @ nominal @ to_pixels)
    return _Placement(position, edge)


class _Views:
    """The stored views of one image and where they put it (``_place``),
    worked out once, when the declaration or the image's metadata first
    asks."""

    def __init__(self, xml: Optional[_Xml], group: list, timepoints: list, missing: set):
        self.xml, self.group, self.timepoints, self.missing = xml, group, timepoints, missing
        self._placement = None

    def placement(self) -> _Placement:
        if self._placement is None:
            self._placement = _place(self.xml, self.group, self.timepoints, self.missing)
        return self._placement


def _edge(matrix: np.ndarray, axes: str, key: tuple, output: str) -> Optional[Transformation]:
    """An edge of ``_Placement`` as a ``Transformation`` from the image
    (*key*, its own system) into the system *output*, over the image's
    *axes* in their order, the same names in the same order on both sides
    (NGFF 0.6: an affine is an M x (N + 1) matrix, rows and columns in the
    systems' axis order, the shift last).  Axes other than x, y and z keep
    their values.  An edge whose linear part is the identity is a
    ``translation``.  An x, y or z axis the image does not have (dropped by
    ``open(squeeze=...)``) is at 0: its column drops, and its row must map
    the image to 0 too, or the edge cannot be written over the image's axes
    (None)."""
    for k, axis in enumerate("xyz"):
        if axis not in axes:
            kept = [j for j, other in enumerate("xyz") if other in axes] + [3]
            if not np.allclose(matrix[k, kept], 0, rtol=0, atol=SAME_PLACEMENT):
                return None
    rows = []
    for axis in axes:
        if axis in "xyz":
            k = "xyz".index(axis)
            row = [matrix[k, "xyz".index(b)] if b in "xyz" else 0.0 for b in axes] + [matrix[k, 3]]
        else:
            row = [1.0 if b == axis else 0.0 for b in axes] + [0.0]
        rows.append([float(v) + 0.0 for v in row])           # + 0.0: no -0.0
    n = len(axes)
    if np.allclose([row[:n] for row in rows], np.eye(n), rtol=0, atol=IDENTITY):
        return Transformation("translation", key, output, {"translation": [row[n] for row in rows]})
    return Transformation("affine", key, output, {"affine": rows})


def _metadata(views: _Views, names: dict, image) -> Metadata:
    """Pixel sizes (the first channel's voxel size), channel names (the
    ``channel`` attribute's names) and the position of the first pixel in
    ``GLOBAL`` (``_place``)."""
    group = views.group
    if views.xml is None:
        return Metadata.unknown(len(group))
    sizes = _pixel_sizes(group[0])
    channel_names = names.get("channel", {})
    channels = []
    for s in group:
        channel = s.attributes.get("channel")
        name = channel_names.get(channel)           # an id for a name says nothing
        channels.append(Channel(name=None if name == str(channel) else name))
    channels = tuple(channels)
    position = views.placement().position
    return Metadata(pixel_sizes=sizes, position=position, channels=channels,
                    coordinate_system=GLOBAL if position else None)


class _BdvFile(File):
    backend = NAME

    def __init__(self, path, images, h5, reader, fmt):
        self.format = fmt
        super().__init__(path, images)
        self._h5 = h5
        self._reader = reader
        # kept from the native images, by image key: open(axes=...) replaces
        # self.images, and every level of an image shares its views
        self._views = {}
        for image in images:
            self._views.setdefault(image_key(image), image._views)

    def _mosaic_levels(self, series: int, images: list):
        # the same checks as tiles="mosaic" (_mosaic_refusal), on the native images
        pyramids = [list(getattr(image, "source", image).resolutions) for image in images]
        for members in _groups_of_tiles(pyramids).values():
            if len(members) > 1 and _mosaic_refusal(members, "") is not None:
                return None
        return 0

    def _declare_coordinate_systems(self):
        # BigDataViewer's global space (plan 4.8), when an image is placed in
        # it or has an edge into it, then its registered twin (3.7, 9.16);
        # from the XML alone
        placements = [views.placement() for views in self._views.values()]
        systems = []
        if any(p.position or p.nominal is not None for p in placements):
            systems.append(CoordinateSystem(GLOBAL))
        if any(p.registered is not None for p in placements):
            systems.append(CoordinateSystem(REGISTERED, estimated=True))
        return tuple(systems)

    def _declare_coordinate_transformations(self):
        # one edge per image into each system, over the image's axes as they
        # are now (after open(axes=...)); levels share their image's edges
        edges, seen = [], set()
        for image in self.images:
            key = image_key(image)
            if key in seen or key not in self._views:
                continue
            seen.add(key)
            placement = self._views[key].placement()
            for matrix, system in ((placement.nominal, GLOBAL), (placement.registered, REGISTERED)):
                if matrix is None:
                    continue
                edge = _edge(matrix, image.axes, key, system)
                if edge is None:
                    warnings.warn(UserWarning(
                        f"{self.path}: {image.name!r} has no edge into {system!r}: its views "
                        f"leave the plane its axes {image.axes!r} keep (open it with x, y and z, "
                        "e.g. squeeze=False, for the edge)"), stacklevel=3)
                else:
                    edges.append(edge)
        return tuple(edges)

    def close(self) -> None:
        super().close()
        self._reader.close()
        self._h5.close()


def open(path: str, tiles: str = "separate", resolutions: str = "base"):  # noqa: A001 - backend protocol
    from .. import _routes
    if _routes.rust("HDF5"):
        # the model in Rust (Workplan MR5, MR56): no h5py. Reads with the engine switched
        # off go to the Python route's tiles (a mosaic reads its tiles)
        from . import _h5_model
        if _h5_model.available():
            return _h5_model.open(path, NAME, tiles, resolutions, lambda: open_python(path, "separate", resolutions))
    return open_python(path, tiles, resolutions)


def open_python(path: str, tiles: str = "separate", resolutions: str = "base") -> _BdvFile:
    """The dataset on the Python route (h5py): the reference in tests."""
    h5py = _hdf5.h5py_module("reading BigDataViewer files")
    xml = None
    if path.lower().endswith(".xml"):
        xml = _xml(path)
        files = xml.pixel_files()
        h5_path = files[0]
        members = set(files)
    else:
        h5_path, members = path, set()
        others = naming_xmls(path)
        hint = (f"open one of the XMLs naming it, {', '.join(repr(n) for n in others)}, for them"
                if others else "open the dataset's .xml for them")
        warnings.warn(CompositeWarning(
            f"{path!r}: a BigDataViewer HDF5 file without the XML of its name: its view "
            f"setups are read as the 'sequence' index, without pixel sizes or channel names "
            f"({hint})"), stacklevel=4)
    try:
        h5 = h5py.File(h5_path, "r")
    except OSError as exc:
        raise CorruptFileError(f"{h5_path!r}: {exc}") from exc
    reader = _hdf5.ChunkReader(h5_path)
    try:
        images = _build(h5, path, xml, resolutions, tiles, reader, members)
        if not images:
            raise CorruptFileError(f"{path!r}: no view is stored in {h5_path!r}")
    except BaseException:
        reader.close()
        h5.close()
        raise
    return _BdvFile(path, images, h5, reader, "bdv-xml" if xml is not None else "bdv-hdf5")
