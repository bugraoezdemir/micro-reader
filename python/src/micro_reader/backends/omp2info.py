"""Olympus / Evident FluoView multi-area tiling sets: the ``.omp2info`` index
(docs/COMPOSITE.md, OIR; relation "pointed, index only").

FluoView's multi-area time-lapse protocol (XML root ``matl:properties``) names
the files of a tiling acquisition: the overview map (``matl:map/matl:image``)
and, per group (``matl:group``, a mosaic region), every tile
(``matl:area/matl:image``) with its place ``xIndex`` / ``yIndex`` on a grid of
``numOfXAreas`` x ``numOfYAreas`` areas of ``areaWidth`` x ``areaHeight``
from ``areaLeft`` / ``areaTop`` (nm, stage coordinates).  The tiles are OIR
files that store no x / y stage position themselves: the index is the only
record of where they go.

- One image per tile (``tiles="separate"``), index ``series`` (the group) and
  ``tile`` (its place in the index), read from its own file (opened when first
  read); its metadata is the tile file's, with the position from the index
  (the first pixel's centre: ``areaLeft + xIndex * step`` plus half a pixel;
  y likewise).  Positions are nominal (the protocol's grid), not registered.
  Every position, of every group, is in the one coordinate system ``stage``
  (plan 4.10): ``areaLeft`` / ``areaTop`` are stage coordinates for all the
  groups of a protocol (the one sample has one group).  A tile file without
  a pixel size has no position (and no system).  A plain OIR opened alone has
  no position (plan 4.12).
- The grid step is ``areaWidth * (1 - overlap / 200)``: the protocol's
  ``overlap`` (``matl:stage/matl:overlap``, %) shared by the two tiles of a
  seam.  **Derived from one sample only** (ome-zenodo-13680725, 25 tiles of
  512 px, overlap 10 %; plan check 4.19, closed 2026-10-20 as "one sample": no
  second sample was found locally, on the OME downloads, on Zenodo or on the
  BioImage Archive).  Check it again when a second sample turns up.  On that
  sample ``areaWidth`` is exactly a tile's field (512 px), and the rule's
  486.4 px is short in both axes: FluoView's own stitched image holds the 25
  tiles pixel for pixel at a fitted step of 490.4 px along ``xIndex`` and
  488.4 along ``yIndex`` (rms 1.3 / 1.1 px, the grid turned by -0.3 deg), and
  the seams between neighbours match at a median 492 px.  So the positions
  fall short by 2-6 px per grid step (24-34 px at the sample's last column); a
  step of the whole field (512) or of the full overlap (460.8) is off by 20-31
  px per tile.  The stitched image's size (3554 x 2540 = 6 x 507 + 512 by
  4 x 507 + 512) is no guide to the step: its content sits on the ~490 px grid
  inside an empty margin.  The rule may not hold for other objectives,
  overlaps or FluoView versions.
- ``tiles="mosaic"``: one image per group, the tiles placed at those positions
  on one canvas (``_mosaic.Mosaic``: fusion "overwrite", later tile on top;
  areas without a tile read as 0).
- The instrument's stitched result (``Stitch_<area>_<group>``) is not named by
  the index; it is an image of its own (derived, registered).
- Missing tile files: a ``MissingImagesWarning``, the others read; none: an
  error.  ``group_files``: the tiles are the members, the map (its ``.oir`` and
  ``.hdf5``) a side file.
"""
from __future__ import annotations

import os
import threading
import warnings
import xml.etree.ElementTree as ET
from dataclasses import replace

from .. import _routes
from .. import _parts
from .._base import File, Image
from .._errors import CorruptFileError, MissingImagesWarning, UnsupportedFormatError
from .._metadata import quantity
from .._mosaic import Mosaic
from .._spatial import CoordinateSystem, system_id
from . import _rules

NAME = "omp2info"
#: the index file of a set: a folder holding it opens it (docs/COMPOSITE.md)
SET_INDEX = True
MATL = "{http://www.olympus.co.jp/hpf/protocol/matl/model/matl}"
#: the coordinate system of every position: the protocol's stage, all groups (plan 4.10)
STAGE = system_id("stage")


@_rules.rule
def sniff(head: bytes, path: str) -> bool:
    return b"<matl:properties" in head


@_rules.rule
def may_index(name: str) -> bool:
    """``group_files``' cheap test (reads nothing)."""
    return name.lower().endswith(".omp2info")


def _number(text, tag: str, where: str) -> float:
    """The number *text* of ``matl:<tag>`` (None: the element is missing)."""
    try:
        return float(text)
    except (TypeError, ValueError):
        raise CorruptFileError(f"{where}: no number in matl:{tag} ({text!r})") from None


#: the numbers of a group's ``matl:areaInfo``
AREA_INFO = ("areaLeft", "areaTop", "areaWidth", "areaHeight")


def _index(path: str) -> dict:
    """The index's texts: {"map", "overlap", "groups": [{"areas": [(image, xIndex,
    yIndex)], "info": {areaLeft, ...} or None}]} -- from ElementTree, or from Rust
    (``micro_reader_core.omp2info_index``) with ``MICRO_READER_OIR=rust``; one logic
    makes the set from them."""
    if _routes.rust("OIR"):
        try:
            import micro_reader_core as core
        except ImportError:
            core = None
        if core is not None and hasattr(core, "omp2info_index"):
            try:
                return core.omp2info_index(path)
            except ValueError as exc:
                raise CorruptFileError(f"{path!r}: {exc}") from None
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise CorruptFileError(f"{path!r}: not readable XML ({exc})") from None
    groups = []
    for group in root.iter(MATL + "group"):
        info = group.find(MATL + "areaInfo")
        groups.append({
            "areas": [((a.findtext(MATL + "image") or "").strip(), a.findtext(MATL + "xIndex"),
                       a.findtext(MATL + "yIndex")) for a in group.findall(MATL + "area")],
            "info": None if info is None else {k: info.findtext(MATL + k) for k in AREA_INFO}})
    return {"map": (root.findtext(f"{MATL}map/{MATL}image") or "").strip() or None,
            "overlap": root.findtext(f"{MATL}stage/{MATL}overlap"), "groups": groups}


def _set(path: str) -> dict:
    """The tiling set: {"map", "missing" [names not found], "groups": [{"tiles": [(name,
    xIndex, yIndex, corner (x, y) nm, found path or None)], "step": (x, y) nm}]} -- from
    Rust (``micro_reader_core.omp2info_set``, decision MR-17) with ``MICRO_READER_OIR=rust``,
    else from the index's texts here. A step is an area's size times ``1 - overlap /
    200``: half the overlap per seam."""
    if _routes.rust("OIR"):
        try:
            import micro_reader_core as core
        except ImportError:
            core = None
        if core is not None and hasattr(core, "omp2info_set"):
            try:
                return core.omp2info_set(path)
            except ValueError as exc:
                raise CorruptFileError(str(exc)) from None      # the model names the file
    where = os.path.basename(path)
    index = _index(path)
    folder = os.path.dirname(os.path.abspath(path))
    groups = []
    for group in index["groups"]:
        info = group["info"]
        areas = [(name, int(_number(x, "xIndex", where)), int(_number(y, "yIndex", where)))
                 for name, x, y in group["areas"]]
        if info is not None and areas:
            groups.append((areas, {k: _number(info[k], k, where) for k in AREA_INFO}))
    if not groups:
        raise CorruptFileError(f"{path!r}: the protocol lists no tiled area")
    overlap = index["overlap"]
    try:
        share = 1 - float(overlap) / 200 if overlap else 1.0
    except ValueError:
        raise CorruptFileError(f"{path!r}: no number in matl:overlap ({overlap!r})") from None
    missing, out = [], []
    for areas, info in groups:
        tiles = []
        for name, xi, yi in areas:
            hit = _parts.find(folder, name) if name else None
            if hit is None:
                missing.append(name)
            tiles.append((name, xi, yi, (info["areaLeft"] + xi * info["areaWidth"] * share,
                                         info["areaTop"] + yi * info["areaHeight"] * share), hit))
        out.append({"tiles": tiles, "step": (info["areaWidth"] * share, info["areaHeight"] * share)})
    return {"map": index["map"], "missing": missing, "groups": out}


class _Members:
    """The tile files, each opened once when first read, closed with the set."""

    def __init__(self):
        self._open: dict = {}
        self._lock = threading.Lock()

    def get(self, path: str) -> File:
        with self._lock:
            f = self._open.get(path)
            if f is None:
                from .._registry import open as open_file
                f = self._open[path] = open_file(path)
            return f

    def close(self) -> None:
        with self._lock:
            files, self._open = list(self._open.values()), {}
        for f in files:
            f.close()


class _Tile(Image):
    """One tile of a tiling set, read from its own file; *corner*: the nominal
    position of its first pixel's corner (x, y, nm)."""

    def __init__(self, position: int, members: _Members, path: str, like: Image, name: str,
                 index: dict, corner: tuple):
        super().__init__(position, like.axes, like.shape, like.dtype, name=name,
                         read_unit=like.read_unit, index=index)
        self._members, self._path, self._corner = members, path, corner
        self._closed = False

    def _image(self) -> Image:
        if self._closed:
            raise ValueError(f"{self.name!r} has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        f = self._members.get(self._path)
        if len(f.images) != 1 or f.images[0].axes != self.axes or \
                f.images[0].shape != self.shape or f.images[0].dtype != self.dtype:
            got = [(im.axes, im.shape, str(im.dtype)) for im in f.images]
            raise CorruptFileError(f"{self._path!r}: a tile of {self.name!r} holds {got}, the set's "
                                   f"tiles are {self.axes} {self.shape} {self.dtype}")
        return f.images[0]

    def _read_block(self, block):
        return self._image()._read_block(block)

    def _read_metadata(self):
        return _first_pixel(self._image().metadata, self._corner)

    def close(self) -> None:
        self._closed = True


def _first_pixel(md, corner: tuple):
    """*md* placed with x / y the centre of the first pixel of a tile whose
    corner is *corner* (nm), in ``STAGE``; z as the tile file has it (a plain
    OIR gives none).  No pixel size, no position: unplaced (plan I3)."""
    position = dict(md.position)
    for axis, value in zip("xy", corner):
        px = md.pixel_sizes.get(axis)
        if px is not None:
            position[axis] = quantity(value / 1000 + px.to("micrometer").value / 2,
                                      "micrometer", positive=False)
    return replace(md, position=position, coordinate_system=STAGE if position else None)


class _TilingMosaic(Mosaic):
    """A group's tiles on one canvas; its metadata is the first tile's, placed
    at the canvas corner."""

    def __init__(self, position, tiles, name, index, corner):
        super().__init__(position, tiles, name, index)
        self._corner = corner

    def _read_metadata(self):
        return _first_pixel(self._tiles[0][0].metadata, self._corner)


class _TilingFile(File):
    backend = NAME
    format = "omp2info"

    def __init__(self, path: str, tiles: str = "separate"):
        self._members = _Members()
        try:
            self._build(path, tiles)
        except BaseException:
            self._members.close()
            raise

    def _build(self, path: str, tiles: str) -> None:
        where = os.path.basename(path)
        self._folder = os.path.dirname(os.path.abspath(path))
        tiling = _set(path)
        self._map = tiling["map"]
        missing = tiling["missing"]
        found = {name: hit for g in tiling["groups"] for name, _x, _y, _c, hit in g["tiles"] if hit is not None}
        if not found:
            raise CorruptFileError(f"{path!r}: none of its {len(missing)} tile files is there "
                                   f"(e.g. {missing[0]!r})")
        if missing:
            warnings.warn(MissingImagesWarning(
                f"{path!r}: {len(missing)} of its tile files are missing (e.g. {missing[0]!r}); "
                "the others are read"), stacklevel=4)
        # every tile is shaped as the first one found (checked when each is read)
        first = self._members.get(next(iter(found.values())))
        if len(first.images) != 1:
            raise UnsupportedFormatError(
                f"{path!r}: its tiles hold {len(first.images)} images each (lambda scans?): "
                "a tiling set of such tiles is not read yet")
        like = first.images[0]
        px = like.metadata.pixel_sizes
        if tiles == "mosaic" and not ("x" in px and "y" in px):
            raise UnsupportedFormatError(f"{path!r}: tiles='mosaic': its tiles have no pixel size")
        #: tiles="mosaic" would place the tiles (the summary's hint, File._mosaic_levels)
        self._can_mosaic = "x" in px and "y" in px

        images = []
        for g, group in enumerate(tiling["groups"]):
            placed = []
            for k, (name, xi, yi, corner, hit) in enumerate(group["tiles"]):
                if hit is None:
                    continue
                tile = _Tile(len(images) if tiles == "separate" else 0, self._members,
                             found[name], like, f"{where} group {g} tile {k} "
                             f"({os.path.splitext(name)[0]})", {"series": g, "tile": k}, tuple(corner))
                placed.append((tile, xi, yi, tuple(corner)))
                if tiles == "separate":
                    images.append(tile)
            if tiles == "mosaic" and placed:
                step_x = group["step"][0] / px["x"].to("nanometer").value
                step_y = group["step"][1] / px["y"].to("nanometer").value
                corner = (min(c[0] for *_r, c in placed), min(c[1] for *_r, c in placed))
                images.append(_TilingMosaic(
                    len(images), [(t, round(yi * step_y), round(xi * step_x)) for t, xi, yi, _c in placed],
                    f"{where} group {g}", {"series": g}, corner))
        super().__init__(path, images)

    def _mosaic_levels(self, series: int, images: list):
        return 0 if getattr(self, "_can_mosaic", False) else None

    def _declare_coordinate_systems(self):
        # one stage for the whole protocol (plan 4.10): every group's grid is
        # in its stage coordinates, known from the index alone
        return (CoordinateSystem(STAGE),)

    def _member_files(self) -> set:
        return {tile._path for image in self.images
                for tile in ([image] if isinstance(image, _Tile) else [t for t, _y, _x in image.tiles])}

    def _side_files(self) -> set:
        """The overview map the index names: its ``.oir`` and the ``.hdf5`` beside it."""
        if not self._map:
            return set()
        out = set()
        hit = _parts.find(self._folder, self._map)
        if hit is not None:
            out.add(hit)
            pixels = _parts.find(self._folder, os.path.splitext(self._map)[0] + ".hdf5")
            if pixels is not None:
                out.add(pixels)
        return out

    def close(self) -> None:
        super().close()
        self._members.close()


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _TilingFile:  # noqa: A001 - backend protocol
    """A FluoView tiling set from its ``.omp2info`` (*resolutions* changes
    nothing: OIR tiles hold no pyramids)."""
    return _TilingFile(path, tiles)
