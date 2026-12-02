"""Metadata of Leica images (docs/METADATA.md), from the image's XML
element.

- Pixel sizes: ``DimensionDescription`` ``Length`` (first to last sample,
  in ``Unit``; negative for a z stack taken downwards) over
  ``NumberOfElements - 1``, for x, y, z and t (DimID 1, 2, 3, 4) -- as
  Bio-Formats computes them.  A spatial step of exactly 1 m (``Length`` =
  ``NumberOfElements - 1`` in m) is LAS's index space -- FLIM "Phasor
  Plot", "Phasor Mask" and "Pattern Matching Scatter Plot", the only such
  images in every local Leica file -- and gives no pixel size.
- Channels: colour from ``ChannelDescription`` ``LUTName``; names from the
  image's hardware setting (``_channel_names``): confocal, the active
  detectors' dyes (``DyeName``, else the ``MultiBand`` dye; LAS's ``Leica/``
  prefix dropped), else the detector's name; widefield, the user's channel
  name (``UserDefName``), else the filter cube, else the contrasting method,
  with the emission wavelength -- only when the setting describes exactly
  the image's channels (sequential scans spread channels over several
  settings: names unknown).  Excitation wavelengths: out of scope for now.
- Index values (D5): the image's wavelength along a lambda (``emission``,
  DimID 5) or excitation (``excitation``, DimID 9) dimension, ``Origin`` +
  k x ``Length`` / (N - 1), in nm.
- Position (the first pixel along the image's axes): the setting's
  ``StagePosX`` / ``StagePosY`` -- for a tile, its ``TileScanInfo`` PosX /
  PosY -- plus the x / y dimensions' ``Origin``.  Verified on a LAS tile
  scan and its merged image (harness/verify_positions.py): the positions
  are along the image's axes (the scanner's SwapXY / FlipX / FlipY do not
  apply to them), and the merged image's first pixel is its first tile's.
  The tiles of a scan with SwapXY, FlipX or FlipY set have no position (not
  verified on any file).
- Coordinate system (plan 4.4, 4.14, 4.15): a file has no session id, so
  ``stage_systems`` decides from the placed images' XML elements whether
  their positions share one stage frame.  They do -- system ``stage`` --
  when every placed element records one ``SystemSerialNumber``, one LAS X
  run (the node and clock sequence of its version-1 ``UniqueID``), and a
  ``TimeStampList`` whose acquisitions follow each other with no break of
  more than ``SESSION_GAP_HOURS``.  A file holding several such sessions
  gives each its own frame, ``stage-r<k>`` (the k-th session in series
  order; decision K1-2), so the series of one session stay in one frame.  A
  placed element without a time stamp, a serial number or a version-1 UUID
  cannot be tied to a session: its series is its own frame,
  ``stage-s<series>`` (8.17).  The time guard is needed because a saved or
  exported project can renumber the UUIDs.  Checked on every local LIF
  (check 4.14): one 2018 file holds a run from 6 days later.
"""
from __future__ import annotations

import uuid

from .._metadata import Channel, Metadata, Quantity, color_hex, quantity
from .._spatial import system_id

#: LAS lookup table names -> colour; "Gray" is no colour
LUT_COLORS = {"red": "#FF0000", "green": "#00FF00", "blue": "#0000FF", "cyan": "#00FFFF",
              "magenta": "#FF00FF", "yellow": "#FFFF00"}
DIM_SIZE_AXES = {1: "x", 2: "y", 3: "z", 4: "t"}
#: dimensions whose samples are wavelengths (D5): emission lambda, excitation
WAVELENGTH_INDICES = {5: "emission", 9: "excitation"}
#: TileScanInfo flags: a scan with any of them set leaves its tiles unplaced
TILE_FLAGS = ("SwapXY", "FlipX", "FlipY")
#: the system of a file whose placed images share one stage frame (4.4)
STAGE = system_id("stage")
#: the longest break between two acquisitions of one session (check 4.14:
#: the longest break inside a run on the samples is 0.95 h, the one split 138 h)
SESSION_GAP_HOURS = 2.0
#: FILETIME ticks (100 ns) per hour
_TICKS_PER_HOUR = 3600 * 10 ** 7


# -- the facts of an element ---------------------------------------------------------
#
# Everything the metadata and the stage systems read from an image's XML element, as
# the file writes it (attribute strings, None when absent): ``facts(element)`` takes
# them with ElementTree; the Rust model (``LifModel.facts``) takes the same from its own
# parse, so the Leica backend reads no XML in Python on that route. The functions below
# work on these facts only, so both routes share one logic and one set of errors.
#
#   dims:       [(DimID, NumberOfElements, Length, Unit, Origin)] of the DimensionDescriptions
#   luts:       [LUTName] of the ChannelDescriptions
#   setting:    None, or {"kind": "camera" | "confocal", "serial": SystemSerialNumber,
#               "stage": (StagePosX, StagePosY),
#               "infos": [(Active, LUT, UserDefName, FluoCubeName, ContrastingMethodName,
#                          EmissionWavelength)] of the WideFieldChannelInfo entries,
#               "bands": [(Channel, DyeName)] of the MultiBand entries,
#               "detectors": [(IsActive, DyeName, Channel, Name)] of the Detector entries}
#   tile_info:  None, or {"flags": (SwapXY, FlipX, FlipY), "tiles": [(FieldX, FieldY, PosX,
#               PosY)]} of the (first) TileScanInfo attachment
#   all_tiles:  the Tile entries of every TileScanInfo attachment (tile_position)
#   unique_id:  the element's UniqueID; timestamps: findtext of Data/Image/TimeStampList
#   described:  whether the element has Data/Image/ImageDescription

def _setting_element(element):
    for tag in ("ATLConfocalSettingDefinition", "ATLCameraSettingDefinition"):
        found = element.find(f"Data/Image/Attachment[@Name='HardwareSetting']/{tag}")
        if found is None:
            found = next(element.iter(tag), None)
        if found is not None:
            return found
    return None


def facts(element) -> dict:
    """The facts of an image element (see above), read with ElementTree."""
    desc = element.find("Data/Image/ImageDescription")
    dims = [] if desc is None else [
        (d.get("DimID"), d.get("NumberOfElements"), d.get("Length"), d.get("Unit"), d.get("Origin"))
        for d in desc.findall("Dimensions/DimensionDescription")]
    luts = [] if desc is None else [c.get("LUTName") for c in desc.findall("Channels/ChannelDescription")]
    found = _setting_element(element)
    setting = None
    if found is not None:
        setting = {
            "kind": "camera" if found.tag == "ATLCameraSettingDefinition" else "confocal",
            "serial": found.get("SystemSerialNumber"),
            "stage": (found.get("StagePosX"), found.get("StagePosY")),
            "infos": [(w.get("Active"), w.get("LUT"), w.get("UserDefName"), w.get("FluoCubeName"),
                       w.get("ContrastingMethodName"), w.get("EmissionWavelength"))
                      for w in found.iter("WideFieldChannelInfo")],
            "bands": [(b.get("Channel"), b.get("DyeName")) for b in found.iter("MultiBand")],
            "detectors": [(d.get("IsActive"), d.get("DyeName"), d.get("Channel"), d.get("Name"))
                          for d in found.iter("Detector")],
        }
    info = element.find("Data/Image/Attachment[@Name='TileScanInfo']")
    tile_info = None if info is None else {
        "flags": tuple(info.get(k) for k in TILE_FLAGS),
        "tiles": [(t.get("FieldX"), t.get("FieldY"), t.get("PosX"), t.get("PosY"))
                  for t in info.findall("Tile")]}
    return {"dims": dims, "luts": luts, "setting": setting, "tile_info": tile_info,
            "all_tiles": [(t.get("FieldX"), t.get("FieldY"), t.get("PosX"), t.get("PosY"))
                          for t in element.findall("Data/Image/Attachment[@Name='TileScanInfo']/Tile")],
            "unique_id": element.get("UniqueID"),
            "timestamps": element.findtext("Data/Image/TimeStampList"),
            "described": desc is not None}


#: LAS X's dye catalogue prefixes a dye's name (``Leica/ALEXA 488``)
DYE_PREFIXES = ("Leica/",)


def _dye(name):
    """A dye's name as the user knows it: the catalogue prefix dropped; None for none."""
    name = (name or "").strip()
    for prefix in DYE_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name or None


def _channel_names(setting: dict, n_c: int, luts: list) -> tuple:
    """``([name or None, ...], [emission or None, ...])`` for the image's *n_c*
    channels from its hardware setting, or ``([], [])`` when the setting does not
    describe exactly them (a sequential scan spreads channels over settings).

    Confocal (``ATLConfocalSettingDefinition``): the active detectors, in order; a
    channel is named after its dye (the detector's ``DyeName``, else the ``MultiBand``
    dye of its channel; ``_dye``), else after the detector (``HyD S 2``).  Widefield
    (``ATLCameraSettingDefinition``): the active ``WideFieldChannelInfo`` entries; when
    there are more than channels (an autofocus channel beside the image's), those whose
    ``LUT`` matches the channels' ``LUTName``, in order.  A channel is named as the user
    named it (``UserDefName``), else after its filter cube (``FluoCubeName``), else its
    contrasting method (``FLUO``, ``BF``); its ``EmissionWavelength`` is in nm."""
    if setting["kind"] == "camera":
        infos = [w for w in setting["infos"] if w[0] == "1"]
        if len(infos) != n_c and len(luts) == n_c:
            picked, left = [], list(infos)
            for lut in luts:
                hit = next((w for w in left if (w[1] or "").lower() == (lut or "").lower()), None)
                if hit is None:
                    break
                picked.append(hit)
                left.remove(hit)
            infos = picked
        if len(infos) != n_c:
            return [], []
        names = [w[2] or w[3] or w[4] or None for w in infos]
        emissions = [quantity(w[5], "nanometer") for w in infos]
        return names, emissions
    bands = {channel: dye or None for channel, dye in setting["bands"]}
    active = [d for d in setting["detectors"] if d[0] == "1"]
    if len(active) != n_c:
        return [], []
    return [_dye(d[1] or bands.get(d[2])) or d[3] or None for d in active], []


def _stage_position(f: dict, tile) -> dict:
    """The stage position recorded for the image (*tile*: None) or for its
    tile (``TileScanInfo`` PosX / PosY): {axis: Quantity}.  Both are along
    the image's own axes -- checked on a LAS tile scan against LAS's merged
    image: a tile with +PosX sits further along x, whatever the scanner's
    SwapXY / FlipX / FlipY (which describe the scan, not the stage)."""
    if tile is not None:
        tiles = _placed_tiles(f)
        if tile >= len(tiles):
            return {}
        return _xy(tiles[tile][2:4])
    if f["setting"] is not None:
        return _xy(f["setting"]["stage"])
    return {}


def _xy(values) -> dict:
    out = {a: quantity(v, "m", positive=False) for a, v in zip("xy", values)}
    return out if all(out.values()) else {}


def _placed_tiles(f: dict) -> list:
    """The ``Tile`` entries of a tile scan, or [] when the scan has none or
    has SwapXY / FlipX / FlipY set (tile positions in another frame: not
    verified)."""
    info = f["tile_info"]
    if info is None or any((v if v is not None else "0") != "0" for v in info["flags"]):
        return []
    return info["tiles"]


def tile_position(f: dict, tile: int):
    """A tile's raw (FieldX, FieldY, PosX, PosY) from the TileScanInfo attachments
    (``LifImage.tile_position``), None past their tiles or without one."""
    tiles = f["all_tiles"]
    if tile >= len(tiles):
        return None
    fx, fy, px, py = tiles[tile]
    return (int(fx if fx is not None else 0), int(fy if fy is not None else 0),
            float(px if px is not None else 0), float(py if py is not None else 0))


def has_position(f: dict, tiles: int) -> bool:
    """Whether some image of the element gets a position from
    ``lif_metadata`` (*tiles*: the element's number of tiles; above 1 each
    tile is its own image), asking the same facts ``lif_metadata`` does."""
    if tiles > 1:
        return any(_xy(t[2:4]) for t in _placed_tiles(f)[:tiles])
    return bool(_stage_position(f, None))


def _acquisition(f: dict) -> tuple:
    """(serial number, LAS X run, first and last time stamp) of an image
    element, each None when the XML does not record it.  The run is the
    (node, clock sequence) of a version-1 ``UniqueID``; the time stamps are
    the first and last entries of ``TimeStampList`` (FILETIME ticks)."""
    setting = f["setting"]
    serial = (setting["serial"] or None) if setting is not None else None
    try:
        u = uuid.UUID(f["unique_id"] or "")
        run = (u.node, u.clock_seq) if u.version == 1 else None
    except ValueError:
        run = None
    first = last = None
    text = (f["timestamps"] or "").strip()
    if text:
        try:
            first, last = int(text.split(None, 1)[0], 16), int(text.rsplit(None, 1)[-1], 16)
        except ValueError:
            first = last = None
    return serial, run, first, last


def stage_systems(elements: list) -> list:
    """The coordinate system id of each series' positions (plan 4.4, 4.14,
    4.15, decision K1-2): *elements* lists each series' (facts of its XML
    element, number of tiles).  The placed series are grouped into sessions (one
    microscope, one LAS X run, no break of more than ``SESSION_GAP_HOURS``: module
    docstring).  ``STAGE`` for every placed series when they are all one
    session; else ``stage-r<k>`` for the k-th session (numbered in series
    order), and ``stage-s<series>`` for a series whose XML records too little
    to tell (8.17).  None for a series no image of which is placed."""
    placed = [has_position(f, tiles) for f, tiles in elements]
    records = {n: _acquisition(f) for n, ((f, _), p) in enumerate(zip(elements, placed)) if p}
    if not records:
        return [None] * len(elements)
    known = {n: r for n, r in records.items() if r[0] is not None and r[1] is not None
             and r[2] is not None}
    sessions = _sessions(known)
    if len(sessions) == 1 and len(known) == len(records):
        return [STAGE if p else None for p in placed]
    session_of = {}
    for k, members in enumerate(sorted(sessions, key=min)):
        for n in members:
            session_of[n] = system_id("stage", f"r{k}")
    return [None if not p else session_of.get(n) or system_id("stage", f"s{n}")
            for n, p in enumerate(placed)]


def _sessions(records: dict) -> list:
    """The sessions of *records* ({series: (serial, run, first, last)}, every
    field known): series of one microscope and one LAS X run whose time
    spans follow each other with no break of more than ``SESSION_GAP_HOURS``,
    as lists of series numbers."""
    gap = SESSION_GAP_HOURS * _TICKS_PER_HOUR
    groups: dict = {}
    for n, (serial, run, first, last) in records.items():
        groups.setdefault((serial, run), []).append((first, last, n))
    out = []
    for spans in groups.values():
        current, end = [], None
        for first, last, n in sorted(spans):
            if end is not None and first - end > gap:
                out.append(current)
                current, end = [], None
            current.append(n)
            end = last if end is None else max(end, last)
        out.append(current)
    return out


def lif_metadata(f: dict, shape: dict, index: dict, tiled: bool = False,
                 system=None) -> Metadata:
    """*f*: the facts of the image's element (``facts``); *index*: the image's index;
    *tiled*: whether it is a tile of a tile scan; *system*: the id of the coordinate
    system its series' positions are in (``stage_systems``), named when the image has
    a position."""
    tile = index.get("tile", 0) if tiled else None
    if not f["described"]:                    # as ElementTree fails on a missing description
        raise AttributeError("'NoneType' object has no attribute 'findall'")
    dims = f["dims"]
    sizes = {}
    for dim_id, number, length, unit, _origin in dims:
        axis = DIM_SIZE_AXES.get(int(dim_id if dim_id is not None else 0))
        n = int(number if number is not None else 1)
        if axis is None or n < 2:
            continue
        try:
            length = abs(float(length))
        except (TypeError, ValueError):
            continue
        unit = unit or ("s" if axis == "t" else "m")
        if axis != "t" and unit == "m" and length in (n - 1, 1):
            continue                # 1 m per sample (FLIM phasor plots) or 1 m over the axis
                                    # (a histogram's bins): index space, no size
        q = quantity(length / (n - 1), unit)
        if q:
            sizes[axis] = q
    index_values = {}
    for dim_id, number, length, unit, origin in dims:
        name = WAVELENGTH_INDICES.get(int(dim_id if dim_id is not None else 0))
        n = int(number if number is not None else 1)
        k = index.get(name) if name else None
        if k is None or n < 2:
            continue
        try:
            origin, length = float(origin if origin is not None else 0), float(length)
        except (TypeError, ValueError):
            continue
        q = quantity(origin + k * length / (n - 1), unit or "m", positive=False)
        if q:
            index_values[name] = q.to("nanometer")
    n_c = max(1, shape.get("c", 1))
    colors = [LUT_COLORS.get((lut or "").lower()) for lut in f["luts"]]
    if shape.get("s", 1) > 1:                 # interleaved RGB: one channel, no LUT colour
        colors = []
    setting = f["setting"]
    names, emissions = ([], []) if setting is None else _channel_names(setting, n_c, f["luts"])
    channels = []
    for k in range(n_c):
        channels.append(Channel(name=names[k] if k < len(names) else None,
                                color=colors[k] if k < len(colors) else None,
                                emission_wavelength=emissions[k] if k < len(emissions) else None))
    position = {}
    stage = _stage_position(f, tile)
    if stage:
        # Origin: the first sample's place relative to the stage position (a
        # panned scan's offset; 0 when not panned), along the image's axes
        for dim_id, _n, _length, unit, origin in dims:
            axis = {1: "x", 2: "y"}.get(int(dim_id if dim_id is not None else 0))
            if axis in stage:
                origin = quantity(origin if origin is not None else 0, unit or "m", positive=False)
                q = stage[axis]
                position[axis] = Quantity(q.value + (origin.to(q.unit).value if origin else 0.0),
                                          q.unit)
    return Metadata(pixel_sizes=sizes, position=position, channels=tuple(channels),
                    index_values=index_values,
                    coordinate_system=system if position else None)
