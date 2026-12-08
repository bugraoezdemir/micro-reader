"""Plates (high-content screening): the layout of a plate whose images a File
holds, and navigation into them (docs/HCS.md).

``File.plates`` lists them, like ``File.images`` lists the images; an image
of a plate says which plate, well and field it is in its index
(``{"plate": 0, "acquisition": 0, "well": 3, "field": 0}``), with integers:
names such as "B2" come from the plate.  Rows and columns count from 0, as in
OME-Zarr (NGFF).

Navigation follows containment only (docs/AXES.md, index architecture):
``plate.wells[i].fields[j].tiles[k]`` reaches the same ``Image`` objects as
``File.images``; orthogonal indices (view, illumination, acquisition, ...)
are picked with ``select``."""
from __future__ import annotations

import functools
import numbers
import re

# the classes are Rust's (micro-reader-core, api_plate.rs), one set for both routes
from micro_reader_core import Acquisition, Field, Plate, PlateAxis as Axis, Well  # noqa: F401

#: indices that nest (docs/AXES.md); every other index is orthogonal
CONTAINMENT = ("plate", "well", "field", "series", "tile", "part", "resolution")


def row_label(row: int) -> str:
    """The letters of a 0-based plate row: A, B, ..., Z, AA, AB, ... (1536-well
    plates have 32 rows: A to AF)."""
    if row < 0:
        raise ValueError(f"row {row}: rows count from 0")
    label = ""
    n = row + 1
    while n:
        n, r = divmod(n - 1, 26)
        label = chr(ord("A") + r) + label
    return label


def layout(rows: int, columns: int, wells, where: str) -> tuple:
    """(row names, column names) of a plate layout of *rows* x *columns* as
    the file describes it, grown to hold every well in *wells* ((row,
    column), 0-based) when it is smaller, with a ``PlateLayoutWarning``.  A
    plate's wells always lie inside its layout (consumers index ``rows`` /
    ``columns`` with them).  Seen: a CellVoyager slide holder described as
    1 x 4 slides, whose records address the wells of the 18-well slide in it
    (C05)."""
    wells = list(wells)
    need_rows = max([r + 1 for r, _ in wells] + [0])
    need_columns = max([c + 1 for _, c in wells] + [0])
    if need_rows > rows or need_columns > columns:
        import warnings
        from ._errors import PlateLayoutWarning
        outside = sorted(f"{row_label(r)}{c + 1}" for r, c in wells if r >= rows or c >= columns)
        warnings.warn(PlateLayoutWarning(
            f"{where}: the file describes a {rows} x {columns} layout, but wells "
            f"{', '.join(outside[:5])}{' ...' if len(outside) > 5 else ''} hold images outside "
            f"it; the layout is given as {max(rows, need_rows)} x {max(columns, need_columns)} "
            "to hold them"), stacklevel=3)
        rows, columns = max(rows, need_rows), max(columns, need_columns)
    return tuple(row_label(r) for r in range(rows)), tuple(str(c + 1) for c in range(columns))


#: the standard plate formats (rows, columns), smallest first: 6 to 1536 wells
STANDARD_LAYOUTS = ((2, 3), (3, 4), (4, 6), (6, 8), (8, 12), (16, 24), (32, 48))
#: a well's name in a free-form label: letters, then the column (zero-padded or
#: not), then optionally a separator and a number (a field or point counter):
#: ``A10_0000``, ``B02_0003``, ``E8.1``, ``Well C5``
WELL_LABEL = re.compile(r"^(?:well[\s_-]*)?([A-Za-z]{1,2})0*(\d{1,2})(?:[\s_.#-]+\d+)?$",
                        re.IGNORECASE)


def well_of(label: str):
    """(row, column), 0-based, of a label that names a well (``WELL_LABEL``),
    else None."""
    found = WELL_LABEL.match((label or "").strip())
    if found is None or int(found.group(2)) < 1:
        return None
    letters = found.group(1).upper()
    row = 0
    for ch in letters:
        row = row * 26 + ord(ch) - ord("A") + 1
    return row - 1, int(found.group(2)) - 1


def standard_layout(wells, minimum: int = 0) -> tuple:
    """(rows, columns) of the smallest standard plate (``STANDARD_LAYOUTS``)
    of at least *minimum* wells holding every well in *wells* ((row, column),
    0-based), for files that name their wells but not their plate; None when
    none holds them."""
    rows = max(r for r, _ in wells) + 1
    columns = max(c for _, c in wells) + 1
    return next(((r, c) for r, c in STANDARD_LAYOUTS
                 if rows <= r and columns <= c and r * c >= minimum), None)


def well_system(plates, plate: int, well: int) -> str:
    """The id of the coordinate system of well *well* of plate *plate*
    (indices into *plates* and its ``wells``), for backends whose positions
    are relative to the well's centre (plan 4.9; ids 3.23): ``well-B2``, or
    ``well-p1-B2`` when *plates* holds several (``p`` + the plate index)."""
    from ._spatial import system_id
    name = plates[plate].wells[well].name
    return system_id("well", *((f"p{plate}", name) if len(plates) > 1 else (name,)))


def well_systems(plates) -> tuple:
    """One ``CoordinateSystem`` per well with images of *plates*, plate by
    plate in well order (``well_system``'s ids; names "well B2", or "plate 1
    well B2" with several plates): what a backend of plan 4.9 declares."""
    from ._spatial import CoordinateSystem
    several = len(plates) > 1
    return tuple(CoordinateSystem(well_system(plates, p, w),
                                  f"{f'plate {p} ' if several else ''}well {well.name}")
                 for p, plate in enumerate(plates) for w, well in enumerate(plate.wells))


#: ``select``'s other address of a plate's wells (0-based numbers or names);
#: not index names, so not on the images
WELL_ADDRESS = ("row", "column")
#: ``select``'s name keywords, beside the positions (``well`` is a place in
#: ``plates[p].wells``, ``well_name`` its name), as the columns of ozp's
#: table.  A string given to a position keyword is its name too
#: (``well="B2"``).
PLACE_NAMES = ("plate_name", "acquisition_name", "well_name", "row_name", "column_name")
#: the positions whose names ``select`` matches: plate, acquisition and well
#: are indices of the images, row and column the well's address
_PLACES = ("plate", "acquisition", "well", "row", "column")
#: a value of one of these types is "any of" its items, in ``select``
_SEQUENCES = (list, tuple, range, set, frozenset)
#: the places whose names vendors spell differently (A1 / A01 / a1): compared by
#: ``name_key``; plate and acquisition names are free text, compared as given
_LOOSE_NAMES = ("well", "row", "column")
_LETTERS_NUMBER = re.compile(r"([A-Z]*)0*(\d+)")


@functools.lru_cache(maxsize=8192)                 # select asks once per image: few names
def name_key(place: str, name):
    """How a *place*'s name is compared: a well, row or column name in upper
    case with the leading zeros of its number dropped, so ``"B02"``, ``"b2"``
    and ``"B2"`` are one well and ``"03"`` is column ``"3"`` (vendors write
    both: MetaXpress and Cellomics ``A01``, Harmony and NGFF ``A1``; gap hunt
    C-08).  Other places, and names that are not letters + a number, keep
    their spelling (upper case for wells, rows and columns)."""
    if place not in _LOOSE_NAMES or not isinstance(name, str):
        return name
    text = name.strip().upper()
    m = _LETTERS_NUMBER.fullmatch(text)
    return f"{m[1]}{int(m[2])}" if m else text


def known_names(plates, place: str) -> set:
    """The name keys (``name_key``) of every *place* of *plates*: their
    names, their acquisitions', or their whole layout's wells, rows or
    columns."""
    out = set()
    for plate in plates:
        names = {"plate": (plate.name,),
                 "acquisition": tuple(a.name for a in plate.acquisitions),
                 "well": tuple(w.name for w in (plate.whole or plate.wells)),
                 "row": plate.row_names, "column": plate.column_names}[place]
        out.update(name_key(place, n) for n in names if n is not None)
        if place == "well":
            # every well of the layout, imaged or not: a row and a column of it, so a
            # well the layout has selects nothing rather than raising (review cycle 2,
            # R2-12: rows and columns did, wells did not)
            out.update(name_key("well", f"{r}{c}") for r in (plate.row_names or ())
                       for c in (plate.column_names or ()))
    return out


def check_place_names(conditions, plates, where: str = "select") -> None:
    """A name no plate has raises ``ValueError`` naming the names there are
    (gap hunt C-08: ``select(well="Z99")`` gave ``[]``; Bugra 2026-10-30).  A
    name the layout has whose places hold no images selects nothing, as any
    other value."""
    for place, _numbers, labels in conditions:
        if not labels:
            continue
        there = known_names(plates, place)
        missing = sorted(set(labels) - there, key=str)
        if missing:
            listed = sorted(there, key=str)
            shown = ", ".join(map(repr, listed[:24])) + (", ..." if len(listed) > 24 else "")
            raise ValueError(f"{where}: no {place} named {', '.join(map(repr, missing))} in the "
                             f"file's plates; the {place} names are: {shown or 'none recorded'}")


class Span:
    """A slice as a ``select`` value: every position from ``start`` (0 when None) up to
    ``stop`` (no end when None) in steps of ``step``, as a ``range`` (``row=slice(2,
    None)``: row C onward). Equal to each position it covers, so it matches as any other
    value. Positions count from 0; a negative bound is refused (which position is last
    depends on what is selected)."""

    __slots__ = ("start", "stop", "step")

    def __init__(self, value: slice, where: str, name: str):
        def whole(x):
            return isinstance(x, numbers.Integral) and not isinstance(x, bool)
        for bound in (value.start, value.stop):
            if bound is not None and (not whole(bound) or bound < 0):
                raise ValueError(f"{where}({name}={value!r}): a slice's bounds are 0-based "
                                 f"positions, not {bound!r} (no negative bounds: which "
                                 f"position is last depends on what is selected)")
        if value.step is not None and (not whole(value.step) or value.step < 1):
            raise ValueError(f"{where}({name}={value!r}): a slice's step is a whole number "
                             f"from 1, not {value.step!r}")
        self.start = int(value.start or 0)
        self.stop = None if value.stop is None else int(value.stop)
        self.step = int(value.step or 1)

    def __eq__(self, other):
        if isinstance(other, Span):
            return (self.start, self.stop, self.step) == (other.start, other.stop, other.step)
        if not isinstance(other, numbers.Integral) or isinstance(other, bool):
            return False
        return other >= self.start and (self.stop is None or other < self.stop) \
            and (other - self.start) % self.step == 0

    def __hash__(self):
        return hash((Span, self.start, self.stop, self.step))

    def __repr__(self):
        return f"slice({self.start}, {self.stop}, {self.step})"


def index_values(name: str, value, where: str = "select") -> tuple:
    """``select``'s values for *name*: one value, or a list, tuple, range or
    set of them (any of); a slice of positions is a :class:`Span`.  A plate,
    well, field or acquisition object is refused: it is no index value."""
    values = tuple(value) if isinstance(value, _SEQUENCES) else (value,)
    values = tuple(Span(v, where, name) if isinstance(v, slice) else v for v in values)
    for v in values:
        kind = type(v)
        if kind.__name__ in ("Plate", "Well", "Field", "Acquisition") and \
                kind.__module__.split(".")[0] in ("micro_reader", "ome_zarr_pyramid"):
            raise TypeError(
                f"{where}({name}=...): a {kind.__name__} object is no index value; give "
                f"its index (well=plate.well_index('C3')) or its name (well='C3')")
    return values


def place_conditions(wanted: dict, where: str = "select") -> list:
    """``select``'s conditions on a plate's places, taken out of *wanted*:
    ``(place, positions, names)`` for each keyword that names a place - a
    ``*_name`` keyword, ``row`` or ``column``, or a position keyword given a
    name (``well="B2"``).  A position keyword given numbers only stays in
    *wanted*, matched as any other index.  Every condition must hold; within
    one, any of its positions or names."""
    out = []
    for place in _PLACES:
        named = f"{place}_name"
        if named in wanted:
            values = wanted.pop(named)
            wrong = [v for v in values if not isinstance(v, str)]
            if wrong:
                raise TypeError(f"{where}({named}=...): a name, not {wrong[0]!r}; for a "
                                f"0-based position, {place}={wrong[0]!r}")
            out.append((place, (), frozenset(name_key(place, v) for v in values)))
        values = wanted.get(place)
        if values is not None and (place in WELL_ADDRESS
                                   or any(isinstance(v, str) for v in values)):
            del wanted[place]
            out.append((place, tuple(v for v in values if not isinstance(v, str)),
                        frozenset(name_key(place, v) for v in values if isinstance(v, str))))
    given = {place for place, _, _ in out}
    if "well" in given or "well" in wanted:
        if given & {"row", "column"}:
            raise TypeError(f"{where}: give well= / well_name= or row= / column= (and "
                            f"their _name), not both (row and column are another "
                            f"address of the well)")
    return out


def place_matches(conditions, positions: dict, names: dict) -> bool:
    """Whether an image at *positions* (0-based plate, acquisition, well, row,
    column) with *names* (their names) meets every place condition
    (``place_conditions``)."""
    for place, numbers, labels in conditions:
        if positions.get(place) not in numbers and name_key(place, names.get(place)) not in labels:
            return False
    return True


def places_of(plates, index: dict):
    """(positions, names) of an image's places, from its index and the plates
    (``place_matches``); None for an image in no plate."""
    p, w = index.get("plate", 0), index.get("well")
    if w is None or not 0 <= p < len(plates) or not 0 <= w < len(plates[p].wells):
        return None
    plate = plates[p]
    well = plate.wells[w]
    a = index.get("acquisition")
    acq = plate.acquisitions[a].name if a is not None and 0 <= a < len(plate.acquisitions) \
        else None
    positions = {"plate": p, "acquisition": a, "well": w, "row": well.row,
                 "column": well.column}
    names = {"plate": plate.name, "acquisition": acq, "well": well.name,
             "row": plate.row_names[well.row] if 0 <= well.row < len(plate.row_names)
             else None,
             "column": plate.column_names[well.column]
             if 0 <= well.column < len(plate.column_names) else None}
    return positions, names


def navigate(plates, images) -> list:
    """*plates* with their wells' fields filled in from *images* (the images
    at full resolution; lower levels are reached through ``resolutions``)."""
    groups: dict = {}
    for image in images:
        index = image.index
        if "well" in index and image.level == 0:
            key = (index.get("plate", 0), index["well"], index.get("field", 0))
            groups.setdefault(key, []).append(image)
    out = []
    for p, plate in enumerate(plates):
        wells = []
        for w, well in enumerate(plate.wells):
            numbers = sorted(f for (pp, ww, f) in groups if pp == p and ww == w)
            fields = tuple(Field(f, tuple(groups[(p, w, f)])) for f in numbers)
            wells.append(well.__replace__(fields=fields))
        new = plate.__replace__(wells=tuple(wells))
        for well in new.wells:                 # each level knows what holds it
            well._set_parent(new)
            for f in well.fields:
                f._set_parent(well)
        out.append(new)
    return out
