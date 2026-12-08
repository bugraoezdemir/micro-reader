"""The spatial model (plan "NGFF 0.6 and RFC 8: one spatial model", section 3):
the value classes of 3.16 and 3.1, the ids micro-reader makes (3.23) and the
invariants a file keeps (3.22).

A ``File`` declares the shared coordinate systems its positions are in when it
opens, from what opening already read (``File._declare_coordinate_systems``),
never from an image's metadata.  An image's ``metadata.position`` names the
system it is in through ``metadata.coordinate_system``, set exactly when the
position is not empty (I3).  Edges other than positions are
``File.coordinate_transformations`` (only BDV's affine views and
registrations, 9.16),
and the tree of what contains what is ``File.collection`` (3.17).

Immutable classes, in Rust (micro-reader-core).  ozp defines its own and reads these by their fields, as
it reads ``image.index``; it never imports them."""
from __future__ import annotations

import re
from typing import Optional, Sequence

# the classes are Rust's (micro-reader-core, api_spatial.rs), one set for both routes.
# IMAGE_TYPES: the image classes a collection may hold; each route's ``Image`` adds
# itself when imported (the list is the core's, which Collection checks against)
from micro_reader_core import IMAGE_TYPES, Axis, Collection, CoordinateSystem, Transformation  # noqa: F401

from ._errors import InvariantError

#: the NGFF type of an axis, inferred from its name when none is given
AXIS_TYPES = {"t": "time", "c": "channel", "x": "space", "y": "space", "z": "space"}

#: the transformation types micro-reader and ozp model (parse, compose, invert
#: where possible; 8.20); every other type is carried as raw JSON in ``params``
MODELLED_TYPES = ("identity", "translation", "scale", "affine", "sequence")

#: *pattern-safe* (3.23): what RFC 8 allows in an id
PATTERN_SAFE = re.compile(r"[a-zA-Z0-9_.-]+")
#: an id micro-reader makes: pattern-safe without "." (kept for the ids of an
#: image's own system) and without "--" (kept for the prefixes of merged sets)
MADE_ID = re.compile(r"(?!.*--)[a-zA-Z0-9_-]+")

#: the index that never enters an image key (1.14)
_RESOLUTION = "resolution"


# -- value classes (3.16, 3.1) --------------------------------------------------

#: the indices a collection of each kind holds, with its ancestors' (3.17):
#: plate > well > field nest inside a plate, a series sits under the root
_HELD = {None: (), "plate": ("plate",), "well": ("plate", "well"),
         "field": ("plate", "well", "field"), "series": ("series",)}
#: the kinds of collection that collapse into their image when they hold only
#: one; a plate and a well never collapse (3.17)
_COLLAPSING = ("field", "series")


# -- the tree (3.17, 3.8) ---------------------------------------------------------

def image_name(image, held=()) -> str:
    """*image*'s name in a tree (3.17): its index values outside *held* (the
    index names its ancestors hold), each as name + value, joined with "_",
    in the index's own order and without ``resolution``; ``image`` when none
    is left."""
    parts = [f"{name}{value}" for name, value in dict.items(image.index)
             if name != _RESOLUTION and name not in held]
    return "_".join(parts) or "image"


def file_stem(path) -> str:
    """A file's name without its extension, the root name of ``File.collection``
    (3.17; the rule ozp's ``tree_from_file`` uses, decided 2026-10-21, M1-2):
    ``xyz.czi`` -> ``xyz``, ``cells.ome.tif`` / ``cells.ome.zarr`` -> ``cells``,
    ``Index.idx.xml`` -> ``Index.idx``, an OME companion ``set.companion.ome`` ->
    ``set``; a folder keeps its whole name, except ``.zarr``."""
    import os
    path = str(path).rstrip("/\\")
    base = os.path.basename(path)
    for pattern in (r"\.companion\.ome$", r"\.ome\.[A-Za-z0-9]+$", r"\.zarr$"):
        stem = re.sub(pattern, "", base, flags=re.IGNORECASE)
        if stem != base:
            return stem or base
    if os.path.isdir(path):
        return base
    return os.path.splitext(base)[0] or base


def file_collection(file) -> Collection:
    """The tree of an opened *file* (plan 3.17), from its current ``images``
    and ``plates`` -- never from an image's metadata.

    The root has kind None and the file's stem as name.  Inside a plate,
    plate > well > field nest, each from the image's index ("plate", "well",
    "field") and named from ``File.plates`` (``Plate.name``, ``plate<n>`` for
    a plate without one, ``Well.name``, ``field<n>``); outside plates, an image with a "series" index sits in
    ``series<n>``, any other directly under the root (a CZI label is a
    series of its own).  A field or series that holds one image collapses:
    the image sits in its parent and its index keeps the value.  A plate
    and a well never collapse.  Tile, part, resolution and the orthogonal
    indices (view, illumination, acquisition, ...) make no collection: the
    images differing in them sit side by side.  Only full-resolution images
    are leaves (``resolutions="all"`` lists the levels in ``images`` too),
    in ``images`` order; every leaf is an object of ``images``.

    Every collection's (kind, index) pair is in the index of each image
    under it (3.8).  A plate image whose index names no plate, or a plate or
    well that ``File.plates`` does not hold, raises ``InvariantError``."""
    contains, get = dict.__contains__, dict.get    # the plain dict's, fast (100,000 images)
    plates = file.plates
    # a node: [kind, value, members (nodes and images, in images order), {(kind, value): node}]
    top = [None, None, [], {}]
    for image in file.images:
        if image.level != 0:
            continue
        index = image.index
        if contains(index, "plate") or contains(index, "well"):
            if not contains(index, "plate"):
                raise InvariantError(
                    f"{file.path}: {image.name!r} has a well but no plate in its index "
                    f"{dict(index)} (a plate image names its plate, 0 when there is one); "
                    "File.images and File.plates still reach it")
            path = [(kind, get(index, kind)) for kind in ("plate", "well", "field")
                    if contains(index, kind)]
        elif contains(index, "series"):
            path = [("series", get(index, "series"))]
        else:
            path = []
        node = top
        for step in path:
            child = node[3].get(step)
            if child is None:
                child = node[3][step] = [step[0], step[1], [], {}]
                node[2].append(child)
            node = child
        node[2].append(image)

    def named(kind, value, plate):
        if kind not in ("plate", "well"):
            return f"{kind}{value}"
        p = value if kind == "plate" else plate
        if not isinstance(p, int) or not 0 <= p < len(plates):
            raise InvariantError(
                f"{file.path}: images of plate {p!r} are in no plate of File.plates "
                f"({len(plates)} plate(s)): the backend's index and plates disagree")
        if kind == "plate":
            # a plate without a name (Plate.name ""): a collection needs one
            return plates[p].name or f"plate{p}"
        wells = plates[p].wells
        if not isinstance(value, int) or not 0 <= value < len(wells):
            raise InvariantError(
                f"{file.path}: images of well {value!r} are in no well of plate {p} "
                f"({len(wells)} well(s) with images): the backend's index and plates "
                "disagree")
        return wells[value].name

    def build(node, plate=None):
        kind, value, members, _ = node
        if kind == "plate":
            plate = value
        children = []
        for member in members:
            if not isinstance(member, list):
                children.append(member)
            elif member[0] in _COLLAPSING and len(member[2]) == 1 \
                    and not isinstance(member[2][0], list):
                children.append(member[2][0])          # one image: the field / series collapses
            else:
                children.append(build(member, plate))
        name = file_stem(file.path) if kind is None else named(kind, value, plate)
        return Collection(name, kind, value, children)

    return build(top)


def check_tree(collection: Collection, images: Sequence, *, where: str = "") -> None:
    """I7 for a file's tree (3.8, 3.11): every leaf is an object of *images*
    (the file's current ``images``, C2-07) and appears once, every
    full-resolution image of *images* is a leaf, and every collection's
    (kind, index) pair is in the index of each image under it.  Raises
    ``InvariantError``."""
    here = f"{where}: " if where else ""
    listed = {id(image) for image in images}
    seen = set()

    def walk(node, pairs):
        if node.kind is not None:
            pairs = pairs + ((node.kind, node.index),)
        for child in node.children:
            if isinstance(child, Collection):
                walk(child, pairs)
                continue
            if id(child) not in listed:
                raise InvariantError(f"{here}the tree holds {child.name!r}, which is not "
                                     "in File.images (C2-07: built from the current images)")
            if id(child) in seen:
                raise InvariantError(f"{here}{child.name!r} is in the tree twice (I7: one "
                                     "entry per image)")
            seen.add(id(child))
            for kind, value in pairs:
                if not (dict.__contains__(child.index, kind)
                        and dict.get(child.index, kind) == value):
                    raise InvariantError(
                        f"{here}{child.name!r} sits in {kind} {value!r}, which its index "
                        f"{dict(child.index)} does not say (3.8: tree and index agree)")

    walk(collection, ())
    missing = [image.name for image in images if image.level == 0 and id(image) not in seen]
    if missing:
        raise InvariantError(f"{here}images missing from the tree: {missing[:5]}"
                             f"{' ...' if len(missing) > 5 else ''} (I7)")


# -- ids (3.23, 8.14) and keys (1.14) ---------------------------------------------

def clean_id_part(text) -> str:
    """*text* as one part of an id micro-reader makes: every character
    outside ``[a-zA-Z0-9_-]`` becomes "_", and so does a "-" that starts or
    ends the part or follows another "-".  So a part is pattern-safe, holds
    no "." and, joined to others with "-", never makes "--" (both are
    reserved, 3.23).  An empty text or None raises: there is nothing to name."""
    if text is None or not str(text):
        raise ValueError(f"an empty id part ({text!r}): nothing to name (give the plate, well "
                         "or series it stands for)")
    text = str(text)
    out = []
    for i, ch in enumerate(text):
        if ch == "-":
            out.append("-" if 0 < i < len(text) - 1 and text[i - 1] != "-" else "_")
        elif ch.isascii() and (ch.isalnum() or ch == "_"):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)


def system_id(what: str, *scope) -> str:
    """The id of a system micro-reader makes (3.23, 8.14): *what* it is
    ("stage", "slide", "global", "well"), then the tokens that scope it,
    each cleaned (``clean_id_part``) and joined with "-".

    >>> system_id("stage"), system_id("stage", "s3"), system_id("well", "B2")
    ('stage', 'stage-s3', 'well-B2')
    >>> system_id("well", "p1", "B2"), system_id("global", "registered")
    ('well-p1-B2', 'global-registered')

    The last is the estimated twin of ``global`` (3.7)."""
    return "-".join(clean_id_part(part) for part in (what, *scope))


def image_key(image_or_index) -> tuple:
    """An image's key (1.14): its index without ``resolution``, as a tuple of
    (name, value) pairs in the index's own order -- the tuple ozp keys its
    entries with, and the name of the image's own system in an edge."""
    index = getattr(image_or_index, "index", image_or_index)
    return tuple((name, value) for name, value in dict.items(index) if name != _RESOLUTION)


# -- invariants (3.22) --------------------------------------------------------------

def _declared_sequence(values, hook: str, kind: str, here: str) -> tuple:
    """What a ``File._declare_*`` hook returned, as a tuple: a tuple or list
    (ordered; ``()`` for none), never None, a single object or a set."""
    if not isinstance(values, (tuple, list)):
        raise InvariantError(f"{here}File.{hook}() returned {values!r}: return a tuple of "
                             f"{kind} (() for none)")
    return tuple(values)


def check_declared_systems(systems: Sequence, *, where: str = "") -> tuple:
    """I1 for the systems a file declares: a tuple (or list) of
    ``CoordinateSystem``, each with an id micro-reader makes (``MADE_ID``: no
    "." and no "--"), every id unique.  Returns them as a tuple; raises
    ``InvariantError``."""
    here = f"{where}: " if where else ""
    systems = _declared_sequence(systems, "_declare_coordinate_systems", "CoordinateSystem", here)
    seen = set()
    for system in systems:
        if not isinstance(system, CoordinateSystem):
            raise InvariantError(f"{here}a declared coordinate system must be a "
                                 f"CoordinateSystem, not {system!r}")
        if not MADE_ID.fullmatch(system.id):
            raise InvariantError(f"{here}coordinate system id {system.id!r} is not one "
                                 f"micro-reader makes (I1: {MADE_ID.pattern}; system_id() "
                                 "makes one)")
        if system.id in seen:
            raise InvariantError(f"{here}coordinate system id {system.id!r} is declared "
                                 "twice (I1: ids are unique in a file)")
        seen.add(system.id)
    return systems


def check_edges(edges: Sequence, systems: Sequence, keys, *, where: str = "") -> tuple:
    """I5 for a file's ``coordinate_transformations``: a tuple (or list) of
    ``Transformation``, each with an input and output that are a declared
    system id or the key of an image in the file (*keys*).  Returns them as a
    tuple; raises ``InvariantError``."""
    here = f"{where}: " if where else ""
    edges = _declared_sequence(edges, "_declare_coordinate_transformations", "Transformation",
                               here)
    ids = {system.id for system in systems}
    keys = set(keys)
    for edge in edges:
        if not isinstance(edge, Transformation):
            raise InvariantError(f"{here}a coordinate transformation must be a "
                                 f"Transformation, not {edge!r}")
        for what in ("input", "output"):
            end = getattr(edge, what)
            if not (end in ids if isinstance(end, str) else end in keys):
                raise InvariantError(
                    f"{here}transformation {edge.type!r}: {what} {end!r} is neither a "
                    f"declared coordinate system ({sorted(ids)}) nor the key of an image "
                    "in the file (I5)")
    return edges


def check_placement(metadata, systems: Sequence, *, require_system: bool = True,
                    where: str = "") -> None:
    """I2 and I3 for one image's metadata: ``coordinate_system`` is None or
    the id of one of *systems* with ``estimated=False``, and it is set exactly
    when ``position`` is not empty.  *require_system=False* tolerates a
    position without a system (a backend that declares no systems yet); a
    system without a position never passes.  Raises ``InvariantError``."""
    here = f"{where}: " if where else ""
    system, position = metadata.coordinate_system, metadata.position
    if system is None:
        if position and require_system:
            raise InvariantError(f"{here}position {sorted(position)} without a coordinate "
                                 "system (I3: a placed image names the system it is in)")
        return
    if not position:
        raise InvariantError(f"{here}coordinate_system {system!r} with an empty position "
                             "(I3: an image is placed exactly when both are given)")
    found = {s.id: s for s in systems}.get(system)
    if found is None:
        raise InvariantError(f"{here}coordinate_system {system!r} is not one the file "
                             f"declares ({sorted(s.id for s in systems)}) (I2)")
    if found.estimated:
        raise InvariantError(f"{here}coordinate_system {system!r} is an estimated system "
                             "(I2: only nominal positions are positions, 3.7)")


def check_invariants(file, *, require_systems: bool = True) -> None:
    """Every invariant of 3.22 micro-reader keeps, on an opened *file*: I1
    and I5 for what it declares (``coordinate_systems``,
    ``coordinate_transformations``), I7 for its tree (``collection``,
    ``check_tree``), I2 and I3 for every image it gave out
    (levels and parts included: ``File._every_image``).  Reads every image's
    metadata.  *require_systems=False*: as ``check_placement``.  Raises
    ``InvariantError`` naming the file and the image."""
    systems = file.coordinate_systems         # I1 and I5 run inside the properties
    file.coordinate_transformations
    check_tree(file.collection, file.images, where=file.path)      # I7
    for image in file._every_image():
        check_placement(image.metadata, systems, require_system=require_systems,
                        where=f"{file.path}: {image.name!r}")
