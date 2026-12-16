"""TIFF family: TIFF, BigTIFF, OME-TIFF, ImageJ hyperstacks (tifffile, a dependency).

tifffile (Gohlke, BSD-3) parses the structure -- pages, series, axes -- and
decodes compressed segments.  Pixels are read here rather than through
tifffile's ``aszarr``: zarr reads whole chunks, and a TIFF chunk is a stored
strip or tile, which for the common one-strip-per-plane files is the whole
plane (PLAN.md, "M1 design").

- Uncompressed pages: positioned reads of exactly the requested rows and
  columns, whatever the layout; file-adjacent strips are read together.
- Compressed pages: only the strips / tiles touching the rectangle are read
  and decoded, in parallel on the shared decode pool (``_pool``), and a
  bounded cache keeps a segment shared by neighbouring reads from being
  decoded twice.
- Decoding: micro-reader's own codecs (``_codecs``: micro-reader-codecs,
  else a reference decoder) for the compressions microscopy TIFFs use --
  LZW, Deflate, PackBits, LZMA, zstd, JPEG, JPEG 2000, WebP, JPEG XL, PNG,
  EER (Falcon cryo-EM cameras) -- with the horizontal and floating-point
  predictors, packed unsigned depths and FillOrder 2.  Anything else
  (CCITT, JPEG XR, LERC, float24, ...) goes through tifffile's decoder, which
  needs imagecodecs for most of them.

Images and axes (docs/AXES.md): the array axes ``T C Z Y X S`` keep the
series' own order (lower case; EER frames ``I`` are ``t``).  Every other
tifffile axis makes separate images, indexed by: ``A`` (angle) view, ``R`` /
``M`` / ``J K`` tile, LSM positions ``P`` series, ``P`` (phase) phase, ``H``
lifetime, ``E`` (lambda) emission, and ``I`` / ``Q`` / ``L`` / ``V`` (sequence,
other, exposure, event) sequence; several letters of one index are counted
as one (raveled).  ``open(path, rename={"sequence": "z"})`` reads such a
dimension as an axis instead (plain multi-page TIFFs).  Each tifffile series
is a series (index) otherwise.  Images of one series share its file handles and
decoded-segment cache.

Resolution levels (OME-TIFF SubIFDs, SVS / NDPI-style pyramids: tifffile's
``series.levels``) are each image's ``resolutions``; with
``resolutions="all"`` they are images of their own, indexed by ``resolution``.

Variants (``_tiff_variants``): whole-slide files (SVS, SCN, BIF, QPTIFF,
Philips) list the series Bio-Formats lists, associated images named in
lower case; Ventana BIF scans are composed from their overlapping tiles.
An SVS, SCN or QPTIFF file declares one coordinate system, ``slide``, which
its positions are in (``_tiff_metadata``).  Micro-Manager MMStack / NDTiff stage positions (``R``) are series, and their
series may span several files (uncompressed pages, each read from its file).

Not yet: volumetric tiles (ImageDepth), OME series spread over several files.
"""
from __future__ import annotations

import builtins
import contextlib
import itertools
import logging
import os
import re
import struct
import sys
import threading
import warnings

import numpy as np

from .. import _routes
from .. import _codecs, _engine, _jpeg_restarts, _memory, _parts, _pool, _stream
from . import _tiff_variants
from .._base import INDEX_NAMES, File, Image
from .._errors import (CorruptFileError, MicroReaderError, MissingImagesWarning, OpenInstead,
                       StoredValuesWarning, UnsupportedFormatError)
from .._io import DecodeCache, ThreadHandles
from .._spatial import CoordinateSystem
from ._tiff_metadata import SLIDE, STAGE, scanimage_frame_rate
from . import _rules

NAME = "tiff"
MAGIC = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")   # classic and BigTIFF
CHUNK_BYTES = 4 << 20            # buffered raw rows are read this many bytes at a time
RAW_TASK_BYTES = 8 << 20         # uncompressed strip runs are split into pool tasks of this size
SEPARATE_READ_BYTES = 32 << 10   # bytes worth skipping rather than issuing one more read
DECODE_CACHE_BYTES = 64 << 20    # decoded segments kept per series
STREAM_PIECE_BYTES = 8 << 20     # rows of a streamed segment decoded at a time (reserved)
#: image codecs that decode a rectangle alone (``_area_into``)
AREA_DECODERS = {"jpeg2k": _codecs.jpeg2k_decode_area_into, "jxl": _codecs.jxl_decode_area_into}
JPEG_COMPRESSIONS = {6, 7, 33007, 34892}

#: TIFF Compression -> micro-reader's own decoder.  Byte codecs give the
#: stored bytes (then the predictor applies); image codecs give pixels.
BYTE_CODECS = {1: "none", 5: "lzw", 8: "zlib", 32946: "zlib", 32773: "packbits",
               34925: "lzma", 34926: "zstd", 50000: "zstd"}
IMAGE_CODECS = {7: "jpeg", 33007: "jpeg", 34892: "jpeg",
                33003: "jpeg2k", 33004: "jpeg2k", 33005: "jpeg2k", 34712: "jpeg2k",
                34927: "webp", 50001: "webp", 50002: "jxl", 52546: "jxl", 34933: "png"}
#: EER (Falcon cryo-EM cameras): compression -> run-length bits; 65002
#: ("EER v2") takes them and the sub-pixel bits from tags 65007-65009
EER_CODES = {65000: 8, 65001: 7, 65002: None}


def eer_parameters(key) -> tuple:
    """(skip, horizontal, vertical) bits of *key*'s EER stream (as tifffile
    reads them; micro-reader decodes at the camera's pixel size, tifffile's
    default, superres 0)."""
    if key.compression == 65002:
        return (int(key.tags.valueof(65007, 7)), int(key.tags.valueof(65008, 2)),
                int(key.tags.valueof(65009, 2)))
    return EER_CODES[key.compression], 2, 2


_BYTE_DECODERS = {"lzw": _codecs.lzw_decode_into, "zlib": _codecs.zlib_decompress_into,
                  "packbits": _codecs.packbits_decode_into,
                  "lzma": _codecs.lzma_decompress_into}
#: what the read engine decodes (``_engine``); LZMA stays Python's
ENGINE_CODECS = {"none", "lzw", "zlib", "packbits", "zstd", "jpeg", "jpeg2k", "webp", "jxl",
                 "png", "eer"}
_IMAGE_DECODERS = {"jpeg2k": _codecs.jpeg2k_decode_into, "webp": _codecs.webp_decode_into,
                   "jxl": _codecs.jxl_decode_into, "png": _codecs.png_decode_into}


def predictor(page) -> int:
    """The predictor that applies to *page*'s segments.  Uncompressed data has
    none, whatever its Predictor tag says, as in libtiff and in tifffile from
    2026.11.12 (which reports 1 there; older versions applied the tag)."""
    return 1 if page.compression == 1 else int(page.predictor)


def own_codec(key):
    """micro-reader's decoder for tifffile keyframe *key*'s segments, or
    None when tifffile's decoder must do it."""
    dtype = np.dtype(key.dtype)
    if dtype.kind == "c" or not isinstance(key.bitspersample, int):
        return None                                      # complex; RGB565-style depths
    c, pred = key.compression, predictor(key)
    if c in BYTE_CODECS:
        if key.is_subsampled or pred not in (1, 2, 3):
            return None
        if key.bitspersample != 8 * dtype.itemsize:
            # packed unsigned depths (1-bit masks, 2 / 4 / 10 / 12 / 14 / 24 bit):
            # unpacked here; signed and float24 stay tifffile's, and TIFF
            # predictors are only defined for whole-byte samples
            if dtype.kind not in "ub" or pred != 1 or key.bitspersample > 32:
                return None
        if (pred == 2 and dtype.kind not in "iu") or (pred == 3 and dtype.kind != "f"):
            return None
        return BYTE_CODECS[c]
    if key.fillorder != 1:
        return None                                      # bit order of image codestreams
    if c in EER_CODES:
        # only files that are EER (BigTIFF with the acquisition metadata tag,
        # as tifffile checks): codes from 65000 are a private range
        if getattr(key, "is_eer", False) and key.planarconfig == 1 \
                and key.samplesperpixel == 1 and dtype.kind in "bu" and dtype.itemsize in (1, 2, 4):
            return "eer"
        return None
    if c in IMAGE_CODECS and pred == 1 and key.planarconfig == 1:
        # the codestream carries its own precision (e.g. 12-bit JPEG in uint16);
        # the decoders give 8- or 16-bit samples
        if dtype.kind != "u" or dtype.itemsize > 2:
            return None
        codec = IMAGE_CODECS[c]
        if codec == "jpeg" and getattr(key, "jpegheader", None):
            # NDPI: header outside the segments; _decode_segment joins it to each
            # stripe.  Native when micro-reader-codecs links libjpeg-turbo (0.0.3 on):
            # its speed and pixels, no imagecodecs.  Before that tifffile + imagecodecs
            # (micro-reader's own JPEG decoder was 1.5-1.9x slower per stripe)
            return "jpeg" if _codecs.has_libjpeg_turbo() else None
        if codec != "jpeg" and key.is_subsampled:
            return None
        return codec
    return None


def _layout(page) -> tuple:
    """How a page stores its pixels -- what decoding it as another page assumes:
    compression, predictor, tiles or strips, sample type and arrangement."""
    tiled = bool(page.is_tiled)
    return (int(page.compression), predictor(page), tiled,
            (page.tilelength, page.tilewidth) if tiled else page.rowsperstrip,
            str(page.dtype), page.samplesperpixel, int(page.planarconfig), page.bitspersample,
            int(page.fillorder))


class _Scatter:
    """The destination of a segment several cells of a composed level need
    (``_merge_decodes``): assigning it the rows and columns all of them span
    copies each its own, *targets* ``(destination, rows, cols)``."""
    __slots__ = ("targets",)

    def __init__(self, targets):
        self.targets = targets

    def __setitem__(self, key, value):
        for dst, rows, cols in self.targets:
            dst[...] = value[rows, cols]


def jpeg_colour(key) -> str:
    """How the JPEG segments of *key* store colour (as tifffile decides):
    RGB without JFIF marker is stored untransformed (e.g. Aperio SVS)."""
    if key.extrasamples:
        return "auto"
    if key.photometric == 6:
        return "ycbcr"
    if key.photometric == 2 and not key.is_jfif:
        return "rgb"
    return "auto"


def unpack(stored: np.ndarray, shape: tuple, bits: int, dtype: np.dtype,
           byteorder: str) -> np.ndarray:
    """Packed samples of one segment -> (rows, cols, samples) of *dtype*.
    Below a byte, and at 10 / 12 / 14 bits, TIFF packs samples as one bit
    stream, most significant bit first, each row starting on a byte
    boundary.  Whole-byte depths that are not a numpy size (24-bit) are
    stored in the file's byte order (as libtiff does; tifffile returns
    little-endian 24-bit samples shifted left by 8 bits)."""
    rows, cols, samples = shape
    runlen = cols * samples
    out = np.empty(shape, dtype.newbyteorder("=") if dtype.kind != "b" else np.uint8)
    if bits % 8 == 0 and byteorder == "<":
        nb = bits // 8
        b = stored.reshape(rows, -1)[:, :runlen * nb].reshape(rows, runlen, nb).astype(np.uint32)
        value = sum(b[..., k] << np.uint32(8 * k) for k in range(nb))
        out[...] = value.reshape(shape)
    else:
        _codecs.unpack_bits_into(stored, out, bits, runlen)
    return out.view(np.bool_) if dtype.kind == "b" else out


def unpredict(seg: np.ndarray, predictor: int) -> np.ndarray:
    """Undo TIFF's horizontal (2) or floating-point (3) predictor on a
    segment (rows, cols, samples) in the file's dtype; returns it in native
    byte order.  Floating point (libtiff ``fpAcc``): per row, bytes summed
    with a stride of one pixel, then byte planes, most significant first."""
    rows, cols, nc = seg.shape
    if predictor == 2:
        out = seg.astype(seg.dtype.newbyteorder("="), copy=False)
        np.cumsum(out, axis=1, dtype=out.dtype, out=out)
        return out
    item = seg.dtype.itemsize
    b = np.ascontiguousarray(seg).view(np.uint8).reshape(rows, cols * item, nc)
    np.cumsum(b, axis=1, dtype=np.uint8, out=b)
    planes = b.reshape(rows, item, cols * nc).transpose(0, 2, 1)
    values = np.ascontiguousarray(planes).view(f">{seg.dtype.kind}{item}")
    return values.reshape(rows, cols, nc).astype(seg.dtype.newbyteorder("="))

#: tifffile axis letter -> array axis (docs/AXES.md)
AXIS_LETTERS = {"X": "x", "Y": "y", "Z": "z", "T": "t", "C": "c", "S": "s"}
#: tifffile axis letter -> image index (LSM ``P`` is a position: "series");
#: letters tifffile does not name are "sequence" too
INDEX_LETTERS = {"A": "view", "R": "tile", "M": "tile", "J": "tile", "K": "tile",
                 "P": "phase", "H": "lifetime", "E": "emission",
                 "I": "sequence", "Q": "sequence", "L": "sequence", "V": "sequence"}
#: indices besides "series", in index order
OTHER_INDICES = tuple(n for n in INDEX_NAMES if n not in ("series", "resolution"))
#: this backend can make an index an axis (open(..., rename=...))
RENAMES = True
#: this backend can open one file of a multi-file OME-TIFF alone (open(..., multifile=False))
MULTIFILE = True
#: takes plates=True: an OME-TIFF whose OME-XML describes a plate reads as one
PLATES = True


#: series kinds whose ``R`` is a stage position (a series, as Bio-Formats lists
#: Micro-Manager positions), not a tile
POSITION_KINDS = ("mmstack", "ndtiff")


def translate_axes(axes: str, *, lsm: bool = False, eer: bool = False, where: str = "",
                   rename: dict = None, positions: bool = False, shape=None):
    """tifffile series axes -> (array axis letter or None per axis, image
    index or None per axis); *rename* makes an index an axis instead;
    *positions*: ``R`` is a stage position (``POSITION_KINDS``).

    A renamed index gives one letter per axis of that index, in file order (outer
    first): QQYX with ``rename={'sequence': 'tz'}`` reads the first Q as t, the
    second as z. Nothing is assumed about what unnamed axes are, so the number of
    letters must match; an axis of size 1 (*shape*) needs none and stays a fixed
    index. Workplan MR36."""
    rename = rename or {}
    letters, levels, renamed = [], [], set()
    for a in axes.upper():
        if a in AXIS_LETTERS:
            level, letter = None, AXIS_LETTERS[a]
        elif a == "I" and eer:
            level, letter = None, "t"
        else:
            position = (a == "P" and lsm) or (a == "R" and positions)
            level = "series" if position else INDEX_LETTERS.get(a, "sequence")
            letter = None
        levels.append(level)
        letters.append(letter)
    for name, wanted in rename.items():
        found = [p for p, level in enumerate(levels) if level == name]
        varying = [p for p in found if shape is None or int(shape[p]) > 1]
        if not varying:
            continue                         # the index is absent here: nothing to do
        if len(wanted) != len(varying):
            n = len(varying)
            sizes = (" (sizes " + ", ".join(str(int(shape[p])) for p in varying) + ")"
                     if shape is not None else "")
            how = (f"give one letter (t, c or z) per axis, outer first, as in "
                   f"rename={{{name!r}: {'tcz'[:n]!r}}}, or open"
                   if n <= 3 else "only t, c and z can be given, so open")
            raise UnsupportedFormatError(
                f"rename: {where}: series axes {axes!r} have {n} {name} axes{sizes}, "
                f"and rename={{{name!r}: {wanted!r}}} gives {len(wanted)} "
                f"letter{'s' if len(wanted) != 1 else ''}. The file does not say what "
                f"these axes are: {how} the file without rename to keep {name!r} as an "
                f"index")
        for p, letter in zip(varying, wanted):
            levels[p], letters[p] = None, letter
            renamed.add(letter)
    used = [x for x in letters if x]
    doubled = sorted({x for x in used if used.count(x) > 1})
    if doubled:
        # Doubled BY the rename (QZYX with rename={'sequence': 'z'}: the unnamed axis
        # would be a second z): the message starts with "rename:", as the registry's
        # refusals of a rename do, so a caller can open the file again without the
        # rename and keep the index (eubi's open_renamed does). Workplan MR36.
        prefix = "rename: " if doubled[0] in renamed else ""
        raise UnsupportedFormatError(
            f"{prefix}{where}: series axes {axes!r} give axis {doubled[0]!r} twice"
            + (f" (with rename={rename})" if rename else ""))
    return letters, levels


#: tifffile page axes -> their positions in the normalised page shape
#: (separate sample, depth, length, width, contig sample)
_PAGE_AXES = {"YX": (2, 3), "YXS": (2, 3, 4), "SYX": (0, 2, 3)}
#: view of one page's part of the result as (separate sample, y, x, contig sample)
_AS_NORMALISED = {"YX": lambda a: a[None, :, :, None],
                  "YXS": lambda a: a[None],
                  "SYX": lambda a: a[..., None]}


@_rules.rule
def sniff(head: bytes, path: str) -> bool:
    return head[:4] in MAGIC


#: OME-TIFF file names: a file of a multi-file set names the others (UUIDs)
OME_SUFFIXES = (".ome.tif", ".ome.tiff", ".ome.btf", ".ome.tf2", ".ome.tf8")
#: ``group_files``: an OME-TIFF is an index only when it has members -- one
#: file alone stays a plain path
INDEX_ONLY_WITH_MEMBERS = True


def may_index(name: str) -> bool:
    """``group_files``' cheap test (reads nothing): an OME-TIFF may be one file
    of a multi-file set, which its OME-XML names (gap hunt B-09: a 4-D set of 86
    files grouped as 86 single images).  Micro-Manager stacks are grouped by
    their names (``owner``), before this is asked."""
    core = _rust_rules()
    if core is not None:
        return core.tiff_may_index(name)                # Rust (Workplan MR56 stage 5)
    return name.lower().endswith(OME_SUFFIXES)


def _rust_rules():
    """micro-reader-core on the TIFF Rust route (its owner rules and grouping tests,
    Workplan MR56 stage 5), else None."""
    if not _routes.rust("TIFF"):
        return None
    try:
        import micro_reader_core as core
    except ImportError:
        return None
    return core if hasattr(core, "tiff_worth_opening") else None


#: a TiffData's file: <UUID FileName="...">
_UUID_FILE = re.compile(r'<(?:\w+:)?UUID\b[^>]*\bFileName="([^"]+)"')


def worth_opening(path: str) -> bool:
    """``group_files``, before it opens an OME-TIFF as an index: only the first
    page's OME-XML is read, no series is built.  Worth opening when the XML names
    another file of the set; not for one file alone, nor for a ``BinaryOnly``
    stub, whose metadata file (a companion, or the set's master OME-TIFF) is
    the index -- so grouping a folder costs one full open per set."""
    core = _rust_rules()
    if core is not None:
        return core.tiff_worth_opening(path)
    import tifffile
    if MMSTACK in os.path.basename(path).lower():
        return False                                    # Micro-Manager: grouped by names (owner)
    try:
        with tifffile.TiffFile(path) as tif:
            if tif.is_micromanager:
                return False
            text = tif.pages.first.description or ""
    except Exception:                                   # noqa: BLE001 - grouped as a plain path
        return False
    if "<OME" not in text or "BinaryOnly" in text:
        return False
    own = os.path.basename(path).lower()
    return any(os.path.basename(name.replace("\\", "/")).lower() != own
               for name in _UUID_FILE.findall(text))


#: the frame index of an NDTiff dataset (Micro-Manager 2), in its folder
NDTIFF_INDEX = "NDTiff.index"


#: Micro-Manager stack files: <prefix>_MMStack*.tif (tifffile's rule)
MMSTACK = "_mmstack"


def _natural(name: str) -> list:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name.lower())]


def may_own(folder: str, name: str, folders) -> bool:
    """``group_files``' cheap test (reads nothing but the folder listing
    *folders* caches): a Micro-Manager stack file or side file, an
    ``NDTiff.index``, or any file next to one."""
    core = _rust_rules()
    if core is not None:
        return core.tiff_may_own(name, NDTIFF_INDEX.lower() in folders.names(folder))
    lower = name.lower()
    return MMSTACK in lower or lower == NDTIFF_INDEX.lower() or         NDTIFF_INDEX.lower() in folders.names(folder)


def owner(path: str, head):
    """The parts of TIFF datasets (docs/COMPOSITE.md): an NDTiff dataset's
    ``NDTiff.index``, its folder and the other files in it open the dataset
    (from the first file the index lists; its other stack files are images
    on their own when that one is missing); the files of a Micro-Manager stack,
    ``<prefix>_MMStack*.tif`` -- one acquisition, by tifffile's rule --
    are parts of the first in natural order (``Pos0`` before ``Pos0_1``,
    ``Pos1``).  tifffile reads the whole series from any of them; the owner
    makes a folder of them one image.  The files are split by size, in the
    middle of a timepoint (checked 2026-10-16 on the 4.7 GB OME sample: one
    timepoint's 63 planes are 61 in ``Pos0``, 2 in ``Pos0_1``), so a file is
    no image on its own, though each carries the full OME-XML:
    ``open(..., multifile=False)`` does not apply to them."""
    from . import _rust_owner
    part = _rust_owner.owner("tiff", "MICRO_READER_TIFF", path, head)   # the Rust rule, on the Rust route
    if part is not _rust_owner.PYTHON:
        return part
    name = os.path.basename(path)
    lower = name.lower()
    stack_file = lower.endswith((".tif", ".tiff")) and head is not None and head[:4] in MAGIC
    side_file = lower.endswith("_metadata.txt")          # <prefix>_MMStack_Pos0_metadata.txt
    if head is not None and MMSTACK in lower and (stack_file or side_file):
        prefix = lower[:lower.index(MMSTACK) + len(MMSTACK)]
        folder = os.path.dirname(path)
        members = sorted((e for e in os.listdir(folder or ".")
                          if e.lower().startswith(prefix) and e.lower().endswith((".tif", ".tiff"))),
                         key=_natural)
        if members and members[0] != name:
            return _parts.Part(os.path.join(folder, members[0]), os.path.join(folder, members[0]))
        return None
    member = False                                       # another file of the dataset
    if os.path.isdir(path):
        index = _parts.find(path, NDTIFF_INDEX)
        if index is None:
            return None
    elif lower == NDTIFF_INDEX.lower():
        index = path
    else:
        index = os.path.join(os.path.dirname(path), NDTIFF_INDEX)
        if not os.path.isfile(index):
            return None
        member = True
    folder = os.path.dirname(index)
    first = _ndtiff_first_file(index)
    if member and (first is None or first.lower() == lower):
        return None                                      # the dataset's own first file
    main = _parts.find(folder, first) if first else None
    return _parts.Part(main, os.path.join(folder, first or "<the files NDTiff.index lists>"),
                       member and stack_file)


def _ndtiff_first_file(index: str):
    """The file of the first frame ``NDTiff.index`` lists (None if unreadable)."""
    try:
        with builtins.open(index, "rb") as fh:
            n = struct.unpack("<i", fh.read(4))[0]
            fh.seek(n, 1)
            k = struct.unpack("<i", fh.read(4))[0]
            return fh.read(k).decode() if 0 < k < 4096 else None
    except (OSError, struct.error, UnicodeDecodeError):
        return None


def _readinto(fh, buf: np.ndarray, path: str) -> None:
    if fh.readinto(memoryview(buf).cast("B")) != buf.nbytes:
        raise CorruptFileError(f"{path!r}: pixel data ends early (truncated file?)")


class _TiffImage(Image):
    """One image of a tifffile series (base level): the whole series, or one
    view / tile / LSM position of it (*fixed*: series axis -> index)."""

    def __init__(self, tif, index: int, series, letters: list, *, fixed: dict = None,
                 key: dict = None, share: "_TiffImage" = None):
        image_key = key
        key = series.keyframe
        where = f"{os.path.basename(tif.filehandle.path)!r} series {index}"
        if series.is_multifile and (key.compression != 1 or key.is_tiled):
            # Micro-Manager / NDTiff series over several files are uncompressed
            # strips; their pages are read from each file (``_page``)
            raise UnsupportedFormatError(
                f"{where}: compressed or tiled series spread over several files")
        if key.dtype is None:
            raise UnsupportedFormatError(
                f"{where}: data type not supported (SampleFormat {key.sampleformat}, "
                f"{key.bitspersample}-bit)")
        if key.samplesperpixel > 1 and int(key.planarconfig) not in (1, 2):
            # TIFF defines 1 (samples interleaved) and 2 (one plane per sample)
            raise UnsupportedFormatError(
                f"{where}: PlanarConfiguration {int(key.planarconfig)} not supported")
        if key.shaped[1] != 1:
            raise UnsupportedFormatError(f"{where}: volumetric pages (ImageDepth)")
        page_axes, page_shape = key.axes, tuple(key.shape)
        if page_axes not in _PAGE_AXES:
            raise UnsupportedFormatError(f"{where}: page axes {page_axes!r}")
        # tifffile stacks the pages and reshapes them to the series shape, so
        # the pages must be its trailing dimensions.  Only the shapes must
        # match: series metadata may name the page axes differently (e.g. an
        # RGB-planar page 'SYX' labelled 'ZYX').
        shape, axes = tuple(series.shape), series.axes
        if page_axes == "YXS" and page_shape[-1] == 1 and                 shape[len(shape) - 2:] == page_shape[:2] and not axes.endswith("S"):
            # one sample the series leaves out (a NanoZoomer S20MD's Map page:
            # photometric RGB with one sample per pixel): read as 'YX'
            page_axes, page_shape = "YX", page_shape[:2]
        k = len(page_shape)
        if shape[len(shape) - k:] != page_shape:
            raise UnsupportedFormatError(
                f"{where}: pages ({key.axes} {key.shape}) do not map onto the "
                f"trailing axes of the series ({axes} {shape})")
        #: where the tiles are placed (Ventana BIF, ``_tiff_variants``); None: the grid
        self._layout = getattr(series, "layout", None)
        if self._layout is not None:
            x = len(shape) - k + page_axes.index("X")
            shape = shape[:x] + (self._layout.width,) + shape[x + 1:]
            if self._layout.height is not None:                   # iScan BIF: areas
                y = len(shape) - k + page_axes.index("Y")
                shape = shape[:y] + (self._layout.height,) + shape[y + 1:]

        self._tif = tif
        self._series = series
        self._key = key
        self._path = tif.filehandle.path
        self._lead_shape = shape[:len(shape) - k]
        self._page_pos = _PAGE_AXES[page_axes]
        self._sep, _, self._length, self._width, self._contig = key.shaped
        self._file_dtype = np.dtype(key.dtype).newbyteorder(tif.byteorder)
        #: MD Gel's scaled values (Workplan MR-18): (square, numerator, denominator) of
        #: ScalePixel; the image is float32, its pages decode as stored
        self._values = _mdgel_values(tif, series, key)
        self._raw = self._values is None and (key.compression == 1 and key.fillorder == 1
                     and not key.is_subsampled and key.sampleformat != 5
                     and key.bitspersample == 8 * self._file_dtype.itemsize)
        self._as_normalised = _AS_NORMALISED[page_axes]
        self._tiled = bool(key.is_tiled)
        if self._tiled:
            self._seg_rows, self._seg_cols = key.tilelength, key.tilewidth
        else:
            self._seg_rows, self._seg_cols = (key.rowsperstrip or self._length), self._width
        self._segs_down = -(-self._length // self._seg_rows)
        self._segs_across = -(-self._width // self._seg_cols)     # as stored
        #: the value of missing pages and segments
        self._nodata = key.nodata
        self._stored_width = self._width
        if self._layout is not None:
            self._width = self._layout.width                      # as composed
            if self._layout.fill is not None:
                self._nodata = self._layout.fill

        # Series that list only their first IFD although they hold many
        # pages (ImageJ hyperstacks > 4 GB, MetaMorph STK): the pages follow
        # each other as one contiguous block.
        npages = int(np.prod(self._lead_shape, dtype=np.int64))
        self._page_bytes = int(np.prod(key.shaped, dtype=np.int64)) * self._file_dtype.itemsize
        self._contiguous = None
        #: pages the file holds; the series' metadata may name more (an acquisition
        #: stopped early: those read as zeros, with a MissingImagesWarning)
        self._stored = len(series.pages)
        if npages > len(series.pages):
            if series.dataoffset is not None and self._raw:
                if os.path.getsize(self._path) < series.dataoffset + npages * self._page_bytes:
                    raise CorruptFileError(f"{where}: truncated file")
                self._contiguous = series.dataoffset
                self._stored = npages
            elif share is None:
                # the file itself is whole (a cut file fails at open, _check_complete):
                # the writer stopped before the planes its metadata announced
                # (ScanImage: 3 of 24 frames), as an aborted NDTiff is read
                warnings.warn(MissingImagesWarning(
                    f"{where}: the file holds {len(series.pages)} of the {npages} planes its "
                    f"metadata names (an acquisition stopped early?): the other "
                    f"{npages - len(series.pages)} read as zeros"), stacklevel=4)

        if share is None:                      # the first image of this series
            #: page -> (offsets, bytecounts, jpegtables, handles of its file) | None
            self._pages: dict = {}
            self._lock = threading.Lock()      # tifffile parses IFDs through one file handle
            self._handles = ThreadHandles(self._path)
            #: other files of a series spread over several (Micro-Manager, NDTiff)
            self._file_handles = _parts.Handles()
            #: decoded segments kept for reuse (``decode_cache.max_bytes`` to
            #: resize); shared by the images of one series
            self.decode_cache = DecodeCache(DECODE_CACHE_BYTES)
            #: (page, segment) -> RestartIndex | None, of JPEG segments too
            #: large to decode whole (``_jpeg_rows_into``)
            self._restarts: dict = {}
        else:
            self._pages, self._lock = share._pages, share._lock
            self._handles, self.decode_cache = share._handles, share.decode_cache
            self._file_handles = share._file_handles
            self._restarts = share._restarts
        self._closed = False
        #: micro-reader's own decoder for the segments; None: tifffile's
        self._codec = None if self._raw else own_codec(key)
        self._predictor = predictor(key)
        self._jpeg_colour = jpeg_colour(key)
        if not self._raw and self._codec is None:
            self._decode = key.decode          # tifffile builds its decode function once

        # view / tile / position axes fixed at one index: not axes of the image
        self._fixed = dict(fixed or {})
        if any(pos >= len(self._lead_shape) for pos in self._fixed):
            raise UnsupportedFormatError(f"{where}: a view / tile axis inside the pages ({axes})")
        self._full_shape = shape
        keep = [i for i in range(len(shape)) if i not in self._fixed]
        unit = None
        if not self._raw:
            per_pos = {0: 1, 2: self._seg_rows, 3: self._seg_cols, 4: self._contig}
            unit = (1,) * len(self._lead_shape) + tuple(per_pos[p] for p in self._page_pos)
            unit = [unit[i] for i in keep]
        super().__init__(index, "".join(letters[i] for i in keep), [shape[i] for i in keep],
                         series.dtype, name=series.name or f"series{index}", read_unit=unit,
                         index=image_key)
        #: what the pages decode to (the stored values of an MD Gel image of scaled ones)
        self._stored_dtype = np.dtype(key.dtype).newbyteorder("=") if self._values else self.dtype
        if self._values and share is None:
            warnings.warn(StoredValuesWarning(_mdgel_warning(where, *self._values)), stacklevel=4)
        #: the format's own name (``_naming``): an OME ``Image@Name``, a slide
        #: image's role in lower case (``macro``, ``label``, ``map``)
        self._own_name = (series.name.lower() if series.kind != "ome" else series.name) or None
        #: a slide's main scan has no name of its own (``Baseline`` is tifffile's word
        #: for it): it takes the file's
        self._main_scan = series.name == "Baseline" and series.kind != "ome"

    # -- page index ---------------------------------------------------------

    def _page(self, p: int):
        """(offsets, bytecounts, jpegtables, handles of its file) of page *p*,
        None if it is missing."""
        try:
            return self._pages[p]
        except KeyError:
            pass
        with self._lock:
            if p not in self._pages:
                key = self._key
                if self._contiguous is not None:
                    shift = self._contiguous + p * self._page_bytes - key.dataoffsets[0]
                    entry = ([o + shift for o in key.dataoffsets], key.databytecounts, None,
                             self._handles)
                elif p >= self._stored:
                    entry = None                   # named by the metadata, never written
                else:
                    page = self._series.pages[p]       # parses the IFD on first access
                    handles = None if page is None else self._handles_of(page)
                    if handles is not None and handles is not self._handles:
                        # a page of another file is decoded as the key page is: it must
                        # be stored the same way (else its bytes read as wrong pixels)
                        theirs = _layout(getattr(page, "keyframe", None) or page)
                        if theirs != _layout(key):
                            raise UnsupportedFormatError(
                                f"{os.path.basename(self._path)!r}: page {p} of this series, in "
                                f"{os.path.basename(handles.path)!r}, is stored differently "
                                f"({theirs}) from the series' first page ({_layout(key)}): a "
                                f"series spread over files stored differently is not supported yet")
                    entry = None if page is None else (
                        page.dataoffsets, page.databytecounts,
                        getattr(page, "jpegtables", None) or key.jpegtables, handles)
                self._pages[p] = entry
            return self._pages[p]

    def _member_paths(self) -> set:
        """The other files of a multi-file OME-TIFF set this image's planes are
        in (``File._member_files``, for ``group_files``): the set is pointed both
        ways -- each file's OME-XML names the others by UUID -- so its files are
        one image.  Empty for one file, and for Micro-Manager stacks, which
        ``group_files`` groups as a composite by their names (gap hunt B-09)."""
        if not getattr(self._series, "is_multifile", False) or self._tif.is_micromanager:
            return set()
        out = set()
        for page in self._series.pages:
            path = getattr(getattr(getattr(page, "parent", None), "filehandle", None), "path", None)
            if path is not None:
                out.add(path)
        return out

    def _handles_of(self, page) -> ThreadHandles:
        """The handles of the file *page* is in: a series spread over several
        files (Micro-Manager, NDTiff) has pages of other files; their
        ``TiffFile`` is closed, but its path is all that is needed."""
        path = getattr(getattr(page, "parent", None), "filehandle", None)
        path = getattr(path, "path", None)
        if path is None or os.path.normcase(os.path.abspath(path)) == \
                os.path.normcase(os.path.abspath(self._path)):
            return self._handles
        return self._file_handles.get(path)

    # -- reading --------------------------------------------------------------

    @property
    def exact_reads(self) -> bool:
        """Uncompressed pages (no ``read_unit``) are read exactly."""
        return self._raw

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this TIFF image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        if not self._fixed:
            return self._read_series(block)
        it = iter(block)
        full = tuple(slice(self._fixed[i], self._fixed[i] + 1) if i in self._fixed else next(it)
                     for i in range(len(self._full_shape)))
        out, read = self._read_series(full)
        return out.reshape(tuple(s.stop - s.start for s in block)), read

    def _plan_into(self, block, out, stack):
        if self._values:
            return None                     # read as stored, then scaled (_read_series)
        if not self._fixed:
            return [(self, self._plan_series(block, out))]
        it = iter(block)
        full = tuple(slice(self._fixed[i], self._fixed[i] + 1) if i in self._fixed else next(it)
                     for i in range(len(self._full_shape)))
        # the fixed axes as size-1 axes of *out* (a view: the plan writes into *out*)
        return [(self, self._plan_series(full, np.expand_dims(out, tuple(sorted(self._fixed)))))]

    def _read_series(self, block):
        """Read *block* over all axes of the series."""
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=self._stored_dtype)
        raws, decodes = plan = self._plan_series(block, out)
        if not decodes and len(raws) == 1 and raws[0][4] == (0, raws[0][2]):
            # whole rows of one uncompressed segment: one read here costs less than
            # handing it to the engine (run_plans checks the same, later)
            read = _pool.run(self._tasks(*plan))
        else:
            # every page's uncompressed pieces and compressed segments, on all cores
            read = _engine.run_plans([(self, plan)], out)
        if self._values:
            out = _mdgel_measured(out, *self._values)
        return out, read

    def _plan_series(self, block, out) -> tuple:
        """(raws, decodes) that fill *out* (shaped like *block*, over all axes
        of the series) once their ``_tasks`` run; parts with nothing to read
        are filled now. Planned apart from running so that a file set can run
        the plans of many member pages in one batch (``_fileset``)."""
        if self._closed:
            raise ValueError("this TIFF image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        nlead = len(self._lead_shape)
        lead, inner = block[:nlead], block[nlead:]
        # the page part of the request as (separate sample, y, x, contig sample)
        norm = {0: slice(0, self._sep), 4: slice(0, self._contig)}
        norm.update(zip(self._page_pos, inner))
        ss, ys, xs, cs = norm[0], norm[2], norm[3], norm[4]
        raws, decodes = [], []
        for idx in itertools.product(*(range(s.start, s.stop) for s in lead)):
            p = int(np.ravel_multi_index(idx, self._lead_shape)) if nlead else 0
            dest = self._as_normalised(out[tuple(i - s.start for i, s in zip(idx, lead))])
            self._plan_page(p, ss, ys, xs, cs, dest, raws, decodes)
        return raws, decodes

    def _tasks(self, raws, decodes):
        """The pool tasks of a plan (``_plan_series``)."""
        return itertools.chain(
            (lambda job=job: self._read_rect(job[0].get(), *job[1:]) for job in raws),
            self._decode_tasks(decodes))

    def _engine_codec(self):
        """The read engine's spec of this image's segments (``_engine``), or
        None when the engine cannot decode them (codecs it lacks, packed
        depths, bit-reversed bytes, tifffile's decoder)."""
        try:
            return self._engine_spec
        except AttributeError:
            pass
        key, item = self._key, self._file_dtype.itemsize
        big = self._file_dtype.byteorder == ">" or (
            self._file_dtype.byteorder == "=" and not np.little_endian)
        spec = None
        if self._raw:
            spec = _engine.codec("raw", item, self._contig, big_endian=big,
                                 gap=SEPARATE_READ_BYTES)
        elif self._codec in ENGINE_CODECS and key.fillorder == 1 and (
                self._codec not in BYTE_CODECS.values() or key.bitspersample == 8 * item):
            if self._codec in BYTE_CODECS.values():
                spec = _engine.codec(self._codec, item, self._contig,
                                     predictor=int(self._predictor), big_endian=big)
            elif self._codec == "jpeg":
                spec = _engine.codec("jpeg", item, self._contig, colour=self._jpeg_colour,
                                     jpeg_header=bool(getattr(key, "jpegheader", None)))
            elif self._codec == "eer":
                spec = _engine.codec("eer", item, 1, eer=eer_parameters(key))
            else:
                spec = _engine.codec(self._codec, item, self._contig)
        self._engine_spec = spec
        return spec

    def _engine_split(self, batch, raws, decodes) -> tuple:
        """Hand the pieces of a plan (``_plan_series``) the read engine can do
        to *batch*; return the rest, as a plan for ``_tasks``: segments too
        large to decode whole (streamed or decoded in parts) and anything the
        engine cannot decode."""
        spec = self._engine_codec()
        if spec is None:
            return raws, decodes
        for handles, offset, stride, rows, cols, cs, dst in raws:
            batch.add(handles, offset, 0, spec, None, (rows[1], stride), rows, cols,
                      (cs.start, cs.stop), dst)
        left = []
        header = getattr(self._key, "jpegheader", None) if self._codec == "jpeg" else None
        for job in decodes:
            p, i, offset, count, jpegtables, dst, part = job
            shape = self._segment_shape(i)
            nbytes = shape[0] * shape[1] * shape[2] * self._file_dtype.itemsize
            if _memory.should_stream(nbytes):
                left.append(job)
                continue
            batch.max_segment = max(batch.max_segment, nbytes)
            table = header or (jpegtables if self._codec == "jpeg" else None)
            targets = dst.targets if isinstance(dst, _Scatter) else [(dst, None, None)]
            for target, rows, cols in targets:
                ys, xs = part[1], part[2]
                if rows is not None:              # one cell of a segment several need
                    ys = slice(ys.start + rows.start, ys.start + rows.stop)
                    xs = slice(xs.start + cols.start, xs.start + cols.stop)
                batch.add(self._handles, offset, count, spec, table, shape[:2],
                          (ys.start, ys.stop), (xs.start, xs.stop),
                          (part[3].start, part[3].stop), target)
        return [], left

    def _plan_page(self, p, ss, ys, xs, cs, dest, raws, decodes) -> None:
        """What page *p* contributes: empty parts are filled here; uncompressed
        pieces go to *raws* and compressed segments to *decodes*, to run
        together on the pool.  A composed level (``TileLayout``: BIF) is
        planned piece by piece, each from its stored columns."""
        entry = self._page(p)
        if entry is None:
            dest[...] = self._nodata
            return
        layout = self._layout
        if layout is not None and layout.areas:
            self._plan_areas(p, entry, ss, ys, xs, cs, dest, raws, decodes)
            return
        if layout is None or not layout.pieces:
            self._plan_stored(p, entry, ss, ys, xs, cs, dest, raws, decodes)
            return
        band = layout.band
        for b in range(ys.start // band, (ys.stop - 1) // band + 1):
            y0, y1 = max(ys.start, b * band), min(ys.stop, (b + 1) * band)
            pieces = layout.pieces[b]
            for n, (composed, stored) in enumerate(pieces):
                end = pieces[n + 1][0] if n + 1 < len(pieces) else self._width
                x0, x1 = max(xs.start, composed), min(xs.stop, end)
                if x0 >= x1:
                    continue
                part = dest[:, y0 - ys.start:y1 - ys.start, x0 - xs.start:x1 - xs.start]
                self._plan_stored(p, entry, ss, slice(y0, y1),
                                  slice(stored + x0 - composed, stored + x1 - composed),
                                  cs, part, raws, decodes)

    def _plan_areas(self, p, entry, ss, ys, xs, cs, dest, raws, decodes) -> None:
        """``_plan_page`` for a level composed of areas of tile cells (iScan
        BIF, ``TileLayout.areas``): the fill value first, then each cell's
        part from its stored pixels.  A segment several cells need (lower
        levels: one stored tile holds many cells) is decoded once."""
        dest[...] = self._nodata
        mine = []
        for area in self._layout.areas:
            rows = [c for c in area.rows if c[0] < ys.stop and c[1] > ys.start]
            if not rows:
                continue
            cols = [c for c in area.cols if c[0] < xs.stop and c[1] > xs.start]
            for r0, r1, sr in rows:
                y0 = max(ys.start, r0)
                y1 = min(ys.stop, r1, r0 + self._length - sr)       # within the stored level
                if y0 >= y1:
                    continue
                for c0, c1, sc in cols:
                    x0 = max(xs.start, c0)
                    x1 = min(xs.stop, c1, c0 + self._stored_width - sc)
                    if x0 >= x1:
                        continue
                    part = dest[:, y0 - ys.start:y1 - ys.start, x0 - xs.start:x1 - xs.start]
                    self._plan_stored(p, entry, ss, slice(sr + y0 - r0, sr + y1 - r0),
                                      slice(sc + x0 - c0, sc + x1 - c0), cs, part, raws, mine)
        decodes.extend(self._merge_decodes(mine))

    def _merge_decodes(self, decodes) -> list:
        """*decodes* with the jobs of one segment made one: decoded once, its
        rows and columns of every job copied to each job's destination
        (``_Scatter``).  Segments decoded in parts (too large for the memory
        budget) keep their jobs."""
        groups: dict = {}
        for job in decodes:
            groups.setdefault((job[0], job[1]), []).append(job)
        out = []
        for jobs in groups.values():
            rows, cols, samples = self._segment_shape(jobs[0][1])
            if len(jobs) == 1 or _memory.should_stream(
                    rows * cols * samples * self._file_dtype.itemsize):
                out.extend(jobs)
                continue
            r0 = min(j[6][1].start for j in jobs)
            r1 = max(j[6][1].stop for j in jobs)
            c0 = min(j[6][2].start for j in jobs)
            c1 = max(j[6][2].stop for j in jobs)
            targets = [(j[5], slice(j[6][1].start - r0, j[6][1].stop - r0),
                        slice(j[6][2].start - c0, j[6][2].stop - c0)) for j in jobs]
            p, i, offset, count, jpegtables, _, part = jobs[0]
            out.append((p, i, offset, count, jpegtables, _Scatter(targets),
                        (part[0], slice(r0, r1), slice(c0, c1), part[3])))
        return out

    def _plan_stored(self, p, entry, ss, ys, xs, cs, dest, raws, decodes) -> None:
        """``_plan_page`` for rows *ys* and columns *xs* of page *p* as stored."""
        offsets, counts, jpegtables, handles = entry
        rows, cols = self._seg_rows, self._seg_cols
        r0, r1 = ys.start // rows, (ys.stop - 1) // rows + 1
        c0, c1 = xs.start // cols, (xs.stop - 1) // cols + 1
        per_sample = self._segs_down * self._segs_across
        for d, s in zip(dest, range(ss.start, ss.stop)):
            if self._raw and not self._tiled:
                self._plan_raw_strips(offsets, counts, s * per_sample, r0, r1, ys, xs, cs, d,
                                      raws, handles)
                continue
            for tr in range(r0, r1):
                for tc in range(c0, c1):
                    i = s * per_sample + tr * self._segs_across + tc
                    sy, sx = tr * rows, tc * cols
                    y0, y1 = max(ys.start, sy), min(ys.stop, sy + rows)
                    x0, x1 = max(xs.start, sx), min(xs.stop, sx + cols)
                    dst = d[y0 - ys.start:y1 - ys.start, x0 - xs.start:x1 - xs.start]
                    if not counts[i] or not offsets[i]:           # sparse segment
                        dst[...] = self._nodata
                    elif self._raw:                                # uncompressed tile
                        raws.append((handles, offsets[i], cols, (y0 - sy, y1 - sy),
                                     (x0 - sx, x1 - sx), cs, dst))
                    else:
                        decodes.append((p, i, offsets[i], counts[i], jpegtables, dst,
                                        (0, slice(y0 - sy, y1 - sy), slice(x0 - sx, x1 - sx), cs)))

    def _plan_raw_strips(self, offsets, counts, base, r0, r1, ys, xs, cs, d, raws,
                         handles) -> None:
        """Uncompressed strips: strips that follow each other in the file are
        one run, and runs are cut into pieces of about RAW_TASK_BYTES so a
        single large read still spreads over the pool."""
        rows, width = self._seg_rows, self._width
        row_bytes = width * self._contig * self._file_dtype.itemsize
        strip_bytes = rows * row_bytes
        per_task = max(1, RAW_TASK_BYTES // row_bytes)
        tr = r0
        while tr < r1:
            i = base + tr
            end = tr + 1
            while (end < r1 and offsets[base + end] == offsets[base + end - 1] + strip_bytes
                   and counts[base + end - 1] >= strip_bytes):
                end += 1
            sy = tr * rows
            y0, y1 = max(ys.start, sy), min(ys.stop, end * rows)
            if not counts[i] or not offsets[i]:
                d[y0 - ys.start:y1 - ys.start] = self._nodata
            else:
                for a in range(y0, y1, per_task):
                    b = min(y1, a + per_task)
                    raws.append((handles, offsets[i], width, (a - sy, b - sy), (xs.start, xs.stop),
                                 cs, d[a - ys.start:b - ys.start]))
            tr = end

    def _read_rect(self, fh, offset, stride, rows, cols, cs, dst) -> int:
        """Rows ``rows`` and columns ``cols`` of an uncompressed segment of
        width *stride* stored at *offset*, into *dst* (rows, cols, samples).
        Straight into *dst* when its memory has the file's layout (native
        byte order, all samples, contiguous rows); else through a buffer."""
        item, nc = self._file_dtype.itemsize, self._contig
        row_len = stride * nc
        direct = ((item == 1 or self._file_dtype.isnative)
                  and (cs.start, cs.stop) == (0, nc))
        if cols == (0, stride) and direct and dst.flags.c_contiguous:
            fh.seek(offset + rows[0] * row_len * item)
            _readinto(fh, dst, self._path)
            return dst.size
        width = cols[1] - cols[0]
        if (cols != (0, stride) and rows[1] - rows[0] > 1
                and (stride - width) * nc * item <= SEPARATE_READ_BYTES):
            # a few skipped bytes per row cost less than one more read per row (as in
            # LIF): read the span from the first row's columns to the last row's, in
            # chunks, and keep the columns asked for
            per_chunk = max(1, CHUNK_BYTES // (row_len * item))
            flat = np.empty(min(per_chunk, rows[1] - rows[0]) * row_len, self._file_dtype)
            read = 0
            for a in range(rows[0], rows[1], per_chunk):
                n = min(per_chunk, rows[1] - a)
                span = (n - 1) * row_len + width * nc
                fh.seek(offset + (a * stride + cols[0]) * nc * item)
                _readinto(fh, flat[:span], self._path)
                rows_view = np.lib.stride_tricks.as_strided(
                    flat, shape=(n, width, nc), strides=(row_len * item, nc * item, item))
                dst[a - rows[0]:a - rows[0] + n] = rows_view[..., cs]
                read += span
            return read
        if cols != (0, stride) and direct and dst[0].flags.c_contiguous:
            width = cols[1] - cols[0]
            for r in range(rows[0], rows[1]):
                fh.seek(offset + (r * stride + cols[0]) * nc * item)
                _readinto(fh, dst[r - rows[0]], self._path)
            return (rows[1] - rows[0]) * width * nc
        if cols == (0, stride):
            # whole rows are contiguous: read them in chunks
            per_chunk = max(1, CHUNK_BYTES // (row_len * item))
            buf = np.empty((min(per_chunk, rows[1] - rows[0]), stride, nc), self._file_dtype)
            for a in range(rows[0], rows[1], per_chunk):
                n = min(per_chunk, rows[1] - a)
                fh.seek(offset + a * row_len * item)
                _readinto(fh, buf[:n], self._path)
                dst[a - rows[0]:a - rows[0] + n] = buf[:n, :, cs]
            return (rows[1] - rows[0]) * row_len
        width = cols[1] - cols[0]
        buf = np.empty((width, nc), self._file_dtype)
        for r in range(rows[0], rows[1]):
            fh.seek(offset + (r * stride + cols[0]) * nc * item)
            _readinto(fh, buf, self._path)
            dst[r - rows[0]] = buf[:, cs]
        return (rows[1] - rows[0]) * width * nc

    def _decode_tasks(self, decodes):
        """For each collected segment: copy it from the cache, or yield a
        task that reads, decodes and copies it on a pool thread -- the whole
        segment when it fits the memory budget, else only the rows asked
        for, streamed (``_stream_into``)."""
        for p, i, offset, count, jpegtables, dst, part in decodes:
            seg = self.decode_cache.get((p, i))
            if seg is not None:
                dst[...] = seg[part]
                continue
            rows, cols, samples = self._segment_shape(i)
            nbytes = rows * cols * samples * self._file_dtype.itemsize
            if _memory.should_stream(nbytes) and self._streamable():
                yield lambda job=(i, offset, count, dst, part): self._stream_into(*job)
                continue
            if _memory.should_stream(nbytes) and self._codec in AREA_DECODERS:
                yield lambda job=(offset, count, dst, part): self._area_into(*job)
                continue
            what = (f"{self._path!r}: a {rows} x {cols} TIFF segment compressed with "
                    f"{getattr(self._key.compression, 'name', self._key.compression)}")
            if _memory.should_stream(nbytes) and self._codec == "jpeg":
                yield lambda job=(p, i, offset, count, jpegtables, dst, part), n=nbytes, w=what: \
                    self._jpeg_rows_into(*job, n, w)
                continue
            if not _memory.fits(nbytes):
                raise _memory.too_large(what, nbytes)
            yield lambda job=(p, i, offset, count, jpegtables, dst, part), n=nbytes, w=what: \
                self._reserved(n, w, self._decode_into, *job)

    def _area_into(self, offset, count, dst, part) -> int:
        """Rows ``part[1]`` and columns ``part[2]`` of a JPEG 2000 or JPEG XL
        segment too large to cache, decoded alone (OpenJPEG decodes only the
        code-blocks covering them, jxl-oxide the groups), in bands of rows
        within the budget.  Runs on a pool thread."""
        decode = AREA_DECODERS[self._codec]
        r0, r1, c0, c1 = part[1].start, part[1].stop, part[2].start, part[2].stop
        data = self._handles.read(offset, count)
        row_bytes = (c1 - c0) * self._contig * self._stored_dtype.itemsize
        per_band = max(1, min(STREAM_PIECE_BYTES, _memory.memory_limit() // 4) // row_bytes)
        for a in range(r0, r1, per_band):                   # bands within the budget
            b = min(r1, a + per_band)
            area = np.empty((b - a, c1 - c0, self._contig), self._stored_dtype)
            with _memory.reserve(area.nbytes, f"{self._path!r}: part of a segment"):
                got = decode(data, area, c0, a, c1, b)
                if (got[1], got[0], got[2]) != area.shape:
                    raise CorruptFileError(
                        f"{self._path!r}: {self._codec} area decodes to {got[1]} x {got[0]} x "
                        f"{got[2]}, expected {area.shape}")
                dst[a - r0:b - r0] = area[..., part[3]]
        return (r1 - r0) * (c1 - c0) * self._contig

    def _jpeg_rows_into(self, p, i, offset, count, jpegtables, dst, part, nbytes, what) -> int:
        """Rows ``part[1]`` of a JPEG segment too large to cache: cut out at
        its restart markers and decoded in bands of rows (``_jpeg_restarts``);
        without restart markers, or progressive, decoded whole within the
        memory limit.  Runs on a pool thread."""
        index = self._restart_index(p, i, offset, count, jpegtables)
        row_bytes = self._segment_shape(i)[1] * self._contig * self._stored_dtype.itemsize
        if not _jpeg_restarts.usable(index, row_bytes, _memory.fits):
            if not _memory.fits(nbytes):
                raise _memory.too_large(what + " that cannot be cut at restart markers", nbytes)
            return self._reserved(nbytes, what, self._decode_into,
                                  p, i, offset, count, jpegtables, dst, part)
        shift = len(jpegtables) - 4 if jpegtables else 0   # tables before the segment's header
        r0, r1 = part[1].start, part[1].stop
        piece = min(STREAM_PIECE_BYTES, _memory.memory_limit() // 4)
        for a, b, rows in _jpeg_restarts.read_rows(
                index, lambda s, e: self._handles.read(offset + s - shift, e - s), r0, r1,
                lambda data, out: _codecs.jpeg_decode_into(data, out, colour=self._jpeg_colour),
                (self._contig,), self._stored_dtype, piece,
                lambda n: _memory.reserve(n, f"{self._path!r}: rows of a JPEG segment")):
            dst[a - r0:b - r0] = rows[:, part[2], part[3]]
        return (r1 - r0) * index.width * self._contig

    def _restart_index(self, p, i, offset, count, jpegtables):
        """The ``RestartIndex`` of JPEG segment *i* of page *p* (None: it
        cannot be cut), built once from the whole compressed segment."""
        key = (p, i)
        if key not in self._restarts:
            with _memory.reserve(count, f"{self._path!r}: a compressed JPEG segment"):
                data = self._handles.read(offset, count)
                if jpegtables:                    # abbreviated stream: tables from JPEGTables
                    data = bytes(jpegtables[:-2]) + bytes(data[2:])
                index = _jpeg_restarts.RestartIndex.build(data)
            with self._lock:
                self._restarts[key] = index
        return self._restarts[key]

    @staticmethod
    def _reserved(nbytes, what, decode, *job) -> int:
        """*decode(*job)* holding *nbytes* of the memory budget."""
        with _memory.reserve(nbytes, what):
            return decode(*job)

    def _streamable(self) -> bool:
        """Whether this page's segments can be decoded row by row: a byte
        codec micro-reader streams, no bit reversal (FillOrder 2)."""
        codec = self._codec
        return (codec in _stream.STREAMABLE and _stream.streamable(codec)
                and self._key.fillorder == 1 and codec in BYTE_CODECS.values())

    def _stream_into(self, i, offset, count, dst, part) -> int:
        """Rows ``part[1]`` of segment *i*, decoded as a stream, into *dst*
        -- in pieces of rows, so a tall region of a wide segment never
        holds more than a piece.  Runs on a pool thread."""
        key = self._key
        codec = self._codec
        _, cols, samples = self._segment_shape(i)
        bits = key.bitspersample
        packed = bits != 8 * self._file_dtype.itemsize
        row_bytes = (cols * samples * bits + 7) // 8 if packed else             cols * samples * self._file_dtype.itemsize
        r0, r1 = part[1].start, part[1].stop
        per_piece = max(1, min(STREAM_PIECE_BYTES, _memory.memory_limit() // 4) // row_bytes)
        for a in range(r0, r1, per_piece):
            b = min(r1, a + per_piece)
            with _memory.reserve((b - a) * row_bytes, f"{self._path!r}: rows of a segment"):
                buf = np.empty((b - a) * row_bytes, np.uint8)
                n = _stream.read(self._path, offset, count, codec, a * row_bytes, buf,
                                 size=self._segment_shape(i)[0] * row_bytes)
                if n < buf.nbytes:                       # short segment: zeros, as decoded whole
                    buf[n:] = 0
                if packed:
                    rows_ = unpack(buf, (b - a, cols, samples), bits, self._file_dtype,
                                   key.parent.byteorder)
                else:
                    rows_ = buf.view(self._file_dtype).reshape(b - a, cols, samples)
                if self._predictor != 1:
                    rows_ = unpredict(rows_, self._predictor)
                dst[a - r0:b - r0] = rows_[:, part[2], part[3]]
        return (r1 - r0) * cols * samples

    def _decode_into(self, p, i, offset, count, jpegtables, dst, part) -> int:
        """Read and decode segment *i* of page *p*, copy ``seg[part]`` into
        *dst*, keep it in the cache if it is small enough; return the number
        of pixels decoded.  Runs on a pool thread."""
        data = self._handles.read(offset, count)
        if self._codec is not None:
            seg = self._decode_segment(data, i, jpegtables)
        else:
            kwargs = {"_fullsize": False}
            if self._key.compression in JPEG_COMPRESSIONS:
                kwargs.update(jpegtables=jpegtables, jpegheader=self._key.jpegheader)
            try:
                seg, _, _ = self._decode(data, i, **kwargs)
            except Exception as exc:                        # noqa: BLE001 - codec specific
                raise self._decode_error(exc) from exc
        dst[...] = seg[part]
        self.decode_cache.put((p, i), seg)
        return seg.size

    def _segment_shape(self, i: int) -> tuple:
        """(rows, cols, samples) of segment *i*: tiles are always whole;
        the last strip of a plane holds only the rows that are left."""
        rows = self._seg_rows
        if not self._tiled:
            strip = i % self._segs_down
            rows = min(rows, self._length - strip * rows)
        return rows, self._seg_cols, self._contig

    def _decode_segment(self, data, i: int, jpegtables) -> np.ndarray:
        """Segment *i* with micro-reader's own codecs -> (1, rows, cols,
        samples), the shape tifffile's decoder gives."""
        shape = self._segment_shape(i)
        codec = self._codec
        if codec in BYTE_CODECS.values():
            if self._key.fillorder == 2:          # bits of every stored byte reversed
                data = _codecs.reverse_bits(data)
            bits = self._key.bitspersample
            packed = bits != 8 * self._file_dtype.itemsize
            rows, cols, samples = shape
            run_bytes = (cols * samples * bits + 7) // 8     # packed rows start on a byte
            # the stored bytes: the samples themselves, or packed ones
            stored = np.empty(rows * run_bytes, np.uint8) if packed else \
                np.empty(shape, self._file_dtype)
            if codec == "none":
                n = min(len(data), stored.nbytes)
                memoryview(stored).cast("B")[:n] = memoryview(data)[:n]
            elif codec == "zstd":
                _codecs.zstd_decompress_into(data, stored)
                n = stored.nbytes
            else:
                n = _BYTE_DECODERS[codec](data, stored, partial=True)
            if n < stored.nbytes:                 # short segment (e.g. LZW without EOI): zeros
                memoryview(stored).cast("B")[n:] = bytes(stored.nbytes - n)
            seg = unpack(stored, shape, bits, self._file_dtype, self._key.parent.byteorder) \
                if packed else stored
            if self._predictor != 1:
                seg = unpredict(seg, self._predictor)
            return seg[None]
        seg = np.empty(shape, self._stored_dtype)
        if codec == "eer":
            _codecs.eer_decode_into(data, seg.reshape(shape[:2]), *eer_parameters(self._key))
            return seg[None]
        if codec == "jpeg":
            header = getattr(self._key, "jpegheader", None)
            if header:
                # NDPI: tifffile cuts the one big JPEG at its restart markers (McuStarts)
                # into tiles of one restart interval; each is the shared header, its size
                # patched to the tile (tifffile.ndpi_jpeg_tile), + its bytes + EOI
                data = b"".join((header, data, b"\xff\xd9"))
            elif jpegtables:                      # abbreviated stream: tables from JPEGTables
                data = bytes(jpegtables[:-2]) + bytes(data[2:])
            got = _codecs.jpeg_decode_into(data, seg, colour=self._jpeg_colour)
        else:
            got = _IMAGE_DECODERS[codec](data, seg)
        if (got[1], got[0], got[2]) != shape:
            raise CorruptFileError(
                f"{self._path!r}: segment {i} decodes to {got[1]} x {got[0]} x {got[2]}, "
                f"the TIFF tags say {shape[0]} x {shape[1]} x {shape[2]}")
        return seg[None]

    def _decode_error(self, exc: Exception) -> Exception:
        """A tifffile decode failure, explained when imagecodecs is missing."""
        key = self._key
        if isinstance(exc, ImportError) and "tifffile" in str(exc):
            # the Rust route without tifffile (a test-only dependency, MR56 stage 6)
            return UnsupportedFormatError(
                f"{self._path!r}: TIFF compression {key.compression} "
                f"({getattr(key.compression, 'name', '?')}) is decoded by tifffile and "
                "imagecodecs, which are not installed: pip install tifffile imagecodecs")
        try:
            import imagecodecs  # noqa: F401
        except ImportError:
            key = self._key
            return UnsupportedFormatError(
                f"{self._path!r}: TIFF compression {key.compression} "
                f"({getattr(key.compression, 'name', '?')}, predictor {key.predictor}, "
                f"{key.bitspersample}-bit, fill order {key.fillorder}) is decoded by "
                "imagecodecs, which is not installed: pip install imagecodecs")
        return CorruptFileError(f"{self._path!r}: {exc}")

    def _read_metadata(self):
        from ._tiff_metadata import tiff_metadata
        n = self.shape[self.axes.index("c")] if "c" in self.axes else 1
        return tiff_metadata(self, n, self._meta_cache)

    def _read_plane_positions(self):
        from ._tiff_metadata import tiff_plane_positions
        return tiff_plane_positions(self, self._meta_cache)

    def close(self) -> None:
        """This image is unusable afterwards; the file handles it shares with
        the other images of its series close with the file."""
        self._closed = True

    def _release(self) -> None:
        self._handles.close()
        self._file_handles.close()
        self.decode_cache.clear()
        _stream.forget(self._path)


class _TiffFile(File):
    backend = NAME

    def __init__(self, path, images, tif):
        self.format = tiff_format(tif)
        self._variant = _tiff_variants.kind(tif)    # the slide format whose metadata is read
        super().__init__(path, images)
        self._tif = tif

    def _declare_coordinate_systems(self):
        # OME Plane positions are stage readings (plan 4.6); the format is known
        # from the first page at open.  SVS, SCN and QPTIFF positions are on the
        # slide (4.11); the variant is the one whose metadata reader runs
        # (``_tiff_metadata.SLIDE_READERS`` takes the first flag in the same
        # order), known at open
        systems = []
        if self.format == "ome-tiff":
            systems.append(CoordinateSystem(STAGE))
        if self._variant in SLIDE_VARIANTS:
            systems.append(CoordinateSystem(SLIDE))
        return tuple(systems)

    def close(self) -> None:
        super().close()
        # every image's handles: also levels resolutions="base" leaves out of
        # images, and the native image behind an axes view (``_every_image``)
        for image in self._every_image():
            getattr(image, "_release", lambda: None)()
        self._tif.close()


#: the slide variants (``_tiff_variants.kind``) whose positions are on the
#: slide: SVS, SCN, QPTIFF (plan 4.11; BIF and Philips record none)
SLIDE_VARIANTS = ("svs", "scn", "qpi")
#: tifffile's file flags -> File.format, first match wins
TIFF_FORMATS = (("is_ome", "ome-tiff"), ("is_imagej", "imagej"), ("is_lsm", "lsm"),
                ("is_stk", "stk"), ("is_eer", "eer"), ("is_svs", "svs"), ("is_ndpi", "ndpi"),
                ("is_scn", "scn"), ("is_bif", "bif"), ("is_qpi", "qptiff"),
                ("is_philips", "philips"), ("is_ndtiff", "ndtiff"),
                ("is_mmstack", "micromanager"), ("is_scanimage", "scanimage"),
                ("is_sem", "zeiss-sem"))


def _mdgel_values(tif, series, key):
    """MD Gel's scaled values (tifffile's ``mdgel_metadata``: MDFileTag 2, the square
    roots, or 128, divided by a scale): (square, ScalePixel numerator, denominator) of a
    float32 series of integer pages; None otherwise (Workplan MR-18)."""
    if getattr(series, "kind", "") != "mdgel" or np.dtype(series.dtype) != np.float32 or \
            np.dtype(key.dtype).kind not in "iu":
        return None
    tags = tif.pages.first.tags
    if 33445 not in tags:
        tags = tif.pages[1].tags
    if tags.valueof(33445) not in (2, 128):
        return None
    n, d = tuple(tags.valueof(33446))[:2]
    return tags.valueof(33445) == 2, int(n), int(d)


def _mdgel_measured(stored, square: bool, n: int, d: int):
    """tifffile's MD Gel transform: float32, squared, times the scale."""
    a = stored.astype(np.float32)
    return (a ** 2 if square else a) * (n / d)


def _mdgel_warning(where: str, square: bool, n: int, d: int) -> str:
    if square:
        return (f"{where}: an MD Gel file storing the square roots of its values (MDFileTag 2): read as the "
                f"measured values, the stored values squared times ScalePixel {n}/{d}, as float32")
    return (f"{where}: an MD Gel file storing its values divided by a scale (MDFileTag 128): read as the "
            f"measured values, the stored values times ScalePixel {n}/{d}, as float32")


def tiff_format(tif) -> str:
    """The TIFF variant: a microscopy flavour tifffile recognises, else
    "bigtiff" or "tiff"."""
    for flag, name in TIFF_FORMATS:
        if getattr(tif, flag, False):
            return name
    return "bigtiff" if tif.is_bigtiff else "tiff"


def _images(tif, series: list, path: str, tiles: str, resolutions: str = "base",
            rename: dict = None) -> list:
    """The images of *series*: one per series and view / tile / position;
    each with its pyramid (tifffile's ``series.levels``) as ``resolutions``,
    listed as images of their own with *resolutions* = "all"."""
    plans, levels = [], set()
    for i, s in enumerate(series):
        where = f"{os.path.basename(path)!r} series {i}"
        letters, frame = translate_axes(s.axes, lsm=bool(tif.is_lsm),
                                        eer=bool(getattr(s.keyframe, "is_eer", False)),
                                        where=where, rename=rename, shape=s.shape,
                                        positions=s.kind in POSITION_KINDS)
        # frame axes of more than one index make images; size 1 is just fixed
        by_level: dict = {}
        for pos, level in enumerate(frame):
            if level and s.shape[pos] > 1:
                by_level.setdefault(level, []).append(pos)
        levels.update(level for level in by_level if level != "series")
        if scanimage_frame_rate(tif) is not None and "t" not in letters:
            letters = ["t" if letter == "z" else letter for letter in letters]
        filled = int(np.prod(s.shape[:-2]))
        if getattr(tif, "is_scanimage", False) and filled < len(tif.pages):
            warnings.warn(MissingImagesWarning(
                f"{path!r}: the file holds {len(tif.pages)} pages, of which {filled} fill its "
                "shape (an acquisition stopped early?): the last ones are not read"),
                stacklevel=4)
        plans.append((s, letters, frame, by_level))
    levels = [level for level in OTHER_INDICES if level in levels]
    if tiles == "mosaic" and "tile" in levels:
        raise UnsupportedFormatError(
            f"{path!r}: tiles='mosaic': micro-reader does not compose TIFF tiles "
            "(each tile is its own image)")
    listed = resolutions == "all"
    images, first_series = [], 0
    for n, (s, letters, frame, by_level) in enumerate(plans):
        positions = [pos for pos, level in enumerate(frame) if level]
        varying = [pos for pos in positions if s.shape[pos] > 1]
        first = None
        # lower resolution levels with the same axes (a pyramid shrinks y / x)
        lower = [lv for lv in list(getattr(s, "levels", None) or [s])[1:]
                 if len(lv.shape) == len(s.shape) and lv.axes == s.axes]
        level_first: dict = {}
        series_here = int(np.prod([s.shape[p] for p in by_level.get("series", [])]))
        # a Micro-Manager stack's positions are named by their labels (``_naming`` rule 3)
        labels = None
        if s.kind == "mmstack" and series_here > 1:
            from .micromanager import _labels
            labels = _labels((tif.micromanager_metadata or {}).get("Summary") or {})
        for values in itertools.product(*(range(s.shape[p]) for p in varying)):
            fixed = {pos: 0 for pos in positions}
            fixed.update(zip(varying, values))
            key = {"series": first_series + _ravel(fixed, by_level.get("series", []), s.shape)}
            for level in levels:
                key[level] = _ravel(fixed, by_level.get(level, []), s.shape)
            if listed:
                key["resolution"] = 0
            image = _TiffImage(tif, len(images), s, letters, fixed=fixed, key=key, share=first)
            image._series_index = n                 # position in the listed series
            position = _ravel(fixed, by_level.get("series", []), s.shape)
            if labels and position < len(labels):
                image._label = labels[position]
            first = first or image
            images.append(image)
            pyramid = [image]
            for k, level_series in enumerate(lower, start=1):
                level_image = _TiffImage(tif, len(images), level_series, letters, fixed=fixed,
                                        key={**key, "resolution": k},
                                        share=level_first.get(k))
                level_image._series_index = n
                level_first.setdefault(k, level_image)
                pyramid.append(level_image)
                if listed:
                    images.append(level_image)
            if len(pyramid) > 1:
                for member in pyramid:
                    member._resolutions = pyramid
        first_series += series_here
    images = _without_missing(images, path)
    images.sort(key=lambda im: tuple(im.index.values()))
    meta_cache: dict = {}                      # metadata parsed once per file
    for n, image in enumerate(images):
        image._position = n
        for member in image.resolutions:
            member._meta_cache = meta_cache
    return images


def _without_missing(images: list, path: str) -> list:
    """Micro-Manager / NDTiff series whose files are missing (tifffile lists
    their pages as None): a position without any page is left out, missing
    planes of the others read as zeros -- each with a
    ``MissingImagesWarning``."""
    kept, gone, holes, short = [], [], 0, []
    present: dict = {}                       # series -> pages present, over its lead axes
    for image in images:
        series = image._series
        if series.kind not in POSITION_KINDS:
            kept.append(image)
            continue
        if id(series) not in present:
            short.extend(_short_of_summary(image._tif, series))
            there = getattr(series, "present", None)     # the Rust model's series know it
            mask = there() if there is not None else \
                np.array([page is not None for page in series.pages], bool)
            whole = int(np.prod(image._lead_shape, dtype=np.int64))
            present[id(series)] = mask.reshape(image._lead_shape) if mask.size == whole else None
        mask = present[id(series)]
        if mask is None or mask.all():
            kept.append(image)
            continue
        mine = mask[tuple(image._fixed.get(i, slice(None)) for i in range(mask.ndim))]
        if not mine.any():
            gone.append(image.index)
            continue
        holes += int(mine.size - mine.sum())
        kept.append(image)
    if gone or holes or short:
        parts = list(short)
        if gone:
            parts.append(f"{len(gone)} position(s) without any plane left out ({gone})")
        if holes:
            parts.append(f"{holes} missing plane(s) read as zeros")
        warnings.warn(MissingImagesWarning(
            f"{path!r}: files of this Micro-Manager acquisition are missing: "
            + "; ".join(parts)), stacklevel=3)
    return kept


#: Micro-Manager Summary counts -> tifffile's axis letter
SUMMARY_AXES = {"Positions": "R", "Frames": "T", "Slices": "Z", "Channels": "C"}


def _short_of_summary(tif, series) -> list:
    """What an MMStack series lacks against its acquisition's ``Summary``
    (tifffile reads the subset it finds when files are missing)."""
    if series.kind != "mmstack":
        return []
    summary = (tif.micromanager_metadata or {}).get("Summary") or {}
    sizes = dict(zip(series.axes, series.shape))
    out = []
    for key, axis in SUMMARY_AXES.items():
        try:
            listed = int(summary.get(key, 0))
        except (TypeError, ValueError):
            continue
        if listed > sizes.get(axis, 1):
            out.append(f"{key.lower()}: {sizes.get(axis, 1)} of {listed} found")
    return out


def _ravel(fixed: dict, positions: list, shape) -> int:
    """The flat index of *fixed*'s values at *positions* (0 without any)."""
    if not positions:
        return 0
    return int(np.ravel_multi_index([fixed[p] for p in positions],
                                    [shape[p] for p in positions]))


#: tifffile's own readings of a file's metadata, switched off to read it as plain
#: pages (its OME-XML may even list planes in other files: tifffile would open them)
PLAIN_PAGES = {"is_ome": False, "is_imagej": False, "is_shaped": False}

#: what tifffile logs when a file ends before what it points to: it then drops the tag or the
#: page and goes on, so a cut file would read as a smaller image, or its pages as plain
#: pages, with no error.  ("MMStack is missing N pages" is not one: it is also a missing file
#: of a set, which is read with a warning.)
_TRUNCATED = re.compile(r"invalid value offset|invalid (page )?offset|invalid offset to page|"
                        r"missing data offset tag|corrupted IFD structure")


class _TiffLog(logging.Handler):
    """tifffile's warnings logged by one thread."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.thread, self.messages = threading.get_ident(), []
        self.tif = None                  # the TiffFile to close when the guard raises

    def emit(self, record):
        if record.thread == self.thread:
            self.messages.append(record.getMessage())

    def truncated(self):
        return next((m for m in self.messages if _TRUNCATED.search(m)), None)


def _tifffile_or_refuse(path: str, why: list = None):
    """tifffile, for a file the Rust parser leaves to it; without tifffile (it becomes a
    test-only dependency, Workplan MR56 stage 6) the Rust parser's reason is the error.
    *why*: what ``_tiff_rust.open_file`` noted (None: the Python route)."""
    try:
        import tifffile
        return tifffile
    except ImportError as exc:
        reason = why[0] if why else None
        if isinstance(reason, OSError):
            raise reason from None
        if isinstance(reason, ValueError):
            from . import _rust_error
            raise _rust_error.error(reason) from None
        if isinstance(reason, str):
            raise CorruptFileError(f"{path!r}: {reason} (truncated file?)") from None
        raise MicroReaderError(
            "reading TIFF needs tifffile (pip install tifffile), or micro-reader-core with "
            "MICRO_READER_TIFF=rust") from exc


@contextlib.contextmanager
def _truncation_guard(path: str):
    """Turn what a cut TIFF does to tifffile into ``CorruptFileError``: the warnings it
    logs while the file is opened, and the errors those leave behind (an ``IndexError``
    or ``KeyError`` on a dropped tag, ``TiffFileError`` on a page read later).  The
    end-of-file checks (``_check_complete``, ``_check_extent``) do not need the log, so
    an application that raises tifffile's log level above WARNING keeps most of this."""
    log = _TiffLog()
    logger = logging.getLogger("tifffile")
    logger.addHandler(log)
    try:
        yield log
        found = log.truncated()
        if found:
            raise CorruptFileError(f"{path!r}: {found} (truncated file?)")
    except BaseException as exc:
        if log.tif is not None:
            log.tif.close()
        if isinstance(exc, (MicroReaderError, OpenInstead)) or not isinstance(exc, Exception):
            raise
        tifffile = sys.modules.get("tifffile")      # only raised when tifffile read the file
        if tifffile is not None and isinstance(exc, tifffile.TiffFileError):
            raise CorruptFileError(f"{path!r}: {exc}") from exc
        found = log.truncated()
        if found:
            raise CorruptFileError(f"{path!r}: {found} (truncated file?)") from exc
        raise
    finally:
        logger.removeHandler(log)


def _check_complete(tif, path: str) -> None:
    """Raise ``CorruptFileError`` when *tif* lost pages to a truncation: no page
    could be read, or the last page tifffile read points to a next one past the
    end of the file (tifffile logs it and stops there, so a cut file would read
    as a smaller image, with no error)."""
    size = tif.filehandle.size
    try:
        n = len(tif.pages)
    except Exception as exc:                                     # noqa: BLE001 - any parse failure
        raise CorruptFileError(f"{path!r}: the page directory cannot be read ({exc}); "
                               "truncated file?") from exc
    if n == 0:
        raise CorruptFileError(f"{path!r}: no page can be read (truncated file?)")
    model = getattr(tif, "_model", None)
    if model is not None and hasattr(model, "last_next"):
        following = model.last_next()                # the Rust parser reads it (MR56)
        if following is None:
            raise CorruptFileError(f"{path!r}: the last page's directory ends early (truncated file?)")
    else:
        fmt, at = tif.tiff, tif.pages[-1].offset
        fh = tif.filehandle
        try:
            fh.seek(at)
            count = struct.unpack(fmt.tagnoformat, fh.read(fmt.tagnosize))[0]   # formats carry the byte order
            fh.seek(at + fmt.tagnosize + count * fmt.tagsize)
            raw = fh.read(fmt.offsetsize)
        except (OSError, struct.error) as exc:
            raise CorruptFileError(f"{path!r}: the last page's directory ends early (truncated file?)") from exc
        if len(raw) != fmt.offsetsize:
            raise CorruptFileError(f"{path!r}: the last page's directory ends early (truncated file?)")
        following = struct.unpack(fmt.offsetformat, raw)[0]
    if following >= size:
        raise CorruptFileError(f"{path!r}: page {n} is past the end of the file (byte {following} "
                               f"of {size}): truncated file?")


def _check_extent(series, path: str) -> None:
    """Raise ``CorruptFileError`` when the last page of a series (or of one of its
    levels) has data past the end of its file: the file was cut after its pages
    were written.  Earlier pages are checked when they are read."""
    for level in getattr(series, "levels", None) or [series]:
        page = next((p for p in reversed(level.pages) if p is not None), None)
        if page is None:
            continue
        size = page.parent.filehandle.size           # a series may span several files
        end = getattr(page, "data_end", None)        # the Rust model's pages know it
        if end is None:
            end = max((o + c for o, c in zip(page.dataoffsets, page.databytecounts) if c), default=0)
        if end > size:
            raise CorruptFileError(f"{page.parent.filehandle.path!r}: pixel data ends early, at "
                                   f"byte {size} of {end} (truncated file?)")


def open_pages(path: str) -> _TiffFile:
    """*path* as plain pages, whatever its own metadata says: for the members of
    a file set whose index file says what each page is (an OME companion,
    docs/COMPANION.md). One image per run of same-shaped pages, axes ``zyx``
    (``yx`` for a single page); ``File.pages``: IFD -> (image, page in it)."""
    with _truncation_guard(path) as guard:
        tif, why = None, None
        if _routes.rust("TIFF"):
            from . import _tiff_rust                   # the Rust model (MR25), as in open
            why = []
            tif = _tiff_rust.open_file(path, plain=True, why=why)
        if tif is None:
            tif = _tifffile_or_refuse(path, why).TiffFile(path, **PLAIN_PAGES)
        guard.tif = tif
        _check_complete(tif, path)
        return pages_file(tif, path)


def _imagej_stopped_early(tif, series: list) -> list:
    """The ImageJ series of a file holding fewer planes than its metadata names (an
    acquisition stopped early: ScanImage, 3 of 24 frames).

    tifffile 2026.11.12 and later drop such a series and list the pages as one generic
    series, so its planes would read as separate images without their axes; earlier
    versions kept the shape the metadata names.  micro-reader rebuilds that shape, so
    the file reads the same with any tifffile: the missing planes as zeros, with a
    MissingImagesWarning (``_SeriesImage``).  Only ImageJ's own plane order (czt) with
    one sample per pixel or RGB is rebuilt; anything else stays as tifffile lists it.
    """
    if not tif.is_imagej or len(series) != 1 or series[0].kind != "generic":
        return series
    meta = tif.imagej_metadata or {}
    if str(meta.get("order", "czt")).lower() not in ("czt", "default"):
        return series
    try:
        frames, slices, channels, images = (int(meta.get(k, 1)) for k in
                                            ("frames", "slices", "channels", "images"))
    except (TypeError, ValueError):
        return series
    pages = list(series[0].pages)
    page = pages[0] if pages else None
    if page is None or min(frames, slices, channels) < 1 or page.shaped[0] > 1:
        return series
    if channels > 1 and images == frames * slices and page.shaped[4] == channels:
        channels = 1                                    # RGB declared as channels
    lead = (frames, slices, channels)
    if int(np.prod(lead, dtype=np.int64)) <= len(pages):
        return series                                   # not a stopped acquisition
    # squeezed as tifffile lists its series (size-1 axes dropped, Y and X kept)
    dims = [(n, a) for n, a in zip(lead + tuple(page.shape), "TZC" + page.axes)
            if n > 1 or a in "YX"]
    shape, axes = tuple(n for n, _ in dims), "".join(a for _, a in dims)
    return [type(series[0])(pages, shape, page.dtype, axes, parent=tif,       # TiffPageSeries
                            name=series[0].name, kind="imagej")]


def plain_pages(tif) -> bool:
    """Whether tifffile already reads *tif* as plain pages (an OME ``BinaryOnly``
    stub has no image of its own, so tifffile lists its pages as they are)."""
    return all(getattr(s, "kind", "") in ("generic", "uniform") for s in tif.series)


def pages_file(tif, path: str) -> _TiffFile:
    """``open_pages`` of an already open *tif* whose series are plain pages
    (``plain_pages``); *tif* is closed on error."""
    if type(tif).__name__ == "RustTiffFile":
        # the images and plans on the Rust model (Workplan MR56 stage 4)
        from . import _tiff_model
        try:
            found = _tiff_model.pages_file(tif, path)
        except BaseException:
            tif.close()
            raise
        if found is not None:
            return found
    try:
        series = list(tif.series)
        if not series:
            raise CorruptFileError(f"{path!r} contains no image series")
        for s in series:
            _check_extent(s, path)
        images = _images(tif, series, path, "separate", "base", {"sequence": "z"})
        pages = {}
        for image in images:
            for k, page in enumerate(image._series.pages):
                if page is not None:
                    pages[page.index] = (image, k)
    except BaseException:
        tif.close()
        raise
    file = _TiffFile(path, images, tif)
    file.pages = pages
    return file


def _ome_plate(tif, path: str):
    """``plates=True`` on an OME-TIFF holding its own OME-XML with a ``Plate``
    (CQ1's ``MeasurementResult.ome.tif``): the file read as the companion it is
    (backends/companion.py: plates, wells, fields), when that reader can read
    it; else None, and it reads as before, without a plate.  A plane that names no
    file is one of this file's own (as tifffile writes a one-file OME-TIFF; Workplan
    MR33).  Takes over *tif* (closed) when it returns the file.  When every plane is
    the file's own (Harmony's stitched images) it returns the plate only
    (``companion.OwnPlate``): the TIFF backend makes the images, with the levels the
    file stores, and ``_put_plate`` places them (issue #40)."""
    if tif.is_micromanager or "<Plate" not in (tif.ome_metadata or ""):
        return None
    from . import companion as ome_set
    cls = ome_set._rust_companion()
    if cls is not None:
        # the Rust companion (Workplan MR56 stage 4): parsed and asked there
        try:
            if not cls(path, True, 4, False, ome_set._turbo()).has_places():
                return None
        except ValueError:
            return None                 # XML the companion route cannot read
    else:
        try:
            core = ome_set.load(path, own_planes=True)
        except (CorruptFileError, UnsupportedFormatError):
            return None                 # XML the companion route cannot read
        if not any(plate["places"] for plate in core.plates()):
            return None
    plan = ome_set.own_plate(path)
    if plan is not None:
        return plan                     # every plane its own: the TIFF's images (_put_plate)
    return _companion_plate(tif, path)


def _companion_plate(tif, path: str):
    """The plate of an OME-TIFF read as the companion its OME-XML is, or None (it reads
    without a plate). Takes over *tif* (closed) when it returns the file."""
    from . import companion as ome_set
    try:
        found = ome_set._CompanionFile(path, plates=True, own_planes=True)
    except ome_set.NotInItsSet:
        return None                     # a file its own OME-XML does not list (CQ1's MIP)
    tif.close()
    found.backend, found.format = NAME, "ome-tiff"
    return found


def _tczyx(image) -> tuple:
    sizes = dict(zip(image.axes, image.shape))
    return tuple(sizes.get(a, 1) for a in "tczyx")


def _put_plate(file, plan, path):
    """*file*, the TIFF backend's images of an OME-TIFF whose every plane is its own,
    with the plate of its OME-XML (``companion.own_plate``): each image of a field takes
    its plate index, its resolution levels with it (issue #40), and the images go in
    plate order as the companion route gives them. When the images do not match the
    OME-XML's (a series left out, another shape), the file reads as the companion
    instead, as before."""
    bases = [im for im in file.images if im.level == 0]
    by_series = {}
    for im in bases:
        n = im.index.get("series")
        if n is None or n in by_series:
            by_series = None
            break
        by_series[n] = im
    if by_series is None or any(n not in by_series or _tczyx(by_series[n]) != tuple(shape)
                                for n, shape in plan.shapes.items()):
        file.close()
        from . import companion as ome_set
        found = ome_set._CompanionFile(path, plates=True, own_planes=True)
        found.backend, found.format = NAME, "ome-tiff"
        return found
    order = {}
    for n, im in by_series.items():
        at = plan.index.get(n)
        order[id(im)] = (0, tuple(at.values()), n) if at is not None else (1, (), n)
    for n, at in plan.index.items():
        for level in by_series[n].resolutions:
            level.index = dict(at, **({"resolution": level.index["resolution"]}
                                      if "resolution" in level.index else {}))
    file.images.sort(key=lambda im: (order.get(id(im.resolutions[0]), (2, (), 0)), im.level))
    for k, im in enumerate(file.images):
        im._position = k
    file.plates = list(plan.plates)
    file._index_resolutions()
    file._bind_plates()
    return file


def open(path: str, tiles: str = "separate", resolutions: str = "base",  # noqa: A001 - backend protocol
         rename: dict = None, companion: bool = True, multifile: bool = True,
         plates: bool = False) -> _TiffFile:
    with _truncation_guard(path) as guard:
        tif, why = None, None
        if _routes.rust("TIFF"):
            # the Rust model (Workplan MR25) when asked for: MICRO_READER_TIFF=rust; tifffile
            # stays the default until the port matches it on every real-data TIFF
            from . import _tiff_rust
            why = []
            tif = _tiff_rust.open_file(path, why=why)
        if tif is None:
            tif = _tifffile_or_refuse(path, why).TiffFile(path)
        guard.tif = tif
        return _open(tif, path, tiles, resolutions, rename, companion, multifile, plates)


def open_older(path: str, tiles: str, resolutions: str, rename) -> _TiffFile:
    """*path* on the route before the Rust image model (tifffile's stand-in and the
    planning here): a file the model opened, read after the engine was switched off."""
    from . import _tiff_rust
    why = []
    tif = _tiff_rust.open_file(path, why=why)
    if tif is None:
        tif = _tifffile_or_refuse(path, why).TiffFile(path)
    with _truncation_guard(path) as guard:
        guard.tif = tif
        return _open(tif, path, tiles, resolutions, rename, False, True, False, model=False)


def _open(tif, path, tiles, resolutions, rename, companion, multifile, plates=False, model=True) -> _TiffFile:
    """``open`` of an open *tif*; closes it on error."""
    own_plate = None                    # the plate of an OME-TIFF whose planes are its own
    try:
        _check_complete(tif, path)
        if companion and tif.is_ome:
            # a BinaryOnly stub: its metadata is in an OME companion or another OME-TIFF
            # (docs/COMPANION.md); companion=False (internal: file sets, whose index file
            # decides) skips it.  multifile=True opens the set: the metadata file, as if it
            # had been opened; multifile=False this file, with that file's metadata (CO-2).
            # Not Micro-Manager stacks: their files are split by size (see owner).
            from . import companion
            if multifile and not tif.is_micromanager:
                target = companion.metadata_file_of(path, tif)
                if target is not None:
                    raise OpenInstead(target)
            view = companion.member_view(path, tif)    # takes over *tif* when it is one
            if view is None and not multifile and not tif.is_micromanager:
                # a multi-file OME-TIFF: only the planes this file holds (not a
                # Micro-Manager stack: its files are split by size, see owner)
                view = companion.single_file_view(path, tif)
            if view is not None:
                return view
            plate = _ome_plate(tif, path) if plates and multifile else None
            if isinstance(plate, companion.OwnPlate):
                own_plate = plate               # put on the images made below (_put_plate)
            elif plate is not None:
                return plate
        elif companion and multifile:
            # a data file of an older scanR plate (no OME companion): its descriptor
            # opens the plate; multifile=False this one plane (backends/scanr.py)
            from . import scanr
            target = scanr.old_plate_of(path)
            if target is not None:
                raise OpenInstead(target)
        if model and type(tif).__name__ == "RustTiffFile":
            # the images and read plans on the Rust model (Workplan MR25, MR56); None:
            # segments the read engine does not decode yet, read as below
            from . import _tiff_model
            found = _tiff_model.open(tif, path, tiles, resolutions, rename)
            if found is not None:
                return found if own_plate is None else _with_plate(found, own_plate, path)
        first = tif.pages[0]
        if first.description.startswith("[ImarisDataSet]") and first.subfiletype & 1:
            # Imaris 3 (.ims before the HDF5 format): an RGB thumbnail (a reduced image),
            # then the planes in an order its description defines; read as a plain TIFF it
            # gives the wrong images.  Imaris's TIFF export writes the same description on
            # full-size planes: those are plain TIFFs
            raise UnsupportedFormatError(
                f"{path!r}: Imaris 3 file (a TIFF with an '[ImarisDataSet]' description) is not "
                "supported yet; Imaris 5 files (HDF5) are")
        if first.tags.get(65200) is not None and (path.lower().endswith(".flex") or len(tif.pages) > 1):
            # PerkinElmer Opera Flex (the FlexXML tag, several pages): its pages are the fields,
            # time points and channels of a well, which only that XML orders; read as a plain
            # TIFF they would be loose pages.  The flex backend reads files named .flex (it
            # comes first); one renamed, or opened with backend="tiff", ends here.  Harmony
            # and Columbus planes carry the tag too, one plane per file: those are plain TIFFs
            # (the members of their plates)
            raise UnsupportedFormatError(
                f"{path!r}: PerkinElmer Opera Flex file (a TIFF with a FlexXML tag): the flex "
                "backend reads it as a plate when it is named .flex (micro_reader.open(path, "
                "backend='flex'))")
        series = _imagej_stopped_early(tif, list(tif.series))
        if tif.is_lsm:
            # Zeiss LSM stores a small RGB preview of every plane (reduced
            # pages); Bio-Formats does not list them, and neither does
            # micro-reader: they are not data
            series = [s for s in series if not s.keyframe.is_reduced]
        # whole-slide variants: the series Bio-Formats lists, BIF tile placement
        series = _tiff_variants.select(tif, series)
        if not series:
            raise CorruptFileError(f"{path!r} contains no image series")
        for s in series:
            _check_extent(s, path)
        images = _images(tif, series, path, tiles, resolutions, rename)
    except BaseException:
        tif.close()
        raise
    found = _TiffFile(path, images, tif)
    return found if own_plate is None else _with_plate(found, own_plate, path)


def _with_plate(file, plan, path):
    """``_put_plate``; *file* closed on error."""
    try:
        return _put_plate(file, plan, path)
    except BaseException:
        file.close()
        raise
