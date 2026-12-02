"""A minimal MIRAX (.mrxs) writer for tests: Slidedat.ini, Index.dat (hierarchical records
per zoom level, nonhierarchical records for the position map and associated images) and
one data file, with PNG (lossless) or JPEG images. Layout as OpenSlide documents it."""
from __future__ import annotations

import io
import os
import struct

import numpy as np

SLIDE_ID = "0123456789ABCDEF0123456789ABCDEF"


def _encode(a: np.ndarray, fmt: str) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format=fmt, **({"quality": 95} if fmt == "JPEG" else {}))
    return buf.getvalue()


def write_mrxs(path: str, levels: list, images_x: int, images_y: int, *, divisions: int = 1,
               positions=None, overlap: float = 0.0, image_size=(16, 16), fmt: str = "PNG",
               fill_bgr: int = 0xFFFFFF, filters=None, associated: dict = None, mpp: float = 0.5):
    """*levels*: per zoom level (concat exponent, {image index: array (h, w, 3)}), level 0
    first; *positions*: per camera photo (x, y) in level-0 pixels (a position map), or
    None (the nominal grid); *filters*: [(name, storing number, (r, g, b))] for a
    fluorescence slide; *associated*: {"ScanDataLayer_SlideThumbnail": array, ...}."""
    folder = os.path.splitext(path)[0]
    os.makedirs(folder, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"")
    data = bytearray(b"01.02" + SLIDE_ID.encode() + b"000" + b"\0" * 256)
    hier_items = []                                     # per level: [(index, offset, length, 0)]
    for _exp, imgs in levels:
        items = []
        for index, a in sorted(imgs.items()):
            blob = _encode(a, fmt)
            items.append((index, len(data), len(blob), 0))
            data += blob
        hier_items.append(items)
    nonhier = []                                        # (name, value, offset, length) or None
    if positions is not None:
        blob = b"".join(struct.pack("<Bii", 1, x, y) for x, y in positions)
        nonhier.append(("VIMSLIDE_POSITION_BUFFER", "default", len(data), len(blob)))
        data += blob
    for value, a in (associated or {}).items():
        blob = _encode(a, "JPEG")
        nonhier.append(("Scan data layer", value, len(data), len(blob)))
        data += blob
    with open(os.path.join(folder, "Data0000.dat"), "wb") as fh:
        fh.write(bytes(data))

    # the index: header, then the two root tables, then records and pages
    index = bytearray(b"01.02" + SLIDE_ID.encode())
    hier_root_at = len(index)
    index += b"\0" * 8
    n_hier = len(levels)
    hier_root = len(index)
    index += b"\0" * (4 * n_hier)
    nonhier_root = len(index)
    index += b"\0" * (4 * max(1, len(nonhier)))
    struct.pack_into("<ii", index, hier_root_at, hier_root, nonhier_root)

    def pages(items, width):
        record = len(index)
        index.extend(b"\0" * 8)                         # leading 0, first page pointer
        first = len(index)
        index.extend(struct.pack("<ii", 0, 0))          # an empty first page
        second = len(index)
        index.extend(struct.pack("<ii", len(items), 0))
        for it in items:
            index.extend(struct.pack("<" + "i" * width, *it))
        struct.pack_into("<i", index, first + 4, second)
        struct.pack_into("<ii", index, record, 0, first)
        return record

    for z, items in enumerate(hier_items):
        struct.pack_into("<i", index, hier_root + 4 * z, pages(items, 4))
    for k, (_n, _v, off, length) in enumerate(nonhier):
        struct.pack_into("<i", index, nonhier_root + 4 * k, pages([(0, 0, off, length, 0)], 5))
    with open(os.path.join(folder, "Index.dat"), "wb") as fh:
        fh.write(bytes(index))

    h, w = image_size
    lines = ["[GENERAL]", f"SLIDE_ID = {SLIDE_ID}", f"IMAGENUMBER_X = {images_x}",
             f"IMAGENUMBER_Y = {images_y}", f"CameraImageDivisionsPerSide = {divisions}",
             "OBJECTIVE_MAGNIFICATION = 20",
             "SLIDE_TYPE = " + ("SLIDE_TYPE_FLUORESCENCE" if filters else "SLIDE_TYPE_BRIGHTFIELD"),
             "[HIERARCHICAL]", "INDEXFILE = Index.dat", f"HIER_COUNT = {2 if filters else 1}",
             f"NONHIER_COUNT = {len(nonhier)}", "HIER_0_NAME = Slide zoom level",
             f"HIER_0_COUNT = {len(levels)}"]
    for z in range(len(levels)):
        lines += [f"HIER_0_VAL_{z} = ZoomLevel_{z}", f"HIER_0_VAL_{z}_SECTION = LAYER_0_LEVEL_{z}_SECTION"]
    if filters:
        lines += ["HIER_1_NAME = Slide filter level", f"HIER_1_COUNT = {len(filters)}"]
        for k in range(len(filters)):
            lines += [f"HIER_1_VAL_{k} = FilterLevel_{k}", f"HIER_1_VAL_{k}_SECTION = LAYER_1_LEVEL_{k}_SECTION"]
    for k, (name, value, _o, _l) in enumerate(nonhier):
        lines += [f"NONHIER_{k}_NAME = {name}", f"NONHIER_{k}_COUNT = 1", f"NONHIER_{k}_VAL_0 = {value}",
                  f"NONHIER_{k}_VAL_0_SECTION = NONHIERLAYER_{k}_LEVEL_0_SECTION"]
    lines += ["[DATAFILE]", "FILE_COUNT = 1", "FILE_0 = Data0000.dat"]
    for z, (exp, _imgs) in enumerate(levels):
        lines += [f"[LAYER_0_LEVEL_{z}_SECTION]", f"IMAGE_FILL_COLOR_BGR = {fill_bgr}",
                  f"MICROMETER_PER_PIXEL_X = {mpp * 2 ** z}", f"MICROMETER_PER_PIXEL_Y = {mpp * 2 ** z}",
                  f"DIGITIZER_WIDTH = {w}", f"DIGITIZER_HEIGHT = {h}",
                  f"OVERLAP_X = {overlap / 2 ** z}", f"OVERLAP_Y = {overlap / 2 ** z}",
                  f"IMAGE_CONCAT_FACTOR = {exp}", f"IMAGE_FORMAT = {fmt}"]
    for k, (name, storing, (r, g, b)) in enumerate(filters or []):
        lines += [f"[LAYER_1_LEVEL_{k}_SECTION]", f"FILTER_NAME = {name}", f"STORING_CHANNEL_NUMBER = {storing}",
                  f"COLOR_R = {r}", f"COLOR_G = {g}", f"COLOR_B = {b}"]
    for k, (name, value, _o, _l) in enumerate(nonhier):
        lines += [f"[NONHIERLAYER_{k}_LEVEL_0_SECTION]"]
        if value == "ScanDataLayer_SlideThumbnail":
            lines += ["THUMBNAIL_IMAGE_TYPE = JPEG"]
    with open(os.path.join(folder, "Slidedat.ini"), "w", encoding="utf-8-sig") as fh:
        fh.write("\n".join(lines) + "\n")
    return folder
