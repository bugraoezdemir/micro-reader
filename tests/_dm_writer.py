"""A minimal Gatan DM3 / DM4 writer for tests: ``ImageList`` with an optional RGB
thumbnail first, then images with ``Data``, ``DataType``, ``Dimensions`` and
``Calibrations/Dimension`` (scale, origin, units), the data little-endian."""
from __future__ import annotations

import struct

import numpy as np

DATA_TYPES = {np.dtype("int16"): 1, np.dtype("float32"): 2, np.dtype("uint8"): 6, np.dtype("int32"): 7,
              np.dtype("int8"): 9, np.dtype("uint16"): 10, np.dtype("uint32"): 11, np.dtype("float64"): 12}
ELEMENTS = {np.dtype("int16"): 2, np.dtype("int32"): 3, np.dtype("uint16"): 4, np.dtype("uint32"): 5,
            np.dtype("float32"): 6, np.dtype("float64"): 7, np.dtype("uint8"): 10, np.dtype("int8"): 9}


class _W:
    def __init__(self, version):
        self.v4 = version == 4

    def count(self, n):
        return struct.pack(">Q" if self.v4 else ">I", n)

    def data(self, name, info, payload):
        body = b"%%%%" + self.count(len(info)) + b"".join(self.count(i) for i in info) + payload
        head = struct.pack(">BH", 21, len(name)) + name.encode()
        return head + (struct.pack(">Q", len(body)) if self.v4 else b"") + body

    def group(self, name, entries):
        body = b"\x00\x01" + self.count(len(entries)) + b"".join(entries)
        head = struct.pack(">BH", 20, len(name)) + name.encode()
        return head + (struct.pack(">Q", len(body)) if self.v4 else b"") + body

    def long(self, name, v):
        return self.data(name, [3], struct.pack("<i", v))

    def float(self, name, v):
        return self.data(name, [6], struct.pack("<f", v))

    def units(self, name, text):
        units = text.encode("utf-16-le")
        return self.data(name, [20, 4, len(units) // 2], units)

    def image(self, data, data_type, calibration):
        dims = list(data.shape[::-1])                      # fastest first
        elem = ELEMENTS.get(data.dtype, 10)
        raw = np.ascontiguousarray(data).astype(data.dtype.newbyteorder("<")).tobytes()
        count = len(raw) // data.dtype.itemsize if elem != 10 or data.dtype.itemsize == 1 else len(raw)
        cal = [self.group("", [self.float("Origin", o), self.float("Scale", s), self.units("Units", u)])
               for s, o, u in calibration]
        return self.group("", [self.group("ImageData", [
            self.group("Calibrations", [self.group("Dimension", cal)]),
            self.data("Data", [20, elem, count], raw),
            self.long("DataType", data_type),
            self.group("Dimensions", [self.long("", d) for d in dims]),
        ])])


def write_dm(path, images, *, version=4, thumbnail=True):
    """*images*: [(array (z) y x, [(scale, origin, units)] fastest first)]."""
    w = _W(version)
    entries = []
    if thumbnail:
        thumb = np.zeros((8, 8), np.uint32)
        entries.append(w.image(thumb.view(np.uint8).reshape(8, 32), 23, [(1, 0, ""), (1, 0, "")]))
    for data, cal in images:
        entries.append(w.image(data, DATA_TYPES[data.dtype], cal))
    root = b"\x00\x01" + w.count(1) + w.group("ImageList", entries)
    head = struct.pack(">I", version) + (struct.pack(">Q", len(root)) if w.v4 else struct.pack(">I", len(root))) + struct.pack(">I", 1)
    with open(path, "wb") as f:
        f.write(head + root + b"\x00" * 8)
