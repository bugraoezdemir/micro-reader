"""Leica LEI (backends/lei.py on the Rust module lei): a set written here (a z stack of two
channels, an x-z scan left out with a warning) reads back exactly, with its pixel sizes and
colours; a real LCS set, when present, against its TIFFs (tifffile) and LCS's own dump."""
from __future__ import annotations

import os
import re
import struct
import warnings

import numpy as np
import pytest

import micro_reader                                                # noqa: E402
from micro_reader.backends import lei as lei_backend               # noqa: E402

pytestmark = pytest.mark.skipif(not lei_backend._CORE, reason="micro-reader-core without lei_index")
tifffile = pytest.importorskip("tifffile")

DIM = {"x": 120, "y": 121, "z": 122, "t": 116, "ch": 0x00680063}


def chars(s):
    raw = (s + "\0").encode("utf-16-le")
    return struct.pack("<I", len(raw) // 2) + raw


def nbytes(s):
    raw = (s + "\0").encode("utf-16-le")
    return struct.pack("<I", len(raw)) + raw


def block(bid, body):
    return struct.pack("<4I", bid, 0, 2000, len(body)) + body


def series_blocks(name, files, w, h, dims, luts):
    """dims: [(name, size, stride, length)]."""
    slot = 512
    images = struct.pack("<5I", len(files), w, h, 8, 1) + b"".join(
        (f + "\0").encode("utf-16-le").ljust(slot, b"\0") for f in files)
    d = struct.pack("<4I", 2000, 10, 1, 8) + chars("255.0") + chars("0.0") + chars("I") + struct.pack("<II", 2000, len(dims))
    for n, size, stride, length in dims:
        d += struct.pack("<3I", DIM[n], size, stride) + chars(length) + chars("0.000000e+000 m")
    d += nbytes(name) + nbytes("")
    lut = struct.pack("<II", len(luts), DIM["ch"])
    for n in luts:
        lut += struct.pack("<4IB", 1000, 512, 0x02000000, 0, 0) + nbytes(n) + struct.pack("<iI", -1, 1)
    return {15: block(15, images), 20: block(20, d), 70: block(70, lut)}


def write_lei(path, series):
    """series: [blocks dict]; writes the header, the blocks and the directories."""
    body = bytearray(b"IIII" + struct.pack("<III", 0x016033F0, 0x26000000, 0))
    dirs = []
    for blocks in series:
        offsets = {}
        for bid, raw in blocks.items():
            offsets[bid] = len(body)
            body += raw
        dirs.append(offsets)
    at = []
    for offsets in dirs:
        at.append(len(body))
        body += struct.pack("<I", len(offsets) + 1) + b"".join(struct.pack("<II", k, v) for k, v in offsets.items())
        body += struct.pack("<II", 0, 0)                     # next: patched below
    struct.pack_into("<I", body, 12, at[0])
    for k, a in enumerate(at[:-1]):
        n = struct.unpack_from("<I", body, a)[0]
        struct.pack_into("<I", body, a + 4 + 8 * (n - 1) + 4, at[k + 1])
    with open(path, "wb") as fh:
        fh.write(bytes(body))


def test_a_written_set(tmp_path):
    rng = np.random.default_rng(4)
    w, h, nz = 16, 12, 3
    data = rng.integers(0, 255, (2, nz, h, w)).astype(np.uint8)           # c, z, y, x
    files = []
    for z in range(nz):
        for c in range(2):
            name = f"s_z{z:03}_ch{c:02}.tif"
            tifffile.imwrite(tmp_path / name, data[c, z])
            files.append(name)
    xz = ["l_ch00.tif", "l_ch01.tif"]
    for n in xz:
        tifffile.imwrite(tmp_path / n, data[0, 0])
    p = str(tmp_path / "exp.lei")
    write_lei(p, [
        series_blocks("stack", files, w, h, [("x", w, 1, "8.000000e-006 m"), ("y", h, w, "6.000000e-006 m"),
                                             ("ch", 2, w * h, "0.000000e+000"), ("z", nz, 2 * w * h, "-2.000000e-006 m")],
                      ["Red", "Green"]),
        series_blocks("line", xz, w, h, [("x", w, 1, "8.000000e-006 m"), ("z", h, w, "6.000000e-006 m"),
                                         ("ch", 2, w * h, "0.000000e+000")], ["Red", "Gray"]),
    ])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        f = micro_reader.open(p)
    with f:
        assert any("'line'" in str(c.message) and "line scan" in str(c.message) for c in caught)
        assert (f.backend, f.format, len(f.images)) == ("lei", "leica-lei", 1)
        im = f.images[0]
        assert im.shape == (1, 2, nz, h, w) and im._extra["name"] == "stack"
        np.testing.assert_array_equal(im.read()[0], data)
        md = im.metadata
        assert {k: round(v.value, 6) for k, v in md.pixel_sizes.items()} == {"x": 0.5, "y": 0.5, "z": 1.0}
        assert [c.color for c in md.channels] == ["#FF0000", "#00FF00"]
        assert {os.path.basename(s) for s in f._side_files()} == set(xz)


ROOT = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                    "formats", "lei", "unc-mhmf-buccal-070723", "070723-buccal")


@pytest.mark.skipif(not os.path.isdir(ROOT), reason="LEI sample not present")
def test_a_real_set_against_its_tiffs_and_dump():
    lei = os.path.join(ROOT, "070723-buccal.lei")
    dump = open(os.path.join(ROOT, "070723-buccal.txt"), encoding="latin-1").read()
    voxel = {m.group(1): [float(v) for v in re.findall(rf"Voxel-{m.group(1)}[^\n]*?\t\t([\d.]+)", dump)]
             for m in re.finditer(r"Voxel-(Width|Depth)", dump)}
    names = [n.rstrip("\0") for n in re.findall(r"Series Name:\t(.+?) *\r?\n", dump)]
    with pytest.warns(UserWarning, match="02-xz"):
        f = micro_reader.open(lei)
    with f:
        assert [im._extra["name"] for im in f.images] == [n for n in names if n != "02-xz"]
        for im in f.images:
            k = names.index(im._extra["name"])
            assert round(im.metadata.pixel_sizes["x"].value, 6) == voxel["Width"][k]
            if im.shape[2] > 1:
                assert round(im.metadata.pixel_sizes["z"].value, 6) == voxel["Depth"][k]
        stack = f.images[-1]
        assert stack.shape == (1, 2, 69, 512, 512)
        for c, z in ((0, 0), (1, 0), (0, 40), (1, 68)):
            ref = tifffile.imread(os.path.join(ROOT, f"070723-buccal_02-z-Series_z{z:03}_ch{c:02}.tif"))
            np.testing.assert_array_equal(np.asarray(stack[0, c, z]), ref)
