"""AmiraMesh / Avizo lattices (backends/amira.py on the Rust module amira): files written
here (both byte orders, HxZip with and without its size, HxByteRLE, ASCII, several
fields, components, units) read back; the OME samples, whose AmiraMesh exports of one
TIFF match that TIFF."""
from __future__ import annotations

import glob
import os
import zlib

import numpy as np
import pytest

import micro_reader                                              # noqa: E402
from micro_reader.backends import amira as amira_backend         # noqa: E402

pytestmark = pytest.mark.skipif(not amira_backend._CORE, reason="micro-reader-core without AmiraModel")

TYPES = {"byte": "u1", "short": "i2", "ushort": "u2", "int": "i4", "float": "f4", "double": "f8"}


def _rle(b: bytes) -> bytes:
    """HxByteRLE: runs (count < 128, then the value) and literals (0x80 | count, then the bytes)."""
    out, i = bytearray(), 0
    while i < len(b):
        j = i
        while j < len(b) and j - i < 127 and b[j] == b[i]:
            j += 1
        if j - i >= 3:
            out += bytes([j - i, b[i]])
            i = j
            continue
        j = i
        while j < len(b) and j - i < 127 and not (j + 2 < len(b) and b[j] == b[j + 1] == b[j + 2]):
            j += 1
        out += bytes([0x80 | (j - i)]) + b[i:j]
        i = j
    return bytes(out)


def write_am(path, fields, *, order="<", encoding=None, header="AmiraMesh", unit=None,
             bbox=(0, 1, 0, 1, 0, 1), zip_size=True, ascii=False):
    """An AmiraMesh lattice with *fields* [(name, type, array z y x [c])] on one lattice."""
    z, y, x = fields[0][2].shape[:3]
    kind = "ASCII" if ascii else ("BINARY-LITTLE-ENDIAN" if order == "<" else "BINARY")
    head = [f"# {header} {kind} 2.1", "", f"define Lattice {x} {y} {z}", "", "Parameters {"]
    if unit:
        head += ["    Units {", f'        Coordinates "{unit}"', "    }"]
    head += ["    Nested {", "        BoundingBox 9 9 9 9 9 9", "    }",
             f'    Content "{x}x{y}x{z}",', "    BoundingBox " + " ".join(map(str, bbox)) + ",",
             '    CoordType "uniform"', "}", ""]
    bodies = []
    for k, (name, ty, a) in enumerate(fields, 1):
        comps = a.shape[3] if a.ndim == 4 else 1
        t = ty if comps == 1 else f"{ty}[{comps}]"
        data = np.ascontiguousarray(a, np.dtype(TYPES[ty]).newbyteorder(order)).tobytes()
        enc = ""
        if ascii:
            data = (" ".join(str(v) for v in a.reshape(-1).tolist()) + "\n").encode()
        elif encoding == "HxZip":
            data = zlib.compress(data)
            enc = f"(HxZip,{len(data) if zip_size else 0})"
        elif encoding == "HxByteRLE":
            data = _rle(data)
            enc = f"(HxByteRLE,{len(data)})"
        head.append(f"Lattice {{ {t} {name} }} @{k}{enc}")
        bodies.append(f"@{k}\n".encode("latin-1") + data + b"\n")
    text = "\n".join(head + ["", "# Data section follows", ""]).encode("latin-1")
    with open(path, "wb") as f:
        f.write(text + b"".join(bodies))
    return path


def _read(path):
    """Each image's pixels and the image (its file left open: the tests read it on)."""
    f = micro_reader.open(str(path))
    assert f.backend == "amira" and f.format == "amiramesh"
    return [(np.asarray(im[:]), im) for im in f.images]


RNG = np.random.default_rng(3)


@pytest.mark.parametrize("ty", list(TYPES))
@pytest.mark.parametrize("order", ["<", ">"])
def test_raw_round_trip(tmp_path, ty, order):
    a = RNG.integers(0, 100, (3, 5, 7)).astype(TYPES[ty])
    path = write_am(tmp_path / "a.am", [("Data", ty, a)], order=order, unit="\xb5m", bbox=(0, 6, 0, 8, 0, 1))
    (got, im), = _read(path)
    assert im.axes == "tczyx" and got.shape == (1, 1, 3, 5, 7)
    np.testing.assert_array_equal(got[0, 0], a)
    np.testing.assert_array_equal(np.asarray(im[:, :, 1:3, 2:4, 3:6])[0, 0], a[1:3, 2:4, 3:6])
    sizes = im.metadata.pixel_sizes
    assert sizes["x"] == micro_reader.Quantity(1.0, "micrometer")    # (6 - 0) / (7 - 1)
    assert sizes["y"] == micro_reader.Quantity(2.0, "micrometer")
    assert sizes["z"] == micro_reader.Quantity(0.5, "micrometer")


@pytest.mark.parametrize("encoding, zip_size", [("HxZip", True), ("HxZip", False), ("HxByteRLE", True)])
def test_compressed(tmp_path, encoding, zip_size):
    a = np.zeros((4, 9, 11), np.uint8)
    a[1:3, 2:7, 3:9] = RNG.integers(0, 255, (2, 5, 6))
    path = write_am(tmp_path / "c.am", [("Data", "byte", a)], encoding=encoding, header="Avizo", zip_size=zip_size)
    (got, im), = _read(path)
    np.testing.assert_array_equal(got[0, 0], a)
    np.testing.assert_array_equal(np.asarray(im[:, :, 2:4])[0, 0], a[2:4])
    assert im.metadata.pixel_sizes == {}                            # no Units: none assumed


def test_ascii_and_fields_with_components(tmp_path):
    a = RNG.integers(0, 50, (2, 3, 4)).astype(np.int16)
    path = write_am(tmp_path / "t.am", [("Data", "short", a)], ascii=True)
    (got, _), = _read(path)
    np.testing.assert_array_equal(got[0, 0], a)
    v = RNG.random((2, 3, 4, 3)).astype(np.float32)
    labels = RNG.integers(0, 4, (2, 3, 4)).astype(np.uint8)
    path = write_am(tmp_path / "f.am", [("Vectors", "float", v), ("Labels", "byte", labels)])
    (gv, iv), (gl, il) = _read(path)
    assert iv.shape == (1, 3, 2, 3, 4) and il.shape == (1, 1, 2, 3, 4)
    np.testing.assert_array_equal(np.moveaxis(gv[0], 0, -1), v)
    np.testing.assert_array_equal(gl[0, 0], labels)
    np.testing.assert_array_equal(np.asarray(iv[:, 1:3, 1:2])[0], np.moveaxis(v[1:2, :, :, 1:3], -1, 0))


def test_refusals(tmp_path):
    (tmp_path / "s.am").write_bytes(b"# AmiraMesh BINARY-LITTLE-ENDIAN 2.1\n\ndefine Vertices 3\n\n"
                                    b"Vertices { float[3] Coordinates } @1\n\n@1\n" + bytes(36))
    with pytest.raises(micro_reader.UnsupportedFormatError, match="define Lattice"):
        micro_reader.open(str(tmp_path / "s.am"))
    a = np.ones((2, 8, 8), np.uint16)
    path = write_am(tmp_path / "t.am", [("Data", "ushort", a)])
    data = open(path, "rb").read()
    open(path, "wb").write(data[:-40])
    with pytest.raises(micro_reader.CorruptFileError, match="needs"):
        micro_reader.open(str(path))


SAMPLES = sorted(glob.glob(os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                                        "formats", "amira", "**", "BF_Check*.am"), recursive=True))


@pytest.mark.parametrize("path", SAMPLES or [None])
def test_samples_match_their_tiff(path):
    if path is None:
        pytest.skip("no AmiraMesh samples")
    tifffile = pytest.importorskip("tifffile")
    ref = tifffile.imread(os.path.join(os.path.dirname(path), "BF_Check.tif"))
    (got, _), = _read(path)
    np.testing.assert_array_equal(got[0, 0, 0], ref)
