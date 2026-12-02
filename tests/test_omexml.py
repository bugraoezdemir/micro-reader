"""OME-XML files holding their own pixels (backends/omexml.py on the Rust module omexml):
files written here (byte orders, zlib / bzip2, a block of several planes, dimension orders,
several images, metadata) read back exactly; the refusals; OME's own sample files, when
present, against a reading with ElementTree and base64."""
from __future__ import annotations

import base64
import bz2
import glob
import os
import xml.etree.ElementTree as ET
import zlib

import numpy as np
import pytest

import micro_reader                                                # noqa: E402
from micro_reader import CorruptFileError, UnsupportedFormatError  # noqa: E402
from micro_reader.backends import omexml as omexml_backend         # noqa: E402

pytestmark = pytest.mark.skipif(not omexml_backend._CORE, reason="micro-reader-core without OmeXmlModel")

TYPES = {"uint8": "u1", "int8": "i1", "uint16": "u2", "int16": "i2", "uint32": "u4", "int32": "i4",
         "float": "f4", "double": "f8"}
NS = "http://www.openmicroscopy.org/Schemas/OME/2016-06"


def planes_in_order(data, order):
    """data (t, c, z, y, x) -> its planes in DimensionOrder `order` (e.g. "XYZCT")."""
    t, c, z = data.shape[:3]
    sizes = {"T": t, "C": c, "Z": z}
    out = []
    a, b, d = order[2:]
    for k in range(sizes[d]):
        for j in range(sizes[b]):
            for i in range(sizes[a]):
                at = {a: i, b: j, d: k}
                out.append(data[at["T"], at["C"], at["Z"]])
    return out


def bindata(blobs, big, compression):
    out = []
    for raw in blobs:
        if compression == "zlib":
            raw = zlib.compress(raw)
        elif compression == "bzip2":
            raw = bz2.compress(raw)
        attrs = f' BigEndian="{"true" if big else "false"}"'
        if compression:
            attrs += f' Compression="{compression}"'
        out.append(f'<BinData{attrs} Length="0">{base64.b64encode(raw).decode()}</BinData>')
    return "\n".join(out)


def image_xml(data, kind, order="XYZCT", big=False, compression=None, joined=False, number=0, extra="",
              channels=""):
    t, c, z, y, x = data.shape
    dt = np.dtype((">" if big else "<") + TYPES[kind])
    planes = [p.astype(dt).tobytes() for p in planes_in_order(data, order)]
    blobs = [b"".join(planes)] if joined else planes
    return (f'<Image ID="Image:{number}" Name="im{number}"><Pixels ID="Pixels:{number}" DimensionOrder="{order}" '
            f'Type="{kind}" SizeX="{x}" SizeY="{y}" SizeZ="{z}" SizeC="{c}" SizeT="{t}" {extra}>{channels}'
            f'{bindata(blobs, big, compression)}</Pixels></Image>')


def write(path, *images):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f'<?xml version="1.0" encoding="UTF-8"?>\n<OME xmlns="{NS}">{"".join(images)}</OME>')
    return str(path)


@pytest.mark.parametrize("kind,big,compression,order,joined", [
    ("uint8", False, None, "XYZCT", False),
    ("uint16", True, None, "XYCTZ", False),
    ("int16", False, "zlib", "XYTZC", False),
    ("float", True, "bzip2", "XYZTC", False),
    ("double", False, None, "XYCZT", True),
    ("int32", True, "zlib", "XYZCT", True),
])
def test_written_files_read_back(tmp_path, kind, big, compression, order, joined):
    rng = np.random.default_rng(3)
    data = (rng.random((2, 3, 4, 5, 7)) * 200).astype(TYPES[kind])
    p = write(tmp_path / "a.ome.xml", image_xml(data, kind, order, big, compression, joined))
    with micro_reader.open(p) as f:
        im = f.images[0]
        assert (f.backend, f.format, len(f.images), im.shape, im.dtype) == ("omexml", "ome-xml", 1, data.shape,
                                                                            np.dtype(TYPES[kind]))
        np.testing.assert_array_equal(im.read(), data)
        np.testing.assert_array_equal(np.asarray(im[1, 0:2, 1:3, 2:4, 1:6]), data[1, 0:2, 1:3, 2:4, 1:6])


def test_several_images_and_their_metadata(tmp_path):
    a = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(1, 2, 1, 3, 4)
    b = np.arange(5 * 6, dtype=np.uint16).reshape(1, 1, 1, 5, 6) * 100
    chans = '<Channel ID="Channel:0:0" Name="DAPI" EmissionWavelength="461"/><Channel ID="Channel:0:1" Name="GFP"/>'
    p = write(tmp_path / "two.ome",
              image_xml(a, "uint8", extra='PhysicalSizeX="0.25" PhysicalSizeY="0.5" PhysicalSizeYUnit="nm"',
                        channels=chans),
              image_xml(b, "uint16", number=1))
    with micro_reader.open(p) as f:
        assert [im.index for im in f.images] == [{"series": 0}, {"series": 1}]
        assert [im._extra["name"] for im in f.images] == ["im0", "im1"]
        np.testing.assert_array_equal(f.images[0].read(), a)
        np.testing.assert_array_equal(f.images[1].read(), b)
        md = f.images[0].metadata
        assert (md.pixel_sizes["x"].value, md.pixel_sizes["x"].unit) == (0.25, "micrometer")
        assert (md.pixel_sizes["y"].value, md.pixel_sizes["y"].unit) == (0.5, "nanometer")
        assert [c.name for c in md.channels] == ["DAPI", "GFP"]
        assert md.channels[0].emission_wavelength.value == 461


def test_refusals(tmp_path):
    one = np.zeros((1, 1, 1, 2, 2), np.uint8)
    good = image_xml(one, "uint8")
    cases = [
        (good.replace("</Pixels>", '<TiffData IFD="0"/></Pixels>'), UnsupportedFormatError, "TiffData"),
        (good.replace("AAAAAA==", ""), UnsupportedFormatError, "no pixels"),
        (good.replace('Type="uint8"', 'Type="bit"'), UnsupportedFormatError, "bit"),
        (good.replace("AAAAAA==", "AAAA"), CorruptFileError, "3 bytes, its 1 planes take 4"),
        (good.replace("AAAAAA==", "AA$AAA=="), CorruptFileError, "base64"),
        (good.replace('BigEndian="false"', 'BigEndian="false" Compression="lzw"'), UnsupportedFormatError, "lzw"),
    ]
    for k, (body, kind, words) in enumerate(cases):
        assert body != good, k
        p = write(tmp_path / f"r{k}.ome.xml", body)
        with pytest.raises(kind, match=words) as info:
            with micro_reader.open(p) as f:
                f.images[0].read()
        assert str(info.value).count(repr(p)) == 1, str(info.value)
        assert "unsupported:" not in str(info.value) and "malformed:" not in str(info.value)


ROOT = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                    "formats", "companion")


@pytest.mark.skipif(not glob.glob(os.path.join(ROOT, "ome-xml-20*")), reason="OME-XML samples not present")
def test_ome_samples_equal_a_plain_reading():
    read = 0
    for path in sorted(glob.glob(os.path.join(ROOT, "ome-xml-20*", "*.xml"))):
        root = ET.parse(path).getroot()
        images = [e for e in root if e.tag.endswith("}Image")]
        pixels = [[x for x in e if x.tag.endswith("}Pixels")][0] for e in images]
        bins = [[x for x in p if x.tag.endswith("}BinData")] for p in pixels]
        if not all(b and all((x.text or "").strip() for x in b) for b in bins):
            continue                                   # no pixels in the XML: not this reader's
        if any(len(b) != int(p.get("SizeZ")) * int(p.get("SizeC")) * int(p.get("SizeT")) for p, b in zip(pixels, bins)):
            continue                                   # minimum-specification: a 7-byte stub
        with micro_reader.open(path) as f:
            assert f.backend == "omexml" and len(f.images) == len(images)
            for im, p, b in zip(f.images, pixels, bins):
                big = (b[0].get("BigEndian") or p.get("BigEndian") or "false") == "true"
                dt = np.dtype((">" if big else "<") + TYPES[p.get("Type") or p.get("PixelType")])
                y, x = int(p.get("SizeY")), int(p.get("SizeX"))
                want = np.empty(im.shape, dt)
                sizes = dict(zip("tcz", im.shape[:3]))
                for i, e in enumerate(b):
                    at, rest = {}, i
                    for a in p.get("DimensionOrder")[2:].lower():
                        at[a], rest = rest % sizes[a], rest // sizes[a]
                    want[at["t"], at["c"], at["z"]] = np.frombuffer(base64.b64decode(e.text), dt).reshape(y, x)
                np.testing.assert_array_equal(im.read(), want)
        read += 1
    assert read >= 70
