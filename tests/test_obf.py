"""OBF (backends/obf.py on the Rust module obf): files written here (raw and zlib with flush
points, contiguous and chunked as stack version 6 writes them, short writes, stacks left
out) read back; the OME samples against their bytes (raw stacks) and a whole-stream zlib
decode (compressed stacks), and v4 against v6 of the same data."""
from __future__ import annotations

import glob
import os
import struct
import warnings
import zlib

import numpy as np
import pytest

import micro_reader                                              # noqa: E402
from micro_reader.backends import obf as obf_backend             # noqa: E402

pytestmark = pytest.mark.skipif(not obf_backend._CORE, reason="micro-reader-core without ObfModel")

TYPES = {np.dtype("u1"): 0x01, np.dtype("i1"): 0x02, np.dtype("<u2"): 0x04, np.dtype("<i2"): 0x08,
         np.dtype("<u4"): 0x10, np.dtype("<i4"): 0x20, np.dtype("<f4"): 0x40, np.dtype("<f8"): 0x80}
METRE, SECOND = (0,), (2,)


def _si(power_of=None):
    b = bytearray(80)
    for k in range(9):
        struct.pack_into("<ii", b, 8 * k, 1 if power_of == (k,) else 0, 1)
    struct.pack_into("<d", b, 72, 1.0)
    return bytes(b)


def _stored(raw: bytes, compress: bool, flush_block: int):
    """The stored stream and its flush points (where each block after the first starts)."""
    if not compress:
        return raw, []
    c, out, points = zlib.compressobj(5), bytearray(), []
    for k in range(0, len(raw), flush_block or len(raw)):
        out += c.compress(raw[k:k + (flush_block or len(raw))])
        if flush_block:
            out += c.flush(zlib.Z_FULL_FLUSH)
            points.append(len(out))
    out += c.flush()
    return bytes(out), points[:-1]


def write_obf(path, stacks):
    """*stacks*: dicts {name, data (stored order reversed: e.g. t z y x), labels (first
    fastest), lengths, units, compress, flush_block, pieces (>1: chunked), written}."""
    head = bytearray(b"OMAS_BF\n\xff\xff") + struct.pack("<I", 2) + struct.pack("<Q", 34) + struct.pack("<I", 0)
    head += struct.pack("<Q", 0)                              # no file metadata
    assert len(head) == 34
    body = bytearray(head)
    for k, s in enumerate(stacks):
        data = np.ascontiguousarray(s["data"])
        sizes = data.shape[::-1]
        rank = len(sizes)
        raw = data.tobytes()
        written = s.get("written")
        if written is not None:
            raw = raw[:written * data.itemsize]
        stored, points = _stored(raw, s.get("compress", False), s.get("flush_block", 0))
        name = s["name"].encode()
        pieces = s.get("pieces", 1)
        cut = [len(stored) * j // pieces for j in range(pieces + 1)]
        junk = b"\xab" * 37
        layout, chunks = bytearray(), []
        for j in range(pieces):
            if j:
                layout += junk
                chunks.append((cut[j], len(layout)))
            layout += stored[cut[j]:cut[j + 1]]
        if pieces > 1:
            layout += junk
        res = list(sizes) + [1] * (15 - rank)
        lengths = list(s.get("lengths", [0.0] * rank)) + [0.0] * (15 - rank)
        hdr = bytearray(b"OMAS_BF_STACK\n\xff\xff") + struct.pack("<II", 6, rank) + struct.pack("<15I", *res)
        hdr += struct.pack("<15d", *lengths) + struct.pack("<15d", *([0.0] * 15))
        hdr += struct.pack("<IIIII", TYPES[data.dtype], 1 if s.get("compress") else 0, 5, len(name), 0)
        start = len(body)
        position = start + 368 + len(name)
        footer_size = 1468
        tail = bytearray()
        for label in s["labels"]:
            tail += struct.pack("<I", len(label)) + label.encode()
        for p in points:
            tail += struct.pack("<Q", p)
        for lg, fp in chunks:
            tail += struct.pack("<QQ", lg, fp)
        nxt = 0 if k == len(stacks) - 1 else position + len(layout) + footer_size + len(tail)
        hdr += struct.pack("<Q", 0) + struct.pack("<QQ", len(layout), nxt)
        assert len(hdr) == 368
        foot = bytearray(struct.pack("<I", footer_size)) + bytes(60) + bytes(60) + struct.pack("<I", 0)
        units = s.get("units", [None] * rank)
        foot += _si() + b"".join(_si(u) for u in units) + b"".join(_si() for _ in range(15 - rank))
        samples = written if written is not None else int(np.prod(sizes))
        foot += struct.pack("<QQQQI", len(points), s.get("flush_block", 0), 0, 0, 6)
        foot += struct.pack("<QQQ", 0, samples, len(chunks))
        assert len(foot) == footer_size
        body += hdr + name + layout + foot + tail
    with open(path, "wb") as f:
        f.write(bytes(body))
    return path


def _open(path):
    f = micro_reader.open(str(path))
    assert f.backend == "obf" and f.format == "obf"
    return f


RNG = np.random.default_rng(5)
XYZT = ["ExpControl X", "ExpControl Y", "ExpControl Z", "Time"]


@pytest.mark.parametrize("compress, flush_block, pieces", [
    (False, 0, 1), (False, 0, 3), (True, 0, 1), (True, 1000, 1), (True, 1000, 4), (True, 0, 3)])
@pytest.mark.parametrize("dtype", ["<i2", "u1", "<f4"])
def test_round_trip(tmp_path, compress, flush_block, pieces, dtype):
    data = RNG.integers(0, 60, (3, 4, 11, 13)).astype(dtype)          # t z y x
    path = write_obf(tmp_path / "a.obf", [dict(name="STED", data=data, labels=XYZT, lengths=[2.6e-6, 2.2e-6, 1e-6, 3.0],
                                               units=[METRE, METRE, METRE, SECOND], compress=compress,
                                               flush_block=flush_block, pieces=pieces)])
    f = _open(path)
    im = f.images[0]
    assert im.name == "STED" and im.axes == "tzyx" and im.shape == data.shape
    np.testing.assert_array_equal(np.asarray(im[:]), data)
    np.testing.assert_array_equal(np.asarray(im[1:3, 2:4, 3:9, 4:12]), data[1:3, 2:4, 3:9, 4:12])
    sizes = im.metadata.pixel_sizes
    assert (sizes["x"].unit, sizes["z"].unit, sizes["t"].unit) == ("micrometer", "micrometer", "second")
    assert (sizes["x"].value, sizes["z"].value, sizes["t"].value) == pytest.approx((0.2, 0.25, 1.0))


def test_several_stacks_short_write_and_left_out(tmp_path):
    a = RNG.integers(0, 9, (2, 5, 7)).astype("<u2")
    b = RNG.integers(0, 9, (3, 5, 7)).astype("<u2")
    flim = RNG.integers(0, 9, (5, 7, 16)).astype("<u2")
    stacks = [dict(name="one", data=a, labels=["X", "Y", "Z"]),
              dict(name="lifetime", data=flim, labels=["SPCM lifetime", "X", "Y"]),
              dict(name="short", data=b, labels=["X", "Y", "T"], compress=True, flush_block=64, written=2 * 35 + 9)]
    path = write_obf(tmp_path / "s.obf", stacks)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        f = _open(path)
    texts = [str(x.message) for x in w]
    assert any("lifetime histograms" in t for t in texts)
    assert any("holds 79 of its 105 samples" in t for t in texts)
    one, short = f.images
    assert (one.name, short.name) == ("one", "short") and short.axes == "tyx"
    np.testing.assert_array_equal(np.asarray(one[:]), a)
    expected = b.copy().reshape(-1)
    expected[79:] = 0
    np.testing.assert_array_equal(np.asarray(short[:]).reshape(-1), expected)


def test_refusals(tmp_path):
    data = np.zeros((2, 3, 4), "<u2")
    path = write_obf(tmp_path / "w.obf", [dict(name="w", data=data, labels=["X", "Y", "Wavelength"])])
    with pytest.raises(micro_reader.UnsupportedFormatError, match="Wavelength"):
        micro_reader.open(str(path))
    (tmp_path / "bad.obf").write_bytes(b"OMAS_BF\n\xff\xff" + struct.pack("<IQI", 2, 999, 0) + bytes(8))
    with pytest.raises(micro_reader.CorruptFileError):
        micro_reader.open(str(tmp_path / "bad.obf"))


ROOT = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")), "formats", "obf")


def _by_name(path):
    return {getattr(im, "source", im)._stack["name"]: im for im in micro_reader.open(path).images}


def _raw_stacks(path):
    """Each stack's stored bytes (contiguous files): name -> (data, compressed)."""
    d = open(path, "rb").read()
    pos, out = struct.unpack_from("<Q", d, 14)[0], {}
    while pos:
        nl, dl = struct.unpack_from("<II", d, pos + 336)
        comp = struct.unpack_from("<I", d, pos + 328)[0]
        disk, nxt = struct.unpack_from("<QQ", d, pos + 352)
        data = pos + 368 + nl + dl
        out[d[pos + 368:pos + 368 + nl].decode()] = (d[data:data + disk], comp == 1)
        pos = nxt
    return out


@pytest.mark.skipif(not glob.glob(os.path.join(ROOT, "**", "test-v4.obf"), recursive=True), reason="no OBF samples")
def test_samples():
    v4 = glob.glob(os.path.join(ROOT, "**", "v4"), recursive=True)[0]
    v6 = os.path.join(os.path.dirname(v4), "v6")
    for name in ("test-v4.obf", "test-v4-uncompressed.obf"):
        path = os.path.join(v4, name)
        ims = _by_name(path)
        for stack, (stored, compressed) in _raw_stacks(path).items():
            got = np.asarray(ims[stack][:]).reshape(-1)
            ref = np.frombuffer(zlib.decompressobj().decompress(stored) if compressed else stored, "<i2")
            np.testing.assert_array_equal(got, ref[:got.size])
    for a, b in (("test-v4.obf", "test-v6.obf"), ("test-v4-uncompressed.obf", "test-v6-uncompressed.obf")):
        x, y = _by_name(os.path.join(v4, a)), _by_name(os.path.join(v6, b.replace("v4", "v6")))
        assert set(x) == set(y)
        for k in x:                                             # chunked v6 = contiguous v4
            np.testing.assert_array_equal(np.asarray(x[k][:]), np.asarray(y[k][:]))


STACK_TYPES = {0x01: "u1", 0x02: "i1", 0x04: "<u2", 0x08: "<i2", 0x10: "<u4", 0x20: "<i4", 0x40: "<f4", 0x80: "<f8"}
OTHER_SOURCES = sorted(glob.glob(os.path.join(ROOT, "zenodo-*", "*.obf")))


@pytest.mark.parametrize("path", OTHER_SOURCES or [None], ids=lambda p: os.path.basename(p) if p else "none")
def test_other_sources_equal_their_stored_stacks(path):
    """Zenodo OBF files of other labs (STED of embryos and mitochondria, a simulated ISM set):
    each image equals its stack's stored data, decoded with Python's zlib in the stored type."""
    if path is None:
        pytest.skip("no other OBF sources")
    d = open(path, "rb").read()
    pos, stacks = struct.unpack_from("<Q", d, 14)[0], []
    while pos:
        dtype, comp = struct.unpack_from("<II", d, pos + 324)
        nl, dl = struct.unpack_from("<II", d, pos + 336)
        disk, nxt = struct.unpack_from("<QQ", d, pos + 352)
        data = pos + 368 + nl + dl
        stored = d[data:data + disk]
        stacks.append(np.frombuffer(zlib.decompressobj().decompress(stored) if comp == 1 else stored, STACK_TYPES[dtype]))
        pos = nxt
    with micro_reader.open(path) as f:
        got = [np.asarray(im[:]).reshape(-1) for im in f.images]
    assert len(got) == len(stacks)
    for g, ref in zip(got, stacks):
        np.testing.assert_array_equal(g, ref[:g.size])
