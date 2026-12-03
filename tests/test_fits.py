"""FITS (backends/fits.py on the Rust module fits): files written here (image extensions after
an empty primary, tables stepped over, the unsigned BZERO convention for each width, BSCALE not
applied, a fourth axis along t) read back exactly; the refusals; NASA's sample files, when
present, against their headers' DATAMIN / DATAMAX."""
from __future__ import annotations

import glob
import os

import numpy as np
import pytest

import micro_reader                                                # noqa: E402
from micro_reader import UnsupportedFormatError                    # noqa: E402
from micro_reader.backends import fits as fits_backend             # noqa: E402

pytestmark = pytest.mark.skipif(not fits_backend._CORE, reason="micro-reader-core without FitsModel")

BITPIX = {np.dtype("u1"): 8, np.dtype("i2"): 16, np.dtype("i4"): 32, np.dtype("i8"): 64,
          np.dtype("f4"): -32, np.dtype("f8"): -64}


def header(cards):
    text = "".join(f"{c:<80}" for c in list(cards) + ["END"])
    return (text + " " * (-len(text) % 2880)).encode("ascii")


def card(key, value):
    return f"{key:<8}= {value:>20}"


def hdu(data=None, primary=False, extra=(), stored=None, kind="IMAGE"):
    """An HDU of `data` (x fastest; stored as `stored`, default its own type), big endian."""
    first = [card("SIMPLE", "T")] if primary else [card("XTENSION", f"'{kind:<8}'")]
    if data is None:
        return header(first + [card("BITPIX", 8), card("NAXIS", 0)] + list(extra))
    raw = np.asarray(data if stored is None else stored)
    dims = [card(f"NAXIS{k + 1}", n) for k, n in enumerate(raw.shape[::-1])]
    tail = [] if primary else [card("PCOUNT", 0), card("GCOUNT", 1)]
    body = raw.astype(raw.dtype.newbyteorder(">")).tobytes()
    return header(first + [card("BITPIX", BITPIX[raw.dtype]), card("NAXIS", raw.ndim)] + dims + tail + list(extra)) \
        + body + b"\0" * (-len(body) % 2880)


def test_extensions_tables_and_types(tmp_path):
    rng = np.random.default_rng(8)
    f32 = rng.normal(0, 1, (3, 4, 5)).astype("f4")
    i32 = rng.integers(-2 ** 31, 2 ** 31 - 1, (6, 7)).astype("i4")
    table = np.zeros((40, 12), "u1")                                # stepped over (BITPIX 8, 2 axes)
    p = str(tmp_path / "a.fits")
    with open(p, "wb") as fh:
        fh.write(hdu(primary=True, extra=[card("EXTEND", "T")]) + hdu(f32, extra=["EXTNAME = 'SCI'"])
                 + hdu(table, kind="BINTABLE") + hdu(i32))
    with micro_reader.open(p) as f:
        assert (f.backend, f.format, f.hdus) == ("fits", "fits", ["PRIMARY", "IMAGE", "BINTABLE", "IMAGE"])
        a, b = f.images
        assert (a.shape, a.dtype, a._extra["name"], a._extra["hdu"]) == ((1, 1, 3, 4, 5), np.float32, "SCI", 1)
        np.testing.assert_array_equal(a.read()[0, 0], f32)
        np.testing.assert_array_equal(a[0, 0, 1:3, 2:4, 1:4], f32[1:3, 2:4, 1:4])
        np.testing.assert_array_equal(b.read()[0, 0, 0], i32)
        assert b._extra["hdu"] == 3 and a.metadata.pixel_sizes == {}


@pytest.mark.parametrize("unsigned, stored, bzero", [("u2", "i2", 32768), ("u4", "i4", 2147483648),
                                                     ("u8", "i8", 9223372036854775808), ("i1", "u1", -128)])
def test_the_unsigned_convention(tmp_path, unsigned, stored, bzero):
    info = np.iinfo(unsigned)
    values = np.array([[info.min, info.min + 1, 0, 1], [info.max - 1, info.max, 7, 100]], dtype=unsigned)
    shift = np.int64(bzero) if unsigned != "u8" else None
    raw = (values.astype(np.int64) - shift).astype(stored) if shift is not None else (values ^ np.uint64(1 << 63)).view("i8")
    p = str(tmp_path / f"{unsigned}.fits")
    with open(p, "wb") as fh:
        fh.write(hdu(values, primary=True, stored=raw, extra=[card("BZERO", bzero), card("BSCALE", 1)]))
    with micro_reader.open(p) as f:
        im = f.images[0]
        assert im.dtype == np.dtype(unsigned) and im._extra["unsigned"]
        np.testing.assert_array_equal(im.read()[0, 0, 0], values)


def test_bscale_is_not_applied_and_a_fourth_axis_is_t(tmp_path):
    data = np.arange(2 * 3 * 2 * 4, dtype="i2").reshape(2, 3, 2, 4)      # NAXIS4 2, NAXIS3 3
    p = str(tmp_path / "scaled.fits")
    with open(p, "wb") as fh:
        fh.write(hdu(data, primary=True, extra=[card("BZERO", 5), card("BSCALE", "0.5")]))
    with micro_reader.open(p) as f:
        im = f.images[0]
        assert (im.shape, im.dtype, im._extra["unsigned"]) == ((2, 1, 3, 2, 4), np.int16, False)
        np.testing.assert_array_equal(im.read()[:, 0], data)
        np.testing.assert_array_equal(im[1:2, 0, 2:3], data[1:2, 2:3])
        assert ("BSCALE", "0.5") in im._extra["cards"]


def test_a_file_of_tables_only_and_five_axes_are_refused(tmp_path):
    p = str(tmp_path / "table.fits")
    with open(p, "wb") as fh:
        fh.write(hdu(primary=True) + hdu(np.zeros((3, 8), "u1"), kind="BINTABLE"))
    with pytest.raises(UnsupportedFormatError, match="without image data"):
        micro_reader.open(p)
    q = str(tmp_path / "five.fits")
    with open(q, "wb") as fh:
        fh.write(hdu(np.zeros((2, 1, 1, 2, 2), "f4"), primary=True))
    with pytest.raises(UnsupportedFormatError, match="5 axes"):
        micro_reader.open(q)


ROOT = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                    "formats", "fits", "nasa-samples")


@pytest.mark.skipif(not os.path.isdir(ROOT), reason="NASA FITS samples not present")
def test_nasa_samples_equal_their_datamin_datamax():
    # the WFPC2 sample's header describes the full-size original chips, not this reduced copy
    checked = 0
    for name in ("FOCx38i0101t_c0f.fits", "NICMOSn4hk12010_mos.fits", "FGSf64y0106m_a1f.fits"):
        with micro_reader.open(os.path.join(ROOT, name)) as f:
            for im in f.images:
                cards = dict(im._extra["cards"])
                a = im.read()
                assert float(cards["DATAMIN"]) == pytest.approx(float(a.min()), rel=1e-5)
                assert float(cards["DATAMAX"]) == pytest.approx(float(a.max()), rel=1e-5)
                checked += 1
    assert checked == 7
    for p in glob.glob(os.path.join(ROOT, "*.fits")):
        if "IUE" not in os.path.basename(p):                       # tables only
            with micro_reader.open(p) as f:
                assert all(im.read().size for im in f.images)


STORED = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}
UNSIGNED = {16: 32768, 32: 2147483648, 64: 9223372036854775808}


def plain_images(path):
    """The image HDUs as the FITS standard lays them out: 2880-byte blocks of 80-character
    cards up to END, then NAXISn values of BITPIX, big endian (the unsigned BZERO convention
    read unsigned); other HDUs stepped over by their size."""
    d = open(path, "rb").read()
    at, out = 0, []
    while at + 2880 <= len(d):
        cards, done = {}, False
        while not done:
            block = d[at:at + 2880]
            if len(block) < 2880:
                return out
            at += 2880
            for k in range(36):
                c = block[80 * k:80 * k + 80].decode("ascii", "replace")
                if c[:8].strip() == "END":
                    done = True
                    break
                if c[8:10] == "= ":
                    cards.setdefault(c[:8].strip(), c[10:].split("/")[0].strip().strip("'").strip())
        naxis = int(cards.get("NAXIS", 0))
        dims = [int(cards[f"NAXIS{k}"]) for k in range(1, naxis + 1)]
        bitpix = int(cards["BITPIX"])
        n = int(np.prod(dims, dtype=np.int64)) if dims else 0
        size = abs(bitpix) // 8 * int(cards.get("GCOUNT", 1)) * (int(cards.get("PCOUNT", 0)) + n)
        image = (cards.get("SIMPLE") == "T" or cards.get("XTENSION", "").strip() == "IMAGE") and n and cards.get("GROUPS") != "T"
        if image:
            a = np.frombuffer(d[at:at + abs(bitpix) // 8 * n], STORED[bitpix]).reshape(dims[::-1])
            if bitpix in UNSIGNED and float(cards.get("BZERO", 0)) == UNSIGNED[bitpix]:
                u = a.dtype.str.replace("i", "u")
                a = a.view(u) ^ np.array(1 << (bitpix - 1), u)
            out.append(a)
        at += -(-size // 2880) * 2880
    return out


SOURCES = sorted(glob.glob(os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                                        "formats", "fits", "*", "*.fits")))


@pytest.mark.parametrize("path", SOURCES or [None], ids=lambda p: os.path.basename(p) if p else "none")
def test_every_sample_equals_a_plain_reading(path):
    """Every FITS sample of every source (NASA, astropy, ccdproc, sunpy, reproject ...): its
    images equal the standard's layout read with numpy; a file without one is refused, naming
    what it holds (tile-compressed images, random groups, tables)."""
    if path is None:
        pytest.skip("no FITS samples")
    refs = plain_images(path)
    if not refs:
        with pytest.raises(UnsupportedFormatError, match="without image data"):
            micro_reader.open(path)
        return
    with micro_reader.open(path) as f:
        got = [np.asarray(im[:]) for im in f.images]
    assert len(got) == len(refs)
    for g, r in zip(got, refs):
        np.testing.assert_array_equal(g.reshape(-1), r.reshape(-1))


@pytest.mark.skipif(not any("m13_rice" in p for p in SOURCES), reason="astropy's FITS test files not present")
def test_a_tile_compressed_image_is_named():
    p = next(p for p in SOURCES if "m13_rice" in p)
    with pytest.raises(UnsupportedFormatError, match="tile-compressed image"):
        micro_reader.open(p)
