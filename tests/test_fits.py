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
