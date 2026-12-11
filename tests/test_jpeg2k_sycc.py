"""JPEG 2000 with subsampled chroma (sYCC 4:2:2: Aperio's TIFF compression 33003, real-data round
row C): the native decoder upsamples and converts to RGB as OpenJPEG and imagecodecs do, bit for
bit, for the whole codestream and for areas -- also areas starting on an odd column or row."""
from __future__ import annotations

import os

import numpy as np
import pytest

from micro_reader import _codecs

imagecodecs = pytest.importorskip("imagecodecs")          # the reference path

TILE = os.path.join(os.path.dirname(__file__), "data", "aperio_33003_ycbcr422_tile.j2k")
needs_native = pytest.mark.skipif(not _codecs.native_available(), reason="native module not built")


def _tile():
    with open(TILE, "rb") as fh:
        return fh.read()


@pytest.mark.parametrize("native", [pytest.param(True, marks=needs_native), False],
                         ids=["native", "reference"])
def test_subsampled_ycbcr_decodes_to_rgb(native):
    data = _tile()
    expected = np.asarray(imagecodecs.jpeg2k_decode(data))
    assert expected.shape == (256, 256, 3)
    out = np.empty_like(expected)
    w, h, n, bits = _codecs.jpeg2k_decode_into(data, out, native=native)
    assert (w, h, n, bits) == (256, 256, 3, 8)
    np.testing.assert_array_equal(out, expected)


@needs_native
@pytest.mark.parametrize("area", [(0, 0, 256, 256), (1, 0, 37, 20), (0, 1, 50, 51), (3, 5, 200, 131),
                                  (17, 33, 18, 34), (128, 7, 256, 256), (255, 255, 256, 256)])
def test_subsampled_areas_equal_the_whole(area):
    """An area is the same rectangle of the whole image: an odd first column / row has no
    chroma sample of its own, so the native decoder decodes from even coordinates and crops."""
    data = _tile()
    whole = np.asarray(imagecodecs.jpeg2k_decode(data))
    x0, y0, x1, y1 = area
    out = np.empty((y1 - y0, x1 - x0, 3), whole.dtype)
    _codecs.jpeg2k_decode_area_into(data, out, x0, y0, x1, y1, native=True)
    np.testing.assert_array_equal(out, whole[y0:y1, x0:x1])


@needs_native
@pytest.mark.parametrize("shape,dtype", [((70, 90, 3), "u1"), ((64, 40), "u2")])
def test_full_resolution_components_unchanged(shape, dtype):
    """RGB (with the codestream's own colour transform) and grey stay as they were, also in an
    area with an odd origin."""
    img = np.random.default_rng(1).integers(0, np.iinfo(dtype).max, shape, dtype=dtype)
    data = imagecodecs.jpeg2k_encode(img, level=0)                      # lossless
    out = np.empty_like(img)
    _codecs.jpeg2k_decode_into(data, out, native=True)
    np.testing.assert_array_equal(out, img)
    area = np.empty((20, 23) + img.shape[2:], img.dtype)
    _codecs.jpeg2k_decode_area_into(data, area, 5, 3, 28, 23, native=True)
    np.testing.assert_array_equal(area, img[3:23, 5:28])


def _truncated_green_terms(cb, cr):
    """OpenJPEG's ``int(0.344 * Cb + 0.714 * Cr)`` for 8-bit Cb, Cr (offset 128), as written
    (two roundings: the products, then the sum) and as compilers fuse it on aarch64
    (``fmadd``: 0.344 * Cb exact, one rounding of the sum)."""
    from fractions import Fraction

    written = np.empty(cb.shape, np.int64)
    fused = np.empty(cb.shape, np.int64)
    for idx in np.ndindex(cb.shape):
        b, r = float(cb[idx]) - 128.0, float(cr[idx]) - 128.0
        written[idx] = int(0.344 * b + 0.714 * r)
        fused[idx] = int(float(Fraction(0.344) * Fraction(b) + Fraction(0.714 * r)))
    return written, fused


@needs_native
def test_every_chroma_pair_gives_the_same_rgb_on_every_machine():
    """Every 8-bit (Cb, Cr) pair, as a lossless sYCC JP2 that imagecodecs converts to RGB.

    micro-reader computes OpenJPEG's green ``Y - int(0.344 * Cb + 0.714 * Cr)`` as written,
    with two roundings, on every machine, so a file gives the same pixels everywhere.
    imagecodecs' aarch64 builds (clang on macOS, GCC on Linux; imagecodecs 2026.11.11,
    disassembled) fuse the sum into one ``fmadd``, and 14 of the 65,536 pairs then truncate
    one step apart: there tifffile / imagecodecs on ARM give green 1 off from micro-reader
    (seen on JP2K-33003-1.svs on an M2). On x86 the two agree everywhere.

    If this fails on ARM because imagecodecs agrees everywhere, imagecodecs stopped fusing:
    drop the ARM exception. Windows on ARM (MSVC) is not known and is skipped."""
    import platform
    import sys

    arm = platform.machine().lower() in ("arm64", "aarch64")
    if arm and sys.platform == "win32":
        pytest.skip("imagecodecs' Windows ARM build is not known to fuse or not")
    cb, cr = np.meshgrid(np.arange(256), np.arange(256))
    img = np.stack([np.full((256, 256), 128), cb, cr], axis=-1).astype(np.uint8)
    try:
        data = imagecodecs.jpeg2k_encode(img, level=0, codecformat="jp2", colorspace="sycc",
                                         mct=False, reversible=True)
    except KeyError:      # imagecodecs 2026.3.6 (the last for Python 3.11) has no sYCC encoder
        pytest.skip(f"imagecodecs {imagecodecs.__version__} cannot encode sYCC")
    ref = np.asarray(imagecodecs.jpeg2k_decode(data))
    assert not np.array_equal(ref, img)               # converted, not passed through
    out = np.empty_like(ref)
    _codecs.jpeg2k_decode_into(data, out, native=True)

    written, fused = _truncated_green_terms(cb, cr)
    flips = written != fused
    assert int(flips.sum()) == 14
    # micro-reader: the formula as written, on every machine
    np.testing.assert_array_equal(out[..., 1], np.clip(128 - written, 0, 255))
    np.testing.assert_array_equal(out[..., [0, 2]], ref[..., [0, 2]])
    np.testing.assert_array_equal(out[..., 1][~flips], ref[..., 1][~flips])
    # imagecodecs: the same on x86; the fused form on the 14 pairs on aarch64
    expected = np.clip(128 - (fused if arm else written), 0, 255)
    np.testing.assert_array_equal(ref[..., 1][flips], expected[flips])
