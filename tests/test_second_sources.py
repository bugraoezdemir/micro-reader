"""The second sample hunt's sources (2026-12-03), each against a reference independent of
micro-reader, when present: SPIDER against a plain reading of its header and data, JPEG
against Pillow, ScanImage and QPTIFF / SCN slides against tifffile, a Philips slide against
OpenSlide, Bio-Rad PIC against its bytes, colour ZVI against the file's own thumbnail."""
from __future__ import annotations

import glob
import io
import os
import struct

import numpy as np
import pytest

import micro_reader                                                # noqa: E402

M = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")), "formats")


def files(*pattern):
    return sorted(glob.glob(os.path.join(M, *pattern)))


def ids(p):
    return os.path.basename(p) if p else "none"


@pytest.mark.parametrize("path", files("spider", "empiar-1*", "*.spi") + files("spider", "empiar-1*", "*.dat") or [None], ids=ids)
def test_spider_against_a_plain_reading(path):
    """The byte order where IFORM (word 5) is 1 or 3 and LABBYT = LABREC x LENBYT, LABBYT
    bytes of header, then NY rows of NX float32 (Pillow's plugin fails on EMPIAR headers)."""
    if path is None:
        pytest.skip("no SPIDER samples")
    head = open(path, "rb").read(256)
    for order in (">", "<"):
        w = np.frombuffer(head, order + "f4")
        if w[4] in (1, 3) and w[21] > 0 and w[21] == w[12] * w[22]:
            break
    nx, ny, nz, labbyt = int(w[11]), int(w[1]), int(w[0]), int(w[21])
    first = labbyt * (2 if w[23] > 0 else 1)                       # a stack: its first image's own header
    ref = np.fromfile(path, order + "f4", nx * ny * nz, offset=first).reshape(nz, ny, nx)
    with micro_reader.open(path) as f:
        np.testing.assert_array_equal(f.images[0].read()[0, 0], ref)


@pytest.mark.parametrize("path", files("raster", "*", "*.jp*g") or [None], ids=ids)
def test_jpeg_against_pillow(path):
    if path is None:
        pytest.skip("no JPEG samples")
    Image = pytest.importorskip("PIL.Image")
    with Image.open(path) as one:
        if one.mode == "CMYK":
            with pytest.raises(micro_reader.UnsupportedFormatError):
                micro_reader.open(path)
            return
        ref = np.asarray(one)
    with micro_reader.open(path) as f:
        got = np.asarray(f.images[0][:]).squeeze()
    if got.ndim == 3:
        got = np.moveaxis(got, 0, -1)
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("path", files("tiff", "scanimage", "rhayman-*", "*.tif") + files("tiff", "slides", "zenodo-20087925-qptiff", "*.qptiff")
                         or [None], ids=ids)
def test_scanimage_and_qptiff_against_tifffile(path):
    if path is None:
        pytest.skip("no samples")
    tifffile = pytest.importorskip("tifffile")
    with tifffile.TiffFile(path) as t:
        ref = t.series[0].levels[0].asarray()
    with micro_reader.open(path) as f:
        # ScanImage frames of an unnamed axis: one image each; a QPTIFF: its first image (the
        # slide's other images are its thumbnail, label, overview)
        ims = f.images if path.endswith(".tif") else f.images[:1]
        got = np.concatenate([np.asarray(im[:]).reshape(-1) for im in ims])
    np.testing.assert_array_equal(got, ref.reshape(-1))


@pytest.mark.parametrize("path", files("tiff", "slides", "zenodo-19009239-scn", "*.scn") + files("tiff", "slides", "camelyon16-aws", "*.tif")
                         or [None], ids=ids)
def test_slides_regions_against_tifffile_or_openslide(path):
    """A 256 x 256 region in the middle of the full-resolution image: OpenSlide's (Philips),
    tifffile's first series (an Aperio FL SCN OpenSlide refuses)."""
    if path is None:
        pytest.skip("no slide samples")
    with micro_reader.open(path, axes="canonical") as f:
        im = f.images[0]
        h, w = im.shape[3], im.shape[4]
        y, x = h // 2, w // 2
        got = np.moveaxis(np.asarray(im[0, :, 0, y:y + 256, x:x + 256]), 0, -1)
    if path.endswith(".scn"):
        tifffile = pytest.importorskip("tifffile")
        with tifffile.TiffFile(path) as t:
            ref = t.series[0].levels[0].asarray()[y:y + 256, x:x + 256]
    else:
        openslide = pytest.importorskip("openslide")
        s = openslide.OpenSlide(path)
        ref = np.asarray(s.read_region((x, y), 0, (256, 256)).convert("RGB"))
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("path", files("biorad-pic", "*", "*.pic") or [None], ids=ids)
def test_biorad_against_its_bytes(path):
    if path is None:
        pytest.skip("no Bio-Rad samples")
    head = open(path, "rb").read(76)
    nx, ny, npic = struct.unpack_from("<hhh", head, 0)
    dtype = "u1" if struct.unpack_from("<h", head, 14)[0] else "<u2"
    ref = np.fromfile(path, dtype, nx * ny * npic, offset=76).reshape(npic, ny, nx)
    with micro_reader.open(path) as f:
        got = np.concatenate([np.asarray(im[:]).reshape(-1, ny, nx) for im in f.images])
    np.testing.assert_array_equal(got, ref)


COLOUR_ZVI = [p for p in files("zvi", "*", "*.zvi") if os.path.getsize(p) < 40_000_000]


@pytest.mark.parametrize("path", COLOUR_ZVI or [None], ids=ids)
def test_zvi_colour_against_its_thumbnail(path):
    """A colour ZVI's R, G, B (stored B, G, R) against the BMP thumbnail ZVI keeps: the
    channels in R, G, B order correlate better with the thumbnail's than in B, G, R order
    (where the picture has colour to tell them apart); grey files are skipped."""
    if path is None:
        pytest.skip("no ZVI samples")
    Image = pytest.importorskip("PIL.Image")
    from micro_reader._cfb import CompoundFile
    with micro_reader.open(path) as f:
        im = getattr(f.images[0], "source", f.images[0])
        if not im.axes.endswith("s"):
            pytest.skip("a grey ZVI")
        a = np.asarray(im[0, 0, 0]).astype(float)               # y, x, s
    raw = CompoundFile(path).streams["Thumbnail"].read_all()
    thumb = np.asarray(Image.open(io.BytesIO(raw[raw.index(b"BM"):])).convert("RGB"), float)
    small = np.stack([np.asarray(Image.fromarray(a[..., s]).resize(thumb.shape[1::-1], Image.BILINEAR)) for s in range(3)], -1)
    corr = np.array([[np.corrcoef(small[..., i].ravel(), thumb[..., j].ravel())[0, 1] for j in range(3)] for i in range(3)])
    if not np.isfinite(corr).all():
        pytest.skip("a channel without signal")
    assert corr[0, 0] + corr[2, 2] > corr[0, 2] + corr[2, 0], corr


GREY_ZVI = [p for p in files("zvi", "*", "*.zvi") if os.path.getsize(p) < 200_000_000]


@pytest.mark.parametrize("path", GREY_ZVI or [None], ids=ids)
def test_zvi_grey_against_its_thumbnail(path):
    """A grey ZVI's middle plane: some channel correlates with the file's own thumbnail (a
    colour composite of the channels; a misplaced read would not correlate at all)."""
    if path is None:
        pytest.skip("no ZVI samples")
    Image = pytest.importorskip("PIL.Image")
    from micro_reader._cfb import CompoundFile
    streams = CompoundFile(path).streams
    if "Thumbnail" not in streams:
        pytest.skip("no thumbnail")
    with micro_reader.open(path) as f:
        im = f.images[0]
        if im.axes.endswith("s"):
            pytest.skip("a colour ZVI")
        a = np.asarray(im[0, :, im.shape[2] // 2]).astype(float)   # c, y, x
    raw = streams["Thumbnail"].read_all()
    thumb = np.asarray(Image.open(io.BytesIO(raw[raw.index(b"BM"):])).convert("L"), float)
    if thumb.std() == 0:
        pytest.skip("a blank thumbnail")
    corr = []
    for plane in a:
        small = np.asarray(Image.fromarray(plane).resize(thumb.shape[::-1], Image.BILINEAR))
        if small.std() > 0:
            corr.append(np.corrcoef(small.ravel(), thumb.ravel())[0, 1])
    assert max(corr) > 0.4, corr
