"""MedScan Trestle (backends/trestle.py on the Rust module trestle): tiles that overlap
their neighbours are placed at the tile size less the overlap, later tiles on top, as
OpenSlide places them; read as a plain tiled TIFF the image came out torn. A written
slide checks the placement tile by tile; OpenSlide's CMU-1, when present with
openslide-python, checks every level against OpenSlide."""
from __future__ import annotations

import glob
import os

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
pytest.importorskip("imagecodecs")

import micro_reader                                                # noqa: E402
from micro_reader.backends import trestle as trestle_backend      # noqa: E402

pytestmark = pytest.mark.skipif(not trestle_backend._CORE, reason="micro-reader-core without TrestleModel")


def _write(path, overlaps=(16, 8, 4, 2)):
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (200, 300, 3), dtype=np.uint8)
    desc = f"Background Color=E6E6E6;OverlapsXY={' '.join(str(v) for v in overlaps)};Objective Power=10"
    with tifffile.TiffWriter(path) as tw:
        tw.write(base, tile=(64, 64), compression="jpeg", photometric="rgb", software="MedScan v3",
                 description=desc, resolution=(0.5, 0.5), metadata=None)
        tw.write(base[::2, ::2], tile=(64, 64), compression="jpeg", photometric="rgb", metadata=None,
                 description="")


def _expected(path, page, ox, oy):
    """The page's tiles decoded one by one and placed as OpenSlide places them."""
    with tifffile.TiffFile(path) as tif:
        p = tif.pages[page]
        th, tw = p.tilelength, p.tilewidth
        across, down = -(-p.imagewidth // tw), -(-p.imagelength // th)
        w = p.imagewidth - (across - 1) * ox if p.imagewidth >= tw else p.imagewidth
        h = p.imagelength - (down - 1) * oy if p.imagelength >= th else p.imagelength
        out = np.full((h, w, 3), 0xE6, np.uint8)
        for tile, k, _shape in p.segments():
            tile = np.asarray(tile).reshape(th, tw, 3)
            ty, tx = k[-3] // th, k[-2] // tw                # the tile's pixel origin
            y, x = ty * (th - oy), tx * (tw - ox)
            hh, ww = min(th, h - y), min(tw, w - x)
            if hh > 0 and ww > 0:
                out[y:y + hh, x:x + ww] = tile[:hh, :ww]
        return out


def test_overlapping_tiles_are_placed(tmp_path):
    path = str(tmp_path / "s.tif")
    _write(path)
    with micro_reader.open(path, samples="keep") as f:
        assert f.backend == "trestle"
        scan = f.images[0]
        assert [lv.shape[2:4] for lv in scan.resolutions] == [(200 - 3 * 8, 300 - 4 * 16), (100 - 1 * 2, 150 - 2 * 4)]
        np.testing.assert_array_equal(np.asarray(scan[0, 0]), _expected(path, 0, 16, 8))
        np.testing.assert_array_equal(np.asarray(scan.resolutions[1][0, 0]), _expected(path, 1, 4, 2))
        assert scan.metadata.pixel_sizes["x"].value == pytest.approx(0.5)   # XResolution as µm/px


SAMPLES = sorted(glob.glob(os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                                        "formats", "tiff", "slides", "trestle-*", "*", "*.tif")))


@pytest.mark.parametrize("path", SAMPLES or [None])
def test_levels_are_openslides(path):
    if path is None:
        pytest.skip("no Trestle samples")
    openslide = pytest.importorskip("openslide")
    ref = openslide.OpenSlide(path)
    with micro_reader.open(path, samples="keep") as f:
        scan = f.images[0]
        assert [lv.shape[2:4][::-1] for lv in scan.resolutions] == list(ref.level_dimensions)
        for level in (0, 2):
            w, h = ref.level_dimensions[level]
            d = ref.level_downsamples[level]
            x, y = w // 3, h // 3
            r = np.asarray(ref.read_region((int(x * d), int(y * d)), level, (400, 300)))
            ours = np.asarray(scan.resolutions[level][0, 0, y:y + 300, x:x + 400])
            painted = r[..., 3] == 255
            np.testing.assert_array_equal(ours[painted], r[..., :3][painted])
