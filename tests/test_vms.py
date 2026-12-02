"""Hamamatsu VMS (backends/vms.py on the Rust module vms): a written slide (a 2 x 2 grid of
small JPEGs, a map, a macro image) checks the grid, the levels, the macro and the pixel
size; OpenSlide's CMU-1 test slide, when present with openslide-python, checks the tiles
cut at restart markers against OpenSlide pixel for pixel."""
from __future__ import annotations

import glob
import io
import os

import numpy as np
import pytest

PIL = pytest.importorskip("PIL")

import micro_reader                                                # noqa: E402
from micro_reader.backends import vms as vms_backend              # noqa: E402

pytestmark = pytest.mark.skipif(not vms_backend._CORE, reason="micro-reader-core without VmsModel")


def _jpeg(a, path):
    from PIL import Image
    Image.fromarray(a).save(path, format="JPEG", quality=100, subsampling=0)


def _decoded(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


def _slide(tmp_path):
    rng = np.random.default_rng(0)
    tiles = {}
    for c in range(2):
        for r in range(2):
            a = np.zeros((32, 48, 3), np.uint8)
            a[...] = (60 * c + 40, 60 * r + 40, 120)
            a[::7, ::5] = rng.integers(0, 255, (5, 10, 3))
            _jpeg(a, tmp_path / f"im_{c}_{r}.jpg")
            tiles[(c, r)] = _decoded(tmp_path / f"im_{c}_{r}.jpg")
    _jpeg(np.full((16, 24, 3), 200, np.uint8), tmp_path / "map.jpg")
    _jpeg(np.full((20, 10, 3), 90, np.uint8), tmp_path / "macro.jpg")
    lines = ["[Virtual Microscope Specimen]", "NoLayers=1", "NoJpegColumns=2", "NoJpegRows=2",
             "ImageFile=im_0_0.jpg", "ImageFile(1,0)=im_1_0.jpg", "ImageFile(0,1)=im_0_1.jpg",
             "ImageFile(1,1)=im_1_1.jpg", "ImageFile(2,0,0)=elsewhere.jpg", "MapFile=map.jpg",
             "MacroImage=macro.jpg", "SourceLens=20", "PhysicalWidth=48000", "PhysicalHeight=32000"]
    path = tmp_path / "s.vms"
    path.write_text("\n".join(lines) + "\n")
    return str(path), tiles


def test_the_grid_the_map_and_the_macro(tmp_path):
    path, tiles = _slide(tmp_path)
    with micro_reader.open(path, samples="keep") as f:
        assert f.backend == "vms" and [im.name for im in f.images][1:] == ["macro"]
        scan = f.images[0]
        assert [lv.shape for lv in scan.resolutions] == [(1, 1, 64, 96, 3), (1, 1, 16, 24, 3)]
        a = np.asarray(scan[0, 0])
        np.testing.assert_array_equal(a[:32, :48], tiles[(0, 0)])
        np.testing.assert_array_equal(a[:32, 48:], tiles[(1, 0)])
        np.testing.assert_array_equal(a[32:, :48], tiles[(0, 1)])
        np.testing.assert_array_equal(a[30:40, 40:60], np.concatenate(
            [np.concatenate([tiles[(0, 0)][30:, 40:], tiles[(1, 0)][30:, :12]], 1),
             np.concatenate([tiles[(0, 1)][:8, 40:], tiles[(1, 1)][:8, :12]], 1)], 0))
        assert scan.metadata.pixel_sizes["x"].value == pytest.approx(0.5)     # 48000 nm / 96 px
        macro = f.images[1]
        assert macro.shape == (1, 1, 20, 10, 3)
        np.testing.assert_array_equal(np.asarray(macro[0, 0]), _decoded(tmp_path / "macro.jpg"))


SAMPLES = sorted(glob.glob(os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                                        "formats", "vms", "*", "*", "*.vms")))


@pytest.mark.parametrize("path", SAMPLES or [None])
def test_tiles_are_openslides(path):
    if path is None:
        pytest.skip("no VMS samples")
    openslide = pytest.importorskip("openslide")
    ref = openslide.OpenSlide(path)
    w, h = ref.dimensions
    with micro_reader.open(path, samples="keep") as f:
        scan = f.images[0]
        assert scan.shape[2:4] == (h, w)
        for x, y in ((w // 3, h // 3), (w - 700, h - 500), (0, 0)):
            r = np.asarray(ref.read_region((x, y), 0, (600, 400)))
            ours = np.asarray(scan[0, 0, y:y + 400, x:x + 600])
            painted = r[..., 3] == 255
            np.testing.assert_array_equal(ours[painted], r[..., :3][painted])
