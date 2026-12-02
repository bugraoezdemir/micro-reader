"""MIRAX slides (backends/mrxs.py on the Rust module mrxs, Workplan MR34): written slides
check the geometry OpenSlide uses (level sizes, positions, overlaps, the drawing order),
the fill colour, fluorescence channels and associated images; the OpenSlide test slides,
when present with openslide-python, check level 0 pixel for pixel."""
from __future__ import annotations

import glob
import os

import numpy as np
import pytest

pytest.importorskip("PIL")

import micro_reader                                                # noqa: E402
from micro_reader.backends import mrxs as mrxs_backend            # noqa: E402

from _mrxs_writer import write_mrxs                                # noqa: E402

pytestmark = pytest.mark.skipif(not mrxs_backend._CORE, reason="micro-reader-core without MrxsModel")


def _image(value, h=16, w=16):
    a = np.zeros((h, w, 3), np.uint8)
    a[...] = value
    a[0, 0] = (value[0] // 2, value[1] // 2, value[2] // 2)          # a corner marker
    return a


COLOURS = {0: (200, 10, 10), 1: (10, 200, 10), 2: (10, 10, 200), 3: (200, 200, 10)}


def _slide(tmp_path, **kwargs):
    """2 x 2 camera photos of 16 x 16, 2 pixels of overlap (a position map), one more
    zoom level of one image (2 x 2 tiles of 8 x 8)."""
    level0 = {i: _image(COLOURS[i]) for i in range(4)}
    level1 = {0: np.concatenate([np.concatenate([_image(COLOURS[0], 8, 8), _image(COLOURS[1], 8, 8)], 1),
                                 np.concatenate([_image(COLOURS[2], 8, 8), _image(COLOURS[3], 8, 8)], 1)], 0)}
    path = str(tmp_path / "s.mrxs")
    write_mrxs(path, [(0, level0), (1, level1)], 2, 2, positions=[(0, 0), (14, 0), (0, 14), (14, 14)],
               overlap=2, **kwargs)
    return path


def test_levels_and_positions_as_openslide_places_them(tmp_path):
    path = _slide(tmp_path)
    with micro_reader.open(path, samples="keep") as f:
        assert f.backend == "mrxs" and f.format == "mrxs"
        scan = f.images[0].source if hasattr(f.images[0], "source") else f.images[0]
        # OpenSlide's level 0 width: 16 - overlap for every photo but the last, then 16
        assert [lv.shape for lv in scan.resolutions] == [(1, 1, 30, 30, 3), (1, 1, 15, 15, 3)]
        a = np.asarray(scan[0, 0])
        assert tuple(a[0, 0]) == tuple(v // 2 for v in COLOURS[0])        # photo 0's corner
        assert tuple(a[0, 14]) == tuple(v // 2 for v in COLOURS[1])       # photo 1 at x 14
        assert tuple(a[14, 14]) == tuple(v // 2 for v in COLOURS[3])
        # the overlap: photo 1 is drawn after photo 0 (row by row, then column)
        assert tuple(a[5, 15]) == COLOURS[1]
        # level 1: the tiles at half the photos' positions (7: rounded from 7)
        b = np.asarray(scan.resolutions[1][0, 0])
        assert tuple(b[0, 7]) == tuple(v // 2 for v in COLOURS[1])
        assert scan.metadata.pixel_sizes["x"].value == 0.5


def test_where_no_photo_lies_the_fill_colour(tmp_path):
    level0 = {0: _image(COLOURS[0])}                                  # only photo 0 stored
    path = str(tmp_path / "s.mrxs")
    write_mrxs(path, [(0, level0)], 2, 2, positions=[(0, 0), (16, 0), (0, 16), (16, 16)],
               fill_bgr=0x204060)
    with micro_reader.open(path, samples="keep") as f:
        a = np.asarray(f.images[0].source[0, 0] if hasattr(f.images[0], "source") else f.images[0][0, 0])
        assert tuple(a[20, 20]) == (0x60, 0x40, 0x20)                 # BGR in Slidedat.ini


def test_fluorescence_filters_are_channels(tmp_path):
    path = _slide(tmp_path, filters=[("DAPI", 2, (0, 0, 255)), ("FITC", 1, (0, 255, 0)),
                                     ("TRITC", 0, (255, 0, 0))])
    with micro_reader.open(path) as f:
        scan = f.images[0]
        assert [c.name for c in scan.metadata.channels] == ["DAPI", "FITC", "TRITC"]
        assert [c.color for c in scan.metadata.channels] == ["#0000FF", "#00FF00", "#FF0000"]
        a = np.asarray(scan[:, 0])                                    # native czyx: (c, y, x)
        # storing 2 is the stored images' red component, 0 their blue one
        assert a[0, 5, 5] == COLOURS[0][0] and a[2, 5, 5] == COLOURS[0][2]


def test_associated_images_and_parts(tmp_path):
    macro = np.full((10, 12, 3), 90, np.uint8)
    path = _slide(tmp_path, associated={"ScanDataLayer_SlideThumbnail": macro})
    with micro_reader.open(path, samples="keep") as f:
        names = [im.name for im in f.images]
        assert names[1:] == ["macro"]
        m = f.images[1].source if hasattr(f.images[1], "source") else f.images[1]
        assert m.shape == (1, 1, 10, 12, 3)
        assert abs(int(np.asarray(m[0, 0]).mean()) - 90) <= 2           # JPEG
    folder = os.path.splitext(path)[0]
    for part in (folder, os.path.join(folder, "Index.dat"), os.path.join(folder, "Data0000.dat")):
        with micro_reader.open(part) as f:
            assert os.path.normcase(f.path) == os.path.normcase(path)


def test_bmp_slides_are_refused_by_name(tmp_path):
    path = _slide(tmp_path)
    ini = os.path.join(os.path.splitext(path)[0], "Slidedat.ini")
    with open(ini, encoding="utf-8-sig") as fh:
        text = fh.read().replace("IMAGE_FORMAT = PNG", "IMAGE_FORMAT = BMP24")
    with open(ini, "w", encoding="utf-8-sig") as fh:
        fh.write(text)
    with pytest.raises(micro_reader.UnsupportedFormatError, match="BMP"):
        micro_reader.open(path)


SAMPLES = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                       "formats", "mrxs", "openslide")


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(SAMPLES, "*", "*.mrxs"))) or [None])
def test_level_0_is_openslides(path):
    if path is None:
        pytest.skip("no MIRAX samples")
    openslide = pytest.importorskip("openslide")
    ref = openslide.OpenSlide(path)
    x = int(ref.properties["openslide.bounds-x"]) + int(ref.properties["openslide.bounds-width"]) // 3
    y = int(ref.properties["openslide.bounds-y"]) + int(ref.properties["openslide.bounds-height"]) // 3
    r = np.asarray(ref.read_region((x, y), 0, (300, 200)))
    with micro_reader.open(path, samples="keep") as f:
        scan = f.images[0].source if hasattr(f.images[0], "source") else f.images[0]
        if "s" in scan.axes:
            ours = np.asarray(scan[0, 0, y:y + 200, x:x + 300])
        else:
            o = np.asarray(scan[:, 0, y:y + 200, x:x + 300])
            ours = np.zeros((200, 300, 3), np.uint8)
            for c in range(o.shape[0]):
                ours[..., f._model_component(c)] = o[c]
    painted = r[..., 3] == 255
    assert painted.any()
    np.testing.assert_array_equal(ours[painted], r[..., :3][painted])
