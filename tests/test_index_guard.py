"""An image's index (plan 3.24 / 8.10, decided 2026-12-04): a plain dict on both routes.
The index "scene" was renamed "series" in micro-reader 0.1.0; ``File.select(scene=...)``
still names the new name. The guard class that also refused the old key on the index
itself is gone (micro-reader's classes are Rust's)."""
import concurrent.futures
import glob
import os

import numpy as np
import pytest

import micro_reader
from micro_reader._base import Image

OLD = "scene"                       # the old name, only ever used to see it refused
DATA = os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy"))


def test_image_index_is_a_copied_dict():
    plain = {"series": 1, "tile": 0}
    image = Image(0, "yx", (2, 3), "u1", index=plain)
    assert type(image.index) is dict and image.index == plain
    assert image.index is not plain                       # a copy, as before
    image.index = {"series": 4}
    assert type(image.index) is dict and image.index == {"series": 4}
    assert Image(3, "yx", (2, 3), "u1").index == {"series": 3}


def _two_series_czi(path):
    from _czi_writer import raw_payload, write_czi
    tiles = []
    for s in (0, 1):
        for m in (0, 1):
            tile = np.full((8, 10), 10 * s + m, np.uint8)
            tiles.append(dict(series=s, mosaic=m, plane={"C": 0}, x=10 * m, y=20 * s,
                              width=10, height=8, dtype="u1", compression=0,
                              payload=raw_payload(tile)))
    write_czi(str(path), tiles)
    return str(path)


def test_file_level_names_say_series(tmp_path):
    path = _two_series_czi(tmp_path / "two.czi")
    with micro_reader.open(path) as f:
        assert f.index_range == {"series": 2, "tile": 2}
        assert [dict(im.index) for im in f.select(series=1)] == \
            [{"series": 1, "tile": 0}, {"series": 1, "tile": 1}]
        assert f.select(series=1, tile=1)[0][0, 0, 0, 0, 0] == 11
        with pytest.raises(KeyError, match="is now called 'series'"):
            f.select(**{OLD: 0})
        with pytest.raises(KeyError, match="unknown indices"):
            f.select(position=0)
        assert "series 0:" in f.outline() and "series 1:" in f.outline()
        assert all(type(im.index) is dict for im in f.images)
        assert f.images[2].name == "series 1, tile 0"     # built (MR-2)
        assert "series" in repr(f.images[0])
    with micro_reader.open(path, tiles="mosaic") as f:
        assert [dict(im.index) for im in f.images] == [{"series": 0}, {"series": 1}]


def test_views_and_levels_have_dict_indices(tmp_path):
    path = _two_series_czi(tmp_path / "two.czi")
    with micro_reader.open(path, axes="canonical", samples="channels") as f:
        assert all(type(im.index) is dict for im in f.images)
        assert all(type(im.squeeze().index) is dict for im in f.images)
        assert all(type(im.as_axes("ctzyx").index) is dict for im in f.images)
    with micro_reader.open(path, resolutions="all") as f:
        assert all(type(im.index) is dict for im in f._every_image())


def test_indices_pickle_through_a_process_pool(tmp_path):
    """eubi-bridge sends images' indices to worker processes (spawn)."""
    path = _two_series_czi(tmp_path / "two.czi")
    with micro_reader.open(path) as f:
        indices = [im.index for im in f.images]
    with concurrent.futures.ProcessPoolExecutor(2) as pool:
        types = list(pool.map(type, indices))
    assert types == [dict] * len(indices)


def _real(pattern):
    hits = sorted(glob.glob(os.path.join(DATA, pattern)))
    if not hits:
        pytest.skip(f"sample not found: {pattern} (set MICROSCOPY_DATA)")
    return hits[0]


def test_mmstack_positions_pick_their_ome_image_by_series():
    """A Micro-Manager MMStack file: its positions are one tifffile series
    (axis R) and its OME-XML has one Image per position, picked by the
    image's series index (_tiff_metadata._ome_image)."""
    from micro_reader.backends import _tiff_metadata
    path = _real("formats/tiff/micromanager/aics-mm2-2pos/*MMStack_2-Pos000_000.ome.tif")
    with micro_reader.open(path) as f:
        assert [dict(im.index) for im in f.images] == [{"series": 0}, {"series": 1}]
        if hasattr(f.images[0], "_series"):                  # the Python route's internals
            assert all(im._series.kind == "mmstack" for im in f.images)
            cache: dict = {}
            ids = [_tiff_metadata._ome_image(im, cache).get("ID") for im in f.images]
            assert ids == ["Image:0", "Image:1"]
        xs = [im.metadata.position["x"].value for im in f.images]
        assert xs[1] - xs[0] == pytest.approx(512.0)        # StageLabel X -256 / 256


@pytest.mark.parametrize("name", ["formats/czi/challenge/DAPI_PGC.czi",
                                  "formats/czi/os-zeiss/Zeiss-5-JXR.czi"])
def test_czi_label_and_preview_have_no_position(name):
    """Plan 4.18 (interim): the label / slide preview of a slide scan come
    without a stage position until their frame is verified; the slide keeps its."""
    path = _real(name)
    with micro_reader.open(path) as f:
        attached = [im for im in f.images if im.name in ("label", "slide preview")]   # roles (MR-2)
        assert attached
        assert all(im.metadata.position == {} for im in attached)
        assert f.images[0].metadata.position
