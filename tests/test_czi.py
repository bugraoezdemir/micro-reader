"""CZI backend on synthetic files written with pylibCZIrw (test-only), checked
against the known arrays and against pylibCZIrw reading the same files.

Most tests check composition, so they open files with ``tiles="mosaic"``;
image keys and separate tiles are in test_czi_keys.py."""
from __future__ import annotations

import os
import shutil
import struct
import threading
import warnings

import numpy as np
import pytest

pyczi = pytest.importorskip("pylibCZIrw.czi")

import micro_reader  # noqa: E402
from micro_reader import CorruptFileError, DamagedFileWarning  # noqa: E402
from micro_reader.backends.czi import CHECK_ALL, _directory  # noqa: E402
from _route import RUST, python_route_only, separate_reads  # noqa: E402


def _native(*args, **kwargs):
    """``micro_reader.open`` with RGB samples kept as an ``s`` axis: these tests
    check the backend's own layout (open's default folds them into channels)."""
    return micro_reader.open(*args, **{"samples": "keep", **kwargs})

RNG = np.random.default_rng(0)


def _pyczi_scene(sid):
    """pylibCZIrw's own keyword for a CZI scene (micro-reader's series)."""
    return {"scene": sid}


def _plane(h=40, w=56, dtype="u2", samples=1):
    shape = (h, w) if samples == 1 else (h, w, samples)
    return RNG.integers(1, np.iinfo(dtype).max, size=shape, endpoint=True).astype(dtype)


def write_czi(path, tiles, dtype="u2", samples=1, compression=None):
    """tiles: [(series, plane dict, (x, y), array)] in writing (= mosaic) order.
    Returns {series: expected composite} as t c z y x [s], plus the series
    origins: later tiles on top, background 0, box = union of the tiles.
    *compression*: pylibCZIrw options, e.g. "zstd1:ExplicitLevel=2"."""
    with pyczi.create_czi(str(path), exist_ok=True, compression_options=compression) as czi:
        for series, plane, (x, y), data in tiles:
            czi.write(data=data if samples > 1 else data[..., None], location=(x, y),
                      plane=plane, **_pyczi_scene(series))
    expected, origins = {}, {}
    for series in sorted({t[0] for t in tiles}):
        mine = [t for t in tiles if t[0] == series]
        x0 = min(x for _, _, (x, _), _ in mine)
        y0 = min(y for _, _, (_, y), _ in mine)
        x1 = max(x + d.shape[1] for _, _, (x, _), d in mine)
        y1 = max(y + d.shape[0] for _, _, (_, y), d in mine)
        nt = max(p.get("T", 0) for _, p, _, _ in tiles) + 1
        nc = max(p.get("C", 0) for _, p, _, _ in tiles) + 1
        nz = max(p.get("Z", 0) for _, p, _, _ in tiles) + 1
        out = np.zeros((nt, nc, nz, y1 - y0, x1 - x0) + ((samples,) if samples > 1 else ()),
                       dtype)
        for _, plane, (x, y), data in mine:
            rgb = data[..., ::-1] if samples > 1 else data       # CZI stores B, G, R
            out[plane.get("T", 0), plane.get("C", 0), plane.get("Z", 0),
                y - y0:y - y0 + data.shape[0], x - x0:x - x0 + data.shape[1]] = rgb
        expected[series], origins[series] = out, (x0, y0)
    return expected, origins


def _stack(series=0, t=2, c=2, z=3, at=(0, 0)):
    return [(series, {"T": ti, "C": ci, "Z": zi}, at, _plane())
            for ti in range(t) for ci in range(c) for zi in range(z)]


def _mosaic(series=0, c=2, overlap=10, at=(100, 50)):
    """3 x 2 tiles of 40 x 56 overlapping by *overlap* pixels."""
    tiles = []
    for ci in range(c):
        for j in range(2):
            for i in range(3):
                tiles.append((series, {"T": 0, "C": ci, "Z": 0},
                              (at[0] + i * (56 - overlap), at[1] + j * (40 - overlap)), _plane()))
    return tiles


CASES = {
    "stack":         lambda: dict(tiles=_stack()),
    "mosaic_overlap": lambda: dict(tiles=_mosaic()),
    "scenes":        lambda: dict(tiles=_stack(0, 1, 2, 2, (0, 0)) + _stack(1, 1, 2, 2, (500, 300))),
    "scene_mosaics": lambda: dict(tiles=_mosaic(0, 1) + _mosaic(1, 1, 0, (900, 900))),
    "uint8":         lambda: dict(tiles=[(0, {"C": 0}, (0, 0), _plane(dtype="u1"))], dtype="u1"),
    "rgb":           lambda: dict(tiles=[(0, {"T": 0, "C": 0, "Z": 0}, (0, 0),
                                          _plane(dtype="u1", samples=3))], dtype="u1", samples=3),
    # compressed subblocks (decoded by micro-reader-codecs when installed)
    "zstd0_stack":   lambda: dict(tiles=_stack(), compression="zstd0:ExplicitLevel=2"),
    "zstd1_mosaic":  lambda: dict(tiles=_mosaic(), compression="zstd1:ExplicitLevel=2"),
    "zstd1_hilo_scenes": lambda: dict(
        tiles=_stack(0, 1, 2, 2, (0, 0)) + _mosaic(1, 1, 5, (400, 400)),
        compression="zstd1:ExplicitLevel=2;PreProcess=HiLoByteUnpack"),
    "zstd1_rgb":     lambda: dict(tiles=[(0, {"T": 0, "C": 0, "Z": 0}, (0, 0),
                                          _plane(dtype="u1", samples=3))], dtype="u1", samples=3,
                                  compression="zstd1:ExplicitLevel=1"),
}


def _write(tmp_path, name):
    case = CASES[name]()
    path = str(tmp_path / f"{name}.czi")
    expected, origins = write_czi(path, **case)
    return path, expected, origins


def _keys(shape, n=15, seed=5):
    rng = np.random.default_rng(seed)
    keys = [(Ellipsis,)]
    for _ in range(n):
        key = []
        for size in shape:
            a = int(rng.integers(0, size))
            b = int(rng.integers(a + 1, size + 1))
            key.append(a if rng.integers(0, 4) == 0 else slice(a, b))
        keys.append(tuple(key))
    return keys


@pytest.fixture(params=[1, 4], ids=["serial", "pool"])
def decode_threads(request):
    old = micro_reader.decode_threads()
    micro_reader.set_decode_threads(request.param)
    yield
    micro_reader.set_decode_threads(old)


@pytest.mark.parametrize("name", list(CASES))
def test_matches_known_data(tmp_path, name, decode_threads):
    path, expected, origins = _write(tmp_path, name)
    with _native(path, tiles="mosaic") as img:
        assert img.backend == "czi" and not img.damage
        assert len(img.images) == len(expected)
        for series, sid in zip(img.images, sorted(expected)):
            ref = expected[sid]
            assert series.origin == origins[sid][::-1]          # origins are written (x, y)
            assert series.shape == ref.shape and series.dtype == ref.dtype
            for key in _keys(ref.shape):
                np.testing.assert_array_equal(series[key], ref[key], err_msg=f"{name} {key}")


@pytest.mark.parametrize("name", list(CASES))
def test_agrees_with_pylibczirw(tmp_path, name):
    """pylibCZIrw (eubi-bridge's CZI path) composes the same pixels."""
    path, expected, _ = _write(tmp_path, name)
    with _native(path, tiles="mosaic") as img, pyczi.open_czi(path) as czi:
        rects = czi.scenes_bounding_rectangle_no_pyramid
        for i, series in enumerate(img.images):
            sid = series.index["series"]
            box = rects[sid] if rects else czi.total_bounding_rectangle_no_pyramid
            ref = czi.read(roi=(box.x, box.y, box.w, box.h), plane={"T": 0, "C": 0, "Z": 0},
                           **_pyczi_scene(sid if rects else None))
            ref = ref[..., 0] if ref.shape[-1] == 1 else ref[..., ::-1]
            np.testing.assert_array_equal(series[0, 0, 0], ref)


def test_tiles_are_returned_one_by_one(tmp_path):
    """Each tile on its own is exactly what was written for it -- including
    the strips that later, overlapping tiles hide in the composite."""
    tiles_written = _mosaic(overlap=10)
    path = str(tmp_path / "m.czi")
    write_czi(path, tiles_written)
    written = {(p["C"], xy): data for _, p, xy, data in tiles_written}
    with _native(path) as img, _native(path, tiles="mosaic") as st:
        tiles = img.select(series=0)
        assert len(tiles) == 6 and img.indices == [{"series": 0, "tile": m} for m in range(6)]
        composite = st.images[0]
        hidden = 0
        for tile in tiles:
            for c in range(tile.shape[1]):
                own = written[(c, tile.origin[::-1])]   # the writer's corners are (x, y)
                np.testing.assert_array_equal(tile[0, c, 0], own)
                oy, ox = composite.origin
                y, x = tile.origin[0] - oy, tile.origin[1] - ox
                in_composite = composite[0, c, 0, y:y + 40, x:x + 56]
                hidden += not np.array_equal(in_composite, own)
        assert hidden > 0            # overlaps really covered parts of earlier tiles


@python_route_only("the crate decodes zstd itself: test_matches_known_data and test_agrees_with_pylibczirw read these files")
@pytest.mark.parametrize("name", [n for n in CASES if n.startswith("zstd")])
def test_compressed_files_via_the_reference_decoder(tmp_path, name, monkeypatch):
    """Without the native module (monkeypatched away) the same files decode
    to the same pixels through the reference path."""
    from micro_reader import _codecs, _engine
    pytest.importorskip("zstandard")
    monkeypatch.setattr(_codecs, "_native", None)
    monkeypatch.setattr(_engine, "_enabled", False)          # the Python path
    path, expected, _ = _write(tmp_path, name)
    with _native(path, tiles="mosaic") as img:
        assert {s.compression for s in img._level0} <= {5, 6}
        for series, sid in zip(img.images, sorted(expected)):
            np.testing.assert_array_equal(series[...], expected[sid])


def test_compressed_tiles_are_decoded_once(tmp_path):
    path, _, _ = _write(tmp_path, "zstd1_mosaic")
    with _native(path, tiles="mosaic") as img:
        series = img.images[0]
        if not RUST:                                      # the writer made zstd1 tiles
            assert {s.compression for s in img._level0} == {6}
        series[0, 0, 0, 0:10, 0:10]
        first = series.stats.pixels_read
        series[0, 0, 0, 5:15, 5:15]                       # same tile again: cached
        assert series.stats.pixels_read == first == 40 * 56


def test_a_compressed_tile_is_not_decoded_again_for_every_row_band(tmp_path, monkeypatch):
    """A scene is read in row bands, but a compressed tile is decoded whole: bands
    shorter than the tile made every band decode it again (4x to 6x the work on a slide
    scan of 2236-row JPEG XR tiles, with a cache that holds a few tiles).  With bands
    forced to a few rows and no cache, each tile is decoded about once (at most
    twice: it can straddle two bands)."""
    from micro_reader.backends import czi
    monkeypatch.setattr(czi, "RAW_TASK_BYTES", 64)           # a band of one or two rows
    monkeypatch.setattr(czi, "DECODE_CACHE_BYTES", 0)
    path, expected, _ = _write(tmp_path, "zstd1_mosaic")
    with _native(path, tiles="mosaic") as img:
        if not RUST:                                      # the writer made zstd1 tiles
            assert {s.compression for s in img._level0} == {6}
        series = img.images[0]
        pixels = sum(t[3].shape[0] * t[3].shape[1] for t in CASES["zstd1_mosaic"]()["tiles"])
        np.testing.assert_array_equal(series[0, 0, 0], expected[0][0, 0, 0])
        assert series.stats.pixels_read <= 2 * pixels


def test_exact_reads_count_only_what_is_asked(tmp_path, monkeypatch):
    """With separate reads per row forced, only the rectangle is read."""
    from micro_reader.backends import czi
    separate_reads(monkeypatch, czi, 0)
    path, expected, _ = _write(tmp_path, "stack")
    with _native(path, tiles="mosaic") as img:
        series = img.images[0]
        np.testing.assert_array_equal(series[1, 0, 2, 5:15, 10:30], expected[0][1, 0, 2, 5:15, 10:30])
        assert series.stats.pixels_read == 10 * 20


def test_narrow_windows_are_one_contiguous_read(tmp_path):
    """A window narrower than its tile is one read from its first pixel to
    its last (one read per row costs far more than the bytes skipped), and
    what that read spans is counted."""
    path, expected, _ = _write(tmp_path, "stack")
    with _native(path, tiles="mosaic") as img:
        series = img.images[0]
        np.testing.assert_array_equal(series[1, 0, 2, 5:15, 10:30], expected[0][1, 0, 2, 5:15, 10:30])
        assert series.stats.pixels_read == 9 * 56 + 20


def _scattered(n=25, seed=3, scenes=1):
    """Tiles of random sizes at random places, heavily overlapping, with a
    tile written later that hides an earlier one entirely."""
    rng = np.random.default_rng(seed)
    tiles = []
    for k in range(n):
        h, w = int(rng.integers(8, 50)), int(rng.integers(8, 60))
        x, y = int(rng.integers(0, 120)), int(rng.integers(0, 90))
        tiles.append((k % scenes, {"T": 0, "C": 0, "Z": 0}, (x, y), _plane(h, w)))
    tiles.append((0, {"T": 0, "C": 0, "Z": 0}, (30, 20), _plane(10, 12)))
    tiles.append((0, {"T": 0, "C": 0, "Z": 0}, (25, 15), _plane(30, 30)))   # hides it
    return tiles


@pytest.mark.parametrize("compression,separate", [(None, 32 << 10), (None, 0),
                                                  ("zstd1:ExplicitLevel=1", 32 << 10)],
                         ids=["raw", "raw_separate_reads", "zstd1"])
def test_overlapping_tiles_compose_exactly(tmp_path, compression, separate, decode_threads,
                                           monkeypatch):
    from micro_reader.backends import czi as backend
    separate_reads(monkeypatch, backend, separate)
    path = str(tmp_path / "scattered.czi")
    expected, _ = write_czi(path, _scattered(), compression=compression)
    with _native(path, tiles="mosaic") as img, pyczi.open_czi(path) as czi:
        series, ref = img.images[0], expected[0]
        for key in _keys(ref.shape, n=40):
            np.testing.assert_array_equal(series[key], ref[key], err_msg=str(key))
        box = czi.total_bounding_rectangle_no_pyramid
        theirs = czi.read(roi=(box.x, box.y, box.w, box.h), plane={"T": 0, "C": 0, "Z": 0})
        np.testing.assert_array_equal(series[0, 0, 0], theirs[..., 0])


def test_overlaps_are_read_once(tmp_path, monkeypatch):
    """Uncompressed tiles: only the part no later tile covers is read, so
    with separate reads forced a region costs exactly its covered pixels,
    however much the tiles overlap."""
    from micro_reader.backends import czi as backend
    separate_reads(monkeypatch, backend, 0)
    path = str(tmp_path / "scattered.czi")
    expected, _ = write_czi(path, _scattered())
    covered = np.zeros(expected[0].shape[-2:], bool)
    with _native(path, tiles="mosaic") as img:
        series = img.images[0]
        oy, ox = series.origin
        for _scene, _plane, (x, y), tile in _scattered():   # the tiles as written
            covered[y - oy:y - oy + tile.shape[0], x - ox:x - ox + tile.shape[1]] = True
        for key in _keys(covered.shape, n=30, seed=9):
            key = tuple(slice(k, k + 1) if isinstance(k, int) else k for k in key)
            series.stats.reset()
            series[(0, 0, 0) + key]
            assert series.stats.pixels_read == covered[key].sum(), key


def test_hidden_compressed_tile_is_not_decoded(tmp_path):
    path = str(tmp_path / "hidden.czi")
    plane = {"T": 0, "C": 0, "Z": 0}
    expected, _ = write_czi(path, [(0, plane, (10, 10), _plane(20, 20)),
                                   (0, plane, (0, 0), _plane(40, 56))],
                            compression="zstd1:ExplicitLevel=1")
    with _native(path, tiles="mosaic") as img:
        series = img.images[0]
        np.testing.assert_array_equal(series[...], expected[0])
        assert series.stats.pixels_read == 40 * 56          # the hidden tile never decoded


def test_spatial_index_finds_tiles_on_a_large_grid(tmp_path):
    """A 30 x 30 grid of small tiles: region reads touch only their tiles."""
    tiles = [(0, {"T": 0, "C": 0, "Z": 0}, (i * 8, j * 6), _plane(6, 8))
             for j in range(30) for i in range(30)]
    path = str(tmp_path / "grid.czi")
    expected, _ = write_czi(path, tiles)
    with _native(path, tiles="mosaic") as img:
        series = img.images[0]
        if hasattr(series, "_planes"):           # the Python reader's index (the Rust
            tiles_index = series._planes[(0, 0, 0)]      # one: formats/src/model.rs tests)
            assert len(tiles_index.query((60, 66, 80, 88))) == 1
            assert len(tiles_index.query((59, 67, 79, 89))) == 9
        for key in _keys(expected[0].shape, n=20):
            np.testing.assert_array_equal(series[key], expected[0][key])


@pytest.mark.parametrize("name", ["scenes", "scene_mosaics", "zstd1_hilo_scenes", "stack"])
def test_canvas_matches_pylibczirw(tmp_path, name):
    """The whole file on one canvas, as pylibCZIrw reads it without a series."""
    path, _, _ = _write(tmp_path, name)
    with _native(path, tiles="mosaic") as img, pyczi.open_czi(path) as czi:
        canvas = img.canvas()
        box = czi.total_bounding_rectangle_no_pyramid
        assert canvas.origin == (box.y, box.x)
        assert canvas.shape[-2:] == (box.h, box.w)
        for c in range(canvas.shape[1]):
            ref = czi.read(roi=(box.x, box.y, box.w, box.h), plane={"T": 0, "C": c, "Z": 0})
            np.testing.assert_array_equal(canvas[0, c, 0], ref[..., 0])


def test_canvas_of_overlapping_scenes_matches_pylibczirw(tmp_path):
    path = str(tmp_path / "overlap_scenes.czi")
    write_czi(path, _scattered(n=30, scenes=3))
    with _native(path, tiles="mosaic") as img, pyczi.open_czi(path) as czi:
        box = czi.total_bounding_rectangle_no_pyramid
        ref = czi.read(roi=(box.x, box.y, box.w, box.h), plane={"T": 0, "C": 0, "Z": 0})
        np.testing.assert_array_equal(img.canvas()[0, 0, 0], ref[..., 0])


def test_canvas_draws_scene_then_mosaic_then_directory_order(tmp_path):
    """libCZI stacks tiles by series, then mosaic index, then directory order.
    pylibCZIrw writes its directory grouped by series, which hides the rule,
    so this file interleaves scenes and mosaic indices in the directory."""
    from _czi_writer import raw_payload, write_czi as write_raw
    rng = np.random.default_rng(4)
    tiles = []
    for series, mosaic in [(2, 0), (0, 3), (1, 1), (0, 0), (2, 2), (1, 0), (0, 1)]:
        tiles.append(dict(series=series, mosaic=mosaic, plane={"C": 0}, dtype="u2",
                          x=int(rng.integers(0, 8)), y=int(rng.integers(0, 8)),
                          height=30, width=30, compression=0,
                          payload=raw_payload(_plane(30, 30))))
    path = str(tmp_path / "interleaved.czi")
    write_raw(path, tiles)
    with _native(path, tiles="mosaic") as img, pyczi.open_czi(path) as czi:
        box = czi.total_bounding_rectangle_no_pyramid
        ref = czi.read(roi=(box.x, box.y, box.w, box.h), plane={"C": 0})
        np.testing.assert_array_equal(img.canvas()[0, 0, 0], ref[..., 0])


@pytest.mark.parametrize("name", ["mosaic_overlap", "scene_mosaics", "rgb", "zstd1_mosaic"])
def test_read_region_in_file_coordinates(tmp_path, name):
    """Regions in the file's own coordinates, partly or wholly outside the
    series box, give what pylibCZIrw gives for the same roi and series."""
    path, _, _ = _write(tmp_path, name)
    rng = np.random.default_rng(1)
    with _native(path, tiles="mosaic") as img, pyczi.open_czi(path) as czi:
        for i, series in enumerate(img.images):
            sid = series.index["series"]
            oy, ox = series.origin
            ny, nx = series.shape[3], series.shape[4]
            rois = [(ox - 7, oy - 5, nx + 20, ny + 9), (ox + nx + 3, oy, 10, 10),
                    (ox, oy, nx, ny), (ox + 3, oy + 2, 0, 5)]
            for _ in range(10):
                rois.append((ox + int(rng.integers(-30, nx)), oy + int(rng.integers(-30, ny)),
                             int(rng.integers(1, 60)), int(rng.integers(1, 60))))
            for x, y, w, h in rois:
                mine = series.read_region(y=y, x=x, height=h, width=w, t=0, c=0, z=0)
                if w == 0:
                    assert mine.shape[:2] == (h, 0)
                    continue
                ref = czi.read(roi=(x, y, w, h), plane={"T": 0, "C": 0, "Z": 0}, **_pyczi_scene(sid))
                ref = ref[..., 0] if ref.shape[-1] == 1 else ref[..., ::-1]
                np.testing.assert_array_equal(mine, ref, err_msg=f"{name} {(x, y, w, h)}")
                if series.axes.endswith("s"):
                    np.testing.assert_array_equal(
                        series.read_region(y=y, x=x, height=h, width=w, t=0, c=0, z=0, s=1), ref[..., 1])


@python_route_only("the engine decodes each tile once per read on its threads (the crate's engine tests; test_compressed_tiles_are_decoded_once counts it)")
def test_small_region_decodes_its_tiles_in_parallel_once(tmp_path, monkeypatch):
    """A region in one row band over several compressed tiles: the tiles are decoded on
    the pool first (each once), then composed; same pixels as a serial read.  The
    Python path's own scheduling (the read engine decodes each tile once per call on
    its threads: test_engine.py)."""
    from micro_reader import _engine
    from micro_reader.backends import czi as czi_backend
    monkeypatch.setattr(_engine, "_enabled", False)
    path, expected, _ = _write(tmp_path, "zstd1_mosaic")
    region = (slice(None), slice(0, 1), slice(None), slice(5, 45), slice(10, 140))
    old = micro_reader.decode_threads()
    try:
        micro_reader.set_decode_threads(1)
        with _native(path, tiles="mosaic") as img:
            serial = img.images[0][region]
        decoded, threads = [], set()
        real = czi_backend._CziImage._decode_subblock

        def counting(self, s):
            decoded.append(s.position)
            threads.add(threading.get_ident())
            return real(self, s)
        monkeypatch.setattr(czi_backend._CziImage, "_decode_subblock", counting)
        micro_reader.set_decode_threads(4)
        with _native(path, tiles="mosaic") as img:
            np.testing.assert_array_equal(img.images[0][region], serial)
    finally:
        micro_reader.set_decode_threads(old)
    np.testing.assert_array_equal(serial, expected[0][region])
    assert len(decoded) == len(set(decoded)) > 1                  # every tile once
    assert threading.get_ident() not in threads                   # on the pool


def test_read_region_refuses_positions(tmp_path):
    """read_region took (x, y, width, height) by position before 0.4.2; a positional
    or incomplete call is refused instead of reading with y and x swapped."""
    path = str(tmp_path / "m.czi")
    write_czi(path, _mosaic(overlap=10))
    with _native(path, tiles="mosaic") as img:
        series = img.images[0]
        oy, ox = series.origin
        with pytest.raises(TypeError, match="keywords only"):
            series.read_region(ox, oy, 8, 4, c=0)
        with pytest.raises(TypeError, match="keywords only"):
            series.read_region(y=oy, x=ox, width=8, c=0)
        assert series.read_region(y=oy, x=ox, height=4, width=8, c=0).shape[-2:] == (4, 8)


# -- damage and recovery --------------------------------------------------------------

def _insert_bytes(path, at, count):
    """Insert *count* junk bytes at *at* (as happened to the CD7 plate) and keep
    the file header's own pointers right: only the subblock directory is off."""
    with open(path, "rb") as fh:
        data = bytearray(fh.read())
    data[at:at] = bytes(range(256)) * (count // 256) + bytes(count % 256)
    for field in (84, 92, 104):                    # directory, metadata, attachments
        value, = struct.unpack_from("<q", data, field)
        if value > at:
            struct.pack_into("<q", data, field, value + count)
    with open(path, "wb") as fh:
        fh.write(data)


def test_misplaced_subblocks_are_recovered_loudly(tmp_path, decode_threads):
    path, expected, _ = _write(tmp_path, "scenes")
    with open(path, "rb") as fh:
        entries = _directory(fh)
    first_of_scene1 = min(e.position for e in entries if e.series == 1)
    _insert_bytes(path, first_of_scene1, 4096 + 13)
    with pytest.warns(DamagedFileWarning, match=r"DAMAGED CZI FILE.*recovered the real position"):
        img = _native(path, tiles="mosaic")
    with img:
        assert img.damage["recovered"] == img.damage["misplaced"] > 0
        assert img.damage["shifts"] == [4096 + 13] and img.damage["unrecoverable"] == 0
        assert img.damage["series_affected"] == [1]
        for series, sid in zip(img.images, sorted(expected)):
            np.testing.assert_array_equal(series[...], expected[sid])


def test_unrecoverable_subblock_is_named_and_refused(tmp_path):
    path, expected, _ = _write(tmp_path, "scenes")
    with open(path, "rb") as fh:
        entries = _directory(fh)
    victim = max((e for e in entries if e.series == 1), key=lambda e: e.position)
    with open(path, "r+b") as fh:                  # destroy that subblock's header
        fh.seek(victim.position)
        fh.write(b"\x00" * 64)
    with pytest.warns(DamagedFileWarning, match=r"could NOT be found \(series \[1\]\)"):
        img = _native(path, tiles="mosaic")
    with img:
        assert img.damage["unrecoverable"] == 1
        np.testing.assert_array_equal(img.images[0][...], expected[0])   # series 0 intact
        with pytest.raises(CorruptFileError, match="could not be found"):
            img.images[1][...]


def test_sound_file_gives_no_warning(tmp_path):
    path, _, _ = _write(tmp_path, "scenes")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DamagedFileWarning)
        with _native(path, tiles="mosaic") as img:
            assert img.damage == {}


def _large(tmp_path):
    """A stack of more planes than a file checked whole at open has (``CHECK_ALL``),
    and its entry the sample checked at open leaves out (the second by position)."""
    tiles = [(0, {"T": 0, "C": 0, "Z": z}, (0, 0), _plane(8, 8)) for z in range(CHECK_ALL + 100)]
    path = str(tmp_path / "large.czi")
    expected, _ = write_czi(path, tiles)
    with open(path, "rb") as fh:
        entries = sorted(_directory(fh), key=lambda e: e.position)
    return path, expected[0], entries[1]


def _move_to_end(path, e):
    """Copy subblock *e*'s segment to the end of the file and destroy its header where
    the directory says it is: the directory points at nothing there."""
    with open(path, "rb") as fh:
        data = bytearray(fh.read())
    allocated, = struct.unpack_from("<q", data, e.position + 16)
    segment = bytes(data[e.position:e.position + 32 + allocated])
    data[e.position:e.position + 64] = bytes(64)
    with open(path, "wb") as fh:
        fh.write(data + segment)


def test_a_large_file_is_checked_on_a_sample_at_open_and_each_subblock_when_read(tmp_path):
    path, expected, victim = _large(tmp_path)
    _move_to_end(path, victim)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DamagedFileWarning)
        img = _native(path, tiles="mosaic")          # the sample misses the damage
    with img:
        assert img.damage == {}
        with pytest.warns(DamagedFileWarning, match=r"DAMAGED CZI FILE.*recovered the real position of 1 "):
            np.testing.assert_array_equal(img.images[0][...], expected)
        assert img.damage["misplaced"] == img.damage["recovered"] == 1
        with warnings.catch_warnings():               # said once
            warnings.simplefilter("error", DamagedFileWarning)
            np.testing.assert_array_equal(img.images[0][...], expected)


def test_a_large_file_damaged_in_its_sample_is_recovered_at_open(tmp_path, decode_threads):
    path, expected, victim = _large(tmp_path)
    _insert_bytes(path, victim.position, 4096 + 13)    # moves every later subblock
    with pytest.warns(DamagedFileWarning, match=r"DAMAGED CZI FILE.*recovered the real position"):
        img = _native(path, tiles="mosaic")
    with img:
        assert img.damage["shifts"] == [4096 + 13] and img.damage["unrecoverable"] == 0
        np.testing.assert_array_equal(img.images[0][...], expected)


def test_a_subblock_a_read_cannot_find_is_named(tmp_path):
    path, expected, victim = _large(tmp_path)
    with open(path, "r+b") as fh:                      # destroy that subblock's header
        fh.seek(victim.position)
        fh.write(b"\x00" * 64)
    with _native(path, tiles="mosaic") as img:
        assert img.damage == {}
        with pytest.warns(DamagedFileWarning, match=r"could NOT be found"), \
                pytest.raises(CorruptFileError, match="could not be found"):
            img.images[0][...]
        assert img.damage["unrecoverable"] == 1
        z = victim.plane["Z"]
        np.testing.assert_array_equal(img.images[0][:, :, z + 1:], expected[:, :, z + 1:])


def test_a_large_files_stage_position_comes_from_its_own_subblock(tmp_path):
    """A subblock's tags (stage position, focus, time) are checked as a read checks its
    pixels: where the directory points at another subblock, outside the sample checked
    at open, the file is recovered and the tags read where the subblock really is,
    instead of taking the other subblock's position without a word."""
    from _czi_writer import raw_payload, write_czi as write_raw
    scaling = ("<Scaling><Items>"
               '<Distance Id="X"><Value>1E-06</Value></Distance>'
               '<Distance Id="Y"><Value>1E-06</Value></Distance>'
               "</Items></Scaling>")
    # the image's first plane (z 0) second by position: the sample at open leaves it out
    order = [1, 0] + list(range(2, CHECK_ALL + 100))
    tiles = [dict(series=0, plane={"T": 0, "C": 0, "Z": z}, x=0, y=0, height=8, width=8, dtype="u2",
                  compression=0, payload=raw_payload(_plane(8, 8)),
                  tags={"StageXPosition": f"{1000 + z:.1f}", "StageYPosition": "50.0"})
             for z in order]
    sound, damaged = str(tmp_path / "sound.czi"), str(tmp_path / "damaged.czi")
    write_raw(sound, tiles, scaling)
    with _native(sound, tiles="mosaic") as f:
        expected = f.images[0].metadata.position
    with open(sound, "rb") as fh:
        entries = sorted(_directory(fh), key=lambda e: e.position)
    first, other = entries[1], entries[2]
    assert first.plane["Z"] == 0 and other.plane["Z"] == 2
    shutil.copy(sound, damaged)
    _move_to_end(damaged, first)
    with open(damaged, "r+b") as fh:                 # where z 0 was: a copy of z 2's subblock
        fh.seek(other.position + 16)
        allocated, = struct.unpack("<q", fh.read(8))
        fh.seek(other.position)
        segment = fh.read(32 + allocated)
        fh.seek(first.position)
        fh.write(segment)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DamagedFileWarning)
        f = _native(damaged, tiles="mosaic")           # the sample misses the damage
    with f:
        assert f.damage == {}
        with pytest.warns(DamagedFileWarning, match=r"DAMAGED CZI FILE.*recovered the real position of 1 "):
            position = f.images[0].metadata.position
        assert position == expected
        assert f.damage["misplaced"] == f.damage["recovered"] == 1


def test_close_releases_the_file(tmp_path, decode_threads):
    path, _, _ = _write(tmp_path, "mosaic_overlap")
    img = _native(path, tiles="mosaic")
    img.images[0][...]
    img.close()
    os.remove(path)
    with pytest.raises(ValueError):
        img.images[0][0]


def test_concurrent_reads(tmp_path, decode_threads):
    path, expected, _ = _write(tmp_path, "scene_mosaics")
    errors = []
    with _native(path, tiles="mosaic") as img:
        def worker(i):
            try:
                for series, sid in zip(img.images, sorted(expected)):
                    for key in _keys(expected[sid].shape, n=10, seed=i):
                        if not np.array_equal(series[key], expected[sid][key]):
                            errors.append((sid, key))
            except Exception as exc:        # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert errors == []


# -- channels of different pixel types; the slide's label and preview ----------------

from _czi_writer import raw_payload, write_czi as write_raw  # noqa: E402

def _mixed_plane(c, dtype, value_range, series=0, size=(20, 30), seed=0):
    rng = np.random.default_rng(seed + c)
    a = rng.integers(*value_range, size).astype(dtype)
    return a, dict(series=series, plane={"C": c}, x=0, y=0, height=size[0], width=size[1],
                   dtype=dtype, compression=0, payload=raw_payload(a))


def test_channels_of_different_pixel_types(tmp_path):
    """gray8 + gray16 + gray8 (as pylibCZIrw's c2_gray8_gray16.czi, one more
    channel): one image in uint16 (values unchanged) whose parts are exact."""
    a0, t0 = _mixed_plane(0, "u1", (0, 255))
    a1, t1 = _mixed_plane(1, "u2", (0, 60000))
    a2, t2 = _mixed_plane(2, "u1", (0, 255))
    meta = ("<Information><Image><Dimensions><Channels>"
            '<Channel Name="A"/><Channel Name="B"/><Channel Name="C"/>'
            "</Channels></Dimensions></Image></Information>")
    path = str(tmp_path / "mixed.czi")
    write_raw(path, [t0, t1, t2], meta)
    with _native(path) as f:
        image = f.images[0]
        assert image.dtype == np.uint16 and image.shape == (1, 3, 1, 20, 30)
        np.testing.assert_array_equal(image.read(t=0, z=0), np.stack([a0, a1, a2]))
        np.testing.assert_array_equal(image[0, 1:3, 0, 5:9, 7:20], np.stack([a1, a2])[:, 5:9, 7:20])
        assert not image.is_ragged                  # one sampling, two pixel types
        parts = image.parts
        assert [(p.dtype, p.shape[1], p.index["part"]) for p in parts] == \
            [(np.uint8, 2, 0), (np.uint16, 1, 1)]
        np.testing.assert_array_equal(parts[0].read(t=0, z=0), np.stack([a0, a2]))
        assert all(p.whole is image for p in parts)
        assert [c.name for c in image.metadata.channels] == ["A", "B", "C"]
        assert [c.name for c in parts[0].metadata.channels] == ["A", "C"]
        assert "parts: (1, 2, 1, 20, 30) uint8 + (1, 1, 1, 20, 30) uint16" in f.outline()


def test_grey_and_colour_channels_do_not_mix(tmp_path):
    a0, t0 = _mixed_plane(0, "u1", (0, 255))
    rgb = np.zeros((20, 30, 3), np.uint8)
    t1 = dict(series=0, plane={"C": 1}, x=0, y=0, height=20, width=30, dtype="u1", samples=3,
              compression=0, payload=raw_payload(rgb))
    path = str(tmp_path / "mix.czi")
    write_raw(path, [t0, t1])
    with pytest.raises(micro_reader.UnsupportedFormatError, match="grey and colour"):
        _native(path)


def test_label_and_slide_preview_are_scenes(tmp_path):
    """A slide scan's Label and SlidePreview attachments (each a CZI of its own)
    are further scenes; the Thumbnail (a JPEG copy of the image) is not."""
    label, tl = _mixed_plane(0, "u1", (0, 255), size=(12, 16), seed=4)
    preview, tp = _mixed_plane(0, "u2", (0, 9000), size=(10, 14), seed=7)
    write_raw(str(tmp_path / "label.czi"), [tl])
    write_raw(str(tmp_path / "preview.czi"), [tp])
    image, t0 = _mixed_plane(0, "u2", (0, 4000))
    attachments = [("Thumbnail", "JPG", b"\xff\xd8\xff\xe0 not decoded"),
                   ("SlidePreview", "CZI", (tmp_path / "preview.czi").read_bytes()),
                   ("Label", "CZI", (tmp_path / "label.czi").read_bytes())]
    path = str(tmp_path / "slide.czi")
    write_raw(path, [t0], attachments=attachments)
    with _native(path) as f:
        assert [im.index for im in f.images] == [{"series": 0}, {"series": 1}, {"series": 2}]
        assert [im.name for im in f.images[1:]] == ["label", "slide preview"]    # their roles (MR-2)
        np.testing.assert_array_equal(f.images[0].read(t=0, c=0, z=0), image)
        np.testing.assert_array_equal(f.images[1].read(t=0, c=0, z=0), label)
        np.testing.assert_array_equal(f.images[2][0, 0, 0, 2:8, 3:11], preview[2:8, 3:11])
    f.images[1]                                       # closed with the file: reads raise
    with pytest.raises(ValueError):
        f.images[1].read()


def test_label_and_slide_preview_have_no_position(tmp_path):
    """Their inner CZIs' stage tags are in a frame not verified against the
    slide's (plan 4.18): until it is, they come without a position; the
    slide's own image keeps its."""
    stage = {"StageXPosition": 1500.5, "StageYPosition": -200.25}
    scaling = ("<Scaling><Items>"
               '<Distance Id="X"><Value>1E-06</Value></Distance>'
               '<Distance Id="Y"><Value>1E-06</Value></Distance>'
               "</Items></Scaling>")
    _label, tl = _mixed_plane(0, "u1", (0, 255), size=(12, 16), seed=4)
    _preview, tp = _mixed_plane(0, "u2", (0, 9000), size=(10, 14), seed=7)
    write_raw(str(tmp_path / "label.czi"), [dict(tl, tags=stage)], scaling)
    write_raw(str(tmp_path / "preview.czi"), [dict(tp, tags=stage)], scaling)
    _image, t0 = _mixed_plane(0, "u2", (0, 4000))
    path = str(tmp_path / "slide.czi")
    write_raw(path, [dict(t0, tags=stage)], scaling,
              attachments=[("SlidePreview", "CZI", (tmp_path / "preview.czi").read_bytes()),
                           ("Label", "CZI", (tmp_path / "label.czi").read_bytes())])
    with _native(str(tmp_path / "label.czi")) as alone:
        assert alone.images[0].metadata.position          # the tags are read
    for resolutions in ("base", "all"):
        with _native(path, resolutions=resolutions) as f:
            assert f.images[0].metadata.position
            assert f.images[0].metadata.coordinate_system == "stage"
            assert [im.metadata.position for im in f.images[1:]] == [{}, {}]
            assert [im.metadata.coordinate_system for im in f.images[1:]] == [None, None]


def test_a_compressed_label_reads_from_its_own_offsets(tmp_path):
    """A label whose subblock is compressed is read through the embedded file's
    handles (``_ShiftedHandles.read``), which once added the attachment's offset
    twice and read past it (CorruptFileError) -- raw subblocks took another path."""
    imagecodecs = pytest.importorskip("imagecodecs")
    label = np.random.default_rng(5).integers(0, 255, (12, 16)).astype("u1")
    write_raw(str(tmp_path / "label.czi"),
              [dict(series=0, plane={"C": 0}, x=0, y=0, height=12, width=16, dtype="u1",
                    compression=5, payload=imagecodecs.zstd_encode(raw_payload(label)))])
    image, t0 = _mixed_plane(0, "u2", (0, 4000))
    path = str(tmp_path / "slide.czi")
    write_raw(path, [t0], attachments=[("Label", "CZI", (tmp_path / "label.czi").read_bytes())])
    with _native(path) as f:
        np.testing.assert_array_equal(f.images[1].read(t=0, c=0, z=0), label)


def test_stitched_is_the_deprecated_name_of_mosaic(tmp_path):
    path = str(tmp_path / "m.czi")
    write_czi(path, _mosaic(overlap=10))
    with _native(path, tiles="mosaic") as new:
        expected = new.images[0][...]
    with pytest.warns(DeprecationWarning, match="tiles='mosaic'"):
        old = _native(path, tiles="stitched")
    with old:
        assert len(old.images) == 1
        np.testing.assert_array_equal(old.images[0][...], expected)


# -- coordinate systems (plan 4.3, 4.13, 4.18) --------------------------------------------

SCALING = ("<Scaling><Items>"
           '<Distance Id="X"><Value>1E-06</Value></Distance>'
           '<Distance Id="Y"><Value>1E-06</Value></Distance>'
           "</Items></Scaling>")


@pytest.fixture
def metadata_reads(monkeypatch):
    """How often a CZI image's ``_read_metadata`` ran."""
    from micro_reader.backends import czi as czi_backend
    count = [0]
    real = czi_backend._CziImage._read_metadata

    def counting(self):
        count[0] += 1
        return real(self)
    monkeypatch.setattr(czi_backend._CziImage, "_read_metadata", counting)
    return count


def _tagged(series, mosaic, x, y, stage=None, size=(8, 10)):
    a = np.zeros(size, np.uint16)
    t = dict(series=series, mosaic=mosaic, plane={"C": 0}, x=x, y=y, height=size[0],
             width=size[1], dtype="u2", compression=0, payload=raw_payload(a))
    if stage is not None:
        t["tags"] = {"StageXPosition": stage[0], "StageYPosition": stage[1]}
    return t


def test_every_series_is_in_one_stage_system(tmp_path, metadata_reads):
    """Check 4.13 found a file's series in one stage space: every position
    names ``stage``.  A series with neither stage tags nor an XML position is
    unplaced (no system either).  Declaring reads no image's metadata."""
    from micro_reader._spatial import check_invariants
    path = str(tmp_path / "scenes.czi")
    # series 0: two tiles; series 1 far away on the same stage; series 2 untagged
    tiles = [_tagged(0, 0, 0, 0, (100.5, 200.5)), _tagged(0, 1, 10, 0, (110.5, 200.5)),
             _tagged(1, 0, 5000, 0, (5100.5, 200.5)), _tagged(2, 0, 9000, 0)]
    write_raw(path, tiles, SCALING)
    for tiles_policy, placed in (("mosaic", 2), ("separate", 3)):
        with _native(path, tiles=tiles_policy) as f:
            assert [s.id for s in f.coordinate_systems] == ["stage"]
            assert f.coordinate_systems[0].axes is None and not f.coordinate_systems[0].estimated
            assert f.coordinate_transformations == ()
            assert metadata_reads[0] == 0                   # declared without metadata
            check_invariants(f)                             # I1-I3 on every image
            metas = [im.metadata for im in f.images]
            assert [m.coordinate_system for m in metas] == ["stage"] * placed + [None]
            assert metas[-1].position == {}
            # the series' positions are in one frame: 5000 px of 1 um apart
            first, far = metas[0].position["x"].value, metas[placed - 1].position["x"].value
            assert far - first == pytest.approx(5000.0)
            assert f.canvas().metadata.coordinate_system == "stage"
        metadata_reads[0] = 0


def test_resolution_levels_carry_the_stage_system(tmp_path):
    a = np.zeros((16, 16), np.uint16)
    tiles = [dict(series=0, plane={"C": 0}, x=0, y=0, height=16, width=16, dtype="u2",
                  compression=0, payload=raw_payload(a),
                  tags={"StageXPosition": 8.0, "StageYPosition": 8.0}),
             dict(series=0, plane={"C": 0}, x=0, y=0, height=16, width=16, stored=(8, 8),
                  pyramid=2, dtype="u2", compression=0, payload=raw_payload(a[::2, ::2]))]
    path = str(tmp_path / "levels.czi")
    write_raw(path, tiles, SCALING)
    with _native(path, resolutions="all") as f:
        base, level = f.images
        assert level.index["resolution"] == 1
        assert base.metadata.coordinate_system == level.metadata.coordinate_system == "stage"
        assert level.metadata.position == base.metadata.position


def test_a_plate_is_in_the_stage_system(tmp_path):
    """A Zeiss plate's wells are stage readings of one run (plan 4.3: CZI
    plates take ``stage``, not one system per well as 4.9's Harmony)."""
    from micro_reader._spatial import check_invariants
    from test_hcs import _plate_xml
    scenes = {0: (2, 2, "B2"), 1: (2, 4, "B4")}
    path = str(tmp_path / "plate.czi")
    write_raw(path, [_tagged(0, 0, 0, 0, (900.0, 50.0)), _tagged(1, 0, 9000, 0, (9900.0, 50.0))],
              SCALING + _plate_xml(scenes))
    with _native(path, plates=True) as f:
        assert f.plates and [s.id for s in f.coordinate_systems] == ["stage"]
        check_invariants(f)
        assert [im.metadata.coordinate_system for im in f.images] == ["stage", "stage"]


def test_label_and_preview_are_unplaced_and_their_file_declares_nothing(tmp_path,
                                                                       metadata_reads):
    """4.18: the label and slide preview have no position and no system,
    also when their inner CZIs carry stage tags; the embedded CZIs declare
    no system of their own."""
    from micro_reader._spatial import check_invariants
    stage = (1500.5, -200.25)
    write_raw(str(tmp_path / "label.czi"), [_tagged(0, 0, 0, 0, stage)], SCALING)
    write_raw(str(tmp_path / "preview.czi"), [_tagged(0, 0, 0, 0, stage)], SCALING)
    path = str(tmp_path / "slide.czi")
    write_raw(path, [_tagged(0, 0, 0, 0, stage)], SCALING,
              attachments=[("SlidePreview", "CZI", (tmp_path / "preview.czi").read_bytes()),
                           ("Label", "CZI", (tmp_path / "label.czi").read_bytes())])
    with _native(str(tmp_path / "label.czi")) as alone:   # a file of its own
        assert alone.images[0].metadata.coordinate_system == "stage"
    metadata_reads[0] = 0
    with _native(path) as f:
        assert [s.id for s in f.coordinate_systems] == ["stage"]
        assert metadata_reads[0] == 0
        if hasattr(f, "_attached"):              # the Python reader: its embedded files
            assert [inner.coordinate_systems for inner in f._attached] == [(), ()]
        check_invariants(f)
        slide, *attached = f.images
        assert slide.metadata.coordinate_system == "stage"
        assert len(attached) == 2
        for im in attached:
            assert im.metadata.position == {} and im.metadata.coordinate_system is None


def test_czi_is_checked_strictly_by_the_session():
    import conftest
    assert "czi" not in conftest.POSITIONS_WITHOUT_A_SYSTEM


def _time_series(activated="true", value="60"):
    """The experiment's ``TimeSeriesSetup`` as ZEN writes it (``DefaultUnitFormat`` is
    the unit ZEN shows it in; the value is in seconds)."""
    return ("<Experiment><ExperimentBlocks><AcquisitionBlock><SubDimensionSetups>"
            f'<TimeSeriesSetup IsActivated="{activated}"><Interval><TimeSpan>'
            f"<Value>{value}</Value><DefaultUnitFormat>min</DefaultUnitFormat>"
            "</TimeSpan></Interval></TimeSeriesSetup>"
            "</SubDimensionSetups></AcquisitionBlock></ExperimentBlocks></Experiment>")


#: AcquisitionTime of the first channel at three timepoints, as ZEN writes them (7
#: decimals: read to the microsecond): 59.8273275 s apart on average
TIMES = ("2026-11-02T15:39:53.0977699Z", "2026-11-02T15:40:52.9250972Z",
         "2026-11-02T15:41:52.7524245Z")


def _timepoints(times=(None, None)):
    """A plane per timepoint and channel; channel 0 taken at *times* (None: no time
    recorded), channel 1 at a time no step may come from."""
    a = np.zeros((8, 10), np.uint16)
    return [dict(series=0, plane={"C": c, "T": t}, x=0, y=0, height=8, width=10, dtype="u2",
                 compression=0, payload=raw_payload(a),
                 tags={} if when is None else
                 {"AcquisitionTime": when if c == 0 else "2026-11-02T00:00:00Z"})
            for t, when in enumerate(times) for c in (0, 1)]


INCREMENT = ("<Information><Image><Dimensions><T><Positions><Interval><Increment>59.8273273"
             "</Increment></Interval></Positions></T></Dimensions></Image></Information>")


@pytest.mark.parametrize("times, metadata, step", [
    (TIMES, _time_series(), 119.654655 / 2),               # measured: the times win
    (TIMES, _time_series(activated="false"), 119.654655 / 2),
    (TIMES[:2], "", 59.827328),
    ((None, None), _time_series(), 60.0),                  # no times: the experiment's
    (TIMES[:1], _time_series(), 60.0),                     # one timepoint: nothing measured
    ((None, None), _time_series(activated="false"), None),  # no time series
    ((None, None), _time_series(value="0"), None),
    (TIMES, INCREMENT + _time_series(), 59.8273273),       # stitched: ZEN's Increment
])
def test_a_tile_scan_measures_its_time_step(tmp_path, times, metadata, step):
    """Issue #40, point 10: ZEN's tile scans record no time step; it is measured, the
    ``AcquisitionTime`` of the image's first subblock at its first and at its last
    timepoint apart over the steps between them.  Without times, the interval the
    experiment's ``TimeSeriesSetup`` set (60 s, shown as 1 min); a setup that is not
    activated is no time series.  The same data stitched in ZEN records ``Increment``,
    which is kept."""
    path = str(tmp_path / "timelapse.czi")
    write_raw(path, _timepoints(times), SCALING + metadata)
    with _native(path) as f:
        sizes = f.images[0].metadata.pixel_sizes
        if step is None:
            assert "t" not in sizes
        else:
            assert sizes["t"].unit == "second"
            assert sizes["t"].value == pytest.approx(step, rel=1e-12)


def _scene_centre(x, y):
    return ("<Information><Image><Dimensions><S><Scenes>"
            f'<Scene Index="0" Name="TR1"><CenterPosition>{x},{y}</CenterPosition></Scene>'
            "</Scenes></S></Dimensions></Image></Information>")


def test_a_scene_stitched_in_zen_is_placed_by_its_center_position(tmp_path):
    """Issue #40, point 9: a scene stitched in ZEN has no stage tags; its XML keeps
    ``Scene/CenterPosition``, the centre of the whole scene (the tiles' centre in the
    tile scan it came from), so its first pixel's centre is that minus half the scene."""
    a = np.zeros((8, 10), np.uint16)
    tile = dict(series=0, plane={"C": 0}, x=0, y=0, height=8, width=10, dtype="u2",
                compression=0, payload=raw_payload(a))
    path = str(tmp_path / "stitched.czi")
    write_raw(path, [tile], SCALING + _scene_centre(-100.5, 200.25))
    with _native(path) as f:
        md = f.images[0].metadata
        assert md.coordinate_system == "stage"
        assert {a: q.value for a, q in md.position.items()} == \
            pytest.approx({"x": -100.5 - 5 + 0.5, "y": 200.25 - 4 + 0.5})
    write_raw(path, [tile], SCALING)                       # neither: unplaced, as before
    with _native(path) as f:
        assert f.images[0].metadata.position == {}


def test_the_focus_of_the_first_plane_is_the_z_position(tmp_path):
    """Issue #40, point 6: every subblock records its ``FocusPosition``; the image's z
    is that of its first subblock, the first plane, with x and y from the stage tags or
    the scene.  An unplaced image gets no z either."""
    um = "micrometer"
    a = np.zeros((8, 10), np.uint16)

    def plane(z, tags):
        return dict(series=0, plane={"C": 0, "Z": z}, x=0, y=0, height=8, width=10, dtype="u2",
                    compression=0, payload=raw_payload(a), tags=tags)
    path = str(tmp_path / "focus.czi")
    stage = {"StageXPosition": 105.0, "StageYPosition": 204.0}
    write_raw(path, [plane(0, {**stage, "FocusPosition": 7835.711}),
                     plane(1, {**stage, "FocusPosition": 7845.711})], SCALING)
    with _native(path) as f:
        position = f.images[0].metadata.position
        assert {a: q.unit for a, q in position.items()} == {"x": um, "y": um, "z": um}
        assert {a: q.value for a, q in position.items()} == \
            pytest.approx({"x": 100.5, "y": 200.5, "z": 7835.711})
    write_raw(path, [plane(0, {"FocusPosition": 7835.711})], SCALING + _scene_centre(105.0, 204.0))
    with _native(path) as f:                              # stitched in ZEN: x, y from the scene
        assert f.images[0].metadata.position["z"] == micro_reader.Quantity(7835.711, um)
    write_raw(path, [plane(0, {"FocusPosition": 7835.711})], SCALING)
    with _native(path) as f:                              # unplaced: no z alone
        assert f.images[0].metadata.position == {}
    write_raw(path, [plane(0, stage)], SCALING)
    with _native(path) as f:                              # no focus recorded: x and y only
        assert set(f.images[0].metadata.position) == {"x", "y"}


def test_a_stack_whose_first_plane_is_missing_takes_its_focus_down(tmp_path):
    """Issue #40, point 6: a scene stitched in ZEN can lack a plane (here z 0 of the
    first scene): its first subblock is z 1, 10 um above, so the image's z is its focus
    less one z step.  Without a z step the z is not known."""
    a = np.zeros((8, 10), np.uint16)
    stage = {"StageXPosition": 105.0, "StageYPosition": 204.0}

    def tile(series, z, focus):
        return dict(series=series, plane={"C": 0, "Z": z}, x=100 * series, y=0, height=8, width=10,
                    dtype="u2", compression=0, payload=raw_payload(a),
                    tags={**stage, "FocusPosition": focus})
    tiles = [tile(1, 0, 7835.711), tile(1, 1, 7845.711), tile(0, 1, 7845.711)]
    step = '<Distance Id="Z"><Value>1E-05</Value></Distance>'
    path = str(tmp_path / "missing_plane.czi")
    write_raw(path, tiles, SCALING.replace("</Items>", step + "</Items>"))
    with _native(path) as f:
        zs = {im.index["series"]: im.metadata.position["z"].value for im in f.images}
        assert zs == pytest.approx({0: 7835.711, 1: 7835.711})
    write_raw(path, tiles, SCALING)
    with _native(path) as f:
        found = {im.index["series"]: set(im.metadata.position) for im in f.images}
        assert found == {0: {"x", "y"}, 1: {"x", "y", "z"}}


def _drifting_scan():
    """A tile scan of two tiles at three timepoints whose first tile moves: 2 px right at
    t 1, then 1 px down at t 2 (the stage drifts: issue #40, point 6), its stage tags and
    focus moving with it; the second tile stays.  Plane t of tile 0 holds t + 1."""
    tiles = []
    for t, (dx, dy, focus) in enumerate([(0, 0, 10.0), (2, 0, 11.0), (2, 1, 12.5)]):
        tiles.append(dict(series=0, mosaic=0, plane={"C": 0, "T": t}, x=dx, y=dy, height=8, width=10,
                          dtype="u2", compression=0, payload=raw_payload(np.full((8, 10), t + 1, np.uint16)),
                          tags={"StageXPosition": 105.0 + dx, "StageYPosition": 204.0 + dy,
                                "FocusPosition": focus}))
        tiles.append(dict(series=0, mosaic=1, plane={"C": 0, "T": t}, x=10, y=0, height=8, width=10,
                          dtype="u2", compression=0, payload=raw_payload(np.full((8, 10), 9, np.uint16)),
                          tags={"StageXPosition": 115.0, "StageYPosition": 204.0, "FocusPosition": focus}))
    return tiles


def test_a_tile_that_moves_reads_each_timepoint_in_its_own_box(tmp_path):
    """Issue #40, point 6 (a): a tile is what the camera took, so it stays one frame (8 x
    10) at every timepoint, each read from its own subblock, where one box over all
    timepoints grew to 9 x 12 with rows and columns never acquired.  Bio-Formats reads a
    tile so too.  Its position is the first timepoint's; ``plane_positions()`` holds each
    timepoint's (the stage tags of its plane, the focus as z)."""
    path = str(tmp_path / "drift.czi")
    write_raw(path, _drifting_scan(), SCALING)
    with _native(path, tiles="separate") as f:
        moving, still = f.images
        assert moving.shape == still.shape == (3, 1, 1, 8, 10)
        for t in range(3):
            assert (moving[t] == t + 1).all()
        md = moving.metadata
        assert {a: q.value for a, q in md.position.items()} == \
            pytest.approx({"x": 100.5, "y": 200.5, "z": 10.0})
        found = moving.plane_positions()
        assert isinstance(found, micro_reader.PlanePositions)
        assert (found.axes, found.coordinates, found.units) == ("tcz", "xyz", ("micrometer",) * 3)
        assert found.coordinate_system == md.coordinate_system == "stage"
        assert found.values.shape == (3, 1, 1, 3) and not found.values.flags.writeable
        np.testing.assert_allclose(found.values[:, 0, 0], [[100.5, 200.5, 10.0], [102.5, 200.5, 11.0],
                                                           [102.5, 201.5, 12.5]])
        np.testing.assert_allclose(found["x"][:, 0, 0], [100.5, 102.5, 102.5])
        assert found.at() == md.position                  # the planes at 0: the image's position
        assert found.at(t=2, c=0) == {"x": micro_reader.Quantity(102.5, "micrometer"),
                                      "y": micro_reader.Quantity(201.5, "micrometer"),
                                      "z": micro_reader.Quantity(12.5, "micrometer")}
        with pytest.raises(IndexError):
            found.at(t=3)
        with pytest.raises(KeyError):
            found.at(y=0)
        assert moving.plane_positions() is found         # read once
        # the tile that stays: one box, as before, and its focus per timepoint
        np.testing.assert_allclose(still.plane_positions().values[:, 0, 0, 2], [10.0, 11.0, 12.5])


def test_a_scene_read_as_a_mosaic_keeps_one_canvas(tmp_path):
    """ZEN places a mosaic's tiles on one canvas: the scene keeps its box around every
    tile at every timepoint, so each timepoint's first pixel lies where the first one's
    does when the stage and the canvas agree."""
    path = str(tmp_path / "drift.czi")
    write_raw(path, _drifting_scan(), SCALING)
    with _native(path, tiles="mosaic") as f:
        (scene,) = f.images
        assert scene.shape == (3, 1, 1, 9, 20)
        found = scene.plane_positions()
        np.testing.assert_allclose(found.values[:, 0, 0, :2], [[100.5, 200.5]] * 3)


def test_an_image_without_a_position_has_no_plane_positions(tmp_path):
    a = np.zeros((8, 10), np.uint16)
    path = str(tmp_path / "unplaced.czi")
    write_raw(path, [dict(series=0, plane={"C": 0, "T": t}, x=t, y=0, height=8, width=10, dtype="u2",
                          compression=0, payload=raw_payload(a)) for t in range(2)], SCALING)
    with _native(path) as f:
        (image,) = f.images
        assert image.shape == (2, 1, 1, 8, 10)            # one frame: its own box per plane
        assert image.metadata.position == {}
        assert image.plane_positions() is None
