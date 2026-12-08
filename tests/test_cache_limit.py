"""The decoded-block caches of a process share one byte limit (``set_cache_limit``):
many open files do not hold many times the memory one file's cache may.

On the Python route each file has its own ``DecodeCache`` under the shared limit; on the
Rust route (``MICRO_READER_FILE=rust``) the crate's read engine holds one cache for the
process, checked here through reads of files (``test_the_crate_cache_*``)."""
from __future__ import annotations

import numpy as np
import pytest

import micro_reader
from micro_reader import _io
from micro_reader._io import DecodeCache

from _route import RUST, python_route_only

MB = 1 << 20
#: the Python route's per-file caches
DECODE_CACHE = python_route_only("one cache for the process, the crate's (test_the_crate_cache_*)")


@pytest.fixture(autouse=True)
def _fresh_limit():
    micro_reader.set_cache_limit(0)          # empty: other tests' files share the caches
    micro_reader.set_cache_limit(None)
    yield
    micro_reader.set_cache_limit(None)


def _seg(mb):
    return np.zeros(int(mb * MB), dtype=np.uint8)


@DECODE_CACHE
def test_many_caches_share_one_limit():
    micro_reader.set_cache_limit("40MB")
    caches = [DecodeCache(64 * MB) for _ in range(10)]        # 10 files, 64 MB each
    for c in caches:
        for k in range(4):
            c.put(k, _seg(4))                                  # 16 MB per file: 160 MB
    assert micro_reader.cached_bytes() <= 40 * MB
    assert sum(c._bytes for c in caches) == micro_reader.cached_bytes()
    # least recently used went first: the last file still has its blocks
    assert caches[-1].get(3) is not None and caches[0].get(0) is None


@DECODE_CACHE
def test_reading_a_block_keeps_it():
    micro_reader.set_cache_limit("12MB")
    a, b = DecodeCache(64 * MB), DecodeCache(64 * MB)
    a.put("x", _seg(4))
    b.put("y", _seg(4))
    a.get("x")                                                 # x is now the most recent
    b.put("z", _seg(4))
    b.put("w", _seg(4))                                        # evicts y, not x
    assert a.get("x") is not None and b.get("y") is None


@DECODE_CACHE
def test_the_per_cache_cap_still_holds():
    c = DecodeCache(8 * MB)
    for k in range(4):
        c.put(k, _seg(2))
    assert c._bytes <= 8 * MB and micro_reader.cached_bytes() == c._bytes


@DECODE_CACHE
def test_lowering_the_limit_evicts_and_clear_releases():
    caches = [DecodeCache(64 * MB) for _ in range(3)]
    for i, c in enumerate(caches):
        c.put(i, _seg(8))
    assert micro_reader.cached_bytes() == 24 * MB
    micro_reader.set_cache_limit("10MB")
    assert micro_reader.cached_bytes() <= 10 * MB
    for c in caches:
        c.clear()
    assert micro_reader.cached_bytes() == 0


@DECODE_CACHE
def test_zero_keeps_nothing_and_blocks_above_the_limit_are_not_kept():
    micro_reader.set_cache_limit(0)
    c = DecodeCache(64 * MB)
    c.put(0, _seg(1))
    assert c.get(0) is None and micro_reader.cached_bytes() == 0
    micro_reader.set_cache_limit("2MB")
    c.put(1, _seg(3))                                          # larger than the limit
    assert c.get(1) is None


def test_default_and_environment(monkeypatch):
    assert micro_reader.cache_limit() == _io.DEFAULT_CACHE_LIMIT
    monkeypatch.setenv("MICRO_READER_CACHE_LIMIT", "1GB")
    micro_reader.set_cache_limit(None)
    assert micro_reader.cache_limit() == 1 << 30



# -- the Rust route: the crate's one cache, filled by reads --------------------------

rust_only = pytest.mark.skipif(not RUST, reason="the crate's cache: the Rust route (MICRO_READER_FILE=rust)")


def _one_tile_files(tmp_path, n):
    """*n* TIFFs of one zlib tile each, 1 MB decoded: one cached segment per file."""
    tifffile = pytest.importorskip("tifffile")
    paths = []
    for k in range(n):
        path = str(tmp_path / f"t{k}.tif")
        tifffile.imwrite(path, np.random.default_rng(k).integers(0, 255, (1024, 1024), dtype=np.uint8),
                         tile=(1024, 1024), compression="zlib")
        paths.append(path)
    return paths


def _read(image):
    """The samples a read of the whole image decoded (0: it came from the cache)."""
    image.stats.reset()
    image[...]
    return image.stats.pixels_read


def _opened(paths):
    """The files open (a file's cached segments go when it closes) and their images."""
    files = [micro_reader.open(p) for p in paths]
    return files, [f.images[0] for f in files]


@rust_only
def test_the_crate_cache_shares_one_limit_least_recent_first(tmp_path):
    files, images = _opened(_one_tile_files(tmp_path, 10))
    try:
        micro_reader.set_cache_limit("4MB")
        for im in images:
            assert _read(im) == MB
        assert 0 < micro_reader.cached_bytes() <= 4 * MB
        assert _read(images[-1]) == 0                    # the last read is still kept
        assert _read(images[0]) == MB                    # the first went first
    finally:
        for f in files:
            f.close()
    assert micro_reader.cached_bytes() == 0              # closing releases


@rust_only
def test_the_crate_cache_lowered_evicts(tmp_path):
    files, images = _opened(_one_tile_files(tmp_path, 3))
    try:
        for im in images:
            _read(im)
        assert micro_reader.cached_bytes() == 3 * MB
        micro_reader.set_cache_limit("2MB")
        assert micro_reader.cached_bytes() <= 2 * MB
    finally:
        for f in files:
            f.close()


@rust_only
def test_the_crate_cache_zero_keeps_nothing_and_larger_blocks_are_not_kept(tmp_path):
    files, (image,) = _opened(_one_tile_files(tmp_path, 1))
    try:
        micro_reader.set_cache_limit(0)
        assert _read(image) == MB and micro_reader.cached_bytes() == 0
        assert _read(image) == MB                        # decoded again
        micro_reader.set_cache_limit("512KB")
        _read(image)
        assert micro_reader.cached_bytes() == 0          # 1 MB does not fit 512 kB
    finally:
        files[0].close()

