"""Issue #40, point 4: a forked child (``multiprocessing``'s "fork", Linux's default
before Python 3.14) reads after its parent read on its decoding threads. The child has
its parent's memory but not its threads: a pool made in the parent has none there, and a
read waiting on one waited forever. The child now makes its own pools (the read engine's,
the Python route's), and its own file handles where they read from a shared position (the
Python route's).

Each child reads another half of the image than its parent read, so that it decodes
rather than finds its pixels in the parent's cache, and enough for the engine to use its
threads (at least 2 MB). A child that does not answer within a minute is killed.
"""
from __future__ import annotations

import multiprocessing as mp
import sys

import numpy as np
import pytest

import micro_reader
from _hdf5_writer import write_luxendo
from test_klb import write_klb

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="fork with threads: Linux only")

SHAPE = (32, 256, 320)                   # z y x: 2.6 MB a half
HALF = SHAPE[0] // 2


@pytest.fixture
def four_threads():
    old = micro_reader.decode_threads()
    micro_reader.set_decode_threads(4)
    yield
    micro_reader.set_decode_threads(old)


@pytest.fixture
def data():
    return np.random.default_rng(0).integers(0, 4000, SHAPE).astype(np.uint16)


@pytest.fixture(params=["luxendo", "klb"])
def path(request, tmp_path, data):
    if request.param == "luxendo":
        out = tmp_path / "Cam_long_00000.lux.h5"
        write_luxendo(out, data, levels=())
    else:
        out = tmp_path / "stack.klb"
        write_klb(out, data[None, None], compression=2, block=(64, 64, 8, 1, 1))
    return str(out)


def _half(image, k):
    """Half *k* of the image's z planes, as z y x."""
    return np.squeeze(np.asarray(image.read(z=slice(k * HALF, (k + 1) * HALF))))


def _in_child(read):
    """``read()`` in a forked child: ("ok", sum of its pixels), or ("error", text)."""
    ctx = mp.get_context("fork")
    answer = ctx.Queue()

    def run():
        try:
            answer.put(("ok", int(read().astype(np.int64).sum())))
        except BaseException as e:  # noqa: BLE001 - reported to the parent
            answer.put(("error", repr(e)))

    child = ctx.Process(target=run)
    child.start()
    child.join(60)
    if child.is_alive():
        child.kill()
        child.join()
        pytest.fail("the forked child hangs (killed after 60 s)")
    return answer.get(timeout=10)


def test_a_forked_child_reads_the_image_its_parent_opened(path, data, four_threads):
    with micro_reader.open(path) as f:
        image = f.images[0]
        np.testing.assert_array_equal(_half(image, 0), data[:HALF])        # the parent's threads
        assert _in_child(lambda: _half(image, 1)) == ("ok", int(data[HALF:].astype(np.int64).sum()))
        np.testing.assert_array_equal(_half(image, 1), data[HALF:])        # the parent reads on


def test_a_forked_child_opens_a_file_of_its_own(path, data, four_threads):
    def read():
        with micro_reader.open(path) as g:
            return _half(g.images[0], 1)

    with micro_reader.open(path) as f:
        np.testing.assert_array_equal(_half(f.images[0], 0), data[:HALF])
        assert _in_child(read) == ("ok", int(data[HALF:].astype(np.int64).sum()))


@pytest.mark.parametrize("positioned", [False, True], ids=["per-thread", "positioned"])
def test_a_forked_child_reads_through_handles_of_its_own(tmp_path, positioned):
    """The Python route's per-thread handles (``_io.ThreadHandles``) read with a seek and
    a read. A forked child had its parent's handle, and the two processes share its file
    position: while both read, each moved the other's, and a read got another place's
    bytes or ended early (CorruptFileError). The child opens its own. Positioned handles
    (the HDF5 reader's) share no position, and the child opens its own descriptor too."""
    from micro_reader._io import ThreadHandles

    path = tmp_path / "blocks.bin"
    path.write_bytes(b"".join(bytes([k]) * 4096 for k in range(256)))    # block k: byte k
    handles = ThreadHandles(str(path), positioned=positioned)
    handles.read(0, 16)                                                  # the parent's handle

    def reads(seed, rounds=200000):
        wrong = 0
        for i in range(rounds):
            k = (seed + 7 * i) % 256
            wrong += handles.read(k * 4096, 4096) != bytes([k]) * 4096
        return wrong

    ctx = mp.get_context("fork")
    answer, go = ctx.Queue(), ctx.Event()

    def run():
        go.wait(10)                                                     # both read at once
        try:
            answer.put(("ok", reads(1)))
        except BaseException as e:  # noqa: BLE001 - reported to the parent
            answer.put(("error", repr(e)))

    child = ctx.Process(target=run)
    child.start()
    go.set()
    try:
        assert reads(2) == 0
    finally:
        child.join(120)
        if child.is_alive():
            child.kill()
            child.join()
    assert answer.get(timeout=10) == ("ok", 0)
    handles.close()
