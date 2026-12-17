"""``_io.ThreadHandles``: one handle per reading thread, or (*positioned*, the HDF5
reader's) one OS handle every thread shares, read at an offset with ``os.pread``. Issue
#40, point 3: an HDF5 file read on N threads held N handles, so a Luxendo experiment held
N times the files ``set_open_hdf5_files`` allows. Windows has no positioned reads: there
each reading thread keeps its own handle, as in the read engine."""
from __future__ import annotations

import os
import threading

import numpy as np
import pytest

from micro_reader import CorruptFileError
from micro_reader._io import ThreadHandles

PREAD = hasattr(os, "pread")


@pytest.fixture
def blocks(tmp_path):
    path = tmp_path / "blocks.bin"
    path.write_bytes(b"".join(bytes([k]) * 4096 for k in range(256)))    # block k: byte k
    return str(path)


def _read_on_threads(handles, n=8, rounds=200):
    wrong = []

    def run(seed):
        out = np.empty(4096, np.uint8)
        for i in range(rounds):
            k = (seed + 7 * i) % 256
            if i % 2:
                handles.readinto(k * 4096, out)
                ok = bool((out == k).all())
            else:
                ok = handles.read(k * 4096, 4096) == bytes([k]) * 4096
            if not ok:
                wrong.append((seed, k))

    threads = [threading.Thread(target=run, args=(s,)) for s in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return wrong


@pytest.mark.parametrize("positioned", [False, True], ids=["per-thread", "positioned"])
def test_threads_read_the_right_bytes(blocks, positioned):
    handles = ThreadHandles(blocks, positioned=positioned)
    assert _read_on_threads(handles) == []
    handles.close()


@pytest.mark.skipif(not PREAD, reason="no positioned reads (Windows): a handle per thread")
def test_positioned_handles_keep_one_descriptor_for_every_thread(blocks):
    handles = ThreadHandles(blocks, positioned=True)
    assert _read_on_threads(handles) == []
    assert handles._all == []                       # no per-thread file objects
    pid, fd = handles._fd
    assert pid == os.getpid()
    os.fstat(fd)                                    # open
    handles.close()
    assert handles._fd is None
    with pytest.raises(OSError):
        os.fstat(fd)
    assert handles.read(5 * 4096, 2) == b"\x05\x05"  # opened again after close
    handles.close()


@pytest.mark.skipif(PREAD, reason="positioned reads exist here")
def test_without_positioned_reads_each_thread_keeps_its_own_handle(blocks):
    handles = ThreadHandles(blocks, positioned=True)
    assert _read_on_threads(handles, n=3) == []
    assert handles._fd is None and len(handles._all) == 3
    handles.close()


@pytest.mark.parametrize("positioned", [False, True], ids=["per-thread", "positioned"])
def test_reading_past_the_end_says_where(blocks, positioned):
    handles = ThreadHandles(blocks, positioned=positioned)
    with pytest.raises(CorruptFileError, match=r"data at byte 1044480 ends early"):
        handles.read(255 * 4096, 8192)
    with pytest.raises(CorruptFileError, match=r"data at byte 1044480 ends early"):
        handles.readinto(255 * 4096, np.empty(8192, np.uint8))
    handles.close()


def test_the_python_routes_luxendo_limit_follows_the_process_setting(monkeypatch):
    """The Python route keeps as many .lux.h5 files open as the Rust route:
    micro_reader_core.set_open_hdf5_files (issue #40, point 3); before, it kept its own
    64 whatever the setting."""
    micro_reader_core = pytest.importorskip("micro_reader_core")
    if not hasattr(micro_reader_core, "open_hdf5_files"):
        pytest.skip("micro-reader-core older than 0.2.3")
    from micro_reader.backends import luxendo

    try:
        micro_reader_core.set_open_hdf5_files(3)
        assert luxendo.open_files() == 3
        monkeypatch.setattr(luxendo, "OPEN_FILES", 5)            # the tests' own override
        assert luxendo.open_files() == 5
    finally:
        micro_reader_core.set_open_hdf5_files(None)
    monkeypatch.setattr(luxendo, "OPEN_FILES", None)
    assert luxendo.open_files() == 64
