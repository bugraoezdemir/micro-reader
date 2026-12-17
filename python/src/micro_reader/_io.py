"""Pieces every backend that reads segments on the decode pool needs."""
from __future__ import annotations

import builtins
import os
import threading
from collections import OrderedDict

import numpy as np

from ._errors import CorruptFileError


#: positioned reads (``os.pread``) where the platform has them: every platform but Windows
_PREAD = hasattr(os, "pread")
_PREADV = hasattr(os, "preadv")


class ThreadHandles:
    """One read-only file handle per thread for one file (seek + read on a
    shared handle is not thread-safe), kept open until :meth:`close`; a read after
    :meth:`close` opens the file again (a well-plate run closes the handles of the
    member files it read least recently).

    *positioned*: :meth:`read` and :meth:`readinto` read at an offset (``os.pread``) on
    one OS handle every thread shares, as the read engine does, so a file holds one
    handle however many threads read it (issue #40, point 3). Windows has no positioned
    reads: there, as in the read engine, each thread that reads keeps its own."""

    def __init__(self, path: str, positioned: bool = False):
        self.path = path
        self._local = threading.local()
        self._lock = threading.Lock()
        self._all: list = []
        #: (engine, file number) of this file in the read engine (``_engine``)
        self._engine = None
        self._positioned = positioned and _PREAD
        #: (process id, descriptor) of the shared handle (*positioned*)
        self._fd = None

    def get(self):
        """This thread's handle.  A forked child gets its own, not its parent's: the two
        would share one file position, and a seek in one process would move the other's
        read (issue #40, point 4)."""
        fh = getattr(self._local, "fh", None)
        pid = os.getpid()
        if fh is None or fh.closed or getattr(self._local, "pid", pid) != pid:
            fh = self._local.fh = builtins.open(self.path, "rb", buffering=0)
            self._local.pid = pid
            with self._lock:
                self._all.append(fh)
        return fh

    def _shared(self) -> int:
        """The descriptor every thread reads at an offset; a forked child opens its own
        (and closes its copy of the parent's)."""
        pid = os.getpid()
        with self._lock:
            if self._fd is None or self._fd[0] != pid:
                if self._fd is not None:
                    _close_fd(self._fd[1])
                self._fd = (pid, os.open(self.path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)))
            return self._fd[1]

    def _short(self, offset: int) -> CorruptFileError:
        return CorruptFileError(f"{self.path!r}: data at byte {offset} ends early "
                                "(truncated file?)")

    def read(self, offset: int, size: int) -> bytes:
        if self._positioned:
            fd, parts, done = self._shared(), [], 0
            while done < size:
                data = os.pread(fd, size - done, offset + done)
                if not data:
                    raise self._short(offset)
                parts.append(data)
                done += len(data)
            return parts[0] if len(parts) == 1 else b"".join(parts)
        fh = self.get()
        fh.seek(offset)
        data = fh.read(size)
        if len(data) != size:
            raise self._short(offset)
        return data

    def readinto(self, offset: int, out) -> None:
        """Fill the contiguous buffer *out* from the file at *offset*."""
        buf = memoryview(out).cast("B")
        done = 0
        if self._positioned:
            fd = self._shared()
            while done < len(buf):
                if _PREADV:
                    n = os.preadv(fd, [buf[done:]], offset + done)
                else:
                    data = os.pread(fd, len(buf) - done, offset + done)
                    n = len(data)
                    buf[done:done + n] = data
                if not n:
                    raise self._short(offset)
                done += n
            return
        fh = self.get()
        fh.seek(offset)
        while done < len(buf):
            n = fh.readinto(buf[done:])
            if not n:
                raise self._short(offset)
            done += n

    def engine_file(self, engine) -> int:
        """This file's number in the read engine *engine*, opened there on first
        use (and again after :meth:`close`)."""
        with self._lock:
            if self._engine is None or self._engine[0] is not engine:
                self._engine = (engine, engine.open(self.path))
            return self._engine[1]

    def close(self) -> None:
        with self._lock:
            handles, self._all = self._all, []
            engine, self._engine = self._engine, None
            shared, self._fd = self._fd, None
        for fh in handles:
            fh.close()
        if shared is not None:
            _close_fd(shared[1])
        if engine is not None:
            engine[0].close(engine[1])

    def __del__(self):
        # neither the shared descriptor nor the engine's handle is garbage-collected
        # with this object
        shared = getattr(self, "_fd", None)
        if shared is not None:
            _close_fd(shared[1])
        engine = getattr(self, "_engine", None)
        if engine is not None:
            try:
                engine[0].close(engine[1])
            except Exception:                       # noqa: BLE001 - interpreter exit
                pass


def _close_fd(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:                                 # already closed
        pass


#: what all decoded-block caches of a process may hold together, by default
DEFAULT_CACHE_LIMIT = 256 << 20

# One least-recently-used order over every cache of the process, so the number of
# open files does not multiply the memory the caches hold: (cache id, key) ->
# (cache, nbytes). Reentrant: a cache that is garbage-collected releases its bytes
# from __del__, which may run while this thread holds the lock.
#
# The read engine (micro-reader-core) keeps its own cache of decoded segments, and
# the limit covers both: the engine is told what these caches hold on every change
# and keeps at most the rest; these caches count what the engine holds when they add
# a block.  Each side can take at least half from the other: these caches give back
# down to half before an engine read (``yield_to_engine``), and the engine gives
# back down to half when one of these caches adds a block.
_shared_lock = threading.RLock()
_shared: OrderedDict = OrderedDict()
_shared_bytes = 0
_cache_limit = None
_ids = iter(range(1 << 62))


def cache_limit() -> int:
    """What all decoded-block caches of this process may hold together, in bytes."""
    global _cache_limit
    if _cache_limit is None:
        import os
        from ._memory import parse_size
        env = os.environ.get("MICRO_READER_CACHE_LIMIT")
        _cache_limit = parse_size(env) if env else DEFAULT_CACHE_LIMIT
    return _cache_limit


def set_cache_limit(limit) -> None:
    """Set what all decoded-block caches of this process may hold together (bytes or
    e.g. "512MB"; 0 keeps nothing), the read engine's included; None restores the
    default (the ``MICRO_READER_CACHE_LIMIT`` environment variable, else 256 MB).
    Least recently used blocks are dropped at once if the caches hold more."""
    global _cache_limit
    from ._memory import parse_size
    with _shared_lock:
        _cache_limit = None if limit is None else max(0, parse_size(limit))
        limit = cache_limit()
        engine = _engine_cache()
        held = 0
        if engine is not None:
            engine.set_cache_limit(limit)            # it keeps at most limit - ours
            held = engine.cached_bytes()
        _evict_shared(max(0, limit - held))
        _tell_engine(engine)


def _engine_cache():
    """The read engine of the process, if one was made (its cache counts too)."""
    from . import _engine
    return _engine._engine


def _tell_engine(engine) -> None:
    """Tell the engine what these caches hold (call with the lock held)."""
    if engine is not None:
        engine.set_held_elsewhere(_shared_bytes)


def yield_to_engine(engine, limit: int) -> None:
    """Before a read on *engine*: these caches give back down to half of *limit* if
    they hold more, and the engine learns what they hold."""
    with _shared_lock:
        if _shared_bytes > limit // 2:
            _evict_shared(limit // 2)
        engine.set_held_elsewhere(_shared_bytes)


def cached_bytes() -> int:
    """What the decoded-block caches of this process hold now, in bytes (the
    read engine's included)."""
    from ._engine import cached_bytes as engine_bytes
    with _shared_lock:
        return _shared_bytes + engine_bytes()


def _evict_shared(limit: int) -> None:
    global _shared_bytes
    while _shared_bytes > limit and _shared:
        (_, key), (cache, nbytes) = _shared.popitem(last=False)
        cache._drop(key)
        _shared_bytes -= nbytes


class DecodeCache:
    """Decoded segments (tiles, strips, chunks), least recently used out.

    Keeps a segment shared by neighbouring reads from being decoded twice.
    Segments above a quarter of ``max_bytes`` are not kept (a whole plane from
    a single-strip file would evict everything else). ``max_bytes`` caps this
    cache (one file or series); every cache of the process together stays within
    :func:`cache_limit`, so many open files do not hold many times the memory."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self._items: OrderedDict = OrderedDict()
        self._bytes = 0
        self._id = next(_ids)

    def get(self, key):
        with _shared_lock:
            seg = self._items.get(key)
            if seg is not None:
                self._items.move_to_end(key)
                _shared.move_to_end((self._id, key))
            return seg

    def put(self, key, seg: np.ndarray) -> None:
        global _shared_bytes
        if seg.nbytes > self.max_bytes // 4 or seg.nbytes > cache_limit():
            return
        seg.setflags(write=False)
        with _shared_lock:
            if key in self._items:
                return
            self._items[key] = seg
            self._bytes += seg.nbytes
            _shared[(self._id, key)] = (self, seg.nbytes)
            _shared_bytes += seg.nbytes
            while self._bytes > self.max_bytes:
                old_key = next(iter(self._items))
                _shared.pop((self._id, old_key))
                _shared_bytes -= self._items[old_key].nbytes
                self._drop(old_key)
            limit = cache_limit()
            engine = _engine_cache()
            held = 0
            if engine is not None:                   # the engine gives back down to half
                held = engine.shrink_cache(max(limit // 2, limit - _shared_bytes))
            _evict_shared(max(0, limit - held))
            _tell_engine(engine)

    def _drop(self, key) -> None:
        """Forget *key* (the shared order is updated by the caller)."""
        seg = self._items.pop(key, None)
        if seg is not None:
            self._bytes -= seg.nbytes

    def clear(self) -> None:
        global _shared_bytes
        with _shared_lock:
            for key, seg in self._items.items():
                if _shared.pop((self._id, key), None) is not None:
                    _shared_bytes -= seg.nbytes
            self._items.clear()
            self._bytes = 0
            _tell_engine(_engine_cache())

    def __del__(self):
        try:
            self.clear()
        except Exception:                           # noqa: BLE001 - interpreter exit
            pass
