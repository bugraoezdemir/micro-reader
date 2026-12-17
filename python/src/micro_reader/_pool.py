"""One process-wide thread pool for decoding and reading.

Codecs (zlib, LZW, zstd, JPEG, ...) and file reads release the GIL, so a
single read can decode and read its pieces on all cores instead of only on
the caller's thread.
Shared by every series, so the total number of decoding threads stays fixed
however many reads run at once.

Size: ``set_decode_threads(n)``, else the ``MICRO_READER_DECODE_THREADS``
environment variable, else the number of CPUs this process may use (``usable_cpus``: a
Slurm job's or a container's, not the whole machine's).  1 decodes on the caller's
thread (no pool).  Callers that already run many reads in parallel (like
eubi-bridge's writer) can lower it to avoid oversubscribing the CPU.
"""
from __future__ import annotations

import itertools
import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, Optional

_lock = threading.Lock()
_pool: Optional[ThreadPoolExecutor] = None
_threads: Optional[int] = None


def usable_cpus() -> int:
    """The CPUs this process may run on: a Slurm job or a container limited to some CPUs
    gets that number, not the whole machine's (``os.cpu_count()``). On a 256-CPU cluster
    node a 16-CPU job decoded with 256 threads, and its reads were up to 7x slower than
    with 16 (2026-12-01)."""
    count = getattr(os, "process_cpu_count", None)          # Python 3.13: the affinity mask
    if count is not None:
        return count() or 1
    try:
        return len(os.sched_getaffinity(0)) or 1            # Linux
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def decode_threads() -> int:
    """The number of decoding threads in use."""
    global _threads
    if _threads is None:
        env = os.environ.get("MICRO_READER_DECODE_THREADS")
        _threads = max(1, int(env)) if env else usable_cpus()
    return _threads


def set_decode_threads(n: int) -> None:
    """Set the number of decoding threads (1: decode on the caller's thread); fewer
    than 1 is refused (0 was taken as 1 in silence)."""
    global _pool, _threads
    if int(n) < 1:
        raise ValueError(f"set_decode_threads({n!r}): at least 1 thread (1 decodes on the "
                         f"caller's thread)")
    with _lock:
        old, _pool = _pool, None
        _threads = int(n)
    if old is not None:
        old.shutdown(wait=False)


def _after_fork_in_child() -> None:
    """A forked child (``multiprocessing``'s "fork") has its parent's pool but not its
    threads: the pool would take tasks and never run them (issue #40, point 4).  The
    child makes its own pool on first use; the parent's is left as it is (it has no
    threads here to stop), and so is the lock, made anew in case a parent thread held it."""
    global _lock, _pool
    _lock = threading.Lock()
    _pool = None


if hasattr(os, "register_at_fork"):                 # not on Windows: no fork there
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _get_pool() -> Optional[ThreadPoolExecutor]:
    global _pool
    if decode_threads() < 2:
        return None
    with _lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(decode_threads(), thread_name_prefix="micro-reader-decode")
        return _pool


def run(tasks: Iterable[Callable[[], int]]) -> int:
    """Run *tasks* (each returning a count) on the pool; return the sum.

    The iterable is consumed lazily and at most two tasks per thread are in
    flight, so whatever the tasks hold (compressed bytes, decoded segments)
    stays bounded however many there are.  Preparation done by the iterable
    itself -- reading bytes from a file handle that is not thread-safe --
    happens on the caller's thread.
    """
    pool = _get_pool()
    if pool is None:
        return sum(task() for task in tasks)
    tasks = iter(tasks)
    first, second = next(tasks, None), next(tasks, None)
    if second is None:                  # nothing to spread: skip the hand-off
        return first() if first is not None else 0
    tasks = itertools.chain((first, second), tasks)
    window, pending, total = 2 * decode_threads(), deque(), 0
    try:
        for task in tasks:
            pending.append(pool.submit(task))
            if len(pending) >= window:
                total += pending.popleft().result()
        while pending:
            total += pending.popleft().result()
    finally:
        for future in pending:          # after an error: don't leave work running
            future.cancel()
    return total
