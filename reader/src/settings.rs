//! The process-wide settings of reading (micro-reader's Python `_pool`, `_io` and
//! `_engine`; the memory budget is [`crate::memory`]):
//!
//! - the number of decoding threads a read uses ([`decode_threads`]),
//! - what the decoded-segment cache of the process may hold ([`cache_limit`]),
//! - the process's read engine ([`engine`]): its open files and that cache, shared by
//!   every file opened through it.
//!
//! Each is set by its `set_` function, else by an environment variable, else a default.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use crate::engine::Engine;
use crate::{Error, ErrorKind, Result};

/// What the decoded-segment cache holds by default (Python `_io.DEFAULT_CACHE_LIMIT`).
pub const DEFAULT_CACHE_LIMIT: usize = 256 << 20;
/// Segments larger than this are not kept (Python `_engine`'s `Engine()` default).
pub const DEFAULT_ITEM_LIMIT: usize = 16 << 20;

/// 0: not set
static THREADS: AtomicUsize = AtomicUsize::new(0);
/// usize::MAX: not set
static CACHE_LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);
static ENGINE: Mutex<Option<Arc<Engine>>> = Mutex::new(None);

/// The CPUs this process may run on: a Slurm job's or a container's (its affinity
/// mask and CPU quota), not the whole machine's (Python `_pool.usable_cpus`).
pub fn usable_cpus() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// The number of decoding threads a read uses: [`set_decode_threads`], else the
/// `MICRO_READER_DECODE_THREADS` environment variable, else [`usable_cpus`]. 1 decodes on
/// the caller's thread.
pub fn decode_threads() -> usize {
    match THREADS.load(Relaxed) {
        0 => {
            let n = std::env::var("MICRO_READER_DECODE_THREADS").ok()
                .and_then(|v| v.trim().parse::<i64>().ok())
                .map_or_else(usable_cpus, |n| n.max(1) as usize);
            THREADS.store(n, Relaxed);
            n
        }
        n => n,
    }
}

/// Set the number of decoding threads (1: decode on the caller's thread); fewer than 1
/// is refused.
pub fn set_decode_threads(n: i64) -> Result<()> {
    if n < 1 {
        return Err(Error::new(ErrorKind::Argument, format!(
            "set_decode_threads({n}): at least 1 thread (1 decodes on the caller's thread)")));
    }
    THREADS.store(n as usize, Relaxed);
    Ok(())
}

/// What the decoded-segment cache of the process may hold, in bytes:
/// [`set_cache_limit`], else the `MICRO_READER_CACHE_LIMIT` environment variable, else
/// [`DEFAULT_CACHE_LIMIT`].
pub fn cache_limit() -> usize {
    match CACHE_LIMIT.load(Relaxed) {
        usize::MAX => {
            let n = std::env::var("MICRO_READER_CACHE_LIMIT").ok().filter(|v| !v.is_empty())
                .and_then(|v| crate::memory::parse_size(&v)).unwrap_or(DEFAULT_CACHE_LIMIT);
            CACHE_LIMIT.store(n, Relaxed);
            n
        }
        n => n,
    }
}

/// Set what the decoded-segment cache may hold (0 keeps nothing); None restores the
/// default. Least recently used segments go at once if the cache holds more.
pub fn set_cache_limit(limit: Option<usize>) {
    CACHE_LIMIT.store(limit.map_or(usize::MAX, |n| n.min(usize::MAX - 1)), Relaxed);
    let limit = cache_limit();
    if let Some(engine) = ENGINE.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
        let mut cache = engine.cache.lock().unwrap_or_else(|p| p.into_inner());
        cache.limit = limit;
        let room = cache.room();
        cache.shrink(room);
    }
}

/// What the decoded-segment cache of the process holds now, in bytes.
pub fn cached_bytes() -> usize {
    ENGINE.lock().unwrap_or_else(|p| p.into_inner()).as_ref()
        .map_or(0, |e| e.cache.lock().unwrap_or_else(|p| p.into_inner()).bytes())
}

/// usize::MAX: no cap
static READ_GAP: AtomicUsize = AtomicUsize::new(usize::MAX);
static OPEN_MEMBERS: AtomicUsize = AtomicUsize::new(32);
static OPEN_HDF5_FILES: AtomicUsize = AtomicUsize::new(64);

/// The member files of a plate or an OME companion set parsed and kept open at once
/// (`_fileset.OPEN_MEMBERS`, 32), for files opened from now on; their engine files, twice
/// that between reads.
pub fn open_members() -> usize {
    OPEN_MEMBERS.load(Relaxed)
}

/// Set [`open_members`] (at least 1); None sets the default back.
pub fn set_open_members(n: Option<usize>) {
    OPEN_MEMBERS.store(n.unwrap_or(32).max(1), Relaxed);
}

/// The HDF5 files of a Luxendo experiment (or any HDF5 set) kept open between reads
/// (`luxendo.OPEN_FILES`, 64): by the read engine, and as parses by the HDF5 model while
/// it opens or plans a read (`micro_reader_formats::hdf5::tree::open_files`), which
/// closes them once done (issue #40, point 3).
pub fn open_hdf5_files() -> usize {
    OPEN_HDF5_FILES.load(Relaxed)
}

/// Set [`open_hdf5_files`] (at least 1), the HDF5 model's parses included; None sets the
/// default back.
pub fn set_open_hdf5_files(n: Option<usize>) {
    OPEN_HDF5_FILES.store(n.unwrap_or(64).max(1), Relaxed);
    micro_reader_formats::hdf5::tree::set_open_files(n);
}

/// The most bytes an uncompressed read skips between rows rather than issuing one more
/// read: each format's own gap (32 kB), capped by [`set_read_gap`].
pub fn read_gap() -> usize {
    READ_GAP.load(Relaxed)
}

/// Cap the bytes skipped between rows (0: one read per row, as the Python reader's
/// `SEPARATE_READ_BYTES = 0` in its tests); None removes the cap.
pub fn set_read_gap(n: Option<usize>) {
    READ_GAP.store(n.unwrap_or(usize::MAX), Relaxed);
}

/// The process's read engine, made on first use with [`cache_limit`].
pub fn engine() -> Arc<Engine> {
    let mut e = ENGINE.lock().unwrap_or_else(|p| p.into_inner());
    e.get_or_insert_with(|| Arc::new(Engine::new(cache_limit(), DEFAULT_ITEM_LIMIT))).clone()
}
