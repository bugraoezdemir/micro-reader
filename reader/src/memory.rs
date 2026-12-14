//! The memory budget for decoding (micro-reader's Python `_memory`; docs/PLAN.md,
//! "memory-bounded reads of huge compressed blocks").
//!
//! Compressed data is decoded per block (a TIFF strip or tile, a CZI subblock, an ND2
//! "lossless" frame, a whole PNG ...).
//!
//! - A block too large for the decoded-block caches ([`STREAM_THRESHOLD`]) is streamed
//!   where its codec allows it: decoded from its start, keeping only the rows a read
//!   needs.
//! - Every other block is decoded whole and reserves its size ([`reserve`]) while it is
//!   decoded: the blocks in flight never exceed [`limit`] together, whichever threads
//!   decode them; a decode that does not fit waits until others finish. A single block
//!   above the limit is an error ([`too_large`]). A thread that already holds part of
//!   the budget never waits for more (see [`reserve`]).
//!
//! Size: [`set_limit`], else the `MICRO_READER_MEMORY_LIMIT` environment variable, else a
//! quarter of the computer's memory. The limit is per process.

use std::sync::{Condvar, Mutex};

use crate::{Error, ErrorKind, Result};

/// When the computer's memory cannot be found.
pub const FALLBACK_LIMIT: usize = 4 << 30;
/// Never below this: a budget smaller than one camera frame helps nobody.
pub const MINIMUM_LIMIT: usize = 64 << 20;
/// Blocks larger than this are streamed where their codec allows.
pub const STREAM_THRESHOLD: usize = 16 << 20;
/// A decoded picture (JPEG, PNG, BMP ...) up to this size is kept for later reads.
pub const PICTURE_KEEP_BYTES: usize = 256 << 20;

/// The floor of the budget ([`set_minimum_limit`]; [`MINIMUM_LIMIT`] unless set).
static MINIMUM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(MINIMUM_LIMIT);
/// [`stream_threshold`]
static THRESHOLD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(STREAM_THRESHOLD);
/// [`picture_keep_bytes`]
static PICTURE_KEEP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(PICTURE_KEEP_BYTES);

/// The smallest budget [`set_limit`] and the environment variable give.
pub fn minimum_limit() -> usize {
    MINIMUM.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set the smallest budget (None: [`MINIMUM_LIMIT`]). Tests lower it to reach the
/// streamed and refused paths with small files (Python `_memory.MINIMUM_LIMIT`).
pub fn set_minimum_limit(n: Option<usize>) {
    MINIMUM.store(n.unwrap_or(MINIMUM_LIMIT), std::sync::atomic::Ordering::Relaxed);
}

/// The size above which a block is streamed where its codec allows ([`STREAM_THRESHOLD`]
/// unless set): a TIFF strip or tile.
pub fn stream_threshold() -> usize {
    THRESHOLD.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set [`stream_threshold`] (None: [`STREAM_THRESHOLD`]; Python `_memory.STREAM_THRESHOLD`).
pub fn set_stream_threshold(n: Option<usize>) {
    THRESHOLD.store(n.unwrap_or(STREAM_THRESHOLD), std::sync::atomic::Ordering::Relaxed);
}

/// The size up to which a decoded picture is kept for later reads; a larger one is
/// read by rows where its format allows, else decoded again for each read.
pub fn picture_keep_bytes() -> usize {
    PICTURE_KEEP.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set [`picture_keep_bytes`] (None: [`PICTURE_KEEP_BYTES`]; Python `raster.CACHE_BYTES`).
pub fn set_picture_keep_bytes(n: Option<usize>) {
    PICTURE_KEEP.store(n.unwrap_or(PICTURE_KEEP_BYTES), std::sync::atomic::Ordering::Relaxed);
}

struct Budget {
    limit: Option<usize>,
    reserved: usize,
    peak: usize,
}

static BUDGET: Mutex<Budget> = Mutex::new(Budget { limit: None, reserved: 0, peak: 0 });
static ROOM: Condvar = Condvar::new();

fn budget() -> std::sync::MutexGuard<'static, Budget> {
    BUDGET.lock().unwrap_or_else(|p| p.into_inner())
}

/// Bytes from "4294967296", "4GB", "512 MB", "1.5g" (binary units).
pub fn parse_size(value: &str) -> Option<usize> {
    let v = value.trim();
    let split = v.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(v.len());
    let (number, unit) = (&v[..split], v[split..].trim().to_ascii_lowercase());
    let scale: u64 = match unit.as_str() {
        "" | "b" => 1,
        "k" | "kb" | "kib" => 1 << 10,
        "m" | "mb" | "mib" => 1 << 20,
        "g" | "gb" | "gib" => 1 << 30,
        "t" | "tb" | "tib" => 1 << 40,
        _ => return None,
    };
    let n: f64 = number.parse().ok()?;
    Some((n * scale as f64) as usize)
}

/// The computer's memory in bytes, or None if it cannot be found.
pub fn physical_memory() -> Option<usize> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Status {
            length: u32,
            load: u32,
            total: u64,
            free: u64,
            page_total: u64,
            page_free: u64,
            virtual_total: u64,
            virtual_free: u64,
            extended: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
        }
        let mut s = Status { length: std::mem::size_of::<Status>() as u32, load: 0, total: 0, free: 0,
                             page_total: 0, page_free: 0, virtual_total: 0, virtual_free: 0, extended: 0 };
        // SAFETY: `s` is a valid MEMORYSTATUSEX with its length set
        let ok = unsafe { GlobalMemoryStatusEx(&mut s) };
        (ok != 0).then_some(s.total as usize)
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = text.lines().find(|l| l.starts_with("MemTotal:"))?;
        let kb: usize = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kb * 1024)
    }
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(name: *const std::ffi::c_char, old: *mut std::ffi::c_void, oldlen: *mut usize,
                            new: *mut std::ffi::c_void, newlen: usize) -> i32;
        }
        let mut total: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: a u64 out-buffer of its size for "hw.memsize"
        let r = unsafe { sysctlbyname(c"hw.memsize".as_ptr(), (&mut total as *mut u64).cast(), &mut len,
                                      std::ptr::null_mut(), 0) };
        (r == 0).then_some(total as usize)
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

/// The decoding memory budget of this process, in bytes.
pub fn limit() -> usize {
    let mut b = budget();
    if let Some(l) = b.limit {
        return l;
    }
    let l = match std::env::var("MICRO_READER_MEMORY_LIMIT").ok().filter(|v| !v.is_empty()) {
        Some(v) => parse_size(&v).map_or(FALLBACK_LIMIT, |n| n.max(minimum_limit())),
        None => physical_memory().map_or(FALLBACK_LIMIT, |t| (t / 4).max(minimum_limit())),
    };
    b.limit = Some(l);
    l
}

/// Set the decoding memory budget; None restores the default (the environment
/// variable, else a quarter of the memory). A budget below [`minimum_limit`] is raised
/// to it.
pub fn set_limit(limit: Option<usize>) {
    budget().limit = limit.map(|l| l.max(minimum_limit()));
    ROOM.notify_all();
}

static STREAM_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The decoded size above which an ND2 frame or a CZI subblock is not decoded whole but
/// streamed by rows or decoded by area (Python `_czi_rust._stream_bytes`): the memory
/// limit unless set.
pub fn stream_bytes() -> usize {
    match STREAM_BYTES.load(std::sync::atomic::Ordering::Relaxed) {
        0 => limit(),
        n => n,
    }
}

/// Set [`stream_bytes`]; None restores the memory limit. Smaller values stream more
/// (tests force every block through the streamed reads with 1).
pub fn set_stream_bytes(n: Option<usize>) {
    STREAM_BYTES.store(n.map_or(0, |n| n.max(1)), std::sync::atomic::Ordering::Relaxed);
}

/// Whether a block of `nbytes` is better streamed than decoded whole (when its codec
/// can be streamed).
pub fn should_stream(nbytes: usize) -> bool {
    nbytes > stream_threshold()
}

/// Whether a block of `nbytes` can ever be decoded whole.
pub fn fits(nbytes: usize) -> bool {
    nbytes <= limit()
}

/// The error for a block that cannot be decoded within the budget.
pub fn too_large(what: &str, nbytes: usize) -> Error {
    let mb = |n: usize| {
        let s = format!("{:.0}", n as f64 / (1u64 << 20) as f64);
        // thousands separated, as Python's "{:,.0f}"
        let mut out = String::new();
        for (i, c) in s.chars().enumerate() {
            if i > 0 && (s.len() - i) % 3 == 0 {
                out.push(',');
            }
            out.push(c);
        }
        out
    };
    Error::new(ErrorKind::MemoryLimit, format!(
        "{what} must be decoded whole ({} MB), more than the memory limit ({} MB).  Raise it with \
         micro_reader.set_memory_limit(...) or MICRO_READER_MEMORY_LIMIT", mb(nbytes), mb(limit())))
}

/// `nbytes` of the budget held while a block is decoded whole; given back when dropped.
/// It belongs to the thread that reserved it (it is not `Send`).
pub struct Reservation {
    nbytes: usize,
    _thread: std::marker::PhantomData<*const ()>,
}

thread_local! {
    /// What this thread holds of the budget now.
    static HELD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Hold `nbytes` of the budget (`what`: the block, for the error); waits while the
/// blocks in flight leave too little.
///
/// A thread that already holds part of the budget does not wait: it takes the room even
/// above the limit. Waiting there could wait for itself. The read engine reserves a
/// batch's memory and then waits for its thread pool; a thread of another rayon pool (a
/// caller's, such as dyna's) runs that pool's other jobs while it waits, and when one of
/// them reads again it reserves on the same thread, below the batch's own reservation.
/// With the budget full of such batches, every thread would wait for room only it can
/// give back (found 2026-12-14: micro-glancer reading through dyna's threads under a
/// 64 MB limit). The overshoot is bounded by the reads one thread nests.
pub fn reserve(nbytes: usize, what: &str) -> Result<Reservation> {
    if !fits(nbytes) {
        return Err(too_large(what, nbytes));
    }
    let lim = limit();
    let nested = HELD.with(|h| h.get() > 0);
    let mut b = budget();
    while !nested && b.reserved > 0 && b.reserved + nbytes > lim {
        b = ROOM.wait(b).unwrap_or_else(|p| p.into_inner());
    }
    b.reserved += nbytes;
    b.peak = b.peak.max(b.reserved);
    HELD.with(|h| h.set(h.get() + nbytes));
    Ok(Reservation { nbytes, _thread: std::marker::PhantomData })
}

impl Drop for Reservation {
    fn drop(&mut self) {
        HELD.with(|h| h.set(h.get().saturating_sub(self.nbytes)));
        budget().reserved -= self.nbytes;
        ROOM.notify_all();
    }
}

/// The most bytes reserved at once (for tests and diagnostics); `reset` starts again
/// from what is reserved now.
pub fn peak_reserved(reset: bool) -> usize {
    let mut b = budget();
    let peak = b.peak;
    if reset {
        b.peak = b.reserved;
    }
    peak
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert_eq!(parse_size("4GB"), Some(4 << 30));
        assert_eq!(parse_size("512 MB"), Some(512 << 20));
        assert_eq!(parse_size("1.5g"), Some(3 << 29));
        assert_eq!(parse_size("100"), Some(100));
        assert_eq!(parse_size("1 parsec"), None);
        assert!(physical_memory().is_some());
        let r = reserve(1 << 20, "a block").unwrap();
        assert!(peak_reserved(false) >= 1 << 20);
        drop(r);
        assert!(reserve(usize::MAX / 2, "a huge block").is_err());
    }
}
