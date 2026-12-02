//! KLB (crate micro-reader-formats, module klb) for Python (Workplan RP6, decision
//! MR-17): `KlbModel`, the header, the block table and the pixel sizes made in Rust, and
//! the reads done there: the blocks a read touches are read and decoded (bzip2, zlib;
//! micro-reader-codecs) on the engine's threads without Python's lock, kept in a block
//! cache, and put into place.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use micro_reader_codecs::decode;
use micro_reader_formats::klb::{self, Klb};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use rayon::prelude::*;

use crate::errors::to_py_err;

type Ranges = [(u64, u64); 5];

/// Decoded blocks kept, up to this many bytes (the Python reader's DECODE_CACHE_BYTES):
/// the usual block (96 x 96 x 8) is thinner than a reader's chunk of z.
const CACHE_BYTES: usize = 64 << 20;

/// Decoded blocks, least recently used first out, within a byte budget.
struct Cache {
    budget: usize,
    used: usize,
    blocks: HashMap<u64, Arc<Vec<u8>>>,
    order: VecDeque<u64>,
}

impl Cache {
    fn get(&mut self, number: u64) -> Option<Arc<Vec<u8>>> {
        let hit = self.blocks.get(&number).cloned()?;
        if let Some(k) = self.order.iter().position(|n| *n == number) {
            self.order.remove(k);
        }
        self.order.push_back(number);
        Some(hit)
    }

    fn put(&mut self, number: u64, data: Arc<Vec<u8>>) {
        if data.len() > self.budget || self.blocks.contains_key(&number) {
            return;
        }
        while self.used + data.len() > self.budget {
            let Some(old) = self.order.pop_front() else { break };
            if let Some(d) = self.blocks.remove(&old) {
                self.used -= d.len();
            }
        }
        self.used += data.len();
        self.blocks.insert(number, data);
        self.order.push_back(number);
    }

    fn clear(&mut self) {
        self.blocks.clear();
        self.order.clear();
        self.used = 0;
    }
}

#[pyclass(frozen, name = "KlbModel")]
struct KlbModel {
    k: Klb,
    cache: Mutex<Cache>,
    /// The file, opened at the first block read and shared by the decoding threads
    /// (positional reads); dropped by `clear`. A block opened the file again for each
    /// read, which cost 0.3-0.5 ms per block on NFS (2026-12-01).
    file: Mutex<Option<Arc<std::fs::File>>>,
}

/// `buf.len()` bytes of `f` at `at` (fewer only at the end of the file), without moving a
/// shared position: any number of threads may read the one handle.
fn read_at(f: &std::fs::File, buf: &mut [u8], at: u64) -> std::io::Result<usize> {
    let mut done = 0;
    while done < buf.len() {
        #[cfg(windows)]
        let k = std::os::windows::fs::FileExt::seek_read(f, &mut buf[done..], at + done as u64)?;
        #[cfg(unix)]
        let k = std::os::unix::fs::FileExt::read_at(f, &mut buf[done..], at + done as u64)?;
        if k == 0 {
            break;
        }
        done += k;
    }
    Ok(done)
}

/// Block `number` of `k` read and decoded: little-endian bytes of its shape. Err: the
/// Python reader's message.
fn decode_block(k: &Klb, f: &std::fs::File, number: u64) -> Result<Vec<u8>, String> {
    let at = micro_reader_formats::text::quoted(&k.path);
    let fail = |e: String| format!("{at}: block {number}: {e}");
    let (offset, length, shape) = k.block_bytes(number).map_err(|e| fail(e.message))?;
    let size = shape.iter().product::<u64>() as usize * k.itemsize;
    let mut stored = vec![0u8; length as usize];
    let got = read_at(f, &mut stored, offset).map_err(|e| fail(e.to_string()))?;
    stored.truncate(got);                  // a short last block: as reading to the end gave
    let data = match k.compression {
        klb::BZIP2 => decode::bzip2_to_vec(&stored, size).map_err(fail)?,
        klb::ZLIB => {
            let mut out = vec![0u8; size];
            match decode::zlib(&stored, &mut out) {
                Ok(n) => {
                    out.truncate(n);
                    out
                }
                // more than its shape holds (or damaged): decoded whole, for the size
                Err(_) => decode::zlib_to_vec(&stored).map_err(fail)?,
            }
        }
        _ => stored,
    };
    if data.len() != size {
        let s: Vec<String> = shape.iter().map(|n| n.to_string()).collect();
        return Err(format!("{at}: block {number} decodes to {} bytes, its shape ({}) holds {size}", data.len(), s.join(", ")));
    }
    Ok(data)
}

/// The part `src` of a decoded block (its `shape`) into `out` (shaped `oshape`) at `dst`;
/// `item` bytes per value, swapped when this machine is big-endian.
fn place(data: &[u8], shape: [u64; 5], src: Ranges, out: &mut [u8], oshape: [u64; 5], dst: Ranges, item: usize) {
    let stride = |s: [u64; 5]| {
        let mut st = [0u64; 5];
        let mut acc = 1u64;
        for k in (0..5).rev() {
            st[k] = acc;
            acc *= s[k];
        }
        st
    };
    let (ss, os) = (stride(shape), stride(oshape));
    let run = ((src[4].1 - src[4].0) as usize) * item;
    for t in 0..src[0].1 - src[0].0 {
        for c in 0..src[1].1 - src[1].0 {
            for z in 0..src[2].1 - src[2].0 {
                for y in 0..src[3].1 - src[3].0 {
                    let si = ((src[0].0 + t) * ss[0] + (src[1].0 + c) * ss[1] + (src[2].0 + z) * ss[2]
                              + (src[3].0 + y) * ss[3] + src[4].0) as usize * item;
                    let di = ((dst[0].0 + t) * os[0] + (dst[1].0 + c) * os[1] + (dst[2].0 + z) * os[2]
                              + (dst[3].0 + y) * os[3] + dst[4].0) as usize * item;
                    let d = &mut out[di..di + run];
                    d.copy_from_slice(&data[si..si + run]);
                    if cfg!(target_endian = "big") && item > 1 {
                        for v in d.chunks_exact_mut(item) {
                            v.reverse();
                        }
                    }
                }
            }
        }
    }
}

impl KlbModel {
    /// The shared handle, opened at the first call.
    fn handle(&self) -> Result<Arc<std::fs::File>, String> {
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(f) = file.as_ref() {
            return Ok(f.clone());
        }
        let f = Arc::new(std::fs::File::open(&self.k.path).map_err(|e| {
            format!("{}: {e}", micro_reader_formats::text::quoted(&self.k.path))
        })?);
        *file = Some(f.clone());
        Ok(f)
    }
}

#[pymethods]
impl KlbModel {
    /// `head` and `size`: the file's first bytes and its size as the caller read them
    /// (`_parts.known_head`); the header and block table come from them when they hold them.
    #[new]
    #[pyo3(signature = (path, head=None, size=None))]
    fn new(py: Python<'_>, path: &str, head: Option<Vec<u8>>, size: Option<u64>) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let given = head.as_deref().zip(size);
        let k = py.detach(|| klb::open_with(&p, given)).map_err(to_py_err)?;
        // room for a block however large, or each read of one decodes it again
        let block_bytes = k.block.iter().product::<u64>() as usize * k.itemsize;
        let budget = CACHE_BYTES.max(4 * block_bytes);
        Ok(KlbModel { k, cache: Mutex::new(Cache { budget, used: 0, blocks: HashMap::new(), order: VecDeque::new() }),
                      file: Mutex::new(None) })
    }

    /// The image: shape and block (t, c, z, y, x), dtype (numpy code, little endian),
    /// compression (0 raw, 1 bzip2, 2 zlib), sizes {axis: (value, unit)}.
    fn image<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let k = &self.k;
        let d = PyDict::new(py);
        d.set_item("shape", k.shape)?;
        d.set_item("block", k.block)?;
        d.set_item("dtype", k.dtype)?;
        d.set_item("compression", k.compression)?;
        let sizes = PyDict::new(py);
        for (a, v) in &k.sizes {
            sizes.set_item(*a, (v.value, v.unit))?;
        }
        d.set_item("sizes", sizes)?;
        Ok(d)
    }

    /// Block `number`'s stored bytes and shape: (offset, length, (t, c, z, y, x)).
    fn block_bytes(&self, number: u64) -> PyResult<(u64, u64, [u64; 5])> {
        self.k.block_bytes(number).map_err(to_py_err)
    }

    /// Block `number` read and decoded, little-endian bytes of its shape (not cached).
    fn decode<'py>(&self, py: Python<'py>, number: u64) -> PyResult<Bound<'py, PyBytes>> {
        let data = py.detach(|| decode_block(&self.k, &*self.handle()?, number)).map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &data))
    }

    /// The blocks a read of `block` touches: [(number, ranges inside it, ranges out)].
    fn touched(&self, block: Ranges) -> Vec<(u64, Ranges, Ranges)> {
        self.k.touched(block)
    }

    /// How many of the blocks a read of `block` touches are not in the cache (each costs
    /// one decoded block of memory).
    fn uncached(&self, block: Ranges) -> usize {
        let cache = self.cache.lock().unwrap();
        self.k.touched(block).iter().filter(|(n, _, _)| !cache.blocks.contains_key(n)).count()
    }

    /// The pixels of `block` ((start, stop) per axis, t c z y x) into `out` (C-ordered,
    /// native byte order): the blocks it touches decoded in parallel (those not cached)
    /// and put into place. Returns the values decoded (cached blocks cost none).
    fn read(&self, py: Python<'_>, block: Ranges, out: &Bound<'_, PyAny>) -> PyResult<u64> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("KlbModel.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let k = &self.k;
        let oshape = [0, 1, 2, 3, 4].map(|i| block[i].1 - block[i].0);
        if oshape.iter().product::<u64>() as usize * k.itemsize != len {
            return Err(PyValueError::new_err("KlbModel.read: out does not hold the block"));
        }
        py.detach(|| -> Result<u64, String> {
            let touched = k.touched(block);
            let mut have: Vec<Option<Arc<Vec<u8>>>> = {
                let mut cache = self.cache.lock().unwrap();
                touched.iter().map(|(n, _, _)| cache.get(*n)).collect()
            };
            let need: Vec<usize> = (0..touched.len()).filter(|i| have[*i].is_none()).collect();
            let f = if need.is_empty() { None } else { Some(self.handle()?) };
            let decoded: Vec<Result<Vec<u8>, String>> = match &f {
                Some(f) => need.par_iter().map(|i| decode_block(k, f, touched[*i].0)).collect(),
                None => Vec::new(),
            };
            let mut read = 0u64;
            {
                let mut cache = self.cache.lock().unwrap();
                for (i, d) in need.iter().zip(decoded) {
                    let d = Arc::new(d?);
                    read += (d.len() / k.itemsize) as u64;
                    cache.put(touched[*i].0, d.clone());
                    have[*i] = Some(d);
                }
            }
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            for ((number, src, dst), data) in touched.iter().zip(&have) {
                let (_, _, shape) = k.block_bytes(*number).map_err(|e| e.message)?;
                place(data.as_ref().unwrap(), shape, *src, out, oshape, *dst, k.itemsize);
            }
            Ok(read)
        }).map_err(PyValueError::new_err)
    }

    /// The cached blocks dropped (the file closed).
    fn clear(&self) {
        self.cache.lock().unwrap().clear();
        *self.file.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<KlbModel>()?;
    Ok(())
}
