//! KLB (crate micro-reader-formats, module klb) for Python (Workplan RP6, decision
//! MR-17): `KlbModel`, the header, the block table and the pixel sizes made in Rust, and
//! the reads done there by the reader crate's `klb::KlbReader` (the blocks a read
//! touches read and decoded on rayon's threads without Python's lock, kept in a block
//! cache, and put into place).

use micro_reader::klb::{KlbReader, Ranges};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::errors::to_py_err;

#[pyclass(frozen, name = "KlbModel")]
struct KlbModel {
    r: KlbReader,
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
        let r = py.detach(|| KlbReader::open(&p, given)).map_err(to_py_err)?;
        Ok(KlbModel { r })
    }

    /// The image: shape and block (t, c, z, y, x), dtype (numpy code, little endian),
    /// compression (0 raw, 1 bzip2, 2 zlib), sizes {axis: (value, unit)}.
    fn image<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let k = &self.r.k;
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
        self.r.k.block_bytes(number).map_err(to_py_err)
    }

    /// Block `number` read and decoded, little-endian bytes of its shape (not cached).
    fn decode<'py>(&self, py: Python<'py>, number: u64) -> PyResult<Bound<'py, PyBytes>> {
        let data = py.detach(|| self.r.decode(number)).map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &data))
    }

    /// The blocks a read of `block` touches: [(number, ranges inside it, ranges out)].
    fn touched(&self, block: Ranges) -> Vec<(u64, Ranges, Ranges)> {
        self.r.k.touched(block)
    }

    /// How many of the blocks a read of `block` touches are not in the cache (each costs
    /// one decoded block of memory).
    fn uncached(&self, block: Ranges) -> usize {
        self.r.uncached(block)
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
        let r = &self.r;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            r.read(block, out)
        }).map_err(PyValueError::new_err)
    }

    /// The cached blocks dropped (the file closed).
    fn clear(&self) {
        self.r.clear();
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<KlbModel>()?;
    Ok(())
}
