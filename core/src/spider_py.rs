//! SPIDER (crate micro-reader-formats, module spider) for Python: `SpiderModel`, the header, a
//! stack's image headers and the slices read in Rust (new format: Rust only).

use micro_reader_formats::spider::{self, Spider};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

#[pyclass(frozen, name = "SpiderModel")]
struct SpiderModel {
    s: Spider,
}

#[pymethods]
impl SpiderModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let s = py.detach(|| spider::open(&p)).map_err(to_py_err)?;
        Ok(SpiderModel { s })
    }

    /// {"shape" (z, y, x), "pixel_size" (Å or None), "stack", "big_endian", "title",
    /// "images" [{"number", "stats" (min, max, mean, sd) or None}]}.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = &self.s;
        let d = PyDict::new(py);
        d.set_item("shape", (s.nz, s.ny, s.nx))?;
        d.set_item("pixel_size", s.pixel_size)?;
        d.set_item("stack", s.stack)?;
        d.set_item("big_endian", s.big_endian)?;
        d.set_item("title", &s.title)?;
        let images = PyList::empty(py);
        for i in &s.images {
            let one = PyDict::new(py);
            one.set_item("number", i.number)?;
            one.set_item("stats", i.stats.map(|v| (v[0], v[1], v[2], v[3])))?;
            images.append(one)?;
        }
        d.set_item("images", images)?;
        Ok(d)
    }

    /// Slices `z0..z1` of image `k` into `out` (a writable C-contiguous buffer of exactly their
    /// bytes).
    fn read(&self, py: Python<'_>, k: usize, z0: u64, z1: u64, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("SpiderModel.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let s = &self.s;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            s.read(k, z0, z1, out)
        }).map_err(to_py_err)
    }
}

/// Whether `head` (at least 92 bytes) is a SPIDER header in either byte order.
#[pyfunction]
fn spider_is(head: &[u8]) -> bool {
    spider::is_spider(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SpiderModel>()?;
    m.add_function(wrap_pyfunction!(spider_is, m)?)?;
    Ok(())
}
