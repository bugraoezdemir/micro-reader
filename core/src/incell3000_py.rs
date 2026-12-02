//! IN Cell 3000 frames (crate micro-reader-formats, module incell3000) for Python:
//! `FrmModel`, the header and the coded planes read in Rust (new format: Rust only).

use micro_reader_formats::incell3000::{self, Frm};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::to_py_err;

#[pyclass(frozen, name = "FrmModel")]
struct FrmModel {
    f: Frm,
}

#[pymethods]
impl FrmModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let f = py.detach(|| incell3000::open(&p)).map_err(to_py_err)?;
        Ok(FrmModel { f })
    }

    /// The image: {"shape" (c, y, x), "dtype" "u2", "facts" {the header's words and
    /// values, the table's length after the planes}}.
    fn image<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let f = &self.f;
        let d = PyDict::new(py);
        d.set_item("shape", (f.planes, f.size, f.size))?;
        d.set_item("dtype", "u2")?;
        let facts = PyDict::new(py);
        facts.set_item("header_words", (f.words[0], f.words[1]))?;
        facts.set_item("header_values", (f.values[0], f.values[1], f.values[2], f.values[3]))?;
        facts.set_item("trailing_values", f.trailing)?;
        d.set_item("facts", facts)?;
        Ok(d)
    }

    /// Planes `c0..c1` into `out` (a writable C-contiguous buffer of exactly their bytes).
    fn read(&self, py: Python<'_>, c0: u32, c1: u32, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("FrmModel.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let f = &self.f;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            f.read(c0, c1, out)
        }).map_err(to_py_err)
    }
}

/// Whether `head` (a file's first 28 bytes or more) starts an IN Cell 3000 frame's header.
#[pyfunction]
fn frm_is(head: &[u8]) -> bool {
    incell3000::is_frm(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FrmModel>()?;
    m.add_function(wrap_pyfunction!(frm_is, m)?)?;
    Ok(())
}
