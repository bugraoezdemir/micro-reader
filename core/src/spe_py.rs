//! Princeton Instruments SPE (crate micro-reader-formats, module spe) for Python: `SpeModel`,
//! the header, SPE 3.0's footer layout and the regions' frames read in Rust (new format: Rust
//! only).

use micro_reader_formats::spe::{self, Spe};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

#[pyclass(frozen, name = "SpeModel")]
struct SpeModel {
    s: Spe,
}

#[pymethods]
impl SpeModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let s = py.detach(|| spe::open(&p)).map_err(to_py_err)?;
        Ok(SpeModel { s })
    }

    /// {"version", "dtype" (numpy code), "frames", "regions" [(height, width)], "footer" (the
    /// SPE 3.0 XML footer or None)}.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = &self.s;
        let d = PyDict::new(py);
        d.set_item("version", s.version)?;
        d.set_item("dtype", s.dtype)?;
        d.set_item("frames", s.frames)?;
        let regions = PyList::empty(py);
        for r in &s.regions {
            regions.append((r.height, r.width))?;
        }
        d.set_item("regions", regions)?;
        d.set_item("footer", s.footer.as_deref())?;
        Ok(d)
    }

    /// Frames `t0..t1` of region `r` into `out` (a writable C-contiguous buffer of exactly
    /// their bytes).
    fn read(&self, py: Python<'_>, r: usize, t0: u64, t1: u64, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("SpeModel.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let s = &self.s;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            s.read(r, t0, t1, out)
        }).map_err(to_py_err)
    }
}

/// Whether `head` (the first 4100 bytes, or fewer for a short file) could be an SPE header.
#[pyfunction]
fn spe_is(head: &[u8]) -> bool {
    spe::is_spe(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SpeModel>()?;
    m.add_function(wrap_pyfunction!(spe_is, m)?)?;
    Ok(())
}
