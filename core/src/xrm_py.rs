//! Zeiss / Xradia XRM, TXRM, TXM (crate micro-reader-formats, module xrm) for Python:
//! `XrmModel`, the `ImageInfo` streams and the images read in Rust (new format: Rust only).

use micro_reader_formats::xrm::{self, Xrm};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::to_py_err;

#[pyclass(frozen, name = "XrmModel")]
struct XrmModel {
    x: Xrm,
}

#[pymethods]
impl XrmModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let x = py.detach(|| xrm::open(&p)).map_err(to_py_err)?;
        Ok(XrmModel { x })
    }

    /// {"images", "height", "width", "dtype", "data_type", "pixel_size" (µm or None),
    /// "angles", "x_positions", "y_positions", "z_positions" (per image, may be empty),
    /// "has_reference"}.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let x = &self.x;
        let d = PyDict::new(py);
        d.set_item("images", x.images)?;
        d.set_item("height", x.height)?;
        d.set_item("width", x.width)?;
        d.set_item("dtype", x.dtype)?;
        d.set_item("data_type", x.data_type)?;
        d.set_item("pixel_size", x.pixel_size)?;
        d.set_item("angles", x.angles.clone())?;
        d.set_item("x_positions", x.x_positions.clone())?;
        d.set_item("y_positions", x.y_positions.clone())?;
        d.set_item("z_positions", x.z_positions.clone())?;
        d.set_item("has_reference", x.has_reference)?;
        Ok(d)
    }

    /// Images `k0..k1` into `out` (a writable C-contiguous buffer of exactly their bytes).
    fn read(&self, py: Python<'_>, k0: u64, k1: u64, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("XrmModel.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let x = &self.x;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            x.read(k0, k1, out)
        }).map_err(to_py_err)
    }
}

/// Whether `head` starts a Compound File Binary container (XRM's container).
#[pyfunction]
fn xrm_is(head: &[u8]) -> bool {
    xrm::is_xrm(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<XrmModel>()?;
    m.add_function(wrap_pyfunction!(xrm_is, m)?)?;
    Ok(())
}
