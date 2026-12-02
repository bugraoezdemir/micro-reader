//! ECAT 7 (crate micro-reader-formats, module ecat) for Python: `EcatModel`, the headers,
//! the matrix directory and the voxels read in Rust (new format: Rust only).

use micro_reader_formats::ecat::{self, Ecat};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

#[pyclass(frozen, name = "EcatModel")]
struct EcatModel {
    e: Ecat,
}

#[pymethods]
impl EcatModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let e = py.detach(|| ecat::open(&p)).map_err(to_py_err)?;
        Ok(EcatModel { e })
    }

    /// The image: {"shape" (t, z, y, x), "dtype" (numpy code, native order), "sizes"
    /// {axis: (value, unit)}, "facts" {the header fields kept as original metadata},
    /// "frames" [(start ms, duration ms, scale factor)]}.
    fn image<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let e = &self.e;
        let [nx, ny, nz] = e.dims();
        let d = PyDict::new(py);
        d.set_item("shape", (e.matrices.len() as u64, nz, ny, nx))?;
        d.set_item("dtype", e.dtype)?;
        let sizes = PyDict::new(py);
        for (a, q) in e.sizes() {
            sizes.set_item(a, (q.value, q.unit))?;
        }
        if let Some(q) = e.time_step() {
            sizes.set_item("t", (q.value, q.unit))?;
        }
        d.set_item("sizes", sizes)?;
        let facts = PyDict::new(py);
        facts.set_item("file_type", e.file_type)?;
        facts.set_item("sw_version", e.sw_version)?;
        facts.set_item("data_units", &e.data_units)?;
        facts.set_item("calibration_factor", e.calibration_factor)?;
        facts.set_item("study_description", &e.study_description)?;
        facts.set_item("patient_orientation", e.patient_orientation)?;
        facts.set_item("data_type", e.matrices[0].data_type)?;
        d.set_item("facts", facts)?;
        let frames = PyList::empty(py);
        for m in &e.matrices {
            frames.append((m.frame_start_ms, m.frame_duration_ms, m.scale_factor))?;
        }
        d.set_item("frames", frames)?;
        Ok(d)
    }

    /// Planes `z0..z1` of frame `t` into `out` (a writable C-contiguous buffer of exactly
    /// their bytes, native byte order).
    fn read(&self, py: Python<'_>, t: usize, z0: u64, z1: u64, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("EcatModel.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let e = &self.e;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            e.read(t, z0, z1, out)
        }).map_err(to_py_err)
    }
}

/// Whether `head` (a file's first bytes) starts an ECAT 7 file.
#[pyfunction]
fn ecat_is(head: &[u8]) -> bool {
    ecat::is_ecat(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<EcatModel>()?;
    m.add_function(wrap_pyfunction!(ecat_is, m)?)?;
    Ok(())
}
