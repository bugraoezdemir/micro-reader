//! NIfTI-1 / NIfTI-2 and Analyze 7.5 (crate micro-reader-formats, module nifti) for
//! Python: `NiftiModel`, the header and the planes read (and inflated) in Rust.

use micro_reader_formats::error::{Error, ErrorKind};
use micro_reader_formats::nifti::{self, Nifti};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn to_py_err(e: Error) -> PyErr {
    match e.kind {
        ErrorKind::Io => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(format!("{}: {}", e.kind.word(), e)),
    }
}

#[pyclass(frozen, name = "NiftiModel")]
struct NiftiModel {
    n: Nifti,
}

#[pymethods]
impl NiftiModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let n = py.detach(|| nifti::open(&p)).map_err(to_py_err)?;
        Ok(NiftiModel { n })
    }

    /// The header: version (0: Analyze), dtype, samples, sizes (x, y, z, t, components),
    /// pixdim (x, y, z, t), space_unit, time_unit, slope, inter, datatype, intent,
    /// description, data_path, gzip.
    fn header<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let n = &self.n;
        let d = PyDict::new(py);
        d.set_item("version", n.version)?;
        d.set_item("dtype", n.dtype)?;
        d.set_item("samples", n.samples)?;
        d.set_item("sizes", n.sizes)?;
        d.set_item("pixdim", n.pixdim)?;
        d.set_item("space_unit", n.space_unit)?;
        d.set_item("time_unit", n.time_unit)?;
        d.set_item("slope", n.slope)?;
        d.set_item("inter", n.inter)?;
        d.set_item("datatype", n.datatype)?;
        d.set_item("intent", n.intent)?;
        d.set_item("description", &n.description)?;
        d.set_item("data_path", n.data_path.display().to_string())?;
        d.set_item("gzip", n.gzip)?;
        Ok(d)
    }

    /// Planes `z0..z1` of volume (`t`, `c`) into `out`, a writable C-contiguous buffer
    /// of exactly their bytes (y, x, samples; native byte order).
    fn read(&self, py: Python<'_>, z0: u64, z1: u64, t: u64, c: u64, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("NiftiModel.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let n = &self.n;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            n.read(z0, z1, t, c, out)
        }).map_err(to_py_err)
    }
}

/// Whether `head` (the file's first bytes) and `name` are a NIfTI or Analyze header.
#[pyfunction]
fn nifti_is(head: &[u8], name: &str) -> bool {
    nifti::is_nifti(head, name)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NiftiModel>()?;
    m.add_function(wrap_pyfunction!(nifti_is, m)?)?;
    Ok(())
}
