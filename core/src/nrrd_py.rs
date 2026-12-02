//! NRRD (crate micro-reader-formats, module nrrd) for Python: `NrrdModel`, the header,
//! what each axis is, and the slabs of the slowest axis read and decoded in Rust.

use micro_reader_formats::error::{Error, ErrorKind};
use micro_reader_formats::nrrd::{self, Nrrd};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;

fn to_py_err(e: Error) -> PyErr {
    match e.kind {
        ErrorKind::Io => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(format!("{}: {}", e.kind.word(), e)),
    }
}

#[pyclass(frozen, name = "NrrdModel")]
struct NrrdModel {
    n: Nrrd,
}

#[pymethods]
impl NrrdModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let n = py.detach(|| nrrd::open(&p)).map_err(to_py_err)?;
        Ok(NrrdModel { n })
    }

    /// numpy dtype name of the pixels (as `read` returns them: native byte order).
    #[getter]
    fn dtype(&self) -> &'static str {
        self.n.dtype
    }

    /// Sizes, fastest axis first.
    #[getter]
    fn sizes(&self) -> Vec<u64> {
        self.n.sizes.clone()
    }

    /// Per axis (fastest first): x, y, z, t, c, s or "sequence".
    #[getter]
    fn roles(&self) -> Vec<&'static str> {
        self.n.roles.iter().map(|r| r.letter()).collect()
    }

    /// Per axis the pixel size and its unit as written ("" when none), or None.
    #[getter]
    fn spacing(&self) -> Vec<Option<(f64, String)>> {
        self.n.spacing.clone()
    }

    #[getter]
    fn origin(&self) -> Option<Vec<f64>> {
        self.n.origin.clone()
    }

    #[getter]
    fn labels(&self) -> Vec<String> {
        self.n.labels.clone()
    }

    #[getter]
    fn kinds(&self) -> Vec<String> {
        self.n.kinds.clone()
    }

    /// Every header field and key-value pair, as written.
    #[getter]
    fn fields(&self) -> Vec<(String, String)> {
        self.n.fields.clone()
    }

    /// The data files (the header file itself when the data is attached).
    #[getter]
    fn files(&self) -> Vec<String> {
        self.n.files.iter().map(|f| f.path.display().to_string()).collect()
    }

    /// Slabs `k0..k1` of the slowest axis into `out`, a writable C-contiguous buffer of
    /// exactly their bytes.
    fn read(&self, py: Python<'_>, k0: u64, k1: u64, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("NrrdModel.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let n = &self.n;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            n.read(k0, k1, out)
        }).map_err(to_py_err)
    }
}

/// Whether the bytes start an NRRD header.
#[pyfunction]
fn nrrd_is(head: &[u8]) -> bool {
    nrrd::is_nrrd(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NrrdModel>()?;
    m.add_function(wrap_pyfunction!(nrrd_is, m)?)?;
    Ok(())
}
