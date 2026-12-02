//! OBF (crate micro-reader-formats, module obf) for Python: `ObfModel`, the stacks and
//! their decoded bytes, read in Rust (new format: Rust only).

use micro_reader_formats::obf::{self, Obf};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

#[pyclass(frozen, name = "ObfModel")]
struct ObfModel {
    o: Obf,
}

#[pymethods]
impl ObfModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let o = py.detach(|| obf::open(&p)).map_err(to_py_err)?;
        Ok(ObfModel { o })
    }

    /// {"version", "description", "keys" (the file's metadata keys), "skipped" [why],
    /// "stacks" [{"name", "description", "sizes" (first fastest), "axes" (one letter per
    /// dimension; "-": a size-1 dimension without a known label), "labels", "dtype",
    /// "compressed", "samples_written", "sizes_per_axis" {axis: (value, unit)}, "lengths",
    /// "offsets", "version"}]}
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let o = &self.o;
        let d = PyDict::new(py);
        d.set_item("version", o.version)?;
        d.set_item("description", &o.description)?;
        d.set_item("keys", o.keys.clone())?;
        d.set_item("skipped", o.skipped.clone())?;
        let stacks = PyList::empty(py);
        for s in &o.stacks {
            let x = PyDict::new(py);
            x.set_item("name", &s.name)?;
            x.set_item("description", &s.description)?;
            x.set_item("sizes", s.sizes.clone())?;
            x.set_item("axes", s.axes.iter().collect::<String>())?;
            x.set_item("labels", s.labels.clone())?;
            x.set_item("dtype", s.dtype)?;
            x.set_item("compressed", s.compressed)?;
            x.set_item("samples_written", s.samples_written)?;
            x.set_item("lengths", s.lengths.clone())?;
            x.set_item("offsets", s.offsets.clone())?;
            x.set_item("version", s.version)?;
            let sizes = PyDict::new(py);
            for (a, q) in s.pixel_sizes() {
                sizes.set_item(a.to_string(), (q.value, q.unit))?;
            }
            x.set_item("sizes_per_axis", sizes)?;
            stacks.append(x)?;
        }
        d.set_item("stacks", stacks)?;
        Ok(d)
    }

    /// Decoded bytes from `start` of stack `k` into `out` (a writable C-contiguous buffer;
    /// native order; samples not written are 0).
    fn read(&self, py: Python<'_>, k: usize, start: u64, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("ObfModel.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let o = &self.o;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            o.read(k, start, out)
        }).map_err(to_py_err)
    }
}

/// Whether `head` (a file's first bytes) starts an OBF file.
#[pyfunction]
fn obf_is(head: &[u8]) -> bool {
    obf::is_obf(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ObfModel>()?;
    m.add_function(wrap_pyfunction!(obf_is, m)?)?;
    Ok(())
}
