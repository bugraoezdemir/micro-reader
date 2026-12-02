//! Bio-Rad PIC (crate micro-reader-formats, module biorad) for Python: `BioRadModel`, the
//! header, notes and pictures read in Rust (new format: Rust only).

use micro_reader_formats::biorad::{self, BioRad};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

#[pyclass(frozen, name = "BioRadModel")]
struct BioRadModel {
    b: BioRad,
}

#[pymethods]
impl BioRadModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let b = py.detach(|| biorad::open(&p)).map_err(to_py_err)?;
        Ok(BioRadModel { b })
    }

    /// {"shape" (npic, ny, nx), "itemsize", "z_stack", "pixel_sizes" (x, y, z in µm or None),
    /// "name", "lens", "mag_factor", "merged", "notes" [(type, text)]}.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let b = &self.b;
        let d = PyDict::new(py);
        d.set_item("shape", (b.npic, b.ny, b.nx))?;
        d.set_item("itemsize", b.itemsize)?;
        d.set_item("z_stack", b.z_stack)?;
        d.set_item("pixel_sizes", (b.step(2), b.step(3), b.step(4)))?;
        d.set_item("name", &b.name)?;
        d.set_item("lens", b.lens)?;
        d.set_item("mag_factor", b.mag_factor)?;
        d.set_item("merged", b.merged)?;
        let notes = PyList::empty(py);
        for n in &b.notes {
            notes.append((n.kind, n.text.clone()))?;
        }
        d.set_item("notes", notes)?;
        Ok(d)
    }

    /// Pictures `p0..p1` into `out` (a writable C-contiguous buffer of exactly their bytes).
    fn read(&self, py: Python<'_>, p0: u64, p1: u64, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("BioRadModel.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let b = &self.b;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            b.read(p0, p1, out)
        }).map_err(to_py_err)
    }
}

/// Whether `head` is a Bio-Rad PIC header (file id 12345 at byte 54).
#[pyfunction]
fn biorad_is(head: &[u8]) -> bool {
    biorad::is_biorad(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BioRadModel>()?;
    m.add_function(wrap_pyfunction!(biorad_is, m)?)?;
    Ok(())
}
