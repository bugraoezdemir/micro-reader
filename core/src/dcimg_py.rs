//! Hamamatsu DCIMG (crate micro-reader-formats, module dcimg) for Python: `DcimgModel`,
//! the frames read in Rust (new format: Rust only).

use micro_reader_formats::dcimg::{self, Dcimg};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::to_py_err;

#[pyclass(frozen, name = "DcimgModel")]
struct DcimgModel {
    d: Dcimg,
}

#[pymethods]
impl DcimgModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let d = py.detach(|| dcimg::open(&p)).map_err(to_py_err)?;
        Ok(DcimgModel { d })
    }

    /// {"frames", "height", "width", "dtype", "version", "x0", "y0", "binning",
    /// "fixed_line" (the line whose first pixels are put back, or None)}
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = &self.d;
        let x = PyDict::new(py);
        x.set_item("frames", d.frames)?;
        x.set_item("height", d.height)?;
        x.set_item("width", d.width)?;
        x.set_item("dtype", if d.item == 1 { "u1" } else { "u2" })?;
        x.set_item("version", d.version)?;
        x.set_item("x0", d.x0)?;
        x.set_item("y0", d.y0)?;
        x.set_item("binning", d.binning)?;
        x.set_item("fixed_line", d.fix.map(|f| f.0))?;
        x.set_item("warnings", d.warnings.clone())?;
        Ok(x)
    }

    /// Rows `y0..y1` of frame `t` into `out` (a writable C-contiguous buffer).
    fn read(&self, py: Python<'_>, t: u64, y0: u64, y1: u64, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("DcimgModel.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let d = &self.d;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            d.read(t, y0, y1, out)
        }).map_err(to_py_err)
    }
}

/// Whether `head` (a file's first bytes) starts a DCIMG file.
#[pyfunction]
fn dcimg_is(head: &[u8]) -> bool {
    dcimg::is_dcimg(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DcimgModel>()?;
    m.add_function(wrap_pyfunction!(dcimg_is, m)?)?;
    Ok(())
}
