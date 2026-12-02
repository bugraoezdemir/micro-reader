//! Andor SIF (crate micro-reader-formats, module sif) for Python: `SifModel`, the header and
//! the float32 frames read in Rust (new format: Rust only).

use micro_reader_formats::sif::{self, Sif};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

#[pyclass(frozen, name = "SifModel")]
struct SifModel {
    s: Sif,
}

#[pymethods]
impl SifModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let s = py.detach(|| sif::open(&p)).map_err(to_py_err)?;
        Ok(SifModel { s })
    }

    /// The image: {"shape" (t, y, x), "dtype" "f4", "facts" {the header's fields, the axis
    /// strings, the subimages and the frames' timestamps}}.
    fn image<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = &self.s;
        let d = PyDict::new(py);
        d.set_item("shape", (s.frames, s.height, s.width))?;
        d.set_item("dtype", "f4")?;
        let facts = PyDict::new(py);
        let f = &s.facts;
        facts.set_item("sif_version", f.version)?;
        facts.set_item("experiment_time", f.experiment_time)?;
        facts.set_item("detector_temperature", f.temperature)?;
        facts.set_item("exposure_time", f.exposure_time)?;
        facts.set_item("cycle_time", f.cycle_time)?;
        facts.set_item("accumulated_cycle_time", f.accumulated_cycle_time)?;
        facts.set_item("accumulated_cycles", f.accumulated_cycles)?;
        facts.set_item("stack_cycle_time", f.stack_cycle_time)?;
        facts.set_item("pixel_readout_time", f.pixel_readout_time)?;
        facts.set_item("frame_axis", &s.axes[0])?;
        facts.set_item("data_type", &s.axes[1])?;
        facts.set_item("image_axis", &s.axes[2])?;
        let subs = PyList::empty(py);
        for k in &s.subimages {
            let one = PyDict::new(py);
            one.set_item("x", (k.x0, k.x1))?;
            one.set_item("y", (k.y0, k.y1))?;
            one.set_item("binning", (k.xbin, k.ybin))?;
            subs.append(one)?;
        }
        facts.set_item("subimages", subs)?;
        facts.set_item("timestamps", s.timestamps.clone())?;
        d.set_item("facts", facts)?;
        Ok(d)
    }

    /// Frames `t0..t1` into `out` (a writable C-contiguous buffer of exactly their bytes).
    fn read(&self, py: Python<'_>, t0: u64, t1: u64, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("SifModel.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let s = &self.s;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            s.read(t0, t1, out)
        }).map_err(to_py_err)
    }
}

/// Whether `head` starts a SIF file.
#[pyfunction]
fn sif_is(head: &[u8]) -> bool {
    sif::is_sif(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SifModel>()?;
    m.add_function(wrap_pyfunction!(sif_is, m)?)?;
    Ok(())
}
