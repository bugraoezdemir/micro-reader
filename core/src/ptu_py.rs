//! PicoQuant PTU (crate micro-reader-formats, module ptu) for Python: `PtuModel`, the
//! file's tags and the image histogram (frames, planes, lines, pixels, channels,
//! delay-time bins) made from its photon records in Rust.

use micro_reader_formats::error::{Error, ErrorKind};
use micro_reader_formats::ptu::{self, Ptu, Value};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

fn to_py_err(e: Error) -> PyErr {
    match e.kind {
        ErrorKind::Io => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(format!("{}: {}", e.kind.word(), e)),
    }
}

fn value_py<'py>(py: Python<'py>, v: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match v {
        Value::Empty => py.None().into_bound(py),
        Value::Bool(b) => b.into_pyobject(py)?.to_owned().into_any(),
        Value::Int(i) => i.into_pyobject(py)?.into_any(),
        Value::Float(f) | Value::DateTime(f) => f.into_pyobject(py)?.into_any(),
        Value::Text(s) => s.into_pyobject(py)?.into_any(),
        Value::Floats(f) => PyList::new(py, f)?.into_any(),
        Value::Bytes(b) => PyBytes::new(py, b).into_any(),
    })
}

#[pyclass(frozen, name = "PtuModel")]
struct PtuModel {
    p: Ptu,
}

#[pymethods]
impl PtuModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let path = std::path::PathBuf::from(path);
        let p = py.detach(|| ptu::open(&path)).map_err(to_py_err)?;
        Ok(PtuModel { p })
    }

    /// The histogram's shape: frames, planes, lines, pixels, channels, bins.
    #[getter]
    fn shape(&self) -> [usize; 6] {
        self.p.shape
    }

    /// 4 for a z-stack, 3 for an image.
    #[getter]
    fn ndim(&self) -> u32 {
        self.p.ndim
    }

    /// The tags: {name: value}, array tags as lists (missing elements None), the last
    /// value of a repeated tag kept (as ptufile keeps it). TDateTime values are days
    /// since 1899-12-30.
    fn tags<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let mut arrays: Vec<(String, Vec<Option<Bound<'py, PyAny>>>)> = Vec::new();
        for t in &self.p.tags {
            if t.index < 0 {
                d.set_item(&t.name, value_py(py, &t.value)?)?;
                continue;
            }
            let k = match arrays.iter().position(|(n, _)| n == &t.name) {
                Some(k) => k,
                None => {
                    arrays.push((t.name.clone(), Vec::new()));
                    arrays.len() - 1
                }
            };
            let values = &mut arrays[k].1;
            let i = t.index as usize;
            if i > 4096 {
                continue;
            }
            if values.len() <= i {
                values.resize_with(i + 1, || None);
            }
            values[i] = Some(value_py(py, &t.value)?);
        }
        for (name, values) in arrays {
            d.set_item(name, PyList::new(py, values)?)?;
        }
        Ok(d)
    }

    /// The pass over the records: photons, markers, frames, lines, channels_first,
    /// channels_last, channels_active, bins_used, line_time, acquisition_time (global
    /// time units), pixel_time and line_time as used to place photons.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let i = &self.p.info;
        let d = PyDict::new(py);
        d.set_item("photons", i.photons)?;
        d.set_item("markers", i.markers)?;
        d.set_item("frames", i.frames)?;
        d.set_item("lines", i.lines)?;
        d.set_item("channels_first", i.channels_first)?;
        d.set_item("channels_last", i.channels_last)?;
        d.set_item("channels_active", i.channels_active)?;
        d.set_item("bins_used", i.bins_used)?;
        d.set_item("acquisition_time", i.acquisition_time)?;
        d.set_item("global_pixel_time", self.p.pixel_time)?;
        d.set_item("global_line_time", self.p.line_time)?;
        d.set_item("record_type", self.p.record_type)?;
        d.set_item("records", self.p.records)?;
        d.set_item("bidirectional", self.p.bidirectional)?;
        d.set_item("sinusoidal", self.p.pixel_at_time.is_some())?;
        Ok(d)
    }

    /// The histogram of `sel`, six (start, stop) ranges along `shape`, added into `out`:
    /// a writable, C-contiguous uint16 buffer of the selection's sizes, zeros.
    fn histogram(&self, py: Python<'_>, sel: [(usize, usize); 6], out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u16> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("PtuModel.histogram: out must be a writable, C-contiguous uint16 array"));
        }
        let n = buf.item_count();
        let addr = buf.buf_ptr() as usize;
        let p = &self.p;
        // the buffer stays held (buf) while the GIL is released
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u16, n) };
            p.histogram_into(&sel, out)
        }).map_err(to_py_err)
    }
}

/// Whether the bytes start a PicoQuant TTTR file.
#[pyfunction]
fn ptu_is(head: &[u8]) -> bool {
    ptu::is_ptu(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PtuModel>()?;
    m.add_function(wrap_pyfunction!(ptu_is, m)?)?;
    Ok(())
}
