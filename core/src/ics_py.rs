//! ICS / IDS (crate micro-reader-formats, module ics) for Python (Workplan RP6, decision
//! MR-17): `IcsModel`, the header, the layout, where the pixels are and the metadata made
//! in Rust, and the pixels read there (mrc::Sections; gzip pixels from the inflated
//! stream, formats::inflate).

use micro_reader_formats::ics;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

#[pyclass(frozen, name = "IcsModel")]
struct IcsModel {
    m: ics::Ics,
}

#[pymethods]
impl IcsModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let m = py.detach(|| ics::open(&p)).map_err(to_py_err)?;
        Ok(IcsModel { m })
    }

    /// The image: {"axes", "shape", "dtype" (numpy type string with byte order),
    /// "compression", "coordinates", "nbytes", "data" (the pixel file), "offset",
    /// "deflate" ((offset, length) or None), "sizes" {axis: (value, unit)}, "channels"
    /// [(excitation, emission)]}.
    fn image<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = &self.m;
        let q = |v: &micro_reader_formats::model::Quantity| (v.value, v.unit);
        let d = PyDict::new(py);
        d.set_item("axes", &m.layout.axes)?;
        d.set_item("shape", m.layout.shape.clone())?;
        d.set_item("dtype", &m.layout.dtype)?;
        d.set_item("compression", &m.layout.compression)?;
        d.set_item("coordinates", &m.layout.coordinates)?;
        d.set_item("nbytes", m.layout.nbytes)?;
        d.set_item("data", m.data.to_string_lossy().into_owned())?;
        d.set_item("offset", m.offset)?;
        d.set_item("deflate", m.deflate)?;
        let sizes = PyDict::new(py);
        for (a, v) in &m.sizes {
            sizes.set_item(a.to_string(), q(v))?;
        }
        d.set_item("sizes", sizes)?;
        let channels = PyList::empty(py);
        for (ex, em) in &m.channels {
            channels.append((ex.as_ref().map(q), em.as_ref().map(q)))?;
        }
        d.set_item("channels", channels)?;
        Ok(d)
    }

    /// Close the gzip stream's idle decoders (their file handles); the checkpoints stay.
    fn forget(&self) {
        if let Some(s) = &self.m.stream {
            s.forget();
        }
    }

    /// The pixels of `block` ((start, stop) per axis) into `out` (C-ordered,
    /// native byte order); `separate_bytes`: the columns worth skipping rather than one
    /// more read per row (the Python reader's SEPARATE_READ_BYTES). Returns the values read.
    fn read(&self, py: Python<'_>, block: Vec<(u64, u64)>, out: &Bound<'_, PyAny>, separate_bytes: u64) -> PyResult<u64> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("IcsModel.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let m = &self.m;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            m.read(&block, out, separate_bytes)
        }).map_err(to_py_err)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<IcsModel>()?;
    Ok(())
}
