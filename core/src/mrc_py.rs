//! MRC and DeltaVision (crate micro-reader-formats, modules mrc and dv) for Python
//! (Workplan RP6, decision MR-17): `MrcModel` and `DvModel`, the header, the image and
//! its metadata made in Rust, and the pixels read in Rust.

use micro_reader_formats::dv::{self, Dv};
use micro_reader_formats::model::Quantity;
use micro_reader_formats::mrc::{self, Mrc};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

fn q(v: &Quantity) -> (f64, &'static str) {
    (v.value, v.unit)
}

/// `out` as a writable, C-contiguous byte buffer: (address, length).
fn out_buffer(out: &Bound<'_, PyAny>, what: &str) -> PyResult<(usize, usize)> {
    let buf: PyBuffer<u8> = PyBuffer::get(out)?;
    if buf.readonly() || !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{what}: out must be a writable, C-contiguous buffer")));
    }
    Ok((buf.buf_ptr() as usize, buf.len_bytes()))
}

#[pyclass(frozen, name = "MrcModel")]
struct MrcModel {
    m: Mrc,
}

#[pymethods]
impl MrcModel {
    /// `head` and `size`: the file's first bytes and its size as the caller read them
    /// (`_parts.known_head`); the header is parsed from them without opening the file.
    #[new]
    #[pyo3(signature = (path, head=None, size=None))]
    fn new(py: Python<'_>, path: &str, head: Option<Vec<u8>>, size: Option<u64>) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let given = head.as_deref().zip(size);
        let m = py.detach(|| mrc::open_with(&p, given)).map_err(to_py_err)?;
        Ok(MrcModel { m })
    }

    /// The image: axes (stored order), shape, dtype (numpy code, native order), sizes
    /// {axis: (value, unit)}, skewed (the warning's text, or None).
    fn image<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = &self.m;
        let d = PyDict::new(py);
        d.set_item("axes", &m.axes)?;
        d.set_item("shape", m.shape)?;
        d.set_item("dtype", m.dtype.code)?;
        let sizes = PyDict::new(py);
        for (a, v) in &m.sizes {
            sizes.set_item(*a, q(v))?;
        }
        d.set_item("sizes", sizes)?;
        d.set_item("skewed", m.skewed.as_deref())?;
        Ok(d)
    }

    /// The block ((start, stop) per stored axis) into `out` (native byte order);
    /// returns the values read. `chunk_bytes`, `separate_bytes`: as `Sections::read_with`.
    #[pyo3(signature = (block, out, chunk_bytes = micro_reader_formats::mrc::CHUNK_BYTES, separate_bytes = micro_reader_formats::mrc::SEPARATE_READ_BYTES))]
    fn read(&self, py: Python<'_>, block: [(u64, u64); 3], out: &Bound<'_, PyAny>, chunk_bytes: u64, separate_bytes: u64) -> PyResult<u64> {
        let (addr, len) = out_buffer(out, "MrcModel.read")?;
        let s = &self.m.sections;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            s.read_with(block, out, chunk_bytes, separate_bytes)
        }).map_err(to_py_err)
    }
}

#[pyclass(frozen, name = "DvModel")]
struct DvModel {
    d: Dv,
}

#[pymethods]
impl DvModel {
    /// `head` and `size`: as `MrcModel`'s.
    #[new]
    #[pyo3(signature = (path, head=None, size=None))]
    fn new(py: Python<'_>, path: &str, head: Option<Vec<u8>>, size: Option<u64>) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let given = head.as_deref().zip(size);
        let d = py.detach(|| dv::open_with(&p, given)).map_err(to_py_err)?;
        Ok(DvModel { d })
    }

    /// The image: axes (the section order, then "yx"), shape, dtype (numpy code, native
    /// order).
    fn image<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = &self.d;
        let out = PyDict::new(py);
        out.set_item("axes", format!("{}yx", d.order))?;
        let lead = d.lead();
        out.set_item("shape", (lead[0], lead[1], lead[2], d.head.ny as u64, d.head.nx as u64))?;
        out.set_item("dtype", d.dtype.code)?;
        Ok(out)
    }

    /// The metadata (the softWoRx logs read now): sizes {axis: (value, unit)}, channels
    /// [(name, emission, excitation)], warnings [text] (CompositeWarnings, in order).
    fn metadata<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = py.detach(|| self.d.metadata());
        let out = PyDict::new(py);
        let sizes = PyDict::new(py);
        for (a, v) in &m.sizes {
            sizes.set_item(*a, q(v))?;
        }
        out.set_item("sizes", sizes)?;
        let channels = PyList::empty(py);
        for (name, em, ex) in &m.channels {
            channels.append((name.as_deref(), em.as_ref().map(q), ex.as_ref().map(q)))?;
        }
        out.set_item("channels", channels)?;
        out.set_item("warnings", m.warnings.clone())?;
        Ok(out)
    }

    /// The block ((start, stop) per image axis) into `out` (native byte order); returns
    /// the values read.
    #[pyo3(signature = (block, out, chunk_bytes = micro_reader_formats::mrc::CHUNK_BYTES, separate_bytes = micro_reader_formats::mrc::SEPARATE_READ_BYTES))]
    fn read(&self, py: Python<'_>, block: [(u64, u64); 5], out: &Bound<'_, PyAny>, chunk_bytes: u64, separate_bytes: u64) -> PyResult<u64> {
        let (addr, len) = out_buffer(out, "DvModel.read")?;
        let d = &self.d;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            d.read_with(block, out, chunk_bytes, separate_bytes)
        }).map_err(to_py_err)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MrcModel>()?;
    m.add_class::<DvModel>()?;
    Ok(())
}
