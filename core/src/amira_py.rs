//! AmiraMesh / Avizo lattices (crate micro-reader-formats, module amira) for Python:
//! `AmiraModel`, the header and the fields read in Rust (new format: Rust only).

use micro_reader_formats::amira::{self, Amira, Encoding};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

#[pyclass(frozen, name = "AmiraModel")]
struct AmiraModel {
    a: Amira,
}

#[pymethods]
impl AmiraModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let a = py.detach(|| amira::open(&p)).map_err(to_py_err)?;
        Ok(AmiraModel { a })
    }

    /// {"dims" (x, y, z), "sizes" {axis: (value, unit)}, "facts" {...}, "fields" [{"name",
    /// "dtype" (native), "components", "encoding"}]}
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let a = &self.a;
        let d = PyDict::new(py);
        d.set_item("dims", (a.dims[0], a.dims[1], a.dims[2]))?;
        let sizes = PyDict::new(py);
        for (ax, q) in a.sizes() {
            sizes.set_item(ax, (q.value, q.unit))?;
        }
        d.set_item("sizes", sizes)?;
        let facts = PyDict::new(py);
        facts.set_item("version", &a.version)?;
        facts.set_item("big_endian", a.big_endian)?;
        facts.set_item("coord_type", a.coord_type.as_deref())?;
        facts.set_item("bounding_box", a.bounding_box.map(|b| b.to_vec()))?;
        facts.set_item("unit", a.unit.as_deref())?;
        facts.set_item("content", a.content.as_deref())?;
        d.set_item("facts", facts)?;
        let fields = PyList::empty(py);
        for f in &a.fields {
            let x = PyDict::new(py);
            x.set_item("name", &f.name)?;
            x.set_item("dtype", f.dtype)?;
            x.set_item("components", f.components)?;
            x.set_item("encoding", match f.encoding {
                Encoding::Raw => "raw",
                Encoding::Ascii => "ascii",
                Encoding::Zip => "HxZip",
                Encoding::ByteRle => "HxByteRLE",
            })?;
            fields.append(x)?;
        }
        d.set_item("fields", fields)?;
        Ok(d)
    }

    /// Planes `z0..z1` of field `k` into `out` (a writable C-contiguous buffer of exactly
    /// their bytes: z, y, x[, components], native order).
    fn read(&self, py: Python<'_>, k: usize, z0: u64, z1: u64, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("AmiraModel.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let a = &self.a;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            a.read(k, z0, z1, out)
        }).map_err(to_py_err)
    }
}

/// Whether `head` (a file's first bytes) starts an AmiraMesh / Avizo file.
#[pyfunction]
fn amira_is(head: &[u8]) -> bool {
    amira::is_amira(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<AmiraModel>()?;
    m.add_function(wrap_pyfunction!(amira_is, m)?)?;
    Ok(())
}
