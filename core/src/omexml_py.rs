//! OME-XML files holding their own pixels (crate micro-reader-formats, module omexml) for
//! Python: `OmeXmlModel`, the images, their metadata and the planes read in Rust (new format:
//! Rust only); zlib and bzip2 blocks uncompressed by micro-reader-codecs.

use micro_reader_codecs::decode;
use micro_reader_formats::omexml::{self, Compression, OmeXml};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;
use crate::tiff_py::meta_dict;

/// (wanted, found, used): the encoding the text was read in when not its declared one
type Fallback = (String, String, String);

#[pyclass(frozen, name = "OmeXmlModel")]
struct OmeXmlModel {
    m: OmeXml,
}

fn inflate(kind: Compression, data: &[u8]) -> Result<Vec<u8>, String> {
    match kind {
        Compression::None => Ok(data.to_vec()),
        Compression::Zlib => decode::zlib_to_vec(data),
        Compression::Bzip2 => decode::bzip2_to_vec(data, data.len() * 4),
    }
}

#[pymethods]
impl OmeXmlModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let m = py.detach(|| omexml::open(&p)).map_err(to_py_err)?;
        Ok(OmeXmlModel { m })
    }

    /// [{"name", "shape" (t, c, z, y, x), "dtype", "order", "blocks", "metadata" (as
    /// TiffModel.image_metadata gives it)}], and the encoding fallback (wanted, found, used)
    /// or None.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyList>, Option<Fallback>)> {
        let images = PyList::empty(py);
        for im in &self.m.images {
            let d = PyDict::new(py);
            d.set_item("name", &im.name)?;
            d.set_item("shape", im.sizes.to_vec())?;
            d.set_item("dtype", im.dtype)?;
            d.set_item("order", &im.order)?;
            d.set_item("blocks", im.blocks.len())?;
            let warnings: Vec<(&'static str, String)> = im.meta.warnings.iter().map(|w| ("user", w.clone())).collect();
            d.set_item("metadata", meta_dict(py, &im.meta, &warnings)?)?;
            images.append(d)?;
        }
        Ok((images, self.m.fallback.clone()))
    }

    /// Planes t0..t1, c0..c1, z0..z1 of image `k` (whole planes; t slowest) into `out` (a
    /// writable C-contiguous buffer of exactly their bytes).
    #[allow(clippy::too_many_arguments)]
    fn read(&self, py: Python<'_>, k: usize, t0: u64, t1: u64, c0: u64, c1: u64, z0: u64, z1: u64,
            out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("OmeXmlModel.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let m = &self.m;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            m.read(k, (t0, t1), (c0, c1), (z0, z1), out, &inflate)
        }).map_err(to_py_err)
    }
}

/// Whether the file at `path` holds BinData (pixels inside the XML).
#[pyfunction]
fn omexml_has_bindata(py: Python<'_>, path: &str) -> bool {
    let p = std::path::PathBuf::from(path);
    py.detach(|| omexml::has_bindata(&p))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<OmeXmlModel>()?;
    m.add_function(wrap_pyfunction!(omexml_has_bindata, m)?)?;
    Ok(())
}
