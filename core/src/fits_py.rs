//! FITS (crate micro-reader-formats, module fits) for Python: `FitsModel`, the HDU walk and the
//! image HDUs' planes read in Rust (new format: Rust only).

use micro_reader_formats::fits::{self, Fits};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

#[pyclass(frozen, name = "FitsModel")]
struct FitsModel {
    f: Fits,
}

#[pymethods]
impl FitsModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let f = py.detach(|| fits::open(&p)).map_err(to_py_err)?;
        Ok(FitsModel { f })
    }

    /// Every HDU's kind, in order.
    fn hdus(&self) -> Vec<String> {
        self.f.hdus.clone()
    }

    /// Each HDU as a refusal names it ("BINTABLE (a tile-compressed image: not read yet)" ...).
    fn hdu_labels(&self) -> Vec<String> {
        self.f.labels.clone()
    }

    /// The image HDUs: [{"hdu", "name", "dims" (NAXIS1..), "dtype", "bitpix", "unsigned"
    /// (the BZERO convention read), "cards" [(keyword, value text)]}].
    fn images<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for h in &self.f.images {
            let d = PyDict::new(py);
            d.set_item("hdu", h.number)?;
            d.set_item("name", &h.name)?;
            d.set_item("dims", h.dims.clone())?;
            d.set_item("dtype", h.dtype)?;
            d.set_item("bitpix", h.bitpix)?;
            d.set_item("unsigned", h.flip_sign)?;
            d.set_item("cards", h.cards.clone())?;
            out.append(d)?;
        }
        Ok(out)
    }

    /// Planes `p0..p1` (over NAXIS3 and NAXIS4) of image `k` into `out` (a writable
    /// C-contiguous buffer of exactly their bytes).
    fn read(&self, py: Python<'_>, k: usize, p0: u64, p1: u64, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("FitsModel.read: out must be a writable, C-contiguous buffer"));
        }
        let h = self.f.images.get(k).ok_or_else(|| PyValueError::new_err(format!("no image {k}")))?;
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let path = &self.f.path;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            h.read(path, p0, p1, out)
        }).map_err(to_py_err)
    }
}

/// Whether `head` starts a FITS file.
#[pyfunction]
fn fits_is(head: &[u8]) -> bool {
    fits::is_fits(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FitsModel>()?;
    m.add_function(wrap_pyfunction!(fits_is, m)?)?;
    Ok(())
}
