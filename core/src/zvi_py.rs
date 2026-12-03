//! Zeiss ZVI (crate micro-reader-formats, module zvi) for Python: `ZviModel`, the items' tags
//! and the planes read in Rust (new format: Rust only).

use micro_reader_formats::zvi::{self, Zvi};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

#[pyclass(frozen, name = "ZviModel")]
struct ZviModel {
    z: Zvi,
}

#[pymethods]
impl ZviModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let z = py.detach(|| zvi::open(&p)).map_err(to_py_err)?;
        Ok(ZviModel { z })
    }

    /// {"shape" (t, c, z, y, x), "dtype", "samples" (1 grey, 3 colour as R, G, B), "channel_numbers", "valid_bits", "pixel_format", "pixel_sizes" (x, y, z
    /// in µm or None), "acquired" (OLE date or None), "channels" [{"name", "color",
    /// "excitation", "emission", "exposure_ms"}], "images" [{"tile", "column", "row", "stage",
    /// "planes"}]}.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let z = &self.z;
        let d = PyDict::new(py);
        d.set_item("shape", (z.sizes[0], z.sizes[1], z.sizes[2], z.height, z.width))?;
        d.set_item("dtype", z.dtype)?;
        d.set_item("samples", z.samples)?;
        d.set_item("channel_numbers", z.channel_numbers.clone())?;
        d.set_item("valid_bits", z.valid_bits)?;
        d.set_item("pixel_format", z.pixel_format)?;
        d.set_item("pixel_sizes", z.pixel_sizes.to_vec())?;
        d.set_item("acquired", z.acquired)?;
        let channels = PyList::empty(py);
        for c in &z.channels {
            let e = PyDict::new(py);
            e.set_item("name", c.name.clone())?;
            e.set_item("color", c.color.clone())?;
            e.set_item("excitation", c.excitation)?;
            e.set_item("emission", c.emission)?;
            e.set_item("exposure_ms", c.exposure_ms)?;
            channels.append(e)?;
        }
        d.set_item("channels", channels)?;
        let images = PyList::empty(py);
        for im in &z.images {
            let e = PyDict::new(py);
            e.set_item("tile", im.tile)?;
            e.set_item("column", im.column)?;
            e.set_item("row", im.row)?;
            e.set_item("stage", im.stage)?;
            e.set_item("planes", im.planes.len())?;
            images.append(e)?;
        }
        d.set_item("images", images)?;
        Ok(d)
    }

    /// Planes t0..t1, c0..c1, z0..z1 of image `k` (whole planes; t slowest) into `out` (a
    /// writable C-contiguous buffer of exactly their bytes).
    #[allow(clippy::too_many_arguments)]
    fn read(&self, py: Python<'_>, k: usize, t0: u64, t1: u64, c0: u64, c1: u64, z0: u64, z1: u64,
            out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("ZviModel.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let z = &self.z;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            z.read(k, (t0, t1), (c0, c1), (z0, z1), out)
        }).map_err(to_py_err)
    }
}

/// Whether `head` starts a Compound File Binary container (with the suffix: a ZVI file).
#[pyfunction]
fn zvi_is(head: &[u8]) -> bool {
    zvi::is_zvi(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ZviModel>()?;
    m.add_function(wrap_pyfunction!(zvi_is, m)?)?;
    Ok(())
}
