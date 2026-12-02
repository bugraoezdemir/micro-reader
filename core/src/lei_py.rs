//! Leica LCS LEI (crate micro-reader-formats, module lei) for Python: `lei_index`, the series,
//! their dimensions and TIFF files read in Rust (new format: Rust only); the pixels are read
//! from the TIFFs by the file-set layer.

use micro_reader_formats::lei;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

/// {"version", "series": [{"name", "width", "height", "bits", "bytes_per_pixel", "dims"
/// [(name, size, stride, length, origin)], "files", "luts", "planes" [(t, c, z)] or None,
/// "why" (when planes is None), "pixel_sizes" (x, y, z µm or None)}]}.
#[pyfunction]
fn lei_index<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let l = py.detach(|| lei::open(&p)).map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("version", l.version)?;
    let series = PyList::empty(py);
    for s in &l.series {
        let e = PyDict::new(py);
        e.set_item("name", &s.name)?;
        e.set_item("width", s.width)?;
        e.set_item("height", s.height)?;
        e.set_item("bits", s.bits)?;
        e.set_item("bytes_per_pixel", s.bytes_per_pixel)?;
        e.set_item("dims", s.dims.iter().map(|x| (x.name(), x.size, x.stride, x.length.clone(), x.origin.clone())).collect::<Vec<_>>())?;
        e.set_item("files", s.files.iter().map(|f| f.to_string_lossy().into_owned()).collect::<Vec<_>>())?;
        e.set_item("luts", s.luts.clone())?;
        match s.planes() {
            Ok(planes) => {
                e.set_item("planes", planes)?;
                e.set_item("why", py.None())?;
            }
            Err(why) => {
                e.set_item("planes", py.None())?;
                e.set_item("why", why)?;
            }
        }
        e.set_item("pixel_sizes", s.pixel_sizes().to_vec())?;
        series.append(e)?;
    }
    d.set_item("series", series)?;
    Ok(d)
}

/// Whether `head` starts a LEI file (`IIII` and the id 0x016033F0).
#[pyfunction]
fn lei_is(head: &[u8]) -> bool {
    lei::is_lei(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(lei_index, m)?)?;
    m.add_function(wrap_pyfunction!(lei_is, m)?)?;
    Ok(())
}
