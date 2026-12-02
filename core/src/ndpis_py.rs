//! Hamamatsu NDPIS sets (crate micro-reader-formats, module ndpis) for Python (Workplan
//! RP6, decision MR-17): `ndpis_set`, the members and their channels made in Rust.

use micro_reader_formats::ndpis;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

/// The set at `path`: {"members": [None | {"path", "name", "wavelength", "band"}],
/// "warnings": [(kind, text)]} (kinds "composite", "missing").
#[pyfunction]
fn ndpis_set<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let set = py.detach(|| ndpis::open(&p)).map_err(to_py_err)?;
    let members = PyList::empty(py);
    for m in &set.members {
        match m {
            None => members.append(py.None())?,
            Some(m) => {
                let d = PyDict::new(py);
                d.set_item("path", m.path.to_string_lossy().into_owned())?;
                d.set_item("name", m.name.as_deref())?;
                d.set_item("wavelength", m.wavelength)?;
                d.set_item("band", m.band)?;
                members.append(d)?;
            }
        }
    }
    let d = PyDict::new(py);
    d.set_item("members", members)?;
    d.set_item("warnings", set.warnings.clone())?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ndpis_set, m)?)?;
    Ok(())
}
