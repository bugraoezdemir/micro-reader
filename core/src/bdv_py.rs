//! BigDataViewer XML (crate micro-reader-formats, module bdv) for Python (Workplan RP6,
//! decision MR-17): `bdv_xml`, the SpimData XML read in Rust; each part comes as
//! ("ok", value) or ("error", "unsupported" | "corrupt", message), for the Python
//! wrapper to raise when that part is asked for, as the Python reader does.

use micro_reader_formats::bdv;
use micro_reader_formats::error::{Error, ErrorKind};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use pyo3::IntoPyObjectExt;

use crate::errors::to_py_err;

fn part<'py, T, F>(py: Python<'py>, r: &Result<T, Error>, ok: F) -> PyResult<Bound<'py, PyTuple>>
where
    F: FnOnce(&T) -> PyResult<Bound<'py, PyAny>>,
{
    match r {
        Ok(v) => PyTuple::new(py, ["ok".into_bound_py_any(py)?, ok(v)?]),
        Err(e) => {
            let kind = if e.kind == ErrorKind::Unsupported { "unsupported" } else { "corrupt" };
            PyTuple::new(py, ["error".into_bound_py_any(py)?, kind.into_bound_py_any(py)?, e.message.clone().into_bound_py_any(py)?])
        }
    }
}

/// The SpimData XML at `path`: {"format", "base", "pixel_files" part [paths],
/// "missing_files" [refs], "setups" part [{"id", "name", "size", "unit", "voxel",
/// "attributes" [(tag, value)]}], "attribute_names" [(name, [(id, name)])],
/// "timepoints" part [ids], "missing" part [(timepoint, setup)], "registrations" part
/// {(timepoint, setup): [(name, 12 values)] or None}}.
#[pyfunction]
fn bdv_xml<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let x = py.detach(|| bdv::open(&p)).map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("format", &x.format)?;
    d.set_item("base", x.base.to_string_lossy().into_owned())?;
    d.set_item("pixel_files", part(py, &x.pixel_files, |v| {
        PyList::new(py, v.iter().map(|f| f.to_string_lossy().into_owned())).map(Bound::into_any)
    })?)?;
    d.set_item("missing_files", x.missing_files.clone())?;
    d.set_item("setups", part(py, &x.setups, |v| {
        let l = PyList::empty(py);
        for s in v {
            let e = PyDict::new(py);
            e.set_item("id", s.id)?;
            e.set_item("name", s.name.as_deref())?;
            e.set_item("size", s.size)?;
            e.set_item("unit", s.unit.as_deref())?;
            e.set_item("voxel", s.voxel.clone())?;
            e.set_item("attributes", s.attributes.clone())?;
            l.append(e)?;
        }
        Ok(l.into_any())
    })?)?;
    d.set_item("attribute_names", x.attribute_names.clone())?;
    d.set_item("timepoints", part(py, &x.timepoints, |v| v.clone().into_bound_py_any(py))?)?;
    d.set_item("missing", part(py, &x.missing, |v| v.clone().into_bound_py_any(py))?)?;
    d.set_item("registrations", part(py, &x.registrations, |v| {
        let m = PyDict::new(py);
        for (key, listed) in v {
            match listed {
                None => m.set_item(*key, py.None())?,
                Some(l) => m.set_item(*key, l.iter().map(|(n, a)| (n.clone(), a.to_vec())).collect::<Vec<_>>())?,
            }
        }
        Ok(m.into_any())
    })?)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bdv_xml, m)?)?;
    Ok(())
}
