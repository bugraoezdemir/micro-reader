//! Micro-Manager image-per-file acquisitions (crate micro-reader-formats, module
//! micromanager) for Python (Workplan RP6 and MR56): `MicromanagerFiles`, the
//! metadata.txt files, the positions, their planes, the sizes, the fields kept, the
//! images, their metadata and the planes' plane set, all made in Rust; the Summary is
//! handed over as `json.loads` gives it.

use micro_reader_formats::micromanager;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3::IntoPyObjectExt;
use micro_reader_formats::micromanager::serde_json::{self, Value};

use crate::errors::to_py_err;

/// A JSON value as Python's `json.loads` gives it.
fn py_value<'py>(py: Python<'py>, v: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match v {
        Value::Null => py.None().into_bound(py),
        Value::Bool(b) => b.into_bound_py_any(py)?,
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.into_bound_py_any(py)?
            } else if let Some(u) = n.as_u64() {
                u.into_bound_py_any(py)?
            } else {
                n.as_f64().unwrap_or(f64::NAN).into_bound_py_any(py)?
            }
        }
        Value::String(s) => s.into_bound_py_any(py)?,
        Value::Array(a) => {
            let l = PyList::empty(py);
            for x in a {
                l.append(py_value(py, x)?)?;
            }
            l.into_any()
        }
        Value::Object(o) => py_map(py, o)?.into_any(),
    })
}

fn py_map<'py>(py: Python<'py>, o: &serde_json::Map<String, Value>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, x) in o {
        d.set_item(k, py_value(py, x)?)?;
    }
    Ok(d)
}

/// An acquisition opened as images (`micromanager::model::MmFiles`).
#[pyclass(frozen, name = "MicromanagerFiles")]
struct PyMmFiles(std::sync::Arc<micromanager::model::MmFiles>);

#[pymethods]
impl PyMmFiles {
    /// The acquisition of the position file `path`; `turbo`: the codecs link libjpeg-turbo.
    #[new]
    fn new(py: Python<'_>, path: &str, turbo: bool) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let f = py.detach(|| micromanager::model::MmFiles::open(&p, turbo)).map_err(to_py_err)?;
        Ok(PyMmFiles(std::sync::Arc::new(f)))
    }

    /// {"summary", "positions" [(label, its metadata.txt or None)], "sizes" (t, c, z),
    /// "warnings" [(kind, text)], "dtype", "read_unit" (y, x) or None, "shape_yx",
    /// "side_files"}.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let f = &self.0;
        let a = &f.acquisition;
        let d = PyDict::new(py);
        d.set_item("summary", py_map(py, &a.summary)?)?;
        let positions = PyList::empty(py);
        for (label, md) in &a.positions {
            positions.append((label, md.as_ref().map(|m| m.to_string_lossy().into_owned())))?;
        }
        d.set_item("positions", positions)?;
        d.set_item("sizes", a.sizes)?;
        d.set_item("warnings", a.warnings.clone())?;
        d.set_item("dtype", &f.dtype)?;
        d.set_item("read_unit", f.unit)?;
        d.set_item("shape_yx", f.shape_yx)?;
        d.set_item("side_files", f.side_files.iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>())?;
        Ok(d)
    }

    /// Every image: [{"name", "series", "label", "own_name", "planes" {(t, c, z): (plane
    /// file, 0)}}].
    fn images<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for im in &self.0.images {
            let d = PyDict::new(py);
            d.set_item("name", &im.name)?;
            d.set_item("series", im.series)?;
            d.set_item("label", &im.label)?;
            d.set_item("own_name", im.own_name.clone())?;
            let planes = PyDict::new(py);
            for (key, p) in &im.planes {
                planes.set_item(*key, (p.to_string_lossy().into_owned(), 0))?;
            }
            d.set_item("planes", planes)?;
            out.append(d)?;
        }
        Ok(out)
    }

    /// Image `k`'s metadata: {"pixel_sizes" [(axis, value, unit)], "stage_position" [...],
    /// "channels" [(name or None, colour or None)], "warnings" [(kind, text)]}.
    fn metadata<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Bound<'py, PyDict>> {
        let f = self.0.clone();
        let m = py.detach(move || f.metadata(k)).map_err(to_py_err)?;
        let d = PyDict::new(py);
        let q = |v: &[(char, micro_reader_formats::model::Quantity)]| -> Vec<(String, f64, &'static str)> {
            v.iter().map(|(a, q)| (a.to_string(), q.value, q.unit)).collect()
        };
        d.set_item("pixel_sizes", q(&m.pixel_sizes))?;
        d.set_item("stage_position", q(&m.stage_position))?;
        d.set_item("channels", m.channels)?;
        d.set_item("warnings", m.warnings)?;
        Ok(d)
    }

    /// The planes' plane set (`micro_reader_core.PlaneSet`), shared.
    fn plane_set(&self) -> crate::tiff_py::PyPlaneSet {
        crate::tiff_py::PyPlaneSet(self.0.plane_set.clone())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMmFiles>()?;
    Ok(())
}
