//! OME companion files (crate micro-reader-formats, module companion; Workplan RP5,
//! decision MR-17) for Python: `CompanionModel`, the parsed companion -- its series with
//! their planes' member files and IFDs, the members' UUIDs and pages, the plates.

use micro_reader_formats::companion::{self, Core};
use micro_reader_formats::error::{Error, ErrorKind};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

fn to_py_err(e: Error) -> PyErr {
    match e.kind {
        ErrorKind::Io => PyOSError::new_err(e.to_string()),
        ErrorKind::Unsupported => PyValueError::new_err(format!("unsupported: {e}")),
        _ => PyValueError::new_err(e.to_string()),
    }
}

/// A member's page: (series, (t, c, z), IFD).
type Page = (usize, (i64, i64, i64), i64);

#[pyclass(frozen, name = "CompanionModel")]
struct CompanionModel {
    c: Core,
}

#[pymethods]
impl CompanionModel {
    #[new]
    #[pyo3(signature = (path, own_planes=false))]
    fn new(py: Python<'_>, path: &str, own_planes: bool) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let c = py.detach(|| companion::open(&p, own_planes)).map_err(to_py_err)?;
        Ok(CompanionModel { c })
    }

    #[getter]
    fn uuid(&self) -> Option<String> {
        self.c.uuid.clone()
    }

    #[getter]
    fn folder(&self) -> String {
        self.c.folder.to_string_lossy().into_owned()
    }

    /// The OME-XML as decoded (declaration dropped).
    #[getter]
    fn xml(&self) -> &str {
        &self.c.xml
    }

    /// (declared encoding, where it fails, encoding used) when the bytes are not in the
    /// declared one, else None.
    #[getter]
    fn fallback(&self) -> Option<(String, String, String)> {
        self.c.fallback.clone()
    }

    /// The member files (resolved paths), in first-listed order.
    #[getter]
    fn members(&self) -> Vec<String> {
        self.c.members.iter().map(|p| p.to_string_lossy().into_owned()).collect()
    }

    /// Per member the UUID the companion lists for it (None: not given).
    #[getter]
    fn member_uuid(&self) -> Vec<Option<String>> {
        self.c.member_uuid.clone()
    }

    /// Per member [(series, (t, c, z), IFD)].
    #[getter]
    fn member_pages(&self) -> Vec<Vec<Page>> {
        self.c.member_pages.clone()
    }

    /// (as written, as resolved) of absolute member paths that did not exist.
    #[getter]
    fn moved(&self) -> Vec<(String, String)> {
        self.c.moved.iter().map(|(a, b)| (a.clone(), b.to_string_lossy().into_owned())).collect()
    }

    /// The series: {"number", "id", "name", "name_attr", "sizes" {t, c, z, y, x},
    /// "samples", "order", "dtype", "planes" {(t, c, z): (member index, IFD)} in TiffData
    /// order, "plane_attrs" [{attribute: value}]}.
    fn series<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for s in &self.c.series {
            let d = PyDict::new(py);
            d.set_item("number", s.number)?;
            d.set_item("id", &s.id)?;
            d.set_item("name", &s.name)?;
            d.set_item("name_attr", &s.name_attr)?;
            let sizes = PyDict::new(py);
            for (a, v) in ["t", "c", "z", "y", "x"].iter().zip(s.sizes) {
                sizes.set_item(a, v)?;
            }
            d.set_item("sizes", sizes)?;
            d.set_item("samples", s.samples)?;
            d.set_item("order", &s.order)?;
            d.set_item("dtype", s.dtype)?;
            let planes = PyDict::new(py);
            for (k, v) in &s.planes {
                planes.set_item(*k, *v)?;
            }
            d.set_item("planes", planes)?;
            let attrs = PyList::empty(py);
            for a in &s.plane_attrs {
                let e = PyDict::new(py);
                for (k, v) in a {
                    e.set_item(*k, v)?;
                }
                attrs.append(e)?;
            }
            d.set_item("plane_attrs", attrs)?;
            out.append(d)?;
        }
        Ok(out)
    }

    /// `Core.plates()`: [{"name", "rows", "columns", "wells" {(row, column)},
    /// "acquisitions" [names], "places" {series: (row, column, acquisition, field)}}];
    /// ValueError with the reader's text when the plates are not readable.
    fn plates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let plates = self.c.plates.as_ref().map_err(|e| PyValueError::new_err(e.clone()))?;
        let out = PyList::empty(py);
        for p in plates {
            let d = PyDict::new(py);
            d.set_item("name", &p.name)?;
            d.set_item("rows", p.rows)?;
            d.set_item("columns", p.columns)?;
            d.set_item("wells", pyo3::types::PySet::new(py, &p.wells)?)?;
            d.set_item("acquisitions", p.acquisitions.clone())?;
            let places = PyDict::new(py);
            for (n, at) in &p.places {
                places.set_item(*n, *at)?;
            }
            d.set_item("places", places)?;
            out.append(d)?;
        }
        Ok(out)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CompanionModel>()?;
    Ok(())
}
