//! micro-reader's image model (crate micro-reader-formats, module model) for
//! Python: `Model`, what a format module opened (Workplan WP20, MR19).
//!
//! A backend written over a Rust format module reads the images, levels and
//! metadata from `Model.images()`, and gets each read's plan from `Model.plan`:
//! rows for the read engine, planned in Rust. Python only maps a row's file and
//! codec numbers and adds the output's address.

use micro_reader_formats::model::{self, FileModel, Naming, Quantity, Region, Value};
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use pyo3::IntoPyObjectExt;

#[pyclass(frozen, module = "micro_reader_core", name = "Model")]
pub struct PyModel {
    pub inner: FileModel,
}

pub(crate) fn value<'py>(py: Python<'py>, v: &Value) -> PyResult<Bound<'py, PyAny>> {
    match v {
        Value::Text(s) => s.into_bound_py_any(py),
        Value::Int(i) => i.into_bound_py_any(py),
        Value::Float(f) => f.into_bound_py_any(py),
        Value::Bool(b) => b.into_bound_py_any(py),
        Value::List(items) => {
            let out = PyList::empty(py);
            for item in items {
                out.append(value(py, item)?)?;
            }
            Ok(out.into_any())
        }
    }
}

pub(crate) fn pairs<'py>(py: Python<'py>, items: &[(String, Value)]) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in items {
        d.set_item(k, value(py, v)?)?;
    }
    Ok(d)
}

pub(crate) fn quantity<'py>(py: Python<'py>, q: &Quantity) -> PyResult<Bound<'py, PyAny>> {
    (q.value, q.unit).into_bound_py_any(py)
}

pub(crate) fn by_axis<'py>(py: Python<'py>, items: &[(char, Quantity)]) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (a, q) in items {
        d.set_item(a.to_string(), quantity(py, q)?)?;
    }
    Ok(d)
}

impl PyModel {
    fn image<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Bound<'py, PyDict>> {
        let im = &self.inner.images[k];
        let d = PyDict::new(py);
        match &im.naming {
            Naming::MainScan => d.set_item("main_scan", true)?,
            Naming::Own(name) => d.set_item("own_name", name)?,
        }
        d.set_item("role", im.role)?;
        let index = PyDict::new(py);
        for (name, v) in &im.index {
            index.set_item(name, v)?;
        }
        d.set_item("index", index)?;
        d.set_item("axes", im.axes)?;
        d.set_item("dtype", im.dtype.name())?;
        let levels = PyList::empty(py);
        for l in &im.levels {
            let ld = PyDict::new(py);
            ld.set_item("shape", l.shape.clone())?;
            ld.set_item("tile", l.tile())?;
            ld.set_item("extra", pairs(py, &l.extra)?)?;
            let codecs = PyList::empty(py);
            for c in &l.codecs {
                let cd = PyDict::new(py);
                cd.set_item("kind", c.kind)?;
                cd.set_item("itemsize", c.itemsize)?;
                cd.set_item("samples", c.samples)?;
                cd.set_item("colour", c.colour)?;
                cd.set_item("big_endian", c.big_endian)?;
                cd.set_item("bgr", c.bgr)?;
                cd.set_item("gap", c.gap)?;
                codecs.append(cd)?;
            }
            ld.set_item("codecs", codecs)?;
            levels.append(ld)?;
        }
        d.set_item("levels", levels)?;
        let md = &im.metadata;
        let m = PyDict::new(py);
        m.set_item("pixel_sizes", by_axis(py, &md.pixel_sizes)?)?;
        m.set_item("position", by_axis(py, &md.position)?)?;
        m.set_item("coordinate_system", md.coordinate_system)?;
        m.set_item("stage_position", by_axis(py, &md.stage_position)?)?;
        m.set_item("extra", pairs(py, &md.extra)?)?;
        let channels = PyList::empty(py);
        for c in &md.channels {
            let cd = PyDict::new(py);
            cd.set_item("name", c.name.clone())?;
            cd.set_item("color", c.color.clone())?;
            cd.set_item("emission", c.emission.map(|q| (q.value, q.unit)))?;
            cd.set_item("excitation", c.excitation.map(|q| (q.value, q.unit)))?;
            cd.set_item("extra", pairs(py, &c.extra)?)?;
            channels.append(cd)?;
        }
        m.set_item("channels", channels)?;
        d.set_item("metadata", m)?;
        let edges = PyList::empty(py);
        for e in &im.edges {
            let ed = PyDict::new(py);
            ed.set_item("system", e.system)?;
            ed.set_item("matrix", e.matrix.iter().map(|r| r.to_vec()).collect::<Vec<_>>())?;
            edges.append(ed)?;
        }
        d.set_item("edges", edges)?;
        Ok(d)
    }
}

#[pymethods]
impl PyModel {
    /// The file or folder the model describes (`File.path`).
    #[getter]
    fn path(&self) -> String {
        self.inner.path.display().to_string()
    }

    #[getter]
    fn format(&self) -> &'static str {
        self.inner.format
    }

    /// Every file the images read from; plan rows number them.
    #[getter]
    fn files(&self) -> Vec<String> {
        self.inner.files.iter().map(|p| p.display().to_string()).collect()
    }

    /// The shared coordinate systems' names; metadata and edges number them.
    #[getter]
    fn systems(&self) -> Vec<String> {
        self.inner.systems.clone()
    }

    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.inner.warnings.clone()
    }

    #[getter]
    fn notes(&self) -> Vec<String> {
        self.inner.notes.clone()
    }

    /// The images as plain dicts: naming, role, index, axes, dtype, levels (shape,
    /// tile, codecs, extra), metadata and edges.
    fn images<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for k in 0..self.inner.images.len() {
            out.append(self.image(py, k)?)?;
        }
        Ok(out)
    }

    /// The read plan of a region of level `level` of image `image`: (rows as int64
    /// bytes, rows, whether a tile it touches is not stored). `region`: (start, stop)
    /// along c, z, y, x and samples; `strides`: the output's byte strides along
    /// the same five. In a row FILE indexes `files`, CODEC the level's codecs, DST
    /// is a byte offset into the output.
    fn plan<'py>(&self, py: Python<'py>, image: usize, level: usize, region: [(usize, usize); 5],
                 strides: [i64; 5]) -> PyResult<(Bound<'py, PyBytes>, usize, bool)> {
        let im = self.inner.images.get(image).ok_or_else(|| PyIndexError::new_err("no such image"))?;
        let lv = im.levels.get(level).ok_or_else(|| PyIndexError::new_err("no such level"))?;
        let r = Region { c: region[0], z: region[1], y: region[2], x: region[3], s: region[4] };
        let (rows, missing) = py.detach(|| model::plan(lv, r, strides));
        let mut bytes = Vec::with_capacity(rows.len() * model::PLAN_COLUMNS * 8);
        for row in &rows {
            for v in row {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
        Ok((PyBytes::new(py, &bytes), rows.len(), missing))
    }

    fn __repr__(&self) -> String {
        format!("Model({:?}, format={:?}, images={})", self.inner.path.display().to_string(),
                self.inner.format, self.inner.images.len())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyModel>()?;
    m.add("PLAN_COLUMNS", model::PLAN_COLUMNS)?;
    Ok(())
}
