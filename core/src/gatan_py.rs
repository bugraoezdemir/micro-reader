//! Gatan Digital Micrograph DM3 / DM4 (crate micro-reader-formats, module gatan) for
//! Python: `GatanModel`, the images of `ImageList` with their calibrations, the tag tree,
//! and read plans for the engine's raw codec, made in Rust.

use micro_reader_formats::error::{Error, ErrorKind};
use micro_reader_formats::gatan::{self, Dm, Node, Value};
use micro_reader_formats::model::PLAN_COLUMNS;
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

fn to_py_err(e: Error) -> PyErr {
    match e.kind {
        ErrorKind::Io => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(format!("{}: {}", e.kind.word(), e)),
    }
}

/// The tag tree flattened: {"A/B/C": value} for numbers and strings (arrays left out).
fn flatten(node: &Node, prefix: &str, out: &mut Vec<(String, Value)>) {
    if let Node::Group(items) = node {
        for (k, (name, n)) in items.iter().enumerate() {
            let name = if name.is_empty() { format!("[{k}]") } else { name.clone() };
            let path = if prefix.is_empty() { name } else { format!("{prefix}/{name}") };
            match n {
                Node::Group(_) => flatten(n, &path, out),
                Node::Data(v @ (Value::Int(_) | Value::Float(_) | Value::Text(_) | Value::List(_))) => out.push((path, v.clone())),
                Node::Data(Value::Array { .. }) => {}
            }
        }
    }
}

fn value_py<'py>(py: Python<'py>, v: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match v {
        Value::Int(i) => i.into_pyobject(py)?.into_any(),
        Value::Float(f) => f.into_pyobject(py)?.into_any(),
        Value::Text(s) => s.into_pyobject(py)?.into_any(),
        Value::List(items) => {
            let l = PyList::empty(py);
            for item in items {
                l.append(value_py(py, item)?)?;
            }
            l.into_any()
        }
        Value::Array { .. } => py.None().into_bound(py),
    })
}

#[pyclass(frozen, name = "GatanModel")]
struct GatanModel {
    d: Dm,
}

#[pymethods]
impl GatanModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let d = py.detach(|| gatan::open(&p)).map_err(to_py_err)?;
        Ok(GatanModel { d })
    }

    #[getter]
    fn version(&self) -> u32 {
        self.d.version
    }

    /// The images: entry, name, data_type, dtype (None: not read), dims (fastest first),
    /// calibration [(scale, origin, units)], thumbnail.
    fn images<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for im in &self.d.images {
            let d = PyDict::new(py);
            d.set_item("entry", im.entry)?;
            d.set_item("name", &im.name)?;
            d.set_item("data_type", im.data_type)?;
            d.set_item("dtype", im.dtype)?;
            d.set_item("dims", im.dims.clone())?;
            d.set_item("calibration", im.calibration.clone())?;
            d.set_item("thumbnail", im.thumbnail)?;
            out.append(d)?;
        }
        Ok(out)
    }

    /// The tag tree's numbers and strings: [(path, value)], unnamed entries as [k].
    fn tags<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let mut flat = Vec::new();
        flatten(&self.d.root, "", &mut flat);
        let out = PyList::empty(py);
        for (k, v) in flat {
            out.append((k, value_py(py, &v)?))?;
        }
        Ok(out)
    }

    /// The read plan of image `k`: planes [(plane index, dst byte offset)], rows `y`,
    /// columns `x`, output byte strides along y and x: (rows as int64 bytes, rows). CODEC
    /// 0 is raw of the image's item size, in the file's byte order (`little`).
    fn plan<'py>(&self, py: Python<'py>, k: usize, planes: Vec<(u64, i64)>, y: (i64, i64), x: (i64, i64),
                 strides: [i64; 2]) -> PyResult<(Bound<'py, PyBytes>, usize)> {
        let rows = gatan::plan(&self.d, k, &planes, y, x, strides);
        let mut bytes = Vec::with_capacity(rows.len() * PLAN_COLUMNS * 8);
        for row in &rows {
            for v in row {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
        Ok((PyBytes::new(py, &bytes), rows.len()))
    }

    #[getter]
    fn little(&self) -> bool {
        self.d.little
    }
}

/// Whether the bytes start a DM3 / DM4 file.
#[pyfunction]
fn gatan_is(head: &[u8]) -> bool {
    gatan::is_dm(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GatanModel>()?;
    m.add_function(wrap_pyfunction!(gatan_is, m)?)?;
    Ok(())
}
