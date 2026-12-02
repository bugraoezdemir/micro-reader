//! CellH5 (crate micro-reader-formats, module cellh5) for Python: `CellH5Model`, the
//! positions' images and read plans for the engine's "hdf5" codec, made in Rust.

use micro_reader_formats::cellh5::{self, CellH5};
use micro_reader_formats::error::{Error, ErrorKind};
use micro_reader_formats::model::PLAN_COLUMNS;
use pyo3::exceptions::{PyIndexError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

fn to_py_err(e: Error) -> PyErr {
    match e.kind {
        ErrorKind::Io => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(format!("{}: {}", e.kind.word(), e)),
    }
}

#[pyclass(frozen, name = "CellH5Model")]
struct CellH5Model {
    f: CellH5,
}

#[pymethods]
impl CellH5Model {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let f = py.detach(|| cellh5::open(&p)).map_err(to_py_err)?;
        Ok(CellH5Model { f })
    }

    /// Per position: name, plate, well, position, shape (c, t, z, y, x), dtype, itemsize,
    /// big_endian, chunk, filters [(id, parameters)], time_step (s) or None.
    fn images<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for im in &self.f.images {
            let d = PyDict::new(py);
            d.set_item("name", &im.name)?;
            d.set_item("plate", &im.plate)?;
            d.set_item("well", &im.well)?;
            d.set_item("position", &im.position)?;
            d.set_item("shape", im.shape.clone())?;
            d.set_item("dtype", im.dtype)?;
            d.set_item("itemsize", im.itemsize)?;
            d.set_item("big_endian", im.big_endian)?;
            d.set_item("chunk", im.chunk.clone())?;
            d.set_item("filters", im.filters.clone())?;
            d.set_item("time_step", im.time_step)?;
            out.append(d)?;
        }
        Ok(out)
    }

    /// The channels: [(name or None, '#RRGGBB' or None)].
    #[getter]
    fn channels(&self) -> Vec<(Option<String>, Option<String>)> {
        self.f.channels.iter().map(|c| (c.name.clone(), c.color.clone())).collect()
    }

    /// The voxel size (x, y, z) in µm, each None when the file says 0.
    #[getter]
    fn voxel(&self) -> [Option<f64>; 3] {
        self.f.voxel
    }

    /// The read plan of `region` ((start, stop) along c, t, z, y, x) of image `k`:
    /// (rows as int64 bytes, rows, the filter masks CODEC numbers). `strides`: the
    /// output's byte strides along c, t, z, y, x. FILE is 0 (the file), DST a byte
    /// offset into the output; chunks never written are left out.
    fn plan<'py>(&self, py: Python<'py>, k: usize, region: [(u64, u64); 5], strides: [i64; 5])
                 -> PyResult<(Bound<'py, PyBytes>, usize, Vec<u32>)> {
        if k >= self.f.images.len() {
            return Err(PyIndexError::new_err("no such image"));
        }
        let mut masks = Vec::new();
        let f = &self.f;
        let rows = py.detach(|| cellh5::plan(f, k, region, strides, &mut masks));
        let mut bytes = Vec::with_capacity(rows.len() * PLAN_COLUMNS * 8);
        for row in &rows {
            for v in row {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
        Ok((PyBytes::new(py, &bytes), rows.len(), masks))
    }
}

/// Whether the HDF5 file at `path` is CellH5.
#[pyfunction]
fn cellh5_is(path: &str) -> bool {
    cellh5::is_cellh5(std::path::Path::new(path))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CellH5Model>()?;
    m.add_function(wrap_pyfunction!(cellh5_is, m)?)?;
    Ok(())
}
