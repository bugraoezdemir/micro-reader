//! Hamamatsu VMS (crate micro-reader-formats, module vms) for Python: `VmsModel`, the
//! scan (the JPEG grid, then the map) and the macro image, with read plans for the
//! engine made in Rust.

use micro_reader_formats::error::{Error, ErrorKind};
use micro_reader_formats::model::PLAN_COLUMNS;
use micro_reader_formats::vms::{self, Vms};
use pyo3::exceptions::{PyIndexError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

fn to_py_err(e: Error) -> PyErr {
    match e.kind {
        ErrorKind::Io => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(format!("{}: {}", e.kind.word(), e)),
    }
}

#[pyclass(frozen, name = "VmsModel")]
struct VmsModel {
    v: Vms,
}

impl VmsModel {
    fn map_file(&self) -> usize {
        self.v.jpegs.len()
    }

    fn macro_file(&self) -> usize {
        self.v.jpegs.len() + self.v.map.is_some() as usize
    }
}

#[pymethods]
impl VmsModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let v = py.detach(|| vms::open(&p)).map_err(to_py_err)?;
        Ok(VmsModel { v })
    }

    /// Every file plan rows number: the grid's JPEGs, then the map and the macro image.
    #[getter]
    fn files(&self) -> Vec<String> {
        let mut out: Vec<String> = self.v.jpegs.iter().map(|j| j.path.display().to_string()).collect();
        out.extend(self.v.map.iter().map(|j| j.path.display().to_string()));
        out.extend(self.v.macro_image.iter().map(|j| j.path.display().to_string()));
        out
    }

    /// Per file its JPEG header patched to one tile (the engine's tables, TABLE numbers them).
    fn tables<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyBytes>> {
        let mut out: Vec<Bound<'py, PyBytes>> = self.v.jpegs.iter().map(|j| PyBytes::new(py, &j.header)).collect();
        out.extend(self.v.map.iter().map(|j| PyBytes::new(py, &j.header)));
        out.extend(self.v.macro_image.iter().map(|j| PyBytes::new(py, &j.header)));
        out
    }

    /// The images: name, levels [(rows, columns, tile rows, tile columns)], µm per pixel
    /// (x, y), objective, and the VMS keys.
    fn images<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        let scan = PyDict::new(py);
        scan.set_item("name", "scan")?;
        let j0 = &self.v.jpegs[0];
        let mut levels = vec![(self.v.height, self.v.width, j0.tile_h, j0.tile_w)];
        if let Some(m) = &self.v.map {
            levels.push((m.height, m.width, m.tile_h.min(1024), m.tile_w.min(1024)));
        }
        scan.set_item("levels", levels)?;
        scan.set_item("mpp", self.v.mpp)?;
        scan.set_item("objective", self.v.objective)?;
        scan.set_item("keys", self.v.keys.clone())?;
        out.append(scan)?;
        if let Some(m) = &self.v.macro_image {
            let d = PyDict::new(py);
            d.set_item("name", "macro")?;
            d.set_item("levels", vec![(m.height, m.width, m.height, m.width)])?;
            d.set_item("mpp", (None::<f64>, None::<f64>))?;
            d.set_item("objective", None::<f64>)?;
            d.set_item("keys", Vec::<(String, String)>::new())?;
            out.append(d)?;
        }
        Ok(out)
    }

    /// The read plan of rows `y`, columns `x`, samples `s` of level `level` of image
    /// `image` (0: the scan, 1: the macro): (rows as int64 bytes, rows). `strides`: the
    /// output's byte strides along y, x and samples. CODEC 0 is JPEG with the TABLE's
    /// header, 1 plain JPEG; FILE indexes `files`; DST is a byte offset into the output.
    #[allow(clippy::too_many_arguments)]
    fn plan<'py>(&self, py: Python<'py>, image: usize, level: usize, y: (u64, u64), x: (u64, u64),
                 s: (u64, u64), strides: [i64; 3]) -> PyResult<(Bound<'py, PyBytes>, usize)> {
        let v = &self.v;
        let rows = match (image, level) {
            (0, 0) => py.detach(|| vms::plan(v, y, x, s, strides)),
            (0, 1) => {
                let m = v.map.as_ref().ok_or_else(|| PyIndexError::new_err("no such level"))?;
                let f = self.map_file();
                py.detach(|| vms::plan_whole(m, f, y, x, s, strides))
            }
            (1, 0) => {
                let m = v.macro_image.as_ref().ok_or_else(|| PyIndexError::new_err("no such image"))?;
                let f = self.macro_file();
                py.detach(|| vms::plan_whole(m, f, y, x, s, strides))
            }
            _ => return Err(PyIndexError::new_err("no such image or level")),
        }.map_err(to_py_err)?;
        let mut bytes = Vec::with_capacity(rows.len() * PLAN_COLUMNS * 8);
        for row in &rows {
            for val in row {
                bytes.extend_from_slice(&val.to_ne_bytes());
            }
        }
        Ok((PyBytes::new(py, &bytes), rows.len()))
    }
}

/// Whether `path` is a Hamamatsu VMS key file.
#[pyfunction]
fn vms_is(path: &str) -> bool {
    vms::is_vms(std::path::Path::new(path))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VmsModel>()?;
    m.add_function(wrap_pyfunction!(vms_is, m)?)?;
    Ok(())
}
