//! MedScan Trestle (crate micro-reader-formats, module trestle) for Python:
//! `TrestleModel`, the slide's levels with their overlapping tiles placed as OpenSlide
//! places them, read plans for the engine made in Rust, and the macro image.

use micro_reader_formats::error::{Error, ErrorKind};
use micro_reader_formats::model::PLAN_COLUMNS;
use micro_reader_formats::trestle::{self, Trestle};
use pyo3::exceptions::{PyIndexError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn to_py_err(e: Error) -> PyErr {
    match e.kind {
        ErrorKind::Io => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(format!("{}: {}", e.kind.word(), e)),
    }
}

#[pyclass(frozen, name = "TrestleModel")]
struct TrestleModel {
    t: Trestle,
}

#[pymethods]
impl TrestleModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let t = py.detach(|| trestle::open(&p)).map_err(to_py_err)?;
        Ok(TrestleModel { t })
    }

    /// The files plan rows number: the TIFF, then the macro image if there is one.
    #[getter]
    fn files(&self) -> Vec<String> {
        let mut out = vec![self.t.path.display().to_string()];
        out.extend(self.t.macro_image.iter().map(|m| m.0.display().to_string()));
        out
    }

    /// Per level its JPEG tables (the engine's tables; TABLE numbers them).
    fn tables<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyBytes>> {
        self.t.levels.iter().map(|l| PyBytes::new(py, &l.tables)).collect()
    }

    /// The levels: (rows, columns, tile rows, tile columns, overlap x, overlap y).
    #[getter]
    fn levels(&self) -> Vec<(u64, u64, u64, u64, u64, u64)> {
        self.t.levels.iter().map(|l| (l.height, l.width, l.tile_h, l.tile_w, l.overlap.0, l.overlap.1)).collect()
    }

    #[getter]
    fn mpp(&self) -> (Option<f64>, Option<f64>) {
        self.t.mpp
    }

    #[getter]
    fn background(&self) -> Option<(u8, u8, u8)> {
        self.t.background
    }

    #[getter]
    fn keys(&self) -> Vec<(String, String)> {
        self.t.keys.clone()
    }

    /// The macro image's (rows, columns), or None.
    #[getter]
    fn macro_size(&self) -> Option<(u64, u64)> {
        self.t.macro_image.as_ref().map(|m| (m.1, m.2))
    }

    /// The read plan of rows `y`, columns `x`, samples `s` of level `level` (-1: the
    /// macro image): (rows as int64 bytes, rows). `strides`: the output's byte strides
    /// along y, x, samples. CODEC 0 is JPEG with the level's tables (TABLE), 1 plain JPEG.
    fn plan<'py>(&self, py: Python<'py>, level: i64, y: (u64, u64), x: (u64, u64), s: (u64, u64),
                 strides: [i64; 3]) -> PyResult<(Bound<'py, PyBytes>, usize)> {
        let rows: Vec<[i64; PLAN_COLUMNS]> = if level < 0 {
            let (_, rows_n, cols_n) = self.t.macro_image.as_ref().ok_or_else(|| PyIndexError::new_err("no macro image"))?;
            let len = std::fs::metadata(&self.t.macro_image.as_ref().unwrap().0).map(|m| m.len()).unwrap_or(0);
            let (y1, x1) = (y.1.min(*rows_n), x.1.min(*cols_n));
            if y.0 < y1 && x.0 < x1 {
                vec![[1, 0, len as i64, 1, -1, *rows_n as i64, *cols_n as i64, y.0 as i64, y1 as i64, x.0 as i64,
                      x1 as i64, s.0 as i64, s.1 as i64, 0, strides[0], strides[1], strides[2]]]
            } else {
                Vec::new()
            }
        } else {
            let t = &self.t;
            py.detach(|| trestle::plan(t, level as usize, y, x, s, strides))
        };
        let mut bytes = Vec::with_capacity(rows.len() * PLAN_COLUMNS * 8);
        for row in &rows {
            for v in row {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
        Ok((PyBytes::new(py, &bytes), rows.len()))
    }
}

/// Whether `path` is a Trestle slide.
#[pyfunction]
fn trestle_is(path: &str) -> bool {
    trestle::is_trestle(std::path::Path::new(path))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TrestleModel>()?;
    m.add_function(wrap_pyfunction!(trestle_is, m)?)?;
    Ok(())
}
