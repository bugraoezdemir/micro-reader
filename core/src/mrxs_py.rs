//! MIRAX slides (crate micro-reader-formats, module mrxs; Workplan MR34) for Python:
//! `MrxsModel`, the images, levels and metadata of a slide, and read plans for the
//! engine made in Rust.

use micro_reader_formats::error::{Error, ErrorKind};
use micro_reader_formats::model::PLAN_COLUMNS;
use micro_reader_formats::mrxs::{self, Slide};
use pyo3::exceptions::{PyIndexError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

fn to_py_err(e: Error) -> PyErr {
    match e.kind {
        ErrorKind::Io => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(format!("{}: {}", e.kind.word(), e)),
    }
}

/// A MIRAX slide parsed in Rust. Image 0 is the scan (brightfield: "czyxs" with RGB
/// samples; fluorescence: "czyx", one channel per filter), then the associated images
/// (macro, label, thumbnail: "czyxs", RGB, one level).
#[pyclass(frozen, name = "MrxsModel")]
struct MrxsModel {
    s: Slide,
}

impl MrxsModel {
    fn fluorescence(&self) -> bool {
        !self.s.filters.is_empty()
    }
}

#[pymethods]
impl MrxsModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let s = py.detach(|| mrxs::open(&p)).map_err(to_py_err)?;
        Ok(MrxsModel { s })
    }

    /// The data files plan rows number.
    #[getter]
    fn files(&self) -> Vec<String> {
        self.s.files.iter().map(|p| p.display().to_string()).collect()
    }

    /// Slidedat.ini's value of `key` in `section`, or None.
    fn setting(&self, section: &str, key: &str) -> Option<String> {
        self.s.ini.get(section, key).map(str::to_string)
    }

    /// The images as dicts: name ("scan", "macro", ...), axes, dtype, levels (shape,
    /// tile, downsample), pixel sizes (µm, x and y; the scan only), channels (name,
    /// colour, the R / G / B component of the stored images it is) and fill (the scan's background per sample or channel).
    fn images<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        let scan = PyDict::new(py);
        scan.set_item("name", "scan")?;
        let levels = PyList::empty(py);
        let fluo = self.fluorescence();
        for l in &self.s.levels {
            let shape: Vec<i64> = if fluo {
                vec![self.s.filters.len() as i64, 1, l.height, l.width]
            } else {
                vec![1, 1, l.height, l.width, 3]
            };
            let tile = l.tiles.first().map(|t| (t.rect[1] - t.rect[0], t.rect[3] - t.rect[2])).unwrap_or((256, 256));
            let ld = PyDict::new(py);
            ld.set_item("shape", shape)?;
            ld.set_item("tile", tile)?;
            ld.set_item("downsample", l.downsample)?;
            levels.append(ld)?;
        }
        scan.set_item("levels", levels)?;
        scan.set_item("axes", if fluo { "czyx" } else { "czyxs" })?;
        scan.set_item("dtype", "uint8")?;
        scan.set_item("pixel_sizes", self.s.levels.first().map(|l| l.mpp))?;
        let channels = PyList::empty(py);
        for f in &self.s.filters {
            channels.append((f.name.as_str(), f.color.clone(), 2 - f.storing))?;
        }
        scan.set_item("channels", channels)?;
        let (r, g, b) = self.s.fill;
        scan.set_item("fill", if fluo { vec![0u8; self.s.filters.len()] } else { vec![r, g, b] })?;
        out.append(scan)?;
        for a in &self.s.associated {
            let d = PyDict::new(py);
            d.set_item("name", a.name)?;
            let ld = PyDict::new(py);
            ld.set_item("shape", vec![1, 1, a.rows, a.cols, 3])?;
            ld.set_item("tile", (a.rows, a.cols))?;
            ld.set_item("downsample", 1.0)?;
            d.set_item("levels", vec![ld])?;
            d.set_item("axes", "czyxs")?;
            d.set_item("dtype", "uint8")?;
            d.set_item("pixel_sizes", py.None())?;
            d.set_item("channels", PyList::empty(py))?;
            d.set_item("fill", vec![0u8, 0, 0])?;
            out.append(d)?;
        }
        Ok(out)
    }

    /// The read plan of a region of level `level` of image `image`: (rows as int64
    /// bytes, rows). `region`: (start, stop) along c, z, y, x and samples; `strides`:
    /// the output's byte strides along the same five (a fluorescence scan has no
    /// samples: its last stride is the item size). In a row FILE indexes `files`,
    /// CODEC is 0 (the level's JPEG or PNG), DST a byte offset into the output; parts
    /// no tile covers are left as they are (the caller fills them first).
    fn plan<'py>(&self, py: Python<'py>, image: usize, level: usize, region: [(i64, i64); 5],
                 strides: [i64; 5]) -> PyResult<(Bound<'py, PyBytes>, usize)> {
        let mut rows: Vec<[i64; PLAN_COLUMNS]> = Vec::new();
        if region[1].0 > 0 || region[1].1 <= 0 {
            return Ok((PyBytes::new(py, &[]), 0));
        }
        if image == 0 {
            if level >= self.s.levels.len() {
                return Err(PyIndexError::new_err("no such level"));
            }
            let channels: Vec<((usize, usize), i64)> = if self.fluorescence() {
                (region[0].0..region[0].1).map(|c| {
                    let k = 2 - self.s.filters[c as usize].storing;     // B, G, R as stored
                    ((k, k + 1), (c - region[0].0) * strides[0])
                }).collect()
            } else {
                vec![((region[4].0 as usize, region[4].1 as usize), 0)]
            };
            let s = &self.s;
            rows = py.detach(|| mrxs::plan(s, level, region[2], region[3], &channels,
                                           [strides[2], strides[3], strides[4]]));
        } else {
            let a = self.s.associated.get(image - 1).ok_or_else(|| PyIndexError::new_err("no such image"))?;
            let (y, x) = (region[2], region[3]);
            let (y0, y1, x0, x1) = (y.0.max(0), y.1.min(a.rows), x.0.max(0), x.1.min(a.cols));
            if y0 < y1 && x0 < x1 {
                rows.push([a.stored.file as i64, a.stored.offset as i64, a.stored.length as i64, 0, -1,
                           a.rows, a.cols, y0, y1, x0, x1, region[4].0, region[4].1,
                           (y0 - y.0) * strides[2] + (x0 - x.0) * strides[3], strides[2], strides[3], strides[4]]);
            }
        }
        let mut bytes = Vec::with_capacity(rows.len() * PLAN_COLUMNS * 8);
        for row in &rows {
            for v in row {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
        Ok((PyBytes::new(py, &bytes), rows.len()))
    }

    /// The codec of image `image`'s level `level`: "jpeg" or "png".
    fn codec(&self, image: usize, level: usize) -> &'static str {
        if image == 0 { self.s.levels.get(level).map(|l| l.codec).unwrap_or("jpeg") } else { "jpeg" }
    }
}

/// Whether `path` is a MIRAX slide (a `.mrxs` next to its folder with Slidedat.ini).
#[pyfunction]
fn mrxs_is_slide(path: &str) -> bool {
    mrxs::is_slide(std::path::Path::new(path))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MrxsModel>()?;
    m.add_function(wrap_pyfunction!(mrxs_is_slide, m)?)?;
    Ok(())
}
