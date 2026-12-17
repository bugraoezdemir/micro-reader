//! The CZI port (crate micro-reader-formats, module czi; Workplan RP1) for Python.
//!
//! Stage 1: `czi_structure`, a file's directory, attachments and damage report, so
//! tests compare it with micro-reader's Python parser (decision V-3 = a). The image
//! model follows in stage 2.

use micro_reader_formats::czi::structure;
use micro_reader_formats::error::Error;
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

fn to_py_err(e: Error) -> PyErr {
    match e.kind {
        micro_reader_formats::error::ErrorKind::Io => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

/// The structure of the CZI file at `path`: {"header": {...}, "entries": [dict, ...],
/// "damage": dict or None, "attachments": [(name, content type, data offset, size)]}.
/// An entry's "key" is (pixel type, compression, pyramid type, ((name, (start, size,
/// stored)), ...)) as the Python parser makes it.
#[pyfunction]
fn czi_structure<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let s = py.detach(|| structure::open(&p)).map_err(to_py_err)?;
    let out = PyDict::new(py);
    let h = PyDict::new(py);
    h.set_item("major", s.header.major)?;
    h.set_item("minor", s.header.minor)?;
    h.set_item("directory_position", s.header.directory_position)?;
    h.set_item("metadata_position", s.header.metadata_position)?;
    h.set_item("attachment_directory_position", s.header.attachment_directory_position)?;
    out.set_item("header", h)?;
    let entries = PyList::empty(py);
    for e in &s.entries {
        let d = PyDict::new(py);
        let plane = PyDict::new(py);
        for (k, v) in &e.plane {
            plane.set_item(k, v)?;
        }
        d.set_item("plane", plane)?;
        for (k, v) in [("x", e.x), ("y", e.y), ("width", e.width), ("height", e.height),
                       ("stored_width", e.stored_width), ("stored_height", e.stored_height),
                       ("series", e.series), ("mosaic", e.mosaic), ("compression", e.compression),
                       ("pixel_type", e.pixel_type)] {
            d.set_item(k, v)?;
        }
        d.set_item("order", e.order)?;
        d.set_item("position", e.position)?;
        d.set_item("level0", e.level0)?;
        let dims: Vec<Bound<'py, PyTuple>> = e.key.dims.iter()
            .map(|(n, dm)| PyTuple::new(py, [n.clone().into_pyobject(py).unwrap().into_any(),
                                              PyTuple::new(py, [dm.start, dm.size, dm.stored]).unwrap().into_any()]).unwrap())
            .collect();
        d.set_item("key", (e.key.pixel_type, e.key.compression, e.key.pyramid_type, PyTuple::new(py, dims)?))?;
        entries.append(d)?;
    }
    out.set_item("entries", entries)?;
    match &s.damage {
        None => out.set_item("damage", py.None())?,
        Some(dmg) => {
            let d = PyDict::new(py);
            d.set_item("first_bad_offset", dmg.first_bad_offset)?;
            d.set_item("misplaced", dmg.misplaced)?;
            d.set_item("recovered", dmg.recovered)?;
            d.set_item("unrecoverable", dmg.unrecoverable)?;
            d.set_item("shifts", dmg.shifts.clone())?;
            d.set_item("series_affected", dmg.series_affected.clone())?;
            d.set_item("series_unreadable", dmg.series_unreadable.clone())?;
            d.set_item("unresolved", dmg.unresolved.clone())?;
            out.set_item("damage", d)?;
        }
    }
    let att = PyList::empty(py);
    for a in &s.attachments {
        att.append((a.name.clone(), a.content_type.clone(), a.data_offset, a.data_size))?;
    }
    out.set_item("attachments", att)?;
    Ok(out)
}

pyo3::create_exception!(micro_reader_core, FormatError, PyValueError,
    "A file of a format module could not be read; attributes kind (\"unsupported\", \"malformed\", \
     \"truncated\", ...) and message.");

fn format_err(e: Error) -> PyErr {
    if e.kind == micro_reader_formats::error::ErrorKind::Io {
        return PyOSError::new_err(e.message);
    }
    Python::attach(|py| {
        let err = FormatError::new_err(e.message.clone());
        let v = err.value(py);
        let _ = v.setattr("kind", e.kind.word());
        let _ = v.setattr("message", e.message.clone());
        err
    })
}

fn index_list<'py>(py: Python<'py>, index: &[(&'static str, i64)]) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for (k, v) in index {
        out.append((*k, *v))?;
    }
    Ok(out)
}

/// A CZI file opened as micro-reader's model (Workplan RP1, stage 2): its images,
/// their readables (a level-0 image, a level, a part), metadata on request, and the
/// read engine's plans, built in Rust.
#[pyclass(frozen, module = "micro_reader_core", name = "CziModel")]
pub struct PyCziModel {
    inner: std::sync::Mutex<micro_reader_formats::czi::image::Czi>,
}

#[pymethods]
impl PyCziModel {
    #[new]
    #[pyo3(signature = (path, *, tiles = "separate", plates = false))]
    fn new(py: Python<'_>, path: &str, tiles: &str, plates: bool) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let mosaic = tiles == "mosaic";
        let czi = py.detach(|| micro_reader_formats::czi::image::Czi::open(&p, mosaic, plates)).map_err(format_err)?;
        Ok(Self { inner: std::sync::Mutex::new(czi) })
    }

    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.inner.lock().unwrap().warnings.clone()
    }

    /// The warning for damage a read found (the directory did not match the file
    /// where a subblock was read), the first time it is asked for; else None.
    fn take_late_warning(&self) -> Option<String> {
        self.inner.lock().unwrap().take_late_warning()
    }

    /// The index names besides "series" ("tile", "rotation", ...).
    #[getter]
    fn levels(&self) -> Vec<&'static str> {
        self.inner.lock().unwrap().levels.clone()
    }

    /// {series: resolution levels} of mosaics read as separate tiles (the summary's hint).
    #[getter]
    fn mosaic_series<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (s, n) in &self.inner.lock().unwrap().mosaic_series {
            d.set_item(s, n)?;
        }
        Ok(d)
    }

    /// The damage report of a damaged file, or None: found at open, or by a read (a
    /// large file is checked on a sample at open, and each subblock when it is read).
    #[getter]
    fn damage<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(dmg) = self.inner.lock().unwrap().damage() else { return Ok(None) };
        let d = PyDict::new(py);
        d.set_item("first_bad_offset", dmg.first_bad_offset)?;
        d.set_item("misplaced", dmg.misplaced)?;
        d.set_item("recovered", dmg.recovered)?;
        d.set_item("unrecoverable", dmg.unrecoverable)?;
        d.set_item("shifts", dmg.shifts.clone())?;
        d.set_item("series_affected", dmg.series_affected.clone())?;
        d.set_item("series_unreadable", dmg.series_unreadable.clone())?;
        Ok(Some(d))
    }

    /// The plate (plates=True on a plate CZI): {"rows", "columns", "wells": [(row, column, name)]}.
    #[getter]
    fn plate<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let czi = self.inner.lock().unwrap();
        let Some(p) = &czi.plate else { return Ok(None) };
        let d = PyDict::new(py);
        d.set_item("rows", p.rows)?;
        d.set_item("columns", p.columns)?;
        d.set_item("wells", p.wells.clone())?;
        Ok(Some(d))
    }

    /// The level-0 images, as Python's `File.images` lists them.
    fn images<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let czi = self.inner.lock().unwrap();
        let out = PyList::empty(py);
        for im in &czi.images {
            let d = PyDict::new(py);
            d.set_item("name", &im.name)?;
            d.set_item("index", index_list(py, &im.index)?)?;
            d.set_item("own_name", im.own_name.clone())?;
            d.set_item("label", im.label.clone())?;
            d.set_item("levels", im.levels.clone())?;
            let parts = PyList::empty(py);
            for (r, name, index) in &im.parts {
                parts.append((r, name, index_list(py, index)?))?;
            }
            d.set_item("parts", parts)?;
            d.set_item("part_order", im.part_order.clone())?;
            d.set_item("attachment", im.attachment)?;
            out.append(d)?;
        }
        Ok(out)
    }

    /// A readable's facts: dtype, samples, axes, shape, tile, origin (x, y), zoom,
    /// attachment, channel_ids, codecs.
    fn readable<'py>(&self, py: Python<'py>, r: usize) -> PyResult<Bound<'py, PyDict>> {
        let czi = self.inner.lock().unwrap();
        let rd = czi.readables.get(r).ok_or_else(|| PyValueError::new_err("no such readable"))?;
        let d = PyDict::new(py);
        d.set_item("dtype", rd.dtype.name())?;
        d.set_item("samples", rd.samples)?;
        d.set_item("axes", rd.axes)?;
        d.set_item("shape", rd.level.shape.clone())?;
        d.set_item("tile", rd.level.tile())?;
        d.set_item("origin", rd.origin)?;
        d.set_item("zoom", rd.zoom)?;
        d.set_item("attachment", rd.attachment)?;
        d.set_item("channel_ids", rd.channel_ids.clone())?;
        let codecs = PyList::empty(py);
        for c in &rd.level.codecs {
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
        d.set_item("codecs", codecs)?;
        Ok(d)
    }

    /// Why micro-reader's Python path must read this file, or None: chunked subblocks,
    /// compressed subblocks of `stream_bytes` or more (read in parts there), JPEG XR
    /// without jxrlib (`jxr` False).
    fn needs_python(&self, stream_bytes: u64, jxr: bool) -> Option<String> {
        let czi = self.inner.lock().unwrap();
        for rd in &czi.readables {
            let micro_reader_formats::model::Storage::Placed(p) = &rd.level.storage else { continue };
            for plane in p.planes.values() {
                for t in &plane.tiles {
                    let e = &czi.sources[t.source as usize].entry;
                    let nbytes = (t.rows * t.cols * rd.samples * rd.dtype.itemsize()) as u64;
                    if e.compression != 0 && nbytes >= stream_bytes {
                        return Some(format!("a compressed subblock of {nbytes} bytes, read in parts"));
                    }
                    if e.compression == micro_reader_formats::czi::image::JPEG_XR && !jxr {
                        return Some("JPEG XR without jxrlib".into());
                    }
                }
            }
        }
        None
    }

    /// The read engine's plan for a region of readable `r`: planes (start, stop) per
    /// t, c, z; rows y and columns x; `strides` the output's byte strides along t, c,
    /// z, y, x and samples. Returns (rows as int64 bytes, rows, pieces left for Python).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (r, planes, y, x, strides, band_bytes, stream_bytes, jxr))]
    fn plan<'py>(&self, py: Python<'py>, r: usize, planes: Vec<(usize, usize)>, y: (usize, usize), x: (usize, usize),
                 strides: Vec<i64>, band_bytes: usize, stream_bytes: u64, jxr: bool)
        -> PyResult<(Bound<'py, PyBytes>, usize, usize)> {
        let (rows, left) = py.detach(|| {
            let czi = self.inner.lock().unwrap();
            let rd = czi.readables.get(r).ok_or_else(|| Error::new(
                micro_reader_formats::error::ErrorKind::Malformed, "no such readable"))?;
            let mut resolve = |t: &micro_reader_formats::model::PlacedTile| czi.resolve(t, rd, stream_bytes, jxr);
            micro_reader_formats::model::plan_placed(&rd.level, &planes, y, x, rd.samples, rd.dtype.itemsize(),
                                                     &strides, band_bytes, &mut resolve)
        }).map_err(format_err)?;
        let mut bytes = Vec::with_capacity(rows.len() * micro_reader_formats::model::PLAN_COLUMNS * 8);
        for row in &rows {
            for v in row {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
        Ok((PyBytes::new(py, &bytes), rows.len(), left.len()))
    }

    /// Readable `r`'s metadata (its level 0's; a level scales it).
    fn metadata<'py>(&self, py: Python<'py>, r: usize) -> PyResult<Bound<'py, PyDict>> {
        let md = py.detach(|| self.inner.lock().unwrap().metadata(r));
        let m = PyDict::new(py);
        m.set_item("pixel_sizes", crate::model_py::by_axis(py, &md.pixel_sizes)?)?;
        m.set_item("position", crate::model_py::by_axis(py, &md.position)?)?;
        m.set_item("coordinate_system", md.coordinate_system)?;
        let channels = PyList::empty(py);
        for c in &md.channels {
            let cd = PyDict::new(py);
            cd.set_item("name", c.name.clone())?;
            cd.set_item("color", c.color.clone())?;
            cd.set_item("emission", c.emission.map(|q| (q.value, q.unit)))?;
            cd.set_item("excitation", c.excitation.map(|q| (q.value, q.unit)))?;
            channels.append(cd)?;
        }
        m.set_item("channels", channels)?;
        Ok(m)
    }

    /// Readable `r`'s positions per timepoint (`PlanePositions`, its system named
    /// `system`), or None for an image without a position.
    fn plane_positions(&self, py: Python<'_>, r: usize, system: &str)
                       -> PyResult<Option<Py<crate::api_values::PlanePositions>>> {
        let found = py.detach(|| self.inner.lock().unwrap().plane_positions(r));
        found.map(|p| {
            let named = p.coordinate_system.map(|_| system);
            Py::new(py, crate::api_values::PlanePositions::of(py, &p, named)?)
        }).transpose()
    }

    /// `canvas(**key)`: a new readable of every full-resolution subblock with these
    /// values of rotation, view, illumination, phase and block.
    fn canvas(&self, py: Python<'_>, key: Vec<(String, i32)>) -> PyResult<usize> {
        py.detach(|| self.inner.lock().unwrap().canvas(&key)).map_err(format_err)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(czi_structure, m)?)?;
    m.add_class::<PyCziModel>()?;
    m.add("FormatError", m.py().get_type::<FormatError>())?;
    Ok(())
}
