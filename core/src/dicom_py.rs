//! The DICOM parser (crate micro-reader-formats, module dicom) for Python: `DicomFile`.
//!
//! It parses the structure on open, without Python's lock and without reading
//! pixels. Python receives only the elements it asks for, as plain values:
//! - text as `str`, numbers as `int` / `float`, a list where there are several;
//! - sequences as lists of dicts;
//! - binary values as `bytes`.
//!
//! Identifying attributes (decision DCM-8: the basic de-identification profile,
//! less what Retain UIDs keeps) are left out of `elements()` and refused by
//! `get()`, unless the caller passes `identifying=True`. That flag is for
//! micro-reader's own use and tests, never for metadata.

use std::sync::OnceLock;

use micro_reader_formats::dicom::value::{convert, Converted};
use micro_reader_formats::dicom::{deid, dict, parse_file, DicomError, Element, FrameIndex, Options, Value, Vr};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use pyo3::IntoPyObjectExt;

pyo3::create_exception!(micro_reader_core, DicomParseError, PyValueError,
    "A DICOM file could not be parsed; attributes kind, offset, tag and path say where.");

fn to_py_err(e: DicomError) -> PyErr {
    let msg = e.to_string();
    Python::attach(|py| {
        let err = DicomParseError::new_err(msg);
        let v = err.value(py);
        let _ = v.setattr("kind", e.kind.word());
        let _ = v.setattr("offset", e.offset);
        let _ = v.setattr("tag", e.tag);
        let _ = v.setattr("path", e.path.clone());
        err
    })
}

/// A tag from an int, a (group, element) pair or a keyword.
fn tag_from(key: &Bound<'_, PyAny>) -> PyResult<u32> {
    if let Ok(t) = key.extract::<u32>() {
        return Ok(t);
    }
    if let Ok((g, e)) = key.extract::<(u16, u16)>() {
        return Ok(((g as u32) << 16) | e as u32);
    }
    if let Ok(k) = key.extract::<String>() {
        return dict::tag_of(&k).ok_or_else(|| PyKeyError::new_err(format!("no DICOM keyword {k:?}")));
    }
    Err(PyValueError::new_err("a DICOM key is a tag (int), a (group, element) pair or a keyword"))
}

fn name_of(tag: u32) -> String {
    let kw = dict::keyword(tag);
    if kw.is_empty() { format!("({:04X},{:04X})", tag >> 16, tag & 0xFFFF) } else { kw.to_string() }
}

#[pyclass(frozen, module = "micro_reader_core", name = "DicomFile")]
pub struct PyDicomFile {
    inner: micro_reader_formats::dicom::DicomFile,
    frames: OnceLock<Result<FrameIndex, DicomError>>,
}

impl PyDicomFile {
    fn converted<'py>(&self, py: Python<'py>, el: &Element, identifying: bool) -> PyResult<Bound<'py, PyAny>> {
        // the file meta group is always little endian
        let little = el.tag >> 16 == 0x0002 || self.inner.encoding.little;
        // UN is converted as the dictionary's VR, as pydicom does (replace_un_with_known_vr)
        let vr = if el.vr == Vr::UN {
            match dict::implicit_vr(el.tag) {
                d if d == Vr::UN || d == Vr::SQ => el.vr,
                d => d,
            }
        } else {
            el.vr
        };
        if el.length == 0 && !matches!(el.value, Value::Sequence(_)) {
            return Ok(py.None().into_bound(py));
        }
        match &el.value {
            Value::Sequence(items) => {
                let list = PyList::empty(py);
                for item in items {
                    let d = PyDict::new(py);
                    for e in &item.elements {
                        if !identifying && deid::is_identifying(e.tag) {
                            continue;
                        }
                        d.set_item(name_of(e.tag), self.converted(py, e, identifying)?)?;
                    }
                    list.append(d)?;
                }
                Ok(list.into_any())
            }
            Value::Fragments(fr) => Ok(PyBytes::new(py, &fr.offset_table).into_any()),
            Value::Bytes(_) | Value::Deferred => {
                let b = self.inner.value_bytes(el).map_err(to_py_err)?;
                let one_or_list = |n: usize| n == 1;
                Ok(match convert(vr, &b, little) {
                    Converted::Text(v) => match v.len() {
                        0 => "".into_bound_py_any(py)?,
                        n if one_or_list(n) => v[0].clone().into_bound_py_any(py)?,
                        _ => v.into_bound_py_any(py)?,
                    },
                    Converted::Int(v) => if v.len() == 1 { v[0].into_bound_py_any(py)? } else { v.into_bound_py_any(py)? },
                    Converted::UInt(v) => if v.len() == 1 { v[0].into_bound_py_any(py)? } else { v.into_bound_py_any(py)? },
                    Converted::Float(v) => if v.len() == 1 { v[0].into_bound_py_any(py)? } else { v.into_bound_py_any(py)? },
                    Converted::Tags(v) => if v.len() == 1 { v[0].into_bound_py_any(py)? } else { v.into_bound_py_any(py)? },
                    Converted::Bytes(v) => PyBytes::new(py, &v).into_any(),
                })
            }
        }
    }

    fn index(&self) -> PyResult<&FrameIndex> {
        self.frames
            .get_or_init(|| self.inner.frame_index())
            .as_ref()
            .map_err(|e| to_py_err(e.clone()))
    }
}

#[pymethods]
impl PyDicomFile {
    /// Parse `path`: its structure only. Values longer than `max_value` bytes and
    /// the pixel data are read on request.
    #[new]
    #[pyo3(signature = (path, *, max_value=16 << 20, stop_before_pixels=false))]
    fn new(py: Python<'_>, path: &str, max_value: u64, stop_before_pixels: bool) -> PyResult<Self> {
        let options = Options { max_value, stop_before_pixels };
        let inner = py.detach(|| parse_file(path, &options)).map_err(to_py_err)?;
        Ok(Self { inner, frames: OnceLock::new() })
    }

    #[getter]
    fn path(&self) -> String {
        self.inner.path.display().to_string()
    }

    /// The 128-byte preamble and "DICM" were present.
    #[getter]
    fn preamble(&self) -> bool {
        self.inner.preamble
    }

    #[getter]
    fn transfer_syntax(&self) -> String {
        self.inner.transfer_syntax.clone()
    }

    #[getter]
    fn transfer_syntax_name(&self) -> String {
        micro_reader_formats::dicom::uid_name(&self.inner.transfer_syntax).to_string()
    }

    #[getter]
    fn explicit_vr(&self) -> bool {
        self.inner.encoding.explicit
    }

    #[getter]
    fn little_endian(&self) -> bool {
        self.inner.encoding.little
    }

    #[getter]
    fn deflated(&self) -> bool {
        self.inner.deflated
    }

    #[getter]
    fn encapsulated(&self) -> bool {
        self.inner.is_encapsulated()
    }

    /// What the parser put right while reading, named.
    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.inner.warnings.clone()
    }

    #[getter]
    fn number_of_frames(&self) -> u64 {
        self.inner.number_of_frames()
    }

    /// The top-level tags in file order, the file meta group first.
    fn tags(&self) -> Vec<u32> {
        self.inner.meta.iter().chain(&self.inner.elements).map(|e| e.tag).collect()
    }

    fn __contains__(&self, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(self.inner.get(tag_from(key)?).is_some())
    }

    /// One top-level element's value; `default` when it is absent.
    #[pyo3(signature = (key, default=None, *, identifying=false))]
    fn get<'py>(&self, py: Python<'py>, key: &Bound<'py, PyAny>, default: Option<Bound<'py, PyAny>>,
                identifying: bool) -> PyResult<Bound<'py, PyAny>> {
        let tag = tag_from(key)?;
        if !identifying && deid::is_identifying(tag) {
            return Err(PyValueError::new_err(format!(
                "{} is an identifying attribute (decision DCM-8, {}): not for metadata; \
                 identifying=True reads it for micro-reader's own use", name_of(tag), deid::EDITION)));
        }
        match self.inner.get(tag) {
            Some(el) => self.converted(py, el, identifying),
            None => Ok(default.unwrap_or_else(|| py.None().into_bound(py))),
        }
    }

    /// A top-level element's value bytes as stored (None for sequences and
    /// encapsulated pixel data); for tests and the reader's own use.
    #[pyo3(signature = (key, *, identifying=false))]
    fn raw<'py>(&self, py: Python<'py>, key: &Bound<'py, PyAny>, identifying: bool)
        -> PyResult<Option<Bound<'py, PyBytes>>> {
        let tag = tag_from(key)?;
        if !identifying && deid::is_identifying(tag) {
            return Err(PyValueError::new_err(format!(
                "{} is an identifying attribute (decision DCM-8)", name_of(tag))));
        }
        match self.inner.get(tag) {
            Some(el) if matches!(el.value, Value::Bytes(_) | Value::Deferred) => {
                let b = self.inner.value_bytes(el).map_err(to_py_err)?;
                Ok(Some(PyBytes::new(py, &b)))
            }
            _ => Ok(None),
        }
    }

    /// (offset, length) of a top-level element's value in the file.
    fn value_position(&self, key: &Bound<'_, PyAny>) -> PyResult<Option<(u64, u32)>> {
        Ok(self.inner.get(tag_from(key)?).map(|e| (e.offset, e.length)))
    }

    /// The VR of a top-level element, or None.
    fn vr(&self, key: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
        Ok(self.inner.get(tag_from(key)?).map(|e| e.vr.as_str().to_string()))
    }

    /// Top-level elements as {keyword: value}: those of `keys`, or all but the pixel
    /// data. Identifying attributes are left out unless `identifying=True`.
    #[pyo3(signature = (keys=None, *, identifying=false))]
    fn elements<'py>(&self, py: Python<'py>, keys: Option<Vec<Bound<'py, PyAny>>>, identifying: bool)
        -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let wanted: Option<Vec<u32>> = match keys {
            Some(k) => Some(k.iter().map(tag_from).collect::<PyResult<_>>()?),
            None => None,
        };
        for el in self.inner.meta.iter().chain(&self.inner.elements) {
            if let Some(w) = &wanted {
                if !w.contains(&el.tag) {
                    continue;
                }
            } else if el.tag == micro_reader_formats::dicom::parse::PIXEL_DATA {
                continue;
            }
            if !identifying && deid::is_identifying(el.tag) {
                continue;
            }
            d.set_item(name_of(el.tag), self.converted(py, el, identifying)?)?;
        }
        Ok(d)
    }

    /// How the frames were found ("native", "extended offset table", ...).
    #[getter]
    fn frame_method(&self) -> PyResult<&'static str> {
        Ok(self.index()?.method)
    }

    /// Per frame, its byte ranges [(offset, length), ...]: fragments in the file
    /// (or in the inflated data set, `in_memory`).
    fn frames(&self) -> PyResult<Vec<Vec<(u64, u64)>>> {
        Ok(self.index()?.frames.clone())
    }

    /// (offsets, lengths): one range per frame, for read plans. Raises when a frame
    /// spans several fragments or lives in memory (deflated files).
    fn frame_offsets(&self) -> PyResult<(Vec<u64>, Vec<u64>)> {
        let ix = self.index()?;
        if ix.in_memory {
            return Err(PyValueError::new_err("the frames are in the inflated data set, not in the file"));
        }
        if !ix.contiguous() {
            let k = ix.frames.iter().position(|f| f.len() != 1).unwrap_or(0);
            return Err(PyValueError::new_err(format!(
                "frame {k} spans {} fragments: read it with frame_bytes()", ix.frames[k].len())));
        }
        Ok(ix.frames.iter().map(|f| f[0]).unzip())
    }

    /// Frame `k`'s bytes, its fragments joined.
    fn frame_bytes<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Bound<'py, PyBytes>> {
        let ix = self.index()?;
        let b = py.detach(|| self.inner.frame_bytes(ix, k)).map_err(to_py_err)?;
        Ok(PyBytes::new(py, &b))
    }

    fn __repr__(&self) -> String {
        format!("DicomFile({:?}, {})", self.inner.path.display().to_string(),
                micro_reader_formats::dicom::uid_name(&self.inner.transfer_syntax).split(':').next().unwrap_or(""))
    }
}

/// The keyword of `tag`, or "".
#[pyfunction]
fn dicom_keyword(tag: u32) -> &'static str {
    dict::keyword(tag)
}

/// The tag of a keyword, or None.
#[pyfunction]
fn dicom_tag(keyword: &str) -> Option<u32> {
    dict::tag_of(keyword)
}

/// True for the attributes decision DCM-8 keeps out of metadata.
#[pyfunction]
fn dicom_is_identifying(tag: u32) -> bool {
    deid::is_identifying(tag)
}

/// A UID's name from the registry, or "".
#[pyfunction]
fn dicom_uid_name(uid: &str) -> &'static str {
    micro_reader_formats::dicom::uid_name(uid)
}

/// What `path` opens as whole-slide DICOM (a folder, a DICOMDIR or one instance,
/// decision DCM-7 = a), as micro-reader's model.
#[pyfunction]
fn dicom_open(py: Python<'_>, path: &str) -> PyResult<crate::model_py::PyModel> {
    let p = std::path::PathBuf::from(path);
    let model = py.detach(|| micro_reader_formats::dicom::slide::open(&p)).map_err(to_py_err)?;
    Ok(crate::model_py::PyModel { inner: model })
}

/// The first file (by name) of the whole-slide series `path` belongs to, among the
/// files beside it; None when `path` is no whole-slide instance.
#[pyfunction]
fn dicom_series_main(py: Python<'_>, path: &str) -> PyResult<Option<String>> {
    let p = std::path::PathBuf::from(path);
    py.detach(|| micro_reader_formats::dicom::slide::series_main(&p))
        .map(|m| m.map(|p| p.display().to_string())).map_err(to_py_err)
}

/// Whether `folder` holds a whole-slide instance or a DICOMDIR (itself or one level down).
#[pyfunction]
fn dicom_holds_slides(py: Python<'_>, folder: &str) -> bool {
    let p = std::path::PathBuf::from(folder);
    py.detach(|| micro_reader_formats::dicom::slide::holds_slides(&p))
}

/// Whether a file's first bytes are a whole-slide instance's.
#[pyfunction]
fn dicom_is_slide_head(head: &[u8]) -> bool {
    micro_reader_formats::dicom::slide::is_slide_head(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDicomFile>()?;
    m.add("DicomParseError", m.py().get_type::<DicomParseError>())?;
    m.add_function(wrap_pyfunction!(dicom_keyword, m)?)?;
    m.add_function(wrap_pyfunction!(dicom_tag, m)?)?;
    m.add_function(wrap_pyfunction!(dicom_is_identifying, m)?)?;
    m.add_function(wrap_pyfunction!(dicom_uid_name, m)?)?;
    m.add_function(wrap_pyfunction!(dicom_open, m)?)?;
    m.add_function(wrap_pyfunction!(dicom_series_main, m)?)?;
    m.add_function(wrap_pyfunction!(dicom_holds_slides, m)?)?;
    m.add_function(wrap_pyfunction!(dicom_is_slide_head, m)?)?;
    m.add("DICOM_DICT_EDITION", micro_reader_formats::dicom::tables::dictionary::EDITION)?;
    m.add("DICOM_DEID_EDITION", micro_reader_formats::dicom::deid::EDITION)?;
    Ok(())
}
