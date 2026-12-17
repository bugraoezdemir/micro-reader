//! micro-reader's ``open``, ``File``, ``Image``, ``group_files``, ``read_many`` and the
//! process-wide settings on the reader crate (Workplan MR38, the full port of 2026-12-04):
//! what ``_rust_file.py`` did, in Rust. Python only imports these (``micro_reader``'s
//! ``__init__``); every call goes from here to the crate in Rust.
//!
//! What a file gives is the crate's: which format reads it, its images and their indices,
//! names, plates, metadata, coordinate systems and edges, collection tree, outline,
//! members, the presentation of every image and every pixel. Here it becomes Python's
//! objects: the data classes of ``api_values``, ``api_spatial`` and ``api_plate``, numpy
//! arrays the pixels are written into, the exceptions and warnings of ``api_errors``.

use std::collections::HashMap;
use std::ffi::CString;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyAttributeError, PyDeprecationWarning, PyIndexError, PyKeyError, PyTypeError,
                       PyUserWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyFrozenSet, PyInt, PyList, PyModule, PyRange, PySet, PySlice, PyString,
                  PyTuple, PyType};
use pyo3::{PyTraverseError, PyVisit};
use serde_json::Value;

use micro_reader::present::View;
use micro_reader::{ImageInfo, Reader};

use crate::api_errors::{error_class, warning_class, MicroReaderError};
use crate::api_index;
use crate::api_plate::{Acquisition, Field, Plate, Well};
use crate::api_spatial::{image_types, Collection, CoordinateSystem, Transformation};
use crate::api_values::{Channel, Grouping, Metadata, Quantity, ReadStats};
use crate::reader_py::presentation;

const TILE_POLICIES: [&str; 2] = ["separate", "mosaic"];
const RESOLUTION_POLICIES: [&str; 2] = ["base", "all"];
const SAMPLE_POLICIES: [&str; 2] = ["keep", "channels"];

// -- small helpers ------------------------------------------------------------------------

fn numpy(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    static NP: PyOnceLock<Py<PyModule>> = PyOnceLock::new();
    Ok(NP.get_or_try_init(py, || py.import("numpy").map(Bound::unbind))?.bind(py))
}

/// ``repr(text)``, Python's quoting.
fn pyrepr(py: Python<'_>, text: &str) -> String {
    PyString::new(py, text).repr().map(|r| r.to_string()).unwrap_or_else(|_| format!("'{text}'"))
}

fn tuple_str(py: Python<'_>, items: &[usize]) -> PyResult<String> {
    Ok(PyTuple::new(py, items)?.str()?.to_string())
}

/// Each (warning class name, text) said as that warning, at the caller's line.
fn say<'a>(py: Python<'_>, said: impl IntoIterator<Item = (&'a str, String)>) -> PyResult<()> {
    for (name, text) in said {
        let text = CString::new(text.replace('\0', " ")).unwrap_or_default();
        PyErr::warn(py, warning_class(py, name).as_any(), &text, 1)?;
    }
    Ok(())
}

/// What reads of *file* found that warns, said once (a CZI whose directory a read found
/// damaged: a large one is checked on a sample at open).
fn say_late(py: Python<'_>, file: &micro_reader::File) -> PyResult<()> {
    say(py, file.late_warnings().iter().map(|w| (w.category.python_name(), w.text.clone())))
}

fn warn_as(py: Python<'_>, category: &Bound<'_, PyType>, text: &str) -> PyResult<()> {
    let text = CString::new(text.replace('\0', " ")).unwrap_or_default();
    PyErr::warn(py, category.as_any(), &text, 1)
}

/// A crate error raised as the exception it stands for, after the warnings due before it.
pub(crate) fn fail(e: micro_reader::Error) -> PyErr {
    Python::attach(|py| {
        let said: Vec<(&str, String)> = e.warnings.iter()
            .map(|(kind, text)| (micro_reader::Category::of_kind(kind).python_name(), text.clone())).collect();
        if let Err(w) = say(py, said) {
            return w;                   // a warning made an error by the filters comes first
        }
        PyErr::from_type(error_class(py, e.kind.python_name()), e.message.clone())
    })
}

/// A JSON value as ``json.loads`` gives it.
fn json_py<'py>(py: Python<'py>, v: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match v {
        Value::Null => py.None().into_bound(py),
        Value::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.into_pyobject(py)?.into_any()
            } else if let Some(u) = n.as_u64() {
                u.into_pyobject(py)?.into_any()
            } else {
                n.as_f64().unwrap_or(f64::NAN).into_pyobject(py)?.into_any()
            }
        }
        Value::String(s) => PyString::new(py, s).into_any(),
        Value::Array(items) => {
            let out = PyList::empty(py);
            for item in items {
                out.append(json_py(py, item)?)?;
            }
            out.into_any()
        }
        Value::Object(map) => {
            let out = PyDict::new(py);
            for (k, item) in map {
                out.set_item(k, json_py(py, item)?)?;
            }
            out.into_any()
        }
    })
}

fn quantity<'py>(py: Python<'py>, q: &Value) -> PyResult<Bound<'py, PyAny>> {
    match q {
        Value::Array(pair) if pair.len() == 2 => Ok(Bound::new(py, Quantity::of(
            py, pair[0].as_f64().unwrap_or(f64::NAN), pair[1].as_str().unwrap_or("")))?.into_any()),
        _ => Ok(py.None().into_bound(py)),
    }
}

fn quantities<'py>(py: Python<'py>, d: &Value) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    if let Value::Object(map) = d {
        for (a, q) in map {
            out.set_item(a, quantity(py, q)?)?;
        }
    }
    Ok(out)
}

/// The crate's metadata (``json::metadata``) as ``Metadata``, its warnings said.
fn metadata_of(py: Python<'_>, md: &Value) -> PyResult<Py<Metadata>> {
    if let Some(Value::Array(said)) = md.get("warnings") {
        say(py, said.iter().map(|w| (w[0].as_str().unwrap_or("UserWarning"), w[1].as_str().unwrap_or("").to_string())))?;
    }
    let values = quantities(py, &md["index_values"])?;
    if let Some(Value::Array(bands)) = md.get("band_values") {   // a lambda scan with its l axis
        let qs: Vec<Bound<'_, PyAny>> = bands.iter().map(|q| quantity(py, q)).collect::<PyResult<_>>()?;
        values.set_item("emission", PyTuple::new(py, qs)?)?;
    }
    let mut channels = Vec::new();
    if let Value::Array(cs) = &md["channels"] {
        for c in cs {
            let ch = Channel::build(json_py(py, &c["name"])?.unbind(), json_py(py, &c["color"])?.unbind(),
                                    quantity(py, &c["emission"])?.unbind(), quantity(py, &c["excitation"])?.unbind());
            channels.push(Bound::new(py, ch)?.into_any());
        }
    }
    let built = Metadata::build(py, quantities(py, &md["pixel_sizes"])?.into_any().unbind(),
                                quantities(py, &md["position"])?.into_any().unbind(),
                                json_py(py, &md["coordinate_system"])?.unbind(),
                                PyTuple::new(py, channels)?.into_any().unbind(), values.into_any().unbind(),
                                quantities(py, &md["stage_position"])?.into_any().unbind())?;
    Py::new(py, built)
}

/// ``isinstance(k, np.integer)`` without importing numpy.
fn is_numpy_integer(k: &Bound<'_, PyAny>) -> bool {
    k.get_type().mro().iter().any(|base| {
        base.getattr("__module__").and_then(|m| m.extract::<String>()).is_ok_and(|m| m == "numpy")
            && base.getattr("__name__").and_then(|n| n.extract::<String>()).is_ok_and(|n| n == "integer")
    })
}

/// ``int(value)`` as Python's ``int`` does it.
fn int_of(value: &Bound<'_, PyAny>) -> PyResult<i64> {
    value.py().get_type::<PyInt>().call1((value,))?.extract()
}

/// The bytes of a C-contiguous numpy array, as the crate writes into them.
fn bytes_of(out: &Bound<'_, PyAny>) -> PyResult<PyBuffer<u8>> {
    let py = out.py();
    let flat = out.call_method1("reshape", (-1,))?.call_method1("view", (numpy(py)?.getattr("uint8")?,))?;
    PyBuffer::<u8>::get(&flat)
}

// -- the presentation ---------------------------------------------------------------------

/// A presentation as the crate takes it: axes, samples, squeeze, lambda (``_spec``).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Spec {
    axes: String,
    samples: String,
    squeeze: String,
    lam: String,
}

impl Spec {
    fn native(lam: &str) -> Spec {
        Spec { axes: "native".into(), samples: "keep".into(), squeeze: "no".into(), lam: lam.into() }
    }

    /// ``_spec(axes, samples, squeeze, lam)``: the arguments of ``open`` / ``as_axes``.
    fn of(axes: &Bound<'_, PyAny>, samples: &Bound<'_, PyAny>, squeeze: &Bound<'_, PyAny>, lam: &str) -> PyResult<Spec> {
        let samples_ok = samples.extract::<String>().ok().filter(|s| SAMPLE_POLICIES.contains(&s.as_str()));
        let Some(samples) = samples_ok else {
            return Err(PyValueError::new_err(format!("samples={}: one of ('keep', 'channels')", samples.repr()?)));
        };
        let axes = if axes.is_none() { "native".to_string() } else { axes.str()?.to_string().to_lowercase() };
        let squeeze = if !squeeze.is_truthy()? {
            "no".to_string()
        } else if squeeze.is_instance_of::<PyBool>() {
            "all".to_string()
        } else {
            squeeze.str()?.to_string().to_lowercase()
        };
        Ok(Spec { axes, samples, squeeze, lam: lam.into() })
    }

    fn presentation(&self) -> PyResult<micro_reader::present::Presentation> {
        presentation(&self.axes, &self.samples, &self.squeeze, &self.lam)
    }
}

// -- the open file ------------------------------------------------------------------------

#[derive(Clone)]
struct Reopen {
    path: String,
    backend: Option<String>,
    rename: Vec<(String, String)>,
    multifile: bool,
    independent_files: bool,
    plates: bool,
}

/// The crate's open file, shared by every image of it (``_Handle``).
#[pyclass(frozen, module = "micro_reader_core", name = "_Handle")]
pub struct Handle {
    file: micro_reader::File,
    closed: AtomicBool,
    all_levels: bool,
    /// a lambda scan's bands as an axis l ("axis") or along c ("c"), decided by ``open``
    lam: String,
    /// how ``open`` opened it: a mosaic's tiles are the images of the file opened again
    /// with separate tiles
    reopen: Option<Reopen>,
    parts: Mutex<HashMap<usize, Vec<ImageInfo>>>,
    /// (image, level, part) -> the image as the format has it (``Image.source``)
    natives: Mutex<HashMap<(usize, usize, Option<usize>), Py<Image>>>,
    separate: Mutex<Option<Py<Handle>>>,
}

impl Handle {
    fn new(file: micro_reader::File, all_levels: bool, lam: &str, reopen: Option<Reopen>) -> Handle {
        Handle { file, closed: AtomicBool::new(false), all_levels, lam: lam.into(), reopen,
                 parts: Mutex::new(HashMap::new()), natives: Mutex::new(HashMap::new()), separate: Mutex::new(None) }
    }

    fn native_spec(&self) -> Spec { Spec::native(&self.lam) }

    fn is_closed(&self) -> bool { self.closed.load(Ordering::SeqCst) }

    /// The crate's file, refused once closed (as ``_Closed``: naming the file's path).
    fn live(&self, py: Python<'_>) -> PyResult<&micro_reader::File> {
        if self.is_closed() {
            let path = self.file.path().to_string_lossy().into_owned();
            return Err(PyValueError::new_err(format!("{}: the file is closed", pyrepr(py, &path))));
        }
        Ok(&self.file)
    }

    /// Refuse a read of an image (*name*) of a closed file.
    fn check(&self, py: Python<'_>, name: &str) -> PyResult<()> {
        if self.is_closed() {
            return Err(PyValueError::new_err(format!("{}: the file is closed", pyrepr(py, name))));
        }
        Ok(())
    }

    fn parts_of(&self, py: Python<'_>, k: usize) -> PyResult<Vec<ImageInfo>> {
        if let Some(found) = self.parts.lock().unwrap().get(&k) {
            return Ok(found.clone());
        }
        let found = self.live(py)?.parts(k).map_err(fail)?;
        self.parts.lock().unwrap().insert(k, found.clone());
        Ok(found)
    }

    /// The image as the format has it: once per (image, level, part).
    fn native(slf: &Bound<'_, Handle>, k: usize, level: usize, part: Option<usize>) -> PyResult<Py<Image>> {
        let py = slf.py();
        if let Some(found) = slf.get().natives.lock().unwrap().get(&(k, level, part)) {
            return Ok(found.clone_ref(py));
        }
        let image = Image::create(slf, k, level, slf.get().native_spec(), part, false)?;
        let mut natives = slf.get().natives.lock().unwrap();
        Ok(natives.entry((k, level, part)).or_insert(image).clone_ref(py))
    }

    /// The file opened again with separate tiles (a mosaic's ``tiles``): once, and closed
    /// with this one.
    fn separate_tiles(slf: &Bound<'_, Handle>) -> PyResult<Py<Handle>> {
        let py = slf.py();
        if let Some(found) = slf.get().separate.lock().unwrap().as_ref() {
            return Ok(found.clone_ref(py));
        }
        let Some(r) = slf.get().reopen.clone() else {
            return Err(MicroReaderError::new_err("this file cannot be opened again with separate tiles"));
        };
        let options = micro_reader::OpenOptions { mosaic: false, rename: r.rename.clone(), multifile: r.multifile,
                                                  independent_files: r.independent_files, plates: r.plates, backend: r.backend.clone(), all_resolutions: false };
        let reader = Reader::with_engine(micro_reader::settings::engine(), micro_reader::settings::decode_threads());
        let file = py.detach(|| reader.open_with(&r.path, options)).map_err(fail)?;
        let h = Py::new(py, Handle::new(file, false, &slf.get().lam, None))?;
        let mut separate = slf.get().separate.lock().unwrap();
        Ok(separate.get_or_insert(h).clone_ref(py))
    }

    fn close(&self, py: Python<'_>) {
        if !self.closed.swap(true, Ordering::SeqCst) {
            py.detach(|| self.file.release());          // the handles go now, the facts stay
            let separate = self.separate.lock().unwrap().as_ref().map(|s| s.clone_ref(py));
            if let Some(s) = separate {
                s.get().close(py);
            }
        }
    }
}

#[pymethods]
impl Handle {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Ok(natives) = self.natives.try_lock() {
            for image in natives.values() {
                visit.call(image)?;
            }
        }
        if let Ok(separate) = self.separate.try_lock() {
            if let Some(s) = separate.as_ref() {
                visit.call(s)?;
            }
        }
        Ok(())
    }

    fn __clear__(&self) {
        if let Ok(mut natives) = self.natives.try_lock() {
            natives.clear();
        }
        if let Ok(mut separate) = self.separate.try_lock() {
            separate.take();
        }
    }
}

// -- an image -----------------------------------------------------------------------------

#[derive(Default)]
struct State {
    metadata: Option<Py<Metadata>>,
    resolutions: Option<Py<PyList>>,
    parts: Option<Py<PyList>>,
    whole: Option<Py<Image>>,
    closed_self: bool,
    exact: Option<bool>,
    facts: Option<Py<PyDict>>,
    tiles: Option<Py<PyList>>,
    /// `plane_positions()`, once read (its inner None: the file records none per plane)
    plane_positions: Option<Option<Py<crate::api_values::PlanePositions>>>,
}

/// One image of a file (one spatial frame), read by rectangle: the crate's image ``k`` at
/// resolution level ``level``, presented as asked (``as_axes``).
#[pyclass(frozen, weakref, module = "micro_reader", name = "Image")]
pub struct Image {
    h: Py<Handle>,
    k: usize,
    level: usize,
    part: Option<usize>,
    spec: Spec,
    info: ImageInfo,
    view: View,
    axes: String,
    shape: Vec<usize>,
    dtype: Py<PyAny>,
    itemsize: usize,
    name: Mutex<String>,
    index: Mutex<Py<PyDict>>,
    read_unit: Option<Vec<usize>>,
    stats: Py<ReadStats>,
    /// read through ``File::read``: the crate's own layout (t c z y x, samples in c)
    direct: bool,
    /// presented anew (``open`` / ``as_axes``): only such an image has a ``source``
    presented: AtomicBool,
    state: Mutex<State>,
}

static METADATA_OBSERVERS: Mutex<Vec<Py<PyAny>>> = Mutex::new(Vec::new());

impl Image {
    fn create(h: &Bound<'_, Handle>, k: usize, level: usize, spec: Spec, part: Option<usize>, presented: bool)
              -> PyResult<Py<Image>> {
        let py = h.py();
        let hd = h.get();
        let p = spec.presentation()?;
        let (info, view, units) = match part {
            None => {
                let file = hd.live(py)?;
                let info = file.images().get(k).cloned()
                    .ok_or_else(|| PyIndexError::new_err(format!("no image {k}")))?;
                let view = file.view(k, &p).map_err(fail)?;
                let units = file.view_units(k, &view).map_err(fail)?;
                (info, view, units)
            }
            Some(pt) => {
                let info = hd.parts_of(py, k)?.get(pt).cloned()
                    .ok_or_else(|| PyIndexError::new_err(format!("image {k} has no part {pt}")))?;
                let view = hd.live(py)?.part_view(k, pt, &p).map_err(fail)?;
                (info, view, Vec::new())
            }
        };
        let shape = view.shapes.get(level).cloned()
            .ok_or_else(|| PyIndexError::new_err("list index out of range"))?;
        let dtype = numpy(py)?.getattr("dtype")?.call1((info.dtype.name(),))?;
        let itemsize: usize = dtype.getattr("itemsize")?.extract()?;
        let index = PyDict::new(py);
        for (name, value) in &info.index {
            index.set_item(*name, *value)?;
        }
        if level > 0 || index.contains("resolution")? {
            let r: i64 = index.get_item("resolution")?.map_or(Ok(0), |v| v.extract())?;
            index.set_item("resolution", r + level as i64)?;
        }
        let direct = part.is_none() && view.axes == "tczyx" && info.axes == "tczyx"
            && (info.samples <= 1 || view.fold) && view.bands == 1 && !view.lambda_axis;
        let image = Image {
            h: h.clone().unbind(), k, level, part, spec, axes: view.axes.clone(), shape, itemsize,
            dtype: dtype.unbind(), name: Mutex::new(info.name.clone()), index: Mutex::new(index.unbind()),
            read_unit: units.get(level).cloned().flatten(), stats: Py::new(py, ReadStats::fresh())?, direct,
            presented: AtomicBool::new(presented), state: Mutex::new(State::default()), info, view,
        };
        Py::new(py, image)
    }

    fn handle(&self) -> &Handle { self.h.get() }

    fn name_text(&self) -> String { self.name.lock().unwrap().clone() }

    fn is_presented(&self) -> bool { self.presented.load(Ordering::SeqCst) }

    /// Refuse a read of a closed image (``close``) or of an image of a closed file.
    fn check(&self, py: Python<'_>) -> PyResult<()> {
        if self.state.lock().unwrap().closed_self {
            return Err(PyValueError::new_err(format!("{}: the image is closed", pyrepr(py, &self.name_text()))));
        }
        self.handle().check(py, &self.name_text())
    }

    fn numpy_empty<'py>(&self, py: Python<'py>, shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
        numpy(py)?.getattr("empty")?.call1((PyTuple::new(py, shape)?, self.dtype.bind(py)))
    }

    /// *region* into *out*; the samples read or decoded.
    fn read_into(&self, py: Python<'_>, region: &[(usize, usize)], out: &Bound<'_, PyAny>) -> PyResult<u64> {
        let file = self.handle().live(py)?;
        let buf = bytes_of(out)?;
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let (k, level, view) = (self.k, self.level, &self.view);
        let found = if let Some(pt) = self.part {
            py.detach(|| file.read_part_view_counted(k, pt, level, view, region).map(|(data, decoded)| {
                let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
                out.copy_from_slice(&data);
                decoded
            }))
        } else if self.direct {
            py.detach(|| {
                let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
                file.read_counted(k, level, region, out)
            })
        } else {
            py.detach(|| {
                let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
                file.read_view_into_counted(k, level, view, region, out)
            })
        };
        drop(buf);
        say_late(py, file)?;
        found.map_err(fail)
    }

    /// A stepped read into *out*, a piece at a time (the crate's ``stepped``).
    fn read_stepped_into(&self, py: Python<'_>, spans: &[(usize, usize)], steps: &[usize], out: &Bound<'_, PyAny>)
                         -> PyResult<u64> {
        if self.part.is_some() {            // parts: the crate reads them whole, thinned here
            let whole: Vec<usize> = spans.iter().map(|(a, b)| b - a).collect();
            let block = self.numpy_empty(py, &whole)?;
            let read = self.read_into(py, spans, &block)?;
            let cut: Vec<Bound<'_, PySlice>> = steps.iter().map(|s| PySlice::new(py, 0, isize::MAX, *s as isize)).collect();
            out.set_item(PySlice::full(py), block.get_item(PyTuple::new(py, cut)?)?)?;
            return Ok(read);
        }
        let file = self.handle().live(py)?;
        let buf = bytes_of(out)?;
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let (k, level, view) = (self.k, self.level, &self.view);
        let direct = self.direct;
        let found = py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            if direct {
                file.read_stepped(k, level, spans, steps, out)
            } else {
                file.read_view_stepped(k, level, view, spans, steps, out)
            }
        });
        drop(buf);
        say_late(py, file)?;
        found.map_err(fail)
    }

    /// The crate's facts of this image level (``_facts``), as Python's backends give them.
    fn facts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        if let Some(found) = self.state.lock().unwrap().facts.as_ref() {
            return Ok(found.bind(py).clone());
        }
        let out = PyDict::new(py);
        if self.part.is_none() {
            // the facts stay after close (a raster's palette, a CZI image's origin)
            let facts = self.handle().file.image_facts(self.k, self.level).map_err(fail)?;
            if let Value::Object(map) = micro_reader::json::image_facts(&facts) {
                for (name, value) in &map {
                    out.set_item(name, fact(py, name, value)?)?;
                }
            }
        }
        self.state.lock().unwrap().facts = Some(out.clone().unbind());
        Ok(out)
    }

    /// ``[(image, y, x)]`` (``Mosaic.tiles``): the crate's tiles of this mosaic in drawing
    /// order, each the image of its index in the file opened with separate tiles (at this
    /// image's level), with its corner on this canvas.
    fn mosaic_tiles<'py>(&self, py: Python<'py>, found: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
        if let Some(tiles) = self.state.lock().unwrap().tiles.as_ref() {
            return PyList::new(py, tiles.bind(py).iter());
        }
        self.handle().check(py, &self.name_text())?;
        let sep = Handle::separate_tiles(self.h.bind(py))?;
        let sep = sep.bind(py);
        let plain = |index: &[(String, i64)]| {
            let mut kept: Vec<(String, i64)> = index.iter().filter(|(n, _)| n != "resolution").cloned().collect();
            kept.sort();
            kept
        };
        let by_index: HashMap<Vec<(String, i64)>, usize> = sep.get().file.images().iter().enumerate()
            .map(|(k, info)| (plain(&info.index.iter().map(|(n, v)| (n.to_string(), *v)).collect::<Vec<_>>()), k))
            .collect();
        let tiles = PyList::empty(py);
        for item in found.try_iter()? {
            let item = item?;
            let (index, y, x) = (item.get_item(0)?, item.get_item(1)?, item.get_item(2)?);
            let pairs: Vec<(String, i64)> = index.cast::<PyDict>()?.iter()
                .map(|(n, v)| Ok((n.extract()?, v.extract()?))).collect::<PyResult<_>>()?;
            let Some(&k) = by_index.get(&plain(&pairs)) else {
                return Err(MicroReaderError::new_err(format!(
                    "{}: its tile {} is no image of the file opened with separate tiles",
                    pyrepr(py, &self.name_text()), index.str()?)));
            };
            let tile = as_opened(sep, k, &self.spec)?;
            let tile = if self.level > 0 {
                tile.bind(py).getattr("resolutions")?.get_item(self.level)?
            } else {
                tile.into_bound(py).into_any()
            };
            tiles.append(PyTuple::new(py, [tile, y, x])?)?;
        }
        self.state.lock().unwrap().tiles = Some(tiles.clone().unbind());
        PyList::new(py, tiles.iter())
    }

    fn metadata_json(&self, py: Python<'_>) -> PyResult<Value> {
        let file = self.handle().live(py)?;
        let (k, view) = (self.k, &self.view);
        let found = if let Some(pt) = self.part {
            py.detach(|| file.part_view_metadata(k, pt, view).map(|md| micro_reader::json::metadata(file, &md)))
        } else {
            let level = self.level;
            py.detach(|| file.view_level_metadata(k, level, view)
                .and_then(|md| micro_reader::json::view_metadata(file, k, view, &md)))
        };
        // reading a CZI subblock's tags checks it as a read does, and may find damage
        say_late(py, file)?;
        found.map_err(fail)
    }
}

/// One of the crate's image facts as the Python backends give it: ``origin`` and
/// ``tile_position`` tuples, ``sample_order`` a tuple of letters, ``palette`` an (n, 3 or
/// 4) uint8 array.
fn fact<'py>(py: Python<'py>, name: &str, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    if value.is_null() {
        return Ok(py.None().into_bound(py));
    }
    let found = json_py(py, value)?;
    Ok(match name {
        "origin" | "sample_order" | "tile_position" => PyTuple::new(py, found.try_iter()?.collect::<PyResult<Vec<_>>>()?)?.into_any(),
        "palette" => {
            let (colours, cols) = (found.get_item(0)?, found.get_item(1)?);
            let np = numpy(py)?;
            np.getattr("array")?.call1((colours, np.getattr("uint8")?))?.call_method1("reshape", (-1, cols))?
        }
        _ => found,
    })
}

/// The crate's image *k* as ``open`` gives it for *spec*: presented anew (its ``source``
/// the image as the format has it), or not when the crate says it is as stored.
fn as_opened(h: &Bound<'_, Handle>, k: usize, spec: &Spec) -> PyResult<Py<Image>> {
    if *spec == h.get().native_spec() {
        return Handle::native(h, k, 0, None);
    }
    let out = Image::create(h, k, 0, spec.clone(), None, false)?;
    let image = out.get();
    image.presented.store(!image.view.as_stored, Ordering::SeqCst);
    Ok(out)
}

#[pymethods]
impl Image {
    #[getter] fn axes(&self) -> &str { &self.axes }
    #[getter] fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> { PyTuple::new(py, &self.shape) }
    #[getter] fn dtype(&self, py: Python<'_>) -> Py<PyAny> { self.dtype.clone_ref(py) }
    #[getter] fn name(&self) -> String { self.name_text() }
    #[setter] fn set_name(&self, name: String) { *self.name.lock().unwrap() = name; }
    #[getter] fn stats(&self, py: Python<'_>) -> Py<ReadStats> { self.stats.clone_ref(py) }

    /// None: any rectangle is read exactly; else the smallest block the format reads at
    /// once (a compressed tile or strip), over the image's axes.
    #[getter]
    fn read_unit<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        self.read_unit.as_ref().map(|u| PyTuple::new(py, u)).transpose()
    }

    /// Which image of the file this is (a dict).
    #[getter]
    fn index(&self, py: Python<'_>) -> Py<PyDict> { self.index.lock().unwrap().clone_ref(py) }

    #[setter]
    fn set_index(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let copied = value.py().get_type::<PyDict>().call1((value,))?.cast_into::<PyDict>()?;
        *self.index.lock().unwrap() = copied.unbind();
        Ok(())
    }

    #[getter] fn ndim(&self) -> usize { self.shape.len() }

    #[getter]
    fn nbytes(&self) -> u64 { self.shape.iter().map(|&n| n as u64).product::<u64>() * self.itemsize as u64 }

    /// This image's resolution level in its pyramid (0: full resolution).
    #[getter] fn level(&self) -> usize { self.level }

    #[getter] fn _presented(&self) -> bool { self.is_presented() }

    /// The metadata read so far (None before the first ``metadata``).
    #[getter]
    fn _metadata(&self, py: Python<'_>) -> Option<Py<Metadata>> {
        self.state.lock().unwrap().metadata.as_ref().map(|m| m.clone_ref(py))
    }

    /// Whether any rectangle is read exactly, only its own bytes (the crate's
    /// ``File::exact_reads``). A part of an image: no.
    #[getter]
    fn exact_reads(&self, py: Python<'_>) -> PyResult<bool> {
        if self.part.is_some() {
            return Ok(false);
        }
        if let Some(found) = self.state.lock().unwrap().exact {
            return Ok(found);
        }
        let found = self.handle().live(py)?.exact_reads(self.k, self.level).map_err(fail)?;
        self.state.lock().unwrap().exact = Some(found);
        Ok(found)
    }

    /// The image as the format has it (an image presented anew by ``open`` or ``as_axes``).
    #[getter]
    fn source(&self, py: Python<'_>) -> PyResult<Py<Image>> {
        if !self.is_presented() {
            return Err(PyAttributeError::new_err("'Image' object has no attribute 'source'"));
        }
        Handle::native(self.h.bind(py), self.k, self.level, self.part)
    }

    /// Pixel and channel metadata (docs/METADATA.md), read on first access.
    #[getter]
    fn metadata(slf: &Bound<'_, Self>) -> PyResult<Py<Metadata>> {
        let py = slf.py();
        let image = slf.get();
        if let Some(found) = image.state.lock().unwrap().metadata.as_ref() {
            return Ok(found.clone_ref(py));
        }
        let md = metadata_of(py, &image.metadata_json(py)?)?;
        let md = {
            let mut state = image.state.lock().unwrap();
            if let Some(found) = state.metadata.as_ref() {
                return Ok(found.clone_ref(py));
            }
            state.metadata = Some(md.clone_ref(py));
            md
        };
        let observers: Vec<Py<PyAny>> = METADATA_OBSERVERS.lock().unwrap().iter().map(|o| o.clone_ref(py)).collect();
        for observer in observers {
            observer.call1(py, (slf, md.clone_ref(py)))?;
        }
        Ok(md)
    }

    /// Where each plane's first pixel lies, for a file that records a position per plane
    /// (a CZI tile whose stage moves between timepoints: issue #40, point 6), as a
    /// ``PlanePositions`` over the image's stored plane axes; None when ``metadata.position``
    /// holds for every plane, as far as the format reads. Read on first call (it may read
    /// a little of the file per plane); every resolution level and part has the image's.
    fn plane_positions(&self, py: Python<'_>) -> PyResult<Option<Py<crate::api_values::PlanePositions>>> {
        if let Some(found) = self.state.lock().unwrap().plane_positions.as_ref() {
            return Ok(found.as_ref().map(|p| p.clone_ref(py)));
        }
        let file = self.handle().live(py)?;
        let k = self.k;
        let found = py.detach(|| file.plane_positions(k)).map_err(fail)?;
        let built = match found {
            Some(p) => {
                let systems = file.coordinate_systems();
                let system = p.coordinate_system.and_then(|s| systems.get(s)).map(|s| s.id.clone());
                Some(Py::new(py, crate::api_values::PlanePositions::of(py, &p, system.as_deref())?)?)
            }
            None => None,
        };
        let mut state = self.state.lock().unwrap();
        let kept = state.plane_positions.get_or_insert(built);
        Ok(kept.as_ref().map(|p| p.clone_ref(py)))
    }

    /// This image's pyramid, full resolution first.
    #[getter]
    fn resolutions<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        let py = slf.py();
        let image = slf.get();
        if let Some(found) = image.state.lock().unwrap().resolutions.as_ref() {
            return PyList::new(py, found.bind(py).iter());
        }
        let n = if image.part.is_none() { image.info.levels.len() } else { 1 };
        if n == 1 {
            return PyList::new(py, [slf]);
        }
        let mut levels: Vec<Bound<'py, Image>> = Vec::with_capacity(n);
        for lv in 0..n {
            levels.push(if lv == image.level {
                slf.clone()
            } else {
                Image::create(image.h.bind(py), image.k, lv, image.spec.clone(), image.part, image.is_presented())?
                    .into_bound(py)
            });
        }
        let shared = PyList::new(py, &levels)?;
        for member in &levels {                     // one pyramid, shared by its levels
            member.get().state.lock().unwrap().resolutions = Some(shared.clone().unbind());
        }
        PyList::new(py, shared.iter())
    }

    #[getter]
    fn is_pyramidal(slf: &Bound<'_, Self>) -> PyResult<bool> { Ok(Self::resolutions(slf)?.len() > 1) }

    /// This image's rectangular parts: several for a ragged image as the file has it, just
    /// this image otherwise (an image presented anew is its one part).
    #[getter]
    fn parts<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        let py = slf.py();
        let image = slf.get();
        if let Some(found) = image.state.lock().unwrap().parts.as_ref() {
            return PyList::new(py, found.bind(py).iter());
        }
        let found = if image.part.is_none() && image.level == 0 && image.view.as_stored {
            image.handle().parts_of(py, image.k)?.len()
        } else {
            0
        };
        let parts = if found > 1 {
            let mut parts = Vec::with_capacity(found);
            for p in 0..found {
                let part = Handle::native(image.h.bind(py), image.k, 0, Some(p))?;
                part.get().state.lock().unwrap().whole = Some(slf.clone().unbind());
                parts.push(part.into_bound(py));
            }
            PyList::new(py, parts)?
        } else {
            PyList::new(py, [slf])?
        };
        image.state.lock().unwrap().parts = Some(parts.clone().unbind());
        PyList::new(py, parts.iter())
    }

    /// Whether the channels do not share one sampling (the crate's ``is_ragged``).
    #[getter]
    fn is_ragged(slf: &Bound<'_, Self>) -> PyResult<bool> {
        let py = slf.py();
        if Self::parts(slf)?.len() <= 1 {
            return Ok(false);
        }
        let image = slf.get();
        image.handle().live(py)?.is_ragged(image.k).map_err(fail)
    }

    #[getter]
    fn whole(slf: &Bound<'_, Self>) -> Py<Image> {
        slf.get().state.lock().unwrap().whole.as_ref().map_or_else(|| slf.clone().unbind(), |w| w.clone_ref(slf.py()))
    }

    // -- reading --------------------------------------------------------------------------

    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(slf: &Bound<'py, Self>, dtype: Option<&Bound<'py, PyAny>>, copy: Option<&Bound<'py, PyAny>>)
                      -> PyResult<Bound<'py, PyAny>> {
        let _ = copy;
        let data = Self::__getitem__(slf, &slf.py().Ellipsis().into_bound(slf.py()))?;
        match dtype {
            Some(d) if !d.is_none() => data.call_method1("astype", (d,)),
            _ => Ok(data),
        }
    }

    fn __len__(&self) -> PyResult<usize> {
        self.shape.first().copied().ok_or_else(|| PyIndexError::new_err("tuple index out of range"))
    }

    fn _check(&self, py: Python<'_>) -> PyResult<()> { self.check(py) }

    fn __getitem__<'py>(slf: &Bound<'py, Self>, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let image = slf.get();
        image.check(py)?;
        let n = api_index::normalise(key, &image.shape)?;
        let requested: u64 = n.spans.iter().map(|(a, b)| (b - a) as u64).product();
        let (out, read) = if n.steps.iter().any(|&s| s != 1) {
            let shape: Vec<usize> = n.spans.iter().zip(&n.steps)
                .map(|((a, b), s)| if b > a { (b - a).div_ceil(*s) } else { 0 }).collect();
            let out = image.numpy_empty(py, &shape)?;
            let read = if shape.iter().product::<usize>() > 0 {
                image.read_stepped_into(py, &n.spans, &n.steps, &out)?
            } else {
                0
            };
            (out, read)
        } else {
            let shape: Vec<usize> = n.spans.iter().map(|(a, b)| b - a).collect();
            let out = image.numpy_empty(py, &shape)?;
            let read = if shape.iter().product::<usize>() > 0 { image.read_into(py, &n.spans, &out)? } else { 0 };
            (out, read)
        };
        // what the crate read or decoded (the read engine's count)
        image.stats.bind(py).borrow().record(requested, read);
        if n.squeeze.is_empty() {
            return Ok(out);
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("axis", PyTuple::new(py, &n.squeeze)?)?;
        out.call_method("squeeze", (), Some(&kwargs))
    }

    /// Keyword form: ``image.read(z=3, y=slice(0, 512))``; omitted axes: all.
    #[pyo3(signature = (**selection))]
    fn read<'py>(slf: &Bound<'py, Self>, selection: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let image = slf.get();
        let mut unknown: Vec<String> = Vec::new();
        if let Some(sel) = selection {
            for (name, _) in sel.iter() {
                let name: String = name.extract()?;
                if !image.axes.chars().any(|c| c.to_string() == name) {
                    unknown.push(name);
                }
            }
        }
        if !unknown.is_empty() {
            unknown.sort();
            return Err(PyKeyError::new_err(format!(
                "unknown axes {}; this image has {} (open(path, axes='canonical') or image.as_axes('canonical') \
                 adds the missing standard axes with size 1)", PyList::new(py, &unknown)?.repr()?, pyrepr(py, &image.axes))));
        }
        let mut key = Vec::with_capacity(image.axes.len());
        for ax in image.axes.chars() {
            let given = match selection {
                Some(sel) => sel.get_item(ax.to_string())?,
                None => None,
            };
            key.push(given.unwrap_or_else(|| PySlice::full(py).into_any()));
        }
        Self::__getitem__(slf, PyTuple::new(py, key)?.as_any())
    }

    /// This image presented with *axes* (``None``: the image's own order, ``"canonical"``,
    /// or letters), RGB *samples* kept or folded into the channels, size-1 axes dropped
    /// with *squeeze*; ``.source`` is the image as the format has it.
    #[pyo3(signature = (axes=None, *, samples=d_keep(), squeeze=d_false()))]
    fn as_axes(&self, py: Python<'_>, axes: Option<&Bound<'_, PyAny>>, samples: Py<PyAny>, squeeze: Py<PyAny>)
               -> PyResult<Py<Image>> {
        let none = py.None().into_bound(py);
        let spec = Spec::of(axes.unwrap_or(&none), samples.bind(py), squeeze.bind(py), &self.spec.lam)?;
        Image::create(self.h.bind(py), self.k, self.level, spec, self.part, true)
    }

    /// This image without its size-1 axes: all but ``y`` / ``x``, or those in *axes*.
    #[pyo3(signature = (axes=None))]
    fn squeeze(&self, py: Python<'_>, axes: Option<&Bound<'_, PyAny>>) -> PyResult<Py<Image>> {
        let before = self.spec.squeeze.clone();
        let asked = match axes {
            Some(a) if a.is_truthy()? => a.clone(),
            _ => PyBool::new(py, true).to_owned().into_any(),
        };
        let samples = PyString::new(py, &self.spec.samples).into_any();
        let mut now = Spec::of(&py.None().into_bound(py), &samples, &asked, &self.spec.lam)?.squeeze;
        if before != "no" && before != now {
            now = if before == "all" || now == "all" {
                "all".to_string()
            } else {
                let mut seen = String::new();
                for c in before.chars().chain(now.chars()) {
                    if !seen.contains(c) {
                        seen.push(c);
                    }
                }
                seen
            };
        }
        let spec = Spec { squeeze: now, ..self.spec.clone() };
        Image::create(self.h.bind(py), self.k, self.level, spec, self.part, true)
    }

    /// ``micro_reader.read_many``, here too (dyna looks for it on its sources' type).
    #[staticmethod]
    #[pyo3(name = "read_many")]
    fn read_many_here(py: Python<'_>, requests: &Bound<'_, PyAny>) -> PyResult<()> { read_many(py, requests) }

    /// This image is unusable afterwards; the file's other images stay readable.
    fn close(&self) { self.state.lock().unwrap().closed_self = true; }

    fn __getattr__<'py>(slf: &Bound<'py, Self>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let image = slf.get();
        // the Python route's DICOM image's role and own metadata, until image roles are
        // public (Workplan MR2)
        if name == "_role" {
            return Ok(image.info.role.as_deref().map_or_else(|| py.None().into_bound(py),
                                                             |r| PyString::new(py, r).into_any()));
        }
        // the Python route's position label (naming's ``_label``: MetaMorph, ND2)
        if name == "_label" {
            return Ok(image.info.label.as_deref().map_or_else(|| py.None().into_bound(py),
                                                              |r| PyString::new(py, r).into_any()));
        }
        if name == "_extra" {
            let md = image.metadata_json(py)?;
            return Ok(match md.get("extra") {
                Some(extra) => json_py(py, extra)?,
                None => PyDict::new(py).into_any(),
            });
        }
        if !name.starts_with('_') {
            let facts = image.facts(py)?;
            if name == "tiles" {
                if let Some(found) = facts.get_item("tiles")? {
                    return Ok(image.mosaic_tiles(py, &found)?.into_any());
                }
            }
            if name == "tile_position" && facts.contains(name)? {
                warn_as(py, &py.get_type::<PyDeprecationWarning>(),
                        "LifImage.tile_position is deprecated: use image.metadata.position")?;
            }
            if let Some(found) = facts.get_item(name)? {
                return Ok(found);
            }
            if name == "read_region" && facts.contains("origin")? && !facts.contains("tiles")? {
                return slf.getattr("_read_region");
            }
            if image.is_presented() {
                return Self::source(image, py)?.bind(py).getattr(name);
            }
        }
        Err(PyAttributeError::new_err(format!("'Image' object has no attribute {}", pyrepr(py, name))))
    }

    fn __dir__<'py>(slf: &Bound<'py, Self>) -> PyResult<Vec<String>> {
        let py = slf.py();
        let image = slf.get();
        let base = py.import("builtins")?.getattr("object")?.getattr("__dir__")?.call1((slf,))?;
        let mut names: std::collections::BTreeSet<String> = base.try_iter()?.map(|n| n?.extract()).collect::<PyResult<_>>()?;
        if image.is_presented() {
            let source = Self::source(image, py)?;
            for n in source.bind(py).dir()?.iter() {
                let n: String = n.extract()?;
                if !n.starts_with('_') {
                    names.insert(n);
                }
            }
        } else {
            names.remove("source");
        }
        let facts = image.facts(py)?;
        for (n, _) in facts.iter() {
            names.insert(n.extract()?);
        }
        if facts.contains("origin")? && !facts.contains("tiles")? {
            names.insert("read_region".into());
        }
        Ok(names.into_iter().collect())
    }

    /// A rectangle in the file's own pixel coordinates (from ``origin``), composed from the
    /// image's tiles; parts outside the image are background (0). *planes* select the
    /// other axes like ``read``. Keywords only.
    #[pyo3(signature = (*args, y=None, x=None, height=None, width=None, **planes))]
    #[allow(clippy::too_many_arguments)]
    fn _read_region<'py>(slf: &Bound<'py, Self>, args: &Bound<'py, PyTuple>, y: Option<&Bound<'py, PyAny>>,
                         x: Option<&Bound<'py, PyAny>>, height: Option<&Bound<'py, PyAny>>,
                         width: Option<&Bound<'py, PyAny>>, planes: Option<&Bound<'py, PyDict>>)
                         -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let image = slf.get();
        image.check(py)?;
        let given = [y, x, height, width];
        if !args.is_empty() || given.iter().any(|v| v.is_none_or(|v| v.is_none())) {
            return Err(PyTypeError::new_err(
                "read_region takes keywords only: read_region(y=, x=, height=, width=, **planes) (micro-reader \
                 0.4.2; it took (x, y, width, height) by position before)"));
        }
        let [y, x, height, width] = given.map(|v| v.unwrap());
        let (height_v, width_v) = (int_of(height)?, int_of(width)?);
        let b = image.handle().live(py)?.region_box(image.k, image.level, int_of(y)?, int_of(x)?, height_v, width_v)
            .map_err(fail)?;
        let ((y0, y1), (x0, x1), (ay, ax)) = (b.y, b.x, b.at);
        let reader: Bound<'py, PyAny> = if image.is_presented() {
            Self::source(image, py)?.into_bound(py).into_any()
        } else {
            slf.clone().into_any()
        };
        let kwargs = PyDict::new(py);
        if let Some(p) = planes {
            kwargs.update(p.as_mapping())?;
        }
        kwargs.set_item("y", PySlice::new(py, y0 as isize, y1 as isize, 1))?;
        kwargs.set_item("x", PySlice::new(py, x0 as isize, x1 as isize, 1))?;
        let inside = reader.call_method("read", (), Some(&kwargs))?;
        if ((y1 - y0) as i64, (x1 - x0) as i64) == (height_v, width_v) {
            return Ok(inside);
        }
        let axes: String = reader.getattr("axes")?.extract()?;
        let mut kept = Vec::new();
        for a in axes.chars() {
            let picked = match planes {
                Some(p) => p.get_item(a.to_string())?,
                None => None,
            };
            if !picked.is_some_and(|v| v.is_instance_of::<PyInt>() || is_numpy_integer(&v)) {
                kept.push(a);
            }
        }
        let (iy, ix) = (kept.iter().position(|&a| a == 'y'), kept.iter().position(|&a| a == 'x'));
        let (Some(iy), Some(ix)) = (iy, ix) else {
            return Err(PyValueError::new_err("read_region: the image has no y and x axes left"));
        };
        let shape = PyList::new(py, inside.getattr("shape")?.try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
        shape.set_item(iy, height)?;
        shape.set_item(ix, width)?;
        let out = numpy(py)?.getattr("zeros")?.call1((shape, inside.getattr("dtype")?))?;
        let mut index: Vec<Bound<'py, PySlice>> = (0..kept.len()).map(|_| PySlice::full(py)).collect();
        index[iy] = PySlice::new(py, ay as isize, (ay + y1 - y0) as isize, 1);
        index[ix] = PySlice::new(py, ax as isize, (ax + x1 - x0) as isize, 1);
        out.set_item(PyTuple::new(py, index)?, inside)?;
        Ok(out)
    }

    /// Deprecated since 0.4.0, too near ``is_pyramidal`` in name: ``level == 0``.
    #[getter]
    fn is_pyramid(slf: &Bound<'_, Self>) -> PyResult<bool> {
        let py = slf.py();
        warn_as(py, &py.get_type::<PyDeprecationWarning>(),
                "Image.is_pyramid is deprecated: it means level 0, also for an image without lower levels. Use \
                 image.level == 0; image.is_pyramidal says whether the file stores lower levels")?;
        Ok(Self::resolutions(slf)?.get_item(0)?.is(slf))
    }

    /// Deprecated since 0.5.1: the level-0 image of this image's pyramid.
    #[getter]
    fn pyramid<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        warn_as(py, &py.get_type::<PyDeprecationWarning>(),
                "Image.pyramid is deprecated: it is the level-0 image, not the whole pyramid. Use \
                 image.resolutions[0]; image.level == 0 checks for level 0")?;
        Self::resolutions(slf)?.get_item(0)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let unit = match &self.read_unit {
            None => "any rectangle".to_string(),
            Some(u) => format!("unit {}", tuple_str(py, u)?),
        };
        let own = if self.is_presented() {
            let source = Self::source(self, py)?;
            format!(" of {}", pyrepr(py, &source.get().axes))
        } else {
            String::new()
        };
        Ok(format!("<micro_reader.Image {} index={} axes={} shape={} dtype={} ({unit}){own}>",
                   pyrepr(py, &self.name_text()), self.index.lock().unwrap().bind(py).str()?, pyrepr(py, &self.axes),
                   tuple_str(py, &self.shape)?, self.dtype.bind(py).str()?))
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.h)?;
        visit.call(&self.dtype)?;
        visit.call(&self.stats)?;
        if let Ok(index) = self.index.try_lock() {
            visit.call(&*index)?;
        }
        if let Ok(state) = self.state.try_lock() {
            if let Some(v) = &state.metadata { visit.call(v)?; }
            if let Some(v) = &state.resolutions { visit.call(v)?; }
            if let Some(v) = &state.parts { visit.call(v)?; }
            if let Some(v) = &state.whole { visit.call(v)?; }
            if let Some(v) = &state.facts { visit.call(v)?; }
            if let Some(v) = &state.tiles { visit.call(v)?; }
        }
        Ok(())
    }

    fn __clear__(&self) {
        if let Ok(mut state) = self.state.try_lock() {
            state.metadata = None;
            state.resolutions = None;
            state.parts = None;
            state.whole = None;
            state.facts = None;
            state.tiles = None;
        }
    }
}

// -- a file -------------------------------------------------------------------------------

/// An opened file: its images, the backend that reads them and the format variant it is.
// No ``dict`` here (nor on Image): CPython 3.11 makes the instance dict of a type with a
// ``tp_dictoffset`` inside ``object.__new__``, and that crashed the garbage collector. The
// attributes live in ``attrs`` instead, reached through ``__getattr__``/``__setattr__``.
#[pyclass(frozen, weakref, module = "micro_reader", name = "File")]
pub struct File {
    h: Py<Handle>,
    /// the attributes: path, opened, backend, format, images, plates, the format's facts and
    /// whatever the caller sets
    attrs: Py<PyDict>,
    /// the presentation the images are opened with: the outline and the transformations
    /// are over the axes it gives them
    spec: Spec,
    /// (the images it was built over, the collection tree): ``collection``
    tree: Mutex<Option<Py<PyTuple>>>,
    has_tree: bool,
    path: String,
    backend: &'static str,
}

fn key_of(info: &ImageInfo) -> Vec<(&'static str, i64)> {
    info.index.iter().filter(|(n, _)| *n != "resolution").cloned().collect()
}

impl File {
    fn create<'py>(h: &Bound<'py, Handle>, spec: Option<Spec>) -> PyResult<Bound<'py, File>> {
        let py = h.py();
        let hd = h.get();
        let file = &hd.file;
        let mut images: Vec<Option<Bound<'py, PyAny>>> = Vec::with_capacity(file.images().len());
        let mut bases: HashMap<Vec<(&'static str, i64)>, Py<Image>> = HashMap::new();
        let mut levels = Vec::new();
        for (k, info) in file.images().iter().enumerate() {
            let r = if hd.all_levels {
                info.index.iter().find(|(n, _)| *n == "resolution").map_or(0, |(_, v)| *v)
            } else {
                0
            };
            if r != 0 {
                images.push(None);
                levels.push((k, r));
                continue;
            }
            let image = match &spec {
                None => Handle::native(h, k, 0, None)?,
                Some(s) => as_opened(h, k, s)?,
            };
            images.push(Some(image.clone_ref(py).into_bound(py).into_any()));
            bases.insert(key_of(info), image);
        }
        for (k, r) in levels {
            let base = bases.get(&key_of(&file.images()[k]))
                .ok_or_else(|| PyKeyError::new_err(format!("no full-resolution image for image {k}")))?;
            images[k] = Some(Image::resolutions(base.bind(py))?.get_item(r as usize)?);
        }
        let images = PyList::new(py, images.into_iter().map(|i| i.unwrap()))?;
        let has_tree = file.collection().is_ok();
        let attrs = PyDict::new(py);
        let out = Bound::new(py, File {
            h: h.clone().unbind(), attrs: attrs.clone().unbind(), spec: spec.unwrap_or_else(|| hd.native_spec()),
            tree: Mutex::new(None), has_tree, path: file.path().to_string_lossy().into_owned(), backend: file.backend(),
        })?;
        attrs.set_item("path", &out.get().path)?;
        attrs.set_item("opened", file.opened().to_string_lossy().into_owned())?;
        attrs.set_item("backend", file.backend())?;
        attrs.set_item("format", file.format())?;
        attrs.set_item("images", &images)?;
        let plates = Self::make_plates(&out, &images)?;
        attrs.set_item("plates", plates)?;
        // the format's own attributes: a CZI file's damage report, an HDF5 layout's link
        // files, the companion a member opened alone took its metadata from
        if let Value::Object(facts) = micro_reader::json::file_facts(&file.file_facts()) {
            for (name, value) in &facts {
                attrs.set_item(name.as_str(), json_py(py, value)?)?;
            }
        }
        Ok(out)
    }

    fn make_plates<'py>(slf: &Bound<'py, File>, images: &Bound<'py, PyList>) -> PyResult<Bound<'py, PyList>> {
        let py = slf.py();
        let file = &slf.get().h.get().file;
        let out = PyList::empty(py);
        for (p, plate) in file.plates().iter().enumerate() {
            let mut wells = Vec::new();
            for (w, well) in plate.wells.iter().enumerate() {
                let mut fields = Vec::new();
                for (f, members) in file.well_fields(p, w) {
                    let held: Vec<Bound<'py, PyAny>> = members.iter().map(|&k| images.get_item(k)).collect::<PyResult<_>>()?;
                    let field = Field::build(py, f.into_pyobject(py)?.into_any().unbind(), PyTuple::new(py, held)?.into_any().unbind());
                    fields.push(Bound::new(py, field)?);
                }
                let built = Well::build(py, well.row.into_pyobject(py)?.into_any().unbind(),
                                        well.column.into_pyobject(py)?.into_any().unbind(),
                                        PyString::new(py, &well.name).into_any().unbind(),
                                        PyTuple::new(py, &fields)?.into_any().unbind());
                let built = Bound::new(py, built)?;
                for field in &fields {
                    field.call_method1("_set_parent", (&built,))?;
                }
                wells.push(built);
            }
            let acquisitions: Vec<Bound<'py, Acquisition>> = plate.acquisitions.iter()
                .map(|a| Bound::new(py, Acquisition::build(a.id.into_pyobject(py)?.into_any().unbind(),
                                                           PyString::new(py, &a.name).into_any().unbind())))
                .collect::<PyResult<_>>()?;
            let built = Plate::build(py, PyString::new(py, &plate.name).into_any().unbind(),
                                     PyTuple::new(py, &plate.row_names)?.into_any().unbind(),
                                     PyTuple::new(py, &plate.column_names)?.into_any().unbind(),
                                     PyTuple::new(py, &wells)?.into_any().unbind(),
                                     PyTuple::new(py, &acquisitions)?.into_any().unbind());
            let built = Bound::new(py, built)?;
            built.call_method1("_set_parent", (slf,))?;
            for well in &wells {
                well.call_method1("_set_parent", (&built,))?;
            }
            out.append(built)?;
        }
        Ok(out)
    }

    fn images_of<'py>(slf: &Bound<'py, Self>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        slf.getattr("images")?.try_iter()?.collect()
    }

    fn collection_node<'py>(py: Python<'py>, node: &Value, leaves: &[Bound<'py, PyAny>]) -> PyResult<Bound<'py, PyAny>> {
        let mut children = Vec::new();
        if let Value::Array(items) = &node["children"] {
            for c in items {
                children.push(match c.get("image").and_then(Value::as_u64) {
                    Some(i) => leaves.get(i as usize).cloned()
                        .ok_or_else(|| PyIndexError::new_err("list index out of range"))?,
                    None => Self::collection_node(py, c, leaves)?,
                });
            }
        }
        let built = Collection::build(py, json_py(py, &node["name"])?.unbind(), json_py(py, &node["kind"])?.unbind(),
                                      json_py(py, &node["index"])?.unbind(), PyTuple::new(py, children)?.into_any().unbind())?;
        Ok(Bound::new(py, built)?.into_any())
    }
}

/// ``select``'s values as the crate takes them (as ``ReaderFile.select``).
fn select_values(name: &str, values: Vec<Bound<'_, PyAny>>) -> PyResult<Vec<micro_reader::select::Value>> {
    use micro_reader::select::Value as V;
    let mut out = Vec::with_capacity(values.len());
    for v in values {
        let kind = v.get_type();
        let (type_name, module) = (kind.name()?.to_string(), kind.module()?.to_string());
        if ["Plate", "Well", "Field", "Acquisition"].contains(&type_name.as_str())
            && ["micro_reader", "ome_zarr_pyramid"].contains(&module.split('.').next().unwrap_or("")) {
            return Err(PyTypeError::new_err(format!(
                "select({name}=...): a {type_name} object is no index value; give its index \
                 (well=plate.well_index('C3')) or its name (well='C3')")));
        }
        out.push(if v.is_none() {
            V::Missing
        } else if let Ok(s) = v.cast::<PyString>() {
            V::Name(s.to_string())
        } else if let Ok(s) = v.cast::<PySlice>() {
            let get = |a: &str| -> PyResult<Option<i64>> {
                let x = s.getattr(a)?;
                if x.is_none() { Ok(None) } else { x.extract().map(Some) }
            };
            V::Span { start: get("start")?, stop: get("stop")?, step: get("step")? }
        } else {
            V::Number(v.extract()?)
        });
    }
    Ok(out)
}

fn is_sequence(v: &Bound<'_, PyAny>) -> bool {
    v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() || v.is_instance_of::<PyRange>()
        || v.is_instance_of::<PySet>() || v.is_instance_of::<PyFrozenSet>()
}

#[pymethods]
impl File {
    #[classattr] fn kind() -> &'static str { "file" }
    #[classattr] fn parent(py: Python<'_>) -> Py<PyAny> { py.None() }
    /// outline lines shown by ``repr``; ``outline()`` shows all
    #[classattr] #[allow(non_snake_case)] fn REPR_LINES() -> usize { 6 }

    fn __dir__(slf: &Bound<'_, Self>) -> PyResult<Vec<String>> {
        let py = slf.py();
        let base = py.import("builtins")?.getattr("object")?.getattr("__dir__")?.call1((slf,))?;
        let mut names: std::collections::BTreeSet<String> = base.try_iter()?.map(|n| n?.extract()).collect::<PyResult<_>>()?;
        if slf.get().backend == "czi" {
            names.insert("canvas".into());
        }
        Ok(names.into_iter().collect())
    }

    /// The attributes, as an instance ``__dict__`` would hold them (``vars(f)``, ``dir(f)``).
    #[getter]
    fn __dict__(&self, py: Python<'_>) -> Py<PyDict> { self.attrs.clone_ref(py) }

    fn __setattr__(slf: &Bound<'_, Self>, name: &Bound<'_, PyString>, value: Bound<'_, PyAny>) -> PyResult<()> {
        // a property with a setter (``_tree``) takes the value itself, as with an instance dict
        if let Ok(found) = slf.get_type().getattr(name) {
            if found.get_type().hasattr("__set__")? {
                return found.call_method1("__set__", (slf, value)).map(|_| ());
            }
        }
        slf.get().attrs.bind(slf.py()).set_item(name, value)
    }

    fn __delattr__(slf: &Bound<'_, Self>, name: &Bound<'_, PyString>) -> PyResult<()> {
        let attrs = slf.get().attrs.bind(slf.py());
        if attrs.contains(name)? {
            return attrs.del_item(name);
        }
        if let Ok(found) = slf.get_type().getattr(name) {
            if found.get_type().hasattr("__delete__")? {
                return found.call_method1("__delete__", (slf,)).map(|_| ());
            }
        }
        Err(PyAttributeError::new_err(format!("'File' object has no attribute {}", pyrepr(slf.py(), &name.to_cow()?))))
    }

    fn __getattr__<'py>(slf: &Bound<'py, Self>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        // a CZI's damage report as it is now: a read can find damage after open (a large
        // file is checked on a sample at open, and each subblock when it is read)
        if name == "damage" {
            if let Value::Object(facts) = micro_reader::json::file_facts(&slf.get().h.get().file.file_facts()) {
                if let Some(damage) = facts.get("damage") {
                    return json_py(slf.py(), damage);
                }
            }
        }
        if let Some(found) = slf.get().attrs.bind(slf.py()).get_item(name)? {
            return Ok(found);
        }
        if name == "canvas" && slf.get().backend == "czi" {
            return slf.getattr("_canvas");
        }
        Err(PyAttributeError::new_err(match name {
            "wells" | "rows" | "columns" => format!("a file holds plates: f.plates[p].{name}"),
            "fields" => "a file holds plates: f.plates[p].wells[w].fields".to_string(),
            _ => format!("'File' object has no attribute {}", pyrepr(slf.py(), name)),
        }))
    }

    /// Every image's index, in the order of ``images``.
    #[getter]
    fn indices<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        let indices: Vec<Bound<'py, PyAny>> = Self::images_of(slf)?.iter().map(|im| im.getattr("index")).collect::<PyResult<_>>()?;
        PyList::new(slf.py(), indices)
    }

    /// The widest range of each index in the file (how many distinct values).
    #[getter]
    fn index_range<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (name, n) in self.h.get().file.index_range() {
            out.set_item(name, n)?;
        }
        Ok(out)
    }

    /// The images whose index matches, e.g. ``select(series=1, view=0)``: lists, ranges,
    /// slices, a plate's places by position or name.
    #[pyo3(signature = (**index))]
    fn select<'py>(slf: &Bound<'py, Self>, index: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyList>> {
        let py = slf.py();
        let mut names: Vec<String> = Vec::new();
        let mut converted = Vec::new();
        if let Some(index) = index {
            for (name, value) in index.iter() {
                let name: String = name.extract()?;
                let values: Vec<Bound<'py, PyAny>> = if is_sequence(&value) {
                    value.try_iter()?.collect::<PyResult<_>>()?
                } else {
                    vec![value]
                };
                converted.push(select_values(&name, values)?);
                names.push(name);
            }
        }
        let wanted: Vec<(&str, Vec<micro_reader::select::Value>)> = names.iter().map(String::as_str).zip(converted).collect();
        let found = slf.get().h.get().live(py)?.select(&wanted).map_err(fail)?;
        let images = slf.getattr("images")?;
        let picked: Vec<Bound<'py, PyAny>> = found.into_iter().map(|k| images.get_item(k)).collect::<PyResult<_>>()?;
        PyList::new(py, picked)
    }

    /// The shared coordinate systems the file's positions are in.
    #[getter]
    fn coordinate_systems<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let systems: Vec<Bound<'py, CoordinateSystem>> = self.h.get().file.coordinate_systems().iter()
            .map(|s| Bound::new(py, CoordinateSystem::declared(py, &s.id, &s.name, s.estimated)?))
            .collect::<PyResult<_>>()?;
        PyTuple::new(py, systems)
    }

    /// The edges of the file's transformation graph other than positions.
    #[getter]
    fn coordinate_transformations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let file = self.h.get().live(py)?;
        let p = self.spec.presentation()?;
        say(py, file.transformation_warnings_as(&p).iter().map(|w| (w.category.python_name(), w.text.clone())))?;
        let listed = micro_reader::json::transformations(file, &file.coordinate_transformations_as(&p));
        let end = |e: &Value| -> PyResult<Bound<'py, PyAny>> {
            if let Some(system) = e.get("system") {
                return json_py(py, system);
            }
            let mut pairs = Vec::new();
            if let Some(Value::Array(key)) = e.get("key") {
                for pair in key {
                    pairs.push(PyTuple::new(py, [json_py(py, &pair[0])?, json_py(py, &pair[1])?])?);
                }
            }
            Ok(PyTuple::new(py, pairs)?.into_any())
        };
        let mut out = Vec::new();
        if let Value::Array(items) = &listed {
            for t in items {
                let built = Transformation::build(py, json_py(py, &t["type"])?.unbind(), end(&t["input"])?.unbind(),
                                                  end(&t["output"])?.unbind(), json_py(py, &t["params"])?.unbind())?;
                out.push(Bound::new(py, built)?);
            }
        }
        PyTuple::new(py, out)
    }

    /// The tree of what contains what: a root named after the file, holding plate > well >
    /// field or series, each holding its full-resolution images (the objects of
    /// ``images``). Built by the crate on first access, and again when ``images`` changed.
    #[getter]
    fn collection<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let me = slf.get();
        let images = PyTuple::new(py, Self::images_of(slf)?)?;
        let cached = me.tree.lock().unwrap().as_ref().map(|t| t.clone_ref(py));
        if let Some(t) = cached {
            let t = t.bind(py);
            if t.get_item(0)?.eq(&images)? {     // identity: Image has no __eq__
                return t.get_item(1);
            }
        }
        let tree = if !me.has_tree {
            py.None().into_bound(py)
        } else {
            let mut leaves = Vec::new();
            let mut indices: Vec<Vec<(String, i64)>> = Vec::new();
            for im in images.iter() {
                let index = im.getattr("index")?;
                let index = index.cast::<PyDict>()?;
                let r = index.get_item("resolution")?;
                if r.is_none_or(|r| r.eq(0).unwrap_or(false)) {
                    indices.push(index.iter().map(|(k, v)| Ok((k.extract()?, int_of(&v)?))).collect::<PyResult<_>>()?);
                    leaves.push(im);
                }
            }
            let file = me.h.get().live(py)?;
            let listed = py.detach(|| file.collection_of(&indices)).map_err(fail)?;
            Self::collection_node(py, &micro_reader::json::collection(&listed), &leaves)?
        };
        *me.tree.lock().unwrap() = Some(PyTuple::new(py, [images.into_any(), tree.clone()])?.unbind());
        Ok(tree)
    }

    /// The cached (images, tree) of ``collection``; None builds it again.
    #[getter]
    fn _tree(&self, py: Python<'_>) -> Option<Py<PyTuple>> { self.tree.lock().unwrap().as_ref().map(|t| t.clone_ref(py)) }

    #[setter(_tree)]
    fn set_tree_cache(&self, value: Option<Py<PyTuple>>) { *self.tree.lock().unwrap() = value; }

    fn _member_files(&self) -> std::collections::HashSet<String> {
        self.h.get().file.member_files().iter().map(|p| p.to_string_lossy().into_owned()).collect()
    }

    fn _side_files(&self) -> std::collections::HashSet<String> {
        self.h.get().file.side_files().iter().map(|p| p.to_string_lossy().into_owned()).collect()
    }

    /// The member files of a set kept parsed or open now (the crate's ``open_members``).
    fn _open_members(&self) -> usize { self.h.get().file.open_members() }

    /// Every image this file gave out, each once: ``images``, their levels and parts (an
    /// image presented anew counts as the image it shows).
    fn _every_image<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        let py = slf.py();
        let out = PyList::empty(py);
        let mut seen = std::collections::HashSet::new();
        let mut todo: Vec<Bound<'py, PyAny>> = Vec::new();
        for image in Self::images_of(slf)?.into_iter().rev() {
            let shown = match image.getattr("source") {
                Ok(s) => s,
                Err(e) if e.is_instance_of::<PyAttributeError>(py) => image,
                Err(e) => return Err(e),
            };
            todo.push(shown);
        }
        while let Some(image) = todo.pop() {
            if !seen.insert(image.as_ptr() as usize) {
                continue;
            }
            out.append(&image)?;
            let mut more: Vec<Bound<'py, PyAny>> = image.getattr("resolutions")?.try_iter()?.collect::<PyResult<_>>()?;
            more.extend(image.getattr("parts")?.try_iter()?.collect::<PyResult<Vec<_>>>()?);
            for m in more.into_iter().rev() {
                if !seen.contains(&(m.as_ptr() as usize)) {
                    todo.push(m);
                }
            }
        }
        Ok(out)
    }

    /// For a file set: open every member file once and check that it fits its index; the
    /// number checked (``CorruptFileError`` names those that do not).
    fn check_members(&self, py: Python<'_>) -> PyResult<usize> {
        let file = self.h.get().live(py)?;
        py.detach(|| file.check_members()).map_err(fail)
    }

    /// The file's structure: its plates, wells and fields, or its series.
    fn outline(&self, py: Python<'_>) -> PyResult<String> {
        let file = self.h.get().live(py)?;
        let p = self.spec.presentation()?;
        py.detach(|| file.outline_as(&p)).map_err(fail)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let h = self.h.get();
        if h.is_closed() {
            return Ok(format!("<micro_reader.File {} backend={} closed>", pyrepr(py, &self.path), pyrepr(py, self.backend)));
        }
        let p = self.spec.presentation()?;
        Ok(py.detach(|| h.file.summary_as(&p)))
    }

    /// Close the file: reading any of its images afterwards raises ``ValueError``.
    fn close(&self, py: Python<'_>) { self.h.get().close(py); }

    fn __enter__(slf: Py<Self>) -> Py<Self> { slf }

    #[pyo3(signature = (*_exc))]
    fn __exit__(&self, py: Python<'_>, _exc: &Bound<'_, PyTuple>) { self.h.get().close(py); }

    /// ``canvas`` (a CZI file only): the file's series composed on one canvas
    /// (``rotation=`` / ``view=`` ... pick one frame where the file has several): an image
    /// as the format has it.
    #[pyo3(signature = (**key))]
    fn _canvas<'py>(&self, py: Python<'py>, key: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        let mut pairs: Vec<(String, i64)> = Vec::new();
        if let Some(key) = key {
            for (k, v) in key.iter() {
                pairs.push((k.extract()?, int_of(&v)?));
            }
        }
        let file = self.h.get().live(py)?;
        let key: Vec<(&str, i64)> = pairs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let canvas = py.detach(|| file.canvas(&key)).map_err(fail)?;
        let h = Bound::new(py, Handle::new(canvas, false, "axis", None))?;
        File::create(&h, None)?.getattr("images")?.get_item(0)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.h)?;
        visit.call(&self.attrs)?;
        if let Ok(tree) = self.tree.try_lock() {
            if let Some(t) = tree.as_ref() {
                visit.call(t)?;
            }
        }
        Ok(())
    }

    fn __clear__(&self, py: Python<'_>) {
        // empties the attributes (as tp_clear empties an instance dict) to break cycles
        // through them
        self.attrs.bind(py).clear();
        if let Ok(mut tree) = self.tree.try_lock() {
            tree.take();
        }
    }
}

// -- open, group_files, read_many ---------------------------------------------------------

fn d_keep() -> Py<PyAny> { Python::attach(|py| PyString::new(py, "keep").into_any().unbind()) }
fn d_separate() -> Py<PyAny> { Python::attach(|py| PyString::new(py, "separate").into_any().unbind()) }
fn d_base() -> Py<PyAny> { Python::attach(|py| PyString::new(py, "base").into_any().unbind()) }
fn d_canonical() -> Py<PyAny> { Python::attach(|py| PyString::new(py, "canonical").into_any().unbind()) }
fn d_channels() -> Py<PyAny> { Python::attach(|py| PyString::new(py, "channels").into_any().unbind()) }
fn d_true() -> Py<PyAny> { Python::attach(|py| PyBool::new(py, true).to_owned().into_any().unbind()) }
fn d_false() -> Py<PyAny> { Python::attach(|py| PyBool::new(py, false).to_owned().into_any().unbind()) }

fn fspath(path: &Bound<'_, PyAny>) -> PyResult<String> {
    path.py().import("os")?.getattr("fspath")?.call1((path,))?.extract()
}

/// Open *path* with the format reader that recognises it (or the one named): micro-reader's
/// ``open``, read by the crate.
#[pyfunction]
#[pyo3(signature = (path, backend=None, *, tiles=d_separate(), resolutions=d_base(), rename=None, plates=d_true(),
                    multifile=d_true(), independent_files=d_false(), axes=d_canonical(), samples=d_channels(),
                    squeeze=d_false()))]
#[allow(clippy::too_many_arguments)]
fn open<'py>(py: Python<'py>, path: &Bound<'py, PyAny>, backend: Option<String>, tiles: Py<PyAny>, resolutions: Py<PyAny>,
             rename: Option<&Bound<'py, PyAny>>, plates: Py<PyAny>, multifile: Py<PyAny>, independent_files: Py<PyAny>,
             axes: Py<PyAny>,
             samples: Py<PyAny>, squeeze: Py<PyAny>) -> PyResult<Bound<'py, File>> {
    let tiles = tiles.into_bound(py);
    let mut tiles_name = tiles.extract::<String>().ok();
    if tiles_name.as_deref() == Some("stitched") {
        warn_as(py, &py.get_type::<PyDeprecationWarning>(),
                "tiles='stitched' is deprecated: use tiles='mosaic' (the tiles are placed at their stored positions, \
                 not stitched)")?;
        tiles_name = Some("mosaic".into());
    }
    let Some(tiles_name) = tiles_name.filter(|t| TILE_POLICIES.contains(&t.as_str())) else {
        return Err(PyValueError::new_err(format!("tiles={}: one of ('separate', 'mosaic')", tiles.repr()?)));
    };
    let resolutions = resolutions.into_bound(py);
    let Some(resolutions_name) = resolutions.extract::<String>().ok().filter(|r| RESOLUTION_POLICIES.contains(&r.as_str())) else {
        return Err(PyValueError::new_err(format!("resolutions={}: one of ('base', 'all')", resolutions.repr()?)));
    };
    let rename = match rename {
        Some(r) if !r.is_none() => {
            if !r.is_instance_of::<PyDict>() {
                return Err(PyTypeError::new_err(format!(
                    "rename={}: a dict from index to axis, such as {{'sequence': 'z'}}", r.repr()?)));
            }
            r.cast::<PyDict>()?.iter().map(|(k, v)| Ok((k.str()?.to_string(), v.str()?.to_string())))
                .collect::<PyResult<Vec<_>>>()?
        }
        _ => Vec::new(),
    };
    // one choice for the whole file: an axis l with native axes or axes that name l, else
    // the bands along c
    let axes = axes.into_bound(py);
    let asked = if axes.is_none() { String::new() } else { axes.str()?.to_string().to_lowercase() };
    let lam = if asked.is_empty() || asked == "native" || asked.replace("canonical", "").contains('l') { "axis" } else { "c" };
    let spec = Spec::of(&axes, samples.bind(py), squeeze.bind(py), lam)?;
    let path = fspath(path)?;
    let (plates, multifile) = (plates.bind(py).is_truthy()?, multifile.bind(py).is_truthy()?);
    let independent_files = independent_files.bind(py).is_truthy()?;
    let all = resolutions_name == "all";
    let options = micro_reader::OpenOptions { mosaic: tiles_name == "mosaic", rename: rename.clone(), multifile,
                                              independent_files, plates,
                                              backend: backend.clone(), all_resolutions: all };
    let reader = Reader::with_engine(micro_reader::settings::engine(), micro_reader::settings::decode_threads());
    let file = py.detach(|| reader.open_with(&path, options)).map_err(fail)?;
    let reopen = Reopen { path, backend, rename, multifile, independent_files, plates };
    let h = Bound::new(py, Handle::new(file, all, lam, Some(reopen)))?;
    say(py, h.get().file.warnings().iter().map(|w| (w.category.python_name(), w.text.clone())))?;
    let native = h.get().native_spec();
    File::create(&h, if spec == native { None } else { Some(spec) })
}

/// Group *paths* (files, or folders, walked down) into the images they make.
#[pyfunction]
#[pyo3(signature = (paths, plates=d_true()))]
fn group_files<'py>(py: Python<'py>, paths: &Bound<'py, PyAny>, plates: Py<PyAny>) -> PyResult<Bound<'py, Grouping>> {
    let single = paths.is_instance_of::<PyString>() || paths.hasattr("__fspath__")?;
    let given: Vec<String> = if single {
        vec![fspath(paths)?]
    } else {
        paths.try_iter()?.map(|p| fspath(&p?)).collect::<PyResult<_>>()?
    };
    let plates = plates.bind(py).is_truthy()?;
    let reader = Reader::with_engine(micro_reader::settings::engine(), micro_reader::settings::decode_threads());
    let found = py.detach(|| reader.group_files(&given, plates)).map_err(fail)?;
    let found = micro_reader::json::grouping(&found);
    if let Some(Value::Array(said)) = found.get("warnings") {
        for text in said {
            warn_as(py, &py.get_type::<PyUserWarning>(), text.as_str().unwrap_or(""))?;
        }
    }
    let file_group = py.import("micro_reader_core")?.getattr("FileGroup")?;
    let mut groups = Vec::new();
    if let Some(Value::Array(items)) = found.get("groups") {
        for g in items {
            let kwargs = PyDict::new(py);
            for name in ["kind", "main", "expected", "format"] {
                kwargs.set_item(name, json_py(py, &g[name])?)?;
            }
            let as_tuple = |v: &Value| -> PyResult<Bound<'py, PyTuple>> {
                PyTuple::new(py, json_py(py, v)?.try_iter()?.collect::<PyResult<Vec<_>>>()?)
            };
            kwargs.set_item("parts", as_tuple(&g["parts"])?)?;
            kwargs.set_item("members", PyFrozenSet::new(py, as_tuple(&g["members"])?.iter())?)?;
            kwargs.set_item("notes", as_tuple(&g["notes"])?)?;
            groups.push(file_group.call((), Some(&kwargs))?);
        }
    }
    let singles = json_py(py, &found["singles"])?;
    Bound::new(py, Grouping::build(PyList::new(py, groups)?.into_any().unbind(), singles.unbind()))
}

static JOINT_READS: AtomicUsize = AtomicUsize::new(0);

/// How often ``read_many`` read regions together in the crate (one call for all of them).
#[pyfunction]
fn _joint_reads() -> usize { JOINT_READS.load(Ordering::SeqCst) }

/// Read many images' regions in one go, each into its own array: *requests* are ``(image,
/// key, out)`` triples, ``out`` a writable NumPy array of the shape and dtype ``image[key]``
/// returns. Regions of images in the crate's own layout, unit steps, into C-contiguous
/// arrays are read together by the crate; any other is read as ``out[...] = image[key]``.
#[pyfunction]
fn read_many(py: Python<'_>, requests: &Bound<'_, PyAny>) -> PyResult<()> {
    let ndarray = numpy(py)?.getattr("ndarray")?;
    let mut together: Vec<(Py<Image>, Vec<(usize, usize)>, PyBuffer<u8>, u64)> = Vec::new();
    let mut alone = Vec::new();
    for request in requests.try_iter()? {
        let request = request?;
        let (image, key, out) = (request.get_item(0)?, request.get_item(1)?, request.get_item(2)?);
        if !out.is_instance(&ndarray)? {
            return Err(PyTypeError::new_err(format!("read_many: out must be a NumPy array, not {}", out.get_type().name()?)));
        }
        let flags = out.getattr("flags")?;
        if !flags.getattr("writeable")?.is_truthy()? {
            return Err(PyValueError::new_err("read_many: out is read-only"));
        }
        let (out_dtype, image_dtype) = (out.getattr("dtype")?, image.getattr("dtype")?);
        if out_dtype.ne(&image_dtype)? {
            return Err(PyValueError::new_err(format!("read_many: out has dtype {}; {} reads as {}", out_dtype.str()?,
                                                     image.getattr("name")?.repr()?, image_dtype.str()?)));
        }
        let shape: Vec<usize> = image.getattr("shape")?.extract()?;
        let n = api_index::normalise(&key, &shape)?;
        let wanted: Vec<usize> = n.spans.iter().zip(&n.steps).enumerate().filter(|(axis, _)| !n.squeeze.contains(axis))
            .map(|(_, ((a, b), s))| if b > a { (b - a).div_ceil(*s) } else { 0 }).collect();
        let out_shape: Vec<usize> = out.getattr("shape")?.extract()?;
        if out_shape != wanted {
            return Err(PyValueError::new_err(format!(
                "read_many: out has shape {}; {}[{}] reads as {}", out.getattr("shape")?.str()?,
                image.getattr("name")?.repr()?, key.repr()?, tuple_str(py, &wanted)?)));
        }
        let size: usize = out_shape.iter().product();
        let rust = image.cast::<Image>().ok().filter(|im| im.get().direct);
        match rust {
            Some(im) if n.steps.iter().all(|&s| s == 1) && flags.getattr("c_contiguous")?.is_truthy()? && size > 0 => {
                im.get().check(py)?;
                let requested = size as u64;
                together.push((im.clone().unbind(), n.spans, bytes_of(&out)?, requested));
            }
            _ => alone.push((image, key, out)),
        }
    }
    if !together.is_empty() {
        let mut files = Vec::with_capacity(together.len());
        for (im, _, _, _) in &together {
            files.push(im.get().handle().live(py)?);
        }
        let jobs: Vec<(usize, usize, Vec<(usize, usize)>, usize, usize)> = together.iter()
            .map(|(im, region, buf, _)| (im.get().k, im.get().level, region.clone(), buf.buf_ptr() as usize, buf.len_bytes()))
            .collect();
        let threads = micro_reader::settings::decode_threads();
        JOINT_READS.fetch_add(1, Ordering::SeqCst);
        let counts = py.detach(|| {
            let mut reqs: Vec<micro_reader::ReadRequest<'_>> = jobs.iter().zip(&files)
                .map(|((image, level, region, addr, len), file)| micro_reader::ReadRequest {
                    file, image: *image, level: *level, region: region.clone(),
                    out: unsafe { std::slice::from_raw_parts_mut(*addr as *mut u8, *len) }, decoded: 0,
                }).collect();
            micro_reader::read_many(&mut reqs, threads).map(|_| reqs.iter().map(|r| r.decoded).collect::<Vec<u64>>())
        }).map_err(fail)?;
        for ((im, _, _, requested), read) in together.iter().zip(counts) {
            im.get().stats.bind(py).borrow().record(*requested, read);
        }
    }
    for (image, key, out) in alone {
        out.set_item(py.Ellipsis(), image.get_item(key)?)?;
    }
    Ok(())
}

// -- the process-wide settings ------------------------------------------------------------

/// Bytes from an int, a float or a string such as "8GB" (binary units); a negative size
/// is refused unless *negative*.
fn size_of(limit: &Bound<'_, PyAny>, what: &str, negative: bool) -> PyResult<i128> {
    let ok_type = !limit.is_instance_of::<PyBool>()
        && (limit.is_instance_of::<PyInt>() || limit.is_instance_of::<pyo3::types::PyFloat>() || limit.is_instance_of::<PyString>());
    if !ok_type {
        return Err(PyTypeError::new_err(format!("{what}({}): bytes, or a string such as '8GB', or None", limit.repr()?)));
    }
    let size: i128 = if let Ok(text) = limit.cast::<PyString>() {
        match micro_reader::memory::parse_size(&text.to_string()) {
            Some(n) => n as i128,
            None => return Err(PyValueError::new_err(format!(
                "memory size {}: a number of bytes or e.g. '8GB'", limit.repr()?))),
        }
    } else {
        limit.py().get_type::<PyInt>().call1((limit,))?.extract()?
    };
    if size < 0 && !negative {
        return Err(PyValueError::new_err(format!(
            "{what}({}): a memory budget cannot be negative; give bytes or e.g. '8GB', or None for the default",
            limit.repr()?)));
    }
    Ok(size)
}

fn as_usize(size: i128) -> PyResult<usize> {
    usize::try_from(size).map_err(|_| pyo3::exceptions::PyOverflowError::new_err("the size does not fit in memory"))
}

/// The decoding memory budget of this process, in bytes.
#[pyfunction]
fn memory_limit() -> usize { micro_reader::memory::limit() }

/// Set the decoding memory budget (bytes or e.g. "8GB"); None restores the default (the
/// ``MICRO_READER_MEMORY_LIMIT`` environment variable, else a quarter of the memory). A
/// budget below the minimum (64 MB) is raised to it; a negative one is refused.
#[pyfunction]
#[pyo3(signature = (limit=None))]
fn set_memory_limit(limit: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    let size = match limit {
        Some(l) if !l.is_none() => Some(as_usize(size_of(l, "set_memory_limit", false)?)?),
        _ => None,
    };
    micro_reader::memory::set_limit(size);
    Ok(())
}

/// The number of decoding threads a read uses.
#[pyfunction]
fn decode_threads() -> usize { micro_reader::settings::decode_threads() }

/// Set the number of decoding threads (1: decode on the caller's thread); fewer than 1 is
/// refused. Files opened before keep the number they were opened with.
#[pyfunction]
fn set_decode_threads(n: &Bound<'_, PyAny>) -> PyResult<()> {
    let threads = int_of(n)?;
    if threads < 1 {
        return Err(PyValueError::new_err(format!(
            "set_decode_threads({}): at least 1 thread (1 decodes on the caller's thread)", n.repr()?)));
    }
    micro_reader::settings::set_decode_threads(threads).map_err(fail)
}

/// What the decoded-segment cache of this process may hold, in bytes.
#[pyfunction]
fn cache_limit() -> usize { micro_reader::settings::cache_limit() }

/// Set what the decoded-segment cache may hold (bytes or e.g. "512MB"; 0 keeps nothing);
/// None restores the default (the ``MICRO_READER_CACHE_LIMIT`` environment variable, else
/// 256 MB). Least recently used segments go at once if it holds more.
#[pyfunction]
#[pyo3(signature = (limit=None))]
fn set_cache_limit(limit: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    let size = match limit {
        Some(l) if !l.is_none() => Some(as_usize(size_of(l, "set_cache_limit", true)?.max(0))?),
        _ => None,
    };
    micro_reader::settings::set_cache_limit(size);
    Ok(())
}

/// What the decoded-segment cache of this process holds now, in bytes.
#[pyfunction]
fn cached_bytes() -> usize { micro_reader::settings::cached_bytes() }

/// Call *observer(image, metadata)* when an image of the Rust route reads its metadata for
/// the first time (the test suite's checks of the spatial invariants).
#[pyfunction]
fn _observe_metadata(observer: Py<PyAny>) { METADATA_OBSERVERS.lock().unwrap().push(observer); }

/// Stop calling *observer* (``_observe_metadata``).
#[pyfunction]
fn _unobserve_metadata(py: Python<'_>, observer: &Bound<'_, PyAny>) {
    METADATA_OBSERVERS.lock().unwrap().retain(|o| !o.bind(py).is(observer));
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_class::<Handle>()?;
    m.add_class::<Image>()?;
    m.add_class::<File>()?;
    image_types(py).append(py.get_type::<Image>())?;
    for f in [wrap_pyfunction!(open, m)?, wrap_pyfunction!(group_files, m)?, wrap_pyfunction!(read_many, m)?,
              wrap_pyfunction!(memory_limit, m)?, wrap_pyfunction!(set_memory_limit, m)?,
              wrap_pyfunction!(decode_threads, m)?, wrap_pyfunction!(set_decode_threads, m)?,
              wrap_pyfunction!(cache_limit, m)?, wrap_pyfunction!(set_cache_limit, m)?,
              wrap_pyfunction!(cached_bytes, m)?, wrap_pyfunction!(_joint_reads, m)?,
              wrap_pyfunction!(_observe_metadata, m)?, wrap_pyfunction!(_unobserve_metadata, m)?] {
        m.add_function(f)?;
    }
    Ok(())
}
