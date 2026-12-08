//! Plates (high-content screening) in Rust (docs/HCS.md): `Plate`, `Well`, `Field`,
//! `Acquisition` and a plate's rows / columns as a slicer, with the behaviour the Python
//! dataclasses had (see `api_values`). Navigation follows containment only:
//! ``plate.wells[i].fields[j].tiles[k]`` reaches the same ``Image`` objects as
//! ``File.images``; orthogonal indices are picked with ``select``.

use std::sync::Mutex;

use pyo3::exceptions::{PyAttributeError, PyIndexError, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::{PyTraverseError, PyVisit};
use pyo3::types::{PyBool, PyDict, PyFrozenSet, PyList, PyRange, PySet, PySlice, PyString, PyTuple};

use crate::api_values::{d_tuple, dc_reduce, dc_replace, dc_repr, dc_richcmp, tup};

/// The indices that say which image of a file an image is, outermost first.
pub const INDEX_NAMES: &[&str] = &["plate", "acquisition", "well", "field", "series", "tile", "rotation", "view",
    "illumination", "phase", "block", "emission", "excitation", "lifetime", "sequence", "part", "resolution"];
/// The indices of plates (docs/HCS.md), on every image of a plate.
pub const PLATE_INDICES: &[&str] = &["plate", "acquisition", "well", "field"];
/// The indices that are not frames of the image but dimensions sampled at the same points.
pub const SAMPLED_INDICES: &[&str] = &["illumination", "phase", "block", "emission", "excitation", "lifetime", "sequence"];
/// Indices that nest (docs/AXES.md); every other index is orthogonal.
const CONTAINMENT: &[&str] = &["plate", "well", "field", "series", "tile", "part", "resolution"];

/// How a place's name is compared: a well, row or column name in upper case with the
/// leading zeros of its number dropped ("B02", "b2" and "B2" are one well; "03" is column
/// "3"). Other places, and names that are not letters + a number, keep their spelling
/// (upper case for wells, rows and columns).
pub fn name_key<'py>(place: &str, name: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = name.py();
    if !matches!(place, "well" | "row" | "column") || !name.is_instance_of::<PyString>() {
        return Ok(name.clone());
    }
    let text = name.extract::<String>()?.trim().to_uppercase();
    let letters: String = text.chars().take_while(|c| c.is_ascii_uppercase()).collect();
    let rest = &text[letters.len()..];
    if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
        let number = rest.trim_start_matches('0');
        let number = if number.is_empty() { "0" } else { number };
        return Ok(PyString::new(py, &format!("{letters}{number}")).into_any());
    }
    Ok(PyString::new(py, &text).into_any())
}

/// What each level holds (decision C-19): accessors go down only.
fn below(kind: &str) -> &'static [&'static str] {
    match kind {
        "file" => &["plates"],
        "plate" => &["wells", "rows", "columns"],
        "well" => &["fields"],
        "field" => &["images", "tiles", "image"],
        _ => &[],
    }
}

fn above(name: &str) -> Option<&'static str> {
    Some(match name {
        "wells" => "plate",
        "fields" => "well",
        "images" | "tiles" => "field",
        "plates" => "file",
        "rows" | "columns" => "plate",
        _ => return None,
    })
}

/// ``AttributeError`` for an accessor of another level (``well.plates``), naming the way:
/// what the object holds, and its ``parent`` going up.
pub fn wrong_level(type_name: &str, kind: &str, name: &str) -> PyErr {
    match above(name) {
        Some(up) if !name.starts_with("__") => {
            let holds: Vec<String> = below(kind).iter().map(|a| format!(".{a}")).collect();
            let holds = if holds.is_empty() { "images".to_string() } else { holds.join(", ") };
            PyAttributeError::new_err(format!(
                "a {kind} holds no {name} ({name} sit in a {up}); a {kind} holds {holds}, and .parent is what holds it"))
        }
        _ => PyAttributeError::new_err(format!("'{type_name}' object has no attribute '{name}'")),
    }
}

/// A parent link dropped (the garbage collector breaking a cycle).
fn clear_parent(parent: &Mutex<Py<PyAny>>) {
    if let Ok(mut p) = parent.try_lock() {
        *p = Python::attach(|py| py.None());
    }
}

fn whole(v: &Bound<'_, PyAny>) -> Option<i64> {
    if v.is_instance_of::<PyBool>() { None } else { v.extract::<i64>().ok() }
}

/// One allowed value of ``select``: a value, or a slice of positions (``Span``).
enum Allowed {
    Value(Py<PyAny>),
    Span { start: i64, stop: Option<i64>, step: i64 },
}

impl Allowed {
    fn admits(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<bool> {
        match self {
            Allowed::Value(v) => Ok(x.is(v.bind(py)) || x.eq(v.bind(py))?),
            Allowed::Span { start, stop, step } => Ok(match whole(x) {
                Some(i) => i >= *start && stop.is_none_or(|s| i < s) && (i - start).rem_euclid(*step) == 0,
                None => false,
            }),
        }
    }
}

fn is_sequence(v: &Bound<'_, PyAny>) -> bool {
    v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() || v.is_instance_of::<PyRange>()
        || v.is_instance_of::<PySet>() || v.is_instance_of::<PyFrozenSet>()
}

/// ``select``'s values for *name*: one value, or a list, tuple, range or set of them (any
/// of); a slice of positions is a span. A plate, well, field or acquisition object is
/// refused: it is no index value.
fn index_values(name: &str, value: &Bound<'_, PyAny>, place: &str) -> PyResult<Vec<Allowed>> {
    let items: Vec<Bound<'_, PyAny>> = if is_sequence(value) {
        value.try_iter()?.collect::<PyResult<_>>()?
    } else {
        vec![value.clone()]
    };
    let mut out = Vec::with_capacity(items.len());
    for v in items {
        if let Ok(s) = v.cast::<PySlice>() {
            let (start, stop, step) = (s.getattr("start")?, s.getattr("stop")?, s.getattr("step")?);
            for bound in [&start, &stop] {
                if !bound.is_none() && whole(bound).is_none_or(|b| b < 0) {
                    return Err(PyValueError::new_err(format!(
                        "{place}({name}={}): a slice's bounds are 0-based positions, not {} (no negative bounds: which \
                         position is last depends on what is selected)", v.repr()?, bound.repr()?)));
                }
            }
            if !step.is_none() && whole(&step).is_none_or(|s| s < 1) {
                return Err(PyValueError::new_err(format!(
                    "{place}({name}={}): a slice's step is a whole number from 1, not {}", v.repr()?, step.repr()?)));
            }
            out.push(Allowed::Span {
                start: if start.is_none() { 0 } else { whole(&start).unwrap() },
                stop: if stop.is_none() { None } else { whole(&stop) },
                step: if step.is_none() { 1 } else { whole(&step).unwrap() },
            });
            continue;
        }
        let kind = v.get_type();
        let type_name: String = kind.name()?.extract()?;
        let module: String = kind.module()?.extract()?;
        let root = module.split('.').next().unwrap_or("");
        if matches!(type_name.as_str(), "Plate" | "Well" | "Field" | "Acquisition")
            && matches!(root, "micro_reader" | "ome_zarr_pyramid") {
            return Err(PyTypeError::new_err(format!(
                "{place}({name}=...): a {type_name} object is no index value; give its index \
                 (well=plate.well_index('C3')) or its name (well='C3')")));
        }
        out.push(Allowed::Value(v.unbind()));
    }
    Ok(out)
}

// -- Field --------------------------------------------------------------------------------

/// One field of a well: its field index and its images (full resolution, in
/// ``File.images`` order). ``tiles`` and ``image`` reach them; when an orthogonal index
/// (view, illumination, acquisition, ...) also varies in the field, ``select`` picks one
/// first: ``field.select(view=1).tiles[7]``. ``parent`` is its well.
#[pyclass(frozen, weakref, module = "micro_reader")]
pub struct Field {
    index: Py<PyAny>,
    images: Py<PyAny>,
    parent: Mutex<Py<PyAny>>,
}

impl Field {
    pub fn build(py: Python<'_>, index: Py<PyAny>, images: Py<PyAny>) -> Field {
        Field { index, images, parent: Mutex::new(py.None()) }
    }

    fn fields(&self, py: Python<'_>) -> Vec<(&'static str, Py<PyAny>)> {
        vec![("index", self.index.clone_ref(py)), ("images", self.images.clone_ref(py)),
             ("parent", self.parent.lock().unwrap().clone_ref(py))]
    }

    /// The orthogonal indices that take several values in this field.
    fn orthogonal(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        let images: Vec<Bound<'_, PyAny>> = self.images.bind(py).try_iter()?.collect::<PyResult<_>>()?;
        let mut names: Vec<String> = Vec::new();
        for image in &images {
            let index = image.getattr("index")?;
            for name in index.try_iter()? {
                let name: String = name?.extract()?;
                if !CONTAINMENT.contains(&name.as_str()) && !names.contains(&name) {
                    names.push(name);
                }
            }
        }
        names.sort();
        let mut varying = Vec::new();
        for name in names {
            let values = PySet::empty(py)?;
            for image in &images {
                values.add(image.getattr("index")?.call_method1("get", (&name,))?)?;
            }
            if values.len() > 1 {
                varying.push(name);
            }
        }
        Ok(varying)
    }
}

#[pymethods]
impl Field {
    #[new]
    #[pyo3(signature = (index, images=d_tuple(), parent=None))]
    fn new(py: Python<'_>, index: Py<PyAny>, images: Py<PyAny>, parent: Option<Py<PyAny>>) -> Self {
        Field { index, images, parent: Mutex::new(parent.unwrap_or_else(|| py.None())) }
    }

    #[getter] fn index(&self, py: Python<'_>) -> Py<PyAny> { self.index.clone_ref(py) }
    #[getter] fn images(&self, py: Python<'_>) -> Py<PyAny> { self.images.clone_ref(py) }
    #[getter] fn parent(&self, py: Python<'_>) -> Py<PyAny> { self.parent.lock().unwrap().clone_ref(py) }

    /// Set what holds this field (its well), once the well exists.
    fn _set_parent(&self, parent: Py<PyAny>) { *self.parent.lock().unwrap() = parent; }

    #[classattr] fn kind() -> &'static str { "field" }

    #[classattr]
    fn __match_args__() -> (&'static str, &'static str, &'static str) { ("index", "images", "parent") }

    /// The field's images in tile order (one image when it is not tiled, or placed as one
    /// mosaic). ``tiles[k]`` is the k-th tile present; ``.index["tile"]`` is its tile index.
    #[getter]
    fn tiles<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let varying = self.orthogonal(py)?;
        if !varying.is_empty() {
            return Err(PyValueError::new_err(format!(
                "field {} also has several {}: pick one with select({}=...) first, or use .images",
                self.index.bind(py).str()?, varying.join(", "), varying[0])));
        }
        let mut keyed: Vec<(i64, Bound<'py, PyAny>)> = Vec::new();
        for image in self.images.bind(py).try_iter()? {
            let image = image?;
            let tile = image.getattr("index")?.call_method1("get", ("tile", 0))?.extract::<i64>()?;
            keyed.push((tile, image));
        }
        keyed.sort_by_key(|(t, _)| *t);
        PyList::new(py, keyed.into_iter().map(|(_, i)| i))
    }

    /// The field's one image (a field that is not tiled, or placed as one mosaic).
    #[getter]
    fn image<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let images = self.images.bind(py);
        if images.len()? != 1 {
            return Err(PyValueError::new_err(format!(
                "field {} has {} images: use .tiles (or .select(...)) to pick one", self.index.bind(py).str()?,
                images.len()?)));
        }
        images.get_item(0)
    }

    /// This field with only the images whose index matches, e.g. ``select(view=1)`` or
    /// ``select(view=[0, 1])``. A field sits in one well: ``row`` / ``column`` are
    /// ``File.select``'s.
    #[pyo3(signature = (**index))]
    fn select<'py>(slf: &Bound<'py, Self>, index: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let mut wanted: Vec<(String, Vec<Allowed>)> = Vec::new();
        let mut unknown: Vec<String> = Vec::new();
        if let Some(index) = index {
            for (name, _) in index.iter() {
                let n: String = name.extract()?;
                if !INDEX_NAMES.contains(&n.as_str()) {
                    unknown.push(n);
                }
            }
            if !unknown.is_empty() {
                unknown.sort();
                return Err(PyKeyError::new_err(format!(
                    "unknown indices {}; the indices are {}", PyList::new(py, &unknown)?.repr()?,
                    PyTuple::new(py, INDEX_NAMES)?.repr()?)));
            }
            for (name, value) in index.iter() {
                let n: String = name.extract()?;
                let allowed = index_values(&n, &value, "Field.select")?;
                wanted.push((n, allowed));
            }
        }
        let field = slf.get();
        let mut kept = Vec::new();
        for image in field.images.bind(py).try_iter()? {
            let image = image?;
            let mut all = true;
            for (name, allowed) in &wanted {
                let v = image.getattr("index")?.call_method1("get", (name,))?;
                let mut any = false;
                for a in allowed {
                    if a.admits(py, &v)? {
                        any = true;
                        break;
                    }
                }
                if !any {
                    all = false;
                    break;
                }
            }
            if all {
                kept.push(image);
            }
        }
        let changes = PyDict::new(py);
        changes.set_item("images", PyTuple::new(py, kept)?)?;
        dc_replace(slf.as_any(), &field.fields(py), Some(&changes))
    }

    fn __getattr__(&self, name: &str) -> PyResult<Py<PyAny>> { Err(wrong_level("Field", "field", name)) }

    /// (cls, (index, images)): a copy keeps every field but ``parent``, which a copy of a
    /// field alone does not have (the well holds the field, and the field its well).
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let f = slf.get();
        dc_reduce(slf.as_any(), vec![f.index.clone_ref(slf.py()), f.images.clone_ref(slf.py())])
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.index)?;
        visit.call(&self.images)?;
        if let Ok(parent) = self.parent.try_lock() {
            visit.call(&*parent)?;
        }
        Ok(())
    }

    fn __clear__(&self) { clear_parent(&self.parent); }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!("<micro_reader.Field {}: {} images>", self.index.bind(py).str()?, self.images.bind(py).len()?))
    }

    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(slf: &Bound<'py, Self>, changes: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        dc_replace(slf.as_any(), &slf.get().fields(slf.py()), changes)
    }
}

// -- Well ---------------------------------------------------------------------------------

/// A well that holds images: its 0-based row and column, its name (e.g. "B2": row 1,
/// column 1) and its fields (``fields[j]`` is the j-th field present; ``.index`` is its
/// field index). ``parent`` is its plate.
#[pyclass(frozen, weakref, module = "micro_reader")]
pub struct Well {
    row: Py<PyAny>,
    column: Py<PyAny>,
    name: Py<PyAny>,
    fields: Py<PyAny>,
    parent: Mutex<Py<PyAny>>,
}

impl Well {
    pub fn build(py: Python<'_>, row: Py<PyAny>, column: Py<PyAny>, name: Py<PyAny>, fields: Py<PyAny>) -> Well {
        Well { row, column, name, fields, parent: Mutex::new(py.None()) }
    }

    fn all_fields(&self, py: Python<'_>) -> Vec<(&'static str, Py<PyAny>)> {
        vec![("row", self.row.clone_ref(py)), ("column", self.column.clone_ref(py)), ("name", self.name.clone_ref(py)),
             ("fields", self.fields.clone_ref(py)), ("parent", self.parent.lock().unwrap().clone_ref(py))]
    }

    fn compared<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tup(py, &[&self.row, &self.column, &self.name])
    }
}

#[pymethods]
impl Well {
    #[new]
    #[pyo3(signature = (row, column, name, fields=d_tuple(), parent=None))]
    fn new(py: Python<'_>, row: Py<PyAny>, column: Py<PyAny>, name: Py<PyAny>, fields: Py<PyAny>,
           parent: Option<Py<PyAny>>) -> Self {
        Well { row, column, name, fields, parent: Mutex::new(parent.unwrap_or_else(|| py.None())) }
    }

    #[getter] fn row(&self, py: Python<'_>) -> Py<PyAny> { self.row.clone_ref(py) }
    #[getter] fn column(&self, py: Python<'_>) -> Py<PyAny> { self.column.clone_ref(py) }
    #[getter] fn name(&self, py: Python<'_>) -> Py<PyAny> { self.name.clone_ref(py) }
    #[getter] fn fields(&self, py: Python<'_>) -> Py<PyAny> { self.fields.clone_ref(py) }
    #[getter] fn parent(&self, py: Python<'_>) -> Py<PyAny> { self.parent.lock().unwrap().clone_ref(py) }

    /// Set what holds this well (its plate), once the plate exists.
    fn _set_parent(&self, parent: Py<PyAny>) { *self.parent.lock().unwrap() = parent; }

    #[classattr] fn kind() -> &'static str { "well" }

    #[classattr]
    fn __match_args__() -> (&'static str, &'static str, &'static str, &'static str, &'static str) {
        ("row", "column", "name", "fields", "parent")
    }

    fn __getattr__(&self, name: &str) -> PyResult<Py<PyAny>> { Err(wrong_level("Well", "well", name)) }

    /// (cls, (row, column, name, fields)): a copy keeps every field but ``parent``.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let w = slf.get();
        let py = slf.py();
        dc_reduce(slf.as_any(), vec![w.row.clone_ref(py), w.column.clone_ref(py), w.name.clone_ref(py),
                                     w.fields.clone_ref(py)])
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.row)?;
        visit.call(&self.column)?;
        visit.call(&self.name)?;
        visit.call(&self.fields)?;
        if let Ok(parent) = self.parent.try_lock() {
            visit.call(&*parent)?;
        }
        Ok(())
    }

    fn __clear__(&self) { clear_parent(&self.parent); }

    fn __richcmp__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>, op: pyo3::basic::CompareOp)
        -> PyResult<Py<PyAny>> {
        let py = slf.py();
        dc_richcmp(py, slf.as_any(), other, op, slf.get().compared(py)?, || other.cast::<Well>()?.get().compared(py))
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> { self.compared(py)?.hash() }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        dc_repr("Well", &[("row", self.row.bind(py)), ("column", self.column.bind(py)), ("name", self.name.bind(py))])
    }

    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(slf: &Bound<'py, Self>, changes: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        dc_replace(slf.as_any(), &slf.get().all_fields(slf.py()), changes)
    }
}

// -- Acquisition --------------------------------------------------------------------------

/// One imaging run of a plate.
#[pyclass(frozen, weakref, module = "micro_reader")]
pub struct Acquisition {
    id: Py<PyAny>,
    name: Py<PyAny>,
}

impl Acquisition {
    pub fn build(id: Py<PyAny>, name: Py<PyAny>) -> Acquisition { Acquisition { id, name } }
}

fn d_empty_str() -> Py<PyAny> { Python::attach(|py| PyString::new(py, "").into_any().unbind()) }

#[pymethods]
impl Acquisition {
    #[new]
    #[pyo3(signature = (id, name=d_empty_str()))]
    fn new(id: Py<PyAny>, name: Py<PyAny>) -> Self { Acquisition { id, name } }

    #[getter] fn id(&self, py: Python<'_>) -> Py<PyAny> { self.id.clone_ref(py) }
    #[getter] fn name(&self, py: Python<'_>) -> Py<PyAny> { self.name.clone_ref(py) }

    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) { ("id", "name") }

    fn __richcmp__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>, op: pyo3::basic::CompareOp)
        -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let a = slf.get();
        dc_richcmp(py, slf.as_any(), other, op, tup(py, &[&a.id, &a.name])?,
                   || { let o = other.cast::<Acquisition>()?.get(); tup(py, &[&o.id, &o.name]) })
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> { tup(py, &[&self.id, &self.name])?.hash() }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        dc_repr("Acquisition", &[("id", self.id.bind(py)), ("name", self.name.bind(py))])
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let a = slf.get();
        dc_reduce(slf.as_any(), vec![a.id.clone_ref(slf.py()), a.name.clone_ref(slf.py())])
    }

    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(slf: &Bound<'py, Self>, changes: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        let a = slf.get();
        let py = slf.py();
        dc_replace(slf.as_any(), &[("id", a.id.clone_ref(py)), ("name", a.name.clone_ref(py))], changes)
    }
}

// -- Plate --------------------------------------------------------------------------------

/// A plate: its name (``""`` when the file has none), the row and column names of its
/// layout (``row_names[i]`` is the name of row ``i``), the wells that hold images (index
/// ``"well": i`` is ``wells[i]``) and its imaging runs (``acquisitions``; empty when the
/// file does not record them). ``parent`` is its file.
///
/// ``rows`` and ``columns`` slice it (decision C-19): an index, a slice, a name or a list of
/// them gives the part of the plate in those rows (or columns), still a plate -
/// ``plate.rows[2:5].columns[3:7]``. Positions are the whole layout's, so a part's
/// ``rows[3]`` is still row D.
#[pyclass(frozen, weakref, module = "micro_reader")]
pub struct Plate {
    name: Py<PyAny>,
    row_names: Py<PyAny>,
    column_names: Py<PyAny>,
    wells: Py<PyAny>,
    acquisitions: Py<PyAny>,
    parent: Mutex<Py<PyAny>>,
    whole: Py<PyAny>,
}

impl Plate {
    #[allow(clippy::too_many_arguments)]
    pub fn build(py: Python<'_>, name: Py<PyAny>, row_names: Py<PyAny>, column_names: Py<PyAny>, wells: Py<PyAny>,
                 acquisitions: Py<PyAny>) -> Plate {
        Plate { name, row_names, column_names, wells, acquisitions, parent: Mutex::new(py.None()),
                whole: PyTuple::empty(py).into_any().unbind() }
    }

    fn all_fields(&self, py: Python<'_>) -> Vec<(&'static str, Py<PyAny>)> {
        vec![("name", self.name.clone_ref(py)), ("row_names", self.row_names.clone_ref(py)),
             ("column_names", self.column_names.clone_ref(py)), ("wells", self.wells.clone_ref(py)),
             ("acquisitions", self.acquisitions.clone_ref(py)),
             ("parent", self.parent.lock().unwrap().clone_ref(py)), ("whole", self.whole.clone_ref(py))]
    }

    fn compared<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tup(py, &[&self.name, &self.row_names, &self.column_names, &self.wells, &self.acquisitions])
    }

    /// ``self.whole or self.wells``: the whole plate's wells.
    fn whole_wells<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let whole = self.whole.bind(py);
        Ok(if whole.is_truthy()? { whole.clone() } else { self.wells.bind(py).clone() })
    }

    fn cut<'py>(slf: &Bound<'py, Self>, axis: &str, keep: &[i64]) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let plate = slf.get();
        let mut wells = Vec::new();
        for well in plate.wells.bind(py).try_iter()? {
            let well = well?;
            let at: i64 = well.getattr(axis)?.extract()?;
            if keep.contains(&at) {
                wells.push(well);
            }
        }
        let changes = PyDict::new(py);
        changes.set_item("wells", PyTuple::new(py, wells)?)?;
        changes.set_item("whole", plate.whole_wells(py)?)?;
        dc_replace(slf.as_any(), &plate.all_fields(py), Some(&changes))
    }
}

#[pymethods]
impl Plate {
    #[new]
    #[pyo3(signature = (name, row_names, column_names, wells, acquisitions=d_tuple(), parent=None, whole=d_tuple()))]
    #[allow(clippy::too_many_arguments)]
    fn new(py: Python<'_>, name: Py<PyAny>, row_names: Py<PyAny>, column_names: Py<PyAny>, wells: Py<PyAny>,
           acquisitions: Py<PyAny>, parent: Option<Py<PyAny>>, whole: Py<PyAny>) -> Self {
        Plate { name, row_names, column_names, wells, acquisitions,
                parent: Mutex::new(parent.unwrap_or_else(|| py.None())), whole }
    }

    #[getter] fn name(&self, py: Python<'_>) -> Py<PyAny> { self.name.clone_ref(py) }
    #[getter] fn row_names(&self, py: Python<'_>) -> Py<PyAny> { self.row_names.clone_ref(py) }
    #[getter] fn column_names(&self, py: Python<'_>) -> Py<PyAny> { self.column_names.clone_ref(py) }
    #[getter] fn wells(&self, py: Python<'_>) -> Py<PyAny> { self.wells.clone_ref(py) }
    #[getter] fn acquisitions(&self, py: Python<'_>) -> Py<PyAny> { self.acquisitions.clone_ref(py) }
    #[getter] fn parent(&self, py: Python<'_>) -> Py<PyAny> { self.parent.lock().unwrap().clone_ref(py) }
    #[getter] fn whole(&self, py: Python<'_>) -> Py<PyAny> { self.whole.clone_ref(py) }

    /// Set what holds this plate (its file), once the file exists.
    fn _set_parent(&self, parent: Py<PyAny>) { *self.parent.lock().unwrap() = parent; }

    #[classattr] fn kind() -> &'static str { "plate" }

    #[classattr]
    fn __match_args__() -> (&'static str, &'static str, &'static str, &'static str, &'static str, &'static str,
                            &'static str) {
        ("name", "row_names", "column_names", "wells", "acquisitions", "parent", "whole")
    }

    /// The plate's rows as a slicer: ``rows[2:5]``, ``rows["B"]``, ``rows[["B", "D"]]`` give
    /// the part of the plate in those rows.
    #[getter]
    fn rows(slf: &Bound<'_, Self>) -> PlateAxis {
        PlateAxis { plate: slf.clone().unbind(), axis: "row" }
    }

    /// The plate's columns as a slicer (see ``rows``).
    #[getter]
    fn columns(slf: &Bound<'_, Self>) -> PlateAxis {
        PlateAxis { plate: slf.clone().unbind(), axis: "column" }
    }

    /// Whether this is a part of its plate (``rows`` / ``columns``).
    #[getter]
    fn is_part(&self, py: Python<'_>) -> PyResult<bool> {
        let whole = self.whole.bind(py);
        Ok(whole.is_truthy()? && self.wells.bind(py).len()? != whole.len()?)
    }

    fn _cut<'py>(slf: &Bound<'py, Self>, axis: &str, keep: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let keep: Vec<i64> = keep.try_iter()?.map(|v| v?.extract()).collect::<PyResult<_>>()?;
        Self::cut(slf, axis, &keep)
    }

    /// The index of the well called *name* (e.g. ``"B2"``), for ``File.select(well=...)``:
    /// its place in the whole plate's wells (the index its images carry), also for a part
    /// of the plate.
    fn well_index(&self, py: Python<'_>, name: &Bound<'_, PyAny>) -> PyResult<usize> {
        let wanted = name_key("well", name)?;
        let wells = self.whole_wells(py)?;
        let mut names = Vec::new();
        for (i, well) in wells.try_iter()?.enumerate() {
            let well_name = well?.getattr("name")?;
            if name_key("well", &well_name)?.eq(&wanted)? {
                return Ok(i);
            }
            names.push(well_name);
        }
        Err(PyKeyError::new_err(format!("no well {} with images in plate {}; wells: {}", name.repr()?,
                                        self.name.bind(py).repr()?, PyList::new(py, names)?.repr()?)))
    }

    fn __getattr__(&self, name: &str) -> PyResult<Py<PyAny>> { Err(wrong_level("Plate", "plate", name)) }

    /// (cls, (name, row_names, column_names, wells, acquisitions, None, whole)): a copy
    /// keeps every field but ``parent``.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let p = slf.get();
        let py = slf.py();
        dc_reduce(slf.as_any(), vec![p.name.clone_ref(py), p.row_names.clone_ref(py), p.column_names.clone_ref(py),
                                     p.wells.clone_ref(py), p.acquisitions.clone_ref(py), py.None(),
                                     p.whole.clone_ref(py)])
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for v in [&self.name, &self.row_names, &self.column_names, &self.wells, &self.acquisitions, &self.whole] {
            visit.call(v)?;
        }
        if let Ok(parent) = self.parent.try_lock() {
            visit.call(&*parent)?;
        }
        Ok(())
    }

    fn __clear__(&self) { clear_parent(&self.parent); }

    fn __richcmp__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>, op: pyo3::basic::CompareOp)
        -> PyResult<Py<PyAny>> {
        let py = slf.py();
        dc_richcmp(py, slf.as_any(), other, op, slf.get().compared(py)?, || other.cast::<Plate>()?.get().compared(py))
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> { self.compared(py)?.hash() }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let n = self.wells.bind(py).len()?;
        let part = if self.is_part(py)? { " (part)" } else { "" };
        Ok(format!("<micro_reader.Plate {}{part} {} x {}, {n} well{} with images>", self.name.bind(py).repr()?,
                   self.row_names.bind(py).len()?, self.column_names.bind(py).len()?, if n == 1 { "" } else { "s" }))
    }

    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(slf: &Bound<'py, Self>, changes: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        dc_replace(slf.as_any(), &slf.get().all_fields(slf.py()), changes)
    }
}

// -- a plate's rows or columns ------------------------------------------------------------

/// A plate's rows or columns as a slicer (``Plate.rows``, ``Plate.columns``; decision
/// C-19): ``axis[i]``, ``axis[a:b]``, ``axis["C"]`` and ``axis[["B", "D"]]`` give the part of
/// the plate in those rows or columns. Positions count from 0 in the whole layout; a slice's
/// negative bounds count from its end. A slice of names includes both ends (``rows["B":"D"]``
/// is rows B, C and D); names compare as ``select`` does. ``len`` is the layout's row
/// (column) count; the names are ``plate.row_names`` (``column_names``).
#[pyclass(frozen, weakref, module = "micro_reader", name = "PlateAxis")]
pub struct PlateAxis {
    plate: Py<Plate>,
    axis: &'static str,
}

impl PlateAxis {
    fn names<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        let plate = self.plate.get();
        if self.axis == "row" { plate.row_names.bind(py).clone() } else { plate.column_names.bind(py).clone() }
    }

    fn position_of(&self, py: Python<'_>, name: &Bound<'_, PyAny>) -> PyResult<i64> {
        let key = name_key(self.axis, name)?;
        let names = self.names(py);
        for (i, n) in names.try_iter()?.enumerate() {
            if name_key(self.axis, &n?)?.eq(&key)? {
                return Ok(i as i64);
            }
        }
        let axis = self.axis;
        Err(PyKeyError::new_err(format!("plate {} has no {axis} {}; its {axis}s are {}",
                                        self.plate.get().name.bind(py).repr()?, name.repr()?,
                                        PyList::new(py, names.try_iter()?.collect::<PyResult<Vec<_>>>()?)?.repr()?)))
    }

    fn positions(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
        let n = self.names(py).len()? as i64;
        let axis = self.axis;
        if let Ok(s) = value.cast::<PySlice>() {
            let (start, stop, step) = (s.getattr("start")?, s.getattr("stop")?, s.getattr("step")?);
            if start.is_instance_of::<PyString>() || stop.is_instance_of::<PyString>() {
                // names: both ends included, as names are read ('B':'D' is B, C, D)
                let names_only = [&start, &stop].iter().all(|b| b.is_none() || b.is_instance_of::<PyString>());
                if !step.is_none() || !names_only {
                    return Err(PyTypeError::new_err(format!(
                        "plate.{axis}s[{}:{}]: a slice of names takes names at both ends and no step",
                        start.repr()?, stop.repr()?)));
                }
                let lo = if start.is_none() { 0 } else { self.position_of(py, &start)? };
                let hi = if stop.is_none() { n - 1 } else { self.position_of(py, &stop)? };
                return Ok((lo..=hi).collect());
            }
            let found = s.indices(n as isize)?;
            let (mut i, stop, step) = (found.start as i64, found.stop as i64, found.step as i64);
            let mut out = Vec::new();
            while (step > 0 && i < stop) || (step < 0 && i > stop) {
                out.push(i);
                i += step;
            }
            return Ok(out);
        }
        if value.is_instance_of::<PyString>() {
            return Ok(vec![self.position_of(py, value)?]);
        }
        if is_sequence(value) {
            let mut out = Vec::new();
            for v in value.try_iter()? {
                out.extend(self.positions(py, &v?)?);
            }
            return Ok(out);
        }
        if let Some(v) = whole(value) {
            let i = if v < 0 { v + n } else { v };
            if !(0..n).contains(&i) {
                return Err(PyIndexError::new_err(format!("{axis} {} of a plate with {n} {axis}s", value.str()?)));
            }
            return Ok(vec![i]);
        }
        Err(PyTypeError::new_err(format!("plate.{axis}s[...]: a position, slice, name or a list of them, not {}",
                                         value.repr()?)))
    }
}

#[pymethods]
impl PlateAxis {
    #[getter] fn plate(&self, py: Python<'_>) -> Py<Plate> { self.plate.clone_ref(py) }
    #[getter] fn axis(&self) -> &'static str { self.axis }
    #[getter(names)] fn get_names<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> { self.names(py) }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> { self.names(py).len() }

    fn __iter__(&self) -> PyResult<Py<PyAny>> {
        let axis = self.axis;
        Err(PyTypeError::new_err(format!(
            "plate.{axis}s is a slicer, not a sequence: its names are plate.{axis}_names; plate.{axis}s[...] gives a \
             part of the plate")))
    }

    fn __getitem__<'py>(&self, py: Python<'py>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let keep = self.positions(py, value)?;
        Plate::cut(self.plate.bind(py), self.axis, &keep)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let names: Vec<String> = self.names(py).try_iter()?.map(|n| n?.str().map(|s| s.to_string()))
            .collect::<PyResult<_>>()?;
        let mut shown = names.iter().take(4).cloned().collect::<Vec<_>>().join(", ");
        if names.len() > 4 {
            shown.push_str(", ...");
        }
        Ok(format!("<{}s of plate {}: {shown} ({})>", self.axis, self.plate.get().name.bind(py).repr()?, names.len()))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_class::<Field>()?;
    m.add_class::<Well>()?;
    m.add_class::<Acquisition>()?;
    m.add_class::<Plate>()?;
    m.add_class::<PlateAxis>()?;
    m.add("INDEX_NAMES", PyTuple::new(py, INDEX_NAMES)?)?;
    m.add("PLATE_INDICES", PyTuple::new(py, PLATE_INDICES)?)?;
    m.add("SAMPLED_INDICES", PyTuple::new(py, SAMPLED_INDICES)?)?;
    Ok(())
}
