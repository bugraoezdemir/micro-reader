//! The spatial model's value classes in Rust (plan "NGFF 0.6 and RFC 8: one spatial
//! model", 3.16 and 3.1): `Axis`, `CoordinateSystem`, `Transformation` and `Collection`, with
//! the checks and behaviour the Python dataclasses had (see `api_values`). ozp defines its
//! own and reads these by their fields.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyList, PyString, PyTuple};

use crate::api_values::{d_dict, d_false, d_tuple, dc_reduce, dc_replace, dc_repr, dc_richcmp, new_dict, tup};

/// The NGFF type of an axis, inferred from its name when none is given.
const AXIS_TYPES: &[(&str, &str)] = &[("t", "time"), ("c", "channel"), ("x", "space"), ("y", "space"), ("z", "space")];
/// The transformation types micro-reader and ozp model; every other type is carried as read.
pub const MODELLED_TYPES: &[&str] = &["identity", "translation", "scale", "affine", "sequence"];
/// The index that never enters an image key (1.14).
const RESOLUTION: &str = "resolution";

/// *pattern-safe* (3.23): what RFC 8 allows in an id, `[a-zA-Z0-9_.-]+`.
pub fn pattern_safe(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

fn tuple_repr(items: &[&str]) -> String {
    let inner: Vec<String> = items.iter().map(|s| format!("'{s}'")).collect();
    format!("({})", inner.join(", "))
}

fn non_empty_str(v: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(v.is_instance_of::<PyString>() && v.is_truthy()?)
}

/// The image classes a collection may hold: each route's ``Image`` adds itself
/// (``micro_reader_core.IMAGE_TYPES``; the Python route's ``_base.Image`` appends itself).
pub fn image_types(py: Python<'_>) -> &Bound<'_, PyList> {
    static TYPES: PyOnceLock<Py<PyList>> = PyOnceLock::new();
    TYPES.get_or_init(py, || PyList::empty(py).unbind()).bind(py)
}

// -- Axis ---------------------------------------------------------------------------------

/// One axis of a coordinate system, with every field NGFF 0.6 gives an axis. *type* is
/// "space", "time", "channel" or another 0.6 type; left None, it is inferred from the name
/// for ``t``, ``c``, ``x``, ``y`` and ``z``, and any other name raises. *unit*: a UDUNITS-2
/// name or None; *discrete* and *long_name* as 0.6 allows; *extra*: the other keys of an
/// axis read from a file, as read.
#[pyclass(frozen, weakref, module = "micro_reader")]
pub struct Axis {
    name: Py<PyAny>,
    r#type: Py<PyAny>,
    unit: Py<PyAny>,
    discrete: Py<PyAny>,
    long_name: Py<PyAny>,
    extra: Py<PyAny>,
}

impl Axis {
    fn fields(&self, py: Python<'_>) -> Vec<(&'static str, Py<PyAny>)> {
        vec![("name", self.name.clone_ref(py)), ("type", self.r#type.clone_ref(py)), ("unit", self.unit.clone_ref(py)),
             ("discrete", self.discrete.clone_ref(py)), ("long_name", self.long_name.clone_ref(py)),
             ("extra", self.extra.clone_ref(py))]
    }
    fn compared<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tup(py, &[&self.name, &self.r#type, &self.unit, &self.discrete, &self.long_name, &self.extra])
    }
    fn hashed<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tup(py, &[&self.name, &self.r#type, &self.unit, &self.discrete, &self.long_name])
    }
}

#[pymethods]
impl Axis {
    #[new]
    #[pyo3(signature = (name, r#type=None, unit=None, discrete=None, long_name=None, extra=d_dict()))]
    fn new(py: Python<'_>, name: Py<PyAny>, r#type: Option<Py<PyAny>>, unit: Option<Py<PyAny>>,
           discrete: Option<Py<PyAny>>, long_name: Option<Py<PyAny>>, extra: Py<PyAny>) -> PyResult<Self> {
        let n = name.bind(py);
        if !non_empty_str(n)? {
            return Err(PyValueError::new_err(format!("Axis: the name must be a non-empty string, not {}", n.repr()?)));
        }
        let t = match r#type {
            None => {
                let text: String = n.extract()?;
                match AXIS_TYPES.iter().find(|(a, _)| *a == text) {
                    Some((_, t)) => PyString::new(py, t).into_any().unbind(),
                    None => {
                        let names: Vec<&str> = AXIS_TYPES.iter().map(|(a, _)| *a).collect();
                        return Err(PyValueError::new_err(format!(
                            "Axis {}: no type can be inferred from the name (only {} have one): give type=, e.g. \
                             Axis({}, 'channel')", n.repr()?, names.join(", "), n.repr()?)));
                    }
                }
            }
            Some(t) => {
                if !non_empty_str(t.bind(py))? {
                    return Err(PyValueError::new_err(format!(
                        "Axis {}: type must be a non-empty string or None (inferred), not {}", n.repr()?,
                        t.bind(py).repr()?)));
                }
                t
            }
        };
        let unit = unit.unwrap_or_else(|| py.None());
        if !unit.bind(py).is_none() && !unit.bind(py).is_instance_of::<PyString>() {
            return Err(PyValueError::new_err(format!(
                "Axis {}: unit must be a UDUNITS-2 name or None, not {}", n.repr()?, unit.bind(py).repr()?)));
        }
        let extra = new_dict(extra.bind(py))?.unbind();
        Ok(Axis { name, r#type: t, unit, discrete: discrete.unwrap_or_else(|| py.None()),
                  long_name: long_name.unwrap_or_else(|| py.None()), extra })
    }

    #[getter] fn name(&self, py: Python<'_>) -> Py<PyAny> { self.name.clone_ref(py) }
    #[getter] fn r#type(&self, py: Python<'_>) -> Py<PyAny> { self.r#type.clone_ref(py) }
    #[getter] fn unit(&self, py: Python<'_>) -> Py<PyAny> { self.unit.clone_ref(py) }
    #[getter] fn discrete(&self, py: Python<'_>) -> Py<PyAny> { self.discrete.clone_ref(py) }
    #[getter] fn long_name(&self, py: Python<'_>) -> Py<PyAny> { self.long_name.clone_ref(py) }
    #[getter] fn extra(&self, py: Python<'_>) -> Py<PyAny> { self.extra.clone_ref(py) }

    #[classattr]
    fn __match_args__() -> (&'static str, &'static str, &'static str, &'static str, &'static str, &'static str) {
        ("name", "type", "unit", "discrete", "long_name", "extra")
    }

    fn __richcmp__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>, op: pyo3::basic::CompareOp)
        -> PyResult<Py<PyAny>> {
        let py = slf.py();
        dc_richcmp(py, slf.as_any(), other, op, slf.get().compared(py)?, || other.cast::<Axis>()?.get().compared(py))
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> { self.hashed(py)?.hash() }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let f = self.fields(py);
        let b: Vec<(&str, Bound<'_, PyAny>)> = f.iter().map(|(n, v)| (*n, v.bind(py).clone())).collect();
        dc_repr("Axis", &b.iter().map(|(n, v)| (*n, v)).collect::<Vec<_>>())
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        dc_reduce(slf.as_any(), slf.get().fields(slf.py()).into_iter().map(|(_, v)| v).collect())
    }

    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(slf: &Bound<'py, Self>, changes: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        dc_replace(slf.as_any(), &slf.get().fields(slf.py()), changes)
    }
}

// -- CoordinateSystem ---------------------------------------------------------------------

/// A shared coordinate system of an opened file (1.4): a pattern-safe *id* (3.23), a
/// readable *name* (the id when none is given), *axes* as a tuple of ``Axis`` -- or None for
/// a system a reader declares: the writer fills them from the images in it (3.12) -- and
/// *estimated*: False for a nominal system (the only kind a position goes into, 3.7), True
/// for one a registration estimated. *extra*: the other keys of a system read from a file.
#[pyclass(frozen, weakref, module = "micro_reader")]
pub struct CoordinateSystem {
    id: Py<PyAny>,
    name: Py<PyAny>,
    axes: Py<PyAny>,
    estimated: Py<PyAny>,
    extra: Py<PyAny>,
}

impl CoordinateSystem {
    fn fields(&self, py: Python<'_>) -> Vec<(&'static str, Py<PyAny>)> {
        vec![("id", self.id.clone_ref(py)), ("name", self.name.clone_ref(py)), ("axes", self.axes.clone_ref(py)),
             ("estimated", self.estimated.clone_ref(py)), ("extra", self.extra.clone_ref(py))]
    }
    fn compared<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tup(py, &[&self.id, &self.name, &self.axes, &self.estimated, &self.extra])
    }
    fn hashed<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tup(py, &[&self.id, &self.name, &self.axes, &self.estimated])
    }

    /// A system the reader declares (no axes, nothing extra), for Rust callers.
    pub fn declared(py: Python<'_>, id: &str, name: &str, estimated: bool) -> PyResult<CoordinateSystem> {
        Self::new(py, PyString::new(py, id).into_any().unbind(), Some(PyString::new(py, name).into_any().unbind()),
                  None, PyBool::new(py, estimated).to_owned().into_any().unbind(), d_dict())
    }
}

#[pymethods]
impl CoordinateSystem {
    #[new]
    #[pyo3(signature = (id, name=None, axes=None, estimated=d_false(), extra=d_dict()))]
    fn new(py: Python<'_>, id: Py<PyAny>, name: Option<Py<PyAny>>, axes: Option<Py<PyAny>>,
           estimated: Py<PyAny>, extra: Py<PyAny>) -> PyResult<Self> {
        let i = id.bind(py);
        let safe = i.is_instance_of::<PyString>() && pattern_safe(&i.extract::<String>()?);
        if !safe {
            return Err(PyValueError::new_err(format!(
                "CoordinateSystem: id {} is not pattern-safe (plan 3.23: [a-zA-Z0-9_.-]+); system_id() makes an id \
                 from any text", i.repr()?)));
        }
        let name = match name {
            Some(n) if !n.bind(py).is_none() => {
                if !n.bind(py).is_instance_of::<PyString>() {
                    return Err(PyValueError::new_err(format!(
                        "CoordinateSystem {}: name must be a string or None, not {}", i.repr()?, n.bind(py).repr()?)));
                }
                n
            }
            _ => id.clone_ref(py),
        };
        let axes = match axes {
            Some(a) if !a.bind(py).is_none() => {
                let items = PyTuple::new(py, a.bind(py).try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
                if let Some(bad) = items.iter().find(|x| !x.is_instance_of::<Axis>()) {
                    return Err(PyTypeError::new_err(format!(
                        "CoordinateSystem {}: axes must be Axis objects, not {}", i.repr()?, bad.repr()?)));
                }
                let names = PyList::empty(py);
                for x in items.iter() {
                    names.append(x.getattr("name")?)?;
                }
                let distinct = py.get_type::<pyo3::types::PySet>().call1((&names,))?.len()?;
                if distinct != names.len() {
                    return Err(PyValueError::new_err(format!(
                        "CoordinateSystem {}: axis names repeat: {}", i.repr()?, names.repr()?)));
                }
                items.into_any().unbind()
            }
            _ => py.None(),
        };
        if !estimated.bind(py).is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(format!(
                "CoordinateSystem {}: estimated must be True or False, not {} (pass bool(...) of what the file says)",
                i.repr()?, estimated.bind(py).repr()?)));
        }
        let extra = new_dict(extra.bind(py))?.unbind();
        Ok(CoordinateSystem { id, name, axes, estimated, extra })
    }

    #[getter] fn id(&self, py: Python<'_>) -> Py<PyAny> { self.id.clone_ref(py) }
    #[getter] fn name(&self, py: Python<'_>) -> Py<PyAny> { self.name.clone_ref(py) }
    #[getter] fn axes(&self, py: Python<'_>) -> Py<PyAny> { self.axes.clone_ref(py) }
    #[getter] fn estimated(&self, py: Python<'_>) -> Py<PyAny> { self.estimated.clone_ref(py) }
    #[getter] fn extra(&self, py: Python<'_>) -> Py<PyAny> { self.extra.clone_ref(py) }

    #[classattr]
    fn __match_args__() -> (&'static str, &'static str, &'static str, &'static str, &'static str) {
        ("id", "name", "axes", "estimated", "extra")
    }

    fn __richcmp__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>, op: pyo3::basic::CompareOp)
        -> PyResult<Py<PyAny>> {
        let py = slf.py();
        dc_richcmp(py, slf.as_any(), other, op, slf.get().compared(py)?,
                   || other.cast::<CoordinateSystem>()?.get().compared(py))
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> { self.hashed(py)?.hash() }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let f = self.fields(py);
        let b: Vec<(&str, Bound<'_, PyAny>)> = f.iter().map(|(n, v)| (*n, v.bind(py).clone())).collect();
        dc_repr("CoordinateSystem", &b.iter().map(|(n, v)| (*n, v)).collect::<Vec<_>>())
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        dc_reduce(slf.as_any(), slf.get().fields(slf.py()).into_iter().map(|(_, v)| v).collect())
    }

    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(slf: &Bound<'py, Self>, changes: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        dc_replace(slf.as_any(), &slf.get().fields(slf.py()), changes)
    }
}

// -- Transformation -----------------------------------------------------------------------

/// *value* as an edge endpoint (I5): a system id, an image key (a tuple of (name, value)
/// pairs, 1.14) or None (only inside a sequence).
fn check_endpoint(value: &Bound<'_, PyAny>, what: &str, place: &str) -> PyResult<()> {
    if value.is_none() || (value.is_instance_of::<PyString>() && pattern_safe(&value.extract::<String>()?)) {
        return Ok(());
    }
    if let Ok(t) = value.cast::<PyTuple>() {
        let ok = t.iter().all(|p| p.cast::<PyTuple>().map(|p| p.len() == 2
            && p.get_item(0).map(|n| n.is_instance_of::<PyString>()).unwrap_or(false)).unwrap_or(false));
        if ok {
            return Ok(());
        }
    }
    Err(PyTypeError::new_err(format!(
        "Transformation {place}: {what} must be a coordinate system id, an image key (a tuple of (index name, value) \
         pairs; image_key() makes one) or None, not {}", value.repr()?)))
}

/// An edge of the transformation graph (1.5, 3.9): *type* (one of the modelled types, or
/// any other 0.6 type carried as read), *input* and *output* -- a shared system id, an
/// image key (1.14: the image's own system), or None inside a sequence -- *params*: the
/// transformation's other JSON fields as read, and an optional *name*, as 0.6 allows.
#[pyclass(frozen, weakref, module = "micro_reader")]
pub struct Transformation {
    r#type: Py<PyAny>,
    input: Py<PyAny>,
    output: Py<PyAny>,
    params: Py<PyAny>,
    name: Py<PyAny>,
}

impl Transformation {
    fn fields(&self, py: Python<'_>) -> Vec<(&'static str, Py<PyAny>)> {
        vec![("type", self.r#type.clone_ref(py)), ("input", self.input.clone_ref(py)),
             ("output", self.output.clone_ref(py)), ("params", self.params.clone_ref(py)),
             ("name", self.name.clone_ref(py))]
    }
    fn compared<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tup(py, &[&self.r#type, &self.input, &self.output, &self.params, &self.name])
    }
    fn hashed<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tup(py, &[&self.r#type, &self.input, &self.output, &self.name])
    }

    /// The checked constructor, for Rust callers.
    pub fn build(py: Python<'_>, kind: Py<PyAny>, input: Py<PyAny>, output: Py<PyAny>, params: Py<PyAny>)
        -> PyResult<Transformation> {
        Self::new(py, kind, input, output, params, None)
    }
}

#[pymethods]
impl Transformation {
    #[new]
    #[pyo3(signature = (r#type, input, output, params=d_dict(), name=None))]
    fn new(py: Python<'_>, r#type: Py<PyAny>, input: Py<PyAny>, output: Py<PyAny>, params: Py<PyAny>,
           name: Option<Py<PyAny>>) -> PyResult<Self> {
        let t = r#type.bind(py);
        if !non_empty_str(t)? {
            return Err(PyValueError::new_err(format!(
                "Transformation: type must be a non-empty string (e.g. one of {}), not {}",
                tuple_repr(MODELLED_TYPES), t.repr()?)));
        }
        let name = name.unwrap_or_else(|| py.None());
        let mut place = t.repr()?.to_string();
        if name.bind(py).is_truthy()? {
            place = format!("{place} {}", name.bind(py).repr()?);
        }
        check_endpoint(input.bind(py), "input", &place)?;
        check_endpoint(output.bind(py), "output", &place)?;
        let params = new_dict(params.bind(py))?.unbind();
        Ok(Transformation { r#type, input, output, params, name })
    }

    #[getter] fn r#type(&self, py: Python<'_>) -> Py<PyAny> { self.r#type.clone_ref(py) }
    #[getter] fn input(&self, py: Python<'_>) -> Py<PyAny> { self.input.clone_ref(py) }
    #[getter] fn output(&self, py: Python<'_>) -> Py<PyAny> { self.output.clone_ref(py) }
    #[getter] fn params(&self, py: Python<'_>) -> Py<PyAny> { self.params.clone_ref(py) }
    #[getter] fn name(&self, py: Python<'_>) -> Py<PyAny> { self.name.clone_ref(py) }

    #[classattr]
    fn __match_args__() -> (&'static str, &'static str, &'static str, &'static str, &'static str) {
        ("type", "input", "output", "params", "name")
    }

    fn __richcmp__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>, op: pyo3::basic::CompareOp)
        -> PyResult<Py<PyAny>> {
        let py = slf.py();
        dc_richcmp(py, slf.as_any(), other, op, slf.get().compared(py)?,
                   || other.cast::<Transformation>()?.get().compared(py))
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> { self.hashed(py)?.hash() }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let f = self.fields(py);
        let b: Vec<(&str, Bound<'_, PyAny>)> = f.iter().map(|(n, v)| (*n, v.bind(py).clone())).collect();
        dc_repr("Transformation", &b.iter().map(|(n, v)| (*n, v)).collect::<Vec<_>>())
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        dc_reduce(slf.as_any(), slf.get().fields(slf.py()).into_iter().map(|(_, v)| v).collect())
    }

    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(slf: &Bound<'py, Self>, changes: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        dc_replace(slf.as_any(), &slf.get().fields(slf.py()), changes)
    }
}

// -- Collection ---------------------------------------------------------------------------

/// The indices a collection of each kind holds, with its ancestors' (3.17).
fn held(kind: Option<&str>) -> Vec<String> {
    match kind {
        None => vec![],
        Some("plate") => vec!["plate".into()],
        Some("well") => vec!["plate".into(), "well".into()],
        Some("field") => vec!["plate".into(), "well".into(), "field".into()],
        Some("series") => vec!["series".into()],
        Some(other) => vec![other.into()],
    }
}

/// *image*'s name in a tree (3.17): its index values outside *held*, each as name + value,
/// joined with "_", in the index's own order and without ``resolution``; ``image`` when
/// none is left.
pub fn image_name(image: &Bound<'_, PyAny>, held: &[String]) -> PyResult<String> {
    let index = image.getattr("index")?;
    let index = index.cast::<PyDict>()?;
    let mut parts = Vec::new();
    for (name, value) in index.iter() {
        let n: String = name.extract()?;
        if n != RESOLUTION && !held.contains(&n) {
            parts.push(format!("{n}{}", value.str()?));
        }
    }
    Ok(if parts.is_empty() { "image".to_string() } else { parts.join("_") })
}

/// A group in a file's tree (1.2, 3.1, 3.17): what contains what. *kind* says what it is in
/// micro-reader's words ("plate", "well", "field", "series"; None for the root), *index* its
/// value of that index (None for the root), *children* the collections and level-0 images in
/// it, in ``File.images`` order. ``images`` lists the leaves, depth first; ``names`` the
/// children's names in the tree (an image's is not its ``Image.name``).
#[pyclass(frozen, weakref, module = "micro_reader")]
pub struct Collection {
    name: Py<PyAny>,
    kind: Py<PyAny>,
    index: Py<PyAny>,
    children: Py<PyAny>,
}

impl Collection {
    fn fields(&self, py: Python<'_>) -> Vec<(&'static str, Py<PyAny>)> {
        vec![("name", self.name.clone_ref(py)), ("kind", self.kind.clone_ref(py)),
             ("index", self.index.clone_ref(py)), ("children", self.children.clone_ref(py))]
    }
    fn compared<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tup(py, &[&self.name, &self.kind, &self.index, &self.children])
    }

    /// The checked constructor, for Rust callers.
    pub fn build(py: Python<'_>, name: Py<PyAny>, kind: Py<PyAny>, index: Py<PyAny>, children: Py<PyAny>)
        -> PyResult<Collection> {
        Self::new(py, name, Some(kind), Some(index), children)
    }
}

#[pymethods]
impl Collection {
    #[new]
    #[pyo3(signature = (name, kind=None, index=None, children=d_tuple()))]
    fn new(py: Python<'_>, name: Py<PyAny>, kind: Option<Py<PyAny>>, index: Option<Py<PyAny>>,
           children: Py<PyAny>) -> PyResult<Self> {
        if !name.bind(py).is_instance_of::<PyString>() {
            return Err(PyValueError::new_err(format!("Collection: name must be a string, not {}",
                                                     name.bind(py).repr()?)));
        }
        let children = PyTuple::new(py, children.bind(py).try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
        let types = image_types(py);
        for child in children.iter() {
            let mut ok = child.is_instance_of::<Collection>();
            for t in types.iter() {
                ok = ok || child.is_instance(&t)?;
            }
            if !ok {
                return Err(PyTypeError::new_err(format!(
                    "Collection {}: children must be Collections or Images, not {}", name.bind(py).repr()?,
                    child.repr()?)));
            }
        }
        Ok(Collection { name, kind: kind.unwrap_or_else(|| py.None()), index: index.unwrap_or_else(|| py.None()),
                        children: children.into_any().unbind() })
    }

    #[getter] fn name(&self, py: Python<'_>) -> Py<PyAny> { self.name.clone_ref(py) }
    #[getter] fn kind(&self, py: Python<'_>) -> Py<PyAny> { self.kind.clone_ref(py) }
    #[getter] fn index(&self, py: Python<'_>) -> Py<PyAny> { self.index.clone_ref(py) }
    #[getter] fn children(&self, py: Python<'_>) -> Py<PyAny> { self.children.clone_ref(py) }

    #[classattr]
    fn __match_args__() -> (&'static str, &'static str, &'static str, &'static str) {
        ("name", "kind", "index", "children")
    }

    /// Every image under this collection, depth first (the leaves).
    #[getter]
    fn images<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for child in self.children.bind(py).try_iter()? {
            let child = child?;
            if let Ok(c) = child.cast::<Collection>() {
                for leaf in c.get().images(py)?.iter() {
                    out.append(leaf)?;
                }
            } else {
                out.append(child)?;
            }
        }
        Ok(out)
    }

    /// Each child's name in the tree, in ``children`` order (3.17): a collection's own
    /// ``name``; for an image, its index values that no ancestor holds, as ``tile3`` or
    /// ``view1_illumination0`` (without ``resolution``), or ``image`` when every value is
    /// held. What the ancestors hold follows from this collection's kind.
    #[getter]
    fn names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let kind = self.kind.bind(py);
        let kept = if kind.is_none() { held(None) } else { held(Some(&kind.str()?.to_string())) };
        let mut names: Vec<Bound<'py, PyAny>> = Vec::new();
        for child in self.children.bind(py).try_iter()? {
            let child = child?;
            if let Ok(c) = child.cast::<Collection>() {
                names.push(c.get().name.bind(py).clone());
            } else {
                names.push(PyString::new(py, &image_name(&child, &kept)?).into_any());
            }
        }
        PyTuple::new(py, names)
    }

    fn __richcmp__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>, op: pyo3::basic::CompareOp)
        -> PyResult<Py<PyAny>> {
        let py = slf.py();
        dc_richcmp(py, slf.as_any(), other, op, slf.get().compared(py)?,
                   || other.cast::<Collection>()?.get().compared(py))
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> { self.compared(py)?.hash() }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let kind = self.kind.bind(py);
        let shown = if kind.is_none() { String::new() }
                    else { format!(" {} {}", kind.str()?, self.index.bind(py).str()?) };
        Ok(format!("<micro_reader.Collection {}{shown}: {} children>", self.name.bind(py).repr()?,
                   self.children.bind(py).len()?))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        dc_reduce(slf.as_any(), slf.get().fields(slf.py()).into_iter().map(|(_, v)| v).collect())
    }

    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(slf: &Bound<'py, Self>, changes: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        dc_replace(slf.as_any(), &slf.get().fields(slf.py()), changes)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Axis>()?;
    m.add_class::<CoordinateSystem>()?;
    m.add_class::<Transformation>()?;
    m.add_class::<Collection>()?;
    m.add("IMAGE_TYPES", image_types(m.py()))?;
    m.add("MODELLED_TYPES", PyTuple::new(m.py(), MODELLED_TYPES)?)?;
    Ok(())
}
