//! micro-reader's value classes in Rust (decided 2026-12-04: no Python class on the Rust
//! route): `Quantity`, `Channel`, `Metadata`, `ReadStats`, `FileGroup` and `Grouping`, with
//! the behaviour the Python dataclasses had: the same constructors and checks, attribute
//! access, equality, hashing (frozen ones), repr, pickling and `__replace__` (what
//! `copy.replace` calls; `dataclasses.replace` does not work on them, a change of the next
//! minor release). Fields hold the Python objects given, as the dataclasses did, so a
//! metadata's dicts are the same dicts on every access.

use std::sync::Mutex;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyString, PyTuple, PyType};
use pyo3::IntoPyObjectExt;

use micro_reader_formats::units;

// -- the dataclass behaviour, shared by every class here ------------------------------

/// `Name(field=repr, ...)`, as a dataclass's repr.
pub(crate) fn dc_repr(name: &str, fields: &[(&str, &Bound<'_, PyAny>)]) -> PyResult<String> {
    let mut parts = Vec::with_capacity(fields.len());
    for (f, v) in fields {
        parts.push(format!("{f}={}", v.repr()?));
    }
    Ok(format!("{name}({})", parts.join(", ")))
}

/// A dataclass's `==` / `!=`: equal when *other* is of the very same class and the
/// compared fields are equal as a tuple; any other comparison is not implemented.
pub(crate) fn dc_richcmp<'py>(py: Python<'py>, slf: &Bound<'py, PyAny>, other: &Bound<'py, PyAny>,
                              op: pyo3::basic::CompareOp, mine: Bound<'py, PyTuple>,
                              theirs: impl FnOnce() -> PyResult<Bound<'py, PyTuple>>) -> PyResult<Py<PyAny>> {
    use pyo3::basic::CompareOp;
    if !matches!(op, CompareOp::Eq | CompareOp::Ne) || !other.get_type().is(&slf.get_type()) {
        return Ok(py.NotImplemented());
    }
    let equal = mine.eq(theirs()?)?;
    Ok((if matches!(op, CompareOp::Eq) { equal } else { !equal }).into_py_any(py)?)
}

/// `cls(**{every field of slf, then changes})`: `dataclasses.replace`'s rule (the checks of
/// the constructor run again).
pub(crate) fn dc_replace<'py>(slf: &Bound<'py, PyAny>, fields: &[(&str, Py<PyAny>)],
                              changes: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
    let py = slf.py();
    let all = PyDict::new(py);
    for (f, v) in fields {
        all.set_item(*f, v.bind(py))?;
    }
    if let Some(c) = changes {
        all.update(c.as_mapping())?;
    }
    slf.get_type().call((), Some(&all))
}

/// `(cls, (field values...))`: how the classes pickle.
pub(crate) fn dc_reduce<'py>(slf: &Bound<'py, PyAny>, values: Vec<Py<PyAny>>) -> PyResult<Bound<'py, PyTuple>> {
    let py = slf.py();
    PyTuple::new(py, [slf.get_type().into_any(), PyTuple::new(py, values)?.into_any()])
}

pub(crate) fn tup<'py>(py: Python<'py>, items: &[&Py<PyAny>]) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, items.iter().map(|v| v.bind(py)))
}

/// `dict(value)`: a new dict of a mapping or of (key, value) pairs.
pub(crate) fn new_dict<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    value.py().get_type::<PyDict>().call1((value,))
}

// signature defaults: an explicit None stays None (as in a dataclass); only an omitted
// argument gets the default
pub(crate) fn d_dict() -> Py<PyAny> { Python::attach(|py| PyDict::new(py).into_any().unbind()) }
pub(crate) fn d_tuple() -> Py<PyAny> { Python::attach(|py| PyTuple::empty(py).into_any().unbind()) }
pub(crate) fn d_false() -> Py<PyAny> {
    Python::attach(|py| pyo3::types::PyBool::new(py, false).to_owned().into_any().unbind())
}
pub(crate) fn d_frozenset() -> Py<PyAny> {
    Python::attach(|py| pyo3::types::PyFrozenSet::empty(py).expect("an empty frozenset").into_any().unbind())
}

// -- Quantity ---------------------------------------------------------------------------

/// A physical value in OME-Zarr's unit name (docs/METADATA.md): `Quantity(0.65,
/// "micrometer")`. It behaves as the pair `(value, unit)` it was (unpacking, `q[0]`,
/// `len`, equality and order with such tuples, hashing), but is no tuple.
#[pyclass(frozen, module = "micro_reader", sequence)]
pub struct Quantity {
    value: Py<PyAny>,
    unit: Py<PyAny>,
}

impl Quantity {
    pub fn of(py: Python<'_>, value: f64, unit: &str) -> Quantity {
        Quantity { value: PyFloat::new(py, value).into_any().unbind(),
                   unit: PyString::new(py, unit).into_any().unbind() }
    }

    fn pair<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tup(py, &[&self.value, &self.unit])
    }
}

/// The text of a unit as `unit_name` reads it: None stays None, anything else is `str()`.
fn unit_text(unit: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    if unit.is_none() { Ok(None) } else { Ok(Some(unit.str()?.to_string())) }
}

#[pymethods]
impl Quantity {
    #[new]
    fn new(value: Py<PyAny>, unit: Py<PyAny>) -> Self {
        Quantity { value, unit }
    }

    #[getter]
    fn value(&self, py: Python<'_>) -> Py<PyAny> { self.value.clone_ref(py) }

    #[getter]
    fn unit(&self, py: Python<'_>) -> Py<PyAny> { self.unit.clone_ref(py) }

    #[classattr]
    fn _fields() -> (&'static str, &'static str) { ("value", "unit") }

    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) { ("value", "unit") }

    fn __len__(&self) -> usize { 2 }

    fn __getitem__<'py>(&self, py: Python<'py>, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.pair(py)?.as_any().get_item(key)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(self.pair(py)?.as_any().try_iter()?.into_any())
    }

    fn __contains__(&self, py: Python<'_>, item: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.pair(py)?.contains(item)
    }

    fn __richcmp__<'py>(&self, py: Python<'py>, other: &Bound<'py, PyAny>, op: pyo3::basic::CompareOp)
        -> PyResult<Py<PyAny>> {
        // as the tuple it was: against a tuple or another Quantity
        let theirs = if let Ok(q) = other.cast::<Quantity>() {
            q.get().pair(py)?.into_any()
        } else if other.is_instance_of::<PyTuple>() {
            other.clone()
        } else {
            return Ok(py.NotImplemented());
        };
        Ok(self.pair(py)?.as_any().rich_compare(theirs, op)?.unbind())
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        self.pair(py)?.hash()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        dc_repr("Quantity", &[("value", self.value.bind(py)), ("unit", self.unit.bind(py))])
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let q = slf.get();
        dc_reduce(slf.as_any(), vec![q.value.clone_ref(slf.py()), q.unit.clone_ref(slf.py())])
    }

    #[pyo3(signature = (**changes))]
    fn _replace<'py>(slf: &Bound<'py, Self>, changes: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        Self::__replace__(slf, changes)
    }

    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(slf: &Bound<'py, Self>, changes: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        let q = slf.get();
        let py = slf.py();
        dc_replace(slf.as_any(), &[("value", q.value.clone_ref(py)), ("unit", q.unit.clone_ref(py))], changes)
    }

    fn _asdict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("value", self.value.bind(py))?;
        d.set_item("unit", self.unit.bind(py))?;
        Ok(d)
    }

    /// This quantity in another unit of the same kind (length or time), so values from
    /// formats that record different units compare (decision MR-3: each value stays in the
    /// file's unit, D1). *unit* is OME-Zarr's name or a spelling files use ("um", "ms",
    /// "nm"). A unit of another kind, or one micro-reader does not know, raises
    /// ``ValueError``.
    fn to<'py>(slf: &Bound<'py, Self>, unit: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let q = slf.get();
        let asked = unit_text(unit)?;
        let Some(name) = units::unit_name(asked.as_deref()) else {
            return Err(PyValueError::new_err(format!(
                "Quantity.to: unknown unit {}; use OME-Zarr's names ('micrometer', 'second', ...) or \
                 spellings such as 'um', 'ms'", unit.repr()?)));
        };
        let own_unit = q.unit.bind(py);
        if own_unit.is_instance_of::<PyString>() && own_unit.extract::<String>()? == name {
            return Ok(slf.clone().into_any());
        }
        let own_text = unit_text(own_unit)?;
        let own = units::unit_name(own_text.as_deref()).filter(|n| units::factor_of(n).is_some());
        let Some(own) = own else {
            return Err(PyValueError::new_err(format!(
                "Quantity.to: {} is no unit micro-reader knows a size of, so it cannot be converted to '{name}'",
                own_unit.repr()?)));
        };
        if units::is_space(name) != units::is_space(own) {
            let kind = |n: &str| if units::is_space(n) { "a length" } else { "a time" };
            return Err(PyValueError::new_err(format!(
                "Quantity.to: {} cannot be converted to '{name}': {} and {}", own_unit.repr()?, kind(own), kind(name))));
        }
        // value * own / target, as Python computes it (an int value multiplies as a float)
        let scaled = q.value.bind(py).mul(units::factor_of(own).unwrap())?
            .div(units::factor_of(name).unwrap())?;
        Ok(Bound::new(py, Quantity { value: scaled.unbind(), unit: PyString::new(py, name).into_any().unbind() })?
            .into_any())
    }
}

// -- Channel ------------------------------------------------------------------------------

/// One channel of an image: its name, colour ('#RRGGBB') and wavelengths.
#[pyclass(frozen, weakref, module = "micro_reader")]
pub struct Channel {
    name: Py<PyAny>,
    color: Py<PyAny>,
    emission_wavelength: Py<PyAny>,
    excitation_wavelength: Py<PyAny>,
}

impl Channel {
    fn fields(&self, py: Python<'_>) -> Vec<(&'static str, Py<PyAny>)> {
        vec![("name", self.name.clone_ref(py)), ("color", self.color.clone_ref(py)),
             ("emission_wavelength", self.emission_wavelength.clone_ref(py)),
             ("excitation_wavelength", self.excitation_wavelength.clone_ref(py))]
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tup(py, &[&self.name, &self.color, &self.emission_wavelength, &self.excitation_wavelength])
    }

    pub fn build(name: Py<PyAny>, color: Py<PyAny>, emission: Py<PyAny>, excitation: Py<PyAny>) -> Channel {
        Channel { name, color, emission_wavelength: emission, excitation_wavelength: excitation }
    }
}

#[pymethods]
impl Channel {
    #[new]
    #[pyo3(signature = (name=None, color=None, emission_wavelength=None, excitation_wavelength=None))]
    fn new(name: Option<Py<PyAny>>, color: Option<Py<PyAny>>, emission_wavelength: Option<Py<PyAny>>,
           excitation_wavelength: Option<Py<PyAny>>, py: Python<'_>) -> Self {
        let none = || py.None();
        Channel { name: name.unwrap_or_else(none), color: color.unwrap_or_else(none),
                  emission_wavelength: emission_wavelength.unwrap_or_else(none),
                  excitation_wavelength: excitation_wavelength.unwrap_or_else(none) }
    }

    #[getter] fn name(&self, py: Python<'_>) -> Py<PyAny> { self.name.clone_ref(py) }
    #[getter] fn color(&self, py: Python<'_>) -> Py<PyAny> { self.color.clone_ref(py) }
    #[getter] fn emission_wavelength(&self, py: Python<'_>) -> Py<PyAny> { self.emission_wavelength.clone_ref(py) }
    #[getter] fn excitation_wavelength(&self, py: Python<'_>) -> Py<PyAny> { self.excitation_wavelength.clone_ref(py) }

    #[classattr]
    fn __match_args__() -> (&'static str, &'static str, &'static str, &'static str) {
        ("name", "color", "emission_wavelength", "excitation_wavelength")
    }

    fn __richcmp__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>, op: pyo3::basic::CompareOp)
        -> PyResult<Py<PyAny>> {
        let py = slf.py();
        dc_richcmp(py, slf.as_any(), other, op, slf.get().values(py)?,
                   || other.cast::<Channel>()?.get().values(py))
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> { self.values(py)?.hash() }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let f = self.fields(py);
        let b: Vec<(&str, Bound<'_, PyAny>)> = f.iter().map(|(n, v)| (*n, v.bind(py).clone())).collect();
        dc_repr("Channel", &b.iter().map(|(n, v)| (*n, v)).collect::<Vec<_>>())
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        dc_reduce(slf.as_any(), slf.get().fields(slf.py()).into_iter().map(|(_, v)| v).collect())
    }

    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(slf: &Bound<'py, Self>, changes: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        dc_replace(slf.as_any(), &slf.get().fields(slf.py()), changes)
    }
}

// -- Metadata -----------------------------------------------------------------------------

/// One image's metadata (docs/METADATA.md); what the file does not say is absent / None.
/// ``pixel_sizes`` / ``position`` / ``stage_position``: axis -> Quantity;
/// ``coordinate_system``: the id of the shared system ``position`` is in, set exactly when
/// the position is not empty (plan I3); ``channels``: a Channel per index of c;
/// ``index_values``: this image's value of its indices that have one (D5).
#[pyclass(frozen, weakref, module = "micro_reader")]
pub struct Metadata {
    pixel_sizes: Py<PyAny>,
    position: Py<PyAny>,
    coordinate_system: Py<PyAny>,
    channels: Py<PyAny>,
    index_values: Py<PyAny>,
    stage_position: Py<PyAny>,
}

impl Metadata {
    fn fields(&self, py: Python<'_>) -> Vec<(&'static str, Py<PyAny>)> {
        vec![("pixel_sizes", self.pixel_sizes.clone_ref(py)), ("position", self.position.clone_ref(py)),
             ("coordinate_system", self.coordinate_system.clone_ref(py)),
             ("channels", self.channels.clone_ref(py)), ("index_values", self.index_values.clone_ref(py)),
             ("stage_position", self.stage_position.clone_ref(py))]
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tup(py, &[&self.pixel_sizes, &self.position, &self.coordinate_system, &self.channels,
                  &self.index_values, &self.stage_position])
    }

    /// The checked constructor, for Rust callers (the reader's images).
    pub fn build(py: Python<'_>, pixel_sizes: Py<PyAny>, position: Py<PyAny>, coordinate_system: Py<PyAny>,
                 channels: Py<PyAny>, index_values: Py<PyAny>, stage_position: Py<PyAny>) -> PyResult<Metadata> {
        Self::new(py, pixel_sizes, position, Some(coordinate_system), channels, index_values, stage_position)
    }
}

#[pymethods]
impl Metadata {
    #[new]
    #[pyo3(signature = (pixel_sizes=d_dict(), position=d_dict(), coordinate_system=None, channels=d_tuple(),
                        index_values=d_dict(), stage_position=d_dict()))]
    fn new(py: Python<'_>, pixel_sizes: Py<PyAny>, position: Py<PyAny>, coordinate_system: Option<Py<PyAny>>,
           channels: Py<PyAny>, index_values: Py<PyAny>, stage_position: Py<PyAny>) -> PyResult<Self> {
        let md = Metadata { pixel_sizes, position, coordinate_system: coordinate_system.unwrap_or_else(|| py.None()),
                            channels, index_values, stage_position };
        let system = md.coordinate_system.bind(py);
        if !system.is_none() && !md.position.bind(py).is_truthy()? {
            return Err(PyValueError::new_err(format!(
                "Metadata: coordinate_system={} with an empty position: an image is placed exactly when it \
                 has both (plan I3); give the position, or coordinate_system=None", system.repr()?)));
        }
        Ok(md)
    }

    #[getter] fn pixel_sizes(&self, py: Python<'_>) -> Py<PyAny> { self.pixel_sizes.clone_ref(py) }
    #[getter] fn position(&self, py: Python<'_>) -> Py<PyAny> { self.position.clone_ref(py) }
    #[getter] fn coordinate_system(&self, py: Python<'_>) -> Py<PyAny> { self.coordinate_system.clone_ref(py) }
    #[getter] fn channels(&self, py: Python<'_>) -> Py<PyAny> { self.channels.clone_ref(py) }
    #[getter] fn index_values(&self, py: Python<'_>) -> Py<PyAny> { self.index_values.clone_ref(py) }
    #[getter] fn stage_position(&self, py: Python<'_>) -> Py<PyAny> { self.stage_position.clone_ref(py) }

    #[classattr]
    fn __match_args__() -> (&'static str, &'static str, &'static str, &'static str, &'static str, &'static str) {
        ("pixel_sizes", "position", "coordinate_system", "channels", "index_values", "stage_position")
    }

    fn __richcmp__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>, op: pyo3::basic::CompareOp)
        -> PyResult<Py<PyAny>> {
        let py = slf.py();
        dc_richcmp(py, slf.as_any(), other, op, slf.get().values(py)?,
                   || other.cast::<Metadata>()?.get().values(py))
    }

    /// As a frozen dataclass: the hash of its fields (dicts make it unhashable).
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> { self.values(py)?.hash() }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let f = self.fields(py);
        let b: Vec<(&str, Bound<'_, PyAny>)> = f.iter().map(|(n, v)| (*n, v.bind(py).clone())).collect();
        dc_repr("Metadata", &b.iter().map(|(n, v)| (*n, v)).collect::<Vec<_>>())
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        dc_reduce(slf.as_any(), slf.get().fields(slf.py()).into_iter().map(|(_, v)| v).collect())
    }

    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(slf: &Bound<'py, Self>, changes: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        dc_replace(slf.as_any(), &slf.get().fields(slf.py()), changes)
    }

    /// This metadata without a position: ``position`` empty and ``coordinate_system`` None,
    /// the rest kept.
    fn unplaced<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let changes = PyDict::new(py);
        changes.set_item("position", PyDict::new(py))?;
        changes.set_item("coordinate_system", py.None())?;
        dc_replace(slf.as_any(), &slf.get().fields(py), Some(&changes))
    }

    /// This metadata for a resolution level whose pixels are *factors* (axis -> float)
    /// times larger than level 0's.
    fn scaled<'py>(slf: &Bound<'py, Self>, factors: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let sizes = PyDict::new(py);
        let own = slf.get().pixel_sizes.bind(py).cast::<PyDict>()?.clone();
        for (axis, q) in own.iter() {
            let factor = factors.call_method1("get", (&axis, 1.0))?;
            let value = q.getattr("value")?.mul(factor)?;
            let unit = q.getattr("unit")?;
            sizes.set_item(axis, Bound::new(py, Quantity { value: value.unbind(), unit: unit.unbind() })?)?;
        }
        let changes = PyDict::new(py);
        changes.set_item("pixel_sizes", sizes)?;
        dc_replace(slf.as_any(), &slf.get().fields(py), Some(&changes))
    }

    /// Metadata of an image the file says nothing of: *n_channels* unnamed channels (at
    /// least one).
    #[classmethod]
    #[pyo3(signature = (n_channels=1))]
    fn unknown<'py>(cls: &Bound<'py, PyType>, n_channels: i64) -> PyResult<Bound<'py, PyAny>> {
        let py = cls.py();
        let channels: Vec<Bound<'_, Channel>> = (0..n_channels.max(1))
            .map(|_| Bound::new(py, Channel::build(py.None(), py.None(), py.None(), py.None())))
            .collect::<PyResult<_>>()?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("channels", PyTuple::new(py, channels)?)?;
        cls.call((), Some(&kwargs))
    }
}

// -- ReadStats ----------------------------------------------------------------------------

/// What an image has read so far; the over-read check of the test harness.
/// ``pixels_returned`` counts the contiguous spans requested (before any step
/// subsampling); ``pixels_read`` what the reader actually had to read or decode. A reader
/// that reads exact rectangles keeps them equal.
#[pyclass(weakref, module = "micro_reader")]
pub struct ReadStats {
    counts: Mutex<(u64, u64, u64)>,
}

impl ReadStats {
    pub fn fresh() -> ReadStats { ReadStats { counts: Mutex::new((0, 0, 0)) } }

    pub fn record(&self, returned: u64, read: u64) {
        let mut c = self.counts.lock().unwrap();
        c.0 += 1;
        c.1 += returned;
        c.2 += read;
    }

    fn get(&self) -> (u64, u64, u64) { *self.counts.lock().unwrap() }
}

#[pymethods]
impl ReadStats {
    #[new]
    #[pyo3(signature = (reads=0, pixels_returned=0, pixels_read=0))]
    fn new(reads: u64, pixels_returned: u64, pixels_read: u64) -> Self {
        ReadStats { counts: Mutex::new((reads, pixels_returned, pixels_read)) }
    }

    #[getter] fn reads(&self) -> u64 { self.get().0 }
    #[setter] fn set_reads(&self, v: u64) { self.counts.lock().unwrap().0 = v; }
    #[getter] fn pixels_returned(&self) -> u64 { self.get().1 }
    #[setter] fn set_pixels_returned(&self, v: u64) { self.counts.lock().unwrap().1 = v; }
    #[getter] fn pixels_read(&self) -> u64 { self.get().2 }
    #[setter] fn set_pixels_read(&self, v: u64) { self.counts.lock().unwrap().2 = v; }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let (reads, returned, read) = slf.borrow().get();
        dc_reduce(slf.as_any(), vec![reads.into_pyobject(py)?.into_any().unbind(),
                                     returned.into_pyobject(py)?.into_any().unbind(),
                                     read.into_pyobject(py)?.into_any().unbind()])
    }

    #[getter]
    fn over_read(&self) -> f64 {
        let (_, returned, read) = self.get();
        if returned == 0 { 1.0 } else { read as f64 / returned as f64 }
    }

    fn add(&self, returned: u64, read: u64) { self.record(returned, read); }

    fn reset(&self) { *self.counts.lock().unwrap() = (0, 0, 0); }

    fn __richcmp__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>, op: pyo3::basic::CompareOp)
        -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let mine = slf.borrow().get();
        dc_richcmp(py, slf.as_any(), other, op, PyTuple::new(py, [mine.0, mine.1, mine.2])?,
                   || { let t = other.cast::<ReadStats>()?.borrow().get(); PyTuple::new(py, [t.0, t.1, t.2]) })
    }

    // a mutable dataclass with __eq__: unhashable
    #[classattr]
    fn __hash__(py: Python<'_>) -> Py<PyAny> { py.None() }

    fn __repr__(&self) -> String {
        let (r, ret, read) = self.get();
        format!("ReadStats(reads={r}, pixels_returned={ret}, pixels_read={read})")
    }
}

// -- FileGroup, Grouping ------------------------------------------------------------------

/// Files that make one image (``group_files``). *kind*: ``"composite"`` -- a main file and
/// its parts, found by the format's rules -- or ``"index"`` -- an index file and the files
/// its images are read from. *main*: the file to open; None when a composite's main file is
/// missing. *expected*: where the main file is, or should be. *format*: the backend that
/// reads the group. *parts*: the given files that belong to *main* (not *main* itself).
/// *members* (index): every file its images are read from. *notes* (index): what opening it
/// said -- missing files, or why it could not be read.
#[pyclass(frozen, weakref, module = "micro_reader")]
pub struct FileGroup {
    kind: Py<PyAny>,
    main: Py<PyAny>,
    expected: Py<PyAny>,
    format: Py<PyAny>,
    parts: Py<PyAny>,
    members: Py<PyAny>,
    notes: Py<PyAny>,
}

impl FileGroup {
    fn fields(&self, py: Python<'_>) -> Vec<(&'static str, Py<PyAny>)> {
        vec![("kind", self.kind.clone_ref(py)), ("main", self.main.clone_ref(py)),
             ("expected", self.expected.clone_ref(py)), ("format", self.format.clone_ref(py)),
             ("parts", self.parts.clone_ref(py)), ("members", self.members.clone_ref(py)),
             ("notes", self.notes.clone_ref(py))]
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        tup(py, &[&self.kind, &self.main, &self.expected, &self.format, &self.parts, &self.members, &self.notes])
    }
}

#[pymethods]
impl FileGroup {
    #[new]
    #[pyo3(signature = (kind, main, expected, format=None, parts=d_tuple(), members=d_frozenset(), notes=d_tuple()))]
    fn new(py: Python<'_>, kind: Py<PyAny>, main: Py<PyAny>, expected: Py<PyAny>, format: Option<Py<PyAny>>,
           parts: Py<PyAny>, members: Py<PyAny>, notes: Py<PyAny>) -> PyResult<Self> {
        Ok(FileGroup { kind, main, expected, format: format.unwrap_or_else(|| py.None()), parts, members, notes })
    }

    #[getter] fn kind(&self, py: Python<'_>) -> Py<PyAny> { self.kind.clone_ref(py) }
    #[getter] fn main(&self, py: Python<'_>) -> Py<PyAny> { self.main.clone_ref(py) }
    #[getter] fn expected(&self, py: Python<'_>) -> Py<PyAny> { self.expected.clone_ref(py) }
    #[getter] fn format(&self, py: Python<'_>) -> Py<PyAny> { self.format.clone_ref(py) }
    #[getter] fn parts(&self, py: Python<'_>) -> Py<PyAny> { self.parts.clone_ref(py) }
    #[getter] fn members(&self, py: Python<'_>) -> Py<PyAny> { self.members.clone_ref(py) }
    #[getter] fn notes(&self, py: Python<'_>) -> Py<PyAny> { self.notes.clone_ref(py) }

    #[classattr]
    fn __match_args__() -> (&'static str, &'static str, &'static str, &'static str, &'static str, &'static str,
                            &'static str) {
        ("kind", "main", "expected", "format", "parts", "members", "notes")
    }

    fn __richcmp__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>, op: pyo3::basic::CompareOp)
        -> PyResult<Py<PyAny>> {
        let py = slf.py();
        dc_richcmp(py, slf.as_any(), other, op, slf.get().values(py)?,
                   || other.cast::<FileGroup>()?.get().values(py))
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> { self.values(py)?.hash() }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let f = self.fields(py);
        let b: Vec<(&str, Bound<'_, PyAny>)> = f.iter().map(|(n, v)| (*n, v.bind(py).clone())).collect();
        dc_repr("FileGroup", &b.iter().map(|(n, v)| (*n, v)).collect::<Vec<_>>())
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        dc_reduce(slf.as_any(), slf.get().fields(slf.py()).into_iter().map(|(_, v)| v).collect())
    }

    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(slf: &Bound<'py, Self>, changes: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        dc_replace(slf.as_any(), &slf.get().fields(slf.py()), changes)
    }
}

/// ``group_files``' result: *groups* (``FileGroup``), *singles* (paths of every other
/// file, as given).
#[pyclass(frozen, weakref, module = "micro_reader")]
pub struct Grouping {
    groups: Py<PyAny>,
    singles: Py<PyAny>,
}

impl Grouping {
    pub fn build(groups: Py<PyAny>, singles: Py<PyAny>) -> Grouping { Grouping { groups, singles } }

    fn fields(&self, py: Python<'_>) -> Vec<(&'static str, Py<PyAny>)> {
        vec![("groups", self.groups.clone_ref(py)), ("singles", self.singles.clone_ref(py))]
    }
}

#[pymethods]
impl Grouping {
    #[new]
    fn new(groups: Py<PyAny>, singles: Py<PyAny>) -> Self { Grouping { groups, singles } }

    #[getter] fn groups(&self, py: Python<'_>) -> Py<PyAny> { self.groups.clone_ref(py) }
    #[getter] fn singles(&self, py: Python<'_>) -> Py<PyAny> { self.singles.clone_ref(py) }

    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) { ("groups", "singles") }

    fn __richcmp__<'py>(slf: &Bound<'py, Self>, other: &Bound<'py, PyAny>, op: pyo3::basic::CompareOp)
        -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let g = slf.get();
        dc_richcmp(py, slf.as_any(), other, op, tup(py, &[&g.groups, &g.singles])?,
                   || { let o = other.cast::<Grouping>()?.get(); tup(py, &[&o.groups, &o.singles]) })
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> { tup(py, &[&self.groups, &self.singles])?.hash() }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        dc_repr("Grouping", &[("groups", self.groups.bind(py)), ("singles", self.singles.bind(py))])
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        dc_reduce(slf.as_any(), slf.get().fields(slf.py()).into_iter().map(|(_, v)| v).collect())
    }

    #[pyo3(signature = (**changes))]
    fn __replace__<'py>(slf: &Bound<'py, Self>, changes: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyAny>> {
        dc_replace(slf.as_any(), &slf.get().fields(slf.py()), changes)
    }
}

// -- PlanePositions --------------------------------------------------------------------

/// Where each plane's first pixel lies, for a file that records a position per plane
/// (``image.plane_positions()``; issue #40, point 6): ``values`` is a read-only float64
/// array over ``axes`` (the image's plane axes, "tcz"; each of size 1 where the positions
/// do not change along it), then ``coordinates`` ("xyz"), in ``units``; NaN where a plane
/// records none. The planes at index 0 hold ``metadata.position``.
#[pyclass(frozen, module = "micro_reader")]
pub struct PlanePositions {
    axes: String,
    coordinates: String,
    units: Py<PyTuple>,
    values: Py<PyAny>,
    coordinate_system: Py<PyAny>,
}

impl PlanePositions {
    /// The crate's positions, in coordinate system *system* (its id, or None).
    pub fn of(py: Python<'_>, p: &micro_reader_formats::model::PlanePositions, system: Option<&str>)
              -> PyResult<PlanePositions> {
        let bytes: Vec<u8> = p.values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let np = py.import("numpy")?;
        let mut shape = p.shape.clone();
        shape.push(p.coordinates.len());
        let values = np.getattr("frombuffer")?
            .call1((pyo3::types::PyBytes::new(py, &bytes), np.getattr("float64")?))?
            .call_method1("reshape", (PyTuple::new(py, &shape)?,))?;
        Ok(PlanePositions {
            axes: p.axes.clone(),
            coordinates: p.coordinates.iter().map(|(a, _)| *a).collect(),
            units: PyTuple::new(py, p.coordinates.iter().map(|(_, u)| *u))?.unbind(),
            values: values.unbind(),
            coordinate_system: system.map_or_else(|| py.None(), |s| PyString::new(py, s).into_any().unbind()),
        })
    }
}

#[pymethods]
impl PlanePositions {
    #[new]
    #[pyo3(signature = (axes, coordinates, units, values, coordinate_system=None))]
    fn new(py: Python<'_>, axes: String, coordinates: String, units: Vec<String>, values: &Bound<'_, PyAny>,
           coordinate_system: Option<Py<PyAny>>) -> PyResult<Self> {
        if units.len() != coordinates.chars().count() {
            return Err(PyValueError::new_err(format!(
                "{} units for coordinates {coordinates:?}", units.len())));
        }
        let np = py.import("numpy")?;
        let values = np.getattr("array")?.call1((values, np.getattr("float64")?))?;
        let shape: Vec<usize> = values.getattr("shape")?.extract()?;
        if shape.len() != axes.chars().count() + 1 || shape.last() != Some(&coordinates.chars().count()) {
            return Err(PyValueError::new_err(format!(
                "values of shape {shape:?}: one axis per plane axis {axes:?}, then one per coordinate {coordinates:?}")));
        }
        values.getattr("flags")?.setattr("writeable", false)?;
        Ok(PlanePositions { axes, coordinates, units: PyTuple::new(py, units)?.unbind(), values: values.unbind(),
                            coordinate_system: coordinate_system.unwrap_or_else(|| py.None()) })
    }

    #[getter] fn axes(&self) -> &str { &self.axes }
    #[getter] fn coordinates(&self) -> &str { &self.coordinates }
    #[getter] fn units(&self, py: Python<'_>) -> Py<PyTuple> { self.units.clone_ref(py) }
    #[getter] fn values(&self, py: Python<'_>) -> Py<PyAny> { self.values.clone_ref(py) }
    #[getter] fn coordinate_system(&self, py: Python<'_>) -> Py<PyAny> { self.coordinate_system.clone_ref(py) }

    /// The values of one coordinate ("x"), over the plane axes.
    fn __getitem__<'py>(&self, py: Python<'py>, coordinate: &str) -> PyResult<Bound<'py, PyAny>> {
        let k = self.coordinates.chars().position(|c| c.to_string() == coordinate).ok_or_else(|| {
            pyo3::exceptions::PyKeyError::new_err(coordinate.to_string())
        })?;
        let ellipsis = py.Ellipsis();
        self.values.bind(py).get_item((ellipsis, k))
    }

    /// The position of one plane as ``metadata.position`` gives it, ``{axis: Quantity}``:
    /// ``at(t=5)``; an axis not named is index 0. A coordinate the plane does not record
    /// is absent.
    #[pyo3(signature = (**plane))]
    fn at<'py>(&self, py: Python<'py>, plane: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyDict>> {
        let values = self.values.bind(py);
        let shape: Vec<usize> = values.getattr("shape")?.extract()?;
        let mut index: Vec<usize> = vec![0; self.axes.chars().count()];
        if let Some(plane) = plane {
            for (name, i) in plane.iter() {
                let name: String = name.extract()?;
                let k = self.axes.chars().position(|c| c.to_string() == name).ok_or_else(|| {
                    pyo3::exceptions::PyKeyError::new_err(format!("{name:?}: the plane axes are {:?}", self.axes))
                })?;
                let i: i64 = i.extract()?;
                if i < 0 {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!("{name}={i}: a plane index is >= 0")));
                }
                index[k] = if shape[k] == 1 { 0 } else if (i as usize) < shape[k] { i as usize } else {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "{name}={i}: the image has {} along {name}", shape[k])));
                };
            }
        }
        let out = PyDict::new(py);
        let units = self.units.bind(py);
        for (k, a) in self.coordinates.chars().enumerate() {
            let mut at: Vec<Bound<'py, PyAny>> = index.iter().map(|i| i.into_pyobject(py).map(|v| v.into_any()))
                .collect::<Result<_, _>>()?;
            at.push(k.into_pyobject(py)?.into_any());
            let v: f64 = values.get_item(PyTuple::new(py, at)?)?.extract()?;
            if !v.is_nan() {
                out.set_item(a.to_string(), Bound::new(py, Quantity {
                    value: PyFloat::new(py, v).into_any().unbind(), unit: units.get_item(k)?.unbind() })?)?;
            }
        }
        Ok(out)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let shape = self.values.bind(py).getattr("shape")?.repr()?.to_string();
        Ok(format!("PlanePositions(axes={:?}, coordinates={:?}, units={}, values=<{shape} float64>, \
                    coordinate_system={})", self.axes, self.coordinates, self.units.bind(py).repr()?,
                   self.coordinate_system.bind(py).repr()?))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PlanePositions>()?;
    m.add_class::<Quantity>()?;
    m.add_class::<Channel>()?;
    m.add_class::<Metadata>()?;
    m.add_class::<ReadStats>()?;
    m.add_class::<FileGroup>()?;
    m.add_class::<Grouping>()?;
    Ok(())
}
