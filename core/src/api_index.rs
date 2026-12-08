//! `normalise_index`: a Python index key into the reader crate's `index::Key`s, and the
//! crate's `normalise` (micro_reader::index) back as Python tuples.  The checks of the
//! old ``_index.py`` are kept exactly: an integer is a Python ``int`` (not ``bool``) or
//! a numpy integer; anything else names its type.

use micro_reader::index::{self, IndexError, Key};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyEllipsis, PyInt, PySlice, PyTuple};

/// Whether *k* is a numpy integer (``isinstance(k, np.integer)``), without importing numpy.
fn is_numpy_integer(k: &Bound<'_, PyAny>) -> PyResult<bool> {
    for base in k.get_type().mro().iter() {
        let module: String = base.getattr("__module__")?.extract().unwrap_or_default();
        if module == "numpy" && base.getattr("__name__")?.extract::<String>()? == "integer" {
            return Ok(true);
        }
    }
    Ok(false)
}

/// An integer's value, clamped to i64 (a larger one is out of bounds anyway).
fn whole(k: &Bound<'_, PyAny>) -> PyResult<i64> {
    let k = k.call_method0("__index__")?;
    match k.extract::<i64>() {
        Ok(v) => Ok(v),
        Err(_) => Ok(if k.lt(0)? { i64::MIN } else { i64::MAX }),
    }
}

/// A slice bound as ``slice.indices`` reads it; Err(()) for one that is no integer.
fn bound(v: &Bound<'_, PyAny>) -> PyResult<Result<Option<i64>, ()>> {
    if v.is_none() {
        return Ok(Ok(None));
    }
    if !v.hasattr("__index__")? {
        return Ok(Err(()));
    }
    whole(v).map(|w| Ok(Some(w)))
}

/// One element of a key.
fn key_of(k: &Bound<'_, PyAny>) -> PyResult<Key> {
    if k.is_instance_of::<PyEllipsis>() {
        return Ok(Key::Ellipsis);
    }
    if let Ok(s) = k.cast::<PySlice>() {
        let (start, stop, step) = (bound(&s.getattr("start")?)?, bound(&s.getattr("stop")?)?,
                                   bound(&s.getattr("step")?)?);
        return Ok(match (start, stop, step) {
            (Ok(start), Ok(stop), Ok(step)) => Key::Slice { start, stop, step },
            _ => Key::BadSlice,
        });
    }
    if (k.is_instance_of::<PyInt>() && !k.is_instance_of::<PyBool>()) || is_numpy_integer(k)? {
        return Ok(Key::Int(whole(k)?));
    }
    Ok(Key::Unsupported)
}

/// A Python key's elements (a non-tuple key is one element).
pub fn keys_of<'py>(key: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    match key.cast::<PyTuple>() {
        Ok(t) => Ok(t.iter().collect()),
        Err(_) => Ok(vec![key.clone()]),
    }
}

/// The crate's `normalise` over a Python key: spans, squeeze, steps (Rust values).
pub fn normalise(key: &Bound<'_, PyAny>, shape: &[usize]) -> PyResult<index::Normalised> {
    let items = keys_of(key)?;
    // the ellipsis count first, as before: '...' twice is refused whatever else is wrong
    let mut keys = Vec::with_capacity(items.len());
    let ellipses = items.iter().filter(|k| k.is_instance_of::<PyEllipsis>()).count();
    if ellipses > 1 {
        return Err(PyIndexError::new_err("an index can only have a single ellipsis ('...')"));
    }
    for k in &items {
        keys.push(key_of(k)?);
    }
    let described = |i: usize| match keys[i] {
        Key::Unsupported => items[i].get_type().name().map(|s| s.to_string()).unwrap_or_default(),
        _ => items[i].str().map(|s| s.to_string()).unwrap_or_default(),
    };
    index::normalise(&keys, shape, described).map_err(|e| match e {
        IndexError::Index(m) => PyIndexError::new_err(m),
        IndexError::Value(m) => PyValueError::new_err(m),
        IndexError::Type(m) => PyTypeError::new_err(m),
    })
}

/// numpy basic-index *key* -> (per-axis (start, stop), axes to squeeze, steps).
///
/// Supports ints (negative too), slices with positive steps, and a single Ellipsis.
/// ``None`` / newaxis, negative steps and fancy indexing raise: they have no meaning at
/// the storage layer.
#[pyfunction]
fn normalise_index<'py>(py: Python<'py>, key: &Bound<'py, PyAny>, shape: Vec<usize>)
    -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyTuple>, Bound<'py, PyTuple>)> {
    let n = normalise(key, &shape)?;
    Ok((PyTuple::new(py, n.spans)?, PyTuple::new(py, n.squeeze)?, PyTuple::new(py, n.steps)?))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(normalise_index, m)?)?;
    Ok(())
}
