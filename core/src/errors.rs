//! A micro-reader-formats error as the Python exception the wrappers expect: OSError for
//! I/O, else ValueError with the error's text ("unsupported: " first for a file not read
//! yet). The warnings due before the error (`Error::warnings`) ride on the exception as
//! its `warnings` attribute, [(kind, text)], for the wrapper to give first
//! (backends/_rust_error.py).

use micro_reader_formats::error::{Error, ErrorKind};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;

pub fn to_py_err(e: Error) -> PyErr {
    let err = match e.kind {
        ErrorKind::Io => PyOSError::new_err(e.to_string()),
        ErrorKind::Unsupported => PyValueError::new_err(format!("unsupported: {e}")),
        _ => PyValueError::new_err(e.to_string()),
    };
    if !e.warnings.is_empty() {
        Python::attach(|py| {
            let _ = err.value(py).setattr("warnings", e.warnings.clone());
        });
    }
    err
}
