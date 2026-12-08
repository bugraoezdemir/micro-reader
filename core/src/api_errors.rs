//! micro-reader's exceptions and warnings, defined here for both of its routes (decided
//! 2026-12-04: no Python class left on the Rust route). Their module is `micro_reader`, which
//! re-exports every one of them, so an error pickled in one process unpickles in another as
//! the same class (they must survive pickling across processes, which native exception
//! objects such as JPype's Java errors do not).

use pyo3::exceptions::{PyException, PyUserWarning};
use pyo3::prelude::*;

pyo3::create_exception!(micro_reader, MicroReaderError, PyException,
    "Base class for all micro-reader errors.");
pyo3::create_exception!(micro_reader, UnsupportedFormatError, MicroReaderError,
    "No backend recognises the file, or it uses a feature not supported yet.");
pyo3::create_exception!(micro_reader, CorruptFileError, MicroReaderError,
    "The file is recognised but inconsistent, e.g. truncated.");
pyo3::create_exception!(micro_reader, NotInItsSet, CorruptFileError,
    "A file's UUID is not the one its set lists: CQ1's MIP index and its files.  As a\n\
plate such a set cannot be read; by its series it can.");
pyo3::create_exception!(micro_reader, MemoryLimitError, MicroReaderError,
    "A block that must be decoded whole does not fit the memory budget.");
pyo3::create_exception!(micro_reader, InvariantError, MicroReaderError,
    "The spatial model's invariants (plan 3.22) do not hold for a file: a\n\
coordinate system id that is not one micro-reader makes or not unique\n\
(I1), a position in a system the file does not declare or an estimated\n\
one (I2), a position and a coordinate system given without each other\n\
(I3), or an edge whose end is neither (I5).  A backend bug.");

pyo3::create_exception!(micro_reader, MissingImagesWarning, PyUserWarning,
    "A file set lists images whose files are missing; they are left out\n\
(docs/HCS.md).");
pyo3::create_exception!(micro_reader, CompositeWarning, PyUserWarning,
    "A part of a composite format was read on its own because its main file\n\
is missing, or a part could not be told apart from another file\n\
(docs/COMPOSITE.md).");
pyo3::create_exception!(micro_reader, CompanionWarning, PyUserWarning,
    "An OME companion set's metadata came from somewhere other than the file\n\
opened, a member path had to be resolved differently than written, or the\n\
companion's bytes had to be read in another encoding than its XML\n\
declares (docs/COMPANION.md).");
pyo3::create_exception!(micro_reader, SkewedGridWarning, PyUserWarning,
    "The file's sampling grid has axes that are not perpendicular (a\n\
crystallographic unit cell with angles other than 90 degrees, e.g. an MRC\n\
map).  The image is read as stored, with the true sampling distance along\n\
each grid axis; an axis-aligned image (OME-Zarr before 0.6) cannot hold\n\
the skew.");
pyo3::create_exception!(micro_reader, StoredValuesWarning, PyUserWarning,
    "The file stores its pixels in a form that is not the measured values, and\n\
micro-reader reads the measured ones; the warning says what was changed\n\
(e.g. an older scanR plate's 12-bit values stored with the top bit set).");
pyo3::create_exception!(micro_reader, PlateLayoutWarning, PyUserWarning,
    "A plate's wells lie outside the layout its file describes (e.g. a slide\n\
holder whose records address the wells of the slide in it); the layout\n\
is grown to hold them (docs/HCS.md).");
pyo3::create_exception!(micro_reader, DamagedFileWarning, PyUserWarning,
    "The file is damaged; micro-reader recovered what it could.  Check or\n\
re-copy the file: other readers will fail or return wrong pixels.");

/// The exception class for one of the crate's error kinds (`ErrorKind::python_name`):
/// micro-reader's own, or the built-in one it names.
pub fn error_class<'py>(py: Python<'py>, name: &str) -> Bound<'py, pyo3::types::PyType> {
    use pyo3::exceptions::{PyFileNotFoundError, PyKeyError, PyOSError, PyTypeError, PyValueError, PyIndexError};
    match name {
        "OSError" => py.get_type::<PyOSError>(),
        "FileNotFoundError" => py.get_type::<PyFileNotFoundError>(),
        "ValueError" => py.get_type::<PyValueError>(),
        "KeyError" => py.get_type::<PyKeyError>(),
        "TypeError" => py.get_type::<PyTypeError>(),
        "IndexError" => py.get_type::<PyIndexError>(),
        "CorruptFileError" => py.get_type::<CorruptFileError>(),
        "UnsupportedFormatError" => py.get_type::<UnsupportedFormatError>(),
        "InvariantError" => py.get_type::<InvariantError>(),
        "MemoryLimitError" => py.get_type::<MemoryLimitError>(),
        "NotInItsSet" => py.get_type::<NotInItsSet>(),
        _ => py.get_type::<MicroReaderError>(),
    }
}

/// The warning class for one of the crate's warning categories (`Category::python_name`).
pub fn warning_class<'py>(py: Python<'py>, name: &str) -> Bound<'py, pyo3::types::PyType> {
    match name {
        "MissingImagesWarning" => py.get_type::<MissingImagesWarning>(),
        "CompositeWarning" => py.get_type::<CompositeWarning>(),
        "CompanionWarning" => py.get_type::<CompanionWarning>(),
        "SkewedGridWarning" => py.get_type::<SkewedGridWarning>(),
        "StoredValuesWarning" => py.get_type::<StoredValuesWarning>(),
        "PlateLayoutWarning" => py.get_type::<PlateLayoutWarning>(),
        "DamagedFileWarning" => py.get_type::<DamagedFileWarning>(),
        _ => py.get_type::<PyUserWarning>(),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("MicroReaderError", py.get_type::<MicroReaderError>())?;
    m.add("UnsupportedFormatError", py.get_type::<UnsupportedFormatError>())?;
    m.add("CorruptFileError", py.get_type::<CorruptFileError>())?;
    m.add("NotInItsSet", py.get_type::<NotInItsSet>())?;
    m.add("MemoryLimitError", py.get_type::<MemoryLimitError>())?;
    m.add("InvariantError", py.get_type::<InvariantError>())?;
    m.add("MissingImagesWarning", py.get_type::<MissingImagesWarning>())?;
    m.add("CompositeWarning", py.get_type::<CompositeWarning>())?;
    m.add("CompanionWarning", py.get_type::<CompanionWarning>())?;
    m.add("SkewedGridWarning", py.get_type::<SkewedGridWarning>())?;
    m.add("StoredValuesWarning", py.get_type::<StoredValuesWarning>())?;
    m.add("PlateLayoutWarning", py.get_type::<PlateLayoutWarning>())?;
    m.add("DamagedFileWarning", py.get_type::<DamagedFileWarning>())?;
    Ok(())
}
