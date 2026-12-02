//! A JPEG cut at its restart markers (crate micro-reader-formats, module jpeg_restarts)
//! for Python (Workplan MR56): `JpegRestarts`, the index and each band's codestream made
//! in Rust; `_jpeg_restarts` only decodes the bands.

use micro_reader_formats::jpeg_restarts::RestartIndex;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

#[pyclass(frozen, name = "JpegRestarts")]
struct JpegRestarts(RestartIndex);

#[pymethods]
impl JpegRestarts {
    /// The index of the JPEG codestream `data`, or None when it cannot be cut.
    #[staticmethod]
    fn build(py: Python<'_>, data: &[u8]) -> Option<JpegRestarts> {
        py.detach(|| RestartIndex::build(data)).map(JpegRestarts)
    }

    #[getter]
    fn height(&self) -> u64 {
        self.0.height
    }

    #[getter]
    fn width(&self) -> u64 {
        self.0.width
    }

    #[getter]
    fn mcu_rows(&self) -> u64 {
        self.0.mcu_rows
    }

    #[getter]
    fn mcu_height(&self) -> u64 {
        self.0.mcu_height
    }

    #[getter]
    fn group(&self) -> u64 {
        self.0.group
    }

    fn group_bytes(&self, row_bytes: u64) -> u64 {
        self.0.group_bytes(row_bytes)
    }

    fn smallest_band(&self, row_bytes: u64) -> u64 {
        self.0.smallest_band(row_bytes)
    }

    fn bands(&self, y0: u64, y1: u64, groups: u64) -> Vec<(u64, u64)> {
        self.0.bands(y0, y1, groups)
    }

    /// The bytes of the original codestream groups `g0..g1` need: (start, stop).
    fn byte_range(&self, g0: u64, g1: u64) -> (u64, u64) {
        self.0.byte_range(g0, g1)
    }

    /// The JPEG of groups `g0..g1` from `raw` (the bytes `byte_range` names): (codestream,
    /// first image row, end row).
    fn codestream<'py>(&self, py: Python<'py>, raw: &[u8], g0: u64, g1: u64) -> (Bound<'py, PyBytes>, u64, u64) {
        let (data, first, stop) = py.detach(|| self.0.codestream(raw, g0, g1));
        (PyBytes::new(py, &data), first, stop)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<JpegRestarts>()?;
    Ok(())
}
