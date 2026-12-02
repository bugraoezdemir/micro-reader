//! Becker & Hickl SDT (crate micro-reader-formats, module sdt) for Python: `SdtModel`,
//! the image blocks and their histogram bins, read in Rust (new format: Rust only).

use micro_reader_formats::sdt::{self, Sdt};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

#[pyclass(frozen, name = "SdtModel")]
struct SdtModel {
    s: Sdt,
}

#[pymethods]
impl SdtModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let s = py.detach(|| sdt::open(&p)).map_err(to_py_err)?;
        Ok(SdtModel { s })
    }

    /// {"revision", "info", "skipped" [why], "blocks" [{"number", "measurement", "dtype",
    /// "height", "width", "bins", "bin_time" (s), "contents", "compressed"}],
    /// "measurements" [{"mod_type", "date", "time", "tac_r", "tac_g", "adc_re", "pix_time"}]}
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = &self.s;
        let d = PyDict::new(py);
        d.set_item("revision", s.revision)?;
        d.set_item("info", &s.info)?;
        d.set_item("skipped", s.skipped.clone())?;
        let blocks = PyList::empty(py);
        for (k, b) in s.blocks.iter().enumerate() {
            let x = PyDict::new(py);
            x.set_item("number", b.number)?;
            x.set_item("measurement", b.measurement)?;
            x.set_item("dtype", b.dtype)?;
            x.set_item("height", b.height)?;
            x.set_item("width", b.width)?;
            x.set_item("bins", b.bins)?;
            x.set_item("bin_time", s.bin_time(k))?;
            x.set_item("contents", b.contents)?;
            x.set_item("compressed", b.coding != sdt::Coding::Raw)?;
            blocks.append(x)?;
        }
        d.set_item("blocks", blocks)?;
        let ms = PyList::empty(py);
        for m in &s.measurements {
            let x = PyDict::new(py);
            x.set_item("mod_type", &m.mod_type)?;
            x.set_item("date", &m.date)?;
            x.set_item("time", &m.time)?;
            x.set_item("tac_r", m.tac_r)?;
            x.set_item("tac_g", m.tac_g)?;
            x.set_item("adc_re", m.adc_re)?;
            x.set_item("pix_time", m.pix_time)?;
            ms.append(x)?;
        }
        d.set_item("measurements", ms)?;
        Ok(d)
    }

    /// Bins `b0..b1` of block `k` into `out` ((b1 - b0, height, width), native order).
    fn read_bins(&self, py: Python<'_>, k: usize, b0: u64, b1: u64, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("SdtModel.read_bins: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let s = &self.s;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            s.read_bins(k, b0, b1, out)
        }).map_err(to_py_err)
    }
}

/// Whether `head` (a file's first bytes) starts an SDT file.
#[pyfunction]
fn sdt_is(head: &[u8]) -> bool {
    sdt::is_sdt(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SdtModel>()?;
    m.add_function(wrap_pyfunction!(sdt_is, m)?)?;
    Ok(())
}
