//! 3i SlideBook 7 (crate micro-reader-formats, module slidebook7) for Python: `SlideBook7Model`,
//! the slide's image groups and their planes read in Rust (new format: Rust only).

use micro_reader_codecs::decode;
use micro_reader_formats::slidebook7::{self, Slide};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

#[pyclass(frozen, name = "SlideBook7Model")]
struct SlideBook7Model {
    s: Slide,
}

#[pymethods]
impl SlideBook7Model {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let s = py.detach(|| slidebook7::open(&p)).map_err(to_py_err)?;
        Ok(SlideBook7Model { s })
    }

    /// The image groups: [{"name", "unique_id", "info", "folder", "shape" (t, c, z, y, x),
    /// "pixel_size" (µm or None), "plane_spacing" (µm or None), "channel_names",
    /// "exposure_times" (ms), "lens", "magnification", "stage_positions" [(x, y, z)],
    /// "compression" (0 plain, 1 zstd, 5 run-length), "listed_timepoints" (the record's number
    /// when fewer time-point files are present, else None)}].
    fn groups<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for g in &self.s.groups {
            let d = PyDict::new(py);
            d.set_item("name", &g.name)?;
            d.set_item("unique_id", &g.unique_id)?;
            d.set_item("info", &g.info)?;
            d.set_item("folder", g.folder.to_string_lossy())?;
            d.set_item("shape", (g.timepoints, g.channels, g.planes, g.height, g.width))?;
            d.set_item("pixel_size", g.pixel_size)?;
            d.set_item("plane_spacing", g.plane_spacing)?;
            d.set_item("channel_names", g.channel_names.clone())?;
            d.set_item("exposure_times", g.exposure_times.clone())?;
            d.set_item("lens", &g.lens)?;
            d.set_item("magnification", g.magnification)?;
            d.set_item("stage_positions", g.stage_positions.iter().map(|p| (p[0], p[1], p[2])).collect::<Vec<_>>())?;
            d.set_item("compression", g.compression)?;
            d.set_item("listed_timepoints", g.listed_timepoints)?;
            out.append(d)?;
        }
        Ok(out)
    }

    /// Planes `z0..z1` of channel `c` at time point `t` of group `g` into `out` (a writable
    /// C-contiguous buffer of exactly their bytes).
    #[allow(clippy::too_many_arguments)]
    fn read(&self, py: Python<'_>, g: usize, c: u64, t: u64, z0: u64, z1: u64, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf: PyBuffer<u8> = PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("SlideBook7Model.read: out must be a writable, C-contiguous buffer"));
        }
        let group = self.s.groups.get(g).ok_or_else(|| PyValueError::new_err(format!("no image group {g}")))?;
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            group.read(c, t, z0, z1, out, &|data: &[u8], size: usize| {
                let mut o = vec![0u8; size];
                let n = decode::zstd(data, &mut o)?;
                o.truncate(n);
                Ok(o)
            })
        }).map_err(to_py_err)
    }
}

/// Whether `head` is a SlideBook 7 slide record.
#[pyfunction]
fn sldy_is(head: &[u8]) -> bool {
    slidebook7::is_sldy(head)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SlideBook7Model>()?;
    m.add_function(wrap_pyfunction!(sldy_is, m)?)?;
    Ok(())
}
