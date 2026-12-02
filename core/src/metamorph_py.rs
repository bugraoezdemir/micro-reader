//! MetaMorph `.nd` sets (crate micro-reader-formats, module metamorph) for Python
//! (Workplan RP6 and MR56): `MetamorphFiles`, the `.nd` file, its layout, the member
//! files of each stage position, the images (ragged ones with their parts), their
//! metadata and the members' plane set, all made in Rust.

use micro_reader_formats::metamorph;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

/// A set opened as images (`metamorph::model::NdFiles`).
#[pyclass(frozen, name = "MetamorphFiles")]
struct PyNdFiles(std::sync::Arc<metamorph::model::NdFiles>);

#[pymethods]
impl PyNdFiles {
    /// The set of the `.nd` file at `path`; `turbo`: the codecs link libjpeg-turbo.
    #[new]
    fn new(py: Python<'_>, path: &str, turbo: bool) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let f = py.detach(|| metamorph::model::NdFiles::open(&p, turbo)).map_err(to_py_err)?;
        Ok(PyNdFiles(std::sync::Arc::new(f)))
    }

    /// {"layout" {the Layout fields}, "folder", "entries", "warnings" [(kind, text)],
    /// "dtype", "read_unit" (y, x) or None, "shape_yx", "side_files"}.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let f = &self.0;
        let lay = &f.set.layout;
        let l = PyDict::new(py);
        l.set_item("base", &lay.base)?;
        l.set_item("times", lay.times)?;
        l.set_item("timelapse", lay.timelapse)?;
        l.set_item("stages", lay.stages.clone())?;
        l.set_item("stage_on", lay.stage_on)?;
        l.set_item("waves", lay.waves.clone())?;
        l.set_item("wave_on", lay.wave_on)?;
        l.set_item("waves_in_name", lay.waves_in_name)?;
        l.set_item("nz", lay.nz)?;
        l.set_item("z_step", lay.z_step)?;
        let d = PyDict::new(py);
        d.set_item("layout", l)?;
        d.set_item("folder", f.set.folder.to_string_lossy().into_owned())?;
        d.set_item("entries", PyList::new(py, &f.set.entries)?)?;
        d.set_item("warnings", f.set.warnings.clone())?;
        d.set_item("dtype", &f.dtype)?;
        d.set_item("read_unit", f.unit)?;
        d.set_item("shape_yx", f.shape_yx)?;
        d.set_item("side_files", f.side_files.iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>())?;
        Ok(d)
    }

    /// Every image, wholes each followed by its parts: [{"name", "series", "part",
    /// "planes" {(t, c, z): (member, plane in it, planes it holds)}, "shape" (t, c, z),
    /// "channels", "dz", "readable", "own_name", "label", "whole", "parts"}].
    fn images<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for im in &self.0.images {
            let d = PyDict::new(py);
            d.set_item("name", &im.name)?;
            d.set_item("series", im.series)?;
            d.set_item("part", im.part)?;
            let planes = PyDict::new(py);
            for (key, (p, k, n)) in &im.planes {
                planes.set_item(*key, (p.to_string_lossy().into_owned(), *k, *n))?;
            }
            d.set_item("planes", planes)?;
            d.set_item("shape", im.shape)?;
            d.set_item("channels", im.channels.clone())?;
            d.set_item("dz", im.dz)?;
            d.set_item("readable", im.readable)?;
            d.set_item("own_name", im.own_name.clone())?;
            d.set_item("label", im.label.clone())?;
            d.set_item("whole", im.whole)?;
            d.set_item("parts", im.parts.clone())?;
            out.append(d)?;
        }
        Ok(out)
    }

    /// Image `k`'s metadata: {"pixel_sizes" [(axis, value, unit)], "stage_position" [...],
    /// "channels" [name or None], "warnings" [(kind, text)]}.
    fn metadata<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Bound<'py, PyDict>> {
        let f = self.0.clone();
        let m = py.detach(move || f.metadata(k)).map_err(to_py_err)?;
        let d = PyDict::new(py);
        let q = |v: &[(char, micro_reader_formats::model::Quantity)]| -> Vec<(String, f64, &'static str)> {
            v.iter().map(|(a, q)| (a.to_string(), q.value, q.unit)).collect()
        };
        d.set_item("pixel_sizes", q(&m.pixel_sizes))?;
        d.set_item("stage_position", q(&m.stage_position))?;
        d.set_item("channels", m.channels)?;
        d.set_item("warnings", m.warnings)?;
        Ok(d)
    }

    /// The members' plane set (`micro_reader_core.PlaneSet`), shared.
    fn plane_set(&self) -> crate::tiff_py::PyPlaneSet {
        crate::tiff_py::PyPlaneSet(self.0.plane_set.clone())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNdFiles>()?;
    Ok(())
}
