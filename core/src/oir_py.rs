//! The OIR port (crate micro-reader-formats, module oir; Workplan RP4) for Python.
//!
//! Stage 1: `oir_scan` and `oir_continuations`, so tests compare them with the
//! Python reader's `_scan` and `_continuations` (decision V-3 = a). Stage 2:
//! `OirModel`, the image model, the metadata facts and read plans for the engine.

use micro_reader_formats::error::{Error, ErrorKind};
use micro_reader_formats::model::PLAN_COLUMNS;
use micro_reader_formats::oir::{model, structure};
use pyo3::types::{PyBytes, PyDict};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;

fn to_py_err(e: Error) -> PyErr {
    match e.kind {
        ErrorKind::Io => PyOSError::new_err(e.to_string()),
        ErrorKind::Unsupported => PyValueError::new_err(format!("unsupported: {e}")),
        _ => PyValueError::new_err(e.to_string()),
    }
}

type ScanOut = (Vec<(String, usize, u64, u64)>, Vec<String>, Vec<String>, Vec<(String, (f64, f64, f64))>);

/// (pairs [(uid, file index, pixel offset, length)], frame-properties XML, lsmimage
/// XML, [(channel guid, (r, g, b))]) of the OIR file at `path`.
#[pyfunction]
fn oir_scan(py: Python<'_>, path: &str, file_index: usize) -> PyResult<ScanOut> {
    let p = std::path::PathBuf::from(path);
    let s = py.detach(|| structure::scan(&p, file_index)).map_err(to_py_err)?;
    Ok((s.pairs, s.frames, s.lsm, s.luts))
}

/// (continuation files in number order, numbers missing) of the main file at `path`.
#[pyfunction]
fn oir_continuations(path: &str) -> (Vec<String>, Vec<u32>) {
    let (files, missing) = structure::continuations(std::path::Path::new(path));
    (files.into_iter().map(|p| p.to_string_lossy().into_owned()).collect(), missing)
}

/// The header and tile table of the ETS file at `path`: {"version", "ndim",
/// "components", "color_space", "compression", "quality", "tile", "background",
/// "pyramid", "dtype", "tiles": {(level, coordinates...): (offset, size)}, "top",
/// "levels", "extra_dims"}.
#[pyfunction]
fn ets_file<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use micro_reader_formats::vsi::ets;
    let p = std::path::PathBuf::from(path);
    let e = py.detach(|| ets::open(&p)).map_err(to_py_err)?;
    let d = pyo3::types::PyDict::new(py);
    for (k, v) in [("version", e.version), ("ndim", e.ndim), ("components", e.components),
                   ("color_space", e.color_space), ("compression", e.compression), ("quality", e.quality)] {
        d.set_item(k, v)?;
    }
    d.set_item("tile", e.tile)?;
    d.set_item("background", e.background.to_vec())?;
    d.set_item("pyramid", e.pyramid)?;
    d.set_item("dtype", e.dtype)?;
    let tiles = pyo3::types::PyDict::new(py);
    for (key, offset, size) in &e.tiles {
        tiles.set_item(pyo3::types::PyTuple::new(py, key)?, (*offset, *size))?;
    }
    d.set_item("tiles", tiles)?;
    d.set_item("top", e.top.clone())?;
    d.set_item("levels", e.levels)?;
    d.set_item("extra_dims", e.extra_dims)?;
    Ok(d)
}


/// The OIR image model (stage 2): planes, frame, channels, metadata facts, read plans.
#[pyclass(frozen, name = "OirModel")]
struct OirModel {
    m: model::Oir,
}

#[pymethods]
impl OirModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let m = py.detach(|| model::open(&p)).map_err(to_py_err)?;
        Ok(OirModel { m })
    }

    /// The main file and its continuation files.
    #[getter]
    fn paths(&self) -> Vec<String> {
        self.m.paths.iter().map(|p| p.to_string_lossy().into_owned()).collect()
    }

    /// The model's plain fields: missing, has_pairs, has_frames, has_lsm, width, height,
    /// depth, lambdas, times, zs (file numbers), channels (guids), luts {guid: (r, g, b)},
    /// lit {laser id: transmissivity}, z_steps.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = &self.m;
        let d = PyDict::new(py);
        d.set_item("missing", m.missing.clone())?;
        d.set_item("has_pairs", m.has_pairs)?;
        d.set_item("has_frames", m.has_frames)?;
        d.set_item("has_lsm", m.has_lsm)?;
        d.set_item("width", m.width)?;
        d.set_item("height", m.height)?;
        d.set_item("depth", m.depth)?;
        d.set_item("lambdas", m.lambdas.clone())?;
        d.set_item("times", m.times.clone())?;
        d.set_item("zs", m.zs.clone())?;
        d.set_item("channels", m.channels.clone())?;
        let luts = PyDict::new(py);
        for (g, v) in &m.luts {
            if !luts.contains(g)? {
                luts.set_item(g, *v)?;
            }
        }
        d.set_item("luts", luts)?;
        let lit = PyDict::new(py);
        for (k, v) in &m.lit {
            lit.set_item(k, *v)?;
        }
        d.set_item("lit", lit)?;
        d.set_item("z_steps", m.z_steps.clone())?;
        Ok(d)
    }

    /// The channels' metadata facts: {guid: {"name", "length" [(axis, text)], "units"
    /// {axis: text}, "band" [texts], "lasers" [ids]}}.
    fn facts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (g, f) in &self.m.facts {
            let e = PyDict::new(py);
            e.set_item("name", &f.name)?;
            e.set_item("length", f.length.clone())?;
            let u = PyDict::new(py);
            for (k, v) in &f.units {
                u.set_item(k, v)?;
            }
            e.set_item("units", u)?;
            e.set_item("band", f.band.clone())?;
            e.set_item("lasers", f.lasers.clone())?;
            d.set_item(g, e)?;
        }
        Ok(d)
    }

    /// The planes: {(lambda, t, c, z) indices: [(file index, offset, length, start)]}.
    fn planes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.m.planes {
            d.set_item(*k, v.clone())?;
        }
        Ok(d)
    }

    /// The position along `axis` of frame (lambda, t, z) (file numbers), or None.
    fn frame_position(&self, lam: u64, t: u64, z: u64, axis: &str) -> Option<f64> {
        self.m.frame_position(lam, t, z, axis)
    }

    /// The read plan of emission band `lam` over ranges `t`, `c`, `z`, `y`, `x` (index
    /// space), the output's byte strides along t, c, z, y, x: (rows as int64 bytes, rows).
    /// FILE is the file index (`paths`), CODEC 0 raw of the sample size, CODEC 1 raw bytes
    /// (a sample that a block boundary splits, read as its bytes from each block).
    #[allow(clippy::too_many_arguments)]
    fn plan<'py>(&self, py: Python<'py>, lam: usize, t: (usize, usize), c: (usize, usize), z: (usize, usize),
                 y: (u64, u64), x: (u64, u64), strides: [i64; 5]) -> PyResult<(Bound<'py, PyBytes>, usize)> {
        let mut rows: Vec<[i64; PLAN_COLUMNS]> = Vec::new();
        for ti in t.0..t.1 {
            for ci in c.0..c.1 {
                for zi in z.0..z.1 {
                    let dst = (ti - t.0) as i64 * strides[0] + (ci - c.0) as i64 * strides[1] + (zi - z.0) as i64 * strides[2];
                    self.m.plan((lam, ti, ci, zi), y, x, dst, [strides[3], strides[4]], &mut rows).map_err(to_py_err)?;
                }
            }
        }
        let mut bytes = Vec::with_capacity(rows.len() * PLAN_COLUMNS * 8);
        for r in &rows {
            for v in r {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
        Ok((PyBytes::new(py, &bytes), rows.len()))
    }
}

/// An ETS file (stage 2): its header, and read plans for the engine.
#[pyclass(frozen, name = "EtsModel")]
struct EtsModel {
    e: micro_reader_formats::vsi::ets::Ets,
    index: std::collections::HashMap<Vec<i32>, (u64, u32)>,
}

#[pymethods]
impl EtsModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        use micro_reader_formats::vsi::ets;
        let p = std::path::PathBuf::from(path);
        let e = py.detach(|| ets::open(&p)).map_err(to_py_err)?;
        let index = e.index();
        Ok(EtsModel { e, index })
    }

    /// The header as `ets_file` gives it, without the tiles.
    fn header<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let e = &self.e;
        let d = PyDict::new(py);
        for (k, v) in [("version", e.version), ("ndim", e.ndim), ("components", e.components),
                       ("color_space", e.color_space), ("compression", e.compression), ("quality", e.quality)] {
            d.set_item(k, v)?;
        }
        d.set_item("tile", e.tile)?;
        d.set_item("background", e.background.to_vec())?;
        d.set_item("pyramid", e.pyramid)?;
        d.set_item("dtype", e.dtype)?;
        d.set_item("top", e.top.clone())?;
        d.set_item("levels", e.levels)?;
        d.set_item("extra_dims", e.extra_dims)?;
        Ok(d)
    }

    /// The read plan of `level` for `planes` [(other coordinates, plane's byte offset in
    /// the output)], rows `y`, columns `x`, components `s`, output byte strides along y,
    /// x, components: (rows as int64 bytes, rows). FILE 0; CODEC 0 the ETS's compression.
    #[allow(clippy::too_many_arguments)]
    fn plan<'py>(&self, py: Python<'py>, level: i32, planes: Vec<(Vec<i32>, i64)>, y: (i64, i64), x: (i64, i64),
                 s: (i64, i64), strides: [i64; 3]) -> PyResult<(Bound<'py, PyBytes>, usize)> {
        let rows = micro_reader_formats::vsi::ets::plan(&self.e, &self.index, level, &planes, y, x, s, strides);
        let mut bytes = Vec::with_capacity(rows.len() * PLAN_COLUMNS * 8);
        for r in &rows {
            for v in r {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
        Ok((PyBytes::new(py, &bytes), rows.len()))
    }
}

fn tree_py<'py>(py: Python<'py>, n: &micro_reader_formats::vsi::tree::Node) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
    use micro_reader_formats::vsi::tree::Value;
    let value: Bound<'py, PyAny> = match &n.value {
        Value::None => py.None().into_bound(py),
        Value::Int(v) => v.into_pyobject(py)?.into_any(),
        Value::UInt(v) => v.into_pyobject(py)?.into_any(),
        Value::Float(v) => v.into_pyobject(py)?.into_any(),
        Value::Bool(v) => v.into_pyobject(py)?.to_owned().into_any(),
        Value::Text(v) => v.into_pyobject(py)?.into_any(),
        Value::Ints(v) => pyo3::types::PyList::new(py, v)?.into_any(),
        Value::Floats(v) => pyo3::types::PyList::new(py, v)?.into_any(),
        Value::Rgb(v) => pyo3::types::PyList::new(py, v)?.into_any(),
    };
    let children: Vec<Bound<'py, pyo3::types::PyTuple>> = n.children.iter().map(|c| tree_py(py, c)).collect::<PyResult<_>>()?;
    pyo3::types::PyTuple::new(py, [n.tag.into_pyobject(py)?.into_any(), n.code.into_pyobject(py)?.into_any(),
                                   n.extended.into_pyobject(py)?.to_owned().into_any(), n.second.into_pyobject(py)?.into_any(),
                                   value, pyo3::types::PyList::new(py, children)?.into_any()])
}

/// The metadata tree of the `.vsi` at `path` as nested (tag, code, extended, second,
/// value, [children]) (backends/_vsi_tree.read_tree).
#[pyfunction]
fn vsi_tree<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
    let data = std::fs::read(path).map_err(|e| PyOSError::new_err(format!("{path}: {e}")))?;
    let root = py.detach(|| micro_reader_formats::vsi::tree::read_tree(&data));
    tree_py(py, &root)
}

/// The `.omp2info` index at `path`: {"map", "overlap", "groups": [{"areas": [(image,
/// xIndex, yIndex)], "info": {areaLeft, areaTop, areaWidth, areaHeight} or None}]}, the
/// texts as written (None where an element is missing).
#[pyfunction]
fn omp2info_index<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let data = std::fs::read(path).map_err(|e| PyOSError::new_err(format!("{path}: {e}")))?;
    let ix = micro_reader_formats::oir::omp2info::read(&data).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let d = PyDict::new(py);
    d.set_item("map", &ix.map)?;
    d.set_item("overlap", &ix.overlap)?;
    let groups = pyo3::types::PyList::empty(py);
    for g in &ix.groups {
        let e = PyDict::new(py);
        e.set_item("areas", g.areas.clone())?;
        match &g.info {
            Some(info) => {
                let i = PyDict::new(py);
                for (k, v) in ["areaLeft", "areaTop", "areaWidth", "areaHeight"].iter().zip(info) {
                    i.set_item(k, v)?;
                }
                e.set_item("info", i)?;
            }
            None => e.set_item("info", py.None())?,
        }
        groups.append(e)?;
    }
    d.set_item("groups", groups)?;
    Ok(d)
}

fn vsi_value<'py>(py: Python<'py>, v: &micro_reader_formats::vsi::tree::Value) -> PyResult<Bound<'py, PyAny>> {
    use micro_reader_formats::vsi::tree::Value;
    Ok(match v {
        Value::None => py.None().into_bound(py),
        Value::Int(x) => x.into_pyobject(py)?.into_any(),
        Value::UInt(x) => x.into_pyobject(py)?.into_any(),
        Value::Float(x) => x.into_pyobject(py)?.into_any(),
        Value::Bool(x) => x.into_pyobject(py)?.to_owned().into_any(),
        Value::Text(x) => x.into_pyobject(py)?.into_any(),
        Value::Ints(x) => pyo3::types::PyList::new(py, x)?.into_any(),
        Value::Floats(x) => pyo3::types::PyList::new(py, x)?.into_any(),
        Value::Rgb(x) => pyo3::types::PyList::new(py, x)?.into_any(),
    })
}

/// The VSI image model (decision MR-17): the images of a `.vsi` (its volumes paired with
/// the ETS files of its image folder) or of a bare ETS, their metadata facts, read plans.
#[pyclass(frozen, name = "VsiModel")]
struct VsiModel {
    v: micro_reader_formats::vsi::model::Vsi,
    index: Vec<std::collections::HashMap<Vec<i32>, (u64, u32)>>,
}

#[pymethods]
impl VsiModel {
    #[new]
    #[pyo3(signature = (path, folder=None))]
    fn new(py: Python<'_>, path: &str, folder: Option<&str>) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let f = folder.map(std::path::PathBuf::from);
        let v = py.detach(|| micro_reader_formats::vsi::model::open(&p, f.as_deref())).map_err(to_py_err)?;
        let index = v.images.iter().map(|im| im.ets.index()).collect();
        Ok(VsiModel { v, index })
    }

    #[getter]
    fn bare(&self) -> bool {
        self.v.bare
    }

    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.v.warnings.clone()
    }

    /// Per image: stack, ets_path, name, own_name, size (rows, cols), slots {dimension:
    /// slot}, extents (t, c, z), levels, components, dtype, background, tile, facts
    /// ({"scale", "origin", "unit", "z" (value, unit) or None, "steps" {dimension: (value,
    /// unit)}, "channels" [(name, wavelength, colour)]} or None).
    fn images<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyList>> {
        let out = pyo3::types::PyList::empty(py);
        for im in &self.v.images {
            let d = PyDict::new(py);
            d.set_item("stack", im.stack)?;
            d.set_item("ets_path", im.ets_path.to_string_lossy().into_owned())?;
            d.set_item("name", &im.name)?;
            d.set_item("own_name", &im.own_name)?;
            d.set_item("size", im.size)?;
            let slots = PyDict::new(py);
            for (k, v) in &im.slots {
                slots.set_item(k, v)?;
            }
            d.set_item("slots", slots)?;
            d.set_item("extents", im.extents)?;
            d.set_item("levels", im.ets.levels)?;
            d.set_item("components", im.ets.components)?;
            d.set_item("dtype", im.ets.dtype)?;
            d.set_item("background", im.ets.background.to_vec())?;
            d.set_item("tile", im.ets.tile)?;
            d.set_item("compression", im.ets.compression)?;
            match &im.facts {
                None => d.set_item("facts", py.None())?,
                Some(f) => {
                    let e = PyDict::new(py);
                    e.set_item("scale", f.scale.clone())?;
                    e.set_item("origin", f.origin.clone())?;
                    e.set_item("unit", vsi_value(py, &f.unit)?)?;
                    match &f.z {
                        Some((v, u)) => e.set_item("z", (vsi_value(py, v)?, vsi_value(py, u)?))?,
                        None => e.set_item("z", py.None())?,
                    }
                    let steps = PyDict::new(py);
                    for (k, v, u) in &f.steps {
                        steps.set_item(k, (vsi_value(py, v)?, vsi_value(py, u)?))?;
                    }
                    e.set_item("steps", steps)?;
                    let ch = pyo3::types::PyList::empty(py);
                    for (n, w, c) in &f.channels {
                        // a colour from an RGB list is its last (r, g, b), as on the Python route
                        let colour = match c {
                            micro_reader_formats::vsi::tree::Value::Rgb(t) if t.len() == 1 => t[0].into_pyobject(py)?.into_any(),
                            other => vsi_value(py, other)?,
                        };
                        ch.append((vsi_value(py, n)?, vsi_value(py, w)?, colour))?;
                    }
                    e.set_item("channels", ch)?;
                    d.set_item("facts", e)?;
                }
            }
            out.append(d)?;
        }
        Ok(out)
    }

    /// The read plan of image `k`'s `level`: planes [(t, c, z, byte offset in the output)],
    /// rows `y`, columns `x`, components `s`, output byte strides along y, x, components.
    /// FILE 0 is the image's ETS; CODEC 0 its compression.
    #[allow(clippy::too_many_arguments)]
    fn plan<'py>(&self, py: Python<'py>, k: usize, level: i32, planes: Vec<(i64, i64, i64, i64)>, y: (i64, i64),
                 x: (i64, i64), s: (i64, i64), strides: [i64; 3]) -> PyResult<(Bound<'py, PyBytes>, usize)> {
        let index = self.index.get(k).ok_or_else(|| PyValueError::new_err(format!("no image {k}")))?;
        let rows = self.v.plan(k, index, level, &planes, y, x, s, strides);
        let mut bytes = Vec::with_capacity(rows.len() * PLAN_COLUMNS * 8);
        for r in &rows {
            for v in r {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
        Ok((PyBytes::new(py, &bytes), rows.len()))
    }
}

/// The tiling set of the `.omp2info` at `path` (decision MR-17): {"map", "missing" [tile
/// names not found], "groups": [{"tiles": [(name, xIndex, yIndex, (corner x, corner y)
/// nm, found path or None)], "step": (x, y) nm}]}.
#[pyfunction]
fn omp2info_set<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let s = micro_reader_formats::oir::omp2info::set(&p).map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("map", &s.map)?;
    d.set_item("missing", s.missing.clone())?;
    let groups = pyo3::types::PyList::empty(py);
    for (tiles, step) in &s.groups {
        let g = PyDict::new(py);
        let list = pyo3::types::PyList::empty(py);
        for t in tiles {
            list.append((t.name.clone(), t.x_index, t.y_index, t.corner,
                         t.found.as_ref().map(|f| f.to_string_lossy().into_owned())))?;
        }
        g.set_item("tiles", list)?;
        g.set_item("step", *step)?;
        groups.append(g)?;
    }
    d.set_item("groups", groups)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(omp2info_set, m)?)?;
    m.add_class::<VsiModel>()?;
    m.add_function(wrap_pyfunction!(omp2info_index, m)?)?;
    m.add_class::<EtsModel>()?;
    m.add_function(wrap_pyfunction!(vsi_tree, m)?)?;
    m.add_class::<OirModel>()?;
    m.add_function(wrap_pyfunction!(ets_file, m)?)?;
    m.add_function(wrap_pyfunction!(oir_scan, m)?)?;
    m.add_function(wrap_pyfunction!(oir_continuations, m)?)?;
    Ok(())
}
