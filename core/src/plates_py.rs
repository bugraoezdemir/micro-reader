//! Plates (crate micro-reader-formats, module plates; Workplan RP5, decision MR-17) for
//! Python: each plate format's whole model -- the plate, its wells, the fields with their
//! planes' files, the warnings and the metadata as quantities -- made in Rust.

use micro_reader_formats::model::Quantity;
use micro_reader_formats::plates::{cellomics, cv7000, flex, harmony, incell, jdce, metaxpress, scanr, FieldImage, Member};
use pyo3::types::PyBytes;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::to_py_err;

fn q(v: &Quantity) -> (f64, &'static str) {
    (v.value, v.unit)
}

fn member<'py>(py: Python<'py>, m: &Member) -> PyResult<Bound<'py, PyAny>> {
    let p = m.path.to_string_lossy().into_owned();
    Ok(match m.page {
        Some(page) => (p, page).into_pyobject(py)?.into_any(),
        None => p.into_pyobject(py)?.into_any(),
    })
}

/// The Harmony / Columbus plate of the index at `path`: {"format", "pages", "plate_name",
/// "rows", "columns", "wells" [(row, column)], "warnings", "shape" (t, c, z, y, x),
/// "first" (the first plane's file: path, or (path, page)), "fields" [{"name", "well",
/// "field", "planes" {(t, c, z): file}, "pixel_sizes" {axis: (value, unit)}, "position"
/// {axis: (value, unit)}, "channels" [(name, emission, excitation)]}]}.
#[pyfunction]
#[pyo3(signature = (path, columbus=false))]
fn harmony_plate<'py>(py: Python<'py>, path: &str, columbus: bool) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let h = py.detach(|| harmony::open(&p, columbus)).map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("format", &h.format)?;
    d.set_item("pages", h.pages)?;
    d.set_item("plate_name", &h.plate_name)?;
    d.set_item("rows", h.rows)?;
    d.set_item("columns", h.columns)?;
    d.set_item("wells", h.wells.clone())?;
    d.set_item("warnings", h.warnings.clone())?;
    d.set_item("shape", h.shape)?;
    d.set_item("first", member(py, &h.first)?)?;
    let fields = PyList::empty(py);
    for f in &h.fields {
        let e = PyDict::new(py);
        e.set_item("name", &f.name)?;
        e.set_item("well", f.well)?;
        e.set_item("field", f.field)?;
        let planes = PyDict::new(py);
        for (k, m) in &f.planes {
            planes.set_item(*k, member(py, m)?)?;
        }
        e.set_item("planes", planes)?;
        let sizes = PyDict::new(py);
        for (a, v) in &f.meta.pixel_sizes {
            sizes.set_item(a, q(v))?;
        }
        e.set_item("pixel_sizes", sizes)?;
        let position = PyDict::new(py);
        for (a, v) in &f.meta.position {
            position.set_item(a, q(v))?;
        }
        e.set_item("position", position)?;
        // each timepoint's position when one lies elsewhere (`plane_positions`), else empty
        let timepoints = PyList::empty(py);
        for p in &f.meta.timepoints {
            let at = PyDict::new(py);
            for (a, v) in p {
                at.set_item(a, q(v))?;
            }
            timepoints.append(at)?;
        }
        e.set_item("timepoints", timepoints)?;
        let channels = PyList::empty(py);
        for (name, em, ex) in &f.meta.channels {
            channels.append((name.clone(), em.as_ref().map(q), ex.as_ref().map(q)))?;
        }
        e.set_item("channels", channels)?;
        fields.append(e)?;
    }
    d.set_item("fields", fields)?;
    Ok(d)
}

fn field_image<'py>(py: Python<'py>, f: &FieldImage) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let planes = PyDict::new(py);
    for (k, m) in &f.planes {
        planes.set_item(*k, member(py, m)?)?;
    }
    d.set_item("planes", planes)?;
    d.set_item("shape", f.shape)?;
    d.set_item("channels", f.channels.clone())?;
    d.set_item("dz", f.dz)?;
    d.set_item("part", f.part)?;
    d.set_item("readable", f.readable)?;
    Ok(d)
}

/// The IN Cell plate of the `.xdce` at `path`: {"name", "rows", "columns", "wells",
/// "warnings", "first", "pixel_sizes" {axis: (value, unit)}, "channels" {wave index:
/// (name, excitation, emission)}, "fields" [{"name", "well", "field", "whole", "parts"}]}
/// with each image {"planes" {(t, c, z): file}, "shape" (t, c, z), "channels", "dz",
/// "part", "readable"}.
#[pyfunction]
fn incell_plate<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let m = py.detach(|| incell::open(&p)).map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("name", &m.name)?;
    d.set_item("rows", m.rows)?;
    d.set_item("columns", m.columns)?;
    d.set_item("wells", m.wells.clone())?;
    d.set_item("warnings", m.warnings.clone())?;
    d.set_item("first", member(py, &m.first)?)?;
    let sizes = PyDict::new(py);
    for (a, v) in &m.pixel_sizes {
        sizes.set_item(a, q(v))?;
    }
    d.set_item("pixel_sizes", sizes)?;
    let channels = PyDict::new(py);
    for (k, (name, ex, em)) in &m.channels {
        channels.set_item(k, (name.clone(), ex.as_ref().map(q), em.as_ref().map(q)))?;
    }
    d.set_item("channels", channels)?;
    let fields = PyList::empty(py);
    for f in &m.fields {
        let e = PyDict::new(py);
        e.set_item("name", &f.name)?;
        e.set_item("well", f.well)?;
        e.set_item("field", f.field)?;
        e.set_item("whole", field_image(py, &f.whole)?)?;
        let parts = PyList::empty(py);
        for p in &f.parts {
            parts.append(field_image(py, p)?)?;
        }
        e.set_item("parts", parts)?;
        fields.append(e)?;
    }
    d.set_item("fields", fields)?;
    Ok(d)
}

/// The Cellomics plate(s) of the folder holding the `.C01` at `path` (`multifile` False:
/// the one file): {"sixteen", "shape_yx", "sizes" {axis: um}, "plates" [(name, rows,
/// columns, wells)], "fields" [(name, plate, well, field, [path or None per channel])],
/// "warnings" [(kind, text)]}.
#[pyfunction]
#[pyo3(signature = (path, multifile=true))]
fn cellomics_plate<'py>(py: Python<'py>, path: &str, multifile: bool) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let m = py.detach(|| cellomics::open(&p, multifile)).map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("sixteen", m.sixteen)?;
    d.set_item("shape_yx", m.shape_yx)?;
    let sizes = PyDict::new(py);
    for (a, v) in &m.sizes {
        sizes.set_item(a, v)?;
    }
    d.set_item("sizes", sizes)?;
    let plates = PyList::empty(py);
    for pl in &m.plates {
        plates.append((pl.name.clone(), pl.rows, pl.columns, pl.wells.clone()))?;
    }
    d.set_item("plates", plates)?;
    let fields = PyList::empty(py);
    for f in &m.fields {
        let files: Vec<Option<String>> = f.files.iter().map(|x| x.as_ref().map(|p| p.to_string_lossy().into_owned())).collect();
        fields.append((f.name.clone(), f.plate, f.well, f.field, files))?;
    }
    d.set_item("fields", fields)?;
    d.set_item("warnings", m.warnings.clone())?;
    Ok(d)
}

/// The pixels of the `.C01` plane at `path` (checked against the field's size and depth).
#[pyfunction]
fn cellomics_plane<'py>(py: Python<'py>, path: &str, shape_yx: (i64, i64), sixteen: bool, field: &str) -> PyResult<Bound<'py, PyBytes>> {
    let p = std::path::PathBuf::from(path);
    let b = py.detach(|| cellomics::plane(&p, shape_yx, sixteen, field)).map_err(to_py_err)?;
    Ok(PyBytes::new(py, &b))
}

/// The MetaXpress plate of the `.HTD` at `path`: {"name", "rows", "columns", "wells",
/// "warnings", "shape" (t, c, z), "channel_names" [value or None], "first", "fields"
/// [(name, well, field, {(t, c, z): path})]}.
#[pyfunction]
fn metaxpress_plate<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let m = py.detach(|| metaxpress::open(&p)).map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("name", &m.name)?;
    d.set_item("rows", m.rows)?;
    d.set_item("columns", m.columns)?;
    d.set_item("wells", m.wells.clone())?;
    d.set_item("warnings", m.warnings.clone())?;
    d.set_item("shape", m.shape)?;
    let names = PyList::empty(py);
    for n in &m.channel_names {
        match n {
            None => names.append(py.None())?,
            Some(metaxpress::Value::Bool(b)) => names.append(*b)?,
            Some(metaxpress::Value::Int(i)) => names.append(*i)?,
            Some(metaxpress::Value::Text(t)) => names.append(t)?,
        }
    }
    d.set_item("channel_names", names)?;
    d.set_item("first", member(py, &m.first)?)?;
    let fields = PyList::empty(py);
    for f in &m.fields {
        let planes = PyDict::new(py);
        for (k, mm) in &f.planes {
            planes.set_item(*k, member(py, mm)?)?;
        }
        fields.append((f.name.clone(), f.well, f.field, planes))?;
    }
    d.set_item("fields", fields)?;
    Ok(d)
}

/// The ImageXpress HCS.ai plate of the `.jdce` at `path`: {"name", "rows", "columns",
/// "wells", "warnings", "shape" (t, c, z), "channels" [(name, emission, excitation)],
/// "fields" [{"name", "well", "field", "planes", "pixel_sizes", "position"}]}.
#[pyfunction]
fn jdce_plate<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let m = py.detach(|| jdce::open(&p)).map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("name", &m.name)?;
    d.set_item("rows", m.rows)?;
    d.set_item("columns", m.columns)?;
    d.set_item("wells", m.wells.clone())?;
    d.set_item("warnings", m.warnings.clone())?;
    d.set_item("shape", m.shape)?;
    let channels = PyList::empty(py);
    for (n, em, ex) in &m.channels {
        channels.append((n.clone(), em.as_ref().map(q), ex.as_ref().map(q)))?;
    }
    d.set_item("channels", channels)?;
    let fields = PyList::empty(py);
    for f in &m.fields {
        let e = PyDict::new(py);
        e.set_item("name", &f.name)?;
        e.set_item("well", f.well)?;
        e.set_item("field", f.field)?;
        let planes = PyDict::new(py);
        for (k, mm) in &f.planes {
            planes.set_item(*k, member(py, mm)?)?;
        }
        e.set_item("planes", planes)?;
        let sizes = PyDict::new(py);
        for (a, v) in &f.meta.pixel_sizes {
            sizes.set_item(a, q(v))?;
        }
        e.set_item("pixel_sizes", sizes)?;
        let position = PyDict::new(py);
        for (a, v) in &f.meta.position {
            position.set_item(a, q(v))?;
        }
        e.set_item("position", position)?;
        fields.append(e)?;
    }
    d.set_item("fields", fields)?;
    Ok(d)
}

fn cv_image<'py>(py: Python<'py>, im: &cv7000::Image) -> PyResult<Bound<'py, PyDict>> {
    let f = &im.image;
    let d = PyDict::new(py);
    let planes = PyDict::new(py);
    for (k, m) in &f.planes {
        planes.set_item(*k, member(py, m)?)?;
    }
    d.set_item("planes", planes)?;
    d.set_item("shape", f.shape)?;
    d.set_item("channels", f.channels.clone())?;
    d.set_item("part", f.part)?;
    d.set_item("readable", f.readable)?;
    let sizes = PyDict::new(py);
    for (a, v) in &im.pixel_sizes {
        sizes.set_item(a, q(v))?;
    }
    d.set_item("pixel_sizes", sizes)?;
    let position = PyDict::new(py);
    for (a, v) in &im.position {
        position.set_item(a, q(v))?;
    }
    d.set_item("position", position)?;
    let channels = PyList::empty(py);
    for (name, color, ex, em) in &im.channels {
        channels.append((name.clone(), color.clone(), ex.as_ref().map(q), em.as_ref().map(q)))?;
    }
    d.set_item("descriptions", channels)?;
    Ok(d)
}

/// The CellVoyager measurement of the `.wpi` / `.mrf` / `.mlf` at `path`: {"name", "rows",
/// "columns", "wells", "warnings" [(kind, text)], "first", "shape_hint", "fields" [{"name",
/// "well", "field", "whole", "parts"}]}, each image {"planes", "shape", "channels" [(action,
/// ch, timeline)], "part", "readable", "pixel_sizes", "position", "descriptions" [(name,
/// colour, excitation, emission)]}.
#[pyfunction]
fn cv7000_plate<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let m = py.detach(|| cv7000::open(&p)).map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("name", &m.name)?;
    d.set_item("rows", m.rows)?;
    d.set_item("columns", m.columns)?;
    d.set_item("wells", m.wells.clone())?;
    d.set_item("warnings", m.warnings.clone())?;
    d.set_item("first", member(py, &m.first)?)?;
    d.set_item("shape_hint", m.shape_hint)?;
    let fields = PyList::empty(py);
    for f in &m.fields {
        let e = PyDict::new(py);
        e.set_item("name", &f.name)?;
        e.set_item("well", f.well)?;
        e.set_item("field", f.field)?;
        e.set_item("whole", cv_image(py, &f.whole)?)?;
        let parts = PyList::empty(py);
        for p in &f.parts {
            parts.append(cv_image(py, p)?)?;
        }
        e.set_item("parts", parts)?;
        fields.append(e)?;
    }
    d.set_item("fields", fields)?;
    Ok(d)
}

/// The Opera Flex plate(s) of the folder holding the `.flex` at `path` (`multifile` False:
/// the one file): {"plates" [(name, rows, columns, wells)], "warnings", "fields" [{"name",
/// "plate", "well", "field", "planes" {(t, c, z): (path, page)}, "shape", "names",
/// "pixel_sizes", "position"}]}.
#[pyfunction]
#[pyo3(signature = (path, multifile=true))]
fn flex_plate<'py>(py: Python<'py>, path: &str, multifile: bool) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let m = py.detach(|| flex::open(&p, multifile)).map_err(to_py_err)?;
    let d = PyDict::new(py);
    let plates = PyList::empty(py);
    for pl in &m.plates {
        plates.append((pl.name.clone(), pl.rows, pl.columns, pl.wells.clone()))?;
    }
    d.set_item("plates", plates)?;
    d.set_item("warnings", m.warnings.clone())?;
    let fields = PyList::empty(py);
    for f in &m.fields {
        let e = PyDict::new(py);
        e.set_item("name", &f.name)?;
        e.set_item("plate", f.plate)?;
        e.set_item("well", f.well)?;
        e.set_item("field", f.field)?;
        let planes = PyDict::new(py);
        for (k, mm) in &f.planes {
            planes.set_item(*k, member(py, mm)?)?;
        }
        e.set_item("planes", planes)?;
        e.set_item("shape", f.shape)?;
        e.set_item("names", f.names.clone())?;
        let sizes = PyDict::new(py);
        for (a, v) in &f.pixel_sizes {
            sizes.set_item(a, q(v))?;
        }
        e.set_item("pixel_sizes", sizes)?;
        let position = PyDict::new(py);
        for (a, v) in &f.position {
            position.set_item(a, q(v))?;
        }
        e.set_item("position", position)?;
        fields.append(e)?;
    }
    d.set_item("fields", fields)?;
    Ok(d)
}

/// The scanR plate of the descriptor at `path`: {"kind": "companion", "companion": path,
/// "plan": {"name", "rows", "columns", "wells", "acquisitions", "places"}} when its data
/// folder holds `metadata.ome.xml`, else {"kind": "old", "name", "rows", "columns", "wells",
/// "warnings", "shape", "channels", "pixel_size", "first", "fields" [{"name", "well",
/// "field", "planes", "position"}]}.
#[pyfunction]
fn scanr_plate<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let folder = std::path::absolute(&p).ok().and_then(|a| a.parent().map(|f| f.to_path_buf())).unwrap_or_default();
    // each folder listed once (real-data matrix G4)
    let plate = scanr::Listing::of(&folder).unwrap_or(scanr::Listing(Vec::new()));
    let data = plate.find("data", true);
    let data_listing = match &data {
        Some(d) => Some(scanr::Listing::of(d).map_err(|e| to_py_err(e.into()))?),
        None => None,
    };
    let companion = data_listing.as_ref().and_then(|l| l.find(scanr::COMPANION, false));
    let d = PyDict::new(py);
    if let Some(c) = companion {
        let core = py.detach(|| micro_reader_formats::companion::open(&c, false)).map_err(to_py_err)?;
        let plan = py.detach(|| scanr::plan(&p, &core)).map_err(to_py_err)?;
        d.set_item("kind", "companion")?;
        d.set_item("companion", c.to_string_lossy().into_owned())?;
        let e = PyDict::new(py);
        e.set_item("name", &plan.name)?;
        e.set_item("rows", plan.rows)?;
        e.set_item("columns", plan.columns)?;
        e.set_item("wells", pyo3::types::PySet::new(py, &plan.wells)?)?;
        e.set_item("acquisitions", PyList::empty(py))?;
        let places = PyDict::new(py);
        for (n, at) in &plan.places {
            places.set_item(*n, *at)?;
        }
        e.set_item("places", places)?;
        d.set_item("plan", e)?;
        return Ok(d);
    }
    let Some(data_listing) = data_listing else {
        let shown = folder.to_string_lossy().replace('\\', "\\\\");
        return Err(PyValueError::new_err(format!("'{}': the scanR plate folder '{shown}' has no data folder (its images)",
                                                  path.replace('\\', "\\\\"))));
    };
    let m = py.detach(|| scanr::old(&p, &data_listing, &plate)).map_err(to_py_err)?;
    d.set_item("kind", "old")?;
    d.set_item("name", &m.name)?;
    d.set_item("rows", m.rows)?;
    d.set_item("columns", m.columns)?;
    d.set_item("wells", m.wells.clone())?;
    d.set_item("warnings", m.warnings.clone())?;
    d.set_item("shape", m.shape)?;
    d.set_item("channels", m.channels.clone())?;
    d.set_item("pixel_size", m.pixel_size)?;
    d.set_item("first", member(py, &m.first)?)?;
    let fields = PyList::empty(py);
    for f in &m.fields {
        let e = PyDict::new(py);
        e.set_item("name", &f.name)?;
        e.set_item("well", f.well)?;
        e.set_item("field", f.field)?;
        let planes = PyDict::new(py);
        for (k, mm) in &f.planes {
            planes.set_item(*k, member(py, mm)?)?;
        }
        e.set_item("planes", planes)?;
        let position = PyDict::new(py);
        for (a, v) in &f.position {
            position.set_item(a, q(v))?;
        }
        e.set_item("position", position)?;
        fields.append(e)?;
    }
    d.set_item("fields", fields)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(scanr_plate, m)?)?;
    m.add_function(wrap_pyfunction!(flex_plate, m)?)?;
    m.add_function(wrap_pyfunction!(cv7000_plate, m)?)?;
    m.add_function(wrap_pyfunction!(jdce_plate, m)?)?;
    m.add_function(wrap_pyfunction!(metaxpress_plate, m)?)?;
    m.add_function(wrap_pyfunction!(cellomics_plate, m)?)?;
    m.add_function(wrap_pyfunction!(cellomics_plane, m)?)?;
    m.add_function(wrap_pyfunction!(incell_plate, m)?)?;
    m.add_function(wrap_pyfunction!(harmony_plate, m)?)?;
    Ok(())
}
