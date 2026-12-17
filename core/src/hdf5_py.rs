//! The HDF5 parser (crate micro-reader-formats, module hdf5; Workplan MR5) for Python.
//!
//! Stage 3a: `hdf5_structure`, a file's datasets with their shapes, types, layouts,
//! filters and chunks, so tests compare it with h5py (decision V-3 = a).

use micro_reader_formats::error::{Error, ErrorKind};
use micro_reader_formats::hdf5::objects::{TypeDesc, H5};
use micro_reader_formats::hdf5::structure::{self, Layout};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

fn to_py_err(e: Error) -> PyErr {
    match e.kind {
        ErrorKind::Io => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(format!("{}: {}", e.kind.word(), e)),
    }
}

/// {"superblock", "datasets": [{"path", "shape", "dtype", "itemsize", "layout",
/// "chunk", "chunks": [(offset, address, size, filter mask)], "address", "size",
/// "filters": [(id, flags, values)]}], "external": [(path, file, object)], "notes"}.
#[pyfunction]
fn hdf5_structure<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let s = py.detach(|| structure::open(&p)).map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("superblock", s.superblock)?;
    let list = PyList::empty(py);
    for d in &s.datasets {
        let x = PyDict::new(py);
        x.set_item("path", &d.path)?;
        x.set_item("shape", d.shape.clone())?;
        x.set_item("dtype", &d.dtype.numpy)?;
        x.set_item("itemsize", d.dtype.size)?;
        match &d.layout {
            Layout::Compact { size } => {
                x.set_item("layout", "compact")?;
                x.set_item("size", *size)?;
            }
            Layout::Contiguous { address, size } => {
                x.set_item("layout", "contiguous")?;
                x.set_item("address", if *address == u64::MAX { None } else { Some(*address) })?;
                x.set_item("size", *size)?;
            }
            Layout::Chunked { chunk, chunks } => {
                x.set_item("layout", "chunked")?;
                x.set_item("chunk", chunk.clone())?;
                let c = PyList::empty(py);
                for k in chunks {
                    c.append((k.offset.clone(), k.address, k.size, k.filter_mask))?;
                }
                x.set_item("chunks", c)?;
            }
            Layout::Virtual => x.set_item("layout", "virtual")?,
        }
        let f = PyList::empty(py);
        for fl in &d.filters {
            f.append((fl.id, fl.flags, fl.values.clone()))?;
        }
        x.set_item("filters", f)?;
        list.append(x)?;
    }
    out.set_item("datasets", list)?;
    let attrs = PyDict::new(py);
    for (path, list) in &s.attributes {
        let d = PyDict::new(py);
        for a in list {
            let value = match &a.strings {
                Some(st) => st.iter().map(|b| pyo3::types::PyBytes::new(py, b)).collect::<Vec<_>>().into_pyobject(py)?.into_any(),
                None => pyo3::types::PyBytes::new(py, &a.data).into_any(),
            };
            d.set_item(&a.name, (&a.dtype.numpy, a.shape.clone(), value))?;
        }
        attrs.set_item(path, d)?;
    }
    out.set_item("attributes", attrs)?;
    out.set_item("external", s.external.clone())?;
    out.set_item("notes", s.notes.clone())?;
    Ok(out)
}

/// An element type as nested tuples (backends/_h5_rust.py builds numpy's dtype).
fn type_py<'py>(py: Python<'py>, t: &TypeDesc) -> PyResult<Bound<'py, PyAny>> {
    Ok(match t {
        TypeDesc::Int { size, signed, big } => ("int", *size, *signed, *big).into_pyobject(py)?.into_any(),
        TypeDesc::Float { size, big } => ("float", *size, *big).into_pyobject(py)?.into_any(),
        TypeDesc::String { size, pad, cset } => ("string", *size, *pad, *cset).into_pyobject(py)?.into_any(),
        TypeDesc::Bitfield { size, big } => ("bitfield", *size, *big).into_pyobject(py)?.into_any(),
        TypeDesc::Opaque { size, tag } => ("opaque", *size, tag.as_str()).into_pyobject(py)?.into_any(),
        TypeDesc::Compound { size, members } => {
            let l = PyList::empty(py);
            for (n, o, m) in members {
                l.append((n.as_str(), *o, type_py(py, m)?))?;
            }
            ("compound", *size, l).into_pyobject(py)?.into_any()
        }
        TypeDesc::Reference { size, kind } => ("reference", *size, *kind).into_pyobject(py)?.into_any(),
        TypeDesc::Enum { size, base, names, values } => {
            let l = PyList::empty(py);
            for (n, v) in names.iter().zip(values) {
                l.append((n.as_str(), PyBytes::new(py, v)))?;
            }
            ("enum", *size, type_py(py, base)?, l).into_pyobject(py)?.into_any()
        }
        TypeDesc::VlenString { pad, cset } => ("vlen-str", *pad, *cset).into_pyobject(py)?.into_any(),
        TypeDesc::Vlen { base } => ("vlen", type_py(py, base)?).into_pyobject(py)?.into_any(),
        TypeDesc::Array { dims, base } => ("array", dims.clone(), type_py(py, base)?).into_pyobject(py)?.into_any(),
        TypeDesc::Time { size } => ("time", *size).into_pyobject(py)?.into_any(),
        TypeDesc::Other { class, size } => ("other", *class, *size).into_pyobject(py)?.into_any(),
    })
}

/// An HDF5 file read an object at a time (Workplan MR5, stage 3b), for the h5py
/// stand-in backends/_h5_rust.py.
#[pyclass(frozen, name = "H5Model")]
struct H5Model {
    h: std::sync::Mutex<H5>,
    #[pyo3(get)]
    superblock: u8,
    #[pyo3(get)]
    root: u64,
}

impl H5Model {
    fn lock(&self) -> std::sync::MutexGuard<'_, H5> {
        self.h.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[pymethods]
impl H5Model {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let h = py.detach(|| H5::open(&p)).map_err(to_py_err)?;
        Ok(H5Model { superblock: h.superblock, root: h.root, h: std::sync::Mutex::new(h) })
    }

    /// The object at header address `addr`: {"kind", "links": [(name, kind, addr,
    /// target, file, corder)], "links_tracked", "attrs": [(name, type, shape, data,
    /// strings, corder)], "attrs_tracked", and for a dataset "shape", "type", "layout",
    /// "address", "size", "chunk", "btree", "compact", "filters", "fill", "external"}.
    fn object<'py>(&self, py: Python<'py>, addr: u64) -> PyResult<Bound<'py, PyDict>> {
        let o = py.detach(|| self.lock().object(addr)).map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("kind", o.kind)?;
        let links = PyList::empty(py);
        for l in &o.links {
            links.append((l.name.as_str(), l.kind, l.addr, l.target.as_str(), l.file.as_str(), l.corder))?;
        }
        d.set_item("links", links)?;
        d.set_item("links_tracked", o.links_tracked)?;
        let attrs = PyList::empty(py);
        for a in &o.attrs {
            let strings = a.strings.as_ref().map(|v| v.iter().map(|b| PyBytes::new(py, b)).collect::<Vec<_>>());
            attrs.append((a.name.as_str(), type_py(py, &a.dtype.desc)?, a.shape.clone(), PyBytes::new(py, &a.data),
                          strings, a.corder))?;
        }
        d.set_item("attrs", attrs)?;
        d.set_item("attrs_tracked", o.attrs_tracked)?;
        if let Some(ds) = &o.dataset {
            d.set_item("shape", ds.shape.clone())?;
            d.set_item("type", type_py(py, &ds.dtype.desc)?)?;
            d.set_item("layout", ds.layout)?;
            d.set_item("address", ds.address)?;
            d.set_item("size", ds.size)?;
            d.set_item("chunk", ds.chunk.clone())?;
            d.set_item("btree", ds.btree)?;
            d.set_item("compact", PyBytes::new(py, &ds.compact))?;
            let f = PyList::empty(py);
            for fl in &ds.filters {
                f.append((fl.id, fl.flags, fl.values.clone()))?;
            }
            d.set_item("filters", f)?;
            d.set_item("fill", ds.fill.as_ref().map(|b| PyBytes::new(py, b)))?;
            d.set_item("external", ds.external)?;
        }
        Ok(d)
    }

    /// The chunks of the chunk index at `btree` (`rank` dimensions): [(offset,
    /// address, size, filter mask)] in index order.
    fn chunks<'py>(&self, py: Python<'py>, btree: u64, rank: usize) -> PyResult<Bound<'py, PyList>> {
        let c = py.detach(|| self.lock().chunks(btree, rank)).map_err(to_py_err)?;
        let out = PyList::empty(py);
        for k in &c {
            out.append((pyo3::types::PyTuple::new(py, &k.offset)?, k.address, k.size, k.filter_mask))?;
        }
        Ok(out)
    }

    /// The chunk index as a dict {origin: (address, size, filter mask)}, made here: a
    /// dataset of 87 000 chunks took 0.1 s in Python on its first read (2026-11-30).
    fn chunk_map<'py>(&self, py: Python<'py>, btree: u64, rank: usize) -> PyResult<Bound<'py, PyDict>> {
        let c = py.detach(|| self.lock().chunks(btree, rank)).map_err(to_py_err)?;
        let out = PyDict::new(py);
        for k in &c {
            out.set_item(pyo3::types::PyTuple::new(py, &k.offset)?, (k.address, k.size, k.filter_mask))?;
        }
        Ok(out)
    }

    /// The bytes of `n` variable-length elements stored as `data`.
    fn vlen<'py>(&self, py: Python<'py>, data: &[u8], n: usize) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        let v = self.lock().vlen(data, n).map_err(to_py_err)?;
        Ok(v.iter().map(|b| PyBytes::new(py, b)).collect())
    }

    /// The bytes a variable-length element takes where it is stored.
    fn vlen_size(&self) -> usize {
        self.lock().vlen_size()
    }
}

/// The images of an HDF5 file, built in Rust (micro_reader_formats::hdf5::models; Workplan
/// MR5 / MR56): the backends' `_h5_model.py` only wraps them.
#[pyclass(frozen, name = "H5Files")]
struct H5Files(micro_reader_formats::hdf5::models::Files);

type Q = (f64, &'static str);
/// A channel for Python: (name, colour, emission, excitation).
type ChannelPy = (Option<String>, Option<String>, Option<Q>, Option<Q>);

fn quantity(q: &micro_reader_formats::model::Quantity) -> Q {
    (q.value, q.unit)
}

/// `H5Files.plan`'s answer: (rows, their number, codecs [dict], the tree's files, the
/// datasets read).
type H5Plan<'py> = (Bound<'py, PyBytes>, usize, Bound<'py, PyList>, Vec<String>, Vec<String>);

#[pymethods]
impl H5Files {
    /// `backend`: "hdf5" (Luxendo files, Fiji HDF5) or "ilastik"; `all_levels`:
    /// resolutions="all".
    #[new]
    #[pyo3(signature = (path, backend, mosaic=false, all_levels=false))]
    fn new(py: Python<'_>, path: &str, backend: &str, mosaic: bool, all_levels: bool) -> PyResult<Self> {
        let m = py.detach(|| micro_reader_formats::hdf5::models::Files::open(path, backend, mosaic, all_levels))
            .map_err(crate::errors::to_py_err)?;
        // the model is built: its files' parses are closed (issue #40, point 3)
        m.tree.close_parses();
        Ok(H5Files(m))
    }

    /// {"format", "warnings": [(kind, text)], "images": [{"axes", "shape", "dtype", "name",
    /// "own_name", "index", "read_unit", "pyramid", "listed"}]}.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = &self.0;
        let d = PyDict::new(py);
        d.set_item("format", m.format)?;
        d.set_item("warnings", m.warnings.clone())?;
        d.set_item("placed", m.placed)?;
        d.set_item("path", m.path.to_string_lossy().into_owned())?;
        d.set_item("link_files", m.link_files.iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>())?;
        let images = PyList::empty(py);
        for im in &m.images {
            let e = PyDict::new(py);
            e.set_item("axes", &im.axes)?;
            e.set_item("shape", im.shape.clone())?;
            e.set_item("dtype", &im.dtype)?;
            e.set_item("name", &im.name)?;
            e.set_item("own_name", im.own_name.clone())?;
            e.set_item("label", im.label.clone())?;
            let members: Option<Vec<String>> = match &im.source {
                micro_reader_formats::hdf5::models::Source::Files(c) => Some(c.grid.iter().flatten().flatten()
                    .map(|p| p.to_string_lossy().into_owned()).collect()),
                _ => m.members.as_ref().map(|l| l.iter().map(|p| p.to_string_lossy().into_owned()).collect()),
            };
            e.set_item("members", members)?;
            let mosaic = match &im.source {
                micro_reader_formats::hdf5::models::Source::Mosaic(canvas) => Some(canvas.clone()),
                _ => None,
            };
            e.set_item("mosaic", mosaic)?;
            e.set_item("index", im.index.clone())?;
            e.set_item("read_unit", im.read_unit.clone())?;
            e.set_item("pyramid", im.pyramid.clone())?;
            e.set_item("listed", im.listed)?;
            images.append(e)?;
        }
        d.set_item("images", images)?;
        Ok(d)
    }

    /// Image `k`'s metadata, or None (a pyramid level: level 0's, scaled): {"pixel_sizes":
    /// [(axis, value, unit)], "channels": [(name, colour, emission, excitation)],
    /// "position", "stage_position"}.
    fn metadata<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Option<Bound<'py, PyDict>>> {
        if k >= self.0.images.len() {
            return Ok(None);
        }
        let found = py.detach(|| self.0.metadata(k)).map_err(crate::errors::to_py_err)?;
        let Some(md) = found else { return Ok(None) };
        let d = PyDict::new(py);
        d.set_item("notes", self.0.images[k].notes.clone())?;
        let system = if self.0.bdv.is_some() { "global" } else { self.0.system() };
        d.set_item("system", md.coordinate_system.map(|_| system))?;
        let trip = |l: &Vec<(char, micro_reader_formats::model::Quantity)>| -> Vec<(String, f64, &'static str)> {
            l.iter().map(|(a, q)| (a.to_string(), q.value, q.unit)).collect()
        };
        d.set_item("pixel_sizes", trip(&md.pixel_sizes))?;
        d.set_item("position", trip(&md.position))?;
        d.set_item("stage_position", trip(&md.stage_position))?;
        let ch: Vec<ChannelPy> = md.channels.iter()
            .map(|c| (c.name.clone(), c.color.clone(), c.emission.as_ref().map(quantity), c.excitation.as_ref().map(quantity)))
            .collect();
        d.set_item("channels", ch)?;
        Ok(Some(d))
    }

    /// A BigDataViewer dataset's systems: "global" when an image of `listed` (numbers of
    /// images) is placed in it or has an edge into it, then "registered" (estimated)
    /// when one has an edge into that.
    fn systems(&self, py: Python<'_>, listed: Vec<usize>) -> PyResult<Vec<&'static str>> {
        let Some(state) = &self.0.bdv else { return Ok(Vec::new()) };
        py.detach(|| -> micro_reader_formats::error::Result<Vec<&'static str>> {
            let (mut global, mut registered) = (false, false);
            let mut seen = Vec::new();
            for k in listed {
                let role = state.roles[k];
                if seen.contains(&role) {
                    continue;
                }
                seen.push(role);
                let p = state.placement(role)?;
                global |= !p.position.is_empty() || p.nominal.is_some();
                registered |= p.registered.is_some();
            }
            Ok([(global, "global"), (registered, "registered")].into_iter().filter(|(on, _)| *on).map(|(_, s)| s).collect())
        }).map_err(crate::errors::to_py_err)
    }

    /// Image `k`'s edges over `axes`: [(system, None | (kind, values))], system "global"
    /// or "registered" (BigDataViewer) or "sample" (a turned or mirrored Luxendo stack),
    /// kind "translation" (values: [the shift]) or "affine" (rows); None when the edge
    /// leaves the plane the axes keep.
    #[allow(clippy::type_complexity)]
    fn edges(&self, py: Python<'_>, k: usize, axes: &str)
             -> PyResult<Vec<(&'static str, Option<(&'static str, Vec<Vec<f64>>)>)>> {
        let Some(state) = &self.0.bdv else {
            let edge = self.0.images.get(k).and_then(|im| im.edge);
            return Ok(edge.map(|m| vec![(self.0.system(), micro_reader_formats::hdf5::bigdataviewer::edge(&m, axes))]).unwrap_or_default());
        };
        let p = py.detach(|| state.placement(state.roles[k])).map_err(crate::errors::to_py_err)?;
        let mut out = Vec::new();
        for (m, system) in [(p.nominal, "global"), (p.registered, "registered")] {
            if let Some(m) = m {
                out.push((system, micro_reader_formats::hdf5::bigdataviewer::edge(&m, axes)));
            }
        }
        Ok(out)
    }

    /// Whether the tile pyramids starting at images `bases` could be one mosaic per
    /// angle / illumination (`_BdvFile._mosaic_levels`).
    fn mosaic_possible(&self, py: Python<'_>, bases: Vec<usize>) -> bool {
        let Some(state) = &self.0.bdv else { return false };
        py.detach(|| micro_reader_formats::hdf5::bigdataviewer::mosaic_possible(&self.0.images, state, &bases))
    }

    /// The read plan of image `k`'s block (`ranges` per image axis, the output's byte
    /// `strides`); values never written (missing chunks or datasets) are written into
    /// `out` here.
    fn plan<'py>(&self, py: Python<'py>, k: usize, ranges: Vec<(u64, u64)>, strides: Vec<i64>,
                 out: &Bound<'py, PyAny>) -> PyResult<H5Plan<'py>> {
        let buf: pyo3::buffer::PyBuffer<u8> = pyo3::buffer::PyBuffer::get(out)?;
        if buf.readonly() {
            return Err(PyValueError::new_err("H5Files.plan: out must be writable"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        let plan = py.detach(|| -> micro_reader_formats::error::Result<micro_reader_formats::hdf5::plan::Plan> {
            let plan = self.0.plan(k, &ranges, &strides);
            // planned: the engine reads with its own handles, the parses can go
            self.0.tree.close_parses();
            let plan = plan?;
            for f in &plan.fills {
                fill(addr, len, f)?;
            }
            Ok(plan)
        }).map_err(crate::errors::to_py_err)?;
        let mut bytes = Vec::with_capacity(plan.rows.len() * 17 * 8);
        for r in &plan.rows {
            for v in r {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
        let codecs = PyList::empty(py);
        for c in &plan.codecs {
            let cd = PyDict::new(py);
            cd.set_item("kind", c.kind)?;
            cd.set_item("itemsize", c.itemsize)?;
            cd.set_item("samples", c.samples)?;
            cd.set_item("big_endian", c.big_endian)?;
            cd.set_item("hdf5", c.filters.clone())?;
            cd.set_item("hdf5_mask", c.mask)?;
            codecs.append(cd)?;
        }
        let paths = self.0.tree.paths().iter().map(|p| p.to_string_lossy().into_owned()).collect();
        Ok((PyBytes::new(py, &bytes), plan.rows.len(), codecs, paths, plan.datasets))
    }
}

/// Write a fill rectangle into the output buffer at `addr` (`len` bytes).
fn fill(addr: usize, len: usize, f: &micro_reader_formats::hdf5::plan::Fill) -> micro_reader_formats::error::Result<()> {
    let item = f.value.len();
    if f.shape.contains(&0) {
        return Ok(());
    }
    let total: u64 = f.shape.iter().product();
    let d = f.shape.len();
    for v in 0..total {
        let mut rest = v;
        let mut at = f.dst;
        for k in (0..d).rev() {
            at += (rest % f.shape[k]) as i64 * f.strides[k];
            rest /= f.shape[k];
        }
        if at < 0 || at as usize + item > len {
            return Err(micro_reader_formats::error::Error::new(micro_reader_formats::error::ErrorKind::Malformed,
                                                               "a fill outside the output"));
        }
        // SAFETY: checked against the output buffer the caller holds
        unsafe { std::ptr::copy_nonoverlapping(f.value.as_ptr(), (addr + at as usize) as *mut u8, item) };
    }
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<H5Files>()?;
    m.add_class::<H5Model>()?;
    m.add_function(wrap_pyfunction!(hdf5_structure, m)?)?;
    Ok(())
}
