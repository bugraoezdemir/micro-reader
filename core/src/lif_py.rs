//! The Leica port (crate micro-reader-formats, module lif; Workplan RP3) for Python.
//!
//! Stage 1: `lif_structure`, a Leica file's images (with the files it references),
//! their memory blocks and sample layouts, so tests compare it with the Python
//! reader (decision V-3 = a).

use micro_reader_formats::error::{Error, ErrorKind};
use micro_reader_formats::lif::structure::{self, Block};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

fn to_py_err(e: Error) -> PyErr {
    match e.kind {
        ErrorKind::Io => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

/// {"format", "sources": [path], "entries": [{"name", "where", "block": ("file",
/// path, offset, size) or ("frames", [(path, offset, size)], size), "layout": dict or
/// ("error", kind, message), "xml"}]}.
#[pyfunction]
fn lif_structure<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let s = py.detach(|| structure::open(&p)).map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("format", s.format.clone())?;
    out.set_item("sources", s.sources.iter().map(|x| x.to_string_lossy().into_owned()).collect::<Vec<_>>())?;
    let entries = PyList::empty(py);
    for e in &s.entries {
        let d = PyDict::new(py);
        d.set_item("name", &e.name)?;
        d.set_item("where", &e.where_)?;
        match &e.block {
            Block::File { path, offset, size } => {
                d.set_item("block", ("file", path.to_string_lossy().into_owned(), *offset, *size))?
            }
            Block::Frames { frames, size } => {
                let f: Vec<(String, u64, u64)> = frames.iter()
                    .map(|(p, o, n)| (p.to_string_lossy().into_owned(), *o, *n)).collect();
                d.set_item("block", ("frames", f, *size))?
            }
        }
        match &e.layout {
            Ok(l) => d.set_item("layout", layout_dict(py, l)?)?,
            Err(err) => d.set_item("layout", ("error", err.kind.word(), err.to_string()))?,
        }
        d.set_item("xml", &e.xml)?;
        entries.append(d)?;
    }
    out.set_item("entries", entries)?;
    Ok(out)
}

/// A layout as a dict: dtype, size, stride, samples, sample_offsets, channel_offsets, extent.
fn layout_dict<'py>(py: Python<'py>, l: &structure::Layout) -> PyResult<Bound<'py, PyDict>> {
    let ld = PyDict::new(py);
    ld.set_item("dtype", l.dtype)?;
    let size = PyDict::new(py);
    for (a, n) in &l.size {
        size.set_item(a, n)?;
    }
    let stride = PyDict::new(py);
    for (a, n) in &l.stride {
        stride.set_item(a, n)?;
    }
    ld.set_item("size", size)?;
    ld.set_item("stride", stride)?;
    ld.set_item("samples", l.samples)?;
    ld.set_item("sample_offsets", l.sample_offsets.clone())?;
    ld.set_item("channel_offsets", l.channel_offsets.clone())?;
    ld.set_item("extent", l.extent())?;
    Ok(ld)
}

/// A Leica file parsed in Rust (Workplan RP3, stage 2): its images, and read plans
/// for the engine of those whose memory block is in a file.
#[pyclass(frozen, name = "LifModel")]
struct LifModel {
    s: structure::LeicaStructure,
}

impl LifModel {
    fn entry(&self, k: usize) -> PyResult<&structure::Entry> {
        self.s.entries.get(k).ok_or_else(|| PyValueError::new_err(format!("no image {k}")))
    }
}

#[pymethods]
impl LifModel {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let s = py.detach(|| structure::open(&p)).map_err(to_py_err)?;
        Ok(LifModel { s })
    }

    /// The file's kind ("lif", "lof", "xlef", ...).
    #[getter]
    fn format(&self) -> Option<String> {
        self.s.format.clone()
    }

    /// Every file the images come from.
    #[getter]
    fn sources(&self) -> Vec<String> {
        self.s.sources.iter().map(|x| x.to_string_lossy().into_owned()).collect()
    }

    /// The images: (name, where, block, xml) as `lif_structure` gives them; without
    /// `xml`, (name, where, block) (the backend asks `facts` and `layout` instead).
    #[pyo3(signature = (xml=true))]
    fn entries<'py>(&self, py: Python<'py>, xml: bool) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for e in &self.s.entries {
            let block = match &e.block {
                Block::File { path, offset, size } =>
                    ("file", path.to_string_lossy().into_owned(), *offset, *size).into_pyobject(py)?.into_any(),
                Block::Frames { frames, size } => {
                    let f: Vec<(String, u64, u64)> = frames.iter()
                        .map(|(p, o, n)| (p.to_string_lossy().into_owned(), *o, *n)).collect();
                    ("frames", f, *size).into_pyobject(py)?.into_any()
                }
            };
            if xml {
                out.append((&e.name, &e.where_, block, &e.xml))?;
            } else {
                out.append((&e.name, &e.where_, block))?;
            }
        }
        Ok(out)
    }

    /// Image `k`'s element XML, as the file stores it.
    fn xml(&self, k: usize) -> PyResult<String> {
        Ok(self.entry(k)?.xml.clone())
    }

    /// Image `k`'s sample layout as `lif_structure` gives it, or None when the layout
    /// was refused (the caller then raises the Python reader's own error).
    fn layout<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Ok(l) = &self.entry(k)?.layout else { return Ok(None) };
        Ok(Some(layout_dict(py, l)?))
    }

    /// What the metadata reads of image `k`'s element (backends/_lif_metadata.py
    /// `facts`): the same dict, taken from the Rust parse.
    fn facts<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Bound<'py, PyDict>> {
        let f = &self.entry(k)?.facts;
        let d = PyDict::new(py);
        let dims = PyList::empty(py);
        for x in &f.dims {
            dims.append((&x[0], &x[1], &x[2], &x[3], &x[4]))?;
        }
        d.set_item("dims", dims)?;
        d.set_item("luts", f.luts.clone())?;
        match &f.setting {
            None => d.set_item("setting", py.None())?,
            Some(s) => {
                let sd = PyDict::new(py);
                sd.set_item("kind", if s.camera { "camera" } else { "confocal" })?;
                sd.set_item("serial", &s.serial)?;
                sd.set_item("stage", (&s.stage[0], &s.stage[1]))?;
                let infos = PyList::empty(py);
                for w in &s.infos {
                    infos.append((&w[0], &w[1], &w[2], &w[3], &w[4], &w[5]))?;
                }
                sd.set_item("infos", infos)?;
                let bands = PyList::empty(py);
                for b in &s.bands {
                    bands.append((&b[0], &b[1]))?;
                }
                sd.set_item("bands", bands)?;
                let dets = PyList::empty(py);
                for x in &s.detectors {
                    dets.append((&x[0], &x[1], &x[2], &x[3]))?;
                }
                sd.set_item("detectors", dets)?;
                d.set_item("setting", sd)?;
            }
        }
        let tiles = |v: &Vec<[Option<String>; 4]>| -> PyResult<Bound<'py, PyList>> {
            let l = PyList::empty(py);
            for t in v {
                l.append((&t[0], &t[1], &t[2], &t[3]))?;
            }
            Ok(l)
        };
        match &f.tile_info {
            None => d.set_item("tile_info", py.None())?,
            Some(i) => {
                let td = PyDict::new(py);
                td.set_item("flags", (&i.flags[0], &i.flags[1], &i.flags[2]))?;
                td.set_item("tiles", tiles(&i.tiles)?)?;
                d.set_item("tile_info", td)?;
            }
        }
        d.set_item("all_tiles", tiles(&f.all_tiles)?)?;
        d.set_item("unique_id", &f.unique_id)?;
        d.set_item("timestamps", &f.timestamps)?;
        d.set_item("described", f.described)?;
        Ok(d)
    }

    /// Why the engine cannot read image `k` (the Python reader does), or None: its
    /// block is made of frame files, or its samples do not lie on whole pixels.
    fn needs_python(&self, k: usize) -> PyResult<Option<String>> {
        let e = self.entry(k)?;
        if !matches!(e.block, Block::File { .. }) {
            return Ok(Some("frame files".into()));
        }
        let Ok(l) = &e.layout else { return Ok(Some("no layout".into())) };
        let sx = l.stride.iter().find(|(a, _)| a == "x").map_or(0, |(_, v)| *v);
        let sy = l.stride.iter().find(|(a, _)| a == "y").map_or(0, |(_, v)| *v);
        if l.itemsize == 0 || sx == 0 || sx % l.itemsize != 0 || sy % sx != 0 {
            return Ok(Some("rows that are no whole number of pixels".into()));
        }
        if l.channel_offsets.iter().chain(&l.sample_offsets).any(|o| o % l.itemsize != 0) {
            return Ok(Some("samples off their size".into()));
        }
        Ok(None)
    }

    /// (itemsize, values per pixel stride): the raw codec of image `k`.
    fn codec(&self, k: usize) -> PyResult<(u64, u64)> {
        let e = self.entry(k)?;
        let l = e.layout.as_ref().map_err(|e| PyValueError::new_err(e.to_string()))?;
        let sx = l.stride.iter().find(|(a, _)| a == "x").map_or(l.itemsize, |(_, v)| *v);
        Ok((l.itemsize, sx / l.itemsize.max(1)))
    }

    /// The engine's plan for image `k`: per plane (its byte offset in the block and
    /// its DST byte offset) and per read sample (its byte offset in the pixel), the
    /// rows y and columns x, one sample each, written at DST + sample * strides[2]
    /// (`strides`: the output's byte strides along rows, columns, samples).
    #[allow(clippy::too_many_arguments)]
    fn plan<'py>(&self, py: Python<'py>, k: usize, planes: Vec<(u64, i64)>, y: (i64, i64), x: (i64, i64),
                 samples: Vec<u64>, strides: [i64; 3]) -> PyResult<(Bound<'py, PyBytes>, usize)> {
        let e = self.entry(k)?;
        let Block::File { offset, .. } = &e.block else {
            return Err(PyValueError::new_err("an image of frame files"));
        };
        let l = e.layout.as_ref().map_err(|e| PyValueError::new_err(e.to_string()))?;
        let sx = l.stride.iter().find(|(a, _)| a == "x").map_or(l.itemsize, |(_, v)| *v);
        let sy = l.stride.iter().find(|(a, _)| a == "y").map_or(0, |(_, v)| *v);
        let ny = l.get("y").unwrap_or(1) as i64;
        let mut rows: Vec<[i64; 17]> = Vec::new();
        for (base, dst) in &planes {
            for (j, s) in samples.iter().enumerate() {
                let total = base + s;
                let in_pixel = total % sx;
                let idx = (in_pixel / l.itemsize) as i64;
                rows.push([0, (offset + total - in_pixel) as i64, 0, 0, -1, ny, (sy / sx) as i64,
                           y.0, y.1, x.0, x.1, idx, idx + 1, dst + j as i64 * strides[2],
                           strides[0], strides[1], strides[2]]);
            }
        }
        let mut bytes = Vec::with_capacity(rows.len() * 17 * 8);
        for r in &rows {
            for v in r {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
        Ok((PyBytes::new(py, &bytes), rows.len()))
    }
}

/// A Leica file's images, their metadata and read plans, built in Rust
/// (micro_reader_formats::lif::model; Workplan MR56): backends/_lif_model.py only wraps them.
#[pyclass(frozen, name = "LeicaFiles")]
struct LeicaFiles(micro_reader_formats::lif::model::Leica, crate::leica_frames::Frames);

type Q = (f64, &'static str);

fn q(v: &micro_reader_formats::model::Quantity) -> Q {
    (v.value, v.unit)
}

fn image_dict<'py>(py: Python<'py>, m: &micro_reader_formats::lif::model::Leica,
                   im: &micro_reader_formats::lif::model::Image, k: usize, tile: bool) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("series", im.series)?;
    d.set_item("index", im.index.clone())?;
    d.set_item("name", &im.name)?;
    d.set_item("axes", &im.axes)?;
    d.set_item("shape", im.shape.clone())?;
    d.set_item("dtype", im.dtype)?;
    d.set_item("tiled", im.tiled)?;
    d.set_item("mosaic", im.mosaic.as_ref().map(|(t, _)| t.clone()))?;
    d.set_item("engine", m.engine_reads(k, tile))?;
    d.set_item("frames", matches!(m.entries[im.series].block, Block::Frames { .. }))?;
    Ok(d)
}

/// `Nd2Files.plan`-like answer: (rows, their number, (itemsize, values per pixel, row
/// bytes), files past `info()["files"]`, values read as the Python reader counts them).
type LeicaPlan<'py> = (Bound<'py, PyBytes>, usize, (u64, u64, u64), Vec<String>, u64);

#[pymethods]
impl LeicaFiles {
    #[new]
    #[pyo3(signature = (path, mosaic=false))]
    fn new(py: Python<'_>, path: &str, mosaic: bool) -> PyResult<Self> {
        py.detach(|| micro_reader_formats::lif::model::Leica::open(path, mosaic))
            .map(|m| LeicaFiles(m, crate::leica_frames::Frames::default()))
            .map_err(crate::errors::to_py_err)
    }

    /// {"format", "sources", "files", "systems": [per series], "images": [dict],
    /// "tiles": [dict]} (an image dict: series, index, name, axes, shape, dtype, tiled,
    /// mosaic: [(tile, y, x)] or None, engine: None or why the engine does not read it).
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = &self.0;
        let out = PyDict::new(py);
        out.set_item("format", m.format.clone())?;
        let s = |p: &std::path::PathBuf| p.to_string_lossy().into_owned();
        out.set_item("sources", m.sources.iter().map(s).collect::<Vec<_>>())?;
        out.set_item("files", m.files.iter().map(s).collect::<Vec<_>>())?;
        out.set_item("systems", m.systems.clone())?;
        let images = PyList::empty(py);
        for (k, im) in m.images.iter().enumerate() {
            images.append(image_dict(py, m, im, k, false)?)?;
        }
        out.set_item("images", images)?;
        let tiles = PyList::empty(py);
        for (k, im) in m.tiles.iter().enumerate() {
            tiles.append(image_dict(py, m, im, k, true)?)?;
        }
        out.set_item("tiles", tiles)?;
        Ok(out)
    }

    /// Image `k`'s metadata (`tile`: tile `k`'s): {"pixel_sizes": [(axis, value, unit)],
    /// "position": [...], "channels": [(name, colour, (value, unit) or None)],
    /// "index_values": [(name, value, unit)], "system": id or None}.
    #[pyo3(signature = (k, tile=false))]
    fn metadata<'py>(&self, py: Python<'py>, k: usize, tile: bool) -> PyResult<Bound<'py, PyDict>> {
        let md = self.0.metadata(k, tile).map_err(crate::errors::to_py_err)?;
        let d = PyDict::new(py);
        let trip = |l: &Vec<(&'static str, micro_reader_formats::model::Quantity)>| -> Vec<(&'static str, f64, &'static str)> {
            l.iter().map(|(a, v)| (*a, v.value, v.unit)).collect()
        };
        d.set_item("pixel_sizes", trip(&md.pixel_sizes))?;
        d.set_item("position", trip(&md.position))?;
        d.set_item("index_values", trip(&md.index_values))?;
        let ch: Vec<(Option<String>, Option<&'static str>, Option<Q>)> =
            md.channels.iter().map(|(n, c, e)| (n.clone(), *c, e.as_ref().map(q))).collect();
        d.set_item("channels", ch)?;
        d.set_item("system", md.system)?;
        Ok(d)
    }

    /// `tile_position` of image `k`'s tile: (FieldX, FieldY, PosX, PosY) or None.
    #[pyo3(signature = (k, tile=false))]
    fn tile_position(&self, k: usize, tile: bool) -> PyResult<Option<(i64, i64, f64, f64)>> {
        let m = &self.0;
        let im = if tile { &m.tiles[k] } else { &m.images[k] };
        if !im.tiled {
            return Ok(None);
        }
        let t = im.index.iter().find(|(a, _)| *a == "tile").map_or(0, |(_, v)| *v as usize);
        micro_reader_formats::lif::model::tile_position(&m.entries[im.series].facts, t).map_err(crate::errors::to_py_err)
    }

    /// The read plan of image `k`'s block (`tile`: of tile `k`): `ranges` and the output's
    /// byte `strides` along its axes.
    #[pyo3(signature = (k, tile, ranges, strides, raw_task_bytes, separate))]
    #[allow(clippy::too_many_arguments)]
    fn plan<'py>(&self, py: Python<'py>, k: usize, tile: bool, ranges: Vec<(i64, i64)>, strides: Vec<i64>,
                 raw_task_bytes: u64, separate: u64) -> PyResult<LeicaPlan<'py>> {
        let (rows, codec, extra, counted) = py.detach(|| self.0.plan_block(k, tile, &ranges, &strides, raw_task_bytes, separate))
            .map_err(crate::errors::to_py_err)?;
        let mut bytes = Vec::with_capacity(rows.len() * 17 * 8);
        for r in &rows {
            for v in r {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
        let extra = extra.iter().map(|p| p.to_string_lossy().into_owned()).collect();
        Ok((PyBytes::new(py, &bytes), rows.len(), codec, extra, counted))
    }

    /// Read image `k`'s block (`tile`: of tile `k`) into `out` (the output's bytes; its
    /// byte `strides` along the image's axes) in Rust, without the engine: XLIF blocks of
    /// TIFF / JPEG / PNG / BMP frame files (decoded whole and cached) and layouts the
    /// engine does not express. Returns the values read as the Python reader counts them.
    #[pyo3(signature = (k, tile, ranges, strides, out, raw_task_bytes, separate, threads=1))]
    #[allow(clippy::too_many_arguments)]
    fn read(&self, py: Python<'_>, k: usize, tile: bool, ranges: Vec<(i64, i64)>, strides: Vec<i64>,
            out: &Bound<'_, PyAny>, raw_task_bytes: u64, separate: u64, threads: usize) -> PyResult<u64> {
        let buf: pyo3::buffer::PyBuffer<u8> = pyo3::buffer::PyBuffer::get(out)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err("LeicaFiles.read: out must be a writable, C-contiguous buffer"));
        }
        let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
        py.detach(|| crate::leica_frames::read(&self.0, &self.1, k, tile, &ranges, &strides, (addr, len),
                                               raw_task_bytes, separate, threads))
            .map_err(crate::errors::to_py_err)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LifModel>()?;
    m.add_class::<LeicaFiles>()?;
    m.add_function(wrap_pyfunction!(lif_structure, m)?)?;
    Ok(())
}
