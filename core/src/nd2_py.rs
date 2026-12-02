//! The ND2 port (crate micro-reader-formats, module nd2; Workplan RP2) for Python.
//!
//! Stage 1: `nd2_structure`, a file's chunk map, decoded metadata, attributes,
//! loops and frame chunks, so tests compare it with the Python parser (decision
//! V-3 = a).

use micro_reader_formats::error::{Error, ErrorKind};
use micro_reader_formats::nd2::{meta, model, structure};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

fn to_py_err(e: Error) -> PyErr {
    match e.kind {
        ErrorKind::Io => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

/// The structure of the ND2 file at `path`: {"version": (major, minor), "chunks":
/// [(name, offset, size)], "picture", "experiment" (decoded metadata), "attributes":
/// dict, "loops": [(kind, count, level)], "frames": {number: header offset}}.
#[pyfunction]
fn nd2_structure<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let s = py.detach(|| structure::open(&p)).map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("version", s.version)?;
    let chunks = PyList::empty(py);
    for (name, at, size) in &s.chunks {
        chunks.append((PyBytes::new(py, name), *at, *size))?;
    }
    out.set_item("chunks", chunks)?;
    out.set_item("picture", crate::tiff_py::meta_value(py, &s.picture)?)?;
    out.set_item("experiment", crate::tiff_py::meta_value(py, &s.experiment)?)?;
    let a = &s.attributes;
    let attrs = PyDict::new(py);
    for (k, v) in [("height", a.height), ("width", a.width), ("width_bytes", a.width_bytes),
                   ("components", a.components), ("channels", a.channels), ("bits_in_memory", a.bits_in_memory),
                   ("sequence_count", a.sequence_count)] {
        attrs.set_item(k, v)?;
    }
    attrs.set_item("compression", a.compression)?;
    out.set_item("attributes", attrs)?;
    let loops = PyList::empty(py);
    for l in &s.loops {
        loops.append((l.kind, l.count, l.level))?;
    }
    out.set_item("loops", loops)?;
    let frames = PyDict::new(py);
    for (n, at) in &s.frames {
        frames.set_item(n, at)?;
    }
    out.set_item("frames", frames)?;
    Ok(out)
}

/// An ND2 file parsed in Rust (Workplan RP2, stage 2): the structure, each frame's
/// data range (read from its chunk header when first needed, as the Python parser
/// does), and read plans for the engine.
#[pyclass(frozen, name = "Nd2Model")]
struct Nd2Model {
    s: structure::Nd2Structure,
    path: std::path::PathBuf,
    /// frame number -> offset of its chunk header
    headers: std::collections::HashMap<u64, u64>,
    /// frame number -> (offset of its chunk's data, the timestamp; its length), or
    /// None for a header that cannot be read; filled on demand
    ranges: std::sync::Mutex<std::collections::HashMap<u64, Option<(u64, u64)>>>,
}

/// Each frame chunk starts with a float64 timestamp.
const TIMESTAMP_BYTES: u64 = 8;

impl Nd2Model {
    fn samples(&self) -> i64 {
        let a = &self.s.attributes;
        if a.channels > 0 { a.components / a.channels } else { 1 }
    }

    fn itemsize(&self) -> i64 {
        self.s.attributes.bits_in_memory / 8
    }

    /// The chunk data ranges (start, length) of frames `ns`, reading the headers not
    /// read yet (one file handle for all of them); frames never written or with a
    /// header that cannot be read are left out.
    fn ranges(&self, ns: &[u64]) -> std::collections::HashMap<u64, (u64, u64)> {
        self.ranges_with(ns, None)
    }

    /// `ranges`, reading through `file` (an open handle of this file) when given.
    fn ranges_with(&self, ns: &[u64], file: Option<&std::fs::File>) -> std::collections::HashMap<u64, (u64, u64)> {
        let mut cache = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
        let missing: Vec<(u64, u64)> = ns.iter().filter(|n| !cache.contains_key(n))
            .filter_map(|n| self.headers.get(n).map(|&at| (*n, at))).collect();
        if !missing.is_empty() {
            let opened = if file.is_none() { Some(std::fs::File::open(&self.path)) } else { None };
            let f: std::io::Result<&std::fs::File> = match (file, &opened) {
                (Some(f), _) => Ok(f),
                (None, Some(Ok(f))) => Ok(f),
                (None, Some(Err(e))) => Err(std::io::Error::new(e.kind(), e.to_string())),
                (None, None) => unreachable!(),
            };
            match f.and_then(|f| f.metadata().map(|m| (m.len(), f))) {
                Ok((len, f)) => {
                    let r = structure::Reader::new(f, len);
                    for (n, at) in missing {
                        cache.insert(n, structure::data_offset(&r, at).ok());
                    }
                }
                Err(_) => {
                    for (n, _) in missing {
                        cache.insert(n, None);
                    }
                }
            }
        }
        ns.iter().filter_map(|n| cache.get(n).copied().flatten().map(|v| (*n, v))).collect()
    }

    fn range(&self, n: u64) -> Option<(u64, u64)> {
        self.ranges(&[n]).get(&n).copied()
    }

    fn size(&self, kind: &str) -> i64 {
        self.s.loops.iter().find(|l| l.kind == kind).map(|l| l.count).unwrap_or(1)
    }

    fn frame_number(&self, t: i64, p: i64, z: i64) -> i64 {
        let mut n = 0;
        for l in &self.s.loops {
            let i = match l.kind { "T" => t, "P" => p, _ => z };
            n = n * l.count + i;
        }
        n
    }
}

#[pymethods]
impl Nd2Model {
    #[new]
    fn new(py: Python<'_>, path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let s = py.detach(|| structure::open(&p)).map_err(to_py_err)?;
        let headers = s.frames.iter().copied().collect();
        Ok(Nd2Model { s, path: p, headers, ranges: std::sync::Mutex::new(std::collections::HashMap::new()) })
    }

    /// The structure as `nd2_structure` gives it (without the chunk map); `trees`:
    /// with the decoded picture metadata and experiment (else `trees()` gives them).
    #[pyo3(signature = (trees=true))]
    fn structure<'py>(&self, py: Python<'py>, trees: bool) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("version", self.s.version)?;
        if trees {
            out.set_item("picture", crate::tiff_py::meta_value(py, &self.s.picture)?)?;
            out.set_item("experiment", crate::tiff_py::meta_value(py, &self.s.experiment)?)?;
        }
        let a = &self.s.attributes;
        let attrs = PyDict::new(py);
        for (k, v) in [("height", a.height), ("width", a.width), ("width_bytes", a.width_bytes),
                       ("components", a.components), ("channels", a.channels), ("bits_in_memory", a.bits_in_memory),
                       ("sequence_count", a.sequence_count)] {
            attrs.set_item(k, v)?;
        }
        attrs.set_item("compression", a.compression)?;
        out.set_item("attributes", attrs)?;
        let loops = PyList::empty(py);
        for l in &self.s.loops {
            loops.append((l.kind, l.count, l.level))?;
        }
        out.set_item("loops", loops)?;
        let frames = PyDict::new(py);
        for (n, at) in &self.s.frames {
            frames.set_item(n, at)?;
        }
        out.set_item("frames", frames)?;
        Ok(out)
    }

    /// (picture metadata, experiment) as decoded, as dicts.
    fn trees<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        Ok((crate::tiff_py::meta_value(py, &self.s.picture)?, crate::tiff_py::meta_value(py, &self.s.experiment)?))
    }

    /// The mean interval (ms) between the frames of position `p`, from the stamps of
    /// its first and last frame written (`Nd2Parser.time_step`); None for one frame,
    /// stamps that do not grow, or a frame whose stamp cannot be found.
    fn time_step(&self, py: Python<'_>, path: &str, p: i64) -> PyResult<Option<f64>> {
        let written: Vec<i64> = (0..self.size("T"))
            .filter(|&t| self.headers.contains_key(&(self.frame_number(t, p, 0) as u64))).collect();
        if written.len() < 2 {
            return Ok(None);
        }
        let (first, last) = (written[0], *written.last().unwrap());
        let (nf, nl) = (self.frame_number(first, p, 0) as u64, self.frame_number(last, p, 0) as u64);
        let path = std::path::PathBuf::from(path);
        // one handle for the frame headers and both stamps (two small reads, as Python)
        let read = py.detach(|| -> std::io::Result<Option<(f64, f64)>> {
            let f = std::fs::File::open(&path)?;
            let found = self.ranges_with(&[nf, nl], Some(&f));
            let (Some(a), Some(b)) = (found.get(&nf), found.get(&nl)) else { return Ok(None) };
            let len = f.metadata()?.len();
            let r = structure::Reader::new(&f, len);
            let stamp = |at: u64| -> std::io::Result<f64> {
                let b = r.read_at(at, 8)?;
                let b: [u8; 8] = b.try_into().map_err(|_| std::io::Error::from(std::io::ErrorKind::UnexpectedEof))?;
                Ok(f64::from_le_bytes(b))
            };
            Ok(Some((stamp(a.0)?, stamp(b.0)?)))
        }).map_err(|e| PyOSError::new_err(e.to_string()))?;
        let Some(read) = read else { return Ok(None) };
        let step = (read.1 - read.0) / (last - first) as f64;
        Ok(if step > 0.0 { Some(step) } else { None })
    }

    /// Image metadata of position `p` (`_nd2_metadata.nd2_metadata`), for an image
    /// of `c` channels and `y` x `x` pixels with frame interval `time_step` (ms):
    /// {"sizes": [(axis, value)], "channels": [(name, colour, emission, excitation)],
    /// "position": (x, y) or None, "periods_warnings": n}; None where the Python code
    /// would raise (the caller then keeps it).
    #[pyo3(signature = (p, c, y, x, time_step=None))]
    fn metadata<'py>(&self, py: Python<'py>, p: usize, c: i64, y: i64, x: i64, time_step: Option<f64>)
                     -> PyResult<Option<Bound<'py, PyDict>>> {
        let Ok(m) = meta::metadata(&self.s.picture, &self.s.experiment, p, c, y, x, time_step) else { return Ok(None) };
        let out = PyDict::new(py);
        out.set_item("sizes", m.sizes)?;
        let channels = PyList::empty(py);
        for ch in &m.channels {
            let name = match &ch.name {
                Some(v) => crate::tiff_py::meta_value(py, v)?,
                None => py.None().into_bound(py),
            };
            channels.append((name, ch.color.clone(), ch.emission, ch.excitation))?;
        }
        out.set_item("channels", channels)?;
        out.set_item("position", m.position)?;
        out.set_item("periods_warnings", m.periods_warnings)?;
        Ok(Some(out))
    }

    /// Whether the images can have a position (`_nd2_metadata.placed`); None where the
    /// Python code would raise.
    fn placed(&self) -> Option<bool> {
        meta::placed(&self.s.picture).ok()
    }

    /// The XY points' `dPosName` values (`_xy_points`), None where Python would raise.
    fn point_names<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyList>>> {
        let Ok(points) = meta::xy_points(&self.s.experiment) else { return Ok(None) };
        let out = PyList::empty(py);
        for pt in &points {
            out.append(crate::tiff_py::meta_value(py, &pt.name)?)?;
        }
        Ok(Some(out))
    }

    /// The order the file stores `samples` RGB samples in, e.g. "BGR"
    /// (`nd2.stored_sample_order`), or None.
    fn sample_order(&self, samples: usize) -> Option<String> {
        meta::stored_sample_order(&self.s.picture, samples).map(|v| v.into_iter().collect())
    }

    /// (offset of frame `n`'s pixels or stream, its length), or None.
    fn frame_data(&self, n: u64) -> Option<(u64, u64)> {
        self.range(n).map(|(start, length)| (start + TIMESTAMP_BYTES, length.saturating_sub(TIMESTAMP_BYTES)))
    }

    /// Offset of frame `n`'s timestamp, or None.
    fn stamp_at(&self, n: u64) -> Option<u64> {
        self.range(n).map(|r| r.0)
    }

    /// Why the engine cannot read this file's frames (the Python reader does), or
    /// None: lossy frames, rows that are no whole number of pixels, "lossless"
    /// frames of `stream_bytes` or more (streamed in parts).
    fn needs_python(&self, stream_bytes: u64) -> Option<String> {
        let a = &self.s.attributes;
        let pixel = a.components * self.itemsize();
        if a.compression == Some("lossy") {
            return Some("lossy ND2 compression".into());
        }
        if pixel <= 0 || a.width_bytes % pixel != 0 || a.width_bytes < a.width * pixel {
            return Some("rows that are no whole number of pixels".into());
        }
        if !matches!(a.bits_in_memory, 8 | 16 | 32) {
            return Some(format!("{} bits in memory", a.bits_in_memory));
        }
        if a.compression == Some("lossless") && (a.height * a.width_bytes) as u64 >= stream_bytes {
            return Some("lossless frames streamed in parts".into());
        }
        None
    }

    /// The codec of the frames: ("raw" or "zlib", itemsize, samples per pixel).
    fn codec(&self) -> (&'static str, i64, i64) {
        let kind = if self.s.attributes.compression == Some("lossless") { "zlib" } else { "raw" };
        (kind, self.itemsize(), self.s.attributes.components)
    }

    /// The engine's plan for position `p`: per t, c, z of the ranges, the rectangle
    /// y, x and samples s (read samples; `stored`: read sample -> stored position)
    /// of its frame, written at DST (a byte offset; `strides`: the output's byte
    /// strides along t, c, z, y, x, s). Frames never written are left out.
    #[pyo3(signature = (p, t, c, z, y, x, s, strides, stored=None))]
    #[allow(clippy::too_many_arguments)]
    fn plan<'py>(&self, py: Python<'py>, p: i64, t: (i64, i64), c: (i64, i64), z: (i64, i64), y: (i64, i64),
                 x: (i64, i64), s: (i64, i64), strides: [i64; 6], stored: Option<Vec<i64>>)
                 -> PyResult<(Bound<'py, PyBytes>, usize)> {
        let a = &self.s.attributes;
        let samples = self.samples();
        let pixel = a.components * self.itemsize();
        let cols = if pixel > 0 { a.width_bytes / pixel } else { a.width };
        let lossless = a.compression == Some("lossless");
        let mut rows: Vec<[i64; 17]> = Vec::new();
        let wanted: Vec<u64> = (t.0..t.1).flat_map(|ti| (z.0..z.1).map(move |zi| (ti, zi)))
            .map(|(ti, zi)| self.frame_number(ti, p, zi) as u64).collect();
        let found = self.ranges(&wanted);
        for ti in t.0..t.1 {
            for zi in z.0..z.1 {
                let n = self.frame_number(ti, p, zi) as u64;
                let Some(&(start, length)) = found.get(&n) else { continue };
                let (off, len) = (start + TIMESTAMP_BYTES, length.saturating_sub(TIMESTAMP_BYTES));
                if samples == 1 && stored.is_none() {
                    // one sample per channel: the frame's channels are its samples, written
                    // a channel stride apart, so one row reads the frame once for all of
                    // them (a row per channel read it once per channel)
                    let base = (ti - t.0) * strides[0] + (zi - z.0) * strides[2];
                    rows.push([0, off as i64, if lossless { len as i64 } else { 0 }, 0, -1, a.height, cols,
                               y.0, y.1, x.0, x.1, c.0, c.1, base, strides[3], strides[4], strides[1]]);
                    continue;
                }
                for ci in c.0..c.1 {
                    let base = (ti - t.0) * strides[0] + (ci - c.0) * strides[1] + (zi - z.0) * strides[2];
                    let mut row = |c0: i64, c1: i64, dst: i64| {
                        rows.push([0, off as i64, if lossless { len as i64 } else { 0 }, 0, -1, a.height, cols,
                                   y.0, y.1, x.0, x.1, ci * samples + c0, ci * samples + c1, dst,
                                   strides[3], strides[4], strides[5]]);
                    };
                    match &stored {
                        None => row(s.0, s.1, base),
                        Some(order) => {
                            for si in s.0..s.1 {
                                let st = order[si as usize];
                                row(st, st + 1, base + (si - s.0) * strides[5]);
                            }
                        }
                    }
                }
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

/// The images of an ND2 file, or of the NIS-Elements well-plate run it belongs to, built
/// in Rust (micro_reader_formats::nd2::model; Workplan MR56): backends/_nd2_model.py only
/// wraps them.
#[pyclass(frozen, name = "Nd2Files")]
struct Nd2Files(model::Nd2Files);

fn meta_dict<'py>(py: Python<'py>, m: &meta::Metadata) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("sizes", m.sizes.clone())?;
    let channels = PyList::empty(py);
    for ch in &m.channels {
        let name = match &ch.name {
            Some(v) => crate::tiff_py::meta_value(py, v)?,
            None => py.None().into_bound(py),
        };
        channels.append((name, ch.color.clone(), ch.emission, ch.excitation))?;
    }
    out.set_item("channels", channels)?;
    out.set_item("position", m.position)?;
    out.set_item("periods_warnings", m.periods_warnings)?;
    Ok(out)
}

/// `Nd2Files.plan`'s answer: (rows, their number, codecs, samples counted, lossless).
type PlanPy<'py> = (Bound<'py, PyBytes>, usize, Vec<(&'static str, i64, i64, i64)>, i64, bool);

#[pymethods]
impl Nd2Files {
    #[new]
    #[pyo3(signature = (path, plates=false, multifile=true))]
    fn new(py: Python<'_>, path: &str, plates: bool, multifile: bool) -> PyResult<Self> {
        py.detach(|| model::Nd2Files::open(path, plates, multifile)).map(Nd2Files).map_err(crate::errors::to_py_err)
    }

    /// {"format", "files": [path], "warnings": [(kind, text)], "plates": [{"name",
    /// "row_names", "column_names", "wells"}], "images": [{"axes", "shape", "dtype",
    /// "name", "label", "index", "read_unit", "sample_order", "lossless",
    /// "segment_bytes", "files"}]}.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = &self.0;
        let out = PyDict::new(py);
        out.set_item("format", m.format)?;
        out.set_item("files", m.paths())?;
        out.set_item("warnings", m.warnings.clone())?;
        let plates = PyList::empty(py);
        for p in &m.plates {
            let d = PyDict::new(py);
            d.set_item("name", &p.name)?;
            d.set_item("row_names", p.row_names.clone())?;
            d.set_item("column_names", p.column_names.clone())?;
            d.set_item("wells", p.wells.clone())?;
            plates.append(d)?;
        }
        out.set_item("plates", plates)?;
        let images = PyList::empty(py);
        for im in &m.images {
            let d = PyDict::new(py);
            d.set_item("axes", &im.axes)?;
            d.set_item("shape", im.shape.clone())?;
            d.set_item("dtype", im.dtype)?;
            d.set_item("name", &im.name)?;
            d.set_item("label", im.label.clone())?;
            d.set_item("index", if im.index.is_empty() { None } else { Some(im.index.clone()) })?;
            d.set_item("read_unit", im.read_unit.clone())?;
            d.set_item("sample_order", im.sample_order.as_ref().map(|o| o.iter().map(|c| c.to_string()).collect::<Vec<_>>()))?;
            d.set_item("lossless", im.lossless)?;
            d.set_item("segment_bytes", im.segment_bytes)?;
            d.set_item("files", im.parts.iter().map(|p| p.file).collect::<Vec<_>>())?;
            images.append(d)?;
        }
        out.set_item("images", images)?;
        Ok(out)
    }

    /// Image `k`'s metadata: {"sizes": [(axis, value)] (um, ms), "channels": [(name,
    /// colour, emission nm, excitation nm)], "position": (x, y) um or None,
    /// "periods_warnings": n}.
    fn metadata<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Bound<'py, PyDict>> {
        let m = py.detach(|| self.0.metadata(k)).map_err(crate::errors::to_py_err)?;
        meta_dict(py, &m)
    }

    /// Whether the images can have a position (the stage system).
    fn placed(&self) -> PyResult<bool> {
        self.0.placed().map_err(crate::errors::to_py_err)
    }

    /// The read plan of image `k`'s block (`ranges`: (start, stop) per axis; `strides`:
    /// the output's byte strides): (rows as bytes, their number, codecs [(kind, itemsize,
    /// samples, row_bytes)], samples read of uncompressed frames, whether a part is
    /// "lossless"). Rows give file numbers into `info()["files"]` and offsets into the output.
    fn plan<'py>(&self, py: Python<'py>, k: usize, ranges: Vec<(i64, i64)>, strides: Vec<i64>, separate: i64)
                 -> PyResult<PlanPy<'py>> {
        let plan = py.detach(|| self.0.plan(k, &ranges, &strides, separate)).map_err(crate::errors::to_py_err)?;
        let mut bytes = Vec::with_capacity(plan.rows.len() * model::PLAN_COLUMNS * 8);
        for r in &plan.rows {
            for v in r {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
        Ok((PyBytes::new(py, &bytes), plan.rows.len(), plan.codecs, plan.counted, plan.lossless))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Nd2Model>()?;
    m.add_class::<Nd2Files>()?;
    m.add_function(wrap_pyfunction!(nd2_structure, m)?)?;
    Ok(())
}
