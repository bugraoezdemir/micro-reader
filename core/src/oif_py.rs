//! Olympus OIF / OIB (crate micro-reader-formats, modules oif and cfb; Workplan RP4) for
//! Python: `OifModel`, the file set (an OIF's storage folder or an OIB's streams), the
//! settings, plane TIFF layouts, LUT colours and read plans for the engine's raw codec.

use micro_reader_formats::error::{Error, ErrorKind};
use micro_reader_formats::model::PLAN_COLUMNS;
use micro_reader_formats::oif::{self, Layout, Oif};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

fn to_py_err(e: Error) -> PyErr {
    match e.kind {
        ErrorKind::Io => PyOSError::new_err(e.to_string()),
        ErrorKind::Unsupported => PyValueError::new_err(format!("unsupported: {e}")),
        _ => PyValueError::new_err(e.to_string()),
    }
}

fn settings_py<'py>(py: Python<'py>, s: &oif::Settings) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (section, items) in s {
        let e = PyDict::new(py);
        for (k, v) in items {
            e.set_item(k, v)?;
        }
        d.set_item(section, e)?;
    }
    Ok(d)
}

/// `OifModel.decode_plane`: the strips of a plane TIFF read from its file (or the OIB's
/// stream), decompressed, the predictor undone, in native byte order.
fn decode_plane(m: &Oif, name: &str, l: &Layout) -> Result<Vec<u8>, Error> {
    use micro_reader_codecs::decode;
    use micro_reader_formats::error::ErrorKind;
    let unsupported = |what: String| Error::new(ErrorKind::Unsupported, format!("{}: {what}", micro_reader_formats::text::repr(name)));
    if l.tiled || l.fillorder != 1 || l.bits != 8 * l.itemsize {
        return Err(unsupported("a tiled plane TIFF, one with FillOrder 2 or packed samples".into()));
    }
    let (rows, cols, item) = (l.rows as usize, l.cols as usize, l.itemsize as usize);
    let rps = l.rows_per_strip.max(1) as usize;
    let mut out = vec![0u8; rows * cols * item];
    let row = cols * item;
    for (k, (&off, &count)) in l.offsets.iter().zip(&l.counts).enumerate() {
        let y0 = k * rps;
        if y0 >= rows {
            break;
        }
        let y1 = (y0 + rps).min(rows);
        let data = m.read(name, off, count)?;
        let seg = &mut out[y0 * row..y1 * row];
        let corrupt = |e: String| Error::new(ErrorKind::Malformed, format!("{}: strip {k}: {e}", micro_reader_formats::text::repr(name)));
        // a short strip leaves zeros, as TIFF readers do
        match l.compression {
            1 => {
                let n = data.len().min(seg.len());
                seg[..n].copy_from_slice(&data[..n]);
            }
            5 => { decode::lzw(&data, seg).map_err(corrupt)?; }
            8 | 32946 => { decode::zlib(&data, seg).map_err(corrupt)?; }
            32773 => { decode::packbits(&data, seg).map_err(corrupt)?; }
            34925 => { decode::lzma(&data, seg).map_err(corrupt)?; }
            50000 => { decode::zstd(&data, seg).map_err(corrupt)?; }
            c => return Err(unsupported(format!("compression {c}"))),
        }
        let swap = item > 1 && l.big_endian != cfg!(target_endian = "big");
        match l.predictor {
            3 => crate::engine::floating_point_predictor(seg, y1 - y0, cols, 1, item),
            p => {
                if swap {
                    crate::engine::swap_bytes(seg, item);
                }
                if p == 2 {
                    crate::engine::horizontal_predictor(seg, y1 - y0, cols, 1, item);
                }
            }
        }
    }
    Ok(out)
}

#[pyclass(frozen, name = "OifModel")]
struct OifModel {
    m: Oif,
    layouts: std::sync::Mutex<std::collections::HashMap<String, Layout>>,
}

impl OifModel {
    fn layout_of(&self, name: &str) -> Result<Layout, Error> {
        if let Some(l) = self.layouts.lock().unwrap().get(name) {
            return Ok(l.clone());
        }
        let l = self.m.layout(name)?;
        self.layouts.lock().unwrap().insert(name.to_string(), l.clone());
        Ok(l)
    }
}

#[pymethods]
impl OifModel {
    /// The OIB at `path`, or the OIF whose storage folder is `folder`.
    #[new]
    #[pyo3(signature = (path, folder=None))]
    fn new(py: Python<'_>, path: &str, folder: Option<&str>) -> PyResult<Self> {
        let p = std::path::PathBuf::from(path);
        let f = folder.map(std::path::PathBuf::from);
        let m = py.detach(|| oif::open(&p, f.as_deref())).map_err(to_py_err)?;
        Ok(OifModel { m, layouts: Default::default() })
    }

    #[getter]
    fn format(&self) -> &'static str {
        self.m.format
    }

    /// The file set's names.
    fn names(&self) -> Vec<String> {
        self.m.names()
    }

    /// The files FILE numbers of plan rows name.
    fn files(&self) -> Vec<String> {
        self.m.files().iter().map(|p| p.to_string_lossy().into_owned()).collect()
    }

    fn size(&self, name: &str) -> Option<u64> {
        self.m.size(name)
    }

    /// Bytes `offset..offset + size` of `name`.
    fn read<'py>(&self, py: Python<'py>, name: &str, offset: u64, size: u64) -> PyResult<Bound<'py, PyBytes>> {
        let b = py.detach(|| self.m.read(name, offset, size)).map_err(to_py_err)?;
        Ok(PyBytes::new(py, &b))
    }

    /// The main settings file as {section: {key: value}}.
    fn head<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let b = self.m.main().map_err(to_py_err)?;
        settings_py(py, &oif::settings(&b))
    }

    /// '(r, g, b)' of LUT file `name`, or None.
    fn lut_color(&self, name: &str) -> PyResult<Option<(u8, u8, u8)>> {
        let b = self.m.read_all(name).map_err(to_py_err)?;
        Ok(oif::lut_color(&b))
    }

    /// The image model (decision MR-17): {"sizes" (t, c, z, lambda), "first" (the first
    /// plane's name), "bands" [(band, {(t, c, z): plane name})], "missing" (missing,
    /// expected), "pixel" [(value, unit)] x / y, "z_step" / "t_step" (value, unit) or None,
    /// "channels" [(name, (r, g, b), emission, excitation)], "band_start" / "band_step"}.
    fn model<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let head = oif::settings(&self.m.main().map_err(to_py_err)?);
        let m = oif::model::model(&self.m, &head).map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("sizes", m.sizes)?;
        d.set_item("first", &m.first)?;
        let bands = pyo3::types::PyList::empty(py);
        for b in &m.bands {
            let planes = PyDict::new(py);
            for (k, v) in &b.planes {
                planes.set_item(*k, v)?;
            }
            bands.append((b.band, planes))?;
        }
        d.set_item("bands", bands)?;
        d.set_item("missing", m.missing)?;
        d.set_item("pixel", m.pixel.to_vec())?;
        d.set_item("z_step", m.z_step.clone())?;
        d.set_item("t_step", m.t_step.clone())?;
        d.set_item("channels", m.channels.clone())?;
        d.set_item("band_start", m.band_start.clone())?;
        d.set_item("band_step", m.band_step.clone())?;
        Ok(d)
    }

    /// Plane TIFF `name`'s layout: rows, cols, dtype, raw, offsets, counts, rows_per_strip.
    fn layout<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyDict>> {
        let l = self.layout_of(name).map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("rows", l.rows)?;
        d.set_item("cols", l.cols)?;
        d.set_item("dtype", &l.dtype)?;
        d.set_item("raw", l.raw)?;
        d.set_item("offsets", l.offsets.clone())?;
        d.set_item("counts", l.counts.clone())?;
        d.set_item("rows_per_strip", l.rows_per_strip)?;
        Ok(d)
    }

    /// Plane TIFF `name` that is not stored raw, decoded whole: its rows x cols samples in
    /// native byte order (strips of LZW, deflate, PackBits, zstd or LZMA, with their
    /// predictor; Workplan MR56 stage 6). A ValueError "unsupported: ..." for tiles and
    /// other codecs.
    /// Close the files the model keeps open for its reads (the file closed).
    fn forget(&self) {
        self.m.forget();
    }

    fn decode_plane<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let l = self.layout_of(name).map_err(to_py_err)?;
        let out = py.detach(|| decode_plane(&self.m, name, &l)).map_err(to_py_err)?;
        Ok(pyo3::types::PyBytes::new(py, &out))
    }

    /// The read plan of planes [(name, byte offset of the plane in the output)], rows `y`,
    /// columns `x`, output byte strides along y and x: (rows as int64 bytes, rows). FILE is
    /// the index into `files`; CODEC 0 raw. A ValueError "unsupported: ..." when a plane
    /// is not raw or its strips do not end on whole samples.
    fn plan<'py>(&self, py: Python<'py>, planes: Vec<(String, i64)>, y: (u64, u64), x: (u64, u64),
                 strides: [i64; 2]) -> PyResult<(Bound<'py, PyBytes>, usize)> {
        let mut rows: Vec<[i64; PLAN_COLUMNS]> = Vec::new();
        for (name, dst) in &planes {
            let l = self.layout_of(name).map_err(to_py_err)?;
            if !l.raw {
                return Err(PyValueError::new_err(format!("unsupported: plane {name:?} is not stored raw")));
            }
            self.m.plan(name, &l, y, x, *dst, strides, &mut rows).map_err(to_py_err)?;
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

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<OifModel>()?;
    Ok(())
}
