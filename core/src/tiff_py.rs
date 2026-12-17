//! The TIFF port (crate micro-reader-formats, module tiff; Workplan MR25) for Python.
//!
//! Stage 1: `tiff_structure`, a file's header, IFD chain, tags and SubIFDs, so tests
//! compare it with tifffile (decision V-3 = a).

use micro_reader_formats::error::Error;
use micro_reader_formats::tiff::structure::{self, Ifd, Reader};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

fn to_py_err(e: Error) -> PyErr {
    match e.kind {
        micro_reader_formats::error::ErrorKind::Io => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

/// Unsigned integer data types: BYTE, SHORT, LONG, IFD, LONG8, IFD8.
fn integer(dtype: u16) -> bool {
    matches!(dtype, 1 | 3 | 4 | 13 | 16 | 18)
}

fn ifd_dict<'py>(py: Python<'py>, r: &Reader, ifd: &Ifd) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("offset", ifd.offset)?;
    d.set_item("next", ifd.next)?;
    let tags = PyList::empty(py);
    let values = PyDict::new(py);
    for t in &ifd.tags {
        tags.append((t.code, t.dtype, t.count, t.value_offset))?;
        if integer(t.dtype) && t.count <= 1 << 20 {
            if let Ok(v) = r.uints(t) {
                values.set_item(t.code, v)?;
            }
        }
    }
    d.set_item("tags", tags)?;
    d.set_item("values", values)?;
    let subs = PyList::empty(py);
    for s in &ifd.subifds {
        subs.append(ifd_dict(py, r, s)?)?;
    }
    d.set_item("subifds", subs)?;
    Ok(d)
}

/// The structure of the TIFF file at `path`: {"little", "big", "ndpi", "warnings",
/// "ifds": [{"offset", "next", "tags": [(code, dtype, count, value offset)], "values":
/// {code: [int]} for integer tags, "subifds": [...]}]}.
#[pyfunction]
fn tiff_structure<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let s = py.detach(|| structure::open(&p)).map_err(to_py_err)?;
    let f = std::fs::File::open(&p).map_err(|e| PyOSError::new_err(e.to_string()))?;
    let len = f.metadata().map_err(|e| PyOSError::new_err(e.to_string()))?.len();
    let r = Reader::new(&f, len, s.header);
    let out = PyDict::new(py);
    out.set_item("little", s.header.little)?;
    out.set_item("big", s.header.big)?;
    out.set_item("ndpi", s.header.ndpi)?;
    out.set_item("warnings", s.warnings.clone())?;
    let ifds = PyList::empty(py);
    for ifd in &s.ifds {
        ifds.append(ifd_dict(py, &r, ifd)?)?;
    }
    out.set_item("ifds", ifds)?;
    Ok(out)
}

/// The pages of the TIFF file at `path` as tifffile describes them (Workplan MR25,
/// stage 2a): per IFD of the chain, then its SubIFDs (as `(page, k)`), a dict of
/// offset, dtype, shape, axes, shaped, layout, data offsets and byte counts, key.
#[pyfunction]
fn tiff_pages<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyList>> {
    use micro_reader_formats::tiff::page::{page, Page};
    let p = std::path::PathBuf::from(path);
    let s = py.detach(|| structure::open(&p)).map_err(to_py_err)?;
    let f = std::fs::File::open(&p).map_err(|e| PyOSError::new_err(e.to_string()))?;
    let len = f.metadata().map_err(|e| PyOSError::new_err(e.to_string()))?.len();
    let r = Reader::new(&f, len, s.header);
    let first = s.ifds.first().map(|i| page(&r, i, 0, false, false, false));
    let (lsm, vista, philips) = match (&first, s.ifds.first()) {
        (Some(p0), Some(i0)) => (i0.tags.iter().any(|t| t.code == 34412), p0.software == "ISS Vista",
                                 p0.software.starts_with("Philips DP") && p0.description.trim_end().ends_with("</DataObject>")),
        _ => (false, false, false),
    };
    let dict = |pg: &Page, at: Bound<'py, PyAny>| -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("at", at)?;
        d.set_item("offset", pg.offset)?;
        d.set_item("dtype", pg.dtype)?;
        d.set_item("shape", pg.shape.clone())?;
        d.set_item("axes", pg.axes)?;
        d.set_item("shaped", pg.shaped.to_vec())?;
        for (k, v) in [("subfiletype", pg.subfiletype), ("rowsperstrip", pg.rowsperstrip), ("tilewidth", pg.tilewidth),
                       ("tilelength", pg.tilelength), ("tiledepth", pg.tiledepth), ("compression", pg.compression),
                       ("photometric", pg.photometric), ("planarconfig", pg.planarconfig), ("predictor", pg.predictor),
                       ("sampleformat", pg.sampleformat), ("samplesperpixel", pg.samplesperpixel),
                       ("fillorder", pg.fillorder), ("imagedepth", pg.imagedepth)] {
            d.set_item(k, v)?;
        }
        d.set_item("bitspersample", pg.bitspersample.clone())?;
        d.set_item("extrasamples", pg.extrasamples.clone())?;
        d.set_item("dataoffsets", pg.dataoffsets.clone())?;
        d.set_item("databytecounts", pg.databytecounts.clone())?;
        d.set_item("key", pg.key(&s.header))?;
        d.set_item("jpegheader", pg.jpegheader.as_ref().map(|h| pyo3::types::PyBytes::new(py, h)))?;
        Ok(d)
    };
    let out = PyList::empty(py);
    for (k, ifd) in s.ifds.iter().enumerate() {
        let pg = page(&r, ifd, k, lsm, vista, philips);
        out.append(dict(&pg, k.into_pyobject(py)?.into_any())?)?;
        for (j, sub) in ifd.subifds.iter().enumerate() {
            let sp = page(&r, sub, k, lsm, vista, philips);
            out.append(dict(&sp, (k, j).into_pyobject(py)?.into_any())?)?;
        }
    }
    Ok(out)
}

/// The series of the TIFF file at `path` (Workplan MR25, stage 2b): (kind, series or
/// None when that kind is not ported yet). A series: {"kind", "shape", "axes",
/// "dtype", "pages" (IFD offsets; None missing, 0 a frame without an IFD), "frames"
/// (NDTiff: (file name, data offset) per page), "reduced", "levels": [series ...]}.
#[pyfunction]
fn tiff_series<'py>(py: Python<'py>, path: &str) -> PyResult<(&'static str, Option<Bound<'py, PyList>>)> {
    use micro_reader_formats::tiff::series::{series, Series};
    let p = std::path::PathBuf::from(path);
    let s = py.detach(|| structure::open(&p)).map_err(to_py_err)?;
    let f = std::fs::File::open(&p).map_err(|e| PyOSError::new_err(e.to_string()))?;
    let len = f.metadata().map_err(|e| PyOSError::new_err(e.to_string()))?.len();
    let r = Reader::new(&f, len, s.header);
    let (kind, found) = series(&r, &s, &p);
    fn dict<'py>(py: Python<'py>, s: &Series) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("kind", s.kind)?;
        d.set_item("name", &s.name)?;
        d.set_item("shape", s.shape.clone())?;
        d.set_item("axes", &s.axes)?;
        d.set_item("dtype", s.dtype)?;
        d.set_item("pages", s.pages.clone())?;
        d.set_item("frames", s.frames.clone())?;
        d.set_item("reduced", s.reduced)?;
        let levels = PyList::empty(py);
        for l in &s.levels {
            levels.append(dict(py, l)?)?;
        }
        d.set_item("levels", levels)?;
        Ok(d)
    }
    let out = match found {
        None => None,
        Some(list) => {
            let l = PyList::empty(py);
            for s in &list {
                l.append(dict(py, s)?)?;
            }
            Some(l)
        }
    };
    Ok((kind, out))
}

/// A tag value as tifffile gives it: bytes, str, a number, a tuple, or a list (more
/// than 1024 numbers, tifffile's numpy array).
fn tag_value<'py>(py: Python<'py>, v: &micro_reader_formats::tiff::tags::Value) -> PyResult<Bound<'py, PyAny>> {
    use micro_reader_formats::tiff::tags::{Numbers, Value};
    use pyo3::types::{PyBytes, PyTuple};
    Ok(match v {
        Value::Bytes(b) => PyBytes::new(py, b).into_any(),
        Value::Str(s) => s.into_pyobject(py)?.into_any(),
        Value::Numbers { values, scalar, array } => {
            use pyo3::IntoPyObjectExt;
            let items: Vec<Bound<'py, PyAny>> = match values {
                Numbers::U(x) => x.iter().map(|v| v.into_bound_py_any(py)).collect::<PyResult<_>>()?,
                Numbers::I(x) => x.iter().map(|v| v.into_bound_py_any(py)).collect::<PyResult<_>>()?,
                Numbers::F(x) => x.iter().map(|v| v.into_bound_py_any(py)).collect::<PyResult<_>>()?,
            };
            if *scalar {
                items.into_iter().next().unwrap()
            } else if *array {
                PyList::new(py, items)?.into_any()
            } else {
                PyTuple::new(py, items)?.into_any()
            }
        }
    })
}

/// The tag values of the TIFF file's pages (Workplan MR25, stage 3a): per IFD of the
/// chain (at most `pages`), then its SubIFDs, a list of (code, value); the value is
/// `("error", message)` where tifffile raises, `("reader",)` for the tags with readers
/// of their own.
#[pyfunction]
#[pyo3(signature = (path, pages=None))]
fn tiff_tags<'py>(py: Python<'py>, path: &str, pages: Option<usize>) -> PyResult<Bound<'py, PyList>> {
    use micro_reader_formats::tiff::structure::READ_TAGS;
    use micro_reader_formats::tiff::tags::value;
    let p = std::path::PathBuf::from(path);
    let s = py.detach(|| structure::open(&p)).map_err(to_py_err)?;
    let f = std::fs::File::open(&p).map_err(|e| PyOSError::new_err(e.to_string()))?;
    let len = f.metadata().map_err(|e| PyOSError::new_err(e.to_string()))?.len();
    let r = Reader::new(&f, len, s.header);
    let out = PyList::empty(py);
    let one = |ifd: &Ifd| -> PyResult<Bound<'py, PyList>> {
        let l = PyList::empty(py);
        for t in &ifd.tags {
            let v = if READ_TAGS.contains(&t.code) {
                ("reader",).into_pyobject(py)?.into_any()
            } else {
                match value(&r, t) {
                    Ok(v) => tag_value(py, &v)?,
                    Err(e) => ("error", e).into_pyobject(py)?.into_any(),
                }
            };
            l.append((t.code, v))?;
        }
        Ok(l)
    };
    for ifd in s.ifds.iter().take(pages.unwrap_or(usize::MAX)) {
        out.append(one(ifd)?)?;
        for sub in &ifd.subifds {
            out.append(one(sub)?)?;
        }
    }
    Ok(out)
}

/// A metadata value for Python: dicts, lists, tuples, datetimes; a numpy array as
/// ("__ndarray__", kind, shape, values in C order), which the caller converts.
pub(crate) fn meta_value<'py>(py: Python<'py>, v: &micro_reader_formats::value::MV) -> PyResult<Bound<'py, PyAny>> {
    use micro_reader_formats::tiff::meta::MV;
    use pyo3::types::{PyBytes, PyTuple};
    use pyo3::IntoPyObjectExt;
    Ok(match v {
        MV::None => py.None().into_bound(py),
        MV::Bool(b) => b.into_bound_py_any(py)?,
        MV::Int(i) => i.into_bound_py_any(py)?,
        MV::UInt(u) => u.into_bound_py_any(py)?,
        MV::Float(f) => f.into_bound_py_any(py)?,
        MV::Str(s) => s.into_bound_py_any(py)?,
        MV::Bytes(b) => PyBytes::new(py, b).into_any(),
        MV::Uuid(u) => {
            let uuid = py.import("uuid")?.getattr("UUID")?;
            let kw = PyDict::new(py);
            kw.set_item("int", *u)?;
            uuid.call((), Some(&kw))?
        }
        MV::DateTime(t) => {
            let dt = py.import("datetime")?.getattr("datetime")?;
            dt.call1((t[0], t[1], t[2], t[3], t[4], t[5], t[6]))?
        }
        MV::Tuple(l) => PyTuple::new(py, l.iter().map(|x| meta_value(py, x)).collect::<PyResult<Vec<_>>>()?)?.into_any(),
        MV::List(l) => PyList::new(py, l.iter().map(|x| meta_value(py, x)).collect::<PyResult<Vec<_>>>()?)?.into_any(),
        MV::Array(shape, kind, l) => {
            let values = PyList::new(py, l.iter().map(|x| meta_value(py, x)).collect::<PyResult<Vec<_>>>()?)?;
            ("__ndarray__", kind.to_string(), shape.clone(), values).into_bound_py_any(py)?
        }
        MV::Dict(d) => {
            let out = PyDict::new(py);
            for (k, x) in d {
                out.set_item(k, meta_value(py, x)?)?;
            }
            out.into_any()
        }
    })
}

/// The file-level metadata of the TIFF file at `path` that the Rust port reads
/// (Workplan MR25, stage 3b): {"stk": dict or None, ...}, as tifffile's
/// `TiffFile.<kind>_metadata`.
#[pyfunction]
fn tiff_metadata<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let s = py.detach(|| structure::open(&p)).map_err(to_py_err)?;
    let f = std::fs::File::open(&p).map_err(|e| PyOSError::new_err(e.to_string()))?;
    let len = f.metadata().map_err(|e| PyOSError::new_err(e.to_string()))?.len();
    let r = Reader::new(&f, len, s.header);
    metadata_dict(py, &r, &s)
}

/// A Zeiss SEM TIFF's tag 34118 (SmartSEM, Bio-Formats' "LEO"), of its first page:
/// None without the tag, else ([(key, label, value, unit or None)], the pixel size as
/// (value, unit) or None).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn zeiss_sem<'py>(py: Python<'py>, path: &str)
    -> PyResult<Option<(Vec<(String, String, String, Option<String>)>, Option<(f64, &'static str)>)>> {
    use micro_reader_formats::tiff::meta;
    let p = std::path::PathBuf::from(path);
    py.detach(|| {
        let s = structure::open(&p).map_err(to_py_err)?;
        let f = std::fs::File::open(&p).map_err(|e| PyOSError::new_err(e.to_string()))?;
        let len = f.metadata().map_err(|e| PyOSError::new_err(e.to_string()))?.len();
        let r = Reader::new(&f, len, s.header);
        let Some(first) = s.ifds.first() else { return Ok(None) };
        let Some(raw) = meta::raw_tag(&r, first, 34118) else { return Ok(None) };
        let entries = meta::zeiss_sem(&raw);
        let width = first.tags.iter().find(|t| t.code == 256)
            .and_then(|t| r.uints(t).ok()).and_then(|v| v.first().copied()).unwrap_or(0);
        let size = meta::zeiss_sem_pixel_size(&entries, width).map(|q| (q.value, q.unit));
        Ok(Some((entries.into_iter().map(|e| (e.key, e.label, e.value, e.unit)).collect(), size)))
    })
}

/// The file metadata kinds `metadata_dict` computes.
const METADATA_KINDS: [&str; 6] = ["stk", "lsm", "micromanager", "scanimage", "metaseries", "imagej"];

/// The file metadata of kind `kind` (`TiffFile.<kind>_metadata`), None when the file
/// has none. `mm`: the Micro-Manager header, when already read.
fn metadata_of(r: &Reader, s: &structure::TiffStructure, kind: &str,
               mm: Option<&micro_reader_formats::tiff::kinds::MmHeader>)
               -> Option<micro_reader_formats::tiff::meta::MV> {
    use micro_reader_formats::tiff::meta;
    let i = s.ifds.first()?;
    match kind {
        "stk" => meta::stk_metadata(r, i, &meta::ascii_tag(r, i, 270).unwrap_or_default()),
        "lsm" => meta::lsm_metadata(r, i),
        "micromanager" => i.tags.iter().any(|t| t.code == 51123).then(|| {
            use micro_reader_formats::tiff::kinds;
            match mm {
                Some(h) => kinds::micromanager_metadata_of(r, h.clone()),
                None => kinds::micromanager_metadata(r),
            }
        }),
        "scanimage" => {
            use micro_reader_formats::tiff::page::page;
            let p = page(r, i, 0, false, false, false);
            let tail = || {
                let d: Vec<char> = p.description.chars().collect();
                d[d.len().saturating_sub(256)..].iter().collect::<String>().contains("scanimage.SI")
            };
            (p.software.starts_with("SI.") || p.description.starts_with("state.") || tail())
                .then(|| micro_reader_formats::tiff::vendors::scanimage_metadata(r))
        }
        "metaseries" => meta::metaseries_metadata(r, i),
        "imagej" => meta::imagej_metadata(r, i),
        _ => None,
    }
}

fn metadata_dict<'py>(py: Python<'py>, r: &Reader, s: &structure::TiffStructure) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for kind in METADATA_KINDS {
        out.set_item(kind, match metadata_of(r, s, kind, None) {
            Some(v) => meta_value(py, &v)?,
            None => py.None().into_bound(py),
        })?;
    }
    Ok(out)
}

/// A page's attributes for the Python stand-in of tifffile's TiffPage.
fn page_attrs<'py>(py: Python<'py>, r: &Reader, ifd: &Ifd, pg: &micro_reader_formats::tiff::page::Page,
                   header: &structure::Header) -> PyResult<Bound<'py, PyDict>> {
    use micro_reader_formats::tiff::meta::ascii_tag;
    let d = PyDict::new(py);
    d.set_item("offset", pg.offset)?;
    d.set_item("dtype", pg.dtype)?;
    d.set_item("shape", pg.shape.clone())?;
    d.set_item("axes", pg.axes)?;
    d.set_item("shaped", pg.shaped.to_vec())?;
    for (k, v) in [("subfiletype", pg.subfiletype), ("rowsperstrip", pg.rowsperstrip), ("tilewidth", pg.tilewidth),
                   ("tilelength", pg.tilelength), ("tiledepth", pg.tiledepth), ("compression", pg.compression),
                   ("photometric", pg.photometric), ("planarconfig", pg.planarconfig), ("predictor", pg.predictor),
                   ("sampleformat", pg.sampleformat), ("samplesperpixel", pg.samplesperpixel),
                   ("fillorder", pg.fillorder), ("imagedepth", pg.imagedepth), ("imagewidth", pg.imagewidth),
                   ("imagelength", pg.imagelength)] {
        d.set_item(k, v)?;
    }
    d.set_item("bitspersample", pg.bitspersample.clone())?;
    d.set_item("extrasamples", pg.extrasamples.clone())?;
    // tuples, as tifffile has them (an NDPI page has a million: made once, here)
    d.set_item("dataoffsets", pyo3::types::PyTuple::new(py, &pg.dataoffsets)?)?;
    d.set_item("databytecounts", pyo3::types::PyTuple::new(py, &pg.databytecounts)?)?;
    // where the page's last segment ends (0: no segment with bytes), for the check
    // that a cut file is noticed (tiff._check_extent)
    d.set_item("data_end", pg.dataoffsets.iter().zip(&pg.databytecounts).filter(|(_, &c)| c > 0)
        .map(|(&o, &c)| o.saturating_add(c)).max().unwrap_or(0))?;
    d.set_item("is_subsampled", pg.is_subsampled())?;
    d.set_item("is_contiguous", pg.is_contiguous())?;
    d.set_item("is_final", pg.is_final())?;
    d.set_item("nbytes", pg.nbytes())?;
    d.set_item("key", pg.key(header))?;
    d.set_item("jpegheader", pg.jpegheader.as_ref().map(|h| pyo3::types::PyBytes::new(py, h)))?;
    // JPEGTables (347) as tifffile's valueof gives an UNDEFINED tag: its bytes, without
    // the page's whole tag list (a planner asks every page); "tags": another type, read there
    match ifd.tags.iter().find(|t| t.code == 347) {
        None => d.set_item("jpegtables", py.None())?,
        Some(t) if t.dtype == 7 => d.set_item("jpegtables", micro_reader_formats::tiff::meta::raw_tag(r, ifd, 347)
            .map(|b| pyo3::types::PyBytes::new(py, &b)))?,
        Some(_) => d.set_item("jpegtables", "tags")?,
    }
    // the descriptions and the software tag: `page_texts`, when asked for (ScanImage
    // writes a long description into every page; decoding thousands slowed a first read)
    let _ = ascii_tag;
    d.set_item("subifds", ifd.tags.iter().find(|t| t.code == 330).map(|t| r.uints(t).unwrap_or_default()))?;
    Ok(d)
}

/// The value tifffile gives the tags with readers of their own that micro-reader
/// reads from pages: MicroManagerMetadata (51123, JSON; None when it does not parse)
/// and IJMetadata (50839: its items with IJMetadataByteCounts, else its bytes).
fn reader_value<'py>(py: Python<'py>, r: &Reader, ifd: &Ifd, t: &structure::Tag) -> PyResult<Bound<'py, PyAny>> {
    use micro_reader_formats::tiff::{meta, pyjson, tags::cp1252};
    if t.code == 51123 {
        // tifffile's read_json: json.loads(bytes2str(the count bytes)), None on failure
        let data = r.read_at(t.value_offset, t.count as usize).unwrap_or_default();
        let b = &data[..data.iter().position(|&c| c == 0).unwrap_or(data.len())];
        let text = match std::str::from_utf8(b) {
            Ok(s) => Some(s.to_string()),
            Err(_) => cp1252(b),
        };
        return match text.and_then(|s| pyjson::loads(&s).ok()) {
            Some(v) => meta_value(py, &v),
            None => Ok(py.None().into_bound(py)),
        };
    }
    let size = structure::type_size(t.dtype).unwrap_or(1);
    let data = r.read_at(t.value_offset, (t.count * size) as usize).unwrap_or_default();
    if let Some(c) = ifd.tags.iter().find(|x| x.code == 50838) {
        let counts = r.uints(c).unwrap_or_default();
        if let Some(items) = meta::ij_items(&data, &counts, r.header.little) {
            return meta_value(py, &meta::MV::Dict(items));
        }
    }
    Ok(pyo3::types::PyBytes::new(py, &data).into_any())
}

fn tag_list<'py>(py: Python<'py>, r: &Reader, ifd: &Ifd) -> PyResult<Bound<'py, PyList>> {
    use micro_reader_formats::tiff::structure::READ_TAGS;
    use micro_reader_formats::tiff::tags::value;
    let l = PyList::empty(py);
    for t in &ifd.tags {
        let v = if t.code == 51123 || t.code == 50839 {
            reader_value(py, r, ifd, t)?
        } else if READ_TAGS.contains(&t.code) {
            py.None().into_bound(py)
        } else {
            match value(r, t) {
                Ok(v) => tag_value(py, &v)?,
                Err(_) => py.None().into_bound(py),
            }
        };
        l.append((t.code, t.dtype, t.count, t.value_offset, v, READ_TAGS.contains(&t.code)))?;
    }
    Ok(l)
}

/// A TIFF file parsed in Rust, for the Python stand-in of tifffile's TiffFile
/// (Workplan MR25, stage 4): its pages, their tags, the series kinds, the series and
/// the file metadata, on request.
/// A page size a series corrects: (offset, imagewidth, imagelength, shape, shaped).
type PageFix = (u64, u64, u64, Vec<u64>, Vec<u64>);

#[pyclass(frozen, name = "TiffModel")]
struct TiffModel {
    path: std::path::PathBuf,
    st: structure::TiffStructure,
    /// the file (mapped on Windows), read for the pages, tags, series and metadata
    m: structure::Mapped,
    /// the chain's pages (tifffile's attributes), computed at open
    pages: Vec<micro_reader_formats::tiff::page::Page>,
    flags: (bool, bool, bool),
    at: std::collections::HashMap<u64, usize>,
    /// the Micro-Manager header (None: no MicroManagerMetadata tag), read once for
    /// the kinds, the series and the metadata
    mm: Option<micro_reader_formats::tiff::kinds::MmHeader>,
    kinds: Vec<&'static str>,
    /// kinds left out (plain pages: tifffile's is_ome=False, is_imagej=False, is_shaped=False)
    skip: Vec<&'static str>,
    series: std::sync::OnceLock<(&'static str, Option<Vec<micro_reader_formats::tiff::series::Series>>)>,
    /// micro-reader's images of the file (`images`), planned from by `plan`
    model: std::sync::Mutex<Option<std::sync::Arc<micro_reader_formats::tiff::model::ImageModel>>>,
}

impl TiffModel {
    fn reader(&self) -> Reader<'_> {
        self.m.reader(self.st.header)
    }
}

#[pymethods]
impl TiffModel {
    /// `plain`: the pages as they are, whatever the file's OME, ImageJ or shaped
    /// description says (as tifffile's `TiffFile(path, is_ome=False, is_imagej=False,
    /// is_shaped=False)`; for the members of a file set whose index file says what
    /// each page is).
    #[new]
    #[pyo3(signature = (path, plain=false))]
    fn new(py: Python<'_>, path: &str, plain: bool) -> PyResult<Self> {
        use micro_reader_formats::tiff::page::page;
        use micro_reader_formats::tiff::series::file_flags;
        let p = std::path::PathBuf::from(path);
        use micro_reader_formats::tiff::series::kinds_with;
        let (st, m, flags, pages, mm, kinds) = py.detach(|| -> micro_reader_formats::error::Result<_> {
            let (st, mut m) = structure::open_mapped(&p)?;
            let (flags, pages, mm, kinds) = {
                let r = m.reader(st.header);
                let flags = file_flags(&r, &st);
                let (lsm, vista, philips) = flags;
                let pages: Vec<_> = st.ifds.iter().enumerate().map(|(k, i)| page(&r, i, k, lsm, vista, philips)).collect();
                let mm = st.ifds.first().filter(|i| i.tags.iter().any(|t| t.code == 51123))
                    .map(|_| micro_reader_formats::tiff::kinds::mm_header(&r));
                let kinds = kinds_with(&r, &st, &p, &pages, mm.as_ref());
                (flags, pages, mm, kinds)
            };
            // parsed: the file stays open, not mapped (others may rewrite it)
            m.unmap();
            Ok((st, m, flags, pages, mm, kinds))
        }).map_err(to_py_err)?;
        let at = st.ifds.iter().enumerate().map(|(k, i)| (i.offset, k)).collect();
        let skip: Vec<&'static str> = if plain { vec!["ome", "imagej", "shaped"] } else { Vec::new() };
        let kinds = kinds.into_iter().filter(|k| !skip.contains(k)).collect();
        Ok(TiffModel { path: p, st, m, pages, flags, at, mm, kinds, skip, series: std::sync::OnceLock::new(),
                        model: std::sync::Mutex::new(None) })
    }

    /// {"little", "big", "ndpi", "size", "warnings"}
    #[getter]
    fn header<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("little", self.st.header.little)?;
        d.set_item("big", self.st.header.big)?;
        d.set_item("ndpi", self.st.header.ndpi)?;
        d.set_item("size", self.m.len)?;
        d.set_item("warnings", self.st.warnings.clone())?;
        Ok(d)
    }

    /// The next-IFD offset written after the last page's directory, or None when the file
    /// ends before it (`tiff._check_complete`, without Python reading the file).
    fn last_next(&self) -> Option<u64> {
        let last = self.st.ifds.last()?;
        micro_reader_formats::tiff::structure::next_after(&self.reader(), &self.st.header, last.offset)
    }

    /// The IFD chain's offsets.
    #[getter]
    fn offsets(&self) -> Vec<u64> {
        self.st.ifds.iter().map(|i| i.offset).collect()
    }

    /// Page `k` of the chain: its attributes.
    fn page<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Bound<'py, PyDict>> {
        let ifd = self.st.ifds.get(k).ok_or_else(|| PyValueError::new_err(format!("no page {k}")))?;
        page_attrs(py, &self.reader(), ifd, &self.pages[k], &self.st.header)
    }

    /// The IFD at `offset` (a SubIFD): its attributes.
    fn page_at<'py>(&self, py: Python<'py>, offset: u64, parent: usize) -> PyResult<Bound<'py, PyDict>> {
        use micro_reader_formats::tiff::page::page;
        if let Some(&k) = self.at.get(&offset) {
            return self.page(py, k);
        }
        let r = self.reader();
        let ifd = r.ifd(offset).map_err(to_py_err)?;
        let (lsm, vista, philips) = self.flags;
        let pg = page(&r, &ifd, parent, lsm, vista, philips);
        page_attrs(py, &r, &ifd, &pg, &self.st.header)
    }

    /// The descriptions (the first two ImageDescription tags, as tifffile decodes them,
    /// NULs inside kept) and the Software tag of the IFD at `offset`.
    fn page_texts(&self, offset: u64) -> PyResult<(String, String, String)> {
        use micro_reader_formats::tiff::meta::ascii_tag;
        let r = self.reader();
        let owned;
        let ifd = match self.at.get(&offset) {
            Some(&k) => &self.st.ifds[k],
            None => {
                owned = r.ifd(offset).map_err(to_py_err)?;
                &owned
            }
        };
        let descs: Vec<String> = ifd.tags.iter().filter(|t| t.code == 270).take(2).filter_map(|t| {
            let b = r.bytes(t, t.count as usize)?;
            match micro_reader_formats::tiff::tags::ascii(&b) {
                micro_reader_formats::tiff::tags::Value::Str(s) => Some(s),
                _ => None,
            }
        }).collect();
        Ok((descs.first().cloned().unwrap_or_default(), descs.get(1).cloned().unwrap_or_default(),
            ascii_tag(&r, ifd, 305).unwrap_or_default()))
    }

    /// The tags of the IFD at `offset`: [(code, dtype, count, value offset, value or
    /// None, has a reader of its own)].
    fn tags<'py>(&self, py: Python<'py>, offset: u64) -> PyResult<Bound<'py, PyList>> {
        let r = self.reader();
        match self.at.get(&offset).map(|&k| &self.st.ifds[k]) {
            Some(ifd) => tag_list(py, &r, ifd),
            None => {
                let ifd = r.ifd(offset).map_err(to_py_err)?;
                tag_list(py, &r, &ifd)
            }
        }
    }

    /// The series kinds the first page fits, in tifffile's order.
    fn kinds(&self) -> Vec<&'static str> {
        self.kinds.clone()
    }

    /// (kind, [series dict] or None when the kind is not ported).
    fn series<'py>(&self, py: Python<'py>) -> PyResult<(&'static str, Option<Bound<'py, PyList>>)> {
        use micro_reader_formats::tiff::series::{series_with, Series};
        let (kind, found) = py.detach(|| self.series.get_or_init(|| {
            series_with(&self.reader(), &self.st, &self.path, &self.pages, self.mm.as_ref(), self.flags, &self.skip)
        }));
        let kind = *kind;
        fn dict<'py>(py: Python<'py>, s: &Series) -> PyResult<Bound<'py, PyDict>> {
            let d = PyDict::new(py);
            d.set_item("kind", s.kind)?;
            d.set_item("name", &s.name)?;
            d.set_item("shape", s.shape.clone())?;
            d.set_item("axes", &s.axes)?;
            d.set_item("dtype", s.dtype)?;
            d.set_item("pages", s.pages.clone())?;
            d.set_item("frames", s.frames.clone())?;
            d.set_item("subifd", s.subifd)?;
            d.set_item("truncated", s.truncated)?;
            d.set_item("first_only", s.first_only)?;
            let levels = PyList::empty(py);
            for l in &s.levels {
                levels.append(dict(py, l)?)?;
            }
            d.set_item("levels", levels)?;
            Ok(d)
        }
        let out = match found {
            None => None,
            Some(list) => {
                let l = PyList::empty(py);
                for s in list {
                    l.append(dict(py, s)?)?;
                }
                Some(l)
            }
        };
        Ok((kind, out))
    }

    /// The page sizes the series correct (Philips levels padded to whole tiles):
    /// [(offset, imagewidth, imagelength, shape, shaped)], as tifffile changes its pages.
    fn page_fixes(&self) -> Vec<PageFix> {
        use micro_reader_formats::tiff::vendors::philips;
        match self.series.get() {
            Some(("philips", Some(_))) => philips(&self.reader(), &self.st, &self.pages).ok().flatten().map(|(_, fixes)| {
                fixes.into_iter().map(|f| (f.offset, f.imagewidth, f.imagelength, f.shape, f.shaped.to_vec())).collect()
            }).unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    /// micro-reader's images of the file (Workplan MR25, MR56): the model the `tiff`
    /// backend binds. `rename`: [(index, letters)]; `mosaic`: tiles="mosaic";
    /// `all_levels`: resolutions="all"; `turbo`: the codecs link libjpeg-turbo;
    /// `path_text`: the path as the caller gave it. Returns {"format", "variant",
    /// "files", "served" (None, or why the older route must read the file), "warnings"
    /// [(kind, text)], "series_names" [(series, name, scn name)], "images" [dict]}.
    #[pyo3(signature = (rename, mosaic, all_levels, turbo, path_text, pages=false))]
    #[allow(clippy::too_many_arguments)]
    fn images<'py>(&self, py: Python<'py>, rename: Vec<(String, String)>, mosaic: bool, all_levels: bool, turbo: bool,
                   path_text: String, pages: bool) -> PyResult<Bound<'py, PyDict>> {
        use micro_reader_formats::tiff::model::{ImageModel, Input, Nodata, Options};
        use micro_reader_formats::tiff::series::series_with;
        let built = py.detach(|| -> micro_reader_formats::error::Result<Option<ImageModel>> {
            let r = self.reader();
            let (_, found) = self.series.get_or_init(|| {
                series_with(&r, &self.st, &self.path, &self.pages, self.mm.as_ref(), self.flags, &self.skip)
            });
            // series tifffile raises on, or not ours yet: the older route reads the file
            let Some(found) = found.as_ref() else { return Ok(None) };
            let inp = Input { path: &self.path, r: &r, st: &self.st, pages: &self.pages, kinds: &self.kinds,
                              series: found, mm: self.mm.as_ref(), flags: self.flags, plain: !self.skip.is_empty() };
            ImageModel::build(&inp, &Options { mosaic, all_levels, rename, turbo, path_text }).map(Some)
        }).map_err(crate::errors::to_py_err)?;
        let d = PyDict::new(py);
        let Some(built) = built else {
            d.set_item("served", "the series of this file are not read in Rust")?;
            return Ok(d);
        };
        d.set_item("format", built.format)?;
        d.set_item("variant", built.variant)?;
        d.set_item("files", built.files().iter().map(|f| f.to_string_lossy().into_owned()).collect::<Vec<_>>())?;
        d.set_item("served", built.served.clone())?;
        d.set_item("warnings", built.warnings.iter().map(|w| (w.kind, w.text.clone())).collect::<Vec<_>>())?;
        d.set_item("series_names", built.series_names.clone())?;
        let images = PyList::empty(py);
        for im in &built.images {
            let st = &built.stores[im.stored];
            let e = PyDict::new(py);
            e.set_item("axes", &im.axes)?;
            e.set_item("shape", im.shape.clone())?;
            e.set_item("dtype", im.dtype)?;
            e.set_item("index", im.index.clone())?;
            e.set_item("name", &im.name)?;
            e.set_item("own_name", im.own_name.clone())?;
            e.set_item("main_scan", im.main_scan)?;
            e.set_item("label", im.label.clone())?;
            e.set_item("read_unit", im.read_unit.clone())?;
            e.set_item("series_index", im.series_index)?;
            e.set_item("pyramid", im.pyramid.clone())?;
            e.set_item("listed", im.listed)?;
            e.set_item("stored", im.stored)?;
            e.set_item("raw_series", st.raw_series)?;
            e.set_item("level", st.level)?;
            e.set_item("exact", st.raw)?;
            e.set_item("kind", st.kind)?;
            match st.nodata {
                Nodata::Int(v) => e.set_item("nodata", v)?,
                Nodata::Float(v) => e.set_item("nodata", v)?,
            }
            e.set_item("segment_bytes", st.segment_bytes())?;
            e.set_item("member_files", st.member_files.clone())?;
            e.set_item("page_axes", st.page_axes())?;
            e.set_item("fixed", im.fixed.clone())?;
            match &st.codec {
                None => e.set_item("codec", py.None())?,
                Some(c) => {
                    let cd = PyDict::new(py);
                    cd.set_item("kind", c.kind)?;
                    cd.set_item("itemsize", c.itemsize)?;
                    cd.set_item("samples", c.samples)?;
                    cd.set_item("predictor", c.predictor)?;
                    cd.set_item("big_endian", c.big_endian)?;
                    cd.set_item("colour", c.colour)?;
                    cd.set_item("jpeg_header", c.jpeg_header)?;
                    cd.set_item("gap", c.gap)?;
                    cd.set_item("bits", c.bits)?;
                    cd.set_item("reverse_bits", c.reverse_bits)?;
                    cd.set_item("eer", c.eer)?;
                    cd.set_item("scaled", c.scaled)?;
                    e.set_item("codec", cd)?;
                }
            }
            images.append(e)?;
        }
        d.set_item("images", images)?;
        if pages {
            // plain pages: the chain index of every image's pages (File.pages)
            let pages = PyList::empty(py);
            for k in 0..built.images.len() {
                pages.append(built.page_ifds(k))?;
            }
            d.set_item("page_ifds", pages)?;
        }
        *self.model.lock().unwrap() = Some(std::sync::Arc::new(built));
        Ok(d)
    }

    /// The metadata of image `k` (of the last `images`; Workplan MR56 stage 2): None
    /// when the file says nothing, else {"pixel_sizes": [(axis, value, unit)],
    /// "channels": [(name, colour, emission (value, unit) or None, excitation)],
    /// "position": [(axis, value, unit)], "system": "stage" | "slide" | None,
    /// "index_values": [(index, value, unit)], "stage_position": [(axis, value, unit)],
    /// "warnings": [text], "timepoints": [[(axis, value, unit)] per timepoint]}.
    #[pyo3(signature = (k, resolution_tags=true))]
    fn image_metadata<'py>(&self, py: Python<'py>, k: usize, resolution_tags: bool) -> PyResult<Option<Bound<'py, PyDict>>> {
        let model = self.model.lock().unwrap().clone()
            .ok_or_else(|| PyValueError::new_err("TiffModel.image_metadata before images()"))?;
        if k >= model.images.len() {
            return Err(PyValueError::new_err(format!("no image {k}")));
        }
        let Some(m) = py.detach(|| model.metadata(k, resolution_tags)).map_err(crate::errors::to_py_err)? else { return Ok(None) };
        let q = |q: &micro_reader_formats::model::Quantity| (q.value, q.unit);
        let d = PyDict::new(py);
        d.set_item("pixel_sizes", m.pixel_sizes.iter().map(|(a, x)| (a.to_string(), x.value, x.unit)).collect::<Vec<_>>())?;
        d.set_item("position", m.position.iter().map(|(a, x)| (a.to_string(), x.value, x.unit)).collect::<Vec<_>>())?;
        d.set_item("system", m.system)?;
        d.set_item("index_values", m.index_values.iter().map(|(a, x)| (*a, x.value, x.unit)).collect::<Vec<_>>())?;
        d.set_item("stage_position", m.stage_position.iter().map(|(a, x)| (a.to_string(), x.value, x.unit)).collect::<Vec<_>>())?;
        d.set_item("channels", m.channels.iter().map(|c| (c.name.clone(), c.color.clone(), c.emission.as_ref().map(q),
                                                         c.excitation.as_ref().map(q))).collect::<Vec<_>>())?;
        d.set_item("warnings", m.warnings.clone())?;
        d.set_item("timepoints", m.timepoints.iter().map(|p| p.iter().map(|(a, x)| (a.to_string(), x.value, x.unit))
            .collect::<Vec<_>>()).collect::<Vec<_>>())?;
        Ok(Some(d))
    }

    /// (rows, columns, samples, dtype) of every page of the chain (`companion._misfit`).
    fn page_shapes(&self) -> Vec<(u64, u64, u64, Option<&'static str>)> {
        self.pages.iter().map(|p| (p.imagelength, p.imagewidth, p.samplesperpixel, p.dtype)).collect()
    }

    /// `companion._follow` (Workplan MR56 stage 4): None when the file is no
    /// `BinaryOnly` stub; (False, why, written, warnings) when its metadata file cannot be
    /// followed; (True, where, CompanionFiles, key, warnings) otherwise.
    #[pyo3(signature = (limit=4, turbo=true))]
    fn follow<'py>(&self, py: Python<'py>, limit: usize, turbo: bool) -> PyResult<Option<Bound<'py, pyo3::types::PyTuple>>> {
        let ome = if self.kinds.contains(&"ome") { self.pages.first().map(|p| p.description.clone()).unwrap_or_default() } else { String::new() };
        let pages: Vec<(u64, u64, u64, Option<&str>)> = self.pages.iter().map(|p| (p.imagelength, p.imagewidth, p.samplesperpixel, p.dtype)).collect();
        let (found, warnings) = py.detach(|| micro_reader_formats::companion_files::follow(&self.path, &ome, &pages, limit, turbo));
        Ok(match found {
            Ok(None) => None,
            Err((why, written)) => Some(pyo3::types::PyTuple::new(py, [false.into_pyobject(py)?.to_owned().into_any(),
                why.into_pyobject(py)?.into_any(), written.into_pyobject(py)?.into_any(),
                warnings.into_pyobject(py)?.into_any()])?),
            Ok(Some((where_, c, key))) => Some(pyo3::types::PyTuple::new(py, [true.into_pyobject(py)?.to_owned().into_any(),
                where_.to_string_lossy().into_owned().into_pyobject(py)?.into_any(),
                Bound::new(py, PyCompanion(c))?.into_any(),
                key.to_string_lossy().into_owned().into_pyobject(py)?.into_any(),
                warnings.into_pyobject(py)?.into_any()])?),
        })
    }

    /// The read engine's plan of image `k` (of the last `images`) for `region`
    /// [(start, stop)] along its axes, into an output of byte `strides` along them:
    /// (rows as int64 bytes, their number, whether to fill the output with the no-data
    /// value first, the byte tables the rows name). FILE: an index into "files", CODEC
    /// 0 (the image's codec), DST: a byte offset into the output.
    #[pyo3(signature = (k, region, strides, raw_task_bytes=8 << 20))]
    fn plan<'py>(&self, py: Python<'py>, k: usize, region: Vec<(u64, u64)>, strides: Vec<i64>, raw_task_bytes: u64)
        -> PyResult<PlanPy<'py>> {
        let model = self.model.lock().unwrap().clone()
            .ok_or_else(|| PyValueError::new_err("TiffModel.plan before images()"))?;
        if k >= model.images.len() {
            return Err(PyValueError::new_err(format!("no image {k}")));
        }
        let plan = py.detach(|| model.plan(k, &region, &strides, raw_task_bytes)).map_err(crate::errors::to_py_err)?;
        let mut bytes = Vec::with_capacity(plan.rows.len() * micro_reader_formats::model::PLAN_COLUMNS * 8);
        for row in &plan.rows {
            for v in row {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
        let tables = plan.tables.iter().map(|t| PyBytes::new(py, t)).collect();
        Ok((PyBytes::new(py, &bytes), plan.rows.len(), plan.fill, tables))
    }

    /// The file metadata ported (as `tiff_metadata`): every kind, or only `kind`'s
    /// ({kind: value or None}).
    #[pyo3(signature = (kind=None))]
    fn metadata<'py>(&self, py: Python<'py>, kind: Option<&str>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for k in METADATA_KINDS.into_iter().filter(|k| kind.is_none_or(|w| w == *k)) {
            let v = py.detach(|| metadata_of(&self.reader(), &self.st, k, self.mm.as_ref()));
            out.set_item(k, match &v {
                Some(v) => meta_value(py, v)?,
                None => py.None().into_bound(py),
            })?;
        }
        Ok(out)
    }
}

/// What micro-reader's OME metadata reads of the OME-XML `xml` (formats' tiff::omexml):
/// ([(starts [(FileName or None, [IFD])], refs [ID], pixels None or (attrs {name:
/// value}, channels [{name: value}], first plane {name: value} or None, stamps [(TheT,
/// DeltaT, DeltaTUnit)], timepoints [(TheT, its first plane {name: value})]), the Image's {ID, Name}, its WellSample's {PositionX, ...} or
/// None)], {annotation ID: [{name: value} per ModuloAlong]}); None
/// where the Python reader must read it (it does not parse here, or Python raises).
#[pyfunction]
fn ome_summary<'py>(py: Python<'py>, xml: &str) -> PyResult<Option<Bound<'py, pyo3::types::PyTuple>>> {
    use micro_reader_formats::tiff::omexml::{summary, Attrs};
    let Ok(s) = py.detach(|| summary(xml)) else { return Ok(None) };
    let dict = |a: &Attrs| -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in a {
            d.set_item(*k, v)?;
        }
        Ok(d)
    };
    let images = PyList::empty(py);
    for im in &s.images {
        let starts = PyList::empty(py);
        for (name, ifds) in &im.starts {
            starts.append((name.as_deref(), ifds.clone()))?;
        }
        let pixels = match &im.pixels {
            None => py.None().into_bound(py),
            Some(p) => {
                let channels = PyList::empty(py);
                for c in &p.channels {
                    channels.append(dict(c)?)?;
                }
                let first = match &p.first_plane {
                    None => py.None().into_bound(py),
                    Some(a) => dict(a)?.into_any(),
                };
                let timepoints = PyList::empty(py);
                for (t, a) in &p.timepoints {
                    timepoints.append((*t, dict(a)?))?;
                }
                (dict(&p.attrs)?, channels, first, p.stamps.clone(), timepoints).into_pyobject(py)?.into_any()
            }
        };
        let well_sample = match &im.well_sample {
            None => py.None().into_bound(py),
            Some(a) => dict(a)?.into_any(),
        };
        images.append((starts, im.refs.clone(), pixels, dict(&im.attrs)?, well_sample))?;
    }
    let annotations = PyDict::new(py);
    for (id, along) in &s.annotations {
        let l = PyList::empty(py);
        for a in along {
            l.append(dict(a)?)?;
        }
        annotations.set_item(id.as_deref(), l)?;
    }
    Ok(Some(pyo3::types::PyTuple::new(py, [images.into_any(), annotations.into_any()])?))
}

/// A file set whose planes are TIFF pages or files (Workplan MR56 stage 4): its members
/// opened on demand in Rust, and every read of its images planned for the engine
/// (crate micro-reader-formats, `tiff::fileset`).
/// A plan as `TiffModel.plan` returns it: (rows, their number, fill first, tables).
type PlanPy<'py> = (Bound<'py, PyBytes>, usize, bool, Vec<Bound<'py, PyBytes>>);

#[pyclass(frozen, name = "PlaneSet")]
pub(crate) struct PyPlaneSet(pub(crate) std::sync::Arc<micro_reader_formats::tiff::fileset::PlaneSet>);

/// A codec of the model (`tiff::model::Codec`) as the binding passes it to the engine.
fn codec_dict<'py>(py: Python<'py>, c: &micro_reader_formats::tiff::model::Codec) -> PyResult<Bound<'py, PyDict>> {
    let cd = PyDict::new(py);
    cd.set_item("kind", c.kind)?;
    cd.set_item("itemsize", c.itemsize)?;
    cd.set_item("samples", c.samples)?;
    cd.set_item("predictor", c.predictor)?;
    cd.set_item("big_endian", c.big_endian)?;
    cd.set_item("colour", c.colour)?;
    cd.set_item("jpeg_header", c.jpeg_header)?;
    cd.set_item("gap", c.gap)?;
    cd.set_item("bits", c.bits)?;
    cd.set_item("reverse_bits", c.reverse_bits)?;
    cd.set_item("eer", c.eer)?;
    cd.set_item("scaled", c.scaled)?;
    Ok(cd)
}

#[pymethods]
impl PyPlaneSet {
    /// `pages`: members are plain pages; `limit`: members open at once; `checks`: a
    /// companion's expectations, {member path: (listed UUID, companion UUID, companion
    /// path, [(IFD, rows, columns, dtype or None, samples)])}; `turbo`: libjpeg-turbo.
    #[new]
    #[pyo3(signature = (pages, limit, checks=None, turbo=true))]
    #[allow(clippy::type_complexity)]
    fn new(pages: bool, limit: usize,
           checks: Option<std::collections::HashMap<String, (Option<String>, Option<String>, String,
                                                            Vec<(usize, u64, u64, Option<String>, usize)>)>>,
           turbo: bool) -> Self {
        use micro_reader_formats::tiff::fileset::{MemberCheck, PlaneSet};
        let checks = checks.unwrap_or_default().into_iter().map(|(path, (listed, companion_uuid, companion, pages))| {
            (std::path::PathBuf::from(path), MemberCheck { listed, companion_uuid, companion, pages })
        }).collect();
        PyPlaneSet(std::sync::Arc::new(PlaneSet::new(pages, limit, checks, turbo)))
    }

    /// Add an image: planes [((t, c, z), member path, IFD or None)]; each plane `rows` x
    /// `cols` of `dtype` with `samples` samples. Returns its number.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn add_image(&self, planes: Vec<((i64, i64, i64), String, Option<usize>)>, rows: u64, cols: u64, dtype: &str,
                 samples: usize, name: &str) -> usize {
        let planes: Vec<_> = planes.into_iter().map(|(k, p, i)| (k, std::path::PathBuf::from(p), i)).collect();
        self.0.add_image(&planes, rows, cols, dtype, samples, name)
    }

    /// Add an image whose planes are planes of their members' one stack: [((t, c, z),
    /// member path, plane in it, planes it holds)] (MetaMorph `.nd` members). Returns its
    /// number.
    #[allow(clippy::type_complexity)]
    fn add_stack_image(&self, planes: Vec<((i64, i64, i64), String, usize, usize)>, rows: u64, cols: u64, dtype: &str,
                       name: &str) -> usize {
        use micro_reader_formats::tiff::fileset::At;
        let planes: Vec<_> = planes.into_iter().map(|(k, p, i, n)| (k, std::path::PathBuf::from(p), At::Stack(i, n))).collect();
        self.0.add_planes(&planes, rows, cols, dtype, 1, name)
    }

    /// (dtype, read unit (y, x) or None, shape (y, x)) of page `ifd` of member `path`, or
    /// of its first image without `ifd` (`shape`: what it must be).
    #[pyo3(signature = (path, ifd=None, samples=1, shape=None))]
    #[allow(clippy::type_complexity)]
    fn info(&self, py: Python<'_>, path: &str, ifd: Option<usize>, samples: usize, shape: Option<(u64, u64)>)
        -> PyResult<(String, Option<(u64, u64)>, (u64, u64))> {
        py.detach(|| self.0.info(std::path::Path::new(path), ifd, samples, shape)).map_err(crate::errors::to_py_err)
    }

    /// None when member `path`'s plane (`ifd`, its first image, or -- `depth` given -- its
    /// one stack of `depth` planes) is one plane of image `k`'s size and type, else what is
    /// wrong (`File.check_members`).
    #[pyo3(signature = (k, path, ifd=None, depth=None))]
    fn check(&self, py: Python<'_>, k: usize, path: &str, ifd: Option<usize>, depth: Option<usize>) -> PyResult<Option<String>> {
        use micro_reader_formats::tiff::fileset::At;
        let at = match depth {
            Some(n) => At::Stack(0, n),
            None => At::of(ifd),
        };
        py.detach(|| self.0.check_member(k, std::path::Path::new(path), at)).map_err(crate::errors::to_py_err)
    }

    /// Every file the plans name so far (rows' FILE indexes into it).
    fn files(&self) -> Vec<String> {
        self.0.files().iter().map(|f| f.to_string_lossy().into_owned()).collect()
    }

    /// The plan of image `k` for `region` [(start, stop)] along t, c, z, y, x (and the
    /// samples), into an output of byte `strides` along them: (rows as int64 bytes, their
    /// number, the codecs (dicts) the rows' CODEC names, the tables, the planes to fill
    /// with 0, [(plane, no-data value)]); a plane is its place in the region, t c z
    /// flattened.
    #[allow(clippy::type_complexity)]
    fn plan<'py>(&self, py: Python<'py>, k: usize, region: Vec<(i64, i64)>, strides: Vec<i64>, raw_task_bytes: u64)
        -> PyResult<(Bound<'py, PyBytes>, usize, Bound<'py, PyList>, Vec<Bound<'py, PyBytes>>, Vec<usize>, Bound<'py, PyList>)> {
        use micro_reader_formats::tiff::model::Nodata;
        let plan = py.detach(|| self.0.plan(k, &region, &strides, raw_task_bytes)).map_err(crate::errors::to_py_err)?;
        let mut bytes = Vec::with_capacity(plan.rows.len() * micro_reader_formats::model::PLAN_COLUMNS * 8);
        for row in &plan.rows {
            for v in row {
                bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
        let codecs = PyList::empty(py);
        for c in &plan.codecs {
            codecs.append(codec_dict(py, c)?)?;
        }
        let nodata = PyList::empty(py);
        for (plane, v) in &plan.nodata {
            match v {
                Nodata::Int(i) => nodata.append((*plane, *i))?,
                Nodata::Float(f) => nodata.append((*plane, *f))?,
            }
        }
        let tables = plan.tables.iter().map(|t| PyBytes::new(py, t)).collect();
        Ok((PyBytes::new(py, &bytes), plan.rows.len(), codecs, tables, plan.zero, nodata))
    }
}

/// An OME companion in Rust (crate micro-reader-formats, `companion_files`; Workplan MR56
/// stage 4): its images, plates, metadata and member views, its members opened and
/// checked by its plane set.
#[pyclass(frozen, name = "CompanionFiles")]
struct PyCompanion(micro_reader_formats::companion_files::Companion);

fn quantity_py(q: &micro_reader_formats::model::Quantity) -> (f64, &'static str) {
    (q.value, q.unit)
}

/// An `ImageMeta` as the binding passes it (see `TiffModel.image_metadata`).
fn meta_dict<'py>(py: Python<'py>, m: &micro_reader_formats::tiff::metadata::ImageMeta,
                  warnings: &[(&'static str, String)]) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("pixel_sizes", m.pixel_sizes.iter().map(|(a, x)| (a.to_string(), x.value, x.unit)).collect::<Vec<_>>())?;
    d.set_item("position", m.position.iter().map(|(a, x)| (a.to_string(), x.value, x.unit)).collect::<Vec<_>>())?;
    d.set_item("system", m.system)?;
    d.set_item("index_values", m.index_values.iter().map(|(a, x)| (*a, x.value, x.unit)).collect::<Vec<_>>())?;
    d.set_item("stage_position", m.stage_position.iter().map(|(a, x)| (a.to_string(), x.value, x.unit)).collect::<Vec<_>>())?;
    d.set_item("channels", m.channels.iter().map(|c| (c.name.clone(), c.color.clone(), c.emission.as_ref().map(quantity_py),
                                                     c.excitation.as_ref().map(quantity_py))).collect::<Vec<_>>())?;
    d.set_item("warnings", warnings.to_vec())?;
    d.set_item("timepoints", m.timepoints.iter().map(|p| p.iter().map(|(a, x)| (a.to_string(), x.value, x.unit))
        .collect::<Vec<_>>()).collect::<Vec<_>>())?;
    Ok(d)
}

fn cfile_dict<'py>(py: Python<'py>, f: &micro_reader_formats::companion_files::CFile) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let images = PyList::empty(py);
    for im in &f.images {
        let e = PyDict::new(py);
        e.set_item("series", im.series)?;
        e.set_item("planes", im.planes.iter().map(|(k, p, i)| (*k, p.to_string_lossy().into_owned(), *i)).collect::<Vec<_>>())?;
        e.set_item("shape", im.shape.to_vec())?;
        e.set_item("dtype", &im.dtype)?;
        e.set_item("unit", im.unit)?;
        e.set_item("samples", im.samples)?;
        e.set_item("name", &im.name)?;
        e.set_item("own_name", im.own_name.clone())?;
        e.set_item("index", im.index.clone())?;
        e.set_item("start", im.start)?;
        e.set_item("drop", &im.drop)?;
        images.append(e)?;
    }
    d.set_item("images", images)?;
    let plates = PyList::empty(py);
    for p in &f.plates {
        let e = PyDict::new(py);
        e.set_item("name", &p.name)?;
        e.set_item("row_names", p.row_names.clone())?;
        e.set_item("column_names", p.column_names.clone())?;
        e.set_item("wells", p.wells.clone())?;
        e.set_item("acquisitions", p.acquisitions.clone())?;
        plates.append(e)?;
    }
    d.set_item("plates", plates)?;
    d.set_item("warnings", f.warnings.clone())?;
    Ok(d)
}

/// A plan of plates in `Core.plates`' form (dicts) as the Rust model's.
fn plates_of(plan: &Bound<'_, PyList>) -> PyResult<Vec<micro_reader_formats::companion::Plate>> {
    let mut out = Vec::new();
    for p in plan.iter() {
        let wells: Vec<(i64, i64)> = p.get_item("wells")?.try_iter()?.map(|w| w?.extract()).collect::<PyResult<_>>()?;
        let places: std::collections::HashMap<usize, (i64, i64, i64, i64)> = p.get_item("places")?.extract()?;
        let mut places: Vec<(usize, (i64, i64, i64, i64))> = places.into_iter().collect();
        places.sort_by_key(|x| x.0);
        out.push(micro_reader_formats::companion::Plate {
            name: p.get_item("name")?.extract()?, rows: p.get_item("rows")?.extract()?, columns: p.get_item("columns")?.extract()?,
            wells, acquisitions: p.get_item("acquisitions")?.extract()?, places,
        });
    }
    Ok(out)
}

#[pymethods]
impl PyCompanion {
    /// `path`: the companion (or an OME-TIFF's own OME-XML); `own_planes`: a TiffData
    /// naming no file is this file's; `check`: members checked against the companion.
    #[new]
    #[pyo3(signature = (path, own_planes=false, limit=32, check=true, turbo=true))]
    fn new(py: Python<'_>, path: &str, own_planes: bool, limit: usize, check: bool, turbo: bool) -> PyResult<Self> {
        use micro_reader_formats::companion_files::Companion;
        let core = py.detach(|| micro_reader_formats::companion_files::parsed(std::path::Path::new(path), own_planes))
            .map_err(crate::errors::to_py_err)?;
        Ok(PyCompanion(Companion::new(core, limit, check, turbo)))
    }

    /// (declared, where, used): the encoding used when the declared one did not fit.
    #[getter]
    fn fallback(&self) -> Option<(String, String, String)> {
        self.0.core.fallback.clone()
    }

    /// The members, as the companion lists them.
    #[getter]
    fn members(&self) -> Vec<String> {
        self.0.core.members.iter().map(|m| m.to_string_lossy().into_owned()).collect()
    }

    /// The root's UUID.
    #[getter]
    fn uuid(&self) -> Option<String> {
        self.0.core.uuid.clone()
    }

    /// Whether a plate places any image (OME-TIFF plates).
    fn has_places(&self) -> bool {
        self.0.core.plates.as_ref().is_ok_and(|p| p.iter().any(|x| !x.places.is_empty()))
    }

    /// The members' plane set (`micro_reader_core.PlaneSet`), shared.
    fn plane_set(&self) -> PyPlaneSet {
        PyPlaneSet(self.0.set.clone())
    }

    /// The companion file's images and plates (`_CompanionFile`).
    #[pyo3(signature = (path_text, plates=false, plan=None))]
    fn file<'py>(&self, py: Python<'py>, path_text: &str, plates: bool, plan: Option<Bound<'py, PyList>>) -> PyResult<Bound<'py, PyDict>> {
        let plan = plan.map(|p| plates_of(&p)).transpose()?;
        let f = py.detach(|| self.0.file(path_text, plates, plan.as_deref())).map_err(crate::errors::to_py_err)?;
        cfile_dict(py, &f)
    }

    /// Member `key` (the file `path`) opened alone: its images (`_member_file`).
    fn member_file<'py>(&self, py: Python<'py>, path: &str, key: &str, where_: &str) -> PyResult<Bound<'py, PyDict>> {
        let f = py.detach(|| self.0.member_file(std::path::Path::new(path), std::path::Path::new(key), where_))
            .map_err(crate::errors::to_py_err)?;
        cfile_dict(py, &f)
    }

    /// The member key of `path` (`own`: its own OME UUID), or None.
    #[pyo3(signature = (path, own=None))]
    fn key_of(&self, path: &str, own: Option<&str>) -> Option<String> {
        self.0.key_of(std::path::Path::new(path), own).map(|p| p.to_string_lossy().into_owned())
    }

    /// Why member `key`'s pages ([(rows, columns, samples, dtype)] per IFD) do not fit.
    fn misfit(&self, key: &str, pages: Vec<(u64, u64, u64, Option<String>)>) -> Option<String> {
        let pages: Vec<(u64, u64, u64, Option<&str>)> = pages.iter().map(|(a, b, c, d)| (*a, *b, *c, d.as_deref())).collect();
        self.0.misfit(std::path::Path::new(key), &pages)
    }

    /// Image `number`'s metadata (`_series_metadata`): beginning at `start` with
    /// `n_channels` channels; `planes` [(member, IFD)]: the members' own metadata fills
    /// what the companion lacks.
    #[pyo3(signature = (number, start=(0, 0, 0), n_channels=None, planes=None))]
    fn metadata<'py>(&self, py: Python<'py>, number: usize, start: (i64, i64, i64), n_channels: Option<usize>,
                     planes: Option<Vec<(String, usize)>>) -> PyResult<Bound<'py, PyDict>> {
        let planes: Option<Vec<(std::path::PathBuf, usize)>> = planes.map(|v| v.into_iter().map(|(p, i)| (p.into(), i)).collect());
        let (m, w) = py.detach(|| self.0.metadata(number, start, n_channels, planes.as_deref())).map_err(crate::errors::to_py_err)?;
        meta_dict(py, &m, &w)
    }
}

/// `scanr.old_plate_of` in Rust: the descriptor of the older scanR plate whose data file
/// `path` is, or None.
/// How many companions the Rust route parsed in this process (not taken from its cache).
#[pyfunction]
fn companion_parses() -> usize {
    micro_reader_formats::companion_files::parses()
}

#[pyfunction]
fn scanr_old_plate_of(path: &str) -> Option<String> {
    micro_reader_formats::plates::scanr::old_plate_of(std::path::Path::new(path)).map(|p| p.to_string_lossy().into_owned())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(scanr_old_plate_of, m)?)?;
    m.add_function(wrap_pyfunction!(companion_parses, m)?)?;
    m.add_class::<TiffModel>()?;
    m.add_class::<PyPlaneSet>()?;
    m.add_class::<PyCompanion>()?;
    m.add_function(wrap_pyfunction!(ome_summary, m)?)?;
    m.add_function(wrap_pyfunction!(tiff_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(zeiss_sem, m)?)?;
    m.add_function(wrap_pyfunction!(tiff_tags, m)?)?;
    m.add_function(wrap_pyfunction!(tiff_structure, m)?)?;
    m.add_function(wrap_pyfunction!(tiff_pages, m)?)?;
    m.add_function(wrap_pyfunction!(tiff_series, m)?)?;
    Ok(())
}
