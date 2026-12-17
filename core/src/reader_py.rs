//! micro-reader's Rust API for Python: the `micro_reader` crate's `File` (open, list,
//! metadata, read, parts, views, outline, members, canvas), `group_files` and
//! `read_many`, as micro-reader's Python package wraps them (`_rust_file.py`). Nothing
//! here decides anything: what a file gives is the crate's, handed on as JSON text
//! (`micro_reader::json`, one conversion for every caller) and pixels written straight
//! into the caller's buffers.
//!
//! An error is a `ReaderError` whose `kind` attribute names the exception micro-reader's
//! Python API raises for it (`ErrorKind::python_name`: "CorruptFileError",
//! "UnsupportedFormatError", ...) and whose `warnings` are those due before it.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;

use micro_reader::present::{Axes, Presentation, Samples, Squeeze};
use micro_reader::{json, ReadRequest, Reader};

use crate::Engine;

pyo3::create_exception!(micro_reader_core, ReaderError, PyException,
                        "An error of micro-reader's Rust API: `kind` names the Python exception it stands for.");

fn to_err(e: micro_reader::Error) -> PyErr {
    let err = ReaderError::new_err(e.message.clone());
    Python::attach(|py| {
        let v = err.value(py);
        let _ = v.setattr("kind", e.kind.python_name());
        // (Python warning class name, text): what was due before the error
        let said: Vec<(&str, String)> = e.warnings.iter()
            .map(|(kind, text)| (micro_reader::Category::of_kind(kind).python_name(), text.clone())).collect();
        let _ = v.setattr("warnings", said);
    });
    err
}

/// A writable, C-contiguous buffer of exactly `need` bytes, as (address, length).
fn out_buffer(out: &Bound<'_, PyAny>, need: usize, what: &str) -> PyResult<(usize, usize)> {
    let buf: PyBuffer<u8> = PyBuffer::get(out)?;
    if buf.readonly() || !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{what}: out must be a writable, C-contiguous buffer")));
    }
    if buf.len_bytes() != need {
        return Err(PyValueError::new_err(format!("{what}: out holds {} bytes; the region needs {need}", buf.len_bytes())));
    }
    Ok((buf.buf_ptr() as usize, buf.len_bytes()))
}

/// `axes`: "native", "canonical" or letters; `samples`: "keep" or "channels"; `squeeze`:
/// "no", "all" or letters; `lam`: a lambda scan's bands as an axis l ("axis"), along c
/// ("c"), or as `open` decides from `axes` ("auto").
pub(crate) fn presentation(axes: &str, samples: &str, squeeze: &str, lam: &str) -> PyResult<Presentation> {
    Ok(Presentation {
        axes: match axes {
            "native" => Axes::Native,
            "canonical" => Axes::Canonical,
            a => Axes::Exact(a.to_string()),
        },
        samples: match samples {
            "keep" => Samples::Keep,
            "channels" => Samples::Channels,
            s => return Err(PyValueError::new_err(format!("samples={s:?}: 'keep' or 'channels'"))),
        },
        squeeze: match squeeze {
            "no" => Squeeze::No,
            "all" => Squeeze::All,
            s => Squeeze::These(s.to_string()),
        },
        lambda: match lam {
            "axis" => Some(true),
            "c" => Some(false),
            "auto" => None,
            s => return Err(PyValueError::new_err(format!("lambda={s:?}: 'axis', 'c' or 'auto'"))),
        },
    })
}

/// A file opened through micro-reader's Rust API.
#[pyclass(frozen, module = "micro_reader_core")]
pub struct ReaderFile(micro_reader::File);

#[pymethods]
impl ReaderFile {
    /// The file: format, path, opened, backend, warnings, coordinate systems,
    /// transformations, plates, the collection tree, member and side files (JSON).
    fn describe(&self, py: Python<'_>) -> String {
        py.detach(|| json::file(&self.0).to_string())
    }

    /// Release the file's handles (`File::release`); what opening worked out stays.
    fn release(&self, py: Python<'_>) {
        py.detach(|| self.0.release())
    }

    /// Every image as listed (JSON list).
    fn images(&self) -> String {
        json::images(&self.0).to_string()
    }

    /// Image `image`'s metadata (JSON).
    fn metadata(&self, py: Python<'_>, image: usize) -> PyResult<String> {
        py.detach(|| self.0.metadata(image).map(|md| json::metadata(&self.0, &md).to_string())).map_err(to_err)
    }

    /// Image `image`'s metadata at resolution level `level` (JSON).
    fn level_metadata(&self, py: Python<'_>, image: usize, level: usize) -> PyResult<String> {
        py.detach(|| self.0.level_metadata(image, level).map(|md| json::metadata(&self.0, &md).to_string()))
            .map_err(to_err)
    }

    /// `region` ((start, stop) per axis of the image as listed) of level `level` into
    /// `out` (a writable C-contiguous buffer of exactly the region's bytes).
    fn read(&self, py: Python<'_>, image: usize, level: usize, region: Vec<(usize, usize)>,
            out: &Bound<'_, PyAny>) -> PyResult<u64> {
        let info = self.0.images().get(image).ok_or_else(|| PyValueError::new_err(format!("no image {image}")))?;
        let (addr, len) = out_buffer(out, info.region_bytes(&region), "read")?;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            self.0.read_counted(image, level, &region, out)
        }).map_err(to_err)
    }

    /// Every `steps[i]`-th position of `spans[i]` of level `level` into `out` (a stepped
    /// read, a piece at a time).
    fn read_stepped(&self, py: Python<'_>, image: usize, level: usize, spans: Vec<(usize, usize)>, steps: Vec<usize>,
                    out: &Bound<'_, PyAny>) -> PyResult<u64> {
        let info = self.0.images().get(image).ok_or_else(|| PyValueError::new_err(format!("no image {image}")))?;
        let need = spans.iter().zip(&steps).map(|((a, b), s)| if *s > 0 && b > a { (b - a).div_ceil(*s) } else { 0 })
            .product::<usize>() * info.dtype.itemsize();
        let (addr, len) = out_buffer(out, need, "read_stepped")?;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            self.0.read_stepped(image, level, &spans, &steps, out)
        }).map_err(to_err)
    }

    /// As `read_stepped`, over the axes of a view (axes, samples, squeeze as `view`).
    #[allow(clippy::too_many_arguments)]
    fn read_view_stepped(&self, py: Python<'_>, image: usize, level: usize, axes: &str, samples: &str, squeeze: &str, lam: &str,
                         spans: Vec<(usize, usize)>, steps: Vec<usize>, out: &Bound<'_, PyAny>) -> PyResult<u64> {
        let p = presentation(axes, samples, squeeze, lam)?;
        let v = self.0.view(image, &p).map_err(to_err)?;
        let item = self.0.images()[image].dtype.itemsize();
        let need = spans.iter().zip(&steps).map(|((a, b), s)| if *s > 0 && b > a { (b - a).div_ceil(*s) } else { 0 })
            .product::<usize>() * item;
        let (addr, len) = out_buffer(out, need, "read_view_stepped")?;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            self.0.read_view_stepped(image, level, &v, &spans, &steps, out)
        }).map_err(to_err)
    }

    /// Image `image`'s parts when it is ragged (JSON list; empty when it is not).
    fn parts(&self, image: usize) -> PyResult<String> {
        self.0.parts(image).map(|ps| serde_json_list(ps.iter().map(json::image_info))).map_err(to_err)
    }

    /// Whether level `level` of image `image` reads any rectangle exactly (`File::exact_reads`).
    fn exact_reads(&self, image: usize, level: usize) -> PyResult<bool> {
        self.0.exact_reads(image, level).map_err(to_err)
    }

    /// The member files kept parsed or open now (`File::open_members`).
    fn open_members(&self) -> usize {
        self.0.open_members()
    }

    /// Whether image `image`'s channels do not share one sampling (`File::is_ragged`).
    fn is_ragged(&self, image: usize) -> PyResult<bool> {
        self.0.is_ragged(image).map_err(to_err)
    }

    /// The metadata of part `part` of image `image` (JSON).
    fn part_metadata(&self, py: Python<'_>, image: usize, part: usize) -> PyResult<String> {
        py.detach(|| self.0.part_metadata(image, part).map(|md| json::metadata(&self.0, &md).to_string()))
            .map_err(to_err)
    }

    /// `region` of level `level` of part `part` of image `image` into `out`.
    fn read_part(&self, py: Python<'_>, image: usize, part: usize, level: usize, region: Vec<(usize, usize)>,
                 out: &Bound<'_, PyAny>) -> PyResult<()> {
        let parts = self.0.parts(image).map_err(to_err)?;
        let info = parts.get(part).ok_or_else(|| PyValueError::new_err(format!("image {image} has no part {part}")))?;
        let (addr, len) = out_buffer(out, info.region_bytes(&region), "read_part")?;
        py.detach(|| {
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            self.0.read_part(image, part, level, &region, out)
        }).map_err(to_err)
    }

    /// Image `image` presented (axes "native" / "canonical" / letters, samples "keep" /
    /// "channels", squeeze "no" / "all" / letters): its axes, shapes, samples, folding,
    /// bands (JSON).
    fn view(&self, image: usize, axes: &str, samples: &str, squeeze: &str, lam: &str) -> PyResult<String> {
        let v = self.0.view(image, &presentation(axes, samples, squeeze, lam)?).map_err(to_err)?;
        json::view(&self.0, image, &v).map(|j| j.to_string()).map_err(to_err)
    }

    /// The metadata of image `image` as that view presents it (JSON).
    fn view_metadata(&self, py: Python<'_>, image: usize, axes: &str, samples: &str, squeeze: &str, lam: &str) -> PyResult<String> {
        let p = presentation(axes, samples, squeeze, lam)?;
        py.detach(|| {
            let v = self.0.view(image, &p)?;
            let md = self.0.view_metadata(image, &v)?;
            json::view_metadata(&self.0, image, &v, &md).map(|j| j.to_string())
        }).map_err(to_err)
    }

    /// `region` (per axis of the view) of level `level` of image `image` as that view
    /// presents it, into `out`.
    #[allow(clippy::too_many_arguments)]
    fn read_view(&self, py: Python<'_>, image: usize, level: usize, axes: &str, samples: &str, squeeze: &str, lam: &str,
                 region: Vec<(usize, usize)>, out: &Bound<'_, PyAny>) -> PyResult<u64> {
        let p = presentation(axes, samples, squeeze, lam)?;
        let v = self.0.view(image, &p).map_err(to_err)?;
        let item = self.0.images()[image].dtype.itemsize();
        let need = region.iter().map(|(a, b)| b.saturating_sub(*a)).product::<usize>() * item;
        let (addr, len) = out_buffer(out, need, "read_view")?;
        py.detach(|| {
            let (data, decoded) = self.0.read_view_counted(image, level, &v, &region)?;
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            out.copy_from_slice(&data);
            Ok(decoded)
        }).map_err(to_err)
    }

    /// The metadata of image `image` at level `level` as that view presents it (JSON).
    #[allow(clippy::too_many_arguments)]
    fn view_level_metadata(&self, py: Python<'_>, image: usize, level: usize, axes: &str, samples: &str,
                           squeeze: &str, lam: &str) -> PyResult<String> {
        let p = presentation(axes, samples, squeeze, lam)?;
        py.detach(|| {
            let v = self.0.view(image, &p)?;
            let md = self.0.view_level_metadata(image, level, &v)?;
            json::view_metadata(&self.0, image, &v, &md).map(|j| j.to_string())
        }).map_err(to_err)
    }

    /// Part `part` of image `image` presented (as `view`, JSON).
    fn part_view(&self, image: usize, part: usize, axes: &str, samples: &str, squeeze: &str, lam: &str) -> PyResult<String> {
        let v = self.0.part_view(image, part, &presentation(axes, samples, squeeze, lam)?).map_err(to_err)?;
        Ok(json::part_view(&v).to_string())
    }

    /// The metadata of part `part` of image `image` as that view presents it (JSON).
    #[allow(clippy::too_many_arguments)]
    fn part_view_metadata(&self, py: Python<'_>, image: usize, part: usize, axes: &str, samples: &str,
                          squeeze: &str, lam: &str) -> PyResult<String> {
        let p = presentation(axes, samples, squeeze, lam)?;
        py.detach(|| {
            let v = self.0.part_view(image, part, &p)?;
            self.0.part_view_metadata(image, part, &v).map(|md| json::metadata(&self.0, &md).to_string())
        }).map_err(to_err)
    }

    /// `region` (per axis of the view) of level `level` of part `part` of image `image`
    /// as that view presents it, into `out`.
    #[allow(clippy::too_many_arguments)]
    fn read_part_view(&self, py: Python<'_>, image: usize, part: usize, level: usize, axes: &str, samples: &str,
                      squeeze: &str, lam: &str, region: Vec<(usize, usize)>, out: &Bound<'_, PyAny>) -> PyResult<u64> {
        let p = presentation(axes, samples, squeeze, lam)?;
        let v = self.0.part_view(image, part, &p).map_err(to_err)?;
        let item = self.0.parts(image).map_err(to_err)?[part].dtype.itemsize();
        let need = region.iter().map(|(a, b)| b.saturating_sub(*a)).product::<usize>() * item;
        let (addr, len) = out_buffer(out, need, "read_part_view")?;
        py.detach(|| {
            let (data, decoded) = self.0.read_part_view_counted(image, part, level, &v, &region)?;
            let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
            out.copy_from_slice(&data);
            Ok(decoded)
        }).map_err(to_err)
    }

    /// What listing the coordinate transformations warns about, the images presented as
    /// (axes, samples, squeeze) (JSON `[[category, text], ...]`).
    #[pyo3(signature = (axes="canonical", samples="keep", squeeze="no", lam="auto"))]
    fn transformation_warnings(&self, py: Python<'_>, axes: &str, samples: &str, squeeze: &str, lam: &str) -> PyResult<String> {
        let p = presentation(axes, samples, squeeze, lam)?;
        Ok(py.detach(|| serde_json_list(self.0.transformation_warnings_as(&p).iter()
            .map(|w| serde_json::json!([w.category.python_name(), w.text])))))
    }

    /// The coordinate transformations over the axes the images are presented with
    /// (JSON, as the file JSON's "transformations").
    #[pyo3(signature = (axes="canonical", samples="keep", squeeze="no", lam="auto"))]
    fn transformations(&self, py: Python<'_>, axes: &str, samples: &str, squeeze: &str, lam: &str) -> PyResult<String> {
        let p = presentation(axes, samples, squeeze, lam)?;
        Ok(py.detach(|| json::transformations(&self.0, &self.0.coordinate_transformations_as(&p))
            .to_string()))
    }

    /// The collection tree over the images whose indices are `indices` (JSON as the file
    /// JSON's "collection"; the leaves numbered by their place in `indices`).
    fn collection_of(&self, py: Python<'_>, indices: Vec<Vec<(String, i64)>>) -> PyResult<String> {
        py.detach(|| self.0.collection_of(&indices)).map(|c| json::collection(&c).to_string()).map_err(to_err)
    }

    /// What the format says of level `level` of image `image` beyond the common model
    /// (JSON: origin, zoom, sample_order).
    fn image_facts(&self, image: usize, level: usize) -> PyResult<String> {
        self.0.image_facts(image, level).map(|f| json::image_facts(&f).to_string()).map_err(to_err)
    }

    /// What the format says of the file beyond the common model (JSON: damage, link_files).
    fn file_facts(&self) -> String {
        json::file_facts(&self.0.file_facts()).to_string()
    }

    /// Where the rectangle (y, x, height, width) in the file's own pixel coordinates
    /// lies in level `level` of image `image`: ((y0, y1), (x0, x1)) to read, and where
    /// it goes in the rectangle (y, x).
    #[allow(clippy::type_complexity)]
    fn region_box(&self, image: usize, level: usize, y: i64, x: i64, height: i64, width: i64)
                  -> PyResult<((usize, usize), (usize, usize), (usize, usize))> {
        self.0.region_box(image, level, y, x, height, width).map(|b| (b.y, b.x, b.at)).map_err(to_err)
    }

    /// The file's structure: the header line, then its plates or series (Python
    /// `File.outline()`), the images presented as (axes, samples, squeeze).
    #[pyo3(signature = (axes="canonical", samples="keep", squeeze="no", lam="auto"))]
    fn outline(&self, py: Python<'_>, axes: &str, samples: &str, squeeze: &str, lam: &str) -> PyResult<String> {
        let p = presentation(axes, samples, squeeze, lam)?;
        py.detach(|| self.0.outline_as(&p)).map_err(to_err)
    }

    /// The header and the first outline lines (Python `repr(File)`).
    #[pyo3(signature = (axes="canonical", samples="keep", squeeze="no", lam="auto"))]
    fn summary(&self, py: Python<'_>, axes: &str, samples: &str, squeeze: &str, lam: &str) -> PyResult<String> {
        let p = presentation(axes, samples, squeeze, lam)?;
        Ok(py.detach(|| self.0.summary_as(&p)))
    }

    /// Every member file of a file set opened and checked; the number checked.
    fn check_members(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| self.0.check_members()).map_err(to_err)
    }

    /// The images whose index matches `wanted` ([(name, [value, ...])], each value an
    /// int, a str (a place's name), None (no such index) or a slice of positions), as
    /// Python's `File.select`: their numbers.
    fn select(&self, wanted: Vec<(String, Vec<Bound<'_, PyAny>>)>) -> PyResult<Vec<usize>> {
        use micro_reader::select::Value;
        use pyo3::types::{PySlice, PyString};
        let mut converted = Vec::with_capacity(wanted.len());
        for (name, values) in &wanted {
            let mut out = Vec::with_capacity(values.len());
            for v in values {
                // a plate, well, field or acquisition object is no index value (Python
                // `_plate.index_values`)
                let kind = v.get_type();
                let (type_name, module) = (kind.name()?.to_string(), kind.module()?.to_string());
                if ["Plate", "Well", "Field", "Acquisition"].contains(&type_name.as_str())
                    && ["micro_reader", "ome_zarr_pyramid"].contains(&module.split('.').next().unwrap_or("")) {
                    return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                        "select({name}=...): a {type_name} object is no index value; give its index (well=plate.well_index('C3')) or its name (well='C3')")));
                }
                out.push(if v.is_none() {
                    Value::Missing
                } else if let Ok(s) = v.cast::<PyString>() {
                    Value::Name(s.to_string())
                } else if let Ok(s) = v.cast::<PySlice>() {
                    let get = |a: &str| -> PyResult<Option<i64>> {
                        let x = s.getattr(a)?;
                        if x.is_none() { Ok(None) } else { x.extract().map(Some) }
                    };
                    Value::Span { start: get("start")?, stop: get("stop")?, step: get("step")? }
                } else {
                    Value::Number(v.extract()?)
                });
            }
            converted.push((name.as_str(), out));
        }
        self.0.select(&converted).map_err(to_err)
    }

    /// A CZI file's canvas for `key` ([(index name, value)]): a file of that one image.
    fn canvas(&self, py: Python<'_>, key: Vec<(String, i64)>) -> PyResult<ReaderFile> {
        let key: Vec<(&str, i64)> = key.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        py.detach(|| self.0.canvas(&key)).map(ReaderFile).map_err(to_err)
    }
}

fn serde_json_list(items: impl Iterator<Item = serde_json::Value>) -> String {
    serde_json::Value::Array(items.collect()).to_string()
}

/// Opens `path` through micro-reader's Rust API over `engine`, reads on `threads`
/// threads; the options as micro-reader's Python `open` (`rename`: [(index, axes)]).
#[pyfunction]
#[pyo3(signature = (engine, path, threads, mosaic=false, rename=Vec::new(), multifile=true, plates=true,
                    backend=None, all_resolutions=false, independent_files=false))]
#[allow(clippy::too_many_arguments)]
fn reader_open(py: Python<'_>, engine: &Engine, path: &str, threads: usize, mosaic: bool, rename: Vec<(String, String)>,
               multifile: bool, plates: bool, backend: Option<String>, all_resolutions: bool, independent_files: bool)
               -> PyResult<ReaderFile> {
    let reader = Reader::with_engine(engine.0.clone(), threads);
    let options = micro_reader::OpenOptions { mosaic, rename, multifile, independent_files, plates, backend, all_resolutions };
    py.detach(|| reader.open_with(path, options)).map(ReaderFile).map_err(to_err)
}

/// `group_files(paths, plates)` through micro-reader's Rust API (JSON: groups, singles,
/// warnings).
#[pyfunction]
fn reader_group_files(py: Python<'_>, engine: &Engine, threads: usize, paths: Vec<String>, plates: bool)
                      -> PyResult<String> {
    let reader = Reader::with_engine(engine.0.clone(), threads);
    py.detach(|| reader.group_files(&paths, plates)).map(|g| json::grouping(&g).to_string()).map_err(to_err)
}

/// Many reads in one go (micro-reader's `read_many`): `requests` are (file, image, level,
/// region, out), each `out` a writable C-contiguous buffer of exactly its region's bytes;
/// on `threads` threads.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn reader_read_many(py: Python<'_>, requests: Vec<(Py<ReaderFile>, usize, usize, Vec<(usize, usize)>, Bound<'_, PyAny>)>,
                    threads: usize) -> PyResult<Vec<u64>> {
    let mut held = Vec::with_capacity(requests.len());
    for (file, image, level, region, out) in &requests {
        let f = file.get();
        let info = f.0.images().get(*image).ok_or_else(|| PyValueError::new_err(format!("no image {image}")))?;
        let (addr, len) = out_buffer(out, info.region_bytes(region), "read_many")?;
        held.push((file.clone_ref(py), *image, *level, region.clone(), addr, len));
    }
    py.detach(|| {
        let mut reqs: Vec<ReadRequest<'_>> = held.iter().map(|(file, image, level, region, addr, len)| ReadRequest {
            file: &file.get().0, image: *image, level: *level, region: region.clone(),
            out: unsafe { std::slice::from_raw_parts_mut(*addr as *mut u8, *len) }, decoded: 0,
        }).collect();
        micro_reader::read_many(&mut reqs, threads).map(|_| reqs.iter().map(|r| r.decoded).collect())
    }).map_err(to_err)
}

/// The process's read engine (`micro_reader::settings::engine`): every file the Rust
/// route opens shares its open files and its decoded-segment cache.
#[pyfunction]
fn process_engine() -> Engine {
    Engine(micro_reader::settings::engine())
}



/// The most the decodes in flight held together since the last reset (`reset`: start
/// counting again from what they hold now), in bytes.
#[pyfunction]
#[pyo3(signature = (reset=false))]
fn peak_reserved(reset: bool) -> usize {
    micro_reader::memory::peak_reserved(reset)
}

/// Start (`on`) or stop recording the files whose first bytes the crate reads (to
/// recognise a format or to group files); both return the paths recorded until then.
#[pyfunction]
fn trace_heads(on: bool) -> Vec<String> {
    micro_reader::trace_heads(on).into_iter().map(|p| p.to_string_lossy().into_owned()).collect()
}

/// Set the members of a plate or companion set kept open at once (None: the default, 32).
#[pyfunction]
#[pyo3(signature = (n=None))]
fn set_open_members(n: Option<usize>) {
    micro_reader::settings::set_open_members(n)
}

/// The HDF5 files kept open between reads ([`set_open_hdf5_files`]); micro-reader's Python
/// route keeps the same number.
#[pyfunction]
fn open_hdf5_files() -> usize {
    micro_reader::settings::open_hdf5_files()
}

/// Set the HDF5 files kept open between reads (None: the default, 64).
#[pyfunction]
#[pyo3(signature = (n=None))]
fn set_open_hdf5_files(n: Option<usize>) {
    micro_reader::settings::set_open_hdf5_files(n)
}

/// Bytes from "4GB", "512 MB", "1.5g" (binary units); None when not a size.
#[pyfunction]
fn parse_size(value: &str) -> Option<usize> {
    micro_reader::memory::parse_size(value)
}

/// The budget's internal sizes, for tests that reach the streamed and refused paths with
/// small files; each size given is set, the others stay: the smallest budget, the size
/// above which a TIFF block is streamed, the size above which an ND2 frame or CZI subblock
/// is (the budget unless set), the size up to which a decoded picture is kept.
#[pyfunction]
#[pyo3(signature = (minimum_limit=None, stream_threshold=None, stream_bytes=None, picture_keep_bytes=None))]
fn set_memory_tuning(minimum_limit: Option<usize>, stream_threshold: Option<usize>, stream_bytes: Option<usize>,
                     picture_keep_bytes: Option<usize>) {
    use micro_reader::memory as m;
    if minimum_limit.is_some() {
        m::set_minimum_limit(minimum_limit);
    }
    if stream_threshold.is_some() {
        m::set_stream_threshold(stream_threshold);
    }
    if stream_bytes.is_some() {
        m::set_stream_bytes(stream_bytes);
    }
    if picture_keep_bytes.is_some() {
        m::set_picture_keep_bytes(picture_keep_bytes);
    }
}

/// Cap the bytes an uncompressed read skips between rows (0: one read per row); None
/// removes the cap (`micro_reader::settings::set_read_gap`).
#[pyfunction]
#[pyo3(signature = (n=None))]
fn set_read_gap(n: Option<usize>) {
    micro_reader::settings::set_read_gap(n)
}

/// Every size [`set_memory_tuning`] sets back to its default.
#[pyfunction]
fn reset_memory_tuning() {
    use micro_reader::memory as m;
    m::set_minimum_limit(None);
    m::set_stream_threshold(None);
    m::set_stream_bytes(None);
    m::set_picture_keep_bytes(None);
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ReaderError", m.py().get_type::<ReaderError>())?;
    // decode_threads, cache_limit, memory_limit and their setters: api_file (with the
    // argument checks of micro-reader's API)
    for f in [wrap_pyfunction!(process_engine, m)?,
              wrap_pyfunction!(parse_size, m)?, wrap_pyfunction!(set_memory_tuning, m)?,
              wrap_pyfunction!(reset_memory_tuning, m)?, wrap_pyfunction!(set_read_gap, m)?,
              wrap_pyfunction!(peak_reserved, m)?, wrap_pyfunction!(trace_heads, m)?,
              wrap_pyfunction!(set_open_members, m)?, wrap_pyfunction!(set_open_hdf5_files, m)?,
              wrap_pyfunction!(open_hdf5_files, m)?] {
        m.add_function(f)?;
    }
    // the format readers, in the order the crate tries them (micro-reader's registry names)
    m.add("READER_BACKENDS", micro_reader::BACKENDS.to_vec())?;
    m.add_class::<ReaderFile>()?;
    m.add_function(wrap_pyfunction!(reader_open, m)?)?;
    m.add_function(wrap_pyfunction!(reader_group_files, m)?)?;
    m.add_function(wrap_pyfunction!(reader_read_many, m)?)?;
    Ok(())
}
