//! micro-reader's native read engine, shipped as the package `micro-reader-core`
//! (Python module `micro_reader_core`); Workplan MR23, decisions MR-7 (this crate)
//! and MR-8 (it links micro-reader-codecs as a Rust library).
//!
//! micro-reader builds a read plan per request in Python (file, offset, length,
//! codec, source rectangle and destination per piece); the engine reads, decodes
//! and places every piece in one call, on its own threads and without Python's
//! lock (`engine.rs`).  The Python path stays as the reference the tests compare
//! with bit for bit.
//!
//! The engine itself lives in the reader crate (`../reader`, Rust crate
//! `micro-reader`, Workplan MR38), which Rust programs use without Python; this
//! crate is the binding over it and over micro-reader-formats.

mod errors;
mod dicom_py;
mod czi_py;
mod tiff_py;
mod nd2_py;
mod lif_py;
mod hdf5_py;
mod oir_py;
mod mrxs_py;
mod cellh5_py;
mod vms_py;
mod trestle_py;
mod ptu_py;
mod nrrd_py;
mod gatan_py;
mod nifti_py;
mod ecat_py;
mod amira_py;
mod obf_py;
mod sdt_py;
mod dcimg_py;
mod oif_py;
mod plates_py;
mod companion_py;
mod mrc_py;
mod klb_py;
mod ndpis_py;
mod ics_py;
mod raster_py;
mod metamorph_py;
mod micromanager_py;
mod bdv_py;
mod owners_py;
mod reader_py;
mod api_errors;
mod api_values;
mod api_spatial;
mod api_plate;
mod api_index;
mod api_file;
mod jpeg_restarts_py;
mod model_py;

// the engine and the modules around it live in the reader crate (Workplan MR38);
// `crate::engine` and the others stay valid paths for the bindings
use micro_reader::{engine, files, hdf5_filters, leica_frames, picture};
use micro_reader_codecs::decode::{self, JpegColour};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyBufferError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// How one layout's segments decode (see `engine::Codec`).
#[pyclass(frozen, from_py_object, module = "micro_reader_core")]
#[derive(Clone)]
struct Codec(engine::Codec);

#[pymethods]
impl Codec {
    #[new]
    #[pyo3(signature = (kind, itemsize, samples, *, predictor=1, big_endian=false,
                        colour="auto", jpeg_header=false, eer=(7, 2, 2), gap=32768,
                        bgr=false, hdf5=Vec::new(), hdf5_mask=0, bits=0, reverse_bits=false, scaled=None,
                        row_bytes=0, area=0, stream=0))]
    #[allow(clippy::too_many_arguments)]
    fn new(kind: &str, itemsize: usize, samples: usize, predictor: u8, big_endian: bool,
           colour: &str, jpeg_header: bool, eer: (u32, u32, u32), gap: usize, bgr: bool,
           hdf5: Vec<(u16, Vec<u32>)>, hdf5_mask: u32, bits: u32, reverse_bits: bool,
           scaled: Option<(usize, bool, bool, f64)>, row_bytes: usize, area: usize, stream: usize)
        -> PyResult<Self> {
        let kind = engine::Kind::parse(kind)
            .ok_or_else(|| PyValueError::new_err(format!("unknown codec {kind:?}")))?;
        let colour = JpegColour::parse(colour)
            .ok_or_else(|| PyValueError::new_err(format!("unknown JPEG colour {colour:?}")))?;
        let c = engine::Codec { kind, itemsize, samples, predictor, big_endian, colour,
                                jpeg_header, eer, gap, bgr, hdf5, hdf5_mask, bits, reverse_bits,
                                scaled: scaled.map(|(stored, signed, square, scale)| engine::Scaled { stored, signed, square, scale }),
                                row_bytes, area, stream };
        c.check().map_err(PyValueError::new_err)?;
        Ok(Self(c))
    }

    fn __repr__(&self) -> String {
        format!("Codec({:?}, itemsize={}, samples={}, predictor={})", self.0.kind,
                self.0.itemsize, self.0.samples, self.0.predictor)
    }
}

/// The read engine: open files, a decoded-segment cache, thread pools.
#[pyclass(frozen, module = "micro_reader_core")]
pub(crate) struct Engine(pub(crate) std::sync::Arc<engine::Engine>);

#[pymethods]
impl Engine {
    /// `cache_limit`: bytes all cached segments may hold; `item_limit`: larger
    /// segments are not kept.
    #[new]
    #[pyo3(signature = (cache_limit=256 << 20, item_limit=16 << 20))]
    fn new(cache_limit: usize, item_limit: usize) -> Self {
        Self(std::sync::Arc::new(engine::Engine::new(cache_limit, item_limit)))
    }

    /// Open `path` for reading; returns its file number for read plans.
    fn open(&self, py: Python<'_>, path: &str) -> PyResult<u64> {
        py.detach(|| self.0.files.open(path))
            .map_err(|e| PyOSError::new_err(format!("{}: {e}", files::quoted(path))))
    }

    /// Close file `file` and forget its cached segments; False if it was not open.
    fn close(&self, file: u64) -> bool {
        self.0.cache.lock().unwrap().forget(file);
        self.0.files.close(file)
    }

    /// Run a read plan: `pieces`, a C-contiguous int64 buffer of rows of `NCOL`
    /// (`PIECE_COLUMNS` names them); `codecs` and `tables` (bytes), what its rows
    /// point to; `out`, the writable buffer every destination address lies in.
    /// Returns the number of samples read or decoded.  `counts`, a writable int64
    /// buffer of one item per piece, receives that number per piece (a segment
    /// several pieces need counts once, on the first of them; the others get 0).
    #[pyo3(signature = (pieces, codecs, tables, out, threads=1, counts=None))]
    #[allow(clippy::too_many_arguments)]
    fn read(&self, py: Python<'_>, pieces: &Bound<'_, PyAny>, codecs: Vec<Codec>,
            tables: Vec<Bound<'_, PyBytes>>, out: &Bound<'_, PyAny>, threads: usize,
            counts: Option<&Bound<'_, PyAny>>)
        -> PyResult<usize> {
        let rows: PyBuffer<i64> = PyBuffer::get(pieces)?;
        if !rows.is_c_contiguous() {
            return Err(PyBufferError::new_err("the plan must be C-contiguous"));
        }
        let rows = rows.to_vec(py)?;
        let npieces = rows.len() / engine::NCOL;
        let counts: Option<PyBuffer<i64>> = match counts {
            None => None,
            Some(c) => {
                let buf: PyBuffer<i64> = PyBuffer::get(c)?;
                if buf.readonly() || !buf.is_c_contiguous() || buf.item_count() != npieces {
                    return Err(PyBufferError::new_err(format!(
                        "counts must be a writable, contiguous int64 buffer of {npieces} items")));
                }
                Some(buf)
            }
        };
        let dst: PyBuffer<u8> = PyBuffer::get(out).or_else(|_| {
            // any numpy dtype: its bytes
            let view = out.call_method1("view", ("u1",))?;
            PyBuffer::get(&view)
        })?;
        if dst.readonly() {
            return Err(PyBufferError::new_err("the output buffer is read-only"));
        }
        let region = (dst.buf_ptr() as usize, dst.len_bytes());
        let tables = tables.iter().map(|t| t.as_bytes().to_vec()).collect();
        let plan = engine::Plan::new(&rows, codecs.into_iter().map(|c| c.0).collect(), tables,
                                     region).map_err(PyValueError::new_err)?;
        // `dst` stays alive (and the buffer exported) until the read has ended
        let result = py.detach(|| self.0.read_jobs(&plan, threads.max(1)));
        drop(dst);
        let jobs = result.map_err(PyValueError::new_err)?;
        if let Some(buf) = counts {
            let mut per_piece = vec![0i64; npieces];
            for &(piece, n) in &jobs {
                per_piece[piece] += n as i64;
            }
            buf.copy_from_slice(py, &per_piece)?;
        }
        Ok(jobs.iter().map(|&(_, n)| n).sum())
    }

    /// Bytes the decoded-segment cache holds now.
    fn cached_bytes(&self) -> usize {
        self.0.cache.lock().unwrap().bytes()
    }

    /// Set what the cache may hold (bytes); older segments go at once.
    fn set_cache_limit(&self, limit: usize) {
        let mut cache = self.0.cache.lock().unwrap();
        cache.limit = limit;
        let room = cache.room();
        cache.shrink(room);
    }

    /// What micro-reader's Python caches hold now (bytes): the cache limit covers
    /// both, so the engine keeps at most the limit less this.
    fn set_held_elsewhere(&self, nbytes: usize) {
        self.0.cache.lock().unwrap().elsewhere = nbytes;
    }

    /// Drop least recently used segments until the cache holds at most `nbytes`;
    /// returns what it holds then.
    fn shrink_cache(&self, nbytes: usize) -> usize {
        let mut cache = self.0.cache.lock().unwrap();
        cache.shrink(nbytes);
        cache.bytes()
    }

    fn clear_cache(&self) {
        self.0.cache.lock().unwrap().clear();
    }

    /// The number of files open.
    fn open_files(&self) -> usize {
        self.0.files.count()
    }
}

/// An HDF5 chunk as stored -> its bytes through the filter pipeline `filters`
/// ((id, parameters) as written; bit i of `mask`: filter i skipped), `nbytes` long
/// (the read engine's decoder, hdf5_filters.rs; for tests against backends/_hdf5.py).
#[pyfunction]
fn hdf5_decode<'py>(py: Python<'py>, filters: Vec<(u16, Vec<u32>)>, data: &[u8], mask: u32,
                    itemsize: usize, nbytes: usize) -> PyResult<Bound<'py, PyBytes>> {
    let out = py.detach(|| hdf5_filters::decode(&filters, data, mask, itemsize, nbytes))
        .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pymodule]
fn micro_reader_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // the micro-reader-codecs crate compiled in (not the installed Python package)
    m.add("CODECS_VERSION", decode::VERSION)?;
    m.add("ZSTD_VERSION", decode::zstd_version())?;
    m.add("HAS_LIBJPEG_TURBO", decode::HAS_LIBJPEG_TURBO)?;
    m.add("HAS_JXRLIB", decode::HAS_JXRLIB)?;
    let columns: [&str; engine::NCOL] = [
        "file", "offset", "count", "codec", "table", "seg_rows", "seg_cols", "y0", "y1", "x0",
        "x1", "c0", "c1", "dst", "dst_row", "dst_col", "dst_sample"];
    m.add("PIECE_COLUMNS", columns.to_vec())?;
    m.add_class::<Codec>()?;
    m.add_class::<Engine>()?;
    m.add_function(wrap_pyfunction!(hdf5_decode, m)?)?;
    dicom_py::register(m)?;
    model_py::register(m)?;
    czi_py::register(m)?;
    tiff_py::register(m)?;
    nd2_py::register(m)?;
    lif_py::register(m)?;
    hdf5_py::register(m)?;
    oir_py::register(m)?;
    mrxs_py::register(m)?;
    cellh5_py::register(m)?;
    vms_py::register(m)?;
    trestle_py::register(m)?;
    ptu_py::register(m)?;
    nrrd_py::register(m)?;
    gatan_py::register(m)?;
    nifti_py::register(m)?;
    ecat_py::register(m)?;
    amira_py::register(m)?;
    obf_py::register(m)?;
    sdt_py::register(m)?;
    dcimg_py::register(m)?;
    oif_py::register(m)?;
    plates_py::register(m)?;
    companion_py::register(m)?;
    mrc_py::register(m)?;
    klb_py::register(m)?;
    ndpis_py::register(m)?;
    ics_py::register(m)?;
    raster_py::register(m)?;
    metamorph_py::register(m)?;
    micromanager_py::register(m)?;
    bdv_py::register(m)?;
    owners_py::register(m)?;
    jpeg_restarts_py::register(m)?;
    reader_py::register(m)?;
    api_errors::register(m)?;
    api_values::register(m)?;
    api_spatial::register(m)?;
    api_plate::register(m)?;
    api_index::register(m)?;
    api_file::register(m)?;
    Ok(())
}
