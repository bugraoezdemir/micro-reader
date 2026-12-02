//! Plain raster images (crate micro-reader-formats, module raster) for Python (Workplan
//! RP6, decision MR-17): `raster_info`, the picture's header made in Rust; the pixels are
//! decoded by micro-reader-codecs (`bmp_decode`: BMP's, in Rust too).

use micro_reader_formats::raster;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::errors::to_py_err;

/// The header of the JPEG / PNG / BMP file at `path`: {"kind", "height", "width",
/// "samples", "dtype", "bits", "palette" ((bytes, columns) or None), "lut" (bytes or
/// None), "extra" {the decode facts, as the Python reader's Info.extra}}.
#[pyfunction]
fn raster_info<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = std::path::PathBuf::from(path);
    let i = py.detach(|| raster::open(&p)).map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("kind", i.kind)?;
    d.set_item("height", i.height)?;
    d.set_item("width", i.width)?;
    d.set_item("samples", i.samples)?;
    d.set_item("dtype", i.dtype)?;
    d.set_item("bits", i.bits)?;
    match &i.palette {
        Some((b, n)) => d.set_item("palette", (PyBytes::new(py, b), *n))?,
        None => d.set_item("palette", py.None())?,
    }
    match &i.lut {
        Some(b) => d.set_item("lut", PyBytes::new(py, b))?,
        None => d.set_item("lut", py.None())?,
    }
    let e = PyDict::new(py);
    if let Some(v) = i.png_colour {
        e.set_item("colour", v)?;
    }
    if let Some(v) = i.png_interlace {
        e.set_item("interlace", v)?;
    }
    if let Some(v) = i.bmp_offset {
        e.set_item("offset", v)?;
    }
    if let Some(v) = i.bmp_compression {
        e.set_item("compression", v)?;
    }
    if let Some(v) = i.bmp_top_down {
        e.set_item("top_down", v)?;
    }
    if let Some(v) = &i.bmp_masks {
        e.set_item("masks", v.clone())?;
    }
    if let Some(v) = i.outer_offset {
        e.set_item("outer_offset", v)?;
    }
    if let Some(l) = &i.layout {
        e.set_item("rust_only", true)?;
        match l {
            raster::Layout::Pnm { magic, maxval, .. } => {
                e.set_item("pnm", format!("P{magic}"))?;
                e.set_item("maxval", *maxval)?;
            }
            raster::Layout::Gif { frames, samples, .. } => {
                e.set_item("frames", frames.len())?;
                e.set_item("palettes", match samples { 1 => "one", 0 => "applied (greys)", _ => "applied (R G B)" })?;
            }
            _ => {}
        }
    }
    d.set_item("frames", i.frames())?;
    d.set_item("extra", e)?;
    Ok(d)
}

/// The raster kind of the file at `path` starting with `head` ("jpeg", "png", "bmp",
/// "gif", "pnm", "pcx", "tga"), or None.
#[pyfunction]
fn raster_kind(head: &[u8], path: &str) -> Option<&'static str> {
    raster::kind_at(head, std::path::Path::new(path))
}

/// The pixels of a kind read in Rust only (PNM, TGA, PCX, GIF; `data`: the whole file,
/// `kind` as `raster_info` said) into `out`: (frames, height, width[, samples]), top row
/// first, 16-bit samples native; a colour palette's indices, a grey palette's greys
/// (`raster_info`'s "lut", applied here). ValueError: the data is damaged or ends early.
#[pyfunction]
fn raster_pixels(py: Python<'_>, data: &[u8], kind: &str, out: &Bound<'_, PyAny>) -> PyResult<()> {
    use micro_reader_codecs::raster as dec;
    let buf: pyo3::buffer::PyBuffer<u8> = pyo3::buffer::PyBuffer::get(out)?;
    if buf.readonly() || !buf.is_c_contiguous() {
        return Err(pyo3::exceptions::PyValueError::new_err("raster_pixels: out must be a writable, C-contiguous buffer"));
    }
    let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
    let kind = kind.to_string();
    py.detach(|| -> PyResult<()> {
        let i = raster::info_of_kind(data, Some(&kind)).map_err(crate::errors::to_py_err)?;
        let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
        let (w, h, s) = (i.width as usize, i.height as usize, i.samples as usize);
        // a grey palette (256 entries), applied here: the pixels are its greys
        let lut = i.lut.clone().filter(|l| l.len() == 256 && i.dtype == "u1");
        let r = match i.layout {
            Some(raster::Layout::Pnm { magic, offset, .. }) =>
                dec::pnm(data.get(offset as usize..).unwrap_or(&[]), magic, w, h, s, i.dtype == "<u2", out),
            Some(raster::Layout::Tga { offset, rle, depth, top_down, right_to_left }) =>
                dec::tga(data, offset as usize, w, h, depth, s, rle, top_down, right_to_left, out),
            Some(raster::Layout::Pcx { planes, bits, bytes_per_line }) =>
                dec::pcx(data, w, h, planes as usize, bits as usize, bytes_per_line as usize, out),
            Some(raster::Layout::Gif { frames, background, samples, tables }) => {
                let frames: Vec<dec::GifFrame> = frames.iter().map(|f| dec::GifFrame {
                    left: f.left as usize, top: f.top as usize, width: f.width as usize, height: f.height as usize,
                    interlaced: f.interlaced, min_code: f.min_code, data: f.data as usize, disposal: f.disposal,
                    transparent: f.transparent,
                }).collect();
                dec::gif(data, w, h, background, &frames, samples, &tables, out)
            }
            None => Err(format!("raster_pixels: {kind} is not read in Rust only")),
        };
        r.map_err(pyo3::exceptions::PyValueError::new_err)?;
        if let Some(lut) = lut {
            for v in out.iter_mut() {
                *v = lut[*v as usize];
            }
        }
        Ok(())
    })
}

/// A BMP's pixels (`data`: the whole file) into `out`, (height, width[, samples]) bytes,
/// top row first (micro-reader-codecs' `decode::bmp`). ValueError: the data ends early.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn bmp_decode(py: Python<'_>, data: &[u8], offset: usize, width: usize, height: usize, bpp: u32, compression: u32,
              top_down: bool, masks: Vec<u32>, out: &Bound<'_, PyAny>) -> PyResult<()> {
    let buf: pyo3::buffer::PyBuffer<u8> = pyo3::buffer::PyBuffer::get(out)?;
    if buf.readonly() || !buf.is_c_contiguous() {
        return Err(pyo3::exceptions::PyValueError::new_err("bmp_decode: out must be a writable, C-contiguous buffer"));
    }
    let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
    let p = micro_reader_codecs::decode::BmpParams { offset, width, height, bpp, compression, top_down, masks };
    py.detach(|| {
        let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
        micro_reader_codecs::decode::bmp(data, &p, out)
    }).map_err(pyo3::exceptions::PyValueError::new_err)
}

/// The whole picture of a JPEG, PNG, BMP, PNM, TGA, PCX or GIF file (`data`: its bytes;
/// `kind` as the header said, "bmp" for a JPEG / PNG inside a BMP) into `out`, as `raster.decode` gives it ((frames,) height, width (, samples), native;
/// grey palettes applied, colour palettes as indices): micro-reader-core's `picture`
/// (Workplan MR56). ValueError ("malformed: ..." / "unsupported: ...") for a damaged or
/// unsupported picture.
#[pyfunction]
fn raster_decode(py: Python<'_>, data: &[u8], kind: &str, out: &Bound<'_, PyAny>) -> PyResult<()> {
    let buf: pyo3::buffer::PyBuffer<u8> = pyo3::buffer::PyBuffer::get(out)?;
    if buf.readonly() || !buf.is_c_contiguous() {
        return Err(pyo3::exceptions::PyValueError::new_err("raster_decode: out must be a writable, C-contiguous buffer"));
    }
    let (addr, len) = (buf.buf_ptr() as usize, buf.len_bytes());
    py.detach(|| -> PyResult<()> {
        let info = raster::info_of_kind(data, Some(kind)).map_err(crate::errors::to_py_err)?;
        let need = crate::picture::nbytes(&info);
        if need != len {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "raster_decode: the picture has {need} bytes, out {len}")));
        }
        // SAFETY: `out` is a writable buffer of `len` bytes the caller holds for the call;
        // decoded straight into it (no buffer of our own, no copy)
        let out = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) };
        crate::picture::decode_into(data, &info, out)
            .map_err(|m| crate::errors::to_py_err(micro_reader_formats::error::Error::new(
                micro_reader_formats::error::ErrorKind::Malformed, m)))
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(raster_decode, m)?)?;
    m.add_function(wrap_pyfunction!(raster_info, m)?)?;
    m.add_function(wrap_pyfunction!(bmp_decode, m)?)?;
    m.add_function(wrap_pyfunction!(raster_kind, m)?)?;
    m.add_function(wrap_pyfunction!(raster_pixels, m)?)?;
    Ok(())
}
