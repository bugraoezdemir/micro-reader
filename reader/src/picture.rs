//! Whole pictures decoded in Rust: JPEG, PNG and BMP as micro-reader's raster backend
//! decodes them (backends/raster.py `decode`), and the kinds read in Rust only (PNM, TGA,
//! PCX, GIF). Used for Leica XLIF frame files (Workplan MR56) and by the raster backend.
//!
//! Pixels come out native: (frames,) height, width (, samples), top row first; a grey
//! palette (`Info::lut`) applied; a colour palette's pixels are its indices
//! (`apply_palette` gives the colours).

use micro_reader_codecs::decode::{self, BmpParams, JpegColour};
use micro_reader_formats::raster::{self, Info};

/// The bytes of a picture's pixels (`Info`: what its header says).
pub fn nbytes(i: &Info) -> usize {
    let item = if i.dtype == "<u2" { 2 } else { 1 };
    (i.frames() * i.height * i.width * i.samples) as usize * item
}

/// The pixels of a kind read in Rust only (`raster_pixels`): PNM, TGA, PCX, GIF.
pub fn rust_only(data: &[u8], i: &Info, out: &mut [u8]) -> Result<(), String> {
    use micro_reader_codecs::raster as dec;
    let (w, h, s) = (i.width as usize, i.height as usize, i.samples as usize);
    let lut = i.lut.clone().filter(|l| l.len() == 256 && i.dtype == "u1");
    match &i.layout {
        Some(raster::Layout::Pnm { magic, offset, .. }) =>
            dec::pnm(data.get(*offset as usize..).unwrap_or(&[]), *magic, w, h, s, i.dtype == "<u2", out),
        Some(raster::Layout::Tga { offset, rle, depth, top_down, right_to_left }) =>
            dec::tga(data, *offset as usize, w, h, *depth, s, *rle, *top_down, *right_to_left, out),
        Some(raster::Layout::Pcx { planes, bits, bytes_per_line }) =>
            dec::pcx(data, w, h, *planes as usize, *bits as usize, *bytes_per_line as usize, out),
        Some(raster::Layout::Gif { frames, background, samples, tables }) => {
            let frames: Vec<dec::GifFrame> = frames.iter().map(|f| dec::GifFrame {
                left: f.left as usize, top: f.top as usize, width: f.width as usize, height: f.height as usize,
                interlaced: f.interlaced, min_code: f.min_code, data: f.data as usize, disposal: f.disposal,
                transparent: f.transparent,
            }).collect();
            dec::gif(data, w, h, *background, &frames, *samples, tables, out)
        }
        None => Err(format!("raster_pixels: {} is not read in Rust only", i.kind)),
    }?;
    if let Some(lut) = lut {
        for v in out.iter_mut() {
            *v = lut[*v as usize];
        }
    }
    Ok(())
}

/// `raster.decode`: the whole picture of `data` (the file's bytes). Errors are the
/// Python reader's texts.
pub fn decode(data: &[u8], i: &Info) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; nbytes(i)];
    decode_into(data, i, &mut out)?;
    Ok(out)
}

/// Where the last occurrence of the two bytes `pat` in `data` starts.
fn rfind2(data: &[u8], pat: [u8; 2]) -> Option<usize> {
    (1..data.len()).rev().find(|&k| data[k] == pat[1] && data[k - 1] == pat[0]).map(|k| k - 1)
}

/// Whether the two bytes `pat` occur in `data`.
fn has2(data: &[u8], pat: [u8; 2]) -> bool {
    data.windows(2).any(|x| x == pat)
}

/// A JPEG cut short: no end-of-image marker (FF D9) after its last start of scan (FF DA).
/// The last FF D9 sits near the end, so only the bytes after it are searched for a later
/// FF DA (searching the whole file back for the last FF DA cost milliseconds per picture).
fn jpeg_truncated(data: &[u8]) -> bool {
    match rfind2(data, [0xff, 0xd9]) {
        Some(eoi) => has2(&data[eoi + 2..], [0xff, 0xda]),
        None => has2(data, [0xff, 0xda]),
    }
}

/// `decode` into `out` (`nbytes(i)` bytes, the caller's buffer): no buffer of its own and
/// no copy (the raster backend's numpy array is written in place).
pub fn decode_into(data: &[u8], i: &Info, out: &mut [u8]) -> Result<(), String> {
    if out.len() != nbytes(i) {
        return Err(format!("the picture has {} bytes, out {}", nbytes(i), out.len()));
    }
    let data = match i.outer_offset {
        Some(off) => data.get(off as usize..).unwrap_or(&[]),
        None => data,
    };
    if i.kind != "jpeg" {
        out.fill(0);                       // pixels a BMP RLE stream skips stay 0, as before
    }
    if i.layout.is_some() {
        return rust_only(data, i, out);
    }
    let (h, w, s) = (i.height as usize, i.width as usize, i.samples as usize);
    let shape_err = |got: (usize, usize, usize)| -> Result<(), String> {
        if got != (w, h, s) {
            let want = if s > 1 { format!("({h}, {w}, {s})") } else { format!("({h}, {w})") };
            let had = if got.2 > 1 { format!("({}, {}, {})", got.1, got.0, got.2) } else { format!("({}, {})", got.1, got.0) };
            return Err(format!("{} decodes to {had}, its header says {want}", i.kind.to_uppercase()));
        }
        Ok(())
    };
    match i.kind {
        "jpeg" => {
            if jpeg_truncated(data) {
                return Err("the JPEG ends inside its image data, with no end-of-image marker: it is truncated \
                            (a copy or download that stopped early?)".into());
            }
            let (gw, gh, gn, _) = decode::jpeg(data, out, JpegColour::Auto)?;
            shape_err((gw, gh, gn))?;
        }
        "png" => {
            let bits = i.bits as usize;
            if bits >= 8 && i.png_colour != Some(3) {
                decode::png(data, out).map_err(|e| format!("corrupt PNG data: {e}"))?;
            } else {
                // palette indices and depths below 8 bits: packed rows, unpacked here
                let row = (w * s * bits).div_ceil(8);
                let mut packed = vec![0u8; h * row];
                decode::png(data, &mut packed).map_err(|e| format!("corrupt PNG data: {e}"))?;
                if bits == 8 {
                    out.copy_from_slice(&packed);
                } else {
                    decode::unpack_bits(&packed, out, bits as u32, w * s, 1)?;
                }
            }
        }
        "bmp" => {
            let p = BmpParams {
                offset: i.bmp_offset.unwrap_or(0) as usize, width: w, height: h, bpp: i.bits as u32,
                compression: i.bmp_compression.unwrap_or(0), top_down: i.bmp_top_down.unwrap_or(false),
                masks: i.bmp_masks.clone().unwrap_or_default(),
            };
            decode::bmp(data, &p, out)?;
        }
        other => return Err(format!("{other} pictures are not decoded here")),
    }
    if let Some(lut) = &i.lut {
        for v in out.iter_mut() {
            *v = lut[*v as usize];
        }
    }
    Ok(())
}

/// `apply_palette`: indices -> their colours (rows of `cols` bytes; indices past the
/// palette: black).
pub fn apply_palette(indices: &[u8], palette: &[u8], cols: usize) -> Vec<u8> {
    let mut full = vec![0u8; 256 * cols];
    let n = (palette.len() / cols).min(256);
    full[..n * cols].copy_from_slice(&palette[..n * cols]);
    let mut out = Vec::with_capacity(indices.len() * cols);
    for &v in indices {
        out.extend_from_slice(&full[v as usize * cols..(v as usize + 1) * cols]);
    }
    out
}
