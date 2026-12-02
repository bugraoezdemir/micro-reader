//! The raster kinds new to micro-reader, read in Rust only: PNM (PBM / PGM / PPM, `P1` to
//! `P6`), Truevision TGA, ZSoft PCX and GIF (every frame). The headers say the size, the
//! samples, the type and the palette, and where and how the pixels are stored (`Layout`);
//! micro-reader-codecs decodes them.
//!
//! - **PNM:** the stored values: `maxval` is a fact, not applied; 16-bit samples (maxval
//!   above 255) are big endian in the file. PBM bits are as stored: 1 is black.
//! - **TGA:** colour-mapped, true-colour and grey, uncompressed or run-length encoded, in
//!   any of the four orientations. 15 / 16-bit colours are 5-5-5 (scaled to 8 bits, as
//!   BMP's narrow fields); 32-bit colours have alpha.
//! - **PCX:** 1 bit (1 or 4 planes: 2 or 16 colours), 2, 4 and 8 bits (1 plane) and 24 bit
//!   (8 bits, 3 planes). The 16-colour palette of the header, or the 256-colour one at the
//!   end of the file.
//! - **GIF:** every frame drawn on the logical screen in turn (its position, transparency
//!   and disposal method), the frames along t. One palette for every frame: the indices
//!   (a grey palette applied, as for the other kinds). Frames with palettes of their own:
//!   each frame's palette applied, greys when every palette is grey, else R G B (the
//!   same index means different colours in different frames).

use super::{corrupt, set_palette, u16le, unsupported, Info};
use crate::error::Result;

/// Where and how a new raster kind stores its pixels.
#[derive(Debug, Clone, PartialEq)]
pub enum Layout {
    /// `magic`: 1 to 6 (`P1` ... `P6`); the pixels start at `offset`
    Pnm { magic: u8, maxval: u32, offset: u64 },
    Tga { offset: u64, rle: bool, depth: u8, top_down: bool, right_to_left: bool },
    Pcx { planes: u8, bits: u8, bytes_per_line: u16 },
    /// `samples`: 1 the indices (one palette for every frame), else each frame's palette
    /// applied: 0 greys (every palette grey), 3 R G B; `tables`: each frame's palette
    /// (its own, else the global one; empty: none) when applied
    Gif { frames: Vec<GifFrame>, background: u8, samples: u8, tables: Vec<Vec<[u8; 3]>> },
}

/// One GIF image (a frame) on the logical screen.
#[derive(Debug, Clone, PartialEq)]
pub struct GifFrame {
    pub left: u16,
    pub top: u16,
    pub width: u16,
    pub height: u16,
    pub interlaced: bool,
    /// LZW's minimum code size
    pub min_code: u8,
    /// the first data sub-block's length byte
    pub data: u64,
    /// 0 / 1 keep, 2 restore the background, 3 restore what was there before
    pub disposal: u8,
    pub transparent: Option<u8>,
}

pub const GIF_MAGICS: [&[u8]; 2] = [b"GIF87a", b"GIF89a"];
/// TGA 2.0's footer signature (the last 18 bytes of the file)
pub const TGA_FOOTER: &[u8] = b"TRUEVISION-XFILE.\0";
/// File extensions TGA 1.0 files (no signature) are known by
pub const TGA_EXTENSIONS: [&str; 4] = ["tga", "icb", "vda", "vst"];

fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// A PNM header: `P1` .. `P6`, then whitespace (and `#` comments to the end of the line).
pub fn is_pnm(head: &[u8]) -> bool {
    head.len() >= 3 && head[0] == b'P' && (b'1'..=b'6').contains(&head[1]) && (is_space(head[2]) || head[2] == b'#')
}

/// A PCX header: manufacturer 10, a known version, RLE, a known depth and plane count,
/// and a sane window and line length.
pub fn is_pcx(head: &[u8]) -> bool {
    if head.len() < 128 || head[0] != 0x0A || !matches!(head[1], 0 | 2 | 3 | 4 | 5) || head[2] != 1 {
        return false;
    }
    let (bits, planes) = (head[3], head[65]);
    if !matches!(bits, 1 | 2 | 4 | 8) || !matches!(planes, 1 | 3 | 4) {
        return false;
    }
    let v = |at: usize| u16::from_le_bytes([head[at], head[at + 1]]) as u64;
    let (x0, y0, x1, y1, bpl) = (v(4), v(6), v(8), v(10), v(66));
    x1 >= x0 && y1 >= y0 && bpl > 0 && bpl * 8 >= (x1 - x0 + 1) * bits as u64
}

pub fn is_gif(head: &[u8]) -> bool {
    GIF_MAGICS.iter().any(|m| head.starts_with(m))
}

/// A TGA header that makes sense (TGA has no magic number; the caller asks for its
/// footer signature or its file extension too).
pub fn is_tga_header(head: &[u8]) -> bool {
    if head.len() < 18 {
        return false;
    }
    let (cmap, kind, depth, desc) = (head[1], head[2], head[16], head[17]);
    let cmap_len = u16::from_le_bytes([head[5], head[6]]);
    let (w, h) = (u16::from_le_bytes([head[12], head[13]]), u16::from_le_bytes([head[14], head[15]]));
    if cmap > 1 || !matches!(kind, 1 | 2 | 3 | 9 | 10 | 11) || desc & 0xC0 != 0 || w == 0 || h == 0 {
        return false;
    }
    match kind {
        1 | 9 => cmap == 1 && cmap_len > 0 && matches!(head[7], 15 | 16 | 24 | 32) && matches!(depth, 8 | 16),
        2 | 10 => matches!(depth, 15 | 16 | 24 | 32),
        _ => matches!(depth, 8 | 16) && (cmap == 1 || head[3..8].iter().all(|&b| b == 0)),
    }
}

/// The header tokens of a PNM (numbers, comments skipped): their values and where the
/// last one ends.
fn pnm_tokens(data: &[u8], n: usize) -> Result<(Vec<u64>, usize)> {
    let mut out = Vec::new();
    let mut pos = 2;
    while out.len() < n {
        while pos < data.len() && (is_space(data[pos]) || data[pos] == b'#') {
            if data[pos] == b'#' {
                while pos < data.len() && data[pos] != b'\n' && data[pos] != b'\r' {
                    pos += 1;
                }
            } else {
                pos += 1;
            }
        }
        let start = pos;
        while pos < data.len() && data[pos].is_ascii_digit() {
            pos += 1;
        }
        if start == pos {
            return Err(corrupt("PNM header ends early or holds something other than a number"));
        }
        let v = std::str::from_utf8(&data[start..pos]).unwrap().parse::<u64>()
            .map_err(|_| corrupt("PNM header number too large"))?;
        out.push(v);
    }
    Ok((out, pos))
}

pub fn pnm_info(data: &[u8]) -> Result<Info> {
    let magic = data[1] - b'0';
    let bilevel = matches!(magic, 1 | 4);
    let (v, end) = pnm_tokens(data, if bilevel { 2 } else { 3 })?;
    let (width, height) = (v[0], v[1]);
    let maxval = if bilevel { 1 } else { v[2] };
    if width == 0 || height == 0 {
        return Err(corrupt(format!("PNM of {width} x {height} pixels")));
    }
    if maxval == 0 || maxval > 65535 {
        return Err(corrupt(format!("PNM maxval {maxval} (1 to 65535)")));
    }
    // the binary pixels start after one whitespace character
    if end >= data.len() || !is_space(data[end]) {
        return Err(corrupt("PNM header not followed by whitespace"));
    }
    let samples = if matches!(magic, 3 | 6) { 3 } else { 1 };
    let wide = maxval > 255;
    Ok(Info {
        kind: "pnm", height, width, samples,
        dtype: if wide { "<u2" } else { "u1" },
        bits: if bilevel { 1 } else if wide { 16 } else { 8 },
        layout: Some(Layout::Pnm { magic, maxval: maxval as u32, offset: end as u64 + 1 }),
        ..Default::default()
    })
}

/// A TGA colour map entry of `bits` (15 / 16: 5-5-5, 24: B G R, 32: B G R A) as R G B (A).
fn tga_colour(e: &[u8], bits: u8) -> [u8; 4] {
    let scale = |c: u16| ((c as u32 * 255 + 15) / 31) as u8;
    match bits {
        15 | 16 => {
            let v = u16::from_le_bytes([e[0], e[1]]);
            [scale((v >> 10) & 31), scale((v >> 5) & 31), scale(v & 31), 255]
        }
        24 => [e[2], e[1], e[0], 255],
        _ => [e[2], e[1], e[0], e[3]],
    }
}

pub fn tga_info(data: &[u8]) -> Result<Info> {
    if !is_tga_header(data) {
        return Err(corrupt("not a TGA header"));
    }
    let (id_len, kind, depth, desc) = (data[0] as u64, data[2], data[16], data[17]);
    let (cmap_first, cmap_len, cmap_bits) = (u16le(data, 3)? as usize, u16le(data, 5)? as usize, data[7]);
    let (width, height) = (u16le(data, 12)? as u64, u16le(data, 14)? as u64);
    let cmap_bytes = if data[1] == 1 { cmap_len * (cmap_bits as usize).div_ceil(8) } else { 0 };
    let offset = 18 + id_len + cmap_bytes as u64;
    let mut info = Info {
        kind: "tga", height, width, samples: 1, dtype: "u1", bits: 8,
        layout: Some(Layout::Tga { offset, rle: kind >= 9, depth, top_down: desc & 0x20 != 0, right_to_left: desc & 0x10 != 0 }),
        ..Default::default()
    };
    match kind {
        1 | 9 => {
            if depth != 8 {
                return Err(unsupported(format!("TGA colour-mapped with {depth}-bit indices")));
            }
            let at = 18 + id_len as usize;
            let size = (cmap_bits as usize).div_ceil(8);
            let table = data.get(at..at + cmap_bytes).ok_or_else(|| corrupt("TGA colour map ends early"))?;
            // indices count from 0; the map's first entry is index `cmap_first`
            let mut rgb = vec![[0u8; 3]; (cmap_first + cmap_len).min(256)];
            let mut alpha = vec![255u8; rgb.len()];
            for k in 0..cmap_len {
                if cmap_first + k >= 256 {
                    break;
                }
                let c = tga_colour(&table[k * size..(k + 1) * size], cmap_bits);
                rgb[cmap_first + k] = [c[0], c[1], c[2]];
                alpha[cmap_first + k] = c[3];
            }
            let has_alpha = cmap_bits == 32;
            set_palette(&mut info, &rgb, has_alpha.then_some(&alpha[..]));
        }
        2 | 10 => {
            info.samples = if depth == 32 { 4 } else { 3 };
        }
        _ => {
            info.samples = if depth == 16 { 2 } else { 1 };     // grey, or grey and alpha
        }
    }
    Ok(info)
}

pub fn pcx_info(data: &[u8]) -> Result<Info> {
    if !is_pcx(data) {
        return Err(corrupt("not a PCX header"));
    }
    let (bits, planes) = (data[3], data[65]);
    let width = (u16le(data, 8)? - u16le(data, 4)?) as u64 + 1;
    let height = (u16le(data, 10)? - u16le(data, 6)?) as u64 + 1;
    let bytes_per_line = u16le(data, 66)?;
    let mut info = Info {
        kind: "pcx", height, width, samples: 1, dtype: "u1", bits: 8,
        layout: Some(Layout::Pcx { planes, bits, bytes_per_line }),
        ..Default::default()
    };
    match (bits, planes) {
        (8, 3) => info.samples = 3,
        (8, 1) => {
            // the 256-colour palette at the end (0x0C, then 768 bytes); without one the
            // indices are greys (as Pillow and Bio-Formats read them)
            let n = data.len();
            if data[1] == 5 && n >= 128 + 769 && data[n - 769] == 0x0C {
                let rgb: Vec<[u8; 3]> = data[n - 768..].as_chunks::<3>().0.to_vec();
                set_palette(&mut info, &rgb, None);
            }
        }
        (1, 1) => info.bits = 1,                                // bilevel: as stored
        (1, 4) | (2, 1) | (4, 1) => {
            let n = 1usize << (bits as usize * planes as usize);
            let rgb: Vec<[u8; 3]> = data[16..16 + 3 * n].as_chunks::<3>().0.to_vec();
            set_palette(&mut info, &rgb, None);
        }
        _ => return Err(unsupported(format!("PCX with {planes} planes of {bits} bits"))),
    }
    Ok(info)
}

/// Skips a GIF's data sub-blocks from `pos` (a length byte); where the terminator ends.
fn skip_blocks(data: &[u8], mut pos: usize) -> Result<usize> {
    loop {
        let n = *data.get(pos).ok_or_else(|| corrupt("GIF data ends early"))? as usize;
        pos += 1;
        if n == 0 {
            return Ok(pos);
        }
        pos += n;
    }
}

/// A GIF (the whole file): its logical screen, its global palette, and every frame.
pub fn gif_info(data: &[u8]) -> Result<Info> {
    if data.len() < 13 || !is_gif(data) {
        return Err(corrupt("not a GIF header"));
    }
    let (width, height) = (u16le(data, 6)? as u64, u16le(data, 8)? as u64);
    let packed = data[10];
    let background = data[11];
    let mut pos = 13usize;
    let table = |pos: usize, size_bits: u8| -> Result<Vec<[u8; 3]>> {
        let n = 2usize << (size_bits & 7);
        let t = data.get(pos..pos + 3 * n).ok_or_else(|| corrupt("GIF colour table ends early"))?;
        Ok(t.as_chunks::<3>().0.to_vec())
    };
    let global = if packed & 0x80 != 0 {
        let t = table(pos, packed)?;
        pos += 3 * t.len();
        Some(t)
    } else {
        None
    };
    let mut frames: Vec<GifFrame> = Vec::new();
    let mut tables: Vec<Vec<[u8; 3]>> = Vec::new();
    let (mut disposal, mut transparent) = (0u8, None);
    loop {
        match data.get(pos) {
            Some(0x3B) | None => break,                     // trailer (or a file cut short after a frame)
            Some(0x21) => {
                let label = *data.get(pos + 1).ok_or_else(|| corrupt("GIF extension ends early"))?;
                if label == 0xF9 && data.get(pos + 2) == Some(&4) && pos + 7 < data.len() {
                    let p = data[pos + 3];
                    disposal = (p >> 2) & 7;
                    transparent = (p & 1 != 0).then_some(data[pos + 6]);
                }
                pos = skip_blocks(data, pos + 2)?;
            }
            Some(0x2C) => {
                let d = data.get(pos..pos + 10).ok_or_else(|| corrupt("GIF image descriptor ends early"))?;
                let (left, top, w, h, p) = (u16le(d, 1)?, u16le(d, 3)?, u16le(d, 5)?, u16le(d, 7)?, d[9]);
                pos += 10;
                if p & 0x80 != 0 {
                    let local = table(pos, p)?;
                    pos += 3 * local.len();
                    tables.push(local);
                } else {
                    tables.push(global.clone().unwrap_or_default());
                }
                let min_code = *data.get(pos).ok_or_else(|| corrupt("GIF image data ends early"))?;
                if !(1..=11).contains(&min_code) {
                    return Err(corrupt(format!("GIF LZW minimum code size {min_code}")));
                }
                frames.push(GifFrame { left, top, width: w, height: h, interlaced: p & 0x40 != 0, min_code,
                                       data: pos as u64 + 1, disposal, transparent });
                pos = skip_blocks(data, pos + 1)?;
                (disposal, transparent) = (0, None);
            }
            Some(b) => return Err(corrupt(format!("GIF block {b:#04x} at byte {pos}"))),
        }
    }
    if frames.is_empty() {
        return Err(corrupt("GIF without an image"));
    }
    if width == 0 || height == 0 {
        return Err(corrupt(format!("GIF logical screen of {width} x {height} pixels")));
    }
    // one palette (each frame's the same, or a part of the longest) -> indices
    let longest = tables.iter().max_by_key(|t| t.len()).cloned().unwrap_or_default();
    let shared = tables.iter().all(|t| t.iter().zip(&longest).all(|(a, b)| a == b));
    let grey = tables.iter().flatten().all(|c| c[0] == c[1] && c[1] == c[2]);
    let samples = if shared { 1 } else if grey { 0 } else { 3 };
    let mut info = Info {
        kind: "gif", height, width, samples: if samples == 3 { 3 } else { 1 }, dtype: "u1", bits: 8,
        ..Default::default()
    };
    if shared && !longest.is_empty() {
        set_palette(&mut info, &longest, None);
    }
    if !shared {
        // the screen's background colour is the global palette's
        tables.push(global.unwrap_or_default());
    }
    info.layout = Some(Layout::Gif { frames, background, samples, tables: if shared { Vec::new() } else { tables } });
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pnm_headers() {
        let i = pnm_info(b"P5\n# a comment\n3 2\n65535\n\x00\x01\x00\x02\x00\x03\x00\x04\x00\x05\x00\x06").unwrap();
        assert_eq!((i.width, i.height, i.samples, i.dtype, i.bits), (3, 2, 1, "<u2", 16));
        assert_eq!(i.layout, Some(Layout::Pnm { magic: 5, maxval: 65535, offset: 25 }));
        let i = pnm_info(b"P1 4 1 0101").unwrap();
        assert_eq!((i.width, i.bits), (4, 1));
        assert!(pnm_info(b"P6 2 2 0 ").is_err());
        assert!(is_pnm(b"P6\n") && !is_pnm(b"P7\n") && !is_pnm(b"PK\x03"));
    }

    #[test]
    fn tga_needs_a_sane_header() {
        let mut h = [0u8; 18];
        h[2] = 2;
        h[12] = 4;
        h[14] = 3;
        h[16] = 24;
        h[17] = 0x20;
        assert!(is_tga_header(&h));
        let i = tga_info(&h).unwrap();
        assert_eq!((i.width, i.height, i.samples), (4, 3, 3));
        assert_eq!(i.layout, Some(Layout::Tga { offset: 18, rle: false, depth: 24, top_down: true, right_to_left: false }));
        h[16] = 7;
        assert!(!is_tga_header(&h));
    }
}
