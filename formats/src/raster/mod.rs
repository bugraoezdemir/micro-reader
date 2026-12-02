//! Plain raster images (JPEG, PNG, BMP) in Rust (Workplan RP6; the Python backend `raster`
//! is the reference and its docstring the rules): what a picture's header says, enough
//! to know its shape and decode it -- the size, the samples, the type, the palette (a
//! grey palette becomes a lookup table, a colour palette is kept), and for BMP the pixel
//! offset, compression, row order and bit-field masks; a JPEG or PNG inside a BMP is read
//! as itself. The pixels are decoded elsewhere (micro-reader-codecs).
//!
//! PNM, TGA, PCX and GIF (module `more`) are new to micro-reader and read in Rust only.

use std::path::Path;

pub mod more;
pub use more::{GifFrame, Layout};

use crate::error::{Error, ErrorKind, Result};

pub const PNG_MAGIC: &[u8] = b"\x89PNG\r\n\x1a\n";
pub const JPEG_MAGIC: &[u8] = b"\xff\xd8\xff";
/// BMP header sizes: OS/2 1.x (12) and 2.x (16, 64), Windows 3.x (40) to v5 (124).
pub const BMP_HEADERS: [u32; 8] = [12, 16, 40, 52, 56, 64, 108, 124];
/// Read at open for the header; the whole file if the header needs it.
pub const HEAD_BYTES: u64 = 1 << 20;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

/// A header field outside the bytes read: Python's `struct.error`, in its words (the
/// Python reader quotes it).
fn short(at: usize, n: usize, have: usize) -> Error {
    Error::new(ErrorKind::Truncated, format!(
        "unpack_from requires a buffer of at least {} bytes for unpacking {n} bytes at offset {at} (actual buffer size is {have})",
        at + n))
}

fn bytes_at(d: &[u8], at: usize, n: usize) -> Result<&[u8]> {
    d.get(at..at + n).ok_or_else(|| short(at, n, d.len()))
}

fn u16le(d: &[u8], at: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(bytes_at(d, at, 2)?.try_into().unwrap()))
}

fn u32le(d: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(bytes_at(d, at, 4)?.try_into().unwrap()))
}

fn i32le(d: &[u8], at: usize) -> Result<i32> {
    Ok(i32::from_le_bytes(bytes_at(d, at, 4)?.try_into().unwrap()))
}

fn u16be(d: &[u8], at: usize) -> Result<u16> {
    Ok(u16::from_be_bytes(bytes_at(d, at, 2)?.try_into().unwrap()))
}

fn u32be(d: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_be_bytes(bytes_at(d, at, 4)?.try_into().unwrap()))
}

/// The kind of the file at `path` starting with `head`: `kind_of`, else "tga" for a sane
/// TGA header with TGA 2.0's footer signature or a TGA file extension (TGA has no magic
/// number: the extension is the fallback).
pub fn kind_at(head: &[u8], path: &Path) -> Option<&'static str> {
    if let Some(k) = kind_of(head) {
        return Some(k);
    }
    if !more::is_tga_header(head) {
        return None;
    }
    let ext = path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase());
    if ext.as_deref().is_some_and(|e| more::TGA_EXTENSIONS.contains(&e)) {
        return Some("tga");
    }
    let footer = (|| -> std::io::Result<bool> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(path)?;
        let n = f.metadata()?.len();
        if n < 18 + 26 {
            return Ok(false);
        }
        let mut b = [0u8; 18];
        f.seek(SeekFrom::Start(n - 18))?;
        f.read_exact(&mut b)?;
        Ok(b == more::TGA_FOOTER)
    })();
    footer.unwrap_or(false).then_some("tga")
}

/// `kind_of`: "jpeg", "png", "bmp" by content (and, read in Rust only, "gif", "pnm",
/// "pcx"; "tga" needs the path: `kind_at`).
pub fn kind_of(head: &[u8]) -> Option<&'static str> {
    if more::is_gif(head) {
        return Some("gif");
    }
    if more::is_pnm(head) {
        return Some("pnm");
    }
    if more::is_pcx(head) {
        return Some("pcx");
    }
    if head.starts_with(JPEG_MAGIC) {
        return Some("jpeg");
    }
    if head.starts_with(PNG_MAGIC) {
        return Some("png");
    }
    if head.starts_with(b"BM") && head.len() >= 18 && BMP_HEADERS.contains(&u32le(head, 14).unwrap()) {
        return Some("bmp");
    }
    None
}

/// What a picture's header says (`Info` of the Python reader).
#[derive(Debug, Clone, Default)]
pub struct Info {
    pub kind: &'static str,
    pub height: u64,
    pub width: u64,
    pub samples: u64,
    /// numpy's type string: "u1" or "<u2"
    pub dtype: &'static str,
    pub bits: u64,
    /// a colour palette, rows of 3 (R G B) or 4 (with alpha) bytes: the pixels are indices
    pub palette: Option<(Vec<u8>, usize)>,
    /// a grey palette, applied on decoding: pixel = lut[index] (256 entries)
    pub lut: Option<Vec<u8>>,
    // decode facts (the Python Info's `extra`)
    pub png_colour: Option<u8>,
    pub png_interlace: Option<u8>,
    pub bmp_offset: Option<u64>,
    pub bmp_compression: Option<u32>,
    pub bmp_top_down: Option<bool>,
    pub bmp_masks: Option<Vec<u32>>,
    /// a JPEG / PNG inside a BMP: where it starts
    pub outer_offset: Option<u64>,
    /// the kinds read in Rust only (PNM, TGA, PCX, GIF): where and how the pixels are
    pub layout: Option<Layout>,
}

impl Info {
    /// The pictures: a GIF's frames, else 1.
    pub fn frames(&self) -> u64 {
        match &self.layout {
            Some(Layout::Gif { frames, .. }) => frames.len() as u64,
            _ => 1,
        }
    }
}

/// `_set_palette`: grey palettes are applied (a lookup table), colour palettes kept.
fn set_palette(info: &mut Info, rgb: &[[u8; 3]], alpha: Option<&[u8]>) {
    let opaque = alpha.is_none_or(|a| a.iter().all(|&v| v == 255));
    if opaque && rgb.iter().all(|c| c[0] == c[1] && c[1] == c[2]) {
        let mut lut = vec![0u8; 256];
        for (k, c) in rgb.iter().take(256).enumerate() {
            lut[k] = c[0];
        }
        info.lut = Some(lut);
    } else if opaque {
        info.palette = Some((rgb.iter().flatten().copied().collect(), 3));
    } else {
        let a = alpha.unwrap();
        info.palette = Some((rgb.iter().zip(a).flat_map(|(c, &al)| [c[0], c[1], c[2], al]).collect(), 4));
    }
}

/// `jpeg_header`: (height, width, components, precision) from the first SOF marker.
pub fn jpeg_header(data: &[u8]) -> Result<(u64, u64, u64, u64)> {
    let mut pos = 2usize;
    while pos + 4 <= data.len() {
        if data[pos] != 0xFF {
            pos += 1;
            continue;
        }
        let marker = data[pos + 1];
        if matches!(marker, 0xD8 | 0x01 | 0xFF) || (0xD0..=0xD7).contains(&marker) {
            pos += if marker == 0xFF { 1 } else { 2 };
            continue;
        }
        let length = u16be(data, pos + 2)? as usize;
        if (0xC0..=0xCF).contains(&marker) && !matches!(marker, 0xC4 | 0xC8 | 0xCC) {
            if pos + 10 > data.len() {
                break;
            }
            let bits = data[pos + 4] as u64;
            let height = u16be(data, pos + 5)? as u64;
            let width = u16be(data, pos + 7)? as u64;
            let comps = data[pos + 9] as u64;
            return Ok((height, width, comps, bits));
        }
        pos += 2 + length;
    }
    Err(corrupt("JPEG without a frame header"))
}

fn jpeg_info(data: &[u8]) -> Result<Info> {
    let (height, width, comps, bits) = jpeg_header(data)?;
    if comps == 4 {
        return Err(unsupported("JPEG with 4 components (CMYK / YCCK)"));
    }
    if comps != 1 && comps != 3 {
        return Err(unsupported(format!("JPEG with {comps} components")));
    }
    if height == 0 || width == 0 {
        return Err(unsupported("JPEG whose size is set later (DNL marker)"));
    }
    Ok(Info { kind: "jpeg", height, width, samples: comps, dtype: if bits <= 8 { "u1" } else { "<u2" }, bits, ..Default::default() })
}

fn png_info(data: &[u8]) -> Result<Info> {
    if data.len() < 29 || &data[12..16] != b"IHDR" {
        return Err(corrupt("PNG without a header chunk"));
    }
    let width = u32be(data, 16)? as u64;
    let height = u32be(data, 20)? as u64;
    let (bits, colour, interlace) = (data[24], data[25], data[28]);
    let samples = match colour {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => 0,
    };
    if samples == 0 || ![1, 2, 4, 8, 16].contains(&bits) {
        return Err(corrupt(format!("PNG colour type {colour} at {bits} bits")));
    }
    // the chunks up to the image data (`_png_chunks`)
    let (mut plte, mut trns): (Option<&[u8]>, Option<&[u8]>) = (None, None);
    let mut pos = 8usize;
    let mut reached = false;
    while pos + 8 <= data.len() {
        let length = u32be(data, pos)? as usize;
        let ctype = &data[pos + 4..pos + 8];
        if pos + 12 + length > data.len() {
            return Err(corrupt("PNG ends inside a chunk"));
        }
        let body = &data[pos + 8..pos + 8 + length];
        match ctype {
            b"PLTE" => plte = Some(body),
            b"tRNS" => trns = Some(body),
            b"IDAT" => {
                reached = true;
                break;
            }
            _ => {}
        }
        if ctype == b"IEND" {
            reached = true;
            break;
        }
        pos += 12 + length;
    }
    if !reached {
        return Err(corrupt("PNG ends before its image data"));
    }
    let mut info = Info {
        kind: "png", height, width, samples, dtype: if bits == 16 { "<u2" } else { "u1" }, bits: bits as u64,
        png_colour: Some(colour), png_interlace: Some(interlace), ..Default::default()
    };
    if colour == 3 {
        let plte = plte.ok_or_else(|| corrupt("palette PNG without a palette (PLTE)"))?;
        let rgb: Vec<[u8; 3]> = plte.as_chunks::<3>().0.to_vec();
        let alpha = trns.filter(|t| !t.is_empty()).map(|t| {
            let mut a = vec![255u8; rgb.len()];
            let n = t.len().min(rgb.len());
            a[..n].copy_from_slice(&t[..n]);
            a
        });
        set_palette(&mut info, &rgb, alpha.as_deref());
    }
    Ok(info)
}

fn bmp_info(data: &[u8]) -> Result<Info> {
    let offset = u32le(data, 10)? as u64;
    let dib = u32le(data, 14)?;
    let (width, height, bpp, compression, colours, entry): (i64, i64, u16, u32, u32, usize) = if dib == 12 {
        bytes_at(data, 18, 8)?;
        (u16le(data, 18)? as i64, u16le(data, 20)? as i64, u16le(data, 24)?, 0, 0, 3)
    } else {
        // the four fields are unpacked together, as struct does
        bytes_at(data, 18, 12)?;
        let compression = if dib >= 20 { u32le(data, 30)? } else { 0 };
        let colours = if dib >= 36 { u32le(data, 46)? } else { 0 };
        (i32le(data, 18)? as i64, i32le(data, 22)? as i64, u16le(data, 28)?, compression, colours, 4)
    };
    if width <= 0 || height == 0 {
        return Err(corrupt(format!("BMP of {width} x {height} pixels")));
    }
    let mut info = Info {
        kind: "bmp", height: height.unsigned_abs(), width: width as u64, samples: 3, dtype: "u1", bits: bpp as u64,
        bmp_offset: Some(offset), bmp_compression: Some(compression), bmp_top_down: Some(height < 0),
        ..Default::default()
    };
    if compression == 4 || compression == 5 {
        let inner_data = data.get(offset as usize..).unwrap_or(&[]);
        let mut inner = info_of(inner_data)?;
        inner.outer_offset = Some(offset);
        return Ok(inner);
    }
    let bpp = bpp as u64;
    if [1, 2, 4, 8].contains(&bpp) {
        if !(compression == 0 || (compression, bpp) == (1, 8) || (compression, bpp) == (2, 4)) {
            return Err(unsupported(format!("BMP with {bpp} bits per pixel, compression {compression}")));
        }
        let n = if colours != 0 { colours as usize } else { 1usize << bpp };
        let at = 14 + dib as usize;
        if data.len() < at + n * entry {
            return Err(corrupt("BMP ends inside its palette"));
        }
        let rgb: Vec<[u8; 3]> = data[at..at + n * entry].chunks_exact(entry).map(|e| [e[2], e[1], e[0]]).collect();
        info.samples = 1;
        set_palette(&mut info, &rgb, None);
        return Ok(info);
    }
    if bpp == 24 && compression == 0 {
        return Ok(info);
    }
    if (bpp == 16 || bpp == 32) && [0, 3, 6].contains(&compression) {
        let mut masks: Vec<u32> = if compression == 0 {
            if bpp == 16 { vec![0x7C00, 0x3E0, 0x1F] } else { vec![0xFF0000, 0xFF00, 0xFF] }
        } else {
            bytes_at(data, 54, 12)?;
            let m = vec![u32le(data, 54)?, u32le(data, 58)?, u32le(data, 62)?];
            let mut m = m;
            if (dib >= 56 || compression == 6) && data.len() >= 70 {
                let alpha = u32le(data, 66)?;
                if alpha != 0 {
                    m.push(alpha);
                }
            }
            m
        };
        for m in &masks {
            if *m == 0 || m.count_ones() > 8 {
                return Err(unsupported(format!("BMP bit field mask {m:#x}")));
            }
        }
        info.samples = masks.len() as u64;
        info.bmp_masks = Some(std::mem::take(&mut masks));
        return Ok(info);
    }
    Err(unsupported(format!("BMP with {bpp} bits per pixel, compression {compression}")))
}

/// `info_of`: the header of a JPEG / PNG / BMP file (`data`: its start or all of it;
/// all of it for GIF and PCX, whose palette may be at the end).
pub fn info_of(data: &[u8]) -> Result<Info> {
    info_of_kind(data, kind_of(data))
}

/// `info_of` for a kind already known (`kind_at`: TGA).
pub fn info_of_kind(data: &[u8], kind: Option<&str>) -> Result<Info> {
    match kind {
        Some("jpeg") => jpeg_info(data),
        Some("png") => png_info(data),
        Some("bmp") => bmp_info(data),
        Some("gif") => more::gif_info(data),
        Some("pnm") => more::pnm_info(data),
        Some("pcx") => more::pcx_info(data),
        Some("tga") => more::tga_info(data),
        _ => Err(unsupported("not a JPEG, PNG, BMP, GIF, PNM, PCX or TGA file")),
    }
}

/// The picture of the file at `path`: its first MB read, the whole file when the header
/// reaches past it. Err messages as the Python reader's (`'path': ...`).
pub fn open(path: &Path) -> Result<Info> {
    use std::io::Read;
    let at = crate::text::quoted(path);
    let io = |e: std::io::Error| Error::new(ErrorKind::Io, format!("{}: {e}", path.display()));
    let f = std::fs::File::open(path).map_err(io)?;
    let mut head = Vec::new();
    f.take(HEAD_BYTES).read_to_end(&mut head).map_err(io)?;
    let kind = kind_at(&head, path);
    let whole = head.len() as u64 >= HEAD_BYTES && matches!(kind, Some("gif" | "pcx"));
    if whole {
        head = std::fs::read(path).map_err(io)?;
    }
    let first = info_of_kind(&head, kind);
    let result = match first {
        Err(e) if e.kind != ErrorKind::Unsupported && !whole && head.len() as u64 >= HEAD_BYTES => {
            let whole = std::fs::read(path).map_err(io)?;
            info_of_kind(&whole, kind)
        }
        other => other,
    };
    result.map_err(|e| match e.kind {
        ErrorKind::Truncated => Error::new(ErrorKind::Malformed, format!("{at}: truncated or damaged header ({})", e.message)),
        kind => Error::new(kind, format!("{at}: {}", e.message)),
    })
}
