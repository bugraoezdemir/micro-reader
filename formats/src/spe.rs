//! Princeton Instruments / Teledyne SPE (`.spe`, WinView, WinSpec, LightField) in Rust (new
//! format: Rust only). The binary header follows imageio's SPE plugin (BSD-2-Clause); SPE 3.0's
//! frame layout is LightField's XML footer:
//!
//! - A 4100-byte little-endian header: x size (u16 at 42), y size (u16 at 656), data type (i16
//!   at 108: 0 float32, 1 int32, 2 int16, 3 uint16, 8 uint32), frames (i32 at 1446), the
//!   footer's offset (u64 at 678) and the header version (f32 at 1992).
//! - The data from byte 4100, frame after frame.
//! - SPE 3.0 (header version 3 or more): the XML footer's `DataFormat` holds a `Frame` block
//!   (count, pixel format, stride) with one `Region` block per region of interest (width,
//!   height, size, stride): a frame holds its regions one after the other, each x fastest;
//!   a frame's stride may exceed its regions (per-frame metadata after them).
//! - Older files: one region of x by y values in the header's type; frames as many as the
//!   header says and the file holds (as imageio checks).
//!
//! An image is one region of interest, its frames along t.

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};

pub const DATA_START: u64 = 4100;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

fn u16le(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn i16le(b: &[u8], at: usize) -> i16 {
    i16::from_le_bytes([b[at], b[at + 1]])
}

fn i32le(b: &[u8], at: usize) -> i32 {
    i32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn u64le(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

fn f32le(b: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

/// Whether `head` (at least 4100 bytes, or the whole file) could be an SPE header: a known
/// data type and a header version between 1 and 4. SPE has no magic: the backend also asks
/// for the `.spe` suffix.
pub fn is_spe(head: &[u8]) -> bool {
    if head.len() < 1996 {
        return false;
    }
    let version = f32le(head, 1992);
    matches!(i16le(head, 108), 0 | 1 | 2 | 3 | 8) && (1.0..5.0).contains(&version)
}

/// One region of interest of a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Region {
    pub width: u64,
    pub height: u64,
    /// Where it starts within a frame.
    pub offset: u64,
}

/// An opened SPE file.
#[derive(Debug, Clone)]
pub struct Spe {
    pub path: PathBuf,
    pub version: f32,
    /// numpy code of the values (little endian).
    pub dtype: &'static str,
    pub itemsize: u64,
    pub frames: u64,
    /// Bytes from one frame's start to the next's.
    pub stride: u64,
    pub regions: Vec<Region>,
    /// The XML footer (SPE 3.0), as text.
    pub footer: Option<String>,
}

fn code(datatype: i16) -> Option<(&'static str, u64)> {
    Some(match datatype {
        0 => ("f4", 4),
        1 => ("i4", 4),
        2 => ("i2", 2),
        3 => ("u2", 2),
        8 => ("u4", 4),
        _ => return None,
    })
}

fn pixel_format(name: &str) -> Option<(&'static str, u64)> {
    Some(match name {
        "MonochromeUnsigned16" => ("u2", 2),
        "MonochromeUnsigned32" => ("u4", 4),
        "MonochromeFloating32" => ("f4", 4),
        _ => return None,
    })
}

fn attr_u64(n: &roxmltree::Node, name: &str) -> Result<u64> {
    n.attribute(name)
        .ok_or_else(|| corrupt(format!("the footer's {} block has no {name}", n.attribute("type").unwrap_or("?"))))?
        .parse()
        .map_err(|_| corrupt(format!("the footer's {name} is no whole number")))
}

/// SPE 3.0: frames, pixel format, stride and regions from the footer's `DataFormat`.
fn from_footer(text: &str) -> Result<(u64, &'static str, u64, u64, Vec<Region>)> {
    let doc = roxmltree::Document::parse(text).map_err(|e| corrupt(format!("the XML footer: {e}")))?;
    let frame = doc.descendants()
        .find(|n| n.has_tag_name("DataBlock") && n.attribute("type") == Some("Frame"))
        .ok_or_else(|| corrupt("the XML footer has no frame block (DataFormat / DataBlock type=\"Frame\")"))?;
    let count = attr_u64(&frame, "count")?;
    let stride = attr_u64(&frame, "stride")?;
    let fmt = frame.attribute("pixelFormat").unwrap_or("");
    let (dtype, item) = pixel_format(fmt).ok_or_else(|| unsupported(format!("pixel format {fmt:?}")))?;
    let mut regions = Vec::new();
    let mut at = 0u64;
    for r in frame.children().filter(|n| n.has_tag_name("DataBlock") && n.attribute("type") == Some("Region")) {
        let (w, h, size, rstride) = (attr_u64(&r, "width")?, attr_u64(&r, "height")?, attr_u64(&r, "size")?, attr_u64(&r, "stride")?);
        if r.attribute("count").is_some_and(|c| c != "1") {
            return Err(unsupported(format!("a region block of count {}", r.attribute("count").unwrap_or(""))));
        }
        if size != w * h * item || rstride < size {
            return Err(corrupt(format!("a region of {w} x {h} with size {size} and stride {rstride}")));
        }
        regions.push(Region { width: w, height: h, offset: at });
        at += rstride;
    }
    if regions.is_empty() {
        return Err(corrupt("the frame block lists no region"));
    }
    if at > stride {
        return Err(corrupt(format!("the regions take {at} bytes of a frame stride of {stride}")));
    }
    Ok((count, dtype, item, stride, regions))
}

/// Opens an SPE file: the header, and for SPE 3.0 its footer's data layout.
pub fn open(path: &Path) -> Result<Spe> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let size = f.metadata().map_err(|e| io(path, e))?.len();
    let mut h = vec![0u8; DATA_START as usize];
    if size < DATA_START {
        return Err(Error::new(ErrorKind::Truncated, format!("{size} bytes: shorter than the 4100-byte header")));
    }
    f.read_exact(&mut h).map_err(|e| io(path, e))?;
    if !is_spe(&h) {
        return Err(Error::new(ErrorKind::NotFormat("not an SPE file"), "no known data type and header version"));
    }
    let version = f32le(&h, 1992);
    if version >= 3.0 {
        let at = u64le(&h, 678);
        if at < DATA_START || at > size {
            return Err(corrupt(format!("the XML footer's offset {at} is outside the file ({size} bytes)")));
        }
        f.seek(SeekFrom::Start(at)).map_err(|e| io(path, e))?;
        let mut x = Vec::new();
        f.read_to_end(&mut x).map_err(|e| io(path, e))?;
        let text = String::from_utf8_lossy(&x).trim_end_matches(['\0', '\r', '\n', ' ']).to_string();
        let (frames, dtype, itemsize, stride, regions) = from_footer(&text)?;
        if DATA_START + frames * stride > at {
            return Err(Error::new(ErrorKind::Truncated, format!(
                "{frames} frames of {stride} bytes do not fit before the footer at {at}")));
        }
        return Ok(Spe { path: path.to_path_buf(), version, dtype, itemsize, frames, stride, regions, footer: Some(text) });
    }
    let (dtype, itemsize) = code(i16le(&h, 108)).ok_or_else(|| unsupported("data type"))?;
    let (x, y) = (u16le(&h, 42) as u64, u16le(&h, 656) as u64);
    if x == 0 || y == 0 {
        return Err(corrupt(format!("a frame of {x} x {y}")));
    }
    let stride = x * y * itemsize;
    let declared = i32le(&h, 1446).max(0) as u64;
    let frames = declared.min((size - DATA_START) / stride);
    if frames == 0 {
        return Err(Error::new(ErrorKind::Truncated, "no whole frame after the header"));
    }
    Ok(Spe { path: path.to_path_buf(), version, dtype, itemsize, frames, stride,
             regions: vec![Region { width: x, height: y, offset: 0 }], footer: None })
}

impl Spe {
    /// Bytes of one frame of region `r`.
    pub fn region_bytes(&self, r: usize) -> u64 {
        self.regions[r].width * self.regions[r].height * self.itemsize
    }

    /// Frames `t0..t1` of region `r` into `out` (exactly their bytes, native order).
    pub fn read(&self, r: usize, t0: u64, t1: u64, out: &mut [u8]) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        if r >= self.regions.len() || t0 >= t1 || t1 > self.frames {
            return Err(corrupt(format!("region {r}, frames {t0}..{t1} of {} regions, {} frames", self.regions.len(), self.frames)));
        }
        let n = self.region_bytes(r) as usize;
        if out.len() != (t1 - t0) as usize * n {
            return Err(corrupt("read: the output does not hold the frames asked for"));
        }
        let mut f = std::fs::File::open(&self.path).map_err(|e| io(&self.path, e))?;
        for (k, chunk) in out.chunks_mut(n).enumerate() {
            let at = DATA_START + (t0 + k as u64) * self.stride + self.regions[r].offset;
            f.seek(SeekFrom::Start(at)).map_err(|e| io(&self.path, e))?;
            f.read_exact(chunk).map_err(|e| io(&self.path, e))?;
        }
        if cfg!(target_endian = "big") && self.itemsize > 1 {
            crate::swap::swap_units(out, self.itemsize as usize);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(version: f32, datatype: i16, x: u16, y: u16, frames: i32, footer_at: u64) -> Vec<u8> {
        let mut h = vec![0u8; DATA_START as usize];
        h[42..44].copy_from_slice(&x.to_le_bytes());
        h[656..658].copy_from_slice(&y.to_le_bytes());
        h[108..110].copy_from_slice(&datatype.to_le_bytes());
        h[1446..1450].copy_from_slice(&frames.to_le_bytes());
        h[678..686].copy_from_slice(&footer_at.to_le_bytes());
        h[1992..1996].copy_from_slice(&version.to_le_bytes());
        h
    }

    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("spe-test-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("a.spe")
    }

    #[test]
    fn spe3_regions_with_a_frame_stride_beyond_them() {
        // 3 frames, regions 4 x 2 and 3 x 1 (u16), 6 bytes of per-frame metadata after them
        let (frames, stride) = (3u64, 16 + 6 + 6);
        let mut data = Vec::new();
        for t in 0..frames {
            for i in 0..8u16 { data.extend_from_slice(&(100 * t as u16 + i).to_le_bytes()); }
            for i in 0..3u16 { data.extend_from_slice(&(1000 + 100 * t as u16 + i).to_le_bytes()); }
            data.extend_from_slice(&[0xEE; 6]);
        }
        let footer = format!(r#"<SpeFormat><DataFormat><DataBlock type="Frame" count="{frames}" pixelFormat="MonochromeUnsigned16" size="22" stride="{stride}"><DataBlock type="Region" count="1" width="4" height="2" size="16" stride="16" /><DataBlock type="Region" count="1" width="3" height="1" size="6" stride="6" /></DataBlock></DataFormat></SpeFormat>"#);
        let mut b = header(3.0, 3, 0, 0, frames as i32, DATA_START + data.len() as u64);
        b.extend_from_slice(&data);
        b.extend_from_slice(footer.as_bytes());
        let p = tmp("v3");
        std::fs::write(&p, &b).unwrap();
        let s = open(&p).unwrap();
        assert_eq!((s.frames, s.stride, s.dtype, s.regions.len()), (3, 28, "u2", 2));
        let mut out = vec![0u8; 2 * s.region_bytes(1) as usize];
        s.read(1, 1, 3, &mut out).unwrap();
        let got: Vec<u16> = out.as_chunks::<2>().0.iter().map(|c| u16::from_ne_bytes(*c)).collect();
        assert_eq!(got, vec![1100, 1101, 1102, 1200, 1201, 1202]);
    }

    #[test]
    fn older_files_take_the_header_and_the_whole_frames_held() {
        let p = tmp("v2");
        let mut b = header(2.5, 0, 3, 2, 5, 0);                 // says 5 frames, holds 2
        for v in 0..12 { b.extend_from_slice(&(v as f32 * 0.5).to_le_bytes()); }
        b.extend_from_slice(&[1, 2, 3]);
        std::fs::write(&p, &b).unwrap();
        let s = open(&p).unwrap();
        assert_eq!((s.frames, s.dtype, s.regions[0].width, s.regions[0].height), (2, "f4", 3, 2));
        let mut out = vec![0u8; 24];
        s.read(0, 1, 2, &mut out).unwrap();
        assert_eq!(f32::from_ne_bytes(out[..4].try_into().unwrap()), 3.0);
    }

    #[test]
    fn a_footer_without_frames_is_refused() {
        let p = tmp("bad");
        let mut b = header(3.0, 3, 0, 0, 1, DATA_START + 4);
        b.extend_from_slice(&[0; 4]);
        b.extend_from_slice(b"<SpeFormat><DataFormat/></SpeFormat>");
        std::fs::write(&p, &b).unwrap();
        assert!(open(&p).is_err());
    }
}
