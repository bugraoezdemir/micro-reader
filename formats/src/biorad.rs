//! Bio-Rad PIC (`.pic`, Bio-Rad MRC-600 / 1024 / Radiance confocal images) in Rust (new
//! format: Rust only). No official specification is available; the layout follows lfdfiles'
//! BioradPic (Christoph Gohlke, BSD-3-Clause) and ITK's BioRadImageIO (Apache-2.0):
//!
//! - A 76-byte little-endian header: nx (0), ny (2), npic (4) as i16, notes (10, i32: non-zero
//!   when notes follow), byte_format (14, i16: non-zero 8-bit, zero 16-bit), image_number
//!   (16), name (18, 32 bytes), merged (50), color1 (52), file_id (54, u16 = 12345), lens (64,
//!   i16), mag_factor (66, f32).
//! - npic pictures of ny rows of nx values (uint8 or uint16 little endian), then the notes:
//!   96-byte records (level i16, next i32 non-zero when another note follows, num i16, status
//!   u16, type i16, x i16, y i16, 80 bytes of text).
//! - Notes `AXIS_<n> <kind> <origin> <step> <unit>`: kind 001 is a distance in micrometres;
//!   AXIS_2 is x, AXIS_3 y, AXIS_4 the pictures' axis.
//!
//! The pictures are a z stack when AXIS_4 is a distance; otherwise, of an axis the file does
//! not name, each picture is its own image (index `sequence`).

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};

pub const HEADER: u64 = 76;
pub const NOTE: u64 = 96;
pub const FILE_ID: u16 = 12345;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

fn quoted(p: &Path) -> String {
    crate::text::quoted(p)
}

/// Whether `head` (at least 56 bytes) is a Bio-Rad PIC header (file id 12345 at byte 54).
pub fn is_biorad(head: &[u8]) -> bool {
    head.len() >= 56 && u16::from_le_bytes([head[54], head[55]]) == FILE_ID
        && i16::from_le_bytes([head[0], head[1]]) > 0 && i16::from_le_bytes([head[2], head[3]]) > 0
        && i16::from_le_bytes([head[4], head[5]]) > 0
}

#[derive(Debug, Clone)]
pub struct Note {
    pub level: i16,
    pub num: i16,
    pub status: u16,
    pub kind: i16,
    pub x: i16,
    pub y: i16,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct Axis {
    pub number: u32,
    pub kind: String,
    pub origin: f64,
    pub step: f64,
    pub unit: String,
}

#[derive(Debug, Clone)]
pub struct BioRad {
    pub path: PathBuf,
    pub nx: u64,
    pub ny: u64,
    pub npic: u64,
    pub itemsize: u64,
    pub name: String,
    pub lens: i16,
    pub mag_factor: f32,
    pub merged: i16,
    pub notes: Vec<Note>,
    pub axes: Vec<Axis>,
    /// the pictures form a z stack (AXIS_4 a distance)
    pub z_stack: bool,
}

fn i16at(b: &[u8], i: usize) -> i16 {
    i16::from_le_bytes([b[i], b[i + 1]])
}

fn text(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    b[..end].iter().map(|&c| c as char).collect::<String>().trim().to_string()
}

fn axis(text: &str) -> Option<Axis> {
    let rest = text.strip_prefix("AXIS_")?;
    let mut parts = rest.split_whitespace();
    let number = parts.next()?.parse().ok()?;
    let kind = parts.next()?.to_string();
    let origin = parts.next()?.parse().ok()?;
    let step = parts.next()?.parse().ok()?;
    let unit = parts.next().unwrap_or("").to_string();
    Some(Axis { number, kind, origin, step, unit })
}

pub fn open(path: &Path) -> Result<BioRad> {
    use std::io::{Read, Seek, SeekFrom};
    let at = quoted(path);
    let mut f = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let size = f.metadata().map_err(|e| io(path, e))?.len();
    let mut h = [0u8; HEADER as usize];
    f.read_exact(&mut h).map_err(|_| Error::new(ErrorKind::Truncated, format!("{at}: shorter than a Bio-Rad PIC header")))?;
    if !is_biorad(&h) {
        return Err(Error::new(ErrorKind::NotFormat("not a Bio-Rad PIC file"), format!("{at}: no Bio-Rad PIC header (file id 12345)")));
    }
    let (nx, ny, npic) = (i16at(&h, 0) as u64, i16at(&h, 2) as u64, i16at(&h, 4) as u64);
    let has_notes = i32::from_le_bytes(h[10..14].try_into().unwrap()) != 0;
    let itemsize = if i16at(&h, 14) != 0 { 1 } else { 2 };
    let data = nx * ny * npic * itemsize;
    if HEADER + data > size {
        return Err(Error::new(ErrorKind::Truncated, format!("{at}: {size} bytes, the header and {npic} pictures of {nx} x {ny} x {itemsize} bytes take {}", HEADER + data)));
    }
    let mut notes = Vec::new();
    if has_notes {
        let mut pos = HEADER + data;
        f.seek(SeekFrom::Start(pos)).map_err(|e| io(path, e))?;
        let mut r = [0u8; NOTE as usize];
        while pos + NOTE <= size {
            f.read_exact(&mut r).map_err(|e| io(path, e))?;
            pos += NOTE;
            notes.push(Note {
                level: i16at(&r, 0), num: i16at(&r, 6), status: u16::from_le_bytes([r[8], r[9]]), kind: i16at(&r, 10),
                x: i16at(&r, 12), y: i16at(&r, 14), text: text(&r[16..]),
            });
            if i32::from_le_bytes(r[2..6].try_into().unwrap()) == 0 {
                break;
            }
        }
    }
    let axes: Vec<Axis> = notes.iter().filter_map(|n| axis(&n.text)).collect();
    let z_stack = npic > 1 && axes.iter().any(|a| a.number == 4 && a.kind == "001");
    Ok(BioRad {
        path: path.to_path_buf(), nx, ny, npic, itemsize, name: text(&h[18..50]), lens: i16at(&h, 64),
        mag_factor: f32::from_le_bytes(h[66..70].try_into().unwrap()), merged: i16at(&h, 50), notes, axes, z_stack,
    })
}

impl BioRad {
    /// The step of AXIS_`n` in micrometres, when it is a distance with a positive step.
    pub fn step(&self, n: u32) -> Option<f64> {
        self.axes.iter().find(|a| a.number == n && a.kind == "001").map(|a| a.step).filter(|s| *s > 0.0 && s.is_finite())
    }

    /// Pictures `p0..p1` into `out` (exactly their bytes), as stored (little endian).
    pub fn read(&self, p0: u64, p1: u64, out: &mut [u8]) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let plane = self.nx * self.ny * self.itemsize;
        if p1 > self.npic || p0 > p1 || out.len() as u64 != (p1 - p0) * plane {
            return Err(corrupt(format!("{}: a read outside the file's pictures or of the wrong size", quoted(&self.path))));
        }
        let mut f = std::fs::File::open(&self.path).map_err(|e| io(&self.path, e))?;
        f.seek(SeekFrom::Start(HEADER + p0 * plane)).map_err(|e| io(&self.path, e))?;
        f.read_exact(out).map_err(|e| io(&self.path, e))?;
        if cfg!(target_endian = "big") && self.itemsize == 2 {
            for v in out.as_chunks_mut::<2>().0 {
                v.swap(0, 1);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_notes() {
        let a = axis("AXIS_2 001 0.000000e+00 2.833333e-01 microns").unwrap();
        assert_eq!((a.number, a.kind.as_str(), a.step, a.unit.as_str()), (2, "001", 0.2833333, "microns"));
        assert!(axis("LENS_MAGNIFICATION 20.000000").is_none());
    }
}
