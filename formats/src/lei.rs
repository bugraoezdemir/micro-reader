//! Leica LCS LEI (`.lei`, the index of a Leica TCS SP / SP2 experiment whose images are TIFF
//! files beside it) in Rust (new format: Rust only). Leica's "Lei file format" specification
//! (TCS SP2 manual) could not be used; the layout here was worked out from a real set and the
//! readable dump LCS writes beside it (`.txt`):
//!
//! - Header: `IIII`, the id 0x016033F0, the version, the offset of the first series directory.
//! - A series directory: a count, then count x (block id u32, block offset u32); the pair of
//!   id 0 gives the next series directory (0: the last).
//! - A block: id, 0, version, size, then its contents. Strings are a u32 count of UTF-16
//!   characters (with their terminating zero) and the characters.
//! - Block 15, the images: file count, width, height, bits, samples, then each file name in a
//!   slot of (size - 20) / count bytes (UTF-16, zero-terminated).
//! - Block 20, the dimensions: two words, bytes per pixel, bits, max, min, label (strings), a
//!   word, the dimension count, then per dimension its id (120 x, 121 y, 122 z, 116 t, "ch" as
//!   UTF-16 in a u32 the channel), logical size, stride, physical length and origin (strings
//!   such as "1.190476e-004 m"); then the series name (a u32 byte count and UTF-16).
//! - Block 70, the channels' look-up tables: a count, the dimension id, then per table 17 bytes,
//!   its name (u32 byte count, UTF-16) and 8 bytes.
//!
//! The pixel size is a dimension's length over its size (x, y); a z step its length over its
//! size less one (as LCS's own Voxel-Depth). The files' order follows the dimensions' strides.

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};

pub const MAGIC: u32 = 0x4949_4949;
pub const ID: u32 = 0x0160_33F0;
pub const DIM_X: u32 = 120;
pub const DIM_Y: u32 = 121;
pub const DIM_Z: u32 = 122;
pub const DIM_T: u32 = 116;
/// "ch" as UTF-16 in a u32
pub const DIM_CH: u32 = 0x0068_0063;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn quoted(p: &Path) -> String {
    crate::text::quoted(p)
}

/// Whether `head` starts a LEI file (`IIII` and the id 0x016033F0).
pub fn is_lei(head: &[u8]) -> bool {
    head.len() >= 8 && u32::from_le_bytes(head[0..4].try_into().unwrap()) == MAGIC
        && u32::from_le_bytes(head[4..8].try_into().unwrap()) == ID
}

#[derive(Debug, Clone)]
pub struct Dimension {
    pub id: u32,
    pub size: u64,
    pub stride: u64,
    /// physical length and origin, with their unit ("m"), when they parse
    pub length: Option<(f64, String)>,
    pub origin: Option<(f64, String)>,
}

impl Dimension {
    pub fn name(&self) -> String {
        match self.id {
            DIM_X => "x".into(),
            DIM_Y => "y".into(),
            DIM_Z => "z".into(),
            DIM_T => "t".into(),
            DIM_CH => "ch".into(),
            other => format!("{other}"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Series {
    pub name: String,
    pub width: u64,
    pub height: u64,
    pub bits: u32,
    pub bytes_per_pixel: u32,
    pub dims: Vec<Dimension>,
    pub files: Vec<PathBuf>,
    /// per channel, its look-up table's name ("Green", "Gray" ...)
    pub luts: Vec<String>,
}

impl Series {
    /// (t, c, z) of each file, in the files' order, when the series is an x-y image whose
    /// other dimensions are t, channel and z; Err names why not.
    pub fn planes(&self) -> std::result::Result<Vec<(u64, u64, u64)>, String> {
        let names: Vec<String> = self.dims.iter().map(Dimension::name).collect();
        if self.dims.len() < 2 || self.dims[0].id != DIM_X || self.dims[1].id != DIM_Y {
            return Err(format!("its dimensions are [{}], not x and y first (a line scan: not read yet)", names.join(", ")));
        }
        let plane = self.dims[1].stride * self.dims[1].size;
        let rest = &self.dims[2..];
        if let Some(d) = rest.iter().find(|d| ![DIM_Z, DIM_T, DIM_CH].contains(&d.id)) {
            return Err(format!("a dimension {} this reader does not know", d.name()));
        }
        let want: u64 = rest.iter().map(|d| d.size).product();
        if want != self.files.len() as u64 {
            return Err(format!("{} files for {want} planes", self.files.len()));
        }
        if plane == 0 || rest.iter().any(|d| d.stride == 0 || d.stride % plane != 0) {
            return Err("its dimensions' strides are not whole planes".into());
        }
        let mut out = Vec::with_capacity(self.files.len());
        for k in 0..self.files.len() as u64 {
            let (mut t, mut c, mut z) = (0, 0, 0);
            for d in rest {
                let i = (k * plane / d.stride) % d.size;
                match d.id {
                    DIM_T => t = i,
                    DIM_CH => c = i,
                    _ => z = i,
                }
            }
            out.push((t, c, z));
        }
        Ok(out)
    }

    fn dim(&self, id: u32) -> Option<&Dimension> {
        self.dims.iter().find(|d| d.id == id)
    }

    /// The pixel size of x and y and the z step, in micrometres, when given in metres.
    pub fn pixel_sizes(&self) -> [Option<f64>; 3] {
        let um = |d: Option<&Dimension>, gaps: bool| -> Option<f64> {
            let d = d?;
            let (v, unit) = d.length.as_ref()?;
            let n = if gaps { d.size.checked_sub(1)? } else { d.size };
            (unit == "m" && n > 0 && *v != 0.0).then(|| v.abs() * 1e6 / n as f64)
        };
        [um(self.dim(DIM_X), false), um(self.dim(DIM_Y), false), um(self.dim(DIM_Z), true)]
    }
}

#[derive(Debug, Clone)]
pub struct Lei {
    pub path: PathBuf,
    pub version: u32,
    pub series: Vec<Series>,
}

struct Cursor<'a> {
    b: &'a [u8],
    at: usize,
    end: usize,
    place: String,
}

impl Cursor<'_> {
    fn fail(&self, what: &str) -> Error {
        corrupt(format!("{}: {what} at byte {}", self.place, self.at))
    }

    fn u32(&mut self) -> Result<u32> {
        if self.at + 4 > self.end {
            return Err(self.fail("the block ends"));
        }
        let v = u32::from_le_bytes(self.b[self.at..self.at + 4].try_into().unwrap());
        self.at += 4;
        Ok(v)
    }

    fn skip(&mut self, n: usize) -> Result<()> {
        if self.at + n > self.end {
            return Err(self.fail("the block ends"));
        }
        self.at += n;
        Ok(())
    }

    fn utf16(&mut self, bytes: usize) -> Result<String> {
        if self.at + bytes > self.end {
            return Err(self.fail("a string runs past its block"));
        }
        let s = &self.b[self.at..self.at + bytes];
        self.at += bytes;
        let units: Vec<u16> = s.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        let end = units.iter().position(|&u| u == 0).unwrap_or(units.len());
        Ok(String::from_utf16_lossy(&units[..end]).trim().to_string())
    }

    /// A string of a u32 character count.
    fn chars(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        self.utf16(2 * n)
    }

    /// A string of a u32 byte count.
    fn bytes(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        self.utf16(n)
    }
}

fn quantity(s: &str) -> Option<(f64, String)> {
    let mut parts = s.split_whitespace();
    let v: f64 = parts.next()?.parse().ok()?;
    Some((v, parts.next().unwrap_or("").to_string()))
}

pub fn open(path: &Path) -> Result<Lei> {
    let at = quoted(path);
    let b = std::fs::read(path).map_err(|e| Error::new(ErrorKind::Io, format!("{at}: {e}")))?;
    if !is_lei(&b) || b.len() < 16 {
        return Err(Error::new(ErrorKind::NotFormat("not a Leica LEI file"), format!("{at}: no LEI header (IIII, 0x016033F0)")));
    }
    let word = |i: usize| -> Result<u32> {
        b.get(i..i + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap()))
            .ok_or_else(|| corrupt(format!("{at}: an offset past the end of the file ({i})")))
    };
    let version = word(8)?;
    let folder = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut series = Vec::new();
    let mut dir = word(12)? as usize;
    let mut seen = std::collections::HashSet::new();
    while dir != 0 {
        if !seen.insert(dir) || series.len() > 100_000 {
            return Err(corrupt(format!("{at}: the series directories loop")));
        }
        let place = format!("{at} series {}", series.len());
        let n = word(dir)? as usize;
        let mut blocks = Vec::new();
        let mut next = 0;
        for k in 0..n {
            let (id, off) = (word(dir + 4 + 8 * k)?, word(dir + 8 + 8 * k)? as usize);
            if id == 0 {
                next = off;
            } else {
                blocks.push((id, off));
            }
        }
        let block = |id: u32| -> Result<Option<Cursor>> {
            let Some(&(_, off)) = blocks.iter().find(|(i, _)| *i == id) else { return Ok(None) };
            let size = word(off + 12)? as usize;
            if word(off)? != id || off + 16 + size > b.len() {
                return Err(corrupt(format!("{place}: block {id} at {off} is not one")));
            }
            Ok(Some(Cursor { b: &b, at: off + 16, end: off + 16 + size, place: format!("{place} block {id}") }))
        };
        // the images
        let mut c = block(15)?.ok_or_else(|| corrupt(format!("{place}: no image block (15)")))?;
        let n_files = c.u32()? as usize;
        let (width, height, bits) = (c.u32()? as u64, c.u32()? as u64, c.u32()?);
        let _samples = c.u32()?;
        let slot = (c.end - c.at).checked_div(n_files).unwrap_or(0);
        let mut files = Vec::with_capacity(n_files);
        for _ in 0..n_files {
            files.push(folder.join(c.utf16(slot)?));
        }
        // the dimensions and the series' name
        let mut c = block(20)?.ok_or_else(|| corrupt(format!("{place}: no dimension block (20)")))?;
        c.skip(8)?;
        let bytes_per_pixel = c.u32()?;
        let _bits = c.u32()?;
        for _ in 0..3 {
            c.chars()?;                                    // max, min, label
        }
        c.skip(4)?;
        let n_dims = c.u32()? as usize;
        if n_dims > 16 {
            return Err(corrupt(format!("{place}: {n_dims} dimensions")));
        }
        let mut dims = Vec::new();
        for _ in 0..n_dims {
            let (id, size, stride) = (c.u32()?, c.u32()? as u64, c.u32()? as u64);
            let (length, origin) = (quantity(&c.chars()?), quantity(&c.chars()?));
            dims.push(Dimension { id, size, stride, length, origin });
        }
        let name = c.bytes().unwrap_or_default();
        // the look-up tables (channel colours), when they read
        let mut luts = Vec::new();
        if let Some(mut c) = block(70)? {
            let read = |c: &mut Cursor| -> Result<Vec<String>> {
                let n = c.u32()? as usize;
                c.skip(4)?;
                let mut out = Vec::new();
                for _ in 0..n.min(64) {
                    c.skip(17)?;
                    out.push(c.bytes()?);
                    c.skip(8)?;
                }
                Ok(out)
            };
            luts = read(&mut c).unwrap_or_default();
        }
        series.push(Series {
            name: if name.is_empty() { format!("series {}", series.len()) } else { name },
            width, height, bits, bytes_per_pixel, dims, files, luts,
        });
        dir = next;
    }
    if series.is_empty() {
        return Err(corrupt(format!("{at}: no series")));
    }
    Ok(Lei { path: path.to_path_buf(), version, series })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantities() {
        assert_eq!(quantity("1.190476e-004 m"), Some((1.190476e-4, "m".into())));
        assert_eq!(quantity("0.000000e+000"), Some((0.0, "".into())));
        assert_eq!(quantity(""), None);
    }
}
