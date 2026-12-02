//! GE / Amersham IN Cell Analyzer 3000 frames (`.frm`) in Rust (new format: Rust only).
//!
//! No specification or permissive reader was found; the layout below was worked out from the
//! public BBBC013 set (Broad Bioimage Benchmark Collection, CC BY 3.0, mirrored by OME as
//! `InCell3000/BBBC013`), whose two TIFF conversions it reproduces exactly and whose 8-bit
//! BMP exports it matches up to their scaling:
//!
//! - A 128-byte header, little endian: u16 header length (128), u16 width, two u16 words
//!   (0x0502 and 1 in every sample, kept as facts), four f32 (kept as facts), u32 the length
//!   of the coded data counted from the file's start; the file is padded past it to a
//!   multiple of 512 bytes.
//! - From byte 128, one stream of u16 words coding the values of every plane, x fastest:
//!   a word below 0x8000 is one value; `0x8000 | n` starts a run of n values, read as a base
//!   word and then ceil(n / 3) words of three 5-bit offsets from the base, the first value
//!   in the highest bits (bits 10-14, 5-9, 0-4). A last word with fewer than three values
//!   keeps them in its lowest bits.
//! - The planes are square (the header holds one size), and the stream holds whole planes
//!   and then a short table (1200 values in every sample, the same in all), which is not
//!   part of the image: it is counted and left out.
//!
//! An image is the file's planes along c (two in every sample: BBBC013 names the second
//! plane "Channel1" and the first "Channel2"). The values are the stored ones.

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};

pub const HEADER: usize = 128;
const RUN: u16 = 0x8000;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

fn u16le(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32le(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn f32le(b: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

/// Whether `head` (at least 28 bytes) starts an IN Cell 3000 frame: a header length of 128,
/// a width, and a data length past the header. The format has no magic: the backend also
/// asks for the `.frm` suffix.
pub fn is_frm(head: &[u8]) -> bool {
    head.len() >= 28
        && u16le(head, 0) as usize == HEADER
        && (1..=32768).contains(&u16le(head, 2))
        && u32le(head, 24) as usize > HEADER
}

/// An opened frame file: its header and how its stream divides into planes.
#[derive(Debug, Clone)]
pub struct Frm {
    pub path: PathBuf,
    /// Width and height of a plane.
    pub size: u32,
    /// Whole planes in the stream (c).
    pub planes: u32,
    /// Values after the last plane (a table, not image data).
    pub trailing: u64,
    /// The header's two u16 words after the width.
    pub words: [u16; 2],
    /// The header's four f32 values.
    pub values: [f32; 4],
    /// The end of the coded data (bytes from the file's start).
    pub length: u64,
}

/// Decodes the stream `w` into `out` until it holds `out.len()` values, or counts the values
/// when `out` is None (then up to the stream's end). Returns the values decoded.
fn decode(w: &[u8], mut out: Option<&mut [u16]>, want: u64) -> Result<u64> {
    let words = w.len() / 2;
    let word = |i: usize| u16le(w, 2 * i);
    let (mut i, mut n) = (0usize, 0u64);
    while i < words && n < want {
        let x = word(i);
        if x < RUN {
            if let Some(o) = out.as_deref_mut() {
                o[n as usize] = x;
            }
            n += 1;
            i += 1;
            continue;
        }
        let k = (x & !RUN) as u64;
        if k == 0 {
            return Err(corrupt(format!("a run of no values at byte {}", HEADER + 2 * i)));
        }
        let packed = k.div_ceil(3) as usize;
        if i + 2 + packed > words {
            return Err(corrupt(format!("a run of {k} values at byte {} goes past the coded data", HEADER + 2 * i)));
        }
        if n + k > want && out.is_some() {
            return Err(corrupt(format!("a run of {k} values at byte {} goes past the last plane", HEADER + 2 * i)));
        }
        let base = word(i + 1);
        let mut left = k;
        for j in 0..packed {
            let v = word(i + 2 + j);
            let m = left.min(3) as u32;
            for s in (0..m).rev() {
                let off = (v >> (5 * s)) & 31;
                if let Some(o) = out.as_deref_mut() {
                    o[n as usize] = base.wrapping_add(off);
                }
                n += 1;
            }
            left -= m as u64;
        }
        i += 2 + packed;
    }
    Ok(n)
}

impl Frm {
    fn data(&self) -> Result<Vec<u8>> {
        let b = std::fs::read(&self.path).map_err(|e| io(&self.path, e))?;
        if (b.len() as u64) < self.length {
            return Err(Error::new(ErrorKind::Truncated, format!(
                "the file ends at byte {} before its coded data ends at {}", b.len(), self.length)));
        }
        Ok(b)
    }

    /// Bytes of one plane (u16, native order).
    pub fn plane_bytes(&self) -> u64 {
        2 * self.size as u64 * self.size as u64
    }

    /// Planes `c0..c1` into `out` (exactly their bytes, native order).
    pub fn read(&self, c0: u32, c1: u32, out: &mut [u8]) -> Result<()> {
        if c0 >= c1 || c1 > self.planes {
            return Err(corrupt(format!("planes {c0}..{c1} of {}", self.planes)));
        }
        if out.len() as u64 != (c1 - c0) as u64 * self.plane_bytes() {
            return Err(corrupt("read: the output does not hold the planes asked for"));
        }
        let b = self.data()?;
        let per = self.plane_bytes() / 2;
        // the whole stream: a run may cross from one plane into the next (or into the table)
        let total = self.planes as u64 * per + self.trailing;
        let mut all = vec![0u16; total as usize];
        decode(&b[HEADER..self.length as usize], Some(&mut all), total)?;
        let want = &all[(c0 as u64 * per) as usize..(c1 as u64 * per) as usize];
        for (o, v) in out.as_chunks_mut::<2>().0.iter_mut().zip(want) {
            *o = v.to_ne_bytes();
        }
        Ok(())
    }
}

/// Opens an IN Cell 3000 frame: reads the header and counts the stream's values (one pass,
/// no values kept), which gives the planes.
pub fn open(path: &Path) -> Result<Frm> {
    let b = std::fs::read(path).map_err(|e| io(path, e))?;
    if !is_frm(&b) {
        return Err(Error::new(ErrorKind::NotFormat("not an IN Cell 3000 frame"),
                              "no 128-byte header with a width and a data length"));
    }
    let size = u16le(&b, 2) as u32;
    let length = u32le(&b, 24) as u64;
    if length > b.len() as u64 {
        return Err(Error::new(ErrorKind::Truncated, format!(
            "the file ends at byte {} before its coded data ends at {length}", b.len())));
    }
    let count = decode(&b[HEADER..length as usize], None, u64::MAX)?;
    let per = size as u64 * size as u64;
    let planes = count / per;
    if planes == 0 {
        return Err(corrupt(format!("{count} values: not one {size} x {size} plane")));
    }
    Ok(Frm {
        path: path.to_path_buf(),
        size,
        planes: planes as u32,
        trailing: count - planes * per,
        words: [u16le(&b, 4), u16le(&b, 6)],
        values: [f32le(&b, 8), f32le(&b, 12), f32le(&b, 16), f32le(&b, 20)],
        length,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Codes `values` as this format does: runs where three 5-bit offsets fit, else single words.
    pub fn encode(values: &[u16]) -> Vec<u8> {
        let mut w: Vec<u16> = Vec::new();
        let mut i = 0;
        while i < values.len() {
            let mut j = i;
            let mut lo = values[i];
            let mut hi = values[i];
            while j < values.len() && j - i < 0x7fff {
                let (l, h) = (lo.min(values[j]), hi.max(values[j]));
                if h - l > 31 { break; }
                lo = l;
                hi = h;
                j += 1;
            }
            if j - i >= 4 {
                let run = &values[i..j];
                w.push(RUN | run.len() as u16);
                w.push(lo);
                for g in run.chunks(3) {
                    let mut v = 0u16;
                    for &x in g {
                        v = (v << 5) | (x - lo);
                    }
                    w.push(v);
                }
                i = j;
            } else {
                assert!(values[i] < RUN);
                w.push(values[i]);
                i += 1;
            }
        }
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn file(size: u16, planes: &[Vec<u16>], trailing: &[u16]) -> Vec<u8> {
        let mut values: Vec<u16> = planes.concat();
        values.extend_from_slice(trailing);
        let data = encode(&values);
        let mut b = vec![0u8; HEADER];
        b[0..2].copy_from_slice(&(HEADER as u16).to_le_bytes());
        b[2..4].copy_from_slice(&size.to_le_bytes());
        b[4..6].copy_from_slice(&0x0502u16.to_le_bytes());
        b[6..8].copy_from_slice(&1u16.to_le_bytes());
        b[20..24].copy_from_slice(&3.0f32.to_le_bytes());
        b[24..28].copy_from_slice(&((HEADER + data.len()) as u32).to_le_bytes());
        b.extend_from_slice(&data);
        b.resize(b.len().div_ceil(512) * 512, 0);
        b
    }

    #[test]
    fn planes_runs_and_the_trailing_table_round_trip() {
        let size = 37u16;
        let n = size as usize * size as usize;
        let p1: Vec<u16> = (0..n).map(|i| ((i * 7919) % 4000) as u16 / if i % 5 == 0 { 1 } else { 97 }).collect();
        let p2: Vec<u16> = (0..n).map(|i| 1000 + (i % 29) as u16).collect();
        let table: Vec<u16> = (0..11).map(|i| 400 + i).collect();
        let dir = std::env::temp_dir().join(format!("frm-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.frm");
        std::fs::write(&path, file(size, &[p1.clone(), p2.clone()], &table)).unwrap();
        let f = open(&path).unwrap();
        assert_eq!((f.size, f.planes, f.trailing, f.words), (37, 2, 11, [0x0502, 1]));
        let mut out = vec![0u8; 2 * f.plane_bytes() as usize];
        f.read(0, 2, &mut out).unwrap();
        let got: Vec<u16> = out.as_chunks::<2>().0.iter().map(|c| u16::from_ne_bytes(*c)).collect();
        assert_eq!(got, [p1, p2.clone()].concat());
        let mut one = vec![0u8; f.plane_bytes() as usize];
        f.read(1, 2, &mut one).unwrap();
        let got: Vec<u16> = one.as_chunks::<2>().0.iter().map(|c| u16::from_ne_bytes(*c)).collect();
        assert_eq!(got, p2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_partial_last_word_keeps_its_values_low() {
        // a run of 5: one full word (1, 2, 3) and a last word of two values (4, 5) in bits 0-9
        let w: Vec<u16> = vec![RUN | 5, 10, (1 << 10) | (2 << 5) | 3, (4 << 5) | 5];
        let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut out = [0u16; 5];
        assert_eq!(decode(&b, Some(&mut out), 5).unwrap(), 5);
        assert_eq!(out, [11, 12, 13, 14, 15]);
    }

    #[test]
    fn a_run_past_the_data_is_refused() {
        let w: Vec<u16> = vec![RUN | 9, 10, 0];
        let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert!(decode(&b, None, u64::MAX).is_err());
        assert!(!is_frm(b"\x00\x01"));
    }
}
