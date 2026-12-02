//! Andor SIF (`.sif`, Andor Technology Multi-Channel File) in Rust (new format: Rust only).
//! The order of the first header fields follows sif_parser (Fujii, BSD-3-Clause, after Marcel
//! Leutenegger's MATLAB reader); the rest is found by its structure, so no per-version line
//! counts are needed:
//!
//! - Line 1 is the magic `Andor Technology Multi-Channel File`; line 3 starts with the SIF
//!   version, the experiment time (Unix seconds), the detector temperature, 10 raw bytes, the
//!   exposure, cycle and accumulated cycle times, the number of accumulations, 2 raw bytes,
//!   the stack cycle time and the pixel readout time (all as decimal text).
//! - Later come three length-prefixed strings (decimal length, newline, the text): the frame
//!   axis, the data type and the image axis ("Wavelength", "Counts", "Pixel number"), followed
//!   at once by the image structure line `655xx x0 y1 x1 y0 frames subimages total length`
//!   (total = frames x length). Then one line per subimage
//!   (`65538 x0 y1 x1 y0 ybin xbin ...`), one timestamp line per frame, and in newer files a
//!   flag line: `0` alone, or `1` followed by one more line per frame.
//! - Then the frames: `total` little-endian float32 values, each frame its subimages one after
//!   the other, x fastest. Data may follow them (a background, a reference): it is not read.
//!
//! An image is every frame of the file along t; its subimages (same width) are stacked along
//! y, as sif_parser does. Width = (1 + x1 - x0) / xbin, height = (1 + y1 - y0) / ybin.

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};

pub const MAGIC: &[u8] = b"Andor Technology Multi-Channel File\n";

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

/// Whether `head` starts a SIF file.
pub fn is_sif(head: &[u8]) -> bool {
    head.starts_with(MAGIC)
}

/// One subimage: its area on the detector and its binning.
#[derive(Debug, Clone, PartialEq)]
pub struct Subimage {
    pub x0: i64,
    pub y1: i64,
    pub x1: i64,
    pub y0: i64,
    pub ybin: i64,
    pub xbin: i64,
    pub width: u64,
    pub height: u64,
}

/// The header fields read from line 3 and after it (None where a file does not hold them as
/// expected: they are facts, not needed to read the pixels).
#[derive(Debug, Clone, Default)]
pub struct Facts {
    pub version: Option<i64>,
    pub experiment_time: Option<i64>,
    pub temperature: Option<f64>,
    pub exposure_time: Option<f64>,
    pub cycle_time: Option<f64>,
    pub accumulated_cycle_time: Option<f64>,
    pub accumulated_cycles: Option<i64>,
    pub stack_cycle_time: Option<f64>,
    pub pixel_readout_time: Option<f64>,
}

/// An opened SIF file.
#[derive(Debug, Clone)]
pub struct Sif {
    pub path: PathBuf,
    pub facts: Facts,
    /// The frame axis, data type and image axis strings.
    pub axes: [String; 3],
    pub frames: u64,
    pub subimages: Vec<Subimage>,
    pub width: u64,
    pub height: u64,
    pub timestamps: Vec<i64>,
    /// Where the float32 data starts.
    pub offset: u64,
}

/// A cursor over the header bytes with sif_parser's word reading: a word ends at a space or a
/// newline, separators before it are skipped.
struct Cursor<'a> {
    b: &'a [u8],
    i: usize,
}

impl Cursor<'_> {
    fn word(&mut self) -> Option<&str> {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n') {
            self.i += 1;
        }
        let s = self.i;
        while self.i < self.b.len() && !matches!(self.b[self.i], b' ' | b'\n') {
            self.i += 1;
        }
        let w = std::str::from_utf8(&self.b[s..self.i]).ok()?;
        if self.i < self.b.len() {
            self.i += 1;                                  // the terminator
        }
        (!w.is_empty()).then_some(w)
    }

    fn int(&mut self) -> Option<i64> {
        self.word()?.parse().ok()
    }

    fn float(&mut self) -> Option<f64> {
        self.word()?.parse().ok()
    }

    fn skip(&mut self, n: usize) -> Option<()> {
        (self.i + n <= self.b.len()).then(|| self.i += n)
    }
}

/// Line 3's leading fields, in sif_parser's order; None from the first that does not parse.
fn line3(b: &[u8]) -> Facts {
    let mut f = Facts::default();
    let start = match b.iter().enumerate().filter(|(_, &c)| c == b'\n').nth(1) {
        Some((i, _)) => i + 1,
        None => return f,
    };
    let mut c = Cursor { b, i: start };
    let mut go = || -> Option<()> {
        f.version = Some(c.int()?);
        for _ in 0..3 {
            c.word()?;
        }
        f.experiment_time = Some(c.int()?);
        f.temperature = Some(c.float()?);
        c.skip(10)?;
        c.word()?;
        f.exposure_time = Some(c.float()?);
        f.cycle_time = Some(c.float()?);
        f.accumulated_cycle_time = Some(c.float()?);
        f.accumulated_cycles = Some(c.int()?);
        c.skip(2)?;
        f.stack_cycle_time = Some(c.float()?);
        f.pixel_readout_time = Some(c.float()?);
        Some(())
    };
    go();
    f
}

/// A length-prefixed string at `i` (1 to 4 digits, a newline, that many printable bytes):
/// (text, end).
fn lp_string(b: &[u8], i: usize) -> Option<(String, usize)> {
    let digits = b[i..].iter().take(5).take_while(|c| c.is_ascii_digit()).count();
    if digits == 0 || digits > 4 || b.get(i + digits) != Some(&b'\n') {
        return None;
    }
    let n: usize = std::str::from_utf8(&b[i..i + digits]).ok()?.parse().ok()?;
    let s = i + digits + 1;
    let t = b.get(s..s + n)?;
    if !t.iter().all(|&c| (32..=126).contains(&c)) {
        return None;
    }
    Some((t.iter().map(|&c| c as char).collect(), s + n))
}

/// Decimal integers of the line from `i` to its newline: (numbers, the next line's start).
fn int_line(b: &[u8], i: usize, max: usize) -> Option<(Vec<i64>, usize)> {
    let e = i + b.get(i..(i + max).min(b.len()))?.iter().position(|&c| c == b'\n')?;
    let text = std::str::from_utf8(&b[i..e]).ok()?;
    let v: Option<Vec<i64>> = text.split_whitespace().map(|w| w.parse().ok()).collect();
    Some((v?, e + 1))
}

/// The axis strings and the image structure line: (strings, its numbers, the next line).
fn structure(b: &[u8]) -> Option<([String; 3], Vec<i64>, usize)> {
    for i in 1..b.len() {
        if b[i - 1] != b'\n' || !b[i].is_ascii_digit() {
            continue;
        }
        let Some((s1, j)) = lp_string(b, i) else { continue };
        let Some((s2, j)) = lp_string(b, j) else { continue };
        let Some((s3, j)) = lp_string(b, j) else { continue };
        let Some((v, next)) = int_line(b, j, 200) else { continue };
        if v.len() != 9 || !(65536..65600).contains(&v[0]) {
            continue;
        }
        let (frames, subs, total, length) = (v[5], v[6], v[7], v[8]);
        if frames > 0 && subs > 0 && length > 0 && total == frames * length {
            return Some(([s1, s2, s3], v, next));
        }
    }
    None
}

/// Opens a SIF file: the header facts, the image structure, the subimages, the timestamps
/// and where the data starts.
pub fn open(path: &Path) -> Result<Sif> {
    // the header: the first MiB at most (the structure is searched there); the size for the data
    use std::io::Read;
    let file = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let size = file.metadata().map_err(|e| io(path, e))?.len();
    let mut b = Vec::new();
    file.take(1 << 20).read_to_end(&mut b).map_err(|e| io(path, e))?;
    if !is_sif(&b) {
        return Err(Error::new(ErrorKind::NotFormat("not an Andor SIF file"), "no SIF magic"));
    }
    let facts = line3(&b);
    let (axes, v, mut j) = structure(&b)
        .ok_or_else(|| corrupt("no image structure (the axis names and the frame count) in the header"))?;
    let (frames, nsub, total, length) = (v[5] as u64, v[6] as u64, v[7] as u64, v[8] as u64);
    let mut subimages = Vec::new();
    for k in 0..nsub {
        let (s, next) = int_line(&b, j, 400).ok_or_else(|| corrupt(format!("subimage {k}: no area line")))?;
        if s.len() < 7 {
            return Err(corrupt(format!("subimage {k}: {} numbers, not 7", s.len())));
        }
        let (x0, y1, x1, y0, ybin, xbin) = (s[1], s[2], s[3], s[4], s[5], s[6]);
        if xbin < 1 || ybin < 1 || x1 < x0 || y1 < y0 {
            return Err(corrupt(format!("subimage {k}: area {x0}..{x1} x {y0}..{y1}, binning {xbin} x {ybin}")));
        }
        let (width, height) = (((1 + x1 - x0) / xbin) as u64, ((1 + y1 - y0) / ybin) as u64);
        subimages.push(Subimage { x0, y1, x1, y0, ybin, xbin, width, height });
        j = next;
    }
    let width = subimages[0].width;
    if let Some(s) = subimages.iter().find(|s| s.width != width) {
        return Err(Error::new(ErrorKind::Unsupported, format!(
            "subimages of different widths ({width} and {}): not read yet", s.width)));
    }
    let height: u64 = subimages.iter().map(|s| s.height).sum();
    if width * height != length {
        return Err(corrupt(format!("a frame of {length} values, but its subimages hold {width} x {height}")));
    }
    while matches!(b.get(j), Some(b' ' | b'\n')) {
        j += 1;
    }
    let mut timestamps = Vec::new();
    for k in 0..frames {
        let (t, next) = int_line(&b, j, 64).filter(|(t, _)| t.len() == 1)
            .ok_or_else(|| corrupt(format!("frame {k}: no timestamp line")))?;
        timestamps.push(t[0]);
        j = next;
    }
    // the flag of newer files: a line "0", or "1" and one more line of digits per frame
    if let Some((f, next)) = int_line(&b, j, 32).filter(|(f, _)| f.len() == 1 && (f[0] == 0 || f[0] == 1)) {
        let mut k = next;
        let mut ok = true;
        if f[0] == 1 {
            for _ in 0..frames {
                match int_line(&b, k, 64).filter(|(v, _)| v.len() == 1) {
                    Some((_, n)) => k = n,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
        }
        if ok {
            j = k;
        }
    }
    let need = j as u64 + 4 * total;
    if need > size {
        return Err(Error::new(ErrorKind::Truncated, format!(
            "{frames} frames of {length} float32 values from byte {j} need {need} bytes, the file has {size}")));
    }
    Ok(Sif { path: path.to_path_buf(), facts, axes, frames, subimages, width, height, timestamps, offset: j as u64 })
}

impl Sif {
    /// Bytes of one frame.
    pub fn frame_bytes(&self) -> u64 {
        4 * self.width * self.height
    }

    /// Frames `t0..t1` into `out` (float32, native order: exactly their bytes).
    pub fn read(&self, t0: u64, t1: u64, out: &mut [u8]) -> Result<()> {
        if t0 >= t1 || t1 > self.frames {
            return Err(corrupt(format!("frames {t0}..{t1} of {}", self.frames)));
        }
        if out.len() as u64 != (t1 - t0) * self.frame_bytes() {
            return Err(corrupt("read: the output does not hold the frames asked for"));
        }
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(&self.path).map_err(|e| io(&self.path, e))?;
        f.seek(SeekFrom::Start(self.offset + t0 * self.frame_bytes())).map_err(|e| io(&self.path, e))?;
        f.read_exact(out).map_err(|e| io(&self.path, e))?;
        if cfg!(target_endian = "big") {
            crate::swap::swap_units(out, 4);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(version: u32, frames: usize, subs: &[(i64, i64, i64, i64, i64, i64)], flag: &str, values: &[f32]) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        b.extend_from_slice(b"65538 1\n");
        // as in the samples: a space after a number, then raw bytes each followed by a space
        b.extend_from_slice(format!("{version} 0 0 1 1540956289 -60.5 ").as_bytes());
        b.extend_from_slice(b"\x00 \x00 \x00 \x02 \x00 ");
        b.extend_from_slice(b"0 0.1 0.25 0.3 5 ");
        b.extend_from_slice(b"\x00 ");
        b.extend_from_slice(b"0.5 1e-06 0 1 0 0 0\nDU888_BV\n1024 255\n7\nraw.sif\n");
        b.extend_from_slice(b"65538 0\n13\n13\n10\nWavelength6\nCounts12\nPixel number");
        let w = (1 + subs[0].2 - subs[0].0) / subs[0].5;
        let h: i64 = subs.iter().map(|s| (1 + s.1 - s.3) / s.4).sum();
        let length = (w * h) as usize;
        b.extend_from_slice(format!("65541 1 {h} {w} 1 {frames} {} {} {length}\n", subs.len(), frames * length).as_bytes());
        for s in subs {
            b.extend_from_slice(format!("65538 {} {} {} {} {} {} 0\n", s.0, s.1, s.2, s.3, s.4, s.5).as_bytes());
        }
        for k in 0..frames {
            b.extend_from_slice(format!("         {}\n", 1000 * k).as_bytes());
        }
        b.extend_from_slice(flag.as_bytes());
        for v in values {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(b"trailing data that is not read");
        b
    }

    fn roundtrip(name: &str, version: u32, frames: usize, subs: &[(i64, i64, i64, i64, i64, i64)], flag: &str) {
        let w = ((1 + subs[0].2 - subs[0].0) / subs[0].5) as usize;
        let h: usize = subs.iter().map(|s| ((1 + s.1 - s.3) / s.4) as usize).sum();
        let values: Vec<f32> = (0..frames * w * h).map(|i| i as f32 * 0.5 - 3.0).collect();
        let dir = std::env::temp_dir().join(format!("sif-test-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.sif");
        std::fs::write(&path, file(version, frames, subs, flag, &values)).unwrap();
        let s = open(&path).unwrap();
        assert_eq!((s.frames as usize, s.width as usize, s.height as usize), (frames, w, h));
        assert_eq!(s.axes[0], "Wavelength");
        assert_eq!(s.facts.version, Some(version as i64));
        assert_eq!(s.facts.exposure_time, Some(0.1));
        assert_eq!(s.facts.accumulated_cycles, Some(5));
        assert_eq!(s.facts.pixel_readout_time, Some(1e-6));
        assert_eq!(s.timestamps.len(), frames);
        let mut out = vec![0u8; frames * s.frame_bytes() as usize];
        s.read(0, frames as u64, &mut out).unwrap();
        let got: Vec<f32> = out.as_chunks::<4>().0.iter().map(|c| f32::from_ne_bytes(*c)).collect();
        assert_eq!(got, values);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn frames_subimages_binning_and_both_flags() {
        roundtrip("spectrum", 65567, 1, &[(1, 600, 1024, 400, 201, 1)], "0\n");
        roundtrip("kinetic", 65567, 3, &[(1, 8, 16, 1, 1, 1)], "1\n 11\n 12\n 13\n");
        roundtrip("binned", 65564, 2, &[(1, 16, 16, 1, 2, 2)], "");
        roundtrip("tracks", 65559, 2, &[(1, 4, 12, 1, 1, 1), (1, 10, 12, 7, 2, 1)], "");
    }

    #[test]
    fn a_short_file_is_refused() {
        let dir = std::env::temp_dir().join(format!("sif-test-{}-short", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.sif");
        let b = file(65567, 2, &[(1, 8, 16, 1, 1, 1)], "0\n", &[1.0; 100]);
        std::fs::write(&path, &b[..b.len() - 40]).unwrap();
        assert!(open(&path).is_err());
        std::fs::remove_dir_all(&dir).ok();
        assert!(!is_sif(b"Andor Technology"));
    }
}
