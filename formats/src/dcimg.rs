//! Hamamatsu DCIMG files (`.dcimg`: camera frame streams), read in Rust only (new
//! format). The layout follows lens-biophotonics' dcimg (MIT), itself gathered from
//! StuartLittlefair's dcimg, hamamatsuOrcaTools and Python Microscopy (the format is not
//! published).
//!
//! - **Header:** `DCIMG`, a format version (7: the old layout; 0x1000000 and 0x2000000:
//!   the new one), the session header after the file header: frames, bytes per pixel
//!   (1 or 2), width, height, bytes per row and per frame, where the data starts; the new
//!   layout adds a footer after each frame and the crop / binning of the sensor.
//! - **The first 4 pixels:** many cameras overwrite the first 4 pixels (8 bytes) of one
//!   line of each frame with a time stamp and keep their values elsewhere: in the session
//!   footer (old layout) or in each frame's footer (new). The values kept are put back,
//!   as the reference does: line `4px_offset_in_frame / bytes_per_row` (old), line 0
//!   (version 0x2000000), else line (1023 - y0) / binning, y0 and the binning from the
//!   sensor crop record (not always where the reference reads it: `crop_record`).

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::text::quoted;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

pub fn is_dcimg(head: &[u8]) -> bool {
    head.starts_with(b"DCIMG\0")
}

#[derive(Debug)]
pub struct Dcimg {
    pub path: PathBuf,
    pub version: u32,
    pub frames: u64,
    pub width: u64,
    pub height: u64,
    pub item: usize,
    /// where frame 0 starts, the bytes from one frame to the next, from one row to the next
    pub data: u64,
    pub frame_stride: u64,
    pub row_stride: u64,
    pub x0: u64,
    pub y0: u64,
    pub binning: u64,
    /// the line whose first pixels were overwritten, and where each frame's kept values
    /// are: (position of frame 0's, stride) -- None without them
    pub fix: Option<(u64, u64, u64, usize)>,
    /// what the reader could not do as the file asks
    pub warnings: Vec<String>,
}

fn u16at(b: &[u8], o: usize) -> u64 {
    u16::from_le_bytes([b[o], b[o + 1]]) as u64
}

fn u32at(b: &[u8], o: usize) -> u64 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as u64
}

fn u64at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

/// The new layout's crop record (x0, width, y0, height of the sensor area, u16 each):
/// at byte 712 of the session header (the reference's place), else the one record there
/// whose width and height are the frame's times one binning (1, 2 or 4): the OME samples
/// hold it at 680 or 688. (x0, y0, binning), or None.
fn crop_record(s: &[u8], width: u64, height: u64) -> Option<(u64, u64, u64)> {
    let fits = |i: usize| -> Option<(u64, u64, u64)> {
        let r = s.get(i..i + 8)?;
        let (a, b, c, d) = (u16at(r, 0), u16at(r, 2), u16at(r, 4), u16at(r, 6));
        [1u64, 2, 4].into_iter().find(|&k| b == width * k && d == height * k && a + b <= 8192 && c + d <= 8192)
            .map(|k| (a, c, k))
    };
    if let Some(c) = fits(712) {
        return Some(c);
    }
    let found: Vec<_> = (128..s.len().saturating_sub(8)).step_by(2).filter_map(fits).collect();
    (found.len() == 1).then(|| found[0])
}

pub fn open(path: &Path) -> Result<Dcimg> {
    use std::io::{Read, Seek, SeekFrom};
    let at = quoted(path);
    let mut f = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let len = f.metadata().map_err(|e| io(path, e))?.len();
    let mut read_at = |pos: u64, n: usize| -> Result<Vec<u8>> {
        f.seek(SeekFrom::Start(pos)).map_err(|e| io(path, e))?;
        let mut b = vec![0u8; n];
        f.read_exact(&mut b).map_err(|_| corrupt(format!("{at}: {n} bytes at byte {pos} are past the end of the file")))?;
        Ok(b)
    };
    let h = read_at(0, 0x48)?;
    if !is_dcimg(&h) {
        return Err(corrupt(format!("{at}: not a DCIMG file")));
    }
    let version = u32at(&h, 8) as u32;
    let header_size = u32at(&h, 0x28);
    let new = match version {
        0x7 => false,
        0x1000000 | 0x2000000 => true,
        v => return Err(unsupported(format!("{at}: DCIMG format version {v:#x}"))),
    };
    let s = read_at(header_size, if new { 1024 } else { 80 })?;
    let (frames, item, width, height, row, img, off) = if new {
        (u32at(&s, 60), u32at(&s, 64), u32at(&s, 72), u32at(&s, 76), u32at(&s, 80), u32at(&s, 84), u64at(&s, 96))
    } else {
        (u32at(&s, 32), u32at(&s, 36), u32at(&s, 44), u32at(&s, 52), u32at(&s, 48), u32at(&s, 56), u32at(&s, 68))
    };
    if item != 1 && item != 2 {
        return Err(unsupported(format!("{at}: DCIMG with {item} bytes per pixel")));
    }
    if width == 0 || height == 0 || img != row * height || row < width * item {
        return Err(corrupt(format!("{at}: DCIMG frames of {width} x {height}, {row} bytes per row, {img} per frame")));
    }
    let data = header_size + off;
    let (mut x0, mut y0, mut binning) = (0, 0, 1);
    let mut warnings = Vec::new();
    let (frame_stride, fix) = if new {
        let footer = u32at(&s, 124);
        let crop = crop_record(&s, width, height);
        if let Some((cx, cy, k)) = crop {
            (x0, y0, binning) = (cx, cy, k);
        }
        let has = footer >= 512 || footer == 32;
        let line = if version == 0x2000000 {
            Some(0)
        } else {
            crop.map(|_| (1023u64.saturating_sub(y0)) / binning)
        };
        let fix = match (has, line) {
            (true, Some(l)) => Some((l, data + img + 12, img + footer, 8 / item as usize)),
            (true, None) => {
                warnings.push(format!("{at}: the camera overwrote the first pixels of one line of each frame, but \
                                       the file's crop record was not found: they are read as stored"));
                None
            }
            _ => None,
        };
        (img + footer, fix)
    } else {
        let session_data = u64at(&s, 72);
        let foot_at = header_size + session_data;
        let foot = read_at(foot_at, 48)?;
        let second = foot_at + u64at(&foot, 8);
        let footer_size = u32at(&foot, 40);
        let f2 = read_at(second, 112)?;
        let (off4, in_frame) = (u64at(&f2, 88), u32at(&f2, 100));
        let has = footer_size == off4 + 8 * frames;
        (img, has.then_some((in_frame / row, foot_at + off4, 4 * item, 4)))
    };
    let need = data + frame_stride * frames.saturating_sub(1) + img;
    if frames == 0 || need > len {
        return Err(corrupt(format!("{at}: {frames} DCIMG frames need {need} bytes, the file has {len}")));
    }
    let fix = fix.filter(|f| f.0 < height);
    Ok(Dcimg { path: path.to_path_buf(), version, frames, width, height, item: item as usize, data, frame_stride,
               row_stride: row, x0, y0, binning, fix, warnings })
}

impl Dcimg {
    /// Rows `y0..y1` of frame `t` into `out` ((y1 - y0) * width pixels, native order),
    /// the overwritten first pixels put back.
    pub fn read(&self, t: u64, y0: u64, y1: u64, out: &mut [u8]) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        if t >= self.frames || y0 >= y1 || y1 > self.height {
            return Err(corrupt(format!("DCIMG: rows {y0}..{y1} of frame {t} ({} x {} frames)", self.height, self.frames)));
        }
        let row = self.width as usize * self.item;
        if out.len() != (y1 - y0) as usize * row {
            return Err(corrupt(format!("DCIMG: an output of {} bytes for {} rows", out.len(), y1 - y0)));
        }
        let mut f = std::fs::File::open(&self.path).map_err(|e| io(&self.path, e))?;
        let start = self.data + t * self.frame_stride + y0 * self.row_stride;
        f.seek(SeekFrom::Start(start)).map_err(|e| io(&self.path, e))?;
        if self.row_stride as usize == row {
            f.read_exact(out).map_err(|e| io(&self.path, e))?;
        } else {
            let mut buf = vec![0u8; self.row_stride as usize * (y1 - y0) as usize];
            let n = buf.len() - (self.row_stride as usize - row);       // the last row's padding not read
            f.read_exact(&mut buf[..n]).map_err(|e| io(&self.path, e))?;
            for (k, o) in out.chunks_exact_mut(row).enumerate() {
                o.copy_from_slice(&buf[k * self.row_stride as usize..k * self.row_stride as usize + row]);
            }
        }
        if let Some((line, first, stride, n)) = self.fix {
            if (y0..y1).contains(&line) {
                let bytes = (n * self.item).min(row);
                f.seek(SeekFrom::Start(first + t * stride)).map_err(|e| io(&self.path, e))?;
                let at = (line - y0) as usize * row;
                f.read_exact(&mut out[at..at + bytes]).map_err(|e| io(&self.path, e))?;
            }
        }
        if self.item > 1 && cfg!(target_endian = "big") {
            for v in out.chunks_exact_mut(self.item) {
                v.reverse();
            }
        }
        Ok(())
    }
}
