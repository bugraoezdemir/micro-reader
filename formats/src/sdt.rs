//! Becker & Hickl SDT files (`.sdt`: TCSPC / FLIM photon-count histograms), read in Rust
//! only (new format). The layout follows Christoph Gohlke's sdtfile (BSD-3).
//!
//! - **File:** a 42-byte header (block offsets and counts), an info text (its ID: "SPC
//!   Setup & Data File", "SPC FCS Data File", "SPC DLL Data File"), a setup block, the
//!   measurement descriptions and a chain of data blocks.
//! - **Data blocks:** u16, u32 or f64 counts, raw or a ZIP archive's first member
//!   (deflate); LZ4 blocks are refused. Image blocks hold (y, x, bins), bins fastest,
//!   sized by the description's `scan_x` / `scan_y` or `image_x` / `image_y` and
//!   `adc_re`. Other blocks (single decays, FCS, MCS) are left out.
//! - **Bins:** the time of bin k is k * `tac_r` / (`tac_g` * `adc_re`) seconds.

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

const IDS: [&str; 4] = ["SPC Setup & Data File", "SPC FCS Data File", "SPC DLL Data File", "SPC Setup Script File"];

/// Whether `head` starts an SDT file: a header whose checksum or validity word says so,
/// and whose info text (inside `head` when it is long enough) has an SPC ID.
pub fn is_sdt(head: &[u8]) -> bool {
    if head.len() < 42 {
        return false;
    }
    let u16at = |at: usize| u16::from_le_bytes([head[at], head[at + 1]]);
    let (valid, chksum) = (u16at(32), u16at(40));
    if valid != 0x5555 && chksum != 0x55AA && chksum != 0xAA55 {
        return false;
    }
    let info = i32::from_le_bytes(head[2..6].try_into().unwrap()) as usize;
    let n = i16::from_le_bytes([head[6], head[7]]) as usize;
    match head.get(info..info + n) {
        Some(t) => {
            let t = String::from_utf8_lossy(t);
            IDS.iter().any(|id| t.contains(id))
        }
        None => true,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Coding {
    Raw,
    /// a ZIP archive's first member, deflated (`true`) or stored
    Zip(bool),
}

/// One data block holding an image of histograms.
#[derive(Debug, Clone)]
pub struct Block {
    pub number: usize,
    pub measurement: usize,
    pub dtype: &'static str,
    pub item: usize,
    pub coding: Coding,
    /// where the stored data starts (a ZIP member's data) and how many stored bytes
    pub offset: u64,
    pub stored: u64,
    /// the decoded bytes
    pub length: u64,
    pub height: u64,
    pub width: u64,
    pub bins: u64,
    pub contents: &'static str,
}

/// A measurement description's facts.
#[derive(Debug, Clone, Default)]
pub struct Measurement {
    pub tac_r: f32,
    pub tac_g: i16,
    pub adc_re: i16,
    pub pix_time: f32,
    pub mod_type: String,
    pub date: String,
    pub time: String,
}

#[derive(Debug)]
pub struct Sdt {
    pub path: PathBuf,
    pub revision: i16,
    pub info: String,
    pub measurements: Vec<Measurement>,
    pub blocks: Vec<Block>,
    /// blocks left out, why
    pub skipped: Vec<String>,
}

fn contents_of(t: u16) -> &'static str {
    match t & 0xF0 {
        0x00 => "DECAY_BLOCK",
        0x10 => "PAGE_BLOCK",
        0x20 => "FCS_BLOCK",
        0x30 => "FIDA_BLOCK",
        0x40 => "FILDA_BLOCK",
        0x50 => "MCS_BLOCK",
        0x60 => "IMG_BLOCK",
        0x70 => "MCSTA_BLOCK",
        0x80 => "IMG_MCS_BLOCK",
        0x90 => "MOM_BLOCK",
        0xA0 => "IMG_INT_BLOCK",
        0xB0 => "IMG_WF_BLOCK",
        0xC0 => "IMG_LIFE_BLOCK",
        _ => "UNKNOWN_BLOCK",
    }
}

fn text(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    b[..end].iter().map(|&c| c as char).collect::<String>().trim().to_string()
}

pub fn open(path: &Path) -> Result<Sdt> {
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
    let h = read_at(0, 42)?;
    let i16at = |b: &[u8], o: usize| i16::from_le_bytes([b[o], b[o + 1]]);
    let u16at = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
    let i32at = |b: &[u8], o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let u32at = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let f32at = |b: &[u8], o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    if u16at(&h, 32) != 0x5555 && !matches!(u16at(&h, 40), 0x55AA | 0xAA55) {
        return Err(corrupt(format!("{at}: not an SDT file (its header is not valid)")));
    }
    let revision = i16at(&h, 0);
    let info = read_at(i32at(&h, 2) as u64, i16at(&h, 6).max(0) as usize)?;
    let info: String = info.iter().map(|&c| c as char).collect::<String>().replace("\r\n", "\n");
    if !IDS.iter().any(|id| info.contains(id)) {
        return Err(unsupported(format!("{at}: an SDT file of another kind (its info names no SPC data file)")));
    }
    let mut nblocks = i16at(&h, 18) as i64;
    if nblocks == 0x7FFF {
        nblocks = u32at(&h, 34) as i64;
    }
    if nblocks < 0 {
        return Err(corrupt(format!("{at}: {nblocks} data blocks")));
    }
    let (mi_offs, mi_n, mi_len) = (i32at(&h, 24) as u64, i16at(&h, 28).max(0) as usize, i16at(&h, 30).max(0) as usize);
    let mut measurements = Vec::new();
    // the raw descriptions, for the fields the blocks' shapes need
    let mut raws = Vec::new();
    for k in 0..mi_n {
        let b = read_at(mi_offs + (k * mi_len) as u64, mi_len)?;
        let field = |o: usize, n: usize| b.get(o..o + n);
        let m = Measurement {
            time: field(0, 9).map(text).unwrap_or_default(),
            date: field(9, 11).map(text).unwrap_or_default(),
            mod_type: field(117, 16).map(text).unwrap_or_default(),
            tac_r: field(64, 4).map(|_| f32at(&b, 64)).unwrap_or(0.0),
            tac_g: field(68, 2).map(|_| i16at(&b, 68)).unwrap_or(0),
            adc_re: field(82, 2).map(|_| i16at(&b, 82)).unwrap_or(0),
            pix_time: field(165, 4).map(|_| f32at(&b, 165)).unwrap_or(0.0),
        };
        measurements.push(m);
        raws.push(b);
    }
    let rev15 = revision & 0xF >= 15;
    let (mut blocks, mut skipped) = (Vec::new(), Vec::new());
    let mut offset = i32at(&h, 14) as u64;
    for number in 0..nblocks as usize {
        let b = read_at(offset, 22)?;
        let (data, next, btype, meas, length) = if rev15 {
            (u32at(&b, 2) as u64 | (b[0] as u64) << 32, u32at(&b, 6) as u64 | (b[1] as u64) << 32,
             u16at(&b, 10), i16at(&b, 12), u32at(&b, 18) as u64)
        } else {
            (i32at(&b, 2) as u32 as u64, i32at(&b, 6) as u32 as u64, u16at(&b, 10), i16at(&b, 12), u32at(&b, 18) as u64)
        };
        if meas < 0 || meas as usize >= measurements.len() {
            return Err(corrupt(format!("{at}: data block {number} names measurement {meas} of {}", measurements.len())));
        }
        let contents = contents_of(btype);
        let (dtype, item) = match btype & 0xF00 {
            0x000 => ("u2", 2),
            0x100 => ("u4", 4),
            0x200 => ("f8", 8),
            _ => ("u2", 2),
        };
        let raw = &raws[meas as usize];
        let i32f = |o: usize| raw.get(o..o + 4).map(|_| i32at(raw, o) as i64).unwrap_or(0);
        let adc = match measurements[meas as usize].adc_re { 0 => 65536, a => a as i64 };
        let n = (length / item as u64) as i64;
        let (scan, image) = ((i32f(177), i32f(173)), (i32f(313), i32f(309)));
        let shape = [scan, image].into_iter().find(|&(y, x)| y > 0 && x > 0 && y * x * adc == n);
        let keep = matches!(contents, "IMG_BLOCK" | "PAGE_BLOCK" | "IMG_MCS_BLOCK" | "DECAY_BLOCK");
        let (height, width) = match (shape, keep) {
            (Some(s), true) => s,
            _ => {
                skipped.push(format!("{at}: data block {number} ({contents}, {n} values) is not an image of histograms"));
                offset = next;
                continue;
            }
        };
        if btype & 0x4000 != 0 {
            skipped.push(format!("{at}: data block {number} is LZ4-compressed, which is not read yet"));
            offset = next;
            continue;
        }
        let (coding, start, stored) = if btype & 0x1000 != 0 {
            let z = read_at(data, 30)?;
            if &z[..4] != b"PK\x03\x04" {
                return Err(corrupt(format!("{at}: data block {number} is marked ZIP but holds no ZIP member")));
            }
            let method = u16at(&z, 8);
            if method != 8 && method != 0 {
                return Err(unsupported(format!("{at}: data block {number}: ZIP method {method}")));
            }
            let start = data + 30 + u16at(&z, 26) as u64 + u16at(&z, 28) as u64;
            let end = if next > start { next } else { len };
            (Coding::Zip(method == 8), start, end - start)
        } else {
            (Coding::Raw, data, length)
        };
        if start + if coding == Coding::Raw { stored } else { 0 } > len {
            return Err(corrupt(format!("{at}: data block {number} needs {stored} bytes from byte {start}, the file has {len}")));
        }
        blocks.push(Block { number, measurement: meas as usize, dtype, item, coding, offset: start, stored, length,
                            height: height as u64, width: width as u64, bins: adc as u64, contents });
        offset = next;
    }
    if blocks.is_empty() {
        return Err(match skipped.first() {
            Some(m) => unsupported(m.clone()),
            None => corrupt(format!("{at}: an SDT file without data blocks")),
        });
    }
    Ok(Sdt { path: path.to_path_buf(), revision, info, measurements, blocks, skipped })
}

impl Sdt {
    /// The time step of block `k`'s bins in seconds (0: not given).
    pub fn bin_time(&self, k: usize) -> f64 {
        let m = &self.measurements[self.blocks[k].measurement];
        let adc = if m.adc_re == 0 { 65536.0 } else { m.adc_re as f64 };
        if m.tac_g == 0 {
            0.0
        } else {
            m.tac_r as f64 / (m.tac_g as f64 * adc)
        }
    }

    /// Bins `b0..b1` of block `k` into `out`: (b1 - b0, height, width) values, native
    /// order. One pass over the block (a compressed block is decoded as a stream).
    pub fn read_bins(&self, k: usize, b0: u64, b1: u64, out: &mut [u8]) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let blk = self.blocks.get(k).ok_or_else(|| corrupt(format!("SDT: no block {k}")))?;
        let at = quoted(&self.path);
        let (pixels, bins, item) = (blk.height * blk.width, blk.bins, blk.item);
        if b0 >= b1 || b1 > bins {
            return Err(corrupt(format!("SDT: bins {b0}..{b1} of {bins}")));
        }
        let nb = (b1 - b0) as usize;
        if out.len() != nb * pixels as usize * item {
            return Err(corrupt(format!("SDT: an output of {} bytes for {nb} bins of {pixels} pixels", out.len())));
        }
        out.fill(0);
        let mut f = std::fs::File::open(&self.path).map_err(|e| io(&self.path, e))?;
        f.seek(SeekFrom::Start(blk.offset)).map_err(|e| io(&self.path, e))?;
        let curve = (bins as usize) * item;
        let total = (pixels as usize) * curve;
        // scatter decoded bytes [pos, pos + piece.len()) into the bins wanted
        let mut pos = 0usize;
        let mut scatter = |piece: &[u8], pos: &mut usize| {
            let mut i = 0;
            while i < piece.len() {
                let p = (*pos + i) / curve;
                let within = (*pos + i) % curve;
                let take = (curve - within).min(piece.len() - i);
                let (lo, hi) = (b0 as usize * item, b1 as usize * item);
                let (s, e) = (within.max(lo), (within + take).min(hi));
                if s < e && p < pixels as usize {
                    for (j, v) in piece[i + s - within..i + e - within].chunks_exact(item).enumerate() {
                        let bin = (s - lo) / item + j;
                        let o = (bin * pixels as usize + p) * item;
                        out[o..o + item].copy_from_slice(v);
                    }
                }
                i += take;
            }
            *pos += piece.len();
        };
        const PIECE: usize = 1 << 20;
        let mut buf = vec![0u8; PIECE];
        match blk.coding {
            Coding::Raw | Coding::Zip(false) => {
                let mut left = total.min(blk.stored as usize);
                while left > 0 {
                    let n = left.min(PIECE);
                    f.read_exact(&mut buf[..n]).map_err(|_| corrupt(format!("{at}: data block {} ends early", blk.number)))?;
                    scatter(&buf[..n], &mut pos);
                    left -= n;
                }
            }
            Coding::Zip(true) => {
                use miniz_oxide::inflate::stream::{inflate, InflateState};
                use miniz_oxide::{DataFormat, MZFlush, MZStatus};
                let mut state = InflateState::new_boxed(DataFormat::Raw);
                let mut decoded = vec![0u8; PIECE];
                let mut left = blk.stored as usize;
                'outer: while left > 0 && pos < total {
                    let n = left.min(PIECE);
                    f.read_exact(&mut buf[..n]).map_err(|e| io(&self.path, e))?;
                    left -= n;
                    let mut used = 0;
                    while used < n {
                        let r = inflate(&mut state, &buf[used..n], &mut decoded, MZFlush::None);
                        used += r.bytes_consumed;
                        let w = r.bytes_written.min(total - pos);
                        scatter(&decoded[..w], &mut pos);
                        match r.status {
                            Ok(MZStatus::StreamEnd) => break 'outer,
                            Ok(_) if r.bytes_consumed == 0 && r.bytes_written == 0 => break,
                            Ok(_) => {}
                            Err(e) => return Err(corrupt(format!("{at}: data block {}: deflate: {e:?}", blk.number))),
                        }
                        if pos >= total {
                            break 'outer;
                        }
                    }
                }
            }
        }
        if item > 1 && cfg!(target_endian = "big") {
            for v in out.chunks_exact_mut(item) {
                v.reverse();
            }
        }
        Ok(())
    }
}
