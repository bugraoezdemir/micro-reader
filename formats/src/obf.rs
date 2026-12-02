//! Abberior / Imspector OBF files (`.obf`, and `.msr` files in OBF form), read in Rust
//! only (new format). The layout follows Bio-Formats' OBFReader (BSD) and Imspector's
//! file-format documentation.
//!
//! - **File:** `OMAS_BF\n\xff\xff`, its version, the first stack's position, a
//!   description; from version 2 the position of the file's key / value metadata.
//! - **Stacks:** `OMAS_BF_STACK\n\xff\xff`, a chain (each names the next). Each holds up
//!   to 15 dimensions (the first fastest), their sizes, lengths and offsets, a sample type
//!   and zlib compression or none; from stack version 1 a footer after its data holds the
//!   dimension labels and units; version 3 adds flush points (points the compressed
//!   stream can be entered at, every `flush_block` decoded bytes), version 6 the samples
//!   written and the chunk table (the stored stream's pieces and where in the file they
//!   are).
//! - **Axes:** by the dimension labels: X, Y, Z, T as they end, C / Channel, SPCM...
//!   (lifetime bins: refused for now). X and Y must be the first two dimensions. Other
//!   labels of dimensions of more than one sample are refused.
//! - **Values:** samples not written (an acquisition stopped early) read as 0.
//! - **Pixel size:** length / size per dimension in its SI unit (metres, seconds).

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::text::quoted;
use crate::units;

pub const MAGIC: &[u8] = b"OMAS_BF\n\xff\xff";
const STACK_MAGIC: &[u8] = b"OMAS_BF_STACK\n\xff\xff";
const MAX_DIMS: usize = 15;
const SI_SIZE: usize = 80;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

pub fn is_obf(head: &[u8]) -> bool {
    head.starts_with(MAGIC)
}

/// One stack (an image).
#[derive(Debug)]
pub struct Stack {
    pub version: u32,
    pub name: String,
    pub description: String,
    /// per dimension, first fastest
    pub sizes: Vec<u64>,
    pub lengths: Vec<f64>,
    pub offsets: Vec<f64>,
    pub labels: Vec<String>,
    /// the axis letter of each dimension ('x', 'y', 'z', 't', 'c', 'l' lifetime)
    pub axes: Vec<char>,
    /// per dimension: its SI unit ("meter" / "second") and scale factor, when it has one
    pub units: Vec<Option<(&'static str, f64)>>,
    pub dtype: &'static str,
    pub item: usize,
    pub compressed: bool,
    /// where the stored stream starts (chunk file positions count from here)
    pub position: u64,
    /// the stored stream's bytes (contiguous stacks)
    pub stored: u64,
    pub samples_written: u64,
    pub flush_points: Vec<u64>,
    pub flush_block: u64,
    /// (logical start in the stored stream, file position relative to `position`)
    pub chunks: Vec<(u64, u64)>,
    whole: OnceLock<Vec<u8>>,
}

#[derive(Debug)]
pub struct Obf {
    pub path: PathBuf,
    pub version: u32,
    pub description: String,
    /// the file's key / value metadata (version 2), the values' lengths only for big ones
    pub keys: Vec<String>,
    pub stacks: Vec<Stack>,
    /// the stacks left out, why
    pub skipped: Vec<String>,
}

struct R<'a> {
    f: &'a mut std::fs::File,
    path: &'a Path,
}

impl R<'_> {
    fn at(&mut self, pos: u64, n: usize) -> Result<Vec<u8>> {
        use std::io::{Read, Seek, SeekFrom};
        self.f.seek(SeekFrom::Start(pos)).map_err(|e| io(self.path, e))?;
        let mut b = vec![0u8; n];
        self.f.read_exact(&mut b).map_err(|e| io(self.path, e))?;
        Ok(b)
    }
}

fn u32le(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn u64le(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

fn f64le(b: &[u8], at: usize) -> f64 {
    f64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

fn sample_type(code: u32) -> Option<(&'static str, usize)> {
    Some(match code {
        0x01 => ("u1", 1),
        0x02 => ("i1", 1),
        0x04 => ("u2", 2),
        0x08 => ("i2", 2),
        0x10 => ("u4", 4),
        0x20 => ("i4", 4),
        0x40 => ("f4", 4),
        0x80 => ("f8", 8),
        _ => return None,
    })
}

/// A dimension's axis by its label.
fn axis_of(label: &str, k: usize, first_label: &str) -> Option<char> {
    let l = label.trim();
    if l.starts_with("SPCM") {
        return Some('l');
    }
    // a lifetime histogram first: the next two dimensions are x and y (Bio-Formats' rule)
    if first_label.starts_with("SPCM") && (k == 1 || k == 2) {
        return Some(if k == 1 { 'x' } else { 'y' });
    }
    let up = l.to_ascii_uppercase();
    if up.ends_with('X') {
        Some('x')
    } else if up.ends_with('Y') {
        Some('y')
    } else if up.ends_with('Z') {
        Some('z')
    } else if up.ends_with('T') || up == "TIME" {
        Some('t')
    } else if up == "C" || up.starts_with("CHANNEL") {
        Some('c')
    } else {
        None
    }
}

/// An SI unit structure (9 exponents as numerator / denominator, then a scale factor):
/// metres or seconds to the first power, else None.
fn si_unit(b: &[u8]) -> Option<(&'static str, f64)> {
    let e: Vec<(i32, i32)> = (0..9).map(|k| (u32le(b, 8 * k) as i32, u32le(b, 8 * k + 4) as i32)).collect();
    let scale = f64le(b, 72);
    let one = |k: usize| e.iter().enumerate().all(|(j, &(n, d))| if j == k { n == d && d != 0 } else { n == 0 });
    let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    if one(0) {
        Some(("meter", scale))
    } else if one(2) {
        Some(("second", scale))
    } else {
        None
    }
}

/// The stack at `pos` (Err inside: one micro-reader does not read) and the next one's position.
fn read_stack(r: &mut R, pos: u64, at: &str) -> Result<(Result<Stack>, u64)> {
    let h = r.at(pos, 368).map_err(|_| corrupt(format!("{at}: the stack at byte {pos} is past the end of the file")))?;
    if !h.starts_with(STACK_MAGIC) {
        return Err(corrupt(format!("{at}: no stack at byte {pos} (no OMAS_BF_STACK)")));
    }
    let version = u32le(&h, 16);
    let rank = u32le(&h, 20) as usize;
    if rank == 0 || rank > MAX_DIMS {
        return Err(corrupt(format!("{at}: a stack of {rank} dimensions")));
    }
    let sizes: Vec<u64> = (0..rank).map(|k| u32le(&h, 24 + 4 * k) as u64).collect();
    let lengths: Vec<f64> = (0..rank).map(|k| f64le(&h, 84 + 8 * k)).collect();
    let offsets: Vec<f64> = (0..rank).map(|k| f64le(&h, 204 + 8 * k)).collect();
    let (code, compression) = (u32le(&h, 324), u32le(&h, 328));
    let (name_len, desc_len) = (u32le(&h, 336) as usize, u32le(&h, 340) as usize);
    let (stored, next) = (u64le(&h, 352), u64le(&h, 360));
    let (dtype, item) = sample_type(code).ok_or_else(|| unsupported(format!("{at}: OBF sample type {code:#x}")))?;
    if compression > 1 {
        return Err(unsupported(format!("{at}: OBF compression {compression}")));
    }
    let text = r.at(pos + 368, name_len + desc_len)?;
    let name = String::from_utf8_lossy(&text[..name_len]).trim().to_string();
    let description = String::from_utf8_lossy(&text[name_len..]).to_string();
    let position = pos + 368 + (name_len + desc_len) as u64;
    let mut samples_written: u64 = sizes.iter().product();
    let (mut labels, mut units) = (vec![String::new(); rank], vec![None; rank]);
    let (mut flush_points, mut flush_block, mut chunks) = (Vec::new(), 0u64, Vec::new());
    if version >= 1 {
        let footer = position + stored;
        let size = u32le(&r.at(footer, 4)?, 0) as usize;
        let fixed = r.at(footer, size.max(124))?;
        let steps_present: Vec<bool> = (0..rank).map(|k| u32le(&fixed, 4 + 4 * k) != 0).collect();
        let labels_present: Vec<bool> = (0..rank).map(|k| u32le(&fixed, 64 + 4 * k) != 0).collect();
        let (mut obsolete, mut nflush, mut tag_len, mut nchunks) = (0u64, 0u64, 0u64, 0u64);
        if version >= 3 {
            obsolete = u32le(&fixed, 124) as u64;
            for k in 0..rank {
                units[k] = si_unit(&fixed[128 + SI_SIZE * (k + 1)..128 + SI_SIZE * (k + 2)]);
            }
            let o = 128 + SI_SIZE * (MAX_DIMS + 1);
            nflush = u64le(&fixed, o);
            flush_block = u64le(&fixed, o + 8);
            if version >= 4 {
                tag_len = u64le(&fixed, o + 16);
            }
            if version >= 6 {
                // after tag dictionary length (8), stack end on disk (8), min version (4),
                // stack end used (8): samples written, chunk positions
                samples_written = u64le(&fixed, o + 16 + 28);
                nchunks = u64le(&fixed, o + 16 + 36);
            }
        }
        // what follows the fixed footer: labels, steps, step labels, the obsolete
        // metadata, flush points, the tag dictionary, the chunk table
        use std::io::{Read, Seek, SeekFrom};
        r.f.seek(SeekFrom::Start(footer + size as u64)).map_err(|e| io(r.path, e))?;
        let mut rd = std::io::BufReader::new(&mut *r.f);
        let u32r = |rd: &mut std::io::BufReader<&mut std::fs::File>| -> Result<u32> {
            let mut b = [0u8; 4];
            rd.read_exact(&mut b).map_err(|_| corrupt(format!("{at}: stack {name:?}: its footer ends early")))?;
            Ok(u32::from_le_bytes(b))
        };
        let skip = |rd: &mut std::io::BufReader<&mut std::fs::File>, n: u64| -> Result<()> {
            rd.seek_relative(n as i64).map_err(|_| corrupt(format!("{at}: its footer ends early")))
        };
        for label in labels.iter_mut() {
            let n = u32r(&mut rd)? as usize;
            let mut b = vec![0u8; n];
            rd.read_exact(&mut b).map_err(|_| corrupt(format!("{at}: stack {name:?}: its labels end early")))?;
            *label = String::from_utf8_lossy(&b).to_string();
        }
        for k in 0..rank {
            if steps_present[k] {
                skip(&mut rd, 8 * sizes[k])?;
            }
        }
        for k in 0..rank {
            if labels_present[k] {
                for _ in 0..sizes[k] {
                    let n = u32r(&mut rd)?;
                    skip(&mut rd, n as u64)?;
                }
            }
        }
        skip(&mut rd, obsolete)?;
        let u64r = |rd: &mut std::io::BufReader<&mut std::fs::File>| -> Result<u64> {
            let mut b = [0u8; 8];
            rd.read_exact(&mut b).map_err(|_| corrupt(format!("{at}: its flush points or chunks end early")))?;
            Ok(u64::from_le_bytes(b))
        };
        for _ in 0..nflush {
            flush_points.push(u64r(&mut rd)?);
        }
        skip(&mut rd, tag_len)?;
        if nchunks > 0 {
            chunks.push((0, 0));
            for _ in 0..nchunks {
                let l = u64r(&mut rd)?;
                let f = u64r(&mut rd)?;
                chunks.push((l, f));
            }
        }
    }
    let stack = |axes: Vec<char>| Stack { version, name: name.clone(), description: description.clone(), sizes: sizes.clone(),
        lengths: lengths.clone(), offsets: offsets.clone(), labels: labels.clone(), axes, units: units.clone(), dtype, item,
        compressed: compression == 1, position, stored, samples_written, flush_points: flush_points.clone(), flush_block,
        chunks: chunks.clone(), whole: OnceLock::new() };
    match stack_axes(&labels, &sizes, version, &name, at) {
        Ok(axes) => Ok((Ok(stack(axes)), next)),
        Err(e) => Ok((Err(e), next)),
    }
}

/// Each dimension's axis ('-': a dimension of one sample whose label says nothing).
fn stack_axes(labels: &[String], sizes: &[u64], version: u32, name: &str, at: &str) -> Result<Vec<char>> {
    let rank = labels.len();
    let first_label = labels[0].clone();
    let mut axes = Vec::with_capacity(rank);
    for k in 0..rank {
        let a = match axis_of(&labels[k], k, &first_label) {
            Some(a) => a,
            None if version == 0 => ['x', 'y', 'z', 'c', 't'].get(k).copied().ok_or_else(|| unsupported(format!("{at}: stack {name:?}: {rank} unlabelled dimensions")))?,
            None if sizes[k] == 1 => '-',
            None => return Err(unsupported(format!("{at}: stack {name:?}: dimension {k} ({:?}, {} samples) is not X, Y, Z, T, C or a lifetime", labels[k], sizes[k]))),
        };
        if a != '-' && axes.contains(&a) {
            return Err(unsupported(format!("{at}: stack {name:?}: two dimensions are {a} (labels {labels:?})")));
        }
        axes.push(a);
    }
    if axes.contains(&'l') {
        return Err(unsupported(format!("{at}: stack {name:?}: lifetime histograms (SPCM dimensions) are not read yet")));
    }
    if axes.first() != Some(&'x') || axes.get(1) != Some(&'y') {
        return Err(unsupported(format!("{at}: stack {name:?} does not start with its X and Y dimensions (labels {labels:?})")));
    }
    Ok(axes)
}

pub fn open(path: &Path) -> Result<Obf> {
    let at = quoted(path);
    let mut f = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let mut r = R { f: &mut f, path };
    let h = r.at(0, 26).map_err(|_| corrupt(format!("{at}: not an OBF file")))?;
    if !is_obf(&h) {
        return Err(corrupt(format!("{at}: not an OBF file (no OMAS_BF header)")));
    }
    let version = u32le(&h, 10);
    let mut pos = u64le(&h, 14);
    let dlen = u32le(&h, 22) as usize;
    let description = String::from_utf8_lossy(&r.at(26, dlen)?).to_string();
    let mut keys = Vec::new();
    if version >= 2 {
        let meta = u64le(&r.at(26 + dlen as u64, 8)?, 0);
        if meta > 0 {
            let mut p = meta;
            for _ in 0..10_000 {
                let Ok(n) = r.at(p, 4) else { break };
                let n = u32le(&n, 0) as u64;
                if n == 0 {
                    break;
                }
                let k = String::from_utf8_lossy(&r.at(p + 4, n as usize)?).to_string();
                let vn = u32le(&r.at(p + 4 + n, 4)?, 0) as u64;
                keys.push(k);
                p += 8 + n + vn;
            }
        }
    }
    let (mut stacks, mut skipped) = (Vec::new(), Vec::new());
    let mut seen = std::collections::HashSet::new();
    while pos != 0 {
        if !seen.insert(pos) {
            return Err(corrupt(format!("{at}: the stack chain loops at byte {pos}")));
        }
        let (s, next) = read_stack(&mut r, pos, &at)?;
        match s {
            Ok(s) => stacks.push(s),
            Err(e) if e.kind == ErrorKind::Unsupported => skipped.push(e.message),
            Err(e) => return Err(e),
        }
        pos = next;
    }
    if stacks.is_empty() {
        return Err(match skipped.first() {
            Some(m) => unsupported(m.clone()),
            None => corrupt(format!("{at}: an OBF file without stacks")),
        });
    }
    Ok(Obf { path: path.to_path_buf(), version, description, keys, stacks, skipped })
}

impl Stack {
    pub fn bytes(&self) -> u64 {
        self.sizes.iter().product::<u64>() * self.item as u64
    }

    /// Length / size per axis, in the dimension's unit (metres to micrometres).
    pub fn pixel_sizes(&self) -> Vec<(char, Quantity)> {
        let mut out = Vec::new();
        for k in 0..self.sizes.len() {
            let (a, n) = (self.axes[k], self.sizes[k]);
            if !matches!(a, 'x' | 'y' | 'z' | 't') || n < 1 {
                continue;
            }
            let Some((unit, scale)) = self.units[k] else { continue };
            let v = self.lengths[k].abs() * scale / n as f64;
            if let Some(q) = units::quantity_of(v, Some(unit), true, None) {
                out.push((a, q));
            }
        }
        out
    }

    /// The file position of stored-stream byte `logical`, and how many stored bytes
    /// follow it there (contiguous stacks: one piece).
    fn piece(&self, logical: u64) -> (u64, u64) {
        if self.chunks.is_empty() {
            return (self.position + logical, self.stored.saturating_sub(logical));
        }
        let k = self.chunks.partition_point(|c| c.0 <= logical) - 1;
        let (l, f) = self.chunks[k];
        let end = self.chunks.get(k + 1).map(|c| c.0).unwrap_or(u64::MAX);
        (self.position + f + (logical - l), end - logical)
    }

    /// `n` stored bytes from stored-stream byte `logical` (fewer at the file's end).
    fn stored_bytes(&self, file: &mut std::fs::File, path: &Path, mut logical: u64, n: usize) -> Result<Vec<u8>> {
        use std::io::{Seek, SeekFrom};
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let (at, avail) = self.piece(logical);
            let want = ((n - out.len()) as u64).min(avail) as usize;
            if want == 0 {
                break;
            }
            file.seek(SeekFrom::Start(at)).map_err(|e| io(path, e))?;
            let start = out.len();
            out.resize(start + want, 0);
            let got = read_some(file, &mut out[start..]).map_err(|e| io(path, e))?;
            out.truncate(start + got);
            if got < want {
                break;
            }
            logical += got as u64;
        }
        Ok(out)
    }
}

fn read_some(f: &mut std::fs::File, mut buf: &mut [u8]) -> std::io::Result<usize> {
    use std::io::Read;
    let mut total = 0;
    while !buf.is_empty() {
        match f.read(buf)? {
            0 => break,
            n => {
                total += n;
                buf = &mut buf[n..];
            }
        }
    }
    Ok(total)
}

impl Obf {
    /// Decoded bytes `start..start + out.len()` of stack `k` (native order; samples not
    /// written are 0).
    pub fn read(&self, k: usize, start: u64, out: &mut [u8]) -> Result<()> {
        let s = self.stacks.get(k).ok_or_else(|| corrupt(format!("OBF: no stack {k}")))?;
        let at = quoted(&self.path);
        let total = s.bytes();
        let end = start + out.len() as u64;
        if end > total {
            return Err(corrupt(format!("OBF: bytes {start}..{end} of a stack of {total}")));
        }
        out.fill(0);
        let written = (s.samples_written * s.item as u64).min(total);
        if start >= written {
            return Ok(());
        }
        let have = (written.min(end) - start) as usize;
        let mut file = std::fs::File::open(&self.path).map_err(|e| io(&self.path, e))?;
        if !s.compressed {
            let b = s.stored_bytes(&mut file, &self.path, start, have)?;
            if b.len() < have {
                return Err(corrupt(format!("{at}: stack {:?}: its data ends early", s.name)));
            }
            out[..have].copy_from_slice(&b);
        } else if s.flush_points.is_empty() || s.flush_block == 0 {
            // one zlib stream: decoded whole once
            let whole = match s.whole.get() {
                Some(w) => w,
                None => {
                    let w = inflate_from(s, &mut file, &self.path, 0, true, written as usize, &at)?;
                    s.whole.get_or_init(|| w)
                }
            };
            let n = have.min(whole.len().saturating_sub(start as usize));
            out[..n].copy_from_slice(&whole[start as usize..start as usize + n]);
        } else {
            // enter the stream at the flush point before `start`
            let block = (start / s.flush_block) as usize;
            let (from, logical) = if block == 0 { (0, 0) } else { (s.flush_points[block.min(s.flush_points.len()) - 1], block.min(s.flush_points.len()) as u64 * s.flush_block) };
            let skip = (start - logical) as usize;
            let d = inflate_from(s, &mut file, &self.path, from, block == 0, skip + have, &at)?;
            let n = have.min(d.len().saturating_sub(skip));
            out[..n].copy_from_slice(&d[skip..skip + n]);
        }
        if s.item > 1 && cfg!(target_endian = "big") {
            for v in out.chunks_exact_mut(s.item) {
                v.reverse();
            }
        }
        Ok(())
    }
}

/// Inflates stack `s`'s stored stream from stored byte `from` (a zlib header when
/// `zlib`, else raw deflate: a flush point) until `want` bytes are out or it ends.
fn inflate_from(s: &Stack, file: &mut std::fs::File, path: &Path, from: u64, zlib: bool, want: usize,
                at: &str) -> Result<Vec<u8>> {
    use miniz_oxide::inflate::stream::{inflate, InflateState};
    use miniz_oxide::{DataFormat, MZFlush, MZStatus};
    let mut state = InflateState::new_boxed(if zlib { DataFormat::Zlib } else { DataFormat::Raw });
    let mut out = vec![0u8; want];
    let mut done = 0usize;
    let mut logical = from;
    const PIECE: usize = 1 << 20;
    while done < want {
        let input = s.stored_bytes(file, path, logical, PIECE)?;
        if input.is_empty() {
            break;
        }
        let mut used = 0;
        while used < input.len() && done < want {
            let r = inflate(&mut state, &input[used..], &mut out[done..], MZFlush::None);
            used += r.bytes_consumed;
            done += r.bytes_written;
            match r.status {
                Ok(MZStatus::StreamEnd) => {
                    out.truncate(done);
                    return Ok(out);
                }
                Ok(_) if r.bytes_consumed == 0 && r.bytes_written == 0 => break,
                Ok(_) => {}
                Err(e) if done >= want => {
                    let _ = e;
                    break;
                }
                Err(e) => return Err(corrupt(format!("{at}: stack {:?}: zlib: {e:?}", s.name))),
            }
        }
        logical += used as u64;
        if used == 0 {
            break;
        }
    }
    out.truncate(done);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axes_by_label() {
        assert_eq!(axis_of("ExpControl X", 0, "ExpControl X"), Some('x'));
        assert_eq!(axis_of("T", 3, "X"), Some('t'));
        assert_eq!(axis_of("SPCM lifetime", 0, "SPCM lifetime"), Some('l'));
        assert_eq!(axis_of("whatever", 1, "SPCM"), Some('x'));
        assert_eq!(axis_of("Wavelength", 2, "X"), None);
    }

    #[test]
    fn si_units() {
        let mut b = vec![0u8; 80];
        b[0..4].copy_from_slice(&1i32.to_le_bytes());
        b[4..8].copy_from_slice(&1i32.to_le_bytes());
        b[72..80].copy_from_slice(&1.0f64.to_le_bytes());
        assert_eq!(si_unit(&b), Some(("meter", 1.0)));
        let mut t = vec![0u8; 80];
        for k in 0..9 {
            t[8 * k + 4..8 * k + 8].copy_from_slice(&1i32.to_le_bytes());
        }
        t[16..20].copy_from_slice(&1i32.to_le_bytes());
        assert_eq!(si_unit(&t), Some(("second", 1.0)));
        assert_eq!(si_unit(&[0u8; 80]), None);
    }
}
