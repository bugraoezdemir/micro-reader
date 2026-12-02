//! MRC (MRC2014, CCP-EM) volumes, and the raw section reader DeltaVision shares, in
//! Rust (Workplan RP6; the Python backend `mrc` is the reference):
//!
//! - A 1024-byte header, an extended header of NSYMBT bytes, then raw pixels: columns
//!   fastest, then rows, then sections. The byte order from the machine stamp, else the
//!   order in which the mode is known and the sizes positive.
//! - The image keeps the stored order (MAPC / MAPR / MAPS name each stored axis); pixel
//!   sizes are CELLA / MX, MY, MZ in Å, per axis whatever the order.
//! - Y is stored bottom-up and returned top-down (as Bio-Formats), wherever it is stored.
//! - A unit cell with angles other than 90 degrees: read as stored, with a warning.
//!
//! The pixels are read here (`Sections::read`): only the bytes a block covers, in the
//! Python reader's three ways (full rows in chunks; a span per chunk of rows when few
//! columns are skipped; else one read per row), so its read counts stay the same.

use std::fs::File;
use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::text::quoted;
use crate::units;

pub const HEADER_BYTES: u64 = 1024;
/// Full-width rows are read this many bytes at a time.
pub const CHUNK_BYTES: u64 = 4 << 20;
/// Bytes worth skipping rather than issuing one more read.
pub const SEPARATE_READ_BYTES: u64 = 32 << 10;
pub const EXTENSIONS: [&str; 6] = [".mrc", ".mrcs", ".map", ".st", ".ali", ".rec"];

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

/// A numpy type: its code without byte order ("i2"), its item size and the size of the
/// unit a byte swap reverses (a complex value's two floats are swapped each).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dtype {
    pub code: &'static str,
    pub item: usize,
    pub swap: usize,
}

const fn dt(code: &'static str, item: usize, swap: usize) -> Dtype {
    Dtype { code, item, swap }
}

/// MRC2014 mode -> type. Mode 0 is signed int8 in MRC2014 (older writers used it
/// unsigned, which the header cannot tell).
pub fn mode_dtype(mode: i32) -> Option<Dtype> {
    Some(match mode {
        0 => dt("i1", 1, 1),
        1 => dt("i2", 2, 2),
        2 => dt("f4", 4, 4),
        4 => dt("c8", 8, 4),
        6 => dt("u2", 2, 2),
        12 => dt("f2", 2, 2),
        _ => return None,
    })
}

pub fn unsupported_mode(mode: i32) -> Option<&'static str> {
    match mode {
        3 => Some("complex int16"),
        101 => Some("4-bit packed"),
        _ => None,
    }
}

/// MRC2000+ files carry 'MAP ' at byte 208; older ones only the extension.
pub fn sniff(head: &[u8], name: &str) -> bool {
    if head.len() >= 212 && &head[208..212] == b"MAP " {
        return true;
    }
    let lower = name.to_lowercase();
    let ext = Path::new(&lower).extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
    EXTENSIONS.contains(&ext.as_str())
}

pub fn i32_at(head: &[u8], at: usize, little: bool) -> i32 {
    let b: [u8; 4] = head[at..at + 4].try_into().unwrap();
    if little { i32::from_le_bytes(b) } else { i32::from_be_bytes(b) }
}

pub fn i16_at(head: &[u8], at: usize, little: bool) -> i16 {
    let b: [u8; 2] = head[at..at + 2].try_into().unwrap();
    if little { i16::from_le_bytes(b) } else { i16::from_be_bytes(b) }
}

pub fn f32_at(head: &[u8], at: usize, little: bool) -> f32 {
    let b: [u8; 4] = head[at..at + 4].try_into().unwrap();
    if little { f32::from_le_bytes(b) } else { f32::from_be_bytes(b) }
}

/// `_byte_order`: little endian (true) or big, from the machine stamp (byte 212), else
/// by plausibility.
pub fn byte_order(head: &[u8]) -> Result<bool> {
    let stamp = head.get(212).copied().unwrap_or(0);
    if stamp == 0x44 || stamp == 0x41 {
        return Ok(true);
    }
    if stamp == 0x11 {
        return Ok(false);
    }
    for little in [true, false] {
        let (nx, ny, nz, mode) = (i32_at(head, 0, little), i32_at(head, 4, little), i32_at(head, 8, little), i32_at(head, 12, little));
        if (mode_dtype(mode).is_some() || unsupported_mode(mode).is_some()) && nx > 0 && ny > 0 && nz > 0 {
            return Ok(little);
        }
    }
    Err(corrupt("cannot determine the byte order of this MRC header"))
}

/// Raw sections of a file: `shape` (sections, rows, columns) of `dtype` from `offset`;
/// the stored axis `flip` (0 sections, 1 rows, 2 columns; 3: none) is Y, stored bottom-up
/// and returned top-down.
#[derive(Debug, Clone)]
pub struct Sections {
    pub path: PathBuf,
    pub offset: u64,
    pub shape: [u64; 3],
    pub dtype: Dtype,
    /// the file's byte order is not this machine's
    pub swap: bool,
    pub flip: usize,
}

#[cfg(windows)]
fn read_at(f: &File, buf: &mut [u8], mut at: u64) -> std::io::Result<usize> {
    use std::os::windows::fs::FileExt;
    let mut done = 0;
    while done < buf.len() {
        let n = f.seek_read(&mut buf[done..], at)?;
        if n == 0 {
            break;
        }
        done += n;
        at += n as u64;
    }
    Ok(done)
}

#[cfg(unix)]
fn read_at(f: &File, buf: &mut [u8], mut at: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    let mut done = 0;
    while done < buf.len() {
        let n = f.read_at(&mut buf[done..], at)?;
        if n == 0 {
            break;
        }
        done += n;
        at += n as u64;
    }
    Ok(done)
}

/// Reverse the order of the `unit`-byte items of `row`.
fn reverse_items(row: &mut [u8], unit: usize) {
    let n = row.len() / unit;
    for k in 0..n / 2 {
        let (a, b) = (k * unit, (n - 1 - k) * unit);
        for j in 0..unit {
            row.swap(a + j, b + j);
        }
    }
}

impl Sections {
    /// The file's indices of a requested range along stored `axis`.
    fn file_range(&self, r: (u64, u64), axis: usize) -> (u64, u64) {
        let n = self.shape[axis];
        if axis == self.flip { (n - r.1, n - r.0) } else { r }
    }

    /// (output index, file section) of the file sections s0..s1.
    fn sections(&self, s0: u64, s1: u64) -> Vec<(usize, u64)> {
        if self.flip == 0 {
            (s0..s1).rev().enumerate().collect()
        } else {
            (s0..s1).enumerate().collect()
        }
    }

    fn short(&self, s: u64) -> Error {
        corrupt(format!("{}: short read at section {s}", quoted(&self.path)))
    }

    /// The block (sections, rows, columns; each a range in output order) into `out`, a
    /// C-ordered buffer of exactly its bytes in native byte order. Returns the values
    /// read (the block's, or more when rows were read as spans).
    pub fn read(&self, block: [(u64, u64); 3], out: &mut [u8]) -> Result<u64> {
        self.read_with(block, out, CHUNK_BYTES, SEPARATE_READ_BYTES)
    }

    /// `read` with the chunk size and the skipped bytes worth one more read given
    /// (the Python reader's `CHUNK_BYTES`, `SEPARATE_READ_BYTES`).
    pub fn read_with(&self, block: [(u64, u64); 3], out: &mut [u8], chunk_bytes: u64, separate_bytes: u64) -> Result<u64> {
        let f = File::open(&self.path).map_err(|e| io(&self.path, e))?;
        self.read_via(block, out, chunk_bytes, separate_bytes, &|buf: &mut [u8], at: u64| {
            read_at(&f, buf, at).map_err(|e| io(&self.path, e))
        })
    }

    /// `read_with` from another source of the sections' bytes: `fetch(buf, at)` fills
    /// `buf` from byte `at` (of `offset`'s space) and returns the bytes it got (ICS gzip
    /// pixels: the inflated stream, which raises its own error where it ends early).
    pub fn read_via(&self, block: [(u64, u64); 3], out: &mut [u8], chunk_bytes: u64, separate_bytes: u64,
                    fetch: &dyn Fn(&mut [u8], u64) -> Result<usize>) -> Result<u64> {
        let [_, nr, nc] = self.shape;
        for (k, (a, b)) in block.iter().enumerate() {
            if a > b || *b > self.shape[k] {
                return Err(corrupt(format!("{}: block {block:?} outside the sections {:?}", quoted(&self.path), self.shape)));
            }
        }
        let item = self.dtype.item as u64;
        let (bs, br, bc) = (block[0].1 - block[0].0, block[1].1 - block[1].0, block[2].1 - block[2].0);
        let row_bytes = (bc * item) as usize;
        let section_bytes = (br * bc * item) as usize;
        if out.len() as u64 != bs * br * bc * item {
            return Err(corrupt(format!("{}: an output of {} bytes for a block of {}", quoted(&self.path), out.len(), bs * br * bc * item)));
        }
        let mut read = bs * br * bc;
        if out.is_empty() {
            return Ok(read);
        }
        let (s0, s1) = self.file_range(block[0], 0);
        let (r0, r1) = self.file_range(block[1], 1);
        let (c0, _) = self.file_range(block[2], 2);
        let unit = self.dtype.item;
        if bc == nc {
            // full-width rows are contiguous: read in chunks straight into place
            let per_chunk = (chunk_bytes / (nc * item)).max(1);
            for (i, s) in self.sections(s0, s1) {
                let out_i = &mut out[i * section_bytes..(i + 1) * section_bytes];
                let mut fr = r0;
                while fr < r1 {
                    let n = per_chunk.min(r1 - fr);
                    let top = if self.flip == 1 { r1 - fr - n } else { fr - r0 } as usize;
                    let dst = &mut out_i[top * row_bytes..(top + n as usize) * row_bytes];
                    if fetch(dst, self.offset + (s * nr + fr) * nc * item)? != dst.len() {
                        return Err(self.short(s));
                    }
                    self.place(dst, n as usize, row_bytes, unit);
                    fr += n;
                }
            }
        } else if br > 1 && (nc - bc) * item <= separate_bytes {
            // part of each row: one read per chunk of rows, from the first row's columns
            // to the last row's
            read = 0;
            let per_chunk = (chunk_bytes / (nc * item)).max(1);
            let mut flat = vec![0u8; (per_chunk.min(r1 - r0) * nc * item) as usize];
            for (i, s) in self.sections(s0, s1) {
                let out_i = &mut out[i * section_bytes..(i + 1) * section_bytes];
                let mut fr = r0;
                while fr < r1 {
                    let n = per_chunk.min(r1 - fr);
                    let span = (n - 1) * nc + bc;
                    let src = &mut flat[..(span * item) as usize];
                    if fetch(src, self.offset + ((s * nr + fr) * nc + c0) * item)? != src.len() {
                        return Err(self.short(s));
                    }
                    let top = if self.flip == 1 { r1 - fr - n } else { fr - r0 } as usize;
                    let dst = &mut out_i[top * row_bytes..(top + n as usize) * row_bytes];
                    for k in 0..n as usize {
                        let from = k * (nc * item) as usize;
                        dst[k * row_bytes..(k + 1) * row_bytes].copy_from_slice(&src[from..from + row_bytes]);
                    }
                    self.place(dst, n as usize, row_bytes, unit);
                    read += span;
                    fr += n;
                }
            }
        } else {
            for (i, s) in self.sections(s0, s1) {
                let out_i = &mut out[i * section_bytes..(i + 1) * section_bytes];
                for fr in r0..r1 {
                    let j = if self.flip == 1 { r1 - 1 - fr } else { fr - r0 } as usize;
                    let dst = &mut out_i[j * row_bytes..(j + 1) * row_bytes];
                    if fetch(dst, self.offset + ((s * nr + fr) * nc + c0) * item)? != dst.len() {
                        return Err(self.short(s));
                    }
                    if self.flip == 2 {
                        reverse_items(dst, unit);
                    }
                }
            }
        }
        if self.swap && self.dtype.swap > 1 {
            crate::swap::swap_units(out, self.dtype.swap);
        }
        Ok(read)
    }

    /// File rows put into their output rows in place: reversed when Y is the rows,
    /// each row reversed when Y is the columns.
    fn place(&self, dst: &mut [u8], n: usize, row_bytes: usize, unit: usize) {
        if self.flip == 1 {
            for k in 0..n / 2 {
                let (a, b) = dst.split_at_mut((n - 1 - k) * row_bytes);
                a[k * row_bytes..(k + 1) * row_bytes].swap_with_slice(&mut b[..row_bytes]);
            }
        } else if self.flip == 2 {
            for row in dst.chunks_exact_mut(row_bytes) {
                reverse_items(row, unit);
            }
        }
    }
}

/// An MRC file's image.
#[derive(Debug, Clone)]
pub struct Mrc {
    /// The stored axes, slowest first (sections, rows, columns), e.g. "zyx".
    pub axes: String,
    /// The stored shape (sections, rows, columns).
    pub shape: [u64; 3],
    pub dtype: Dtype,
    pub little: bool,
    /// Pixel sizes per axis (x, y, z order), Å.
    pub sizes: Vec<(&'static str, Quantity)>,
    /// The unit cell's angles when they are not all 90 degrees (the skewed-grid warning).
    pub skewed: Option<String>,
    pub sections: Sections,
}

/// Python's round(a, 3) of an f32 widened, as repr prints it.
fn round3(a: f32) -> String {
    let v = ((a as f64) * 1000.0).round() / 1000.0;
    let mut s = format!("{v}");
    if !s.contains('.') && !s.contains('e') && !s.contains("inf") && !s.contains("NaN") {
        s.push_str(".0");
    }
    s
}

pub fn open(path: &Path) -> Result<Mrc> {
    open_with(path, None)
}

/// `open`, the header from `given` (the file's first bytes and its size, read by the
/// caller) when it holds it: no stat, open or close of the file (`prefix`).
pub fn open_with(path: &Path, given: Option<(&[u8], u64)>) -> Result<Mrc> {
    let at = quoted(path);
    let mut src = crate::prefix::Prefix::new(path, given).map_err(|e| io(path, e))?;
    let size = src.size();
    if size < HEADER_BYTES {
        return Err(corrupt(format!("{at} is smaller than an MRC header")));
    }
    let head = src.read(0, HEADER_BYTES as usize).map_err(|e| io(path, e))?;
    if head.len() < HEADER_BYTES as usize {
        return Err(corrupt(format!("{at} is smaller than an MRC header")));
    }
    let little = byte_order(&head)?;
    let (nx, ny, nz, mode) = (i32_at(&head, 0, little), i32_at(&head, 4, little), i32_at(&head, 8, little), i32_at(&head, 12, little));
    let (mut mapc, mut mapr, mut maps) = (i32_at(&head, 64, little), i32_at(&head, 68, little), i32_at(&head, 72, little));
    let nsymbt = i32_at(&head, 92, little);
    if let Some(name) = unsupported_mode(mode) {
        return Err(unsupported(format!("MRC mode {mode} ({name}) is not supported yet")));
    }
    let Some(dtype) = mode_dtype(mode) else {
        return Err(corrupt(format!("unknown MRC mode {mode} in {at}")));
    };
    if nx.min(ny).min(nz) <= 0 {
        return Err(corrupt(format!("invalid MRC dimensions ({nx}, {ny}, {nz}) in {at}")));
    }
    if (mapc, mapr, maps) == (0, 0, 0) {
        (mapc, mapr, maps) = (1, 2, 3);
    }
    let mut sorted = [mapc, mapr, maps];
    sorted.sort_unstable();
    if sorted != [1, 2, 3] {
        return Err(corrupt(format!("MRC axis order (MAPC, MAPR, MAPS) = ({mapc}, {mapr}, {maps}) in {at} is not an order of the axes 1, 2, 3 (X, Y, Z)")));
    }
    let axes: String = [maps, mapr, mapc].iter().map(|m| ['x', 'y', 'z'][*m as usize - 1]).collect();
    if nsymbt < 0 {
        return Err(corrupt(format!("negative extended header size {nsymbt} in {at}")));
    }
    let offset = HEADER_BYTES + nsymbt as u64;
    let needed = offset + nx as u64 * ny as u64 * nz as u64 * dtype.item as u64;
    if size < needed {
        return Err(corrupt(format!("{at} is truncated: the header describes {needed} bytes, the file has {size}")));
    }
    let angles = [f32_at(&head, 52, little), f32_at(&head, 56, little), f32_at(&head, 60, little)];
    let skewed = (angles.iter().all(|a| *a > 0.0) && angles.iter().any(|a| ((*a as f64) - 90.0).abs() > 1e-3)).then(|| {
        format!("{at}: the unit cell's angles are ({}, {}, {}) degrees, so the grid axes are not perpendicular; read as stored, with the true sampling distance along each axis",
                round3(angles[0]), round3(angles[1]), round3(angles[2]))
    });
    let (mx, my, mz) = (i32_at(&head, 28, little), i32_at(&head, 32, little), i32_at(&head, 36, little));
    let cella = [f32_at(&head, 40, little), f32_at(&head, 44, little), f32_at(&head, 48, little)];
    let mut sizes = Vec::new();
    for ((axis, m), length) in ["x", "y", "z"].into_iter().zip([mx, my, mz]).zip(cella) {
        if m > 0 {
            if let Some(q) = units::quantity_of(length as f64 / m as f64, Some("angstrom"), true, None) {
                sizes.push((axis, q));
            }
        }
    }
    let shape = [nz as u64, ny as u64, nx as u64];
    let flip = axes.find('y').unwrap();
    Ok(Mrc {
        sections: Sections { path: path.to_path_buf(), offset, shape, dtype, swap: little != cfg!(target_endian = "little"), flip },
        axes, shape, dtype, little, sizes, skewed,
    })
}
