//! KLB (Keller Lab Block file type) in Rust (Workplan RP6; the Python backend `klb` is
//! the reference and its docstring the rules):
//!
//! - A 319-byte header (version, xyzct sizes, the sampling per axis, data type,
//!   compression, 256 bytes of text, the block size per axis), then one uint64 per block,
//!   the end of its bytes counted from the end of this table. All little endian.
//! - Blocks run with x fastest, then y, z, c, t; the image is t c z y x.
//! - A value of 1 in the sampling is the header's default, no measurement (`sizes`).
//!
//! The model gives each block's bytes and shape and the blocks a read touches; the
//! blocks (raw, bzip2 or zlib) are decoded by the caller.

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::text::quoted;
use crate::units;

pub const VERSION: u8 = 2;
pub const HEADER_BYTES: u64 = 319;
pub const RAW: u8 = 0;
pub const BZIP2: u8 = 1;
pub const ZLIB: u8 = 2;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

/// Data type byte -> numpy code (little endian).
pub fn dtype(code: u8) -> Option<(&'static str, usize)> {
    Some(match code {
        0 => ("u1", 1),
        1 => ("u2", 2),
        2 => ("u4", 4),
        3 => ("u8", 8),
        4 => ("i1", 1),
        5 => ("i2", 2),
        6 => ("i4", 4),
        7 => ("i8", 8),
        8 => ("f4", 4),
        9 => ("f8", 8),
        _ => return None,
    })
}

/// A KLB file.
#[derive(Debug, Clone)]
pub struct Klb {
    pub path: PathBuf,
    /// t, c, z, y, x
    pub shape: [u64; 5],
    /// The block shape, t, c, z, y, x.
    pub block: [u64; 5],
    /// Blocks per axis, t, c, z, y, x.
    pub blocks: [u64; 5],
    pub dtype: &'static str,
    pub itemsize: usize,
    pub compression: u8,
    /// Where the blocks start (the end of the block table).
    pub start: u64,
    pub offsets: Vec<u64>,
    /// Pixel sizes (x, y, z in um; t in s).
    pub sizes: Vec<(&'static str, Quantity)>,
}

fn tuple(v: &[u32]) -> String {
    let parts: Vec<String> = v.iter().map(|n| n.to_string()).collect();
    format!("({})", parts.join(", "))
}

pub fn open(path: &Path) -> Result<Klb> {
    open_with(path, None)
}

/// `open`, the header and block table from `given` (the file's first bytes and its size,
/// read by the caller) when it holds them: no stat, open or close (`prefix`).
pub fn open_with(path: &Path, given: Option<(&[u8], u64)>) -> Result<Klb> {
    let at = quoted(path);
    let mut src = crate::prefix::Prefix::new(path, given).map_err(|e| io(path, e))?;
    let file_size = src.size();
    if file_size < HEADER_BYTES {
        return Err(corrupt(format!("{at} is smaller than a KLB header")));
    }
    let h = src.read(0, HEADER_BYTES as usize).map_err(|e| io(path, e))?;
    if h.len() < HEADER_BYTES as usize {
        return Err(corrupt(format!("{at} is smaller than a KLB header")));
    }
    let u32_at = |k: usize| u32::from_le_bytes(h[k..k + 4].try_into().unwrap());
    let f32_at = |k: usize| f32::from_le_bytes(h[k..k + 4].try_into().unwrap());
    let version = h[0];
    let xyzct: Vec<u32> = (0..5).map(|k| u32_at(1 + 4 * k)).collect();
    let sampling: Vec<f32> = (0..5).map(|k| f32_at(21 + 4 * k)).collect();
    let (data_type, compression) = (h[41], h[42]);
    let block_xyzct: Vec<u32> = (0..5).map(|k| u32_at(299 + 4 * k)).collect();
    if version != VERSION {
        return Err(unsupported(format!("{at}: KLB header version {version}: only version {VERSION} is known")));
    }
    let Some((code, itemsize)) = dtype(data_type) else {
        return Err(corrupt(format!("unknown KLB data type {data_type} in {at}")));
    };
    if ![RAW, BZIP2, ZLIB].contains(&compression) {
        return Err(unsupported(format!("{at}: KLB compression {compression}: known are {RAW} (none), {BZIP2} (bzip2) and {ZLIB} (zlib)")));
    }
    if xyzct.iter().chain(&block_xyzct).any(|n| *n < 1) {
        return Err(corrupt(format!("invalid KLB sizes {} or blocks {} in {at}", tuple(&xyzct), tuple(&block_xyzct))));
    }
    let count: u64 = xyzct.iter().zip(&block_xyzct).map(|(n, b)| (*n as u64).div_ceil(*b as u64)).product();
    if HEADER_BYTES + 8 * count > file_size {
        return Err(corrupt(format!("{at} is truncated: its block table of {count} entries does not fit in {file_size} bytes")));
    }
    let table = src.read(HEADER_BYTES, (8 * count) as usize).map_err(|e| io(path, e))?;
    if table.len() as u64 != 8 * count {
        return Err(corrupt(format!("{at} is truncated: its block table of {count} entries does not fit in {file_size} bytes")));
    }
    let offsets: Vec<u64> = table.as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)).collect();
    let start = HEADER_BYTES + 8 * count;
    let last = *offsets.last().unwrap();
    let damaged = offsets.windows(2).any(|w| (w[1] as i64).wrapping_sub(w[0] as i64) < 0);
    if start.checked_add(last).is_none_or(|end| end > file_size) || damaged {
        return Err(corrupt(format!("{at} is truncated or its block table is damaged: the blocks end at byte {} of {file_size}",
                                   start as u128 + last as u128)));
    }
    let rev = |v: &[u32]| [v[4] as u64, v[3] as u64, v[2] as u64, v[1] as u64, v[0] as u64];
    let (shape, block) = (rev(&xyzct), rev(&block_xyzct));
    let blocks = [0, 1, 2, 3, 4].map(|k| shape[k].div_ceil(block[k]));
    Ok(Klb { path: path.to_path_buf(), shape, block, blocks, dtype: code, itemsize, compression, start, offsets,
             sizes: sizes(&sampling, &xyzct) })
}

/// `_sizes`: pixel sizes of the header's sampling. 1 is what a header holds when nobody
/// set a size: unset on t, and on z over a set x or y, and on x, y and z when none of the
/// three is set. A z of its own keeps x and y of 1.
pub fn sizes(sampling: &[f32], xyzct: &[u32]) -> Vec<(&'static str, Quantity)> {
    let (x, y, z, t) = (sampling[0], sampling[1], sampling[2], sampling[4]);
    let mut given: Vec<(&'static str, f32, &'static str)> = Vec::new();
    if (x, y, z) != (1.0, 1.0, 1.0) {
        given.push(("x", x, "micrometer"));
        given.push(("y", y, "micrometer"));
        if z != 1.0 {
            given.push(("z", z, "micrometer"));
        }
    }
    if t != 1.0 && xyzct[4] > 1 {
        given.push(("t", t, "second"));
    }
    given.into_iter().filter_map(|(a, v, u)| units::quantity_of(v as f64, Some(u), true, None).map(|q| (a, q))).collect()
}

/// A block a read touches: its number, its (start, stop) inside the block, and where
/// that goes in the output (start, stop), per axis t, c, z, y, x.
pub type Touch = (u64, [(u64, u64); 5], [(u64, u64); 5]);

impl Klb {
    /// Block `number`'s stored bytes (offset, length) and its shape (t, c, z, y, x).
    pub fn block_bytes(&self, number: u64) -> Result<(u64, u64, [u64; 5])> {
        let n = number as usize;
        let end = *self.offsets.get(n).ok_or_else(|| corrupt(format!("{}: no block {number}", quoted(&self.path))))?;
        let first = if n > 0 { self.offsets[n - 1] } else { 0 };
        let at = self.block_at(number);
        let shape = [0, 1, 2, 3, 4].map(|k| self.block[k].min(self.shape[k] - at[k] * self.block[k]));
        Ok((self.start + first, end - first, shape))
    }

    /// The block numbers along each axis of block `number` (row-major, t slowest).
    pub fn block_at(&self, number: u64) -> [u64; 5] {
        let mut at = [0; 5];
        let mut rest = number;
        for k in (0..5).rev() {
            at[k] = rest % self.blocks[k];
            rest /= self.blocks[k];
        }
        at
    }

    /// The blocks a read of `block` ((start, stop) per axis) touches, in row-major order.
    pub fn touched(&self, block: [(u64, u64); 5]) -> Vec<Touch> {
        if block.iter().any(|(a, b)| a >= b) {
            return Vec::new();
        }
        let spans: Vec<(u64, u64)> = (0..5).map(|k| (block[k].0 / self.block[k], (block[k].1 - 1) / self.block[k] + 1)).collect();
        let mut out = Vec::new();
        let mut at = [spans[0].0, spans[1].0, spans[2].0, spans[3].0, spans[4].0];
        loop {
            let mut number = 0;
            let mut src = [(0, 0); 5];
            let mut dst = [(0, 0); 5];
            for k in 0..5 {
                number = number * self.blocks[k] + at[k];
                let size = self.block[k];
                let (low, high) = (block[k].0.max(at[k] * size), block[k].1.min((at[k] + 1) * size));
                src[k] = (low - at[k] * size, high - at[k] * size);
                dst[k] = (low - block[k].0, high - block[k].0);
            }
            out.push((number, src, dst));
            // the next block number, x fastest
            let mut k = 4;
            loop {
                at[k] += 1;
                if at[k] < spans[k].1 {
                    break;
                }
                at[k] = spans[k].0;
                if k == 0 {
                    return out;
                }
                k -= 1;
            }
        }
    }
}
