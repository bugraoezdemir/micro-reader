//! ECAT 7 (Siemens / CTI PET volumes, `.v`) in Rust (new format: Rust only; nibabel's
//! `ecat` module is the reference the tests check against):
//!
//! - A 512-byte main header (`MATRIX7…`, big endian): file type, planes, frames, gates,
//!   bed positions, units, patient and study fields.
//! - A matrix directory from block 2 (512-byte blocks): blocks of 128 big-endian int32 --
//!   four of bookkeeping (free, next, previous, used), then 31 entries of (matrix id, first
//!   block, last block, status), chained by "next" back to block 2.
//! - Each matrix: a 512-byte image subheader at its first block (data type, dimensions,
//!   voxel size in cm, scale factor, frame start and duration in ms), its voxels from the
//!   block after, x fastest, then y, then z.
//!
//! An image is every frame (the matrices in frame order) of one volume: axes t z y x. The
//! values are the stored ones: `scale_factor` and the calibration factor are metadata, not
//! applied (micro-reader does not process pixels). Refused: gated or multi-bed files and
//! matrices that differ in shape or type (not read yet: no sample), VAX floats (data type
//! 4: not IEEE), non-image files (sinograms, attenuation, normalisation).

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::text::quoted;
use crate::units;

pub const MAGIC: &[u8] = b"MATRIX7";
const BLOCK: u64 = 512;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

/// Whether `head` starts an ECAT 7 file.
pub fn is_ecat(head: &[u8]) -> bool {
    head.starts_with(MAGIC)
}

fn i16be(b: &[u8], at: usize) -> i16 {
    i16::from_be_bytes([b[at], b[at + 1]])
}

fn i32be(b: &[u8], at: usize) -> i32 {
    i32::from_be_bytes(b[at..at + 4].try_into().unwrap())
}

fn f32be(b: &[u8], at: usize) -> f32 {
    f32::from_be_bytes(b[at..at + 4].try_into().unwrap())
}

/// A fixed text field: up to its first NUL, trailing blanks off (latin-1).
fn text(b: &[u8], at: usize, n: usize) -> String {
    let f = &b[at..at + n];
    let end = f.iter().position(|&c| c == 0).unwrap_or(n);
    f[..end].iter().map(|&c| c as char).collect::<String>().trim_end().to_string()
}

/// ECAT data type -> (numpy code, item size, big endian).
fn data_type(code: i16) -> Option<(&'static str, usize, bool)> {
    Some(match code {
        1 => ("u1", 1, false),
        // VAX integers: little endian (the VAX's order; libecat7 swaps them on Suns).
        // nibabel reads them big endian like the rest of the file: a known disagreement
        2 => ("i2", 2, false),
        3 => ("i4", 4, false),
        5 => ("f4", 4, true),     // IEEE float, big endian
        6 => ("i2", 2, true),     // Sun int16, big endian
        7 => ("i4", 4, true),     // Sun int32, big endian
        _ => return None,
    })
}

/// File types holding image volumes (ECAT 7: 6 PetImage, 7 PetVolume, 8 ByteVolume, ...).
const IMAGE_FILE_TYPES: [i16; 4] = [6, 7, 8, 14];

/// One matrix (a frame's volume).
#[derive(Debug, Clone)]
pub struct Matrix {
    pub frame: u32,
    pub plane: u32,
    pub gate: u32,
    pub bed: u32,
    /// where the voxels start
    pub offset: u64,
    /// x, y, z
    pub dims: [u64; 3],
    pub data_type: i16,
    /// x, y, z in cm
    pub voxel: [f32; 3],
    pub scale_factor: f32,
    pub frame_start_ms: i32,
    pub frame_duration_ms: i32,
}

/// An ECAT 7 file.
#[derive(Debug, Clone)]
pub struct Ecat {
    pub path: PathBuf,
    pub file_type: i16,
    pub sw_version: i16,
    pub num_planes: i16,
    pub num_frames: i16,
    pub num_gates: i16,
    pub num_bed_pos: i16,
    pub data_units: String,
    pub calibration_factor: f32,
    pub study_description: String,
    /// 0..7 (feet / head first, prone / supine, decubitus); 8 unknown. Kept as
    /// metadata: the voxels are given as stored, not flipped by it
    pub patient_orientation: i16,
    /// the matrices in frame order
    pub matrices: Vec<Matrix>,
    pub dtype: &'static str,
    pub itemsize: usize,
    pub big_endian: bool,
}

/// Block `n` (1-based) of the file, or None past its end.
struct Blocks {
    f: std::fs::File,
    len: u64,
}

impl Blocks {
    fn get(&mut self, n: u64) -> std::io::Result<Option<[u8; BLOCK as usize]>> {
        use std::io::{Read, Seek, SeekFrom};
        if n < 1 || n * BLOCK > self.len {
            return Ok(None);
        }
        let mut b = [0u8; BLOCK as usize];
        self.f.seek(SeekFrom::Start((n - 1) * BLOCK))?;
        self.f.read_exact(&mut b)?;
        Ok(Some(b))
    }
}

/// The matrix directory: (matrix id, first block, last block, status) of every entry.
fn directory(blocks: &mut Blocks, path: &Path, at: &str) -> Result<Vec<(u32, u32, u32, i32)>> {
    let mut out = Vec::new();
    let mut block = 2u64;
    let mut seen = std::collections::HashSet::new();
    loop {
        if !seen.insert(block) {
            return Err(corrupt(format!("{at}: the matrix directory loops at block {block}")));
        }
        let b = blocks.get(block).map_err(|e| io(path, e))?
            .ok_or_else(|| corrupt(format!("{at}: the matrix directory's block {block} is past the end of the file")))?;
        let b = &b[..];
        let next = i32be(b, 4);
        let used = i32be(b, 12).clamp(0, 31) as usize;
        for k in 0..used {
            let e = 16 + k * 16;
            let (id, first, last, status) = (i32be(b, e) as u32, i32be(b, e + 4), i32be(b, e + 8), i32be(b, e + 12));
            if id == 0 && first == 0 {
                continue;
            }
            if first < 1 || last < first {
                return Err(corrupt(format!("{at}: matrix {id:#x} has blocks {first}..{last}")));
            }
            out.push((id, first as u32, last as u32, status));
        }
        if next <= 2 || next as u64 == block {
            break;
        }
        block = next as u64;
    }
    Ok(out)
}

/// The fields of a matrix id (nibabel's `mlist` decoding).
fn decode_id(id: u32) -> (u32, u32, u32, u32) {
    let frame = id & 0x1FF;
    let plane = ((id >> 16) & 0xFF) + ((id >> 1) & 0x300);
    let gate = (id >> 24) & 0x3F;
    let bed = (id >> 12) & 0xF;
    (frame, plane, gate, bed)
}

pub fn open(path: &Path) -> Result<Ecat> {
    let at = quoted(path);
    let f = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let len = f.metadata().map_err(|e| io(path, e))?.len();
    let mut blocks = Blocks { f, len };
    let h = match blocks.get(1).map_err(|e| io(path, e))? {
        Some(h) if len >= 2 * BLOCK && is_ecat(&h) => h,
        _ => return Err(corrupt(format!("{at}: not an ECAT 7 file (no MATRIX7 main header)"))),
    };
    let h = &h[..];
    let ecat = Ecat {
        path: path.to_path_buf(),
        sw_version: i16be(h, 46),
        file_type: i16be(h, 50),
        data_units: text(h, 466, 32),
        calibration_factor: f32be(h, 144),
        study_description: text(h, 296, 32),
        patient_orientation: i16be(h, 330),
        num_planes: i16be(h, 352),
        num_frames: i16be(h, 354),
        num_gates: i16be(h, 356),
        num_bed_pos: i16be(h, 358),
        matrices: Vec::new(),
        dtype: "",
        itemsize: 0,
        big_endian: true,
    };
    if !IMAGE_FILE_TYPES.contains(&ecat.file_type) {
        return Err(unsupported(format!("{at}: ECAT file type {} is not an image volume (sinograms, attenuation and normalisation files are not read)", ecat.file_type)));
    }
    let mut matrices = Vec::new();
    for (id, first, last, _status) in directory(&mut blocks, path, &at)? {
        let (frame, plane, gate, bed) = decode_id(id);
        let s = blocks.get(first as u64).map_err(|e| io(path, e))?
            .ok_or_else(|| corrupt(format!("{at}: matrix {id:#x}'s subheader at block {first} is past the end of the file")))?;
        let s = &s[..];
        let dt = i16be(s, 0);
        let dims = [i16be(s, 4), i16be(s, 6), i16be(s, 8)];
        if dims.iter().any(|d| *d < 1) {
            return Err(corrupt(format!("{at}: matrix {id:#x} has dimensions {dims:?}")));
        }
        let dims = dims.map(|d| d as u64);
        let m = Matrix {
            frame, plane, gate, bed, offset: first as u64 * BLOCK, dims, data_type: dt,
            voxel: [f32be(s, 34), f32be(s, 38), f32be(s, 42)],
            scale_factor: f32be(s, 26),
            frame_start_ms: i32be(s, 50),
            frame_duration_ms: i32be(s, 46),
        };
        let (_, item, _) = data_type(dt).ok_or_else(|| {
            if dt == 4 {
                unsupported(format!("{at}: ECAT data type 4 (VAX floats) is not read yet"))
            } else {
                corrupt(format!("{at}: unknown ECAT data type {dt}"))
            }
        })?;
        let needed = m.offset + dims.iter().product::<u64>() * item as u64;
        if needed > len || (last as u64) * BLOCK < needed {
            return Err(corrupt(format!("{at}: matrix {id:#x} needs {needed} bytes, the file has {len}")));
        }
        matrices.push(m);
    }
    if matrices.is_empty() {
        return Err(corrupt(format!("{at}: the matrix directory lists no matrix")));
    }
    if matrices.iter().any(|m| m.gate > 1 || m.bed > 0) || ecat.num_gates > 1 || ecat.num_bed_pos > 0 {
        return Err(unsupported(format!("{at}: gated or multi-bed ECAT files are not read yet")));
    }
    matrices.sort_by_key(|m| (m.frame, m.plane));
    let first = matrices[0].clone();
    if matrices.iter().any(|m| m.dims != first.dims || m.data_type != first.data_type) {
        return Err(unsupported(format!("{at}: frames of different sizes or types are not read yet")));
    }
    let (dtype, itemsize, big_endian) = data_type(first.data_type).unwrap();
    Ok(Ecat { matrices, dtype, itemsize, big_endian, ..ecat })
}

impl Ecat {
    /// x, y, z of every frame.
    pub fn dims(&self) -> [u64; 3] {
        self.matrices[0].dims
    }

    /// Voxel sizes (x, y, z), from cm; a size of 0 is none.
    pub fn sizes(&self) -> Vec<(&'static str, Quantity)> {
        let v = self.matrices[0].voxel;
        ["x", "y", "z"].into_iter().zip(v)
            // the f32's shortest decimal shifted by 10^4 in text (cm -> micrometres): 0.2 cm
            // is 2000 um, not 0.200000003 * 1e4 nor 0.2 * 1e4 = 2000.0000000000002
            .filter_map(|(a, s)| {
                let v: f64 = format!("{s}e4").parse().ok()?;
                units::quantity_of(v, Some("micrometer"), true, None).map(|q| (a, q))
            })
            .collect()
    }

    /// The time step (s) when the frames start at an even step, else None.
    pub fn time_step(&self) -> Option<Quantity> {
        if self.matrices.len() < 2 {
            return None;
        }
        let starts: Vec<i64> = self.matrices.iter().map(|m| m.frame_start_ms as i64).collect();
        let step = starts[1] - starts[0];
        (step > 0 && starts.windows(2).all(|w| w[1] - w[0] == step))
            .then(|| units::quantity_of(step as f64 / 1000.0, Some("s"), true, None)).flatten()
    }

    /// Planes `z0..z1` of frame `t` into `out` (native byte order; z, y, x).
    pub fn read(&self, t: usize, z0: u64, z1: u64, out: &mut [u8]) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let m = self.matrices.get(t).ok_or_else(|| corrupt(format!("ECAT: no frame {t}")))?;
        let [nx, ny, nz] = m.dims;
        if z0 >= z1 || z1 > nz {
            return Err(corrupt(format!("ECAT: planes {z0}..{z1} of {nz}")));
        }
        let plane = nx * ny * self.itemsize as u64;
        let n = ((z1 - z0) * plane) as usize;
        if out.len() != n {
            return Err(corrupt(format!("ECAT: an output of {} bytes for {n}", out.len())));
        }
        let mut f = std::fs::File::open(&self.path).map_err(|e| io(&self.path, e))?;
        f.seek(SeekFrom::Start(m.offset + z0 * plane)).map_err(|e| io(&self.path, e))?;
        f.read_exact(out).map_err(|e| io(&self.path, e))?;
        if self.itemsize > 1 && self.big_endian != cfg!(target_endian = "big") {
            crate::swap::swap_units(out, self.itemsize);
        }
        Ok(())
    }
}
