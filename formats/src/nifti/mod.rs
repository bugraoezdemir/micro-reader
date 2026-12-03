//! NIfTI-1 / NIfTI-2 (`.nii`, `.nii.gz`, `.hdr` + `.img`) and Analyze 7.5 headers, read
//! in Rust (Workplan WP20), checked against nibabel:
//!
//! - The header: 348 bytes (NIfTI-1, Analyze) or 540 (NIfTI-2), in either byte order
//!   (told by its size field); `dim` (x, y, z, t, then the fifth dimension: components),
//!   `datatype`, `pixdim` and `xyzt_units`, `vox_offset`, `scl_slope` / `scl_inter`.
//! - A `.nii` holds header and data (magic `n+1` / `n+2`), a `.hdr` names its `.img`
//!   (magic `ni1` / `ni2`, or none: Analyze). gzip-compressed files are inflated whole.
//! - Values are the stored ones: the scaling (`scl_slope`, `scl_inter`) is metadata, not
//!   applied.
//!
//! Like NRRD's, this module returns the pixels (`Nifti::read`), in native byte order.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::error::{Error, ErrorKind, Result};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

#[derive(Debug)]
pub struct Nifti {
    pub path: PathBuf,
    /// 1, 2, or 0 for an Analyze 7.5 header
    pub version: u32,
    pub data_path: PathBuf,
    pub gzip: bool,
    pub offset: u64,
    pub big_endian: bool,
    pub datatype: i16,
    /// numpy dtype of one value, and values per voxel (3 or 4 for RGB / RGBA)
    pub dtype: &'static str,
    pub itemsize: usize,
    pub samples: usize,
    /// x, y, z, t, components
    pub sizes: [u64; 5],
    /// pixdim of x, y, z, t
    pub pixdim: [f64; 4],
    pub space_unit: Option<&'static str>,
    pub time_unit: Option<&'static str>,
    pub slope: f64,
    pub inter: f64,
    pub description: String,
    pub intent: i16,
    decoded: Mutex<Option<Arc<Vec<u8>>>>,
}

fn dtype_of(code: i16) -> Option<(&'static str, usize, usize)> {
    Some(match code {
        2 => ("uint8", 1, 1),
        4 => ("int16", 2, 1),
        8 => ("int32", 4, 1),
        16 => ("float32", 4, 1),
        64 => ("float64", 8, 1),
        256 => ("int8", 1, 1),
        512 => ("uint16", 2, 1),
        768 => ("uint32", 4, 1),
        1024 => ("int64", 8, 1),
        1280 => ("uint64", 8, 1),
        128 => ("uint8", 1, 3),
        2304 => ("uint8", 1, 4),
        32 => ("complex64", 8, 1),
        1792 => ("complex128", 16, 1),
        _ => return None,
    })
}

fn read_head(path: &Path) -> Result<(Vec<u8>, bool)> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let mut head = vec![0u8; 2];
    f.read_exact(&mut head).map_err(|e| io(path, e))?;
    if head == [0x1F, 0x8B] {
        let mut all = head;
        f.read_to_end(&mut all).map_err(|e| io(path, e))?;
        return Ok((crate::gzip::gunzip(&all)?, true));
    }
    let mut rest = vec![0u8; 540 - 2];
    let n = f.read(&mut rest).map_err(|e| io(path, e))?;
    head.extend_from_slice(&rest[..n]);
    Ok((head, false))
}

/// Whether the bytes start a NIfTI (or Analyze) header, gzip-compressed or not; a
/// compressed one is told by its name (`.nii.gz`, `.hdr.gz`).
pub fn is_nifti(head: &[u8], name: &str) -> bool {
    if head.len() >= 2 && head[..2] == [0x1F, 0x8B] {
        let n = name.to_ascii_lowercase();
        return n.ends_with(".nii.gz") || n.ends_with(".hdr.gz");
    }
    if head.len() < 348 {
        return false;
    }
    let size = i32::from_le_bytes(head[0..4].try_into().unwrap());
    let size_be = i32::from_be_bytes(head[0..4].try_into().unwrap());
    if size == 540 || size_be == 540 {
        return head.len() >= 8 && (&head[4..8] == b"n+2\0" || &head[4..8] == b"ni2\0");
    }
    if size == 348 || size_be == 348 {
        let magic = &head[344..348];
        if magic == b"n+1\0" || magic == b"ni1\0" {
            return true;
        }
        // Analyze 7.5: a .hdr with no magic whose dims look sane
        let n = name.to_ascii_lowercase();
        return n.ends_with(".hdr") && magic == [0, 0, 0, 0];
    }
    false
}

pub fn open(path: &Path) -> Result<Nifti> {
    let (b, gzip) = read_head(path)?;
    if b.len() < 348 {
        return Err(Error::new(ErrorKind::NotFormat("NIfTI"), "shorter than a NIfTI header"));
    }
    let le = |o: usize, n: usize| -> [u8; 8] {
        let mut a = [0u8; 8];
        a[..n].copy_from_slice(&b[o..o + n]);
        a
    };
    let size_le = i32::from_le_bytes(b[0..4].try_into().unwrap());
    let size_be = i32::from_be_bytes(b[0..4].try_into().unwrap());
    let (two, big) = match (size_le, size_be) {
        (348, _) => (false, false),
        (_, 348) => (false, true),
        (540, _) => (true, false),
        (_, 540) => (true, true),
        _ => return Err(Error::new(ErrorKind::NotFormat("NIfTI"), "not a NIfTI header (its size field)")),
    };
    let rd = |o: usize, n: usize| -> u64 {
        let a = le(o, n);
        if big { u64::from_be_bytes(a) >> (64 - 8 * n) } else { u64::from_le_bytes(a) }
    };
    let i16_at = |o| rd(o, 2) as u16 as i16;
    let f32_at = |o| f32::from_bits(rd(o, 4) as u32) as f64;
    let f64_at = |o| f64::from_bits(rd(o, 8));
    let (version, dims, datatype, pixdim, vox_offset, slope, inter, units, intent, descrip, single);
    if two {
        let magic = &b[4..8];
        single = magic == b"n+2\0";
        version = 2;
        datatype = i16_at(12);
        dims = (0..8).map(|k| rd(16 + 8 * k, 8) as i64).collect::<Vec<i64>>();
        pixdim = (0..8).map(|k| f64_at(104 + 8 * k)).collect::<Vec<f64>>();
        vox_offset = rd(168, 8) as i64 as f64;
        slope = f64_at(176);
        inter = f64_at(184);
        units = rd(500, 4) as u32;
        intent = rd(504, 4) as i32 as i16;
        descrip = String::from_utf8_lossy(&b[240..320]).trim_end_matches('\0').to_string();
    } else {
        let magic = &b[344..348];
        version = if magic == b"n+1\0" || magic == b"ni1\0" { 1 } else { 0 };
        single = magic == b"n+1\0";
        datatype = i16_at(70);
        dims = (0..8).map(|k| i16_at(40 + 2 * k) as i64).collect();
        pixdim = (0..8).map(|k| f32_at(76 + 4 * k)).collect();
        vox_offset = f32_at(108);
        slope = if version > 0 { f32_at(112) } else { 0.0 };
        inter = if version > 0 { f32_at(116) } else { 0.0 };
        units = if version > 0 { b[123] as u32 } else { 0 };
        intent = if version > 0 { i16_at(68) } else { 0 };
        descrip = String::from_utf8_lossy(&b[148..228]).trim_end_matches('\0').to_string();
    }
    let (dtype, itemsize, samples) = dtype_of(datatype).ok_or_else(|| unsupported(format!("NIfTI: datatype {datatype} (not a pixel type read here: float128, complex256)")))?;
    let ndim = dims[0];
    if !(1..=7).contains(&ndim) {
        return Err(corrupt(format!("NIfTI: dim[0] = {ndim}")));
    }
    let mut sizes = [1u64; 5];
    for k in 0..ndim as usize {
        let d = dims[k + 1].max(1) as u64;
        if k < 5 {
            sizes[k] = d;
        } else if d > 1 {
            return Err(unsupported(format!("NIfTI: dimension {} of size {d} (the sixth and seventh are not read)", k + 1)));
        }
    }
    let space_unit = match units & 7 {
        1 => Some("meter"),
        2 => Some("millimeter"),
        3 => Some("micrometer"),
        _ => None,
    };
    let time_unit = match units & 0x38 {
        8 => Some("second"),
        16 => Some("millisecond"),
        24 => Some("microsecond"),
        _ => None,
    };
    let (data_path, offset, gz) = if single {
        (path.to_path_buf(), vox_offset.max(0.0) as u64, gzip)
    } else {
        // the .img beside the .hdr (.img.gz beside .hdr.gz)
        let s = path.to_string_lossy();
        let lower = s.to_ascii_lowercase();
        let img = if lower.ends_with(".hdr.gz") {
            format!("{}.img.gz", &s[..s.len() - 7])
        } else if lower.ends_with(".hdr") {
            let p = format!("{}.img", &s[..s.len() - 4]);
            if Path::new(&p).is_file() { p } else { format!("{}.img.gz", &s[..s.len() - 4]) }
        } else {
            return Err(corrupt("NIfTI: a header-only file whose name does not end in .hdr"));
        };
        let gz = img.to_ascii_lowercase().ends_with(".gz");
        (PathBuf::from(img), vox_offset.max(0.0) as u64, gz)
    };
    let mut pd = [0f64; 4];
    pd.copy_from_slice(&pixdim[1..5]);
    Ok(Nifti {
        path: path.to_path_buf(), version, data_path, gzip: gz, offset, big_endian: big, datatype, dtype, itemsize, samples,
        sizes, pixdim: pd, space_unit, time_unit, slope, inter, description: descrip, intent, decoded: Mutex::new(None),
    })
}

impl Nifti {
    fn plane_bytes(&self) -> u64 {
        self.sizes[0] * self.sizes[1] * (self.itemsize * self.samples) as u64
    }

    /// Planes `z0..z1` of volume (`t`, `c`) into `out` (native byte order; y, x, samples).
    pub fn read(&self, z0: u64, z1: u64, t: u64, c: u64, out: &mut [u8]) -> Result<()> {
        let [_, _, nz, nt, nc] = self.sizes;
        if z0 >= z1 || z1 > nz || t >= nt || c >= nc {
            return Err(corrupt(format!("NIfTI: planes {z0}..{z1} of volume ({t}, {c}) of {:?}", self.sizes)));
        }
        let plane = self.plane_bytes();
        let start = self.offset + ((c * nt + t) * nz + z0) * plane;
        let n = ((z1 - z0) * plane) as usize;
        if out.len() != n {
            return Err(corrupt(format!("NIfTI: an output of {} bytes for {n}", out.len())));
        }
        if self.gzip {
            let data = {
                let mut d = self.decoded.lock().unwrap();
                if d.is_none() {
                    let raw = std::fs::read(&self.data_path).map_err(|e| io(&self.data_path, e))?;
                    *d = Some(Arc::new(crate::gzip::gunzip(&raw)?));
                }
                d.clone().unwrap()
            };
            let s = data.get(start as usize..start as usize + n)
                .ok_or_else(|| corrupt(format!("NIfTI: {} bytes of data, {} needed", data.len(), start as usize + n)))?;
            out.copy_from_slice(s);
        } else {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = std::fs::File::open(&self.data_path).map_err(|e| io(&self.data_path, e))?;
            f.seek(SeekFrom::Start(start)).map_err(|e| io(&self.data_path, e))?;
            f.read_exact(out).map_err(|e| io(&self.data_path, e))?;
        }
        if self.big_endian != cfg!(target_endian = "big") && self.itemsize > 1 {
            // complex values swap per part (real, imaginary)
            let unit = if self.dtype.starts_with("complex") { self.itemsize / 2 } else { self.itemsize };
            crate::swap::swap_units(out, unit);
        }
        Ok(())
    }
}
