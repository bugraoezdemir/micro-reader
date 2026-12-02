//! Zeiss / Xradia XRM, TXRM and TXM (`.xrm` one projection, `.txrm` a projection series,
//! `.txm` a reconstructed volume) in Rust (new format: Rust only). The layout follows dxchange's
//! reader (UChicago Argonne, BSD-3-Clause style); the container is a Compound File Binary
//! (module `cfb`):
//!
//! - `ImageInfo/NoOfImages`, `ImageWidth`, `ImageHeight`, `DataType` (u32: 5 uint16, 10
//!   float32), `PixelSize` (f32, micrometres; names compared without case) and per image f32 arrays `Angles` (degrees),
//!   `XPosition`, `YPosition`, `ZPosition` (micrometres).
//! - Image k (from 0) is the stream `ImageData{ceil((k + 1) / 100)}/Image{k + 1}`: height rows
//!   of width values, little endian.
//! - `referencedata/image` (a flat-field reference), when present, is not an image of the
//!   series: it is noted, not read.

use std::path::{Path, PathBuf};

use crate::cfb::{self, CompoundFile, Stream};
use crate::error::{Error, ErrorKind, Result};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

/// Whether `head` starts a Compound File Binary container (XRM has no magic of its own: the
/// backend also asks for the suffix and `open` for the `ImageInfo` streams).
pub fn is_xrm(head: &[u8]) -> bool {
    cfb::is_cfb(head)
}

/// An opened XRM / TXRM / TXM file.
#[derive(Debug, Clone)]
pub struct Xrm {
    pub path: PathBuf,
    pub images: u64,
    pub width: u64,
    pub height: u64,
    pub dtype: &'static str,
    pub itemsize: u64,
    pub data_type: u32,
    /// Micrometres, when stored and positive.
    pub pixel_size: Option<f64>,
    pub angles: Vec<f32>,
    pub x_positions: Vec<f32>,
    pub y_positions: Vec<f32>,
    pub z_positions: Vec<f32>,
    pub has_reference: bool,
    streams: Vec<Stream>,
}

fn read_stream(path: &Path, s: &Stream, offset: u64, out: &mut [u8]) -> Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let pieces = s.pieces(offset, out.len() as u64)
        .ok_or_else(|| corrupt(format!("a stream of {} bytes read at {offset} for {}", s.size, out.len())))?;
    let mut f = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let mut at = 0usize;
    for (pos, len) in pieces {
        f.seek(SeekFrom::Start(pos)).map_err(|e| io(path, e))?;
        f.read_exact(&mut out[at..at + len as usize]).map_err(|e| io(path, e))?;
        at += len as usize;
    }
    Ok(())
}

/// A stream by its path, ignoring ASCII case as Compound File names are compared ([MS-CFB]:
/// dxchange asks for `ImageInfo/pixelsize`, files hold `ImageInfo/PixelSize`).
fn find<'a>(c: &'a CompoundFile, name: &str) -> Option<&'a Stream> {
    c.streams.get(name).or_else(|| c.streams.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, s)| s))
}

fn whole(path: &Path, c: &CompoundFile, name: &str) -> Result<Option<Vec<u8>>> {
    match find(c, name) {
        None => Ok(None),
        Some(s) => {
            let mut b = vec![0u8; s.size as usize];
            read_stream(path, s, 0, &mut b)?;
            Ok(Some(b))
        }
    }
}

fn u32_of(path: &Path, c: &CompoundFile, name: &str) -> Result<Option<u32>> {
    Ok(whole(path, c, name)?.filter(|b| b.len() >= 4).map(|b| u32::from_le_bytes(b[..4].try_into().unwrap())))
}

fn f32s(path: &Path, c: &CompoundFile, name: &str, n: u64) -> Result<Vec<f32>> {
    Ok(whole(path, c, name)?
        .map(|b| b.as_chunks::<4>().0.iter().take(n as usize).map(|v| f32::from_le_bytes(*v)).collect())
        .unwrap_or_default())
}

/// The stream of image `k` (from 0).
pub fn image_stream(k: u64) -> String {
    format!("ImageData{}/Image{}", k / 100 + 1, k + 1)
}

/// Opens an XRM / TXRM / TXM file: its `ImageInfo` and every image's stream.
pub fn open(path: &Path) -> Result<Xrm> {
    let c = cfb::open(path)?;
    let need = |name: &str| -> Result<u32> {
        u32_of(path, &c, &format!("ImageInfo/{name}"))?
            .ok_or_else(|| Error::new(ErrorKind::NotFormat("not a Zeiss XRM file"), format!("no ImageInfo/{name} stream")))
    };
    let (images, width, height, data_type) = (need("NoOfImages")? as u64, need("ImageWidth")? as u64,
                                              need("ImageHeight")? as u64, need("DataType")?);
    let (dtype, itemsize) = match data_type {
        5 => ("u2", 2),
        10 => ("f4", 4),
        d => return Err(Error::new(ErrorKind::Unsupported, format!("XRM data type {d} (5 uint16 and 10 float32 are read)"))),
    };
    if images == 0 || width == 0 || height == 0 {
        return Err(corrupt(format!("{images} images of {width} x {height}")));
    }
    let size = width * height * itemsize;
    let mut streams = Vec::with_capacity(images as usize);
    for k in 0..images {
        let name = image_stream(k);
        let s = find(&c, &name).ok_or_else(|| corrupt(format!("image {} of {images}: no stream {name}", k + 1)))?;
        if s.size < size {
            return Err(corrupt(format!("{name}: {} bytes, an image of {width} x {height} needs {size}", s.size)));
        }
        streams.push(s.clone());
    }
    let pixel_size = whole(path, &c, "ImageInfo/PixelSize")?
        .filter(|b| b.len() >= 4)
        .map(|b| f32::from_le_bytes(b[..4].try_into().unwrap()) as f64)
        .filter(|v| v.is_finite() && *v > 0.0);
    Ok(Xrm {
        path: path.to_path_buf(),
        images, width, height, dtype, itemsize, data_type, pixel_size,
        angles: f32s(path, &c, "ImageInfo/Angles", images)?,
        x_positions: f32s(path, &c, "ImageInfo/XPosition", images)?,
        y_positions: f32s(path, &c, "ImageInfo/YPosition", images)?,
        z_positions: f32s(path, &c, "ImageInfo/ZPosition", images)?,
        has_reference: find(&c, "referencedata/image").is_some(),
        streams,
    })
}

impl Xrm {
    /// Bytes of one image.
    pub fn image_bytes(&self) -> u64 {
        self.width * self.height * self.itemsize
    }

    /// Images `k0..k1` into `out` (exactly their bytes, native order).
    pub fn read(&self, k0: u64, k1: u64, out: &mut [u8]) -> Result<()> {
        if k0 >= k1 || k1 > self.images {
            return Err(corrupt(format!("images {k0}..{k1} of {}", self.images)));
        }
        let n = self.image_bytes() as usize;
        if out.len() != (k1 - k0) as usize * n {
            return Err(corrupt("read: the output does not hold the images asked for"));
        }
        for (k, chunk) in (k0..k1).zip(out.chunks_mut(n)) {
            read_stream(&self.path, &self.streams[k as usize], 0, chunk)?;
        }
        if cfg!(target_endian = "big") {
            crate::swap::swap_units(out, self.itemsize as usize);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_streams_are_grouped_by_hundreds() {
        assert_eq!(image_stream(0), "ImageData1/Image1");
        assert_eq!(image_stream(99), "ImageData1/Image100");
        assert_eq!(image_stream(100), "ImageData2/Image101");
        assert_eq!(image_stream(1599), "ImageData16/Image1600");
    }
}
