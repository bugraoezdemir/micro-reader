//! SPIDER (`.spi`, `.stk`, `.dat` and others: electron microscopy images, volumes and stacks)
//! in Rust (new format: Rust only), from SPIDER's own format document (spider-em.github.io,
//! "image_doc") and Pillow's SpiderImagePlugin (MIT-CMU) for the byte-order test:
//!
//! - A header of float32 words, numbered from 1: NZ (1), NY (2), IFORM (5: 1 a 2D image, 3 a
//!   volume, negative Fourier data), IMAMI (6) with FMAX, FMIN, AV, SIG (7-10), NX (12),
//!   LABREC (13), LABBYT (22, the header's bytes, LABREC x LENBYT), LENBYT (23), ISTACK (24:
//!   0 simple, > 0 a stack, < 0 an indexed stack), MAXIM (26: images in a stack), IMGNUM
//!   (27), PIXSIZ (38, ångström). Big or little endian: the order where the header's integer
//!   words are whole and LABBYT = LABREC x LENBYT.
//! - A simple file: its header, then NZ slices of NY rows of NX float32 values.
//! - A stack: an overall header, then per image its own header and data.
//!
//! An image is the file's image or volume, or one image of a stack (z, y, x). Fourier files and
//! indexed stacks are refused (not read yet).

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

/// Header word `k` (from 1) in the given byte order.
fn word(b: &[u8], k: usize, big: bool) -> f32 {
    let w: [u8; 4] = b[4 * (k - 1)..4 * k].try_into().unwrap();
    if big { f32::from_be_bytes(w) } else { f32::from_le_bytes(w) }
}

fn whole(v: f32) -> bool {
    v.is_finite() && v.fract() == 0.0
}

/// The byte order of a SPIDER header in `head` (at least 92 bytes): Some(big endian), or None
/// when neither order gives a SPIDER header (as Pillow tests it: words 1, 2, 5, 12, 13, 22,
/// 23 whole, a known IFORM, LABBYT = LABREC x LENBYT).
pub fn byte_order(head: &[u8]) -> Option<bool> {
    if head.len() < 92 {
        return None;
    }
    [true, false].into_iter().find(|&big| {
        let w = |k| word(head, k, big);
        [1, 2, 5, 12, 13, 22, 23].iter().all(|&k| whole(w(k)))
            && [1.0, 3.0, -11.0, -12.0, -21.0, -22.0].contains(&w(5))
            && w(22) > 0.0 && w(22) == w(13) * w(23)
    })
}

pub fn is_spider(head: &[u8]) -> bool {
    byte_order(head).is_some()
}

/// One image of the file (the file's own, or one of a stack).
#[derive(Debug, Clone)]
pub struct SpiderImage {
    /// Where its values start.
    pub offset: u64,
    /// Its header's IMGNUM (0 when unused; 0 for a simple file).
    pub number: i64,
    /// Its header's FMIN, FMAX, AV, SIG when IMAMI says they are computed.
    pub stats: Option<[f32; 4]>,
}

/// An opened SPIDER file.
#[derive(Debug, Clone)]
pub struct Spider {
    pub path: PathBuf,
    pub big_endian: bool,
    pub nx: u64,
    pub ny: u64,
    pub nz: u64,
    /// Ångström, when the header gives one.
    pub pixel_size: Option<f64>,
    pub stack: bool,
    pub images: Vec<SpiderImage>,
    /// Creation date, time and title (words 212-256), trimmed.
    pub title: String,
}

fn stats(h: &[u8], big: bool) -> Option<[f32; 4]> {
    (word(h, 6, big) == 1.0).then(|| [word(h, 8, big), word(h, 7, big), word(h, 9, big), word(h, 10, big)])
}

/// Opens a SPIDER file: the header, and for a stack every image's header.
pub fn open(path: &Path) -> Result<Spider> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let size = f.metadata().map_err(|e| io(path, e))?.len();
    let mut first = vec![0u8; 1024.min(size as usize)];
    f.read_exact(&mut first).map_err(|e| io(path, e))?;
    let big = byte_order(&first).ok_or_else(|| Error::new(ErrorKind::NotFormat("not a SPIDER file"), "no SPIDER header in either byte order"))?;
    let w = |k| word(&first, k, big);
    let (nz, ny, iform, nx, labbyt, istack) = (w(1), w(2), w(5), w(12), w(22) as u64, w(24));
    if iform < 0.0 {
        return Err(Error::new(ErrorKind::Unsupported, format!("Fourier data (IFORM {iform}): not read yet")));
    }
    if istack < 0.0 {
        return Err(Error::new(ErrorKind::Unsupported, "an indexed stack: not read yet"));
    }
    let nz = if nz < 1.0 { 1 } else { nz as u64 };       // "in some ancient 2D images this may be -1"
    if nx < 1.0 || ny < 1.0 {
        return Err(corrupt(format!("{nx} x {ny} x {nz}")));
    }
    let (nx, ny) = (nx as u64, ny as u64);
    let data = 4 * nx * ny * nz;
    let pixel_size = (first.len() >= 152).then(|| w(38) as f64).filter(|v| v.is_finite() && *v > 0.0);
    let title = if first.len() >= 1024 {
        first[211 * 4..256 * 4].iter().map(|&c| if c.is_ascii_graphic() || c == b' ' { c as char } else { ' ' }).collect::<String>()
            .split_whitespace().collect::<Vec<_>>().join(" ")
    } else {
        String::new()
    };
    let mut images = Vec::new();
    if istack > 0.0 {
        let maxim = w(26);
        if !whole(maxim) || maxim < 1.0 {
            return Err(corrupt(format!("a stack of MAXIM {maxim} images")));
        }
        let mut h = vec![0u8; labbyt.min(1024) as usize];
        for k in 0..maxim as u64 {
            let at = labbyt + k * (labbyt + data);
            if at + labbyt + data > size {
                return Err(Error::new(ErrorKind::Truncated, format!(
                    "image {} of {maxim}: its {} bytes end past the file ({size} bytes)", k + 1, labbyt + data)));
            }
            f.seek(SeekFrom::Start(at)).map_err(|e| io(path, e))?;
            f.read_exact(&mut h).map_err(|e| io(path, e))?;
            let n = word(&h, 27, big);
            images.push(SpiderImage { offset: at + labbyt, number: if whole(n) { n as i64 } else { 0 }, stats: stats(&h, big) });
        }
    } else {
        if labbyt + data > size {
            return Err(Error::new(ErrorKind::Truncated, format!("{nx} x {ny} x {nz} values after {labbyt} header bytes need {} bytes, the file has {size}", labbyt + data)));
        }
        images.push(SpiderImage { offset: labbyt, number: 0, stats: stats(&first, big) });
    }
    Ok(Spider { path: path.to_path_buf(), big_endian: big, nx, ny, nz, pixel_size, stack: istack > 0.0, images, title })
}

impl Spider {
    /// Slices `z0..z1` of image `k` into `out` (float32, native order).
    pub fn read(&self, k: usize, z0: u64, z1: u64, out: &mut [u8]) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let slice = 4 * self.nx * self.ny;
        if k >= self.images.len() || z0 >= z1 || z1 > self.nz || out.len() as u64 != (z1 - z0) * slice {
            return Err(corrupt(format!("image {k}, slices {z0}..{z1}")));
        }
        let mut f = std::fs::File::open(&self.path).map_err(|e| io(&self.path, e))?;
        f.seek(SeekFrom::Start(self.images[k].offset + z0 * slice)).map_err(|e| io(&self.path, e))?;
        f.read_exact(out).map_err(|e| io(&self.path, e))?;
        if self.big_endian == cfg!(target_endian = "little") {
            crate::swap::swap_units(out, 4);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(big: bool, words: &[(usize, f32)], nx: usize) -> Vec<u8> {
        let lenbyt = 4 * nx;
        let labrec = 1024usize.div_ceil(lenbyt);
        let mut h = vec![0f32; labrec * lenbyt / 4];
        h[12] = labrec as f32;
        h[21] = (labrec * lenbyt) as f32;
        h[22] = lenbyt as f32;
        for &(k, v) in words {
            h[k - 1] = v;
        }
        h.iter().flat_map(|v| if big { v.to_be_bytes() } else { v.to_le_bytes() }).collect()
    }

    fn values(big: bool, v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| if big { x.to_be_bytes() } else { x.to_le_bytes() }).collect()
    }

    #[test]
    fn a_volume_and_a_stack_in_both_byte_orders() {
        let dir = std::env::temp_dir().join(format!("spider-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for big in [true, false] {
            // a volume 3 x 2 x 2 with a pixel size
            let v: Vec<f32> = (0..12).map(|i| i as f32 - 2.5).collect();
            let mut b = header(big, &[(1, 2.0), (2, 2.0), (5, 3.0), (12, 3.0), (38, 1.5)], 3);
            b.extend(values(big, &v));
            let p = dir.join(format!("vol{big}.spi"));
            std::fs::write(&p, &b).unwrap();
            let s = open(&p).unwrap();
            assert_eq!((s.big_endian, s.nx, s.ny, s.nz, s.pixel_size, s.images.len()), (big, 3, 2, 2, Some(1.5), 1));
            let mut out = vec![0u8; 24];
            s.read(0, 1, 2, &mut out).unwrap();
            let got: Vec<f32> = out.as_chunks::<4>().0.iter().map(|c| f32::from_ne_bytes(*c)).collect();
            assert_eq!(got, v[6..].to_vec());
            // a stack of 3 images 4 x 2, each with its own header and statistics
            let mut b = header(big, &[(1, 1.0), (2, 2.0), (5, 1.0), (12, 4.0), (24, 2.0), (26, 3.0)], 4);
            for k in 0..3 {
                b.extend(header(big, &[(1, 1.0), (2, 2.0), (5, 1.0), (6, 1.0), (7, 9.0), (8, -1.0), (12, 4.0), (27, (k + 1) as f32)], 4));
                b.extend(values(big, &[k as f32; 8]));
            }
            let p = dir.join(format!("stk{big}.stk"));
            std::fs::write(&p, &b).unwrap();
            let s = open(&p).unwrap();
            assert!(s.stack);
            assert_eq!(s.images.iter().map(|i| i.number).collect::<Vec<_>>(), vec![1, 2, 3]);
            assert_eq!(s.images[0].stats, Some([-1.0, 9.0, 0.0, 0.0]));
            let mut out = vec![0u8; 32];
            s.read(2, 0, 1, &mut out).unwrap();
            assert_eq!(f32::from_ne_bytes(out[..4].try_into().unwrap()), 2.0);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn not_a_header() {
        assert!(!is_spider(&[0u8; 100]));
    }
}
