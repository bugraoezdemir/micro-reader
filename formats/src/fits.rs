//! FITS (Flexible Image Transport System, `.fits`, `.fit`, `.fts`) in Rust (new format: Rust
//! only), from the FITS standard 4.0:
//!
//! - A file is a sequence of HDUs (header-data units). A header is 80-character ASCII cards in
//!   2880-byte blocks, up to the `END` card; the data starts at the next block and is padded
//!   to a whole block. Its size is |BITPIX| / 8 x GCOUNT x (PCOUNT + NAXIS1 x ... x NAXISn)
//!   bytes (0 when NAXIS is 0).
//! - The primary HDU (`SIMPLE = T`) and `XTENSION = 'IMAGE'` HDUs with data are images:
//!   big-endian values of BITPIX 8 (uint8), 16, 32, 64 (signed integers), -32, -64 (IEEE
//!   floats), NAXIS1 fastest. Tables (`TABLE`, `BINTABLE`) and other extensions are stepped
//!   over by their size; random groups (`GROUPS = T`) are not read.
//! - Unsigned integers are stored as the standard defines them (section 5.2.5): BITPIX 16, 32
//!   or 64 with BZERO 2^15, 2^31 or 2^63 and BSCALE 1 are uint16, uint32 or uint64, and BITPIX
//!   8 with BZERO -128 is int8: read as such (the sign bit flipped). Any other BZERO / BSCALE
//!   is a fact, not applied (micro-reader does not process pixels).
//!
//! An image is one HDU with data: NAXIS1 x, NAXIS2 y, NAXIS3 z, NAXIS4 t (whatever CTYPEn
//! says, which is kept as a fact); more than four axes are refused.

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};

pub const BLOCK: u64 = 2880;
const CARD: usize = 80;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

/// Whether `head` starts a FITS file: the first card is `SIMPLE  =` with the logical T.
pub fn is_fits(head: &[u8]) -> bool {
    head.len() >= CARD && head.starts_with(b"SIMPLE  =") && head[10..30].contains(&b'T')
}

/// One image HDU.
#[derive(Debug, Clone)]
pub struct Hdu {
    /// The HDU's number in the file (0 = primary).
    pub number: usize,
    /// "PRIMARY" or the extension's EXTNAME / XTENSION.
    pub name: String,
    /// NAXIS1.. (x first).
    pub dims: Vec<u64>,
    /// numpy code of the values read (native order).
    pub dtype: &'static str,
    pub itemsize: u64,
    pub bitpix: i64,
    /// The unsigned convention applied: XOR the top bit of each stored value.
    pub flip_sign: bool,
    /// Where the data starts.
    pub offset: u64,
    /// Every keyword card's (keyword, value text) of the header, in order.
    pub cards: Vec<(String, String)>,
}

/// An opened FITS file: its image HDUs.
#[derive(Debug, Clone)]
pub struct Fits {
    pub path: PathBuf,
    pub images: Vec<Hdu>,
    /// Every HDU's kind, in order ("PRIMARY", "IMAGE", "BINTABLE", ...), with or without data.
    pub hdus: Vec<String>,
    /// each HDU as a refusal names it (a tile-compressed image, random groups, no data)
    pub labels: Vec<String>,
}

/// A card's value text: up to a `/` outside a quoted string, trimmed; quotes kept.
fn value_text(card: &str) -> String {
    let v = &card[10.min(card.len())..];
    let mut in_quote = false;
    for (i, c) in v.char_indices() {
        match c {
            '\'' => in_quote = !in_quote,
            '/' if !in_quote => return v[..i].trim().to_string(),
            _ => {}
        }
    }
    v.trim().to_string()
}

fn unquote(v: &str) -> String {
    v.trim().trim_matches('\'').trim_end().to_string()
}

fn get<'a>(cards: &'a [(String, String)], key: &str) -> Option<&'a str> {
    cards.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

fn int(cards: &[(String, String)], key: &str) -> Result<Option<i64>> {
    match get(cards, key) {
        None => Ok(None),
        Some(v) => v.trim().parse::<i64>().map(Some).map_err(|_| corrupt(format!("{key} = {v}: no integer"))),
    }
}

fn float(cards: &[(String, String)], key: &str) -> Option<f64> {
    get(cards, key).and_then(|v| v.trim().replace(['D', 'd'], "E").parse().ok())
}

/// Opens a FITS file: walks every HDU's header and keeps the images.
pub fn open(path: &Path) -> Result<Fits> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let size = f.metadata().map_err(|e| io(path, e))?.len();
    let (mut at, mut number) = (0u64, 0usize);
    let (mut images, mut hdus, mut labels) = (Vec::new(), Vec::new(), Vec::new());
    let mut block = vec![0u8; BLOCK as usize];
    while at + BLOCK <= size {
        // the header: blocks of 36 cards up to END
        let mut cards: Vec<(String, String)> = Vec::new();
        let mut first = None;
        let mut pos = at;
        'header: loop {
            if pos + BLOCK > size {
                return Err(Error::new(ErrorKind::Truncated, format!("HDU {number}: the file ends inside its header")));
            }
            f.seek(SeekFrom::Start(pos)).map_err(|e| io(path, e))?;
            f.read_exact(&mut block).map_err(|e| io(path, e))?;
            pos += BLOCK;
            for c in block.chunks(CARD) {
                let card: String = c.iter().map(|&b| b as char).collect();
                let key = card[..8].trim_end().to_string();
                if first.is_none() {
                    first = Some(key.clone());
                }
                if key == "END" {
                    break 'header;
                }
                if &card[8..10] == "= " {
                    cards.push((key, value_text(&card)));
                }
            }
        }
        let first = first.unwrap_or_default();
        if number == 0 && first != "SIMPLE" {
            return Err(Error::new(ErrorKind::NotFormat("not a FITS file"), "the first card is not SIMPLE"));
        }
        if number > 0 && first != "XTENSION" {
            break;                                         // special records after the last HDU
        }
        let kind = if number == 0 { "PRIMARY".to_string() } else { unquote(get(&cards, "XTENSION").unwrap_or("")) };
        let bitpix = int(&cards, "BITPIX")?.ok_or_else(|| corrupt(format!("HDU {number}: no BITPIX")))?;
        let naxis = int(&cards, "NAXIS")?.ok_or_else(|| corrupt(format!("HDU {number}: no NAXIS")))?;
        if !(0..=999).contains(&naxis) || ![8, 16, 32, 64, -32, -64].contains(&bitpix) {
            return Err(corrupt(format!("HDU {number}: BITPIX {bitpix}, NAXIS {naxis}")));
        }
        let mut dims = Vec::new();
        for k in 1..=naxis {
            let d = int(&cards, &format!("NAXIS{k}"))?.ok_or_else(|| corrupt(format!("HDU {number}: no NAXIS{k}")))?;
            if d < 0 {
                return Err(corrupt(format!("HDU {number}: NAXIS{k} = {d}")));
            }
            dims.push(d as u64);
        }
        let (pcount, gcount) = (int(&cards, "PCOUNT")?.unwrap_or(0) as u64, int(&cards, "GCOUNT")?.unwrap_or(1) as u64);
        let groups = number == 0 && get(&cards, "GROUPS").is_some_and(|v| v.trim() == "T") && dims.first() == Some(&0);
        let zimage = get(&cards, "ZIMAGE").is_some_and(|v| v.trim() == "T");
        let count: u64 = if dims.is_empty() { 0 } else if groups { dims[1..].iter().product() } else { dims.iter().product() };
        let bytes = if naxis == 0 { 0 } else { bitpix.unsigned_abs() / 8 * gcount * (pcount + count) };
        let data = pos;
        if (kind == "PRIMARY" || kind == "IMAGE") && !groups && count > 0 {
            if dims.len() > 4 {
                return Err(Error::new(ErrorKind::Unsupported, format!("HDU {number}: {} axes (4 are read)", dims.len())));
            }
            let (bzero, bscale) = (float(&cards, "BZERO").unwrap_or(0.0), float(&cards, "BSCALE").unwrap_or(1.0));
            let unsigned = bscale == 1.0 && match bitpix {
                16 => bzero == 32768.0,
                32 => bzero == 2147483648.0,
                64 => bzero == 9223372036854775808.0,
                8 => bzero == -128.0,
                _ => false,
            };
            let (dtype, itemsize) = match (bitpix, unsigned) {
                (8, false) => ("u1", 1),
                (8, true) => ("i1", 1),
                (16, false) => ("i2", 2),
                (16, true) => ("u2", 2),
                (32, false) => ("i4", 4),
                (32, true) => ("u4", 4),
                (64, false) => ("i8", 8),
                (64, true) => ("u8", 8),
                (-32, _) => ("f4", 4),
                _ => ("f8", 8),
            };
            let name = if number == 0 { "PRIMARY".to_string() } else { get(&cards, "EXTNAME").map(unquote).unwrap_or(kind.clone()) };
            images.push(Hdu { number, name, dims: dims.clone(), dtype, itemsize, bitpix, flip_sign: unsigned, offset: data, cards });
            if data + count * itemsize > size {
                return Err(Error::new(ErrorKind::Truncated, format!(
                    "HDU {number}: {count} values from byte {data} need {} bytes, the file has {size}", data + count * itemsize)));
            }
        }
        // what each HDU is, as a refusal names it
        labels.push(if kind == "BINTABLE" && zimage {
            "BINTABLE (a tile-compressed image: not read yet)".to_string()
        } else if groups {
            "PRIMARY (random groups: not read)".to_string()
        } else if (kind == "PRIMARY" || kind == "IMAGE") && count == 0 {
            format!("{kind} (no data)")
        } else {
            kind.clone()
        });
        hdus.push(kind);
        at = data + bytes.div_ceil(BLOCK) * BLOCK;
        number += 1;
    }
    if hdus.is_empty() {
        return Err(Error::new(ErrorKind::Truncated, format!("{size} bytes: no whole header block")));
    }
    Ok(Fits { path: path.to_path_buf(), images, hdus, labels })
}

impl Hdu {
    /// Values of one plane (NAXIS1 x NAXIS2).
    pub fn plane_values(&self) -> u64 {
        self.dims[0] * self.dims.get(1).copied().unwrap_or(1)
    }

    /// Planes `p0..p1` (counted over NAXIS3 and NAXIS4, NAXIS3 fastest) into `out` (exactly
    /// their bytes, native order).
    pub fn read(&self, path: &Path, p0: u64, p1: u64, out: &mut [u8]) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let planes: u64 = self.dims.iter().skip(2).product();
        let n = self.plane_values() * self.itemsize;
        if p0 >= p1 || p1 > planes || out.len() as u64 != (p1 - p0) * n {
            return Err(corrupt(format!("planes {p0}..{p1} of {planes}")));
        }
        let mut f = std::fs::File::open(path).map_err(|e| io(path, e))?;
        f.seek(SeekFrom::Start(self.offset + p0 * n)).map_err(|e| io(path, e))?;
        f.read_exact(out).map_err(|e| io(path, e))?;
        let k = self.itemsize as usize;
        if self.flip_sign {
            for v in out.chunks_exact_mut(k) {
                v[0] ^= 0x80;                              // big endian: the top bit is in byte 0
            }
        }
        if cfg!(target_endian = "little") && k > 1 {
            crate::swap::swap_units(out, k);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(cards: &[&str]) -> Vec<u8> {
        let mut h = Vec::new();
        for c in cards.iter().chain(std::iter::once(&"END")) {
            let mut card = c.as_bytes().to_vec();
            card.resize(CARD, b' ');
            h.extend_from_slice(&card);
        }
        h.resize(h.len().div_ceil(BLOCK as usize) * BLOCK as usize, b' ');
        h
    }

    fn pad(mut d: Vec<u8>) -> Vec<u8> {
        d.resize(d.len().div_ceil(BLOCK as usize) * BLOCK as usize, 0);
        d
    }

    #[test]
    fn extensions_tables_and_the_unsigned_convention() {
        // an empty primary, a uint16 image (BZERO 32768), a table, a float image cube
        let mut b = header(&["SIMPLE  =                    T", "BITPIX  =                    8", "NAXIS   =                    0", "EXTEND  =                    T"]);
        b.extend(header(&["XTENSION= 'IMAGE   '", "BITPIX  =                   16", "NAXIS   =                    2",
                          "NAXIS1  =                    3", "NAXIS2  =                    2", "BZERO   =                32768", "BSCALE  =                    1", "EXTNAME = 'SCI'"]));
        let u: Vec<u16> = vec![0, 1, 32768, 40000, 65535, 7];
        b.extend(pad(u.iter().flat_map(|v| ((*v as i32 - 32768) as i16).to_be_bytes()).collect()));
        b.extend(header(&["XTENSION= 'BINTABLE'", "BITPIX  =                    8", "NAXIS   =                    2",
                          "NAXIS1  =                   10", "NAXIS2  =                  300", "PCOUNT  =                    0", "GCOUNT  =                    1"]));
        b.extend(pad(vec![0xAB; 3000]));
        b.extend(header(&["XTENSION= 'IMAGE   '", "BITPIX  =                  -32", "NAXIS   =                    3",
                          "NAXIS1  =                    2", "NAXIS2  =                    2", "NAXIS3  =                    2"]));
        b.extend(pad((0..8).flat_map(|v| (v as f32 * 1.5).to_be_bytes()).collect()));
        let dir = std::env::temp_dir().join(format!("fits-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.fits");
        std::fs::write(&p, &b).unwrap();
        let f = open(&p).unwrap();
        assert_eq!(f.hdus, ["PRIMARY", "IMAGE", "BINTABLE", "IMAGE"]);
        assert_eq!(f.images.len(), 2);
        let (sci, cube) = (&f.images[0], &f.images[1]);
        assert_eq!((sci.name.as_str(), sci.dtype, sci.dims.clone()), ("SCI", "u2", vec![3, 2]));
        let mut out = vec![0u8; 12];
        sci.read(&p, 0, 1, &mut out).unwrap();
        let got: Vec<u16> = out.as_chunks::<2>().0.iter().map(|c| u16::from_ne_bytes(*c)).collect();
        assert_eq!(got, u);
        let mut out = vec![0u8; 16];
        cube.read(&p, 1, 2, &mut out).unwrap();
        let got: Vec<f32> = out.as_chunks::<4>().0.iter().map(|c| f32::from_ne_bytes(*c)).collect();
        assert_eq!(got, vec![6.0, 7.5, 9.0, 10.5]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn values_and_comments() {
        assert_eq!(value_text("EXTNAME = 'A / B'          / the name"), "'A / B'");
        assert_eq!(value_text("NAXIS   =                    2 / axes"), "2");
        assert!(is_fits(&header(&["SIMPLE  =                    T"])));
        assert!(!is_fits(b"SIMPLE  =                    F"));
    }
}
