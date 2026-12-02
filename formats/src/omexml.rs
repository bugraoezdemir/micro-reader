//! OME-XML files that hold their own pixels (`BinData`: `.ome`, `.ome.xml`) in Rust (new
//! format: Rust only), from the OME data model's schemas (BinaryFile.xsd, ome.xsd; public):
//!
//! - Each OME `Image` with `Pixels` is an image: sizes `SizeT`, `SizeC`, `SizeZ`, `SizeY`,
//!   `SizeX`, the `Type`, and the planes stored in `DimensionOrder` (its first two letters XY).
//! - Its pixels are the `BinData` children of `Pixels`, in document order: base64 text of the
//!   bytes, compressed when `Compression` says `zlib` or `bzip2`, big endian when
//!   `BigEndian` is true (on `BinData`, or on `Pixels` in the 2008 schemas). OME writers
//!   write one `BinData` per plane; the planes are read here from the blocks put end to end,
//!   so a block holding several planes reads too.
//! - The metadata (pixel sizes, channels, time stamps, the first plane's position) is the
//!   OME-XML's, read as for OME-TIFF and companion files (crate::tiff::omexml).
//!
//! Refused: an image whose pixels are in TIFFs (`TiffData`: a companion file, read by the
//! companion module) next to `BinData`, an image without pixels (`MetadataOnly`, or empty
//! `BinData`), the `bit` type, several samples per pixel. Damaged: base64 that is not, and
//! blocks that do not hold the image's planes.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::error::{Error, ErrorKind, Result};
use crate::tiff::meta::py_int;
use crate::tiff::metadata::{channels, ome_image, ImageMeta};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn quoted(p: &Path) -> String {
    crate::text::quoted(p)
}

fn local<'a>(n: &roxmltree::Node<'a, '_>) -> &'a str {
    n.tag_name().name()
}

fn children<'a, 'i>(n: roxmltree::Node<'a, 'i>, name: &'static str) -> impl Iterator<Item = roxmltree::Node<'a, 'i>> {
    n.children().filter(move |c| c.is_element() && local(c) == name)
}

fn truthy(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "true" | "1")
}

/// What uncompresses a block (the codecs live in micro-reader-codecs).
pub type Inflate<'a> = &'a dyn Fn(Compression, &[u8]) -> std::result::Result<Vec<u8>, String>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    None,
    Zlib,
    Bzip2,
}

/// One `BinData`: where its base64 text is in the document, how its bytes are stored.
#[derive(Debug, Clone)]
pub struct Block {
    pub text: std::ops::Range<usize>,
    pub big_endian: bool,
    pub compression: Compression,
}

#[derive(Debug, Clone)]
pub struct Image {
    /// its place among the document's images (the `series` index)
    pub number: usize,
    pub name: String,
    /// t, c, z, y, x
    pub sizes: [u64; 5],
    /// the plane axes from fastest to slowest ("zct", "czt" ...)
    pub order: String,
    /// numpy's name for the pixel type
    pub dtype: &'static str,
    pub itemsize: usize,
    pub blocks: Vec<Block>,
    pub meta: ImageMeta,
}

impl Image {
    pub fn plane_bytes(&self) -> usize {
        (self.sizes[3] * self.sizes[4]) as usize * self.itemsize
    }

    pub fn n_planes(&self) -> u64 {
        self.sizes[0] * self.sizes[1] * self.sizes[2]
    }

    /// The place of plane (t, c, z) in the stored order.
    pub fn flat(&self, t: u64, c: u64, z: u64) -> u64 {
        let (mut k, mut stride) = (0, 1);
        for a in self.order.chars() {
            let (i, n) = match a {
                't' => (t, self.sizes[0]),
                'c' => (c, self.sizes[1]),
                _ => (z, self.sizes[2]),
            };
            k += i * stride;
            stride *= n;
        }
        k
    }

    /// The bytes swapped in place for a big-endian element (complex: per part).
    fn unit(&self) -> usize {
        if self.dtype.starts_with("complex") { self.itemsize / 2 } else { self.itemsize }
    }
}

pub struct OmeXml {
    pub path: PathBuf,
    /// the document (without its declaration): the blocks' text is read from it
    xml: String,
    pub images: Vec<Image>,
    /// (wanted, found, used) when the text was not in its declared encoding
    pub fallback: Option<(String, String, String)>,
    /// per image, its planes decoded end to end, kept once read when its blocks are not one
    /// per plane
    joined: Mutex<Vec<Option<Arc<Vec<u8>>>>>,
}

fn dtype_of(kind: &str) -> Option<(&'static str, usize)> {
    Some(match kind {
        "int8" => ("int8", 1), "uint8" => ("uint8", 1), "int16" => ("int16", 2), "uint16" => ("uint16", 2),
        "int32" => ("int32", 4), "uint32" => ("uint32", 4), "float" => ("float32", 4), "double" => ("float64", 8),
        "complex" => ("complex64", 8), "double-complex" => ("complex128", 16),
        _ => return None,
    })
}

/// Base64 (RFC 4648, whitespace between characters allowed) to bytes.
pub fn base64(text: &str) -> std::result::Result<Vec<u8>, String> {
    fn value(c: u8) -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    }
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut acc, mut n, mut pad) = (0u32, 0u32, 0usize);
    for (at, &c) in text.as_bytes().iter().enumerate() {
        if c.is_ascii_whitespace() {
            continue;
        }
        if c == b'=' {
            pad += 1;
            continue;
        }
        if pad > 0 {
            return Err(format!("base64 text goes on after its padding (character {at})"));
        }
        let v = value(c).ok_or_else(|| format!("{:?} at character {at} is no base64", c as char))?;
        acc = (acc << 6) | v;
        n += 1;
        if n == 4 {
            out.extend_from_slice(&[(acc >> 16) as u8, (acc >> 8) as u8, acc as u8]);
            acc = 0;
            n = 0;
        }
    }
    match n {
        0 => {}
        2 => out.push((acc >> 4) as u8),
        3 => out.extend_from_slice(&[(acc >> 10) as u8, (acc >> 2) as u8]),
        _ => return Err("base64 text of a length no padding completes".into()),
    }
    Ok(out)
}

/// The bytes base64 text of `len` characters (no whitespace) decodes to, padding counted.
fn decoded_len(text: &str) -> usize {
    let n = text.bytes().filter(|c| !c.is_ascii_whitespace() && *c != b'=').count();
    n / 4 * 3 + match n % 4 { 2 => 1, 3 => 2, _ => 0 }
}

/// Whether the file at `path` holds `BinData` (an OME-XML file with its own pixels), by a scan
/// of its bytes.
pub fn has_bindata(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else { return false };
    let needle = b"BinData";
    let mut buf = vec![0u8; 1 << 20];
    let mut keep = 0usize;
    loop {
        let n = match f.read(&mut buf[keep..]) {
            Ok(0) | Err(_) => return false,
            Ok(n) => n,
        };
        let end = keep + n;
        if buf[..end].windows(needle.len()).any(|w| w == needle) {
            return true;
        }
        keep = (needle.len() - 1).min(end);
        buf.copy_within(end - keep..end, 0);
    }
}

pub fn open(path: &Path) -> Result<OmeXml> {
    let at = quoted(path);
    let (text, fallback) = crate::companion::ome_text(path)?;
    let xml = crate::companion::strip_declaration(&text).to_string();
    let opt = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
    let doc = roxmltree::Document::parse_with_options(&xml, opt).map_err(|e| corrupt(format!("{at}: not readable XML ({e})")))?;
    let root = doc.root_element();
    if local(&root) != "OME" {
        return Err(corrupt(format!("{at}: not OME-XML (root {:?})", local(&root))));
    }
    // the metadata as for OME-TIFF and companions (None: that parser refuses an index; the
    // images then carry unknown channels only)
    let summary = crate::tiff::omexml::summary(&xml).ok();
    let mut images = Vec::new();
    for (number, element) in root.children().filter(|n| n.is_element() && local(n) == "Image").enumerate() {
        let place = format!("{at} image {number}");
        let p = children(element, "Pixels").next().ok_or_else(|| unsupported(format!("{place}: no Pixels (no pixels to read)")))?;
        if children(p, "TiffData").next().is_some() {
            return Err(unsupported(format!("{place}: pixels in TIFF files (TiffData) next to pixels inside the XML (BinData) are not read")));
        }
        if children(p, "MetadataOnly").next().is_some() {
            return Err(unsupported(format!("{place}: no pixels (MetadataOnly)")));
        }
        let mut sizes = [0u64; 5];
        for (k, a) in ["T", "C", "Z", "Y", "X"].iter().enumerate() {
            let v = match p.attribute(format!("Size{a}").as_str()) {
                None => 1,
                Some(v) => py_int(v).ok_or_else(|| corrupt(format!("{place}: Size{a} {v:?} is not a whole number")))?,
            };
            if v < 1 {
                return Err(corrupt(format!("{place}: Size{a} {v} is below 1")));
            }
            sizes[k] = v as u64;
        }
        for c in children(p, "Channel") {
            if let Some(s) = c.attribute("SamplesPerPixel").and_then(py_int) {
                if s > 1 {
                    return Err(unsupported(format!("{place}: {s} samples per pixel inside the XML are not read")));
                }
            }
        }
        let order = p.attribute("DimensionOrder").filter(|s| !s.is_empty()).unwrap_or("XYZCT").to_uppercase();
        let mut rest: Vec<char> = order.chars().skip(2).collect();
        rest.sort_unstable();
        if !order.starts_with("XY") || rest != ['C', 'T', 'Z'] {
            return Err(corrupt(format!("{place}: DimensionOrder {order:?}")));
        }
        let kind = p.attribute("Type").or_else(|| p.attribute("PixelType")).unwrap_or("").to_lowercase();
        if kind == "bit" {
            return Err(unsupported(format!("{place}: pixels of the type bit inside the XML are not read")));
        }
        let (dtype, itemsize) = dtype_of(&kind).ok_or_else(|| corrupt(format!("{place}: pixel type {kind:?}")))?;
        let pixels_big = p.attribute("BigEndian").is_some_and(truthy);
        let mut blocks = Vec::new();
        for b in children(p, "BinData") {
            let compression = match b.attribute("Compression").map(|s| s.trim().to_ascii_lowercase()).as_deref() {
                None | Some("") | Some("none") => Compression::None,
                Some("zlib") => Compression::Zlib,
                Some("bzip2") => Compression::Bzip2,
                Some(other) => return Err(unsupported(format!("{place}: BinData compressed by {other:?}"))),
            };
            let big_endian = b.attribute("BigEndian").map(truthy).unwrap_or(pixels_big);
            let text = match b.first_child().filter(|t| t.is_text()) {
                Some(t) => t.range(),
                None => 0..0,
            };
            if xml[text.clone()].trim().is_empty() {
                continue;
            }
            blocks.push(Block { text, big_endian, compression });
        }
        if blocks.is_empty() {
            return Err(unsupported(format!("{place}: no pixels (its BinData are empty)")));
        }
        let mut im = Image {
            number, name: element.attribute("Name").filter(|n| !n.is_empty()).map(str::to_string).unwrap_or_else(|| format!("image{number}")),
            sizes, order: order[2..].to_lowercase(), dtype, itemsize, blocks, meta: ImageMeta::default(),
        };
        if im.blocks.iter().all(|b| b.compression == Compression::None) {
            let total: usize = im.blocks.iter().map(|b| decoded_len(&xml[b.text.clone()])).sum();
            let want = im.plane_bytes() * im.n_planes() as usize;
            if total != want {
                return Err(corrupt(format!("{place}: its BinData hold {total} bytes, its {} planes take {want}", im.n_planes())));
            }
        }
        let shape: Vec<(char, u64)> = "tczyx".chars().zip(sizes).collect();
        let n = sizes[1] as usize;
        im.meta = summary.as_ref().and_then(|s| s.images.get(number))
            .and_then(|e| ome_image(e, &summary.as_ref().unwrap().annotations, &shape, &[("series", number as i64)], n, false))
            .unwrap_or_else(|| ImageMeta { channels: channels(Vec::new(), n), ..Default::default() });
        images.push(im);
    }
    if images.is_empty() {
        return Err(unsupported(format!("{at}: the OME-XML lists no images")));
    }
    let n = images.len();
    Ok(OmeXml { path: path.to_path_buf(), xml, images, fallback, joined: Mutex::new(vec![None; n]) })
}

impl OmeXml {
    /// Block `b` of image `k` decoded and uncompressed, in native byte order.
    /// `inflate(compression, bytes)` uncompresses (the codecs live in micro-reader-codecs).
    fn block(&self, k: usize, b: usize, inflate: Inflate) -> Result<Vec<u8>> {
        let im = &self.images[k];
        let blk = &im.blocks[b];
        let fail = |e: String| corrupt(format!("{} image {k}: BinData {b}: {e}", quoted(&self.path)));
        let raw = base64(&self.xml[blk.text.clone()]).map_err(fail)?;
        let mut data = if blk.compression == Compression::None { raw } else { inflate(blk.compression, &raw).map_err(fail)? };
        let u = im.unit();
        if blk.big_endian && u > 1 {
            if !data.len().is_multiple_of(u) {
                return Err(fail(format!("{} bytes, no whole number of {u}-byte values", data.len())));
            }
            for v in data.chunks_exact_mut(u) {
                v.reverse();
            }
        }
        Ok(data)
    }

    /// Image `k`'s planes t0..t1, c0..c1, z0..z1 (t slowest, then c, z; whole planes) into
    /// `out`, which holds exactly their bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn read(&self, k: usize, t: (u64, u64), c: (u64, u64), z: (u64, u64), out: &mut [u8],
                inflate: Inflate) -> Result<()> {
        let im = self.images.get(k).ok_or_else(|| corrupt(format!("{}: no image {k}", quoted(&self.path))))?;
        let pb = im.plane_bytes();
        let n = (t.1 - t.0) * (c.1 - c.0) * (z.1 - z.0);
        if t.1 > im.sizes[0] || c.1 > im.sizes[1] || z.1 > im.sizes[2] || out.len() as u64 != n * pb as u64 {
            return Err(corrupt(format!("{} image {k}: a read outside the image or of the wrong size", quoted(&self.path))));
        }
        let one_per_plane = im.blocks.len() as u64 == im.n_planes();
        let joined = if one_per_plane { None } else { Some(self.joined(k, inflate)?) };
        let mut at = 0;
        for ti in t.0..t.1 {
            for ci in c.0..c.1 {
                for zi in z.0..z.1 {
                    let i = im.flat(ti, ci, zi) as usize;
                    let dst = &mut out[at..at + pb];
                    match &joined {
                        Some(all) => dst.copy_from_slice(&all[i * pb..(i + 1) * pb]),
                        None => {
                            let data = self.block(k, i, inflate)?;
                            if data.len() != pb {
                                return Err(corrupt(format!("{} image {k}: BinData {i} holds {} bytes, a plane {pb}",
                                                           quoted(&self.path), data.len())));
                            }
                            dst.copy_from_slice(&data);
                        }
                    }
                    at += pb;
                }
            }
        }
        Ok(())
    }

    fn joined(&self, k: usize, inflate: Inflate) -> Result<Arc<Vec<u8>>> {
        if let Some(a) = self.joined.lock().unwrap()[k].clone() {
            return Ok(a);
        }
        let im = &self.images[k];
        let mut all = Vec::new();
        for b in 0..im.blocks.len() {
            all.extend(self.block(k, b, inflate)?);
        }
        let want = im.plane_bytes() * im.n_planes() as usize;
        if all.len() != want {
            return Err(corrupt(format!("{} image {k}: its BinData hold {} bytes, its {} planes take {want}",
                                       quoted(&self.path), all.len(), im.n_planes())));
        }
        let all = Arc::new(all);
        self.joined.lock().unwrap()[k] = Some(all.clone());
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_decodes() {
        assert_eq!(base64("ZGVmYXVsdA==").unwrap(), b"default");
        assert_eq!(base64("ZGVm\n YXVs dA").unwrap(), b"default");
        assert_eq!(base64("").unwrap(), b"");
        assert!(base64("ZG$m").is_err());
        assert!(base64("ZA==ZA").is_err());
        assert_eq!(decoded_len("ZGVmYXVsdA=="), 7);
    }

    #[test]
    fn planes_in_dimension_order() {
        let im = Image {
            number: 0, name: String::new(), sizes: [2, 3, 4, 1, 1], order: "czt".into(), dtype: "uint8", itemsize: 1,
            blocks: Vec::new(), meta: ImageMeta::default(),
        };
        assert_eq!(im.flat(0, 1, 0), 1);
        assert_eq!(im.flat(0, 0, 1), 3);
        assert_eq!(im.flat(1, 2, 3), 2 + 3 * 3 + 12);
    }
}
