//! Zeiss AxioVision ZVI (`.zvi`) in Rust (new format: Rust only). Zeiss's specification is
//! not public and no permissively licensed reader exists: the layout here was worked out from
//! the files themselves (OpenSlide's Zeiss test data), on the Compound File Binary container
//! (module `cfb`):
//!
//! - Streams hold sequences of OLE VARIANTs: a u16 type (VT_EMPTY 0, VT_I2 2, VT_I4 3, VT_R4
//!   4, VT_R8 5, VT_DATE 7, VT_BSTR 8 as u32 byte length + UTF-16, VT_DISPATCH 9 as 16 bytes,
//!   VT_BOOL 11, VT_UI4 19, VT_I8 20, VT_BLOB 65 and VT_STORED_OBJECT 69 as u32 length +
//!   bytes) and its value.
//! - `Image/Contents`: version, 0, empty, empty, width, height, depth, pixel format, the
//!   number of items, valid bits.
//! - `Image/Item(n)/Contents`: one plane. Its last bytes are the plane (width x height x bytes
//!   per pixel), after a 24-byte header of u32: width, height, depth (1), bytes per pixel,
//!   pixel format, valid bits.
//! - `Image/Item(n)/Tags/Contents`: version, count, then count x (value, tag id, attribute).
//!   Tag ids read here: 2819 z index, 2820 channel index, 2821 time index, 2822 tile index,
//!   2817 / 2818 tile column / row, 1284 channel name, 1282 channel colour (0x00BBGGRR),
//!   16777488 / 16777489 excitation / emission wavelength (nm), 2564 exposure (ms), 2073 /
//!   2074 stage x / y (µm), 1025 acquisition time (OLE date).
//! - `Image/Scaling/Contents`: version, name, then per axis x, y, z: factor, unit code (76:
//!   micrometres), empty, two values.
//!
//! An image is one tile (z, c, t planes); a file without tiles is one image. Channels are
//! ranked by the numbers the items give (they number channels within the experiment's list).
//! Read: 8-bit (pixel format 3) and 16-bit (4) grey, 8-bit (1) and 16-bit (8) colour stored
//! B, G, R and read as R, G, B; other pixel formats (32-bit, floating point) are refused (no
//! sample), as are items of depth > 1 and index tags this reader does not know varying
//! between items.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::cfb::{self, CompoundFile, Stream};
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

fn quoted(p: &Path) -> String {
    crate::text::quoted(p)
}

pub const TAG_Z: i64 = 2819;
pub const TAG_C: i64 = 2820;
pub const TAG_T: i64 = 2821;
pub const TAG_TILE: i64 = 2822;
/// index tags seen constant in every sample: a file where they vary is refused
const TAG_OTHER_INDICES: [i64; 2] = [2823, 2827];
const TAG_COLUMN: i64 = 2817;
const TAG_ROW: i64 = 2818;
const TAG_NAME: i64 = 1284;
const TAG_COLOR: i64 = 1282;
const TAG_EXCITATION: i64 = 16777488;
const TAG_EMISSION: i64 = 16777489;
const TAG_EXPOSURE: i64 = 2564;
const TAG_STAGE_X: i64 = 2073;
const TAG_STAGE_Y: i64 = 2074;
const TAG_TIME: i64 = 1025;
const UNIT_MICROMETRE: i64 = 76;

/// One OLE VARIANT value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Empty,
    Int(i64),
    Float(f64),
    Bool(bool),
    /// days since 1899-12-30
    Date(f64),
    Text(String),
    /// a blob or stored object: its bytes
    Bytes(Vec<u8>),
}

impl Value {
    pub fn int(&self) -> Option<i64> {
        match self {
            Value::Int(v) => Some(*v),
            _ => None,
        }
    }

    pub fn float(&self) -> Option<f64> {
        match self {
            Value::Float(v) => Some(*v),
            Value::Int(v) => Some(*v as f64),
            _ => None,
        }
    }
}

fn take<'a>(b: &'a [u8], i: &mut usize, n: usize) -> Option<&'a [u8]> {
    let s = b.get(*i..*i + n)?;
    *i += n;
    Some(s)
}

/// The VARIANTs of `b` in order, up to the end or the first type this reader does not know.
pub fn variants(b: &[u8]) -> Vec<Value> {
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(v) = variant(b, &mut i) {
        out.push(v);
    }
    out
}

fn variant(b: &[u8], i: &mut usize) -> Option<Value> {
    let vt = u16::from_le_bytes(take(b, i, 2)?.try_into().ok()?);
    let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap());
    Some(match vt {
        0 | 1 => Value::Empty,
        2 => Value::Int(i16::from_le_bytes(take(b, i, 2)?.try_into().ok()?) as i64),
        16 => Value::Int(take(b, i, 1)?[0] as i8 as i64),
        17 => Value::Int(take(b, i, 1)?[0] as i64),
        18 => Value::Int(u16::from_le_bytes(take(b, i, 2)?.try_into().ok()?) as i64),
        10 => Value::Int(i32::from_le_bytes(take(b, i, 4)?.try_into().ok()?) as i64),
        6 => Value::Float(i64::from_le_bytes(take(b, i, 8)?.try_into().ok()?) as f64 / 10_000.0),
        21 => Value::Int(u64::from_le_bytes(take(b, i, 8)?.try_into().ok()?) as i64),
        11 => Value::Bool(i16::from_le_bytes(take(b, i, 2)?.try_into().ok()?) != 0),
        3 | 22 => Value::Int(i32::from_le_bytes(take(b, i, 4)?.try_into().ok()?) as i64),
        19 | 23 => Value::Int(u32_(take(b, i, 4)?) as i64),
        4 => Value::Float(f32::from_le_bytes(take(b, i, 4)?.try_into().ok()?) as f64),
        5 => Value::Float(f64::from_le_bytes(take(b, i, 8)?.try_into().ok()?)),
        7 => Value::Date(f64::from_le_bytes(take(b, i, 8)?.try_into().ok()?)),
        20 => Value::Int(i64::from_le_bytes(take(b, i, 8)?.try_into().ok()?)),
        8 => {
            let n = u32_(take(b, i, 4)?) as usize;
            let s = take(b, i, n)?;
            let units: Vec<u16> = s.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
            Value::Text(String::from_utf16_lossy(&units).trim_end_matches('\0').to_string())
        }
        9 | 13 => {
            take(b, i, 16)?;
            Value::Empty
        }
        65 | 68 | 69 => {
            let n = u32_(take(b, i, 4)?) as usize;
            Value::Bytes(take(b, i, n)?.to_vec())
        }
        _ => return None,
    })
}

/// A tag stream: tag id -> value (the first of a repeated id).
pub fn tags(b: &[u8]) -> BTreeMap<i64, Value> {
    let v = variants(b);
    let mut out = BTreeMap::new();
    let n = v.get(1).and_then(Value::int).unwrap_or(0).max(0) as usize;
    for k in 0..n {
        let (Some(value), Some(id)) = (v.get(2 + 3 * k), v.get(3 + 3 * k).and_then(Value::int)) else { break };
        out.entry(id).or_insert_with(|| value.clone());
    }
    out
}

#[derive(Debug, Clone, Default)]
pub struct ChannelInfo {
    pub name: Option<String>,
    /// '#RRGGBB'
    pub color: Option<String>,
    pub excitation: Option<f64>,
    pub emission: Option<f64>,
    pub exposure_ms: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct ZviImage {
    pub tile: i64,
    pub column: Option<i64>,
    pub row: Option<i64>,
    /// the stage position of its first plane (µm), as stored
    pub stage: Option<(f64, f64)>,
    /// (t, c, z) -> the plane (index into `Zvi::planes`)
    pub planes: BTreeMap<(u64, u64, u64), usize>,
}

#[derive(Debug, Clone)]
pub struct Zvi {
    pub path: PathBuf,
    pub width: u64,
    pub height: u64,
    /// numpy's name for one sample's type
    pub dtype: &'static str,
    /// bytes per pixel (all its samples)
    pub itemsize: u64,
    /// 1 grey, 3 colour (read as R, G, B)
    pub samples: u64,
    /// the channel numbers the items give, in order: channel c of the image is `channel_numbers[c]`
    pub channel_numbers: Vec<u64>,
    pub valid_bits: u32,
    pub pixel_format: u32,
    /// sizes t, c, z (shared by every image)
    pub sizes: [u64; 3],
    pub images: Vec<ZviImage>,
    pub channels: Vec<ChannelInfo>,
    /// x, y, z in micrometres when the scaling gives them in micrometres
    pub pixel_sizes: [Option<f64>; 3],
    /// the first plane's acquisition time (OLE date: days since 1899-12-30)
    pub acquired: Option<f64>,
    /// (stream, offset of the pixels in it) per item
    planes: Vec<(Stream, u64)>,
}

fn read_stream(path: &Path, s: &Stream, offset: u64, out: &mut [u8]) -> Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let pieces = s.pieces(offset, out.len() as u64)
        .ok_or_else(|| corrupt(format!("{}: a stream of {} bytes read at {offset} for {}", quoted(path), s.size, out.len())))?;
    let mut f = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let mut at = 0usize;
    for (pos, len) in pieces {
        f.seek(SeekFrom::Start(pos)).map_err(|e| io(path, e))?;
        f.read_exact(&mut out[at..at + len as usize]).map_err(|e| io(path, e))?;
        at += len as usize;
    }
    Ok(())
}

fn whole(path: &Path, c: &CompoundFile, name: &str) -> Result<Option<Vec<u8>>> {
    match c.streams.get(name) {
        None => Ok(None),
        Some(s) => {
            let mut b = vec![0u8; s.size as usize];
            read_stream(path, s, 0, &mut b)?;
            Ok(Some(b))
        }
    }
}

/// Whether `head` starts a Compound File Binary container (ZVI has no magic of its own: the
/// backend also asks for the suffix, `open` for the `Image/Contents` stream).
pub fn is_zvi(head: &[u8]) -> bool {
    cfb::is_cfb(head)
}

fn colour(v: i64) -> String {
    let v = v as u32;
    format!("#{:02X}{:02X}{:02X}", v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF)
}

pub fn open(path: &Path) -> Result<Zvi> {
    let at = quoted(path);
    let c = cfb::open(path)?;
    let head = whole(path, &c, "Image/Contents")?
        .ok_or_else(|| corrupt(format!("{at}: no Image/Contents stream (not a ZVI file)")))?;
    let hv = variants(&head);
    let dim = |k: usize, what: &str| hv.get(k).and_then(Value::int).filter(|v| *v > 0)
        .ok_or_else(|| corrupt(format!("{at}: Image/Contents gives no {what}")));
    let (width, height) = (dim(4, "width")? as u64, dim(5, "height")? as u64);
    // the items, in their number's order
    let mut numbers: Vec<u64> = c.streams.keys().filter_map(|k| {
        k.strip_prefix("Image/Item(")?.strip_suffix(")/Contents")?.parse().ok()
    }).collect();
    numbers.sort_unstable();
    if numbers.is_empty() {
        return Err(corrupt(format!("{at}: no image items")));
    }
    let mut planes = Vec::new();
    let mut found: Vec<(BTreeMap<i64, Value>, usize)> = Vec::new();
    let mut format: Option<(u32, u64, u32)> = None;
    for n in numbers {
        let s = c.streams[&format!("Image/Item({n})/Contents")].clone();
        let place = format!("{at} item {n}");
        let mut header = [0u8; 24];
        let (bpp_guess, plane) = match format {
            Some((_, bpp, _)) => (bpp, width * height * bpp),
            None => {
                // the first item: its header sits before the plane at the stream's end, for
                // whichever bytes per pixel fits
                let fit = [1u64, 2, 4, 8, 3, 6].into_iter().find(|&b| {
                    let p = width * height * b;
                    if s.size < p + 24 {
                        return false;
                    }
                    let mut h = [0u8; 24];
                    read_stream(path, &s, s.size - p - 24, &mut h).is_ok()
                        && u32::from_le_bytes(h[0..4].try_into().unwrap()) as u64 == width
                        && u32::from_le_bytes(h[4..8].try_into().unwrap()) as u64 == height
                        && u32::from_le_bytes(h[12..16].try_into().unwrap()) as u64 == b
                }).ok_or_else(|| corrupt(format!("{place}: no pixel header of {width} x {height} before its end")))?;
                (fit, width * height * fit)
            }
        };
        if s.size < plane + 24 {
            return Err(corrupt(format!("{place}: {} bytes, less than a {width} x {height} plane", s.size)));
        }
        let offset = s.size - plane;
        read_stream(path, &s, offset - 24, &mut header)?;
        let h: Vec<u32> = header.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
        if h[0] as u64 != width || h[1] as u64 != height || h[3] as u64 != bpp_guess {
            return Err(unsupported(format!("{place}: a plane of {} x {} x {} bytes in a {width} x {height} image (items of other sizes are not read)",
                                           h[0], h[1], h[3])));
        }
        if h[2] != 1 {
            return Err(unsupported(format!("{place}: depth {} (items holding several planes are not read)", h[2])));
        }
        match format {
            None => format = Some((h[4], h[3] as u64, h[5])),
            Some((f, _, _)) if f != h[4] => return Err(unsupported(format!("{place}: pixel format {} after {f} (mixed formats are not read)", h[4]))),
            _ => {}
        }
        let t = whole(path, &c, &format!("Image/Item({n})/Tags/Contents"))?.map(|b| tags(&b)).unwrap_or_default();
        found.push((t, planes.len()));
        planes.push((s, offset));
    }
    let (pixel_format, itemsize, valid_bits) = format.unwrap();
    // pixel formats 3 and 4 grey; 1 and 8 colour stored B, G, R (read as R, G, B)
    let (dtype, samples) = match (pixel_format, itemsize) {
        (3, 1) => ("uint8", 1),
        (4, 2) => ("uint16", 1),
        (1, 3) => ("uint8", 3),
        (8, 6) => ("uint16", 3),
        (f, b) => return Err(unsupported(format!("{at}: pixel format {f} ({b} bytes per pixel) is not read yet (8- and 16-bit grey and colour are)"))),
    };
    let index = |t: &BTreeMap<i64, Value>, id: i64| -> Result<u64> {
        match t.get(&id) {
            None | Some(Value::Empty) => Ok(0),
            Some(v) => v.int().filter(|v| *v >= 0).map(|v| v as u64).ok_or_else(|| corrupt(format!("{at}: index tag {id} is {v:?}"))),
        }
    };
    for id in TAG_OTHER_INDICES {
        let seen: std::collections::BTreeSet<i64> = found.iter().map(|(t, _)| t.get(&id).and_then(Value::int).unwrap_or(0)).collect();
        if seen.len() > 1 {
            return Err(unsupported(format!("{at}: index tag {id} varies between items ({seen:?}): not read yet")));
        }
    }
    // channels by rank: the items number them within the experiment's channel list (2 of 4
    // channels acquired: numbers 1 and 3)
    let mut channel_numbers: Vec<u64> = Vec::new();
    for (t, _) in &found {
        let ci = index(t, TAG_C)?;
        if !channel_numbers.contains(&ci) {
            channel_numbers.push(ci);
        }
    }
    channel_numbers.sort_unstable();
    let mut sizes = [1u64; 3];
    let mut by_tile: BTreeMap<i64, ZviImage> = BTreeMap::new();
    let mut channels: BTreeMap<u64, ChannelInfo> = BTreeMap::new();
    let mut acquired: Option<f64> = None;
    for (t, plane) in &found {
        let (ti, zi) = (index(t, TAG_T)?, index(t, TAG_Z)?);
        let ci = channel_numbers.binary_search(&index(t, TAG_C)?).unwrap() as u64;
        let tile = index(t, TAG_TILE)? as i64;
        sizes = [sizes[0].max(ti + 1), sizes[1].max(ci + 1), sizes[2].max(zi + 1)];
        let im = by_tile.entry(tile).or_insert_with(|| ZviImage {
            tile, column: t.get(&TAG_COLUMN).and_then(Value::int), row: t.get(&TAG_ROW).and_then(Value::int),
            stage: t.get(&TAG_STAGE_X).and_then(Value::float).zip(t.get(&TAG_STAGE_Y).and_then(Value::float)),
            planes: BTreeMap::new(),
        });
        if im.planes.insert((ti, ci, zi), *plane).is_some() {
            return Err(corrupt(format!("{at}: two items at tile {tile}, t {ti}, c {ci}, z {zi}")));
        }
        channels.entry(ci).or_insert_with(|| ChannelInfo {
            name: match t.get(&TAG_NAME) { Some(Value::Text(s)) if !s.is_empty() => Some(s.clone()), _ => None },
            color: t.get(&TAG_COLOR).and_then(Value::int).map(colour),
            excitation: t.get(&TAG_EXCITATION).and_then(Value::float).filter(|v| *v > 0.0),
            emission: t.get(&TAG_EMISSION).and_then(Value::float).filter(|v| *v > 0.0),
            exposure_ms: t.get(&TAG_EXPOSURE).and_then(Value::float),
        });
        if let Some(Value::Date(d)) = t.get(&TAG_TIME) {
            if acquired.is_none_or(|a| *d < a) && *d > 0.0 {
                acquired = Some(*d);
            }
        }
    }
    let channels = (0..sizes[1]).map(|c| channels.remove(&c).unwrap_or_default()).collect();
    // the scaling: x, y, z factors with their unit codes
    let mut pixel_sizes = [None; 3];
    if let Some(b) = whole(path, &c, "Image/Scaling/Contents")? {
        let v = variants(&b);
        for (axis, size) in pixel_sizes.iter_mut().enumerate() {
            let (f, u) = (v.get(2 + 5 * axis + 1).and_then(Value::float), v.get(2 + 5 * axis + 2).and_then(Value::int));
            if let (Some(f), Some(UNIT_MICROMETRE)) = (f, u) {
                if f > 0.0 && f.is_finite() {
                    *size = Some(f);
                }
            }
        }
    }
    Ok(Zvi {
        path: path.to_path_buf(), width, height, dtype, itemsize, samples, channel_numbers, valid_bits, pixel_format, sizes,
        images: by_tile.into_values().collect(), channels, pixel_sizes, acquired, planes,
    })
}

impl Zvi {
    pub fn plane_bytes(&self) -> u64 {
        self.width * self.height * self.itemsize
    }

    /// Image `k`'s planes t0..t1, c0..c1, z0..z1 (t slowest, whole planes) into `out`, which
    /// holds exactly their bytes; a plane the file lacks is zeros.
    pub fn read(&self, k: usize, t: (u64, u64), c: (u64, u64), z: (u64, u64), out: &mut [u8]) -> Result<()> {
        let im = self.images.get(k).ok_or_else(|| corrupt(format!("{}: no image {k}", quoted(&self.path))))?;
        let pb = self.plane_bytes() as usize;
        let n = (t.1 - t.0) * (c.1 - c.0) * (z.1 - z.0);
        if t.1 > self.sizes[0] || c.1 > self.sizes[1] || z.1 > self.sizes[2] || out.len() as u64 != n * pb as u64 {
            return Err(corrupt(format!("{} image {k}: a read outside the image or of the wrong size", quoted(&self.path))));
        }
        let mut at = 0;
        for ti in t.0..t.1 {
            for ci in c.0..c.1 {
                for zi in z.0..z.1 {
                    let dst = &mut out[at..at + pb];
                    match im.planes.get(&(ti, ci, zi)) {
                        Some(&p) => {
                            let (s, offset) = &self.planes[p];
                            read_stream(&self.path, s, *offset, dst)?;
                            if self.samples == 3 {
                                // B, G, R -> R, G, B
                                let ss = (self.itemsize / 3) as usize;
                                for px in dst.chunks_exact_mut(self.itemsize as usize) {
                                    let (b, rest) = px.split_at_mut(ss);
                                    b.swap_with_slice(&mut rest[ss..2 * ss]);
                                }
                            }
                        }
                        None => dst.fill(0),
                    }
                    at += pb;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variants_and_tags() {
        let mut b = Vec::new();
        b.extend_from_slice(&3u16.to_le_bytes());
        b.extend_from_slice(&7i32.to_le_bytes());
        b.extend_from_slice(&3u16.to_le_bytes());
        b.extend_from_slice(&2i32.to_le_bytes());
        // (Text "Cy3", 1284, 0) and (R8 0.25, 2072, 0)
        b.extend_from_slice(&8u16.to_le_bytes());
        let text: Vec<u8> = "Cy3\0".encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
        b.extend_from_slice(&(text.len() as u32).to_le_bytes());
        b.extend_from_slice(&text);
        for v in [1284i32, 0] {
            b.extend_from_slice(&3u16.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&5u16.to_le_bytes());
        b.extend_from_slice(&0.25f64.to_le_bytes());
        for v in [2072i32, 0] {
            b.extend_from_slice(&3u16.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
        let t = tags(&b);
        assert_eq!(t[&1284], Value::Text("Cy3".into()));
        assert_eq!(t[&2072], Value::Float(0.25));
        assert_eq!(colour(16711680), "#0000FF");
        assert_eq!(colour(255), "#FF0000");
    }
}
