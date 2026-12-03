//! Gatan Digital Micrograph DM3 / DM4, read in Rust (Workplan WP20), checked against
//! ncempy:
//!
//! - The file: a version (3 or 4), the root's length, the data's byte order, then a tree
//!   of tag groups and tags (names and sizes big-endian; DM4 widens counts to 8 bytes).
//!   A tag holds a number, a string, a struct or an array of them.
//! - Images: the entries of `ImageList`, each with `ImageData` (`Data`: an array whose
//!   bytes are the pixels, `DataType`, `Dimensions`, `Calibrations/Dimension` with origin,
//!   scale and units per axis). When there are several, the first is the thumbnail Digital
//!   Micrograph stores (as ncempy and Bio-Formats treat it).
//! - Pixel types: the integer and float types and binary; complex and RGB are refused
//!   (RGB only as the thumbnail, which is offered as such).

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::model::PLAN_COLUMNS;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

/// A tag's value.
#[derive(Debug, Clone)]
pub enum Value {
    Int(i64),
    Float(f64),
    Text(String),
    /// an array not read: element type, count, offset of its bytes
    Array { elem: u32, count: u64, offset: u64 },
    /// a struct or a small array of numbers
    List(Vec<Value>),
}

#[derive(Debug, Clone)]
pub enum Node {
    Group(Vec<(String, Node)>),
    Data(Value),
}

impl Node {
    pub fn get(&self, name: &str) -> Option<&Node> {
        match self {
            Node::Group(items) => items.iter().find(|(n, _)| n == name).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn path(&self, path: &[&str]) -> Option<&Node> {
        path.iter().try_fold(self, |n, p| n.get(p))
    }

    pub fn items(&self) -> &[(String, Node)] {
        match self {
            Node::Group(items) => items,
            _ => &[],
        }
    }

    pub fn int(&self) -> Option<i64> {
        match self {
            Node::Data(Value::Int(v)) => Some(*v),
            Node::Data(Value::Float(v)) => Some(*v as i64),
            _ => None,
        }
    }

    pub fn float(&self) -> Option<f64> {
        match self {
            Node::Data(Value::Int(v)) => Some(*v as f64),
            Node::Data(Value::Float(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn text(&self) -> Option<String> {
        match self {
            Node::Data(Value::Text(s)) => Some(s.clone()),
            _ => None,
        }
    }
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
    dm4: bool,
    little: bool,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let s = self.b.get(self.p..self.p + n).ok_or_else(|| corrupt(format!("Gatan DM: the tags run past the file at {}", self.p)))?;
        self.p += n;
        Ok(s)
    }

    fn be(&mut self, n: usize) -> Result<u64> {
        Ok(self.take(n)?.iter().fold(0u64, |a, &c| a << 8 | c as u64))
    }

    /// a count: 4 bytes in DM3, 8 in DM4, big-endian
    fn count(&mut self) -> Result<u64> {
        self.be(if self.dm4 { 8 } else { 4 })
    }

    fn size_of(elem: u32) -> Option<usize> {
        Some(match elem {
            2 | 4 => 2,
            3 | 5 | 6 => 4,
            7 | 11 | 12 => 8,
            8..=10 => 1,
            _ => return None,
        })
    }

    fn number(&mut self, elem: u32) -> Result<Value> {
        let n = Self::size_of(elem).ok_or_else(|| corrupt(format!("Gatan DM: a tag of type {elem}")))?;
        let s = self.take(n)?;
        let mut a = [0u8; 8];
        a[..n].copy_from_slice(s);
        let raw = if self.little { u64::from_le_bytes(a) } else { u64::from_be_bytes(a) >> (64 - 8 * n) };
        Ok(match elem {
            2 => Value::Int(raw as u16 as i16 as i64),
            3 => Value::Int(raw as u32 as i32 as i64),
            4 => Value::Int(raw as u16 as i64),
            5 => Value::Int(raw as u32 as i64),
            6 => Value::Float(f32::from_bits(raw as u32) as f64),
            7 => Value::Float(f64::from_bits(raw)),
            8 | 10 => Value::Int(raw as u8 as i64),
            9 => Value::Int(raw as u8 as i8 as i64),
            11 => Value::Int(raw as i64),
            _ => Value::Int(raw as i64),
        })
    }

    fn group(&mut self, depth: usize) -> Result<Node> {
        if depth > 64 {
            return Err(corrupt("Gatan DM: tag groups nested too deeply"));
        }
        self.take(2)?; // sorted, open
        let n = self.count()?;
        let mut items = Vec::new();
        for _ in 0..n {
            let kind = self.take(1)?[0];
            if kind == 0 {
                break;
            }
            let len = self.be(2)? as usize;
            let name = String::from_utf8_lossy(self.take(len)?).into_owned();
            if self.dm4 {
                self.be(8)?; // the tag's length
            }
            let node = match kind {
                20 => self.group(depth + 1)?,
                21 => Node::Data(self.data(name == "Data")?),
                k => return Err(corrupt(format!("Gatan DM: a tag of kind {k} at {}", self.p))),
            };
            items.push((name, node));
        }
        Ok(Node::Group(items))
    }

    fn data(&mut self, pixels: bool) -> Result<Value> {
        if self.take(4)? != b"%%%%" {
            return Err(corrupt(format!("Gatan DM: a tag without %%%% at {}", self.p - 4)));
        }
        let n = self.count()? as usize;
        if n == 0 || n > 1 << 16 {
            return Err(corrupt(format!("Gatan DM: a tag of {n} type entries")));
        }
        let info: Vec<u64> = (0..n).map(|_| self.count()).collect::<Result<_>>()?;
        match info[0] as u32 {
            15 => {
                let fields = *info.get(2).ok_or_else(|| corrupt("Gatan DM: a struct tag cut short"))? as usize;
                let types: Vec<u32> = (0..fields).map(|k| info.get(4 + 2 * k).copied().unwrap_or(0) as u32).collect();
                Ok(Value::List(types.iter().map(|&t| self.number(t)).collect::<Result<_>>()?))
            }
            18 => {
                let len = *info.get(1).ok_or_else(|| corrupt("Gatan DM: a string tag cut short"))? as usize;
                // UTF-8 where it is, else Latin-1 (Digital Micrograph writes "µm" as B5 6D)
                let s = self.take(len)?;
                Ok(Value::Text(match std::str::from_utf8(s) {
                    Ok(t) => t.to_string(),
                    Err(_) => s.iter().map(|&c| c as char).collect(),
                }))
            }
            20 => {
                let elem = *info.get(1).ok_or_else(|| corrupt("Gatan DM: an array tag cut short"))? as u32;
                if elem == 15 {
                    // an array of structs: 20, 15, name length, fields, (name length, type) per field, count
                    let fields = *info.get(3).ok_or_else(|| corrupt("Gatan DM: an array tag cut short"))? as usize;
                    let types: Vec<u32> = (0..fields).map(|k| info.get(5 + 2 * k).copied().unwrap_or(0) as u32).collect();
                    let count = *info.last().unwrap();
                    let each: usize = types.iter().map(|&t| Self::size_of(t).unwrap_or(0)).sum();
                    let offset = self.p as u64;
                    self.take(each * count as usize)?;
                    // its length in bytes (a struct element counts as 1 below): complex pixels are
                    // arrays of (real, imaginary) structs
                    return Ok(Value::Array { elem: 15, count: count * each as u64, offset });
                }
                let count = *info.get(2).ok_or_else(|| corrupt("Gatan DM: an array tag cut short"))?;
                let size = Self::size_of(elem).ok_or_else(|| corrupt(format!("Gatan DM: an array of type {elem}")))?;
                let offset = self.p as u64;
                // arrays of 16-bit units are strings (names, units)
                if elem == 4 && count <= 4096 && !pixels {
                    let units: Vec<u16> = (0..count).map(|_| match self.number(4) {
                        Ok(Value::Int(i)) => Ok(i as u16),
                        Ok(_) => Ok(0),
                        Err(e) => Err(e),
                    }).collect::<Result<_>>()?;
                    return Ok(Value::Text(String::from_utf16_lossy(&units).trim_end_matches('\0').to_string()));
                }
                self.take(size * count as usize)?;
                Ok(Value::Array { elem, count, offset })
            }
            t => self.number(t),
        }
    }
}

/// One image of `ImageList`.
#[derive(Debug, Clone)]
pub struct DmImage {
    /// the entry's position in `ImageList`
    pub entry: usize,
    pub name: Option<String>,
    pub data_type: i64,
    /// numpy dtype name; None for types not read (complex, RGB)
    pub dtype: Option<&'static str>,
    pub itemsize: usize,
    /// sizes, fastest first (x, y, then the rest)
    pub dims: Vec<u64>,
    /// per axis: scale, origin, units
    pub calibration: Vec<(f64, f64, String)>,
    pub offset: u64,
    pub nbytes: u64,
    pub thumbnail: bool,
}

#[derive(Debug)]
pub struct Dm {
    pub path: PathBuf,
    pub version: u32,
    pub little: bool,
    pub root: Node,
    pub images: Vec<DmImage>,
}

fn dtype_of(t: i64) -> Option<(&'static str, usize)> {
    Some(match t {
        1 => ("int16", 2),
        2 => ("float32", 4),
        6 => ("uint8", 1),
        7 => ("int32", 4),
        9 => ("int8", 1),
        10 => ("uint16", 2),
        11 => ("uint32", 4),
        12 => ("float64", 8),
        3 => ("complex64", 8),
        13 => ("complex128", 16),
        14 => ("uint8", 1),
        39 => ("int64", 8),
        40 => ("uint64", 8),
        _ => return None,
    })
}

pub fn is_dm(head: &[u8]) -> bool {
    head.len() >= 16 && matches!(u32::from_be_bytes([head[0], head[1], head[2], head[3]]), 3 | 4)
        && {
            let v4 = head[3] == 4;
            let order = if v4 { &head[12..16] } else { &head[8..12] };
            matches!(u32::from_be_bytes([order[0], order[1], order[2], order[3]]), 0 | 1)
        }
}

pub fn open(path: &Path) -> Result<Dm> {
    let file = std::fs::File::open(path).map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", path.display())))?;
    let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", path.display())))?;
    let b: &[u8] = &map;
    if !is_dm(b) {
        return Err(Error::new(ErrorKind::NotFormat("Gatan DM"), "not a DM3 / DM4 file"));
    }
    let version = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
    let dm4 = version == 4;
    let order_at = if dm4 { 12 } else { 8 };
    let little = u32::from_be_bytes(b[order_at..order_at + 4].try_into().unwrap()) == 1;
    let mut r = Reader { b, p: order_at + 4, dm4, little };
    let root = r.group(0)?;
    let mut images = Vec::new();
    let list = root.get("ImageList").map(Node::items).unwrap_or(&[]);
    for (entry, (_, im)) in list.iter().enumerate() {
        let Some(data) = im.get("ImageData") else { continue };
        let Some(Node::Data(arr)) = data.get("Data") else { continue };
        let (offset, nbytes) = match arr {
            Value::Array { elem, count, offset } => (*offset, *count * Reader::size_of(*elem).unwrap_or(1) as u64),
            _ => continue,
        };
        let data_type = data.get("DataType").and_then(Node::int).unwrap_or(0);
        let dims: Vec<u64> = data.get("Dimensions").map(|d| d.items().iter().filter_map(|(_, n)| n.int()).map(|v| v as u64).collect()).unwrap_or_default();
        if dims.is_empty() || dims.contains(&0) {
            continue;
        }
        let calibration: Vec<(f64, f64, String)> = data.path(&["Calibrations", "Dimension"]).map(|d| d.items().iter().map(|(_, c)| {
            (c.get("Scale").and_then(Node::float).unwrap_or(1.0), c.get("Origin").and_then(Node::float).unwrap_or(0.0),
             c.get("Units").and_then(Node::text).unwrap_or_default())
        }).collect()).unwrap_or_default();
        let (dtype, itemsize) = match dtype_of(data_type) {
            Some((d, s)) => (Some(d), s),
            None => (None, if dims.iter().product::<u64>() > 0 { (nbytes / dims.iter().product::<u64>()) as usize } else { 0 }),
        };
        let name = im.get("Name").and_then(Node::text);
        images.push(DmImage { entry, name, data_type, dtype, itemsize, dims, calibration, offset, nbytes, thumbnail: false });
    }
    if images.len() > 1 && images[0].entry == 0 {
        images[0].thumbnail = true;
    }
    for im in &images {
        if im.dtype.is_some() && im.dims.iter().product::<u64>() * im.itemsize as u64 != im.nbytes {
            return Err(corrupt(format!("Gatan DM: image {} of {:?} pixels with {} bytes", im.entry, im.dims, im.nbytes)));
        }
    }
    Ok(Dm { path: path.to_path_buf(), version, little, root, images })
}

/// The engine's plan rows (CODEC 0: raw, the image's item size) for planes `planes`
/// (index of the third and further axes, flattened) of image `k`, rows `y`, columns `x`;
/// DST byte offsets: `dst` per plane, `strides` along y, x.
pub fn plan(dm: &Dm, k: usize, planes: &[(u64, i64)], y: (i64, i64), x: (i64, i64), strides: [i64; 2]) -> Vec<[i64; PLAN_COLUMNS]> {
    let Some(im) = dm.images.get(k) else { return Vec::new() };
    let w = im.dims[0] as i64;
    let h = im.dims.get(1).copied().unwrap_or(1) as i64;
    let plane = (w * h) as u64 * im.itemsize as u64;
    planes.iter().map(|&(p, dst)| {
        [0, (im.offset + p * plane) as i64, 0, 0, -1, h, w, y.0, y.1, x.0, x.1, 0, 1, dst, strides[0], strides[1], im.itemsize as i64]
    }).collect()
}
