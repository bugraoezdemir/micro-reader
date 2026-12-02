//! An HDF5 file's objects one at a time (Workplan MR5, stage 3b): what h5py gives of
//! a group (its links), a dataset (shape, whole element type, layout, filters, fill
//! value, chunk index) and their attributes, read when asked for. The Python stand-in
//! for h5py (backends/_h5_rust.py) is built on it.

use std::collections::HashSet;
use std::path::Path;

use crate::error::{Error, ErrorKind, Result};
use crate::hdf5::structure::{self, Attribute, Chunk, Ctx, Cur, DataType, Filter};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

/// An element type as the file describes it.
#[derive(Debug, Clone, PartialEq)]
pub enum TypeDesc {
    Int { size: u64, signed: bool, big: bool },
    Float { size: u64, big: bool },
    /// fixed-length: padding (0 null-terminated, 1 null-padded, 2 space-padded), set
    /// (0 ASCII, 1 UTF-8)
    String { size: u64, pad: u8, cset: u8 },
    Bitfield { size: u64, big: bool },
    Opaque { size: u64, tag: String },
    /// members: (name, byte offset, type)
    Compound { size: u64, members: Vec<(String, u64, TypeDesc)> },
    /// kind 0: object, 1: dataset region
    Reference { size: u64, kind: u8 },
    Enum { size: u64, base: Box<TypeDesc>, names: Vec<String>, values: Vec<Vec<u8>> },
    VlenString { pad: u8, cset: u8 },
    Vlen { base: Box<TypeDesc> },
    Array { dims: Vec<u64>, base: Box<TypeDesc> },
    Time { size: u64 },
    Other { class: u8, size: u64 },
}

/// A null-terminated name; `pad8`: the field is padded to a multiple of 8 bytes.
fn name(c: &mut Cur, pad8: bool) -> Result<String> {
    let rest = &c.b[c.p.min(c.b.len())..];
    let end = rest.iter().position(|&b| b == 0).ok_or_else(|| corrupt("an HDF5 name without its end"))?;
    let s = String::from_utf8_lossy(&rest[..end]).into_owned();
    let n = if pad8 { (end + 1).div_ceil(8) * 8 } else { end + 1 };
    c.skip(n)?;
    Ok(s)
}

/// The datatype message at the cursor, whole (HDF5 File Format, IV.A.2.d).
pub(crate) fn type_desc(c: &mut Cur) -> Result<TypeDesc> {
    let cv = c.u8()?;
    let (class, version) = ((cv & 0x0f) as u8, cv >> 4);
    let bits = c.uint(3)?;
    let size = c.uint(4)?;
    let big = bits & 1 != 0;
    Ok(match class {
        0 => {
            c.skip(4)?;
            TypeDesc::Int { size, signed: bits & 0x08 != 0, big }
        }
        1 => {
            c.skip(12)?;
            TypeDesc::Float { size, big }
        }
        2 => {
            c.skip(2)?;
            TypeDesc::Time { size }
        }
        3 => TypeDesc::String { size, pad: (bits & 0x0f) as u8, cset: ((bits >> 4) & 0x0f) as u8 },
        4 => {
            c.skip(4)?;
            TypeDesc::Bitfield { size, big }
        }
        5 => {
            let n = (bits & 0xff) as usize;
            let raw = c.bytes(n)?;
            let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            TypeDesc::Opaque { size, tag: String::from_utf8_lossy(&raw[..end]).into_owned() }
        }
        6 => {
            let n = (bits & 0xffff) as usize;
            let mut members = Vec::with_capacity(n);
            for _ in 0..n {
                let m = name(c, version < 3)?;
                let offset = if version < 3 {
                    c.uint(4)?
                } else {
                    let w = if size < 1 << 8 { 1 } else if size < 1 << 16 { 2 } else if size < 1 << 24 { 3 } else { 4 };
                    c.uint(w)?
                };
                let mut dims = Vec::new();
                if version == 1 {
                    let rank = c.u8()? as usize;
                    c.skip(3 + 4 + 4)?;
                    for k in 0..4 {
                        let d = c.uint(4)?;
                        if k < rank {
                            dims.push(d);
                        }
                    }
                }
                let t = type_desc(c)?;
                let t = if dims.is_empty() { t } else { TypeDesc::Array { dims, base: Box::new(t) } };
                members.push((m, offset, t));
            }
            TypeDesc::Compound { size, members }
        }
        7 => TypeDesc::Reference { size, kind: (bits & 0x0f) as u8 },
        8 => {
            let base = type_desc(c)?;
            let n = (bits & 0xffff) as usize;
            let mut names = Vec::with_capacity(n);
            for _ in 0..n {
                names.push(name(c, version < 3)?);
            }
            let bs = match &base {
                TypeDesc::Int { size, .. } => *size as usize,
                _ => size as usize,
            };
            let mut values = Vec::with_capacity(n);
            for _ in 0..n {
                values.push(c.bytes(bs)?.to_vec());
            }
            TypeDesc::Enum { size, base: Box::new(base), names, values }
        }
        9 => {
            let base = type_desc(c)?;
            if bits & 0x0f == 1 {
                TypeDesc::VlenString { pad: ((bits >> 4) & 0x0f) as u8, cset: ((bits >> 8) & 0x0f) as u8 }
            } else {
                TypeDesc::Vlen { base: Box::new(base) }
            }
        }
        10 => {
            let rank = c.u8()? as usize;
            if version < 3 {
                c.skip(3)?;
            }
            let mut dims = Vec::with_capacity(rank);
            for _ in 0..rank {
                dims.push(c.uint(4)?);
            }
            if version < 3 {
                c.skip(4 * rank)?;
            }
            TypeDesc::Array { dims, base: Box::new(type_desc(c)?) }
        }
        _ => TypeDesc::Other { class, size },
    })
}

/// A link of a group.
#[derive(Debug, Clone, PartialEq)]
pub struct Link {
    pub name: String,
    /// "hard", "soft", "external" or "other"
    pub kind: &'static str,
    /// the object header address of a hard link
    pub addr: u64,
    /// a soft link's path; an external link's path in its file
    pub target: String,
    /// an external link's file
    pub file: String,
    pub corder: u64,
}

/// What a dataset is and where its data lies.
#[derive(Debug, Clone, PartialEq)]
pub struct DatasetInfo {
    /// None: a null dataspace; empty: a scalar
    pub shape: Option<Vec<u64>>,
    pub dtype: DataType,
    /// "compact", "contiguous", "chunked" or "virtual"
    pub layout: &'static str,
    /// contiguous: the data's byte offset in the file (None: never written)
    pub address: Option<u64>,
    /// contiguous and compact: the data's bytes
    pub size: u64,
    /// chunked: the chunk shape (without the element dimension) and its index
    pub chunk: Vec<u64>,
    pub btree: u64,
    pub compact: Vec<u8>,
    pub filters: Vec<Filter>,
    /// the fill value as stored (None: the default, zeros)
    pub fill: Option<Vec<u8>>,
    /// external raw data files the dataset's data lies in
    pub external: u64,
}

/// One object: a group, a dataset, a committed datatype or another kind.
#[derive(Debug, Clone, PartialEq)]
pub struct Object {
    /// "group", "dataset", "datatype" or "other"
    pub kind: &'static str,
    pub links: Vec<Link>,
    /// whether the group lists its links in creation order (h5py's iteration order)
    pub links_tracked: bool,
    pub attrs: Vec<Attribute>,
    /// whether the object tracks its attributes' creation order
    pub attrs_tracked: bool,
    pub dataset: Option<DatasetInfo>,
}

/// An open HDF5 file, read an object at a time.
pub struct H5 {
    ctx: Ctx,
    pub superblock: u8,
    /// the root group's object header address
    pub root: u64,
}

fn fill_value(ctx: &Ctx, msgs: &[(u16, Vec<u8>)]) -> Result<Option<Vec<u8>>> {
    if let Some((_, b)) = msgs.iter().find(|(t, _)| *t == 0x0005) {
        let mut c = ctx.cur(b);
        let version = c.u8()?;
        let defined = if version < 3 {
            c.skip(2)?;
            let d = c.u8()? != 0;
            if version == 1 || d {
                let n = c.uint(4)? as usize;
                return Ok(if d && n > 0 { Some(c.bytes(n)?.to_vec()) } else { None });
            }
            false
        } else {
            let flags = c.u8()?;
            flags & 0x20 != 0
        };
        if defined {
            let n = c.uint(4)? as usize;
            return Ok(if n > 0 { Some(c.bytes(n)?.to_vec()) } else { None });
        }
        return Ok(None);
    }
    if let Some((_, b)) = msgs.iter().find(|(t, _)| *t == 0x0004) {
        let mut c = ctx.cur(b);
        let n = c.uint(4)? as usize;
        return Ok(if n > 0 { Some(c.bytes(n)?.to_vec()) } else { None });
    }
    Ok(None)
}

fn dataset_info(ctx: &Ctx, msgs: &[(u16, Vec<u8>)]) -> Result<DatasetInfo> {
    let get = |t: u16| msgs.iter().find(|(k, _)| *k == t).map(|(_, b)| b.as_slice());
    let space = get(0x0001).ok_or_else(|| corrupt("a dataset without a dataspace"))?;
    let shape = structure::dataspace(&mut ctx.cur(space))?;
    let dt = get(0x0003).ok_or_else(|| corrupt("a dataset without a datatype"))?;
    let dtype = structure::datatype(&mut ctx.cur(dt))?;
    let filters = match get(0x000B) {
        Some(b) => structure::filters(&mut ctx.cur(b))?,
        None => Vec::new(),
    };
    let external = match get(0x0007) {
        Some(b) => {
            let mut c = ctx.cur(b);
            c.skip(4 + 2)?;
            c.uint(2)?
        }
        None => 0,
    };
    let fill = fill_value(ctx, msgs)?;
    let lay = get(0x0008).ok_or_else(|| corrupt("a dataset without a layout"))?;
    let mut c = ctx.cur(lay);
    let version = c.u8()?;
    if !matches!(version, 3 | 4) {
        return Err(Error::new(ErrorKind::Unsupported, format!("data layout version {version}")));
    }
    let mut info = DatasetInfo {
        shape, dtype, layout: "", address: None, size: 0, chunk: Vec::new(), btree: u64::MAX,
        compact: Vec::new(), filters, fill, external,
    };
    match c.u8()? {
        0 => {
            info.layout = "compact";
            info.size = c.uint(2)?;
            info.compact = c.bytes(info.size as usize)?.to_vec();
        }
        1 => {
            info.layout = "contiguous";
            let a = c.addr()?;
            info.address = (a != u64::MAX).then_some(ctx.base + a);
            info.size = c.len()?;
        }
        2 if version == 3 => {
            info.layout = "chunked";
            let rank = c.u8()? as usize;
            info.btree = c.addr()?;
            for _ in 0..rank {
                info.chunk.push(c.uint(4)?);
            }
            info.chunk.pop();
        }
        2 => return Err(Error::new(ErrorKind::Unsupported, "chunk indexes of layout version 4")),
        3 => info.layout = "virtual",
        k => return Err(corrupt(format!("layout class {k}"))),
    }
    Ok(info)
}

impl H5 {
    pub fn open(path: &Path) -> Result<H5> {
        let (ctx, superblock, root) = structure::context(path)?;
        Ok(H5 { ctx, superblock, root })
    }

    /// The object whose header is at `addr`.
    pub fn object(&self, addr: u64) -> Result<Object> {
        let m = self.ctx.messages(addr)?;
        let types: HashSet<u16> = m.iter().map(|(t, _)| *t).collect();
        let attrs = structure::attributes(&self.ctx, &m)?;
        let attrs_tracked = self.ctx.header_flags(addr)? & 0x04 != 0;
        let mut o = Object { kind: "other", links: Vec::new(), links_tracked: false, attrs, attrs_tracked, dataset: None };
        if types.contains(&0x0008) {
            o.kind = "dataset";
            o.dataset = Some(dataset_info(&self.ctx, &m)?);
        } else if [0x0011, 0x0006, 0x0002, 0x000A].iter().any(|t| types.contains(t)) {
            o.kind = "group";
            let (links, tracked) = structure::links_ordered(&self.ctx, &m)?;
            o.links_tracked = tracked;
            for ((name, kind, addr, extra), corder) in links {
                let (target, file) = match kind {
                    "soft" => (extra, String::new()),
                    "external" => {
                        let mut it = extra.split('\u{0}');
                        let f = it.next().unwrap_or("").to_string();
                        (it.next().unwrap_or("").to_string(), f)
                    }
                    _ => (String::new(), String::new()),
                };
                o.links.push(Link { name, kind, addr, target, file, corder });
            }
        } else if types.contains(&0x0003) {
            o.kind = "datatype";
        }
        Ok(o)
    }

    /// The chunks of a chunked dataset (its chunk index at `btree`, `rank` dimensions).
    pub fn chunks(&self, btree: u64, rank: usize) -> Result<Vec<Chunk>> {
        structure::chunks(&self.ctx, btree, rank)
    }

    /// The bytes of `n` variable-length elements stored as `data` (length, global
    /// heap collection, index).
    pub fn vlen(&self, data: &[u8], n: usize) -> Result<Vec<Vec<u8>>> {
        structure::vlen_strings(&self.ctx, data, n)
    }

    /// `n` bytes at file offset `offset`.
    pub fn read(&self, offset: u64, n: usize) -> Result<Vec<u8>> {
        self.ctx.at.read(offset, n)
    }

    /// The size of a heap element reference in this file (vlen data: 4 + offsets + 4).
    pub fn vlen_size(&self) -> usize {
        8 + self.ctx.offsets
    }
}
