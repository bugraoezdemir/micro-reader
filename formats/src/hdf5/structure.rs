//! An HDF5 file's datasets: their paths, shapes, data types, layouts, filters and
//! chunks, from the superblock through the group tree (HDF5 File Format
//! Specification version 3.0). What the MR5 survey found in the samples is read;
//! the rest is refused by name.

use std::cell::RefCell;
use std::collections::HashSet;
use std::fs::File;
use std::path::Path;

use crate::error::{Error, ErrorKind, Result};

const SIGNATURE: &[u8; 8] = b"\x89HDF\r\n\x1a\n";
const UNDEF: u64 = u64::MAX;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

/// Positioned reads through a small cache of 4 KB blocks.
pub(crate) struct At {
    f: File,
    pub(crate) len: u64,
    cache: RefCell<Vec<(u64, std::sync::Arc<Vec<u8>>)>>,
}

impl At {
    pub(crate) fn direct(&self, offset: u64, n: usize) -> Result<Vec<u8>> {
        let n = n.min(self.len.saturating_sub(offset) as usize);
        let mut buf = vec![0u8; n];
        let mut done = 0;
        while done < n {
            #[cfg(windows)]
            let k = std::os::windows::fs::FileExt::seek_read(&self.f, &mut buf[done..], offset + done as u64)?;
            #[cfg(unix)]
            let k = std::os::unix::fs::FileExt::read_at(&self.f, &mut buf[done..], offset + done as u64)?;
            if k == 0 {
                break;
            }
            done += k;
        }
        buf.truncate(done);
        Ok(buf)
    }

    fn block(&self, at: u64) -> Result<std::sync::Arc<Vec<u8>>> {
        if let Some(k) = self.cache.borrow().iter().position(|(b, _)| *b == at) {
            let v = self.cache.borrow()[k].1.clone();
            return Ok(v);
        }
        let v = std::sync::Arc::new(self.direct(at, 4096)?);
        let mut c = self.cache.borrow_mut();
        c.insert(0, (at, v.clone()));
        c.truncate(64);
        Ok(v)
    }

    /// Exactly `n` bytes at `offset`.
    pub(crate) fn read(&self, offset: u64, n: usize) -> Result<Vec<u8>> {
        if offset.saturating_add(n as u64) > self.len {
            return Err(Error::new(ErrorKind::Truncated, format!("{n} bytes at {offset} run past the end of the file")));
        }
        if n > 8192 {
            return self.direct(offset, n);
        }
        let mut out = Vec::with_capacity(n);
        let mut pos = offset;
        let end = offset + n as u64;
        while pos < end {
            let at = pos / 4096 * 4096;
            let b = self.block(at)?;
            let s = (pos - at) as usize;
            let take = (b.len() - s).min((end - pos) as usize);
            out.extend_from_slice(&b[s..s + take]);
            pos += take as u64;
        }
        Ok(out)
    }
}

/// A cursor over bytes already read (little-endian, the format's sizes).
pub(crate) struct Cur<'b> {
    pub(crate) b: &'b [u8],
    pub(crate) p: usize,
    pub(crate) offsets: usize,
    pub(crate) lengths: usize,
}

impl Cur<'_> {
    pub(crate) fn need(&self, n: usize) -> Result<()> {
        if self.p + n > self.b.len() {
            return Err(corrupt("an HDF5 structure ends early"));
        }
        Ok(())
    }
    pub(crate) fn u8(&mut self) -> Result<u64> {
        self.need(1)?;
        self.p += 1;
        Ok(self.b[self.p - 1] as u64)
    }
    pub(crate) fn uint(&mut self, n: usize) -> Result<u64> {
        self.need(n)?;
        let mut v = 0u64;
        for k in 0..n.min(8) {
            v |= (self.b[self.p + k] as u64) << (8 * k);
        }
        self.p += n;
        Ok(v)
    }
    pub(crate) fn addr(&mut self) -> Result<u64> {
        let n = self.offsets;
        let v = self.uint(n)?;
        Ok(if n < 8 && v == (1u64 << (8 * n)) - 1 { UNDEF } else { v })
    }
    pub(crate) fn len(&mut self) -> Result<u64> {
        let n = self.lengths;
        self.uint(n)
    }
    pub(crate) fn bytes(&mut self, n: usize) -> Result<&[u8]> {
        self.need(n)?;
        self.p += n;
        Ok(&self.b[self.p - n..self.p])
    }
    pub(crate) fn skip(&mut self, n: usize) -> Result<()> {
        self.need(n)?;
        self.p += n;
        Ok(())
    }
}

/// A dataset's element type, as numpy names it ("<u2", ">f8", "|S12", "compound", ...).
#[derive(Debug, Clone, PartialEq)]
pub struct DataType {
    pub class: u8,
    pub size: u64,
    /// numpy's descriptor for numbers and fixed strings; else a word
    pub numpy: String,
    /// the whole type (members, base types, enum names, string padding)
    pub desc: crate::hdf5::objects::TypeDesc,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    /// the chunk's first element along each dimension
    pub offset: Vec<u64>,
    pub address: u64,
    pub size: u64,
    pub filter_mask: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Layout {
    Compact { size: u64 },
    Contiguous { address: u64, size: u64 },
    Chunked { chunk: Vec<u64>, chunks: Vec<Chunk> },
    Virtual,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Filter {
    pub id: u16,
    pub flags: u16,
    pub values: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Dataset {
    pub path: String,
    pub shape: Vec<u64>,
    pub dtype: DataType,
    pub layout: Layout,
    pub filters: Vec<Filter>,
}

/// An attribute: its name, element type, dimensions (None: a null dataspace; empty:
/// a scalar), its data as stored (elements in C order) and, for variable-length
/// strings, each string's bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct Attribute {
    pub name: String,
    pub dtype: DataType,
    pub shape: Option<Vec<u64>>,
    pub data: Vec<u8>,
    pub strings: Option<Vec<Vec<u8>>>,
    /// its creation order: the message's place among the compact ones, else the dense
    /// storage's record
    pub corder: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Hdf5 {
    pub superblock: u8,
    pub datasets: Vec<Dataset>,
    /// every object's attributes: (path, "/" for the root group; its attributes)
    pub attributes: Vec<(String, Vec<Attribute>)>,
    /// links to other files: (path in this file, file, path there)
    pub external: Vec<(String, String, String)>,
    /// committed datatypes and other objects passed over
    pub notes: Vec<String>,
}

pub(crate) struct Ctx {
    pub(crate) at: At,
    pub(crate) base: u64,
    pub(crate) offsets: usize,
    pub(crate) lengths: usize,
}

impl Ctx {
    pub(crate) fn cur<'b>(&self, b: &'b [u8]) -> Cur<'b> {
        Cur { b, p: 0, offsets: self.offsets, lengths: self.lengths }
    }

    /// The flags of the object header at `addr` (version 2; 0 for version 1): bit 2
    /// says the object tracks its attributes' creation order.
    pub(crate) fn header_flags(&self, addr: u64) -> Result<u8> {
        let head = self.at.read(self.base + addr, 6.min(self.at.len.saturating_sub(self.base + addr) as usize))?;
        Ok(if head.starts_with(b"OHDR") { head[5] } else { 0 })
    }

    /// The messages of the object header at `addr`: (type, data).
    pub(crate) fn messages(&self, addr: u64) -> Result<Vec<(u16, Vec<u8>)>> {
        let a = self.base + addr;
        let head = self.at.read(a, 16.min((self.at.len - a) as usize))?;
        let mut out = Vec::new();
        if head.starts_with(b"OHDR") {
            let first = self.at.read(a, 6)?;
            let flags = first[5];
            let mut p = a + 6;
            if flags & 0x20 != 0 {
                p += 16;
            }
            if flags & 0x10 != 0 {
                p += 4;
            }
            let n = 1usize << (flags & 3);
            let sz = self.at.read(p, n)?;
            let size = self.cur(&sz).uint(n)?;
            p += n as u64;
            let mut blocks: Vec<(u64, u64, bool)> = vec![(p, size, false)];
            let mut seen = HashSet::new();
            while let Some((start, length, ochk)) = blocks.pop() {
                if !seen.insert(start) || seen.len() > 10_000 {
                    continue;
                }
                let data = self.at.read(start, length as usize)?;
                let mut c = self.cur(&data);
                if ochk && c.bytes(4)? != b"OCHK" {
                    return Err(corrupt(format!("no OCHK continuation block at {start}")));
                }
                let end = if ochk { data.len().saturating_sub(4) } else { data.len() };
                while c.p + 4 <= end {
                    let t = c.u8()? as u16;
                    let s = c.uint(2)? as usize;
                    let _mflags = c.u8()?;
                    if flags & 0x04 != 0 {
                        c.skip(2)?;
                    }
                    if c.p + s > end {
                        break;
                    }
                    let body = c.bytes(s)?.to_vec();
                    if t == 0x10 {
                        let mut m = self.cur(&body);
                        let (o, l) = (m.addr()?, m.len()?);
                        blocks.push((self.base + o, l, true));
                    }
                    out.push((t, body));
                }
            }
        } else if head.first() == Some(&1) {
            let n = u16::from_le_bytes([head[2], head[3]]) as usize;
            let size = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as u64;
            let mut blocks: Vec<(u64, u64)> = vec![(a + 16, size)];
            let mut seen = HashSet::new();
            while let Some((start, length)) = blocks.pop() {
                if !seen.insert(start) || out.len() > n + 64 {
                    continue;
                }
                let data = self.at.read(start, length as usize)?;
                let mut c = self.cur(&data);
                while c.p + 8 <= data.len() && out.len() < n {
                    let t = c.uint(2)? as u16;
                    let s = c.uint(2)? as usize;
                    c.skip(4)?;
                    if c.p + s > data.len() {
                        break;
                    }
                    let body = c.bytes(s)?.to_vec();
                    if t == 0x10 {
                        let mut m = self.cur(&body);
                        let (o, l) = (m.addr()?, m.len()?);
                        blocks.push((self.base + o, l));
                    }
                    out.push((t, body));
                }
            }
        } else {
            return Err(corrupt(format!("no object header at {addr}")));
        }
        Ok(out)
    }

    /// The null-terminated name at `offset` of a local heap's data.
    fn heap_name(&self, heap: &[u8], offset: u64) -> String {
        let s = &heap[(offset as usize).min(heap.len())..];
        let end = s.iter().position(|&c| c == 0).unwrap_or(s.len());
        String::from_utf8_lossy(&s[..end]).into_owned()
    }

    /// A local heap's data segment.
    fn local_heap(&self, addr: u64) -> Result<Vec<u8>> {
        let hdr = self.at.read(self.base + addr, 8 + 2 * self.lengths + self.offsets)?;
        if &hdr[..4] != b"HEAP" {
            return Err(corrupt(format!("no local heap at {addr}")));
        }
        let mut c = self.cur(&hdr);
        c.skip(8)?;
        let size = c.len()?;
        let _free = c.len()?;
        let data = c.addr()?;
        self.at.read(self.base + data, size as usize)
    }

    /// The (name, object header address) of a symbol-table group.
    fn symbol_table(&self, btree: u64, heap: u64) -> Result<Vec<(String, u64)>> {
        let names = self.local_heap(heap)?;
        let mut out = Vec::new();
        let mut stack = vec![btree];
        let mut seen = HashSet::new();
        while let Some(node) = stack.pop() {
            if !seen.insert(node) {
                continue;
            }
            let head = self.at.read(self.base + node, 8 + 2 * self.offsets)?;
            if &head[..4] != b"TREE" {
                return Err(corrupt(format!("no group B-tree node at {node}")));
            }
            let (ty, level) = (head[4], head[5]);
            if ty != 0 {
                return Err(corrupt("a group B-tree of another kind"));
            }
            let entries = u16::from_le_bytes([head[6], head[7]]) as usize;
            let body = self.at.read(self.base + node + 8 + 2 * self.offsets as u64,
                                    (entries + 1) * self.lengths + entries * self.offsets)?;
            let mut c = self.cur(&body);
            let mut children = Vec::new();
            for _ in 0..entries {
                c.len()?;
                children.push(c.addr()?);
            }
            if level > 0 {
                stack.extend(children.into_iter().rev());
                continue;
            }
            for snod in children {
                let h = self.at.read(self.base + snod, 8)?;
                if &h[..4] != b"SNOD" {
                    return Err(corrupt(format!("no symbol node at {snod}")));
                }
                let n = u16::from_le_bytes([h[6], h[7]]) as usize;
                let entry = 2 * self.offsets + 24;
                let data = self.at.read(self.base + snod + 8, n * entry)?;
                let mut c = self.cur(&data);
                for _ in 0..n {
                    let name_at = c.addr()?;
                    let header = c.addr()?;
                    c.skip(24)?;
                    out.push((self.heap_name(&names, name_at), header));
                }
            }
        }
        Ok(out)
    }
}

/// numpy's descriptor of a datatype message.
pub(crate) fn datatype(c: &mut Cur) -> Result<DataType> {
    let mut whole = Cur { b: c.b, p: c.p, offsets: c.offsets, lengths: c.lengths };
    let first = c.b.get(c.p).copied().unwrap_or(0);
    let cv = c.u8()?;
    let (class, _version) = ((cv & 0x0f) as u8, cv >> 4);
    let bits = c.uint(3)?;
    let size = c.uint(4)?;
    let order = |big: bool| if size == 1 { "|" } else if big { ">" } else { "<" };
    let numpy = match class {
        0 => {
            let signed = bits & 0x08 != 0;
            format!("{}{}{size}", order(bits & 1 != 0), if signed { "i" } else { "u" })
        }
        1 => format!("{}f{size}", order(bits & 1 != 0)),
        3 => format!("|S{size}"),
        4 => format!("{}u{size}", order(bits & 1 != 0)),
        5 => format!("|V{size}"),
        6 => "compound".into(),
        7 => "reference".into(),
        8 => "enum".into(),
        9 => if bits & 0x0f == 1 { "vlen-str".into() } else { "vlen".into() },
        10 => "array".into(),
        _ => format!("class{class}"),
    };
    let desc = crate::hdf5::objects::type_desc(&mut whole)
        .unwrap_or(crate::hdf5::objects::TypeDesc::Other { class: first & 0x0f, size });
    Ok(DataType { class, size, numpy, desc })
}

/// The dataspace message: the current dimensions (a scalar: no dimensions).
pub(crate) fn dataspace(c: &mut Cur) -> Result<Option<Vec<u64>>> {
    let version = c.u8()?;
    let rank = c.u8()? as usize;
    let flags = c.u8()?;
    let kind = if version == 1 {
        c.skip(5)?;
        1
    } else {
        c.u8()?
    };
    if kind == 2 {
        return Ok(None);
    }
    let mut dims = Vec::with_capacity(rank);
    for _ in 0..rank {
        dims.push(c.len()?);
    }
    let _ = flags;
    Ok(Some(dims))
}

pub(crate) fn filters(c: &mut Cur) -> Result<Vec<Filter>> {
    let version = c.u8()?;
    let n = c.u8()? as usize;
    if version == 1 {
        c.skip(6)?;
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let id = c.uint(2)? as u16;
        let name_len = if version == 1 || id >= 256 { c.uint(2)? as usize } else { 0 };
        let flags = c.uint(2)? as u16;
        let nv = c.uint(2)? as usize;
        if version == 1 {
            c.skip(name_len.div_ceil(8) * 8)?;
        } else {
            c.skip(name_len)?;
        }
        let mut values = Vec::with_capacity(nv);
        for _ in 0..nv {
            values.push(c.uint(4)? as u32);
        }
        if version == 1 && nv % 2 == 1 {
            c.skip(4)?;
        }
        out.push(Filter { id, flags, values });
    }
    Ok(out)
}

/// The chunks a version 1 B-tree (node type 1) indexes, in key order.
pub(crate) fn chunks(ctx: &Ctx, btree: u64, rank: usize) -> Result<Vec<Chunk>> {
    let mut out = Vec::new();
    if btree == UNDEF {
        return Ok(out);
    }
    let key = 8 + 8 * (rank + 1);
    let mut stack = vec![btree];
    let mut seen = HashSet::new();
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        let head = ctx.at.read(ctx.base + node, 8 + 2 * ctx.offsets)?;
        if &head[..4] != b"TREE" || head[4] != 1 {
            return Err(corrupt(format!("no chunk B-tree node at {node}")));
        }
        let level = head[5];
        let entries = u16::from_le_bytes([head[6], head[7]]) as usize;
        let body = ctx.at.read(ctx.base + node + 8 + 2 * ctx.offsets as u64,
                               (entries + 1) * key + entries * ctx.offsets)?;
        let mut c = ctx.cur(&body);
        let mut level_children = Vec::new();
        for _ in 0..entries {
            let size = c.uint(4)?;
            let mask = c.uint(4)? as u32;
            let mut offset = Vec::with_capacity(rank);
            for _ in 0..rank {
                offset.push(c.uint(8)?);
            }
            c.skip(8)?;
            let child = c.addr()?;
            if level > 0 {
                level_children.push(child);
            } else {
                out.push(Chunk { offset, address: ctx.base + child, size, filter_mask: mask });
            }
        }
        stack.extend(level_children.into_iter().rev());
    }
    Ok(out)
}

fn dataset(ctx: &Ctx, path: &str, msgs: &[(u16, Vec<u8>)]) -> Result<Dataset> {
    let get = |t: u16| msgs.iter().find(|(k, _)| *k == t).map(|(_, b)| b.as_slice());
    let space = get(0x0001).ok_or_else(|| corrupt(format!("{path}: a dataset without a dataspace")))?;
    let shape = dataspace(&mut ctx.cur(space))?.unwrap_or_default();
    let dt = get(0x0003).ok_or_else(|| corrupt(format!("{path}: a dataset without a datatype")))?;
    let dtype = datatype(&mut ctx.cur(dt))?;
    let filters = match get(0x000B) {
        Some(b) => filters(&mut ctx.cur(b))?,
        None => Vec::new(),
    };
    let lay = get(0x0008).ok_or_else(|| corrupt(format!("{path}: a dataset without a layout")))?;
    let mut c = ctx.cur(lay);
    let version = c.u8()?;
    if !matches!(version, 3 | 4) {
        return Err(unsupported(format!("{path}: data layout version {version}")));
    }
    let layout = match c.u8()? {
        0 => Layout::Compact { size: c.uint(2)? },
        1 => Layout::Contiguous { address: { let a = c.addr()?; if a == UNDEF { UNDEF } else { ctx.base + a } }, size: c.len()? },
        2 if version == 3 => {
            let rank = c.u8()? as usize;
            let btree = c.addr()?;
            let mut chunk = Vec::with_capacity(rank);
            for _ in 0..rank {
                chunk.push(c.uint(4)?);
            }
            chunk.pop();
            Layout::Chunked { chunks: chunks(ctx, btree, rank.saturating_sub(1))?, chunk }
        }
        2 => return Err(unsupported(format!("{path}: chunk indexes of layout version 4"))),
        3 => Layout::Virtual,
        k => return Err(corrupt(format!("{path}: layout class {k}"))),
    };
    Ok(Dataset { path: path.to_string(), shape, dtype, layout, filters })
}

/// Every dataset of the HDF5 file at `path`, in the order h5py's `visititems` finds
/// them (each group's links by name); a group reached twice is walked once.
pub fn open(path: &Path) -> Result<Hdf5> {
    let (ctx, version, root) = context(path)?;
    let mut out = Hdf5 { superblock: version, ..Default::default() };
    let mut seen: HashSet<u64> = HashSet::new();
    let root_msgs = ctx.messages(root)?;
    let attrs = attributes(&ctx, &root_msgs)?;
    out.attributes.push(("/".into(), attrs));
    walk(&ctx, root, "", &mut out, &mut seen)?;
    Ok(out)
}

/// The file's reading context, superblock version and root group address.
pub(crate) fn context(path: &Path) -> Result<(Ctx, u8, u64)> {
    let f = File::open(path)?;
    let len = f.metadata()?.len();
    let at = At { f, len, cache: RefCell::new(Vec::new()) };
    let mut start = None;
    for k in std::iter::once(0u64).chain((0..24).map(|k| 512u64 << k)) {
        if k + 8 > len {
            break;
        }
        if at.read(k, 8)? == SIGNATURE {
            start = Some(k);
            break;
        }
    }
    let start = start.ok_or_else(|| Error::new(ErrorKind::NotFormat("HDF5"), "no HDF5 signature"))?;
    let sb = at.read(start, 128.min((len - start) as usize))?;
    let version = sb[8];
    let (offsets, lengths, base, root) = match version {
        0 | 1 => {
            let (o, l) = (sb[13] as usize, sb[14] as usize);
            let mut c = Cur { b: &sb, p: 24 + if version == 1 { 4 } else { 0 }, offsets: o, lengths: l };
            let base = c.addr()?;
            c.addr()?;
            c.addr()?;
            c.addr()?;
            c.addr()?;
            let root = c.addr()?;
            (o, l, if base == UNDEF { start } else { base }, root)
        }
        2 | 3 => {
            let (o, l) = (sb[9] as usize, sb[10] as usize);
            let mut c = Cur { b: &sb, p: 12, offsets: o, lengths: l };
            let base = c.addr()?;
            c.addr()?;
            c.addr()?;
            let root = c.addr()?;
            (o, l, if base == UNDEF { start } else { base }, root)
        }
        v => return Err(unsupported(format!("HDF5 superblock version {v}"))),
    };
    Ok((Ctx { at, base, offsets, lengths }, version, root))
}

/// The links of a group: (name, kind, target) by name; kind "hard" (target: the
/// object header address), "soft" or "external".
pub(crate) fn links(ctx: &Ctx, msgs: &[(u16, Vec<u8>)]) -> Result<Vec<(String, &'static str, u64, String)>> {
    Ok(links_ordered(ctx, msgs)?.0.into_iter().map(|(l, _)| l).collect())
}

/// A link: (name, kind, target address, external "file\0object").
pub(crate) type LinkTuple = (String, &'static str, u64, String);

/// The links of a group by name (byte order, HDF5's name index), each with its
/// creation order, and whether the group tracks creation order (its link info
/// message says so; h5py then lists the links in that order).
pub(crate) fn links_ordered(ctx: &Ctx, msgs: &[(u16, Vec<u8>)]) -> Result<(Vec<(LinkTuple, u64)>, bool)> {
    let mut out = Vec::new();
    let mut tracked = false;
    if let Some((_, st)) = msgs.iter().find(|(t, _)| *t == 0x0011) {
        let mut c = ctx.cur(st);
        let (btree, heap) = (c.addr()?, c.addr()?);
        for (name, addr) in ctx.symbol_table(btree, heap)? {
            out.push(((name, "hard", addr, String::new()), 0));
        }
    }
    for (_, b) in msgs.iter().filter(|(t, _)| *t == 0x0006) {
        out.push(link_message_ordered(ctx, b)?);
    }
    if let Some((_, li)) = msgs.iter().find(|(t, _)| *t == 0x0002) {
        let mut c = ctx.cur(li);
        let _v = c.u8()?;
        let flags = c.u8()?;
        tracked = flags & 1 != 0;
        if flags & 1 != 0 {
            c.skip(8)?;
        }
        let heap = c.addr()?;
        let names = c.addr()?;
        if heap != UNDEF {
            let h = FractalHeap::open(ctx, heap)?;
            for id in btree2_records(ctx, names, 5)? {
                // a type-5 record: the name's hash (4 bytes), then the heap ID
                let msg = h.object(ctx, &id[4..])?;
                out.push(link_message_ordered(ctx, &msg)?);
            }
        }
    }
    // h5py's visititems goes by name (the name index), in byte order
    out.sort_by(|a, b| a.0.0.as_bytes().cmp(b.0.0.as_bytes()));
    Ok((out, tracked))
}

/// One link message: ((name, kind, target address, external "file\0object"), the
/// link's creation order (0 when the file keeps none)).
pub(crate) fn link_message_ordered(ctx: &Ctx, b: &[u8]) -> Result<(LinkTuple, u64)> {
    let mut c = ctx.cur(b);
    let _v = c.u8()?;
    let flags = c.u8()?;
    let kind = if flags & 0x08 != 0 { c.u8()? } else { 0 };
    let corder = if flags & 0x04 != 0 { c.uint(8)? } else { 0 };
    if flags & 0x10 != 0 {
        c.skip(1)?;
    }
    let n = c.uint(1 << (flags & 3))? as usize;
    let name = String::from_utf8_lossy(c.bytes(n)?).into_owned();
    Ok((match kind {
        0 => (name, "hard", c.addr()?, String::new()),
        1 => {
            let n = c.uint(2)? as usize;
            (name, "soft", 0, String::from_utf8_lossy(c.bytes(n)?).into_owned())
        }
        64 => {
            let n = c.uint(2)? as usize;
            let raw = c.bytes(n)?;
            let parts: Vec<String> = raw.get(1..).unwrap_or(&[]).split(|&b| b == 0)
                .map(|p| String::from_utf8_lossy(p).into_owned()).collect();
            (name, "external", 0, format!("{}\u{0}{}", parts.first().cloned().unwrap_or_default(),
                                            parts.get(1).cloned().unwrap_or_default()))
        }
        k => (name, "other", k, String::new()),
    }, corder))
}

/// Bytes to encode values up to `n` (HDF5's H5VM_limit_enc_size).
fn enc_size(n: u64) -> usize {
    ((64 - n.max(1).leading_zeros()) as usize - 1) / 8 + 1
}

/// The records of the version 2 B-tree at `addr` (of record type `kind`), in key order.
fn btree2_records(ctx: &Ctx, addr: u64, kind: u8) -> Result<Vec<Vec<u8>>> {
    let h = ctx.at.read(ctx.base + addr, 16 + ctx.offsets + 2 + ctx.lengths)?;
    if &h[..4] != b"BTHD" {
        return Err(corrupt(format!("no v2 B-tree header at {addr}")));
    }
    if h[5] != kind {
        return Err(corrupt(format!("a v2 B-tree of record type {} where {kind} was expected", h[5])));
    }
    let mut c = ctx.cur(&h);
    c.skip(6)?;
    let node_size = c.uint(4)? as usize;
    let rs = c.uint(2)? as usize;
    let depth = c.uint(2)? as usize;
    c.skip(2)?;
    let root = c.addr()?;
    let root_n = c.uint(2)? as usize;
    if root == UNDEF || root_n == 0 {
        return Ok(Vec::new());
    }
    // the most records a node of each level holds, and under it (H5B2__hdr_init)
    let mut max_n = vec![((node_size - 10) / rs) as u64];
    let mut cum = vec![max_n[0]];
    for u in 1..=depth {
        let cnt = enc_size(max_n[u - 1]);
        let tot = if u - 1 == 0 { 0 } else { enc_size(cum[u - 1]) };
        let ptr = ctx.offsets + cnt + tot;
        let n = ((node_size - 10 - ptr) / (rs + ptr)) as u64;
        max_n.push(n);
        cum.push((n + 1) * cum[u - 1] + n);
    }
    let mut out = Vec::new();
    // (node address, records in it, its depth)
    #[allow(clippy::too_many_arguments)]
    fn walk(ctx: &Ctx, at: u64, n: usize, d: usize, rs: usize, max_n: &[u64], cum: &[u64],
            out: &mut Vec<Vec<u8>>) -> Result<()> {
        let sig: &[u8] = if d == 0 { b"BTLF" } else { b"BTIN" };
        let cnt = if d > 0 { enc_size(max_n[d - 1]) } else { 0 };
        let tot = if d > 1 { enc_size(cum[d - 1]) } else { 0 };
        let size = 6 + n * rs + if d > 0 { (n + 1) * (ctx.offsets + cnt + tot) } else { 0 };
        let b = ctx.at.read(ctx.base + at, size)?;
        if &b[..4] != sig {
            return Err(corrupt(format!("no v2 B-tree node at {at}")));
        }
        let records: Vec<Vec<u8>> = (0..n).map(|k| b[6 + k * rs..6 + (k + 1) * rs].to_vec()).collect();
        if d == 0 {
            out.extend(records);
            return Ok(());
        }
        let mut c = ctx.cur(&b[6 + n * rs..]);
        let mut kids = Vec::with_capacity(n + 1);
        for _ in 0..=n {
            let a = c.addr()?;
            let k = c.uint(cnt)? as usize;
            c.skip(tot)?;
            kids.push((a, k));
        }
        for (k, (a, kn)) in kids.into_iter().enumerate() {
            walk(ctx, a, kn, d - 1, rs, max_n, cum, out)?;
            if k < n {
                out.push(records[k].clone());
            }
        }
        Ok(())
    }
    walk(ctx, root, root_n, depth, rs, &max_n, &cum, &mut out)?;
    Ok(out)
}

/// A fractal heap (without I/O filters): managed objects in its blocks, tiny ones in
/// their IDs, huge ones apart (found through the heap's v2 B-tree).
struct FractalHeap {
    id_len: usize,
    huge_btree: u64,
    off_size: usize,
    len_size: usize,
    width: usize,
    start: u64,
    max_direct: u64,
    root: u64,
    root_rows: usize,
}

impl FractalHeap {
    fn open(ctx: &Ctx, addr: u64) -> Result<Self> {
        let h = ctx.at.read(ctx.base + addr, 22 + 12 * ctx.lengths + 3 * ctx.offsets + 16)?;
        if &h[..4] != b"FRHP" {
            return Err(corrupt(format!("no fractal heap at {addr}")));
        }
        let mut c = ctx.cur(&h);
        c.skip(5)?;
        let id_len = c.uint(2)? as usize;
        let filters = c.uint(2)?;
        if filters != 0 {
            return Err(unsupported("a fractal heap with I/O filters"));
        }
        let _flags = c.u8()?;
        let max_man = c.uint(4)?;
        c.len()?;
        let huge_btree = c.addr()?;
        c.len()?;
        c.addr()?;
        for _ in 0..8 {
            c.len()?;
        }
        let width = c.uint(2)? as usize;
        let start = c.len()?;
        let max_direct = c.len()?;
        let max_heap_bits = c.uint(2)?;
        let _start_rows = c.uint(2)?;
        let root = c.addr()?;
        let root_rows = c.uint(2)? as usize;
        let off_size = (max_heap_bits as usize).div_ceil(8);
        // H5HF: the smaller of the direct block size's offset bytes and the largest object's
        let len_size = ((max_direct.max(1).trailing_zeros() as usize).div_ceil(8)).min(enc_size(max_man));
        Ok(FractalHeap { id_len, huge_btree, off_size, len_size, width, start, max_direct, root, root_rows })
    }

    fn row_size(&self, r: usize) -> u64 {
        if r <= 1 { self.start } else { self.start << (r - 1) }
    }

    /// The managed object a heap ID names.
    fn object(&self, ctx: &Ctx, id: &[u8]) -> Result<Vec<u8>> {
        let kind = id.first().map(|b| (b >> 4) & 3).ok_or_else(|| corrupt("an empty fractal heap ID"))?;
        if kind == 2 {
            // tiny: the object is in the ID (its length in the low bits, or 12 bits when extended)
            let (len, at) = if self.id_len <= 18 {
                ((id[0] & 0x0f) as usize + 1, 1)
            } else {
                ((((id[0] & 0x0f) as usize) << 8 | *id.get(1).unwrap_or(&0) as usize) + 1, 2)
            };
            return Ok(id.get(at..at + len).ok_or_else(|| corrupt("a tiny fractal heap object cut short"))?.to_vec());
        }
        if kind == 1 {
            // huge: the address and length in the ID when they fit, else its key in the
            // heap's v2 B-tree (record type 1: address, length, ID)
            let mut c = ctx.cur(&id[1..]);
            if self.id_len >= 1 + ctx.offsets + ctx.lengths {
                let (a, n) = (c.addr()?, c.len()?);
                return ctx.at.read(ctx.base + a, n as usize);
            }
            let key_len = (self.id_len - 1).min(8);
            let key = c.uint(key_len)?;
            for rec in btree2_records(ctx, self.huge_btree, 1)? {
                let mut r = ctx.cur(&rec);
                let (a, n) = (r.addr()?, r.len()?);
                if r.uint(key_len.min(rec.len().saturating_sub(ctx.offsets + ctx.lengths)))? == key {
                    return ctx.at.read(ctx.base + a, n as usize);
                }
            }
            return Err(corrupt(format!("no huge fractal heap object {key}")));
        }
        if kind != 0 {
            return Err(corrupt("a fractal heap ID of an unknown kind"));
        }
        let mut c = ctx.cur(&id[1..]);
        let offset = c.uint(self.off_size)?;
        let length = c.uint(self.len_size)? as usize;
        let (mut block, mut block_off, mut rows) = (self.root, 0u64, self.root_rows);
        let mut guard = 0;
        loop {
            guard += 1;
            if guard > 64 {
                return Err(corrupt("a fractal heap nested too deep"));
            }
            if rows == 0 {
                return ctx.at.read(ctx.base + block + (offset - block_off), length);
            }
            // an indirect block: rows x width children, row by row
            let entries = rows * self.width;
            let head = 5 + ctx.offsets + self.off_size;
            let b = ctx.at.read(ctx.base + block, head + entries * ctx.offsets)?;
            if &b[..4] != b"FHIB" {
                return Err(corrupt(format!("no fractal heap indirect block at {block}")));
            }
            let mut c = ctx.cur(&b[head..]);
            let mut at = block_off;
            let mut next = None;
            for r in 0..rows {
                let size = self.row_size(r);
                for _ in 0..self.width {
                    let child = c.addr()?;
                    if (at..at + size).contains(&offset) {
                        next = Some((child, at, size));
                    }
                    at += size;
                }
            }
            let Some((child, off, size)) = next else {
                return Err(corrupt("a fractal heap object outside its heap"));
            };
            if child == UNDEF {
                return Err(corrupt("a fractal heap object in a block never written"));
            }
            block = child;
            block_off = off;
            rows = if size <= self.max_direct {
                0
            } else {
                // a child indirect block: rows to hold its size
                let per = self.start * self.width as u64;
                (size / per.max(1)).trailing_zeros() as usize + 1
            };
        }
    }
}

/// The element type of a message's datatype field, a shared one (a committed
/// datatype) looked up.
pub(crate) fn shared_or_inline(ctx: &Ctx, b: &[u8], shared: bool) -> Result<DataType> {
    if !shared {
        return datatype(&mut ctx.cur(b));
    }
    let mut c = ctx.cur(b);
    let version = c.u8()?;
    let addr = match version {
        1 => {
            c.skip(7)?;
            c.addr()?
        }
        2 => {
            c.u8()?;
            c.addr()?
        }
        3 => {
            let kind = c.u8()?;
            if kind != 2 {
                return Err(unsupported("a datatype shared in the shared-message heap"));
            }
            c.addr()?
        }
        v => return Err(corrupt(format!("shared message version {v}"))),
    };
    let m = ctx.messages(addr)?;
    let (_, dt) = m.iter().find(|(t, _)| *t == 0x0003)
        .ok_or_else(|| corrupt(format!("no datatype in the committed type at {addr}")))?;
    datatype(&mut ctx.cur(dt))
}

/// The strings of variable-length string elements: per element (length, global heap
/// collection, object index), read from the global heap.
pub(crate) fn vlen_strings(ctx: &Ctx, data: &[u8], n: usize) -> Result<Vec<Vec<u8>>> {
    let mut c = ctx.cur(data);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let len = c.uint(4)? as usize;
        let coll = c.addr()?;
        let index = c.uint(4)?;
        if coll == UNDEF || len == 0 {
            out.push(Vec::new());
            continue;
        }
        let h = ctx.at.read(ctx.base + coll, 8 + ctx.lengths)?;
        if &h[..4] != b"GCOL" {
            return Err(corrupt(format!("no global heap collection at {coll}")));
        }
        let size = ctx.cur(&h[8..]).len()? as usize;
        let body = ctx.at.read(ctx.base + coll, size)?;
        let mut g = ctx.cur(&body);
        g.skip(8 + ctx.lengths)?;
        let mut found = None;
        while g.p + 8 + ctx.lengths <= body.len() {
            let idx = g.uint(2)?;
            g.skip(6)?;
            let osize = g.len()? as usize;
            if idx == 0 {
                break;
            }
            let start = g.p;
            if idx == index {
                found = Some(body[start..(start + osize).min(body.len())].to_vec());
                break;
            }
            g.p = start + osize.div_ceil(8) * 8;
        }
        let obj = found.ok_or_else(|| corrupt(format!("no object {index} in the global heap at {coll}")))?;
        out.push(obj[..len.min(obj.len())].to_vec());
    }
    Ok(out)
}

/// An attribute message.
fn attribute(ctx: &Ctx, b: &[u8]) -> Result<Attribute> {
    let mut c = ctx.cur(b);
    let version = c.u8()?;
    let flags = c.u8()?;
    let name_len = c.uint(2)? as usize;
    let dt_len = c.uint(2)? as usize;
    let ds_len = c.uint(2)? as usize;
    if version == 3 {
        c.skip(1)?;
    }
    let pad = |n: usize| if version == 1 { n.div_ceil(8) * 8 } else { n };
    let raw_name = c.bytes(pad(name_len))?;
    let name_bytes = &raw_name[..name_len.min(raw_name.len())];
    let end = name_bytes.iter().position(|&x| x == 0).unwrap_or(name_bytes.len());
    let name = String::from_utf8_lossy(&name_bytes[..end]).into_owned();
    let dt_raw = c.bytes(pad(dt_len))?.to_vec();
    let ds_raw = c.bytes(pad(ds_len))?.to_vec();
    let dtype = shared_or_inline(ctx, &dt_raw[..dt_len.min(dt_raw.len())], version > 1 && flags & 1 != 0)?;
    if version > 1 && flags & 2 != 0 {
        return Err(unsupported("an attribute with a shared dataspace"));
    }
    let shape = dataspace(&mut ctx.cur(&ds_raw))?;
    let n = shape.as_ref().map_or(0, |d| d.iter().product::<u64>()) as usize;
    let size = if dtype.class == 9 { 4 + ctx.offsets + 4 } else { dtype.size as usize };
    let data = c.bytes((n * size).min(c.b.len() - c.p))?.to_vec();
    let strings = if dtype.class == 9 { Some(vlen_strings(ctx, &data, n)?) } else { None };
    Ok(Attribute { name, dtype, shape, data, strings, corder: 0 })
}

/// An object's attributes: its attribute messages, then those in dense storage
/// (an attribute info message: fractal heap + v2 B-tree of names, record type 8).
pub(crate) fn attributes(ctx: &Ctx, msgs: &[(u16, Vec<u8>)]) -> Result<Vec<Attribute>> {
    let mut out = Vec::new();
    for (k, (_, b)) in msgs.iter().filter(|(t, _)| *t == 0x000C).enumerate() {
        let mut a = attribute(ctx, b)?;
        a.corder = k as u64;
        out.push(a);
    }
    if let Some((_, ai)) = msgs.iter().find(|(t, _)| *t == 0x0015) {
        let mut c = ctx.cur(ai);
        let _v = c.u8()?;
        let flags = c.u8()?;
        if flags & 1 != 0 {
            c.skip(2)?;
        }
        let heap = c.addr()?;
        let names = c.addr()?;
        if heap != UNDEF && names != UNDEF {
            let h = FractalHeap::open(ctx, heap)?;
            for rec in btree2_records(ctx, names, 8)? {
                // a type-8 record: the heap ID (8 bytes), flags, creation order, hash
                let msg = h.object(ctx, &rec[..8])?;
                let mut a = attribute(ctx, &msg)?;
                a.corder = rec.get(9..13).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as u64).unwrap_or(0);
                out.push(a);
            }
        }
    }
    Ok(out)
}

fn walk(ctx: &Ctx, addr: u64, path: &str, out: &mut Hdf5, seen: &mut HashSet<u64>) -> Result<()> {
    let msgs = ctx.messages(addr)?;
    for (name, kind, target, extra) in links(ctx, &msgs)? {
        let p = if path.is_empty() { name.clone() } else { format!("{path}/{name}") };
        match kind {
            "hard" => {
                if !seen.insert(target) {
                    continue;
                }
                let m = ctx.messages(target)?;
                let types: HashSet<u16> = m.iter().map(|(t, _)| *t).collect();
                if types.contains(&0x0008) {
                    let attrs = attributes(ctx, &m)?;
                    out.attributes.push((p.clone(), attrs));
                    out.datasets.push(dataset(ctx, &p, &m)?);
                } else if types.contains(&0x0011) || types.contains(&0x0006) || types.contains(&0x0002) {
                    let attrs = attributes(ctx, &m)?;
                    out.attributes.push((p.clone(), attrs));
                    walk(ctx, target, &p, out, seen)?;
                } else if types.contains(&0x0003) {
                    out.notes.push(format!("{p}: a committed datatype"));
                } else {
                    // a group with no links at all
                    if !types.contains(&0x0001) {
                        continue;
                    }
                    out.notes.push(format!("{p}: an object of messages {types:?}"));
                }
            }
            "external" => {
                let mut it = extra.split('\u{0}');
                out.external.push((p, it.next().unwrap_or("").into(), it.next().unwrap_or("").into()));
            }
            _ => out.notes.push(format!("{p}: a {kind} link")),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_widths_as_hdf5() {
        // H5VM_limit_enc_size: bytes to encode values up to n
        assert_eq!(enc_size(1), 1);
        assert_eq!(enc_size(255), 1);
        assert_eq!(enc_size(256), 2);
        assert_eq!(enc_size(65535), 2);
        assert_eq!(enc_size(65536), 3);
    }
}
