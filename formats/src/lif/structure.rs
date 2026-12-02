//! A Leica file's structure: the images it holds (with the files it references),
//! each with its memory block and the layout of its samples in that block.
//!
//! Ported from micro-reader's backends/lif.py (`_LifFile._collect` and the readers
//! it calls, `_memory_blocks`, `_Layout`).

use std::fs::File;
use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};

pub const MAGIC: i32 = 0x70;
pub const STAR: u8 = 0x2A;
pub const LOF_TEXT: &str = "LMS_Object_File";
pub const EXT_ROOT: &str = "LMSDataContainerEnhancedHeader";

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn name_of(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Python's `repr` of a str (what the reader's messages quote).
fn quoted(s: &str) -> String {
    if s.contains('\'') && !s.contains('"') {
        format!("\"{s}\"")
    } else {
        format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'"))
    }
}

/// Where an image's pixels are.
#[derive(Debug, Clone, PartialEq)]
pub enum Block {
    /// a memory block of a binary file (LIF, LOF, LIFEXT): `size` bytes at `offset`
    File { path: PathBuf, offset: u64, size: u64 },
    /// an XLIF's memory block made of frame files, each at its offset in the block
    Frames { frames: Vec<(PathBuf, u64, u64)>, size: u64 },
}

impl Block {
    pub fn size(&self) -> u64 {
        match self {
            Block::File { size, .. } | Block::Frames { size, .. } => *size,
        }
    }

    /// Raw samples whose colour order the ChannelTags give (LIF and LOF data), not
    /// decoded image files (as stored).
    pub fn by_tags(&self) -> bool {
        match self {
            Block::File { .. } => true,
            Block::Frames { frames, .. } => frames.iter().all(|(p, _, _)| {
                p.extension().is_some_and(|e| e.eq_ignore_ascii_case("lof"))
            }),
        }
    }
}

/// `_Layout`: where each sample of one image lies in its memory block.
#[derive(Debug, Clone, PartialEq)]
pub struct Layout {
    /// numpy's code ("u1", "<u2", "<f4", ...)
    pub dtype: &'static str,
    pub itemsize: u64,
    /// axis -> elements, in the order the dimensions come ("x", "y", "z", "t", "tile",
    /// "rotation", "emission", "excitation"), then "c"
    pub size: Vec<(String, u64)>,
    /// axis -> bytes between elements
    pub stride: Vec<(String, u64)>,
    pub samples: u64,
    pub sample_offsets: Vec<u64>,
    pub channel_offsets: Vec<u64>,
}

impl Layout {
    pub fn get(&self, axis: &str) -> Option<u64> {
        self.size.iter().find(|(a, _)| a == axis).map(|(_, n)| *n)
    }

    /// Bytes from the block start to the end of the last sample.
    pub fn extent(&self) -> u64 {
        let last = self.channel_offsets.iter().max().copied().unwrap_or(0)
            + self.sample_offsets.iter().max().copied().unwrap_or(0) + self.itemsize;
        last + self.stride.iter().filter(|(a, _)| self.get(a).unwrap_or(1) > 1)
            .map(|(a, inc)| (self.get(a).unwrap_or(1) - 1) * inc).sum::<u64>()
    }
}

/// One image of the file: its name path, where its pixels are, the layout (or why
/// it is refused), and the XML of its element (for the metadata).
#[derive(Debug, Clone)]
pub struct Entry {
    pub name: String,
    pub block: Block,
    pub where_: String,
    pub layout: std::result::Result<Layout, Error>,
    /// the image element's XML, as the file stores it
    pub xml: String,
    /// what the metadata reads of the element (`meta::facts`)
    pub facts: crate::lif::meta::Facts,
}

/// What a Leica file holds: its kind (lif, lof, lifext, xlif, xlef, xlcf), every
/// file it reads, and its images in document order.
#[derive(Debug, Clone)]
pub struct LeicaStructure {
    pub format: Option<String>,
    pub sources: Vec<PathBuf>,
    pub entries: Vec<Entry>,
}

fn read_at(f: &File, offset: u64, n: usize) -> std::io::Result<Vec<u8>> {
    let mut buf = vec![0u8; n];
    let mut done = 0;
    while done < n {
        #[cfg(windows)]
        let k = std::os::windows::fs::FileExt::seek_read(f, &mut buf[done..], offset + done as u64)?;
        #[cfg(unix)]
        let k = std::os::unix::fs::FileExt::read_at(f, &mut buf[done..], offset + done as u64)?;
        if k == 0 {
            break;
        }
        done += k;
    }
    buf.truncate(done);
    Ok(buf)
}

fn i32le(b: &[u8], i: usize) -> i32 {
    i32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

fn utf16le(b: &[u8]) -> Result<String> {
    if !b.len().is_multiple_of(2) {
        return Err(corrupt("UTF-16 text of an odd length"));
    }
    let u: Vec<u16> = b.as_chunks::<2>().0.iter().map(|p| u16::from_le_bytes(*p)).collect();
    String::from_utf16(&u).map_err(|_| corrupt("invalid UTF-16 text"))
}

/// `_memory_blocks`: ID -> (data offset, size) of every memory block from `at`.
pub fn memory_blocks(f: &File, len: u64, at: u64, version: i64, path: &Path) -> Result<Vec<(String, u64, u64)>> {
    let mut blocks: Vec<(String, u64, u64)> = Vec::new();
    let mut place: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let size_len: usize = if version >= 2 { 8 } else { 4 };
    let mut pos = at;
    loop {
        let head = read_at(f, pos, 9)?;
        if head.is_empty() {
            return Ok(blocks);
        }
        if head.len() < 9 {
            return Err(corrupt(format!("{}: truncated memory block header at byte {pos}", quoted(&path.to_string_lossy()))));
        }
        if i32le(&head, 0) != MAGIC || head[8] != STAR {
            return Err(corrupt(format!("{}: no memory block at byte {pos}", quoted(&path.to_string_lossy()))));
        }
        let sb = read_at(f, pos + 9, size_len)?;
        let rest = read_at(f, pos + 9 + size_len as u64, 5)?;
        if sb.len() < size_len || rest.len() < 5 {
            return Err(corrupt(format!("{}: bad memory block header at byte {pos}", quoted(&path.to_string_lossy()))));
        }
        let size = if size_len == 8 { i64::from_le_bytes(sb.try_into().unwrap()) } else { i32le(&sb, 0) as i64 };
        let nchars = i32le(&rest, 1);
        if rest[0] != STAR || !(0..1 << 16).contains(&nchars) {
            return Err(corrupt(format!("{}: bad memory block header at byte {pos}", quoted(&path.to_string_lossy()))));
        }
        let name_at = pos + 9 + size_len as u64 + 5;
        let name = utf16le(&read_at(f, name_at, 2 * nchars as usize)?)?;
        let offset = name_at + 2 * nchars as u64;
        if size < 0 || offset + size as u64 > len {
            return Err(corrupt(format!("{}: memory block {} ends beyond the file (truncated file?)",
                                       quoted(&path.to_string_lossy()), quoted(&name))));
        }
        match place.get(&name) {
            Some(&k) => {
                blocks[k].1 = offset;
                blocks[k].2 = size as u64;
            }
            None => {
                place.insert(name.clone(), blocks.len());
                blocks.push((name, offset, size as u64));
            }
        }
        pos = offset + size as u64;
    }
}

/// `_xml_codec`: an XML text file's encoding from its first bytes.
fn xml_text(data: &[u8]) -> Option<String> {
    let utf16 = |b: &[u8], little: bool| -> Option<String> {
        if !b.len().is_multiple_of(2) {
            return None;
        }
        let u: Vec<u16> = b.as_chunks::<2>().0.iter()
            .map(|p| if little { u16::from_le_bytes(*p) } else { u16::from_be_bytes(*p) }).collect();
        String::from_utf16(&u).ok()
    };
    if let Some(rest) = data.strip_prefix(b"\xef\xbb\xbf") {
        return std::str::from_utf8(rest).ok().map(str::to_string);
    }
    if let Some(rest) = data.strip_prefix(b"\xff\xfe") {
        return utf16(rest, true);
    }
    if let Some(rest) = data.strip_prefix(b"\xfe\xff") {
        return utf16(rest, false);
    }
    if data.starts_with(b"<\x00") {
        return utf16(data, true);
    }
    if data.starts_with(b"\x00<") {
        return utf16(data, false);
    }
    if data.starts_with(b"<") {
        return std::str::from_utf8(data).ok().map(str::to_string);
    }
    None
}

/// `_parse_xml`'s text: a BOM and the XML declaration taken off.
fn xml_body(text: &str) -> &str {
    let t = text.trim_start_matches('\u{feff}');
    let s = t.trim_start();
    if s.starts_with("<?xml") {
        if let Some(e) = s.find("?>") {
            return &s[e + 2..];
        }
    }
    t
}

fn parse<'t>(text: &'t str, path: &Path) -> Result<roxmltree::Document<'t>> {
    roxmltree::Document::parse_with_options(xml_body(text), roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() })
        .map_err(|e| corrupt(format!("{}: XML: {e}", quoted(&path.to_string_lossy()))))
}

fn child<'a, 'i>(n: roxmltree::Node<'a, 'i>, tag: &str) -> Option<roxmltree::Node<'a, 'i>> {
    n.children().find(|c| c.is_element() && c.tag_name().name() == tag)
}

fn children<'a, 'i>(n: roxmltree::Node<'a, 'i>, tag: &str) -> Vec<roxmltree::Node<'a, 'i>> {
    n.children().filter(|c| c.is_element() && c.tag_name().name() == tag).collect()
}

/// ElementTree's `find("A/B/C")`: the first element of the path.
fn find<'a, 'i>(n: roxmltree::Node<'a, 'i>, path: &str) -> Option<roxmltree::Node<'a, 'i>> {
    let mut cur = vec![n];
    for part in path.split('/') {
        cur = cur.into_iter().flat_map(|c| children(c, part)).collect();
        if cur.is_empty() {
            return None;
        }
    }
    cur.into_iter().next()
}

fn findall<'a, 'i>(n: roxmltree::Node<'a, 'i>, path: &str) -> Vec<roxmltree::Node<'a, 'i>> {
    let mut cur = vec![n];
    for part in path.split('/') {
        cur = cur.into_iter().flat_map(|c| children(c, part)).collect();
    }
    cur
}

fn attr_int(n: roxmltree::Node, k: &str, default: i64) -> Result<i64> {
    match n.attribute(k) {
        None => Ok(default),
        Some(v) => crate::value::py_int(v).ok_or_else(|| corrupt(format!("invalid literal for int(): {}", quoted(v)))),
    }
}

/// `_dtype`: the sample type from a channel's DataType (0 integer, 1 float) and Resolution.
fn dtype(data_type: i64, resolution: i64, where_: &str) -> Result<(&'static str, u64)> {
    if data_type == 0 {
        for (bits, code, size) in [(8, "u1", 1), (16, "<u2", 2), (32, "<u4", 4)] {
            if resolution <= bits {
                return Ok((code, size));
            }
        }
    } else if data_type == 1 {
        match resolution {
            16 => return Ok(("<f2", 2)),
            32 => return Ok(("<f4", 4)),
            64 => return Ok(("<f8", 8)),
            _ => {}
        }
    }
    Err(unsupported(format!("{where_}: LIF data type {data_type} at {resolution} bits")))
}

/// `_Layout(element, where, by_tags)`.
pub fn layout(element: roxmltree::Node, where_: &str, by_tags: bool) -> Result<Layout> {
    let desc = find(element, "Data/Image/ImageDescription")
        .ok_or_else(|| unsupported(format!("{where_}: image without channels or dimensions")))?;
    let channels = findall(desc, "Channels/ChannelDescription");
    let dims = findall(desc, "Dimensions/DimensionDescription");
    if channels.is_empty() || dims.is_empty() {
        return Err(unsupported(format!("{where_}: image without channels or dimensions")));
    }
    let mut packed: Vec<String> = Vec::new();
    for e in channels.iter().chain(dims.iter()) {
        let v = e.attribute("BitInc").filter(|v| !v.is_empty()).map(|_| attr_int(*e, "BitInc", 0)).transpose()?.unwrap_or(0);
        if v != 0 {
            packed.push(e.tag_name().name().to_string());
        }
    }
    if !packed.is_empty() {
        packed.sort();
        packed.dedup();
        let list = packed.iter().map(|p| quoted(p)).collect::<Vec<_>>().join(", ");
        return Err(unsupported(format!("{where_}: bit-packed samples (non-zero BitInc in [{list}])")));
    }
    let mut types: Vec<(i64, i64)> = Vec::new();
    for c in &channels {
        let t = (attr_int(*c, "DataType", 0)?, attr_int(*c, "Resolution", 8)?);
        if !types.contains(&t) {
            types.push(t);
        }
    }
    if types.len() != 1 {
        types.sort();
        let list = types.iter().map(|(a, b)| format!("({a}, {b})")).collect::<Vec<_>>().join(", ");
        return Err(unsupported(format!("{where_}: channels of different types [{list}]")));
    }
    let (dt, item) = dtype(types[0].0, types[0].1, where_)?;
    let mut size: Vec<(String, u64)> = Vec::new();
    let mut stride: Vec<(String, u64)> = Vec::new();
    let names = |id: i64| -> String {
        match id {
            1 => "X", 2 => "Y", 3 => "Z", 4 => "T", 5 => "lambda", 6 => "rotation", 7 => "XT slice",
            8 => "T slice", 9 => "excitation wavelength", 10 => "tile", 11 => "loop",
            _ => return id.to_string(),
        }.to_string()
    };
    for d in &dims {
        let id = attr_int(*d, "DimID", i64::MIN)?;
        let n = attr_int(*d, "NumberOfElements", i64::MIN)?;
        let inc = attr_int(*d, "BytesInc", i64::MIN)?;
        if id == i64::MIN || n == i64::MIN || inc == i64::MIN {
            return Err(corrupt(format!("{where_}: a dimension without DimID, NumberOfElements or BytesInc")));
        }
        let axis = match id {
            1 => Some("x"), 2 => Some("y"), 3 => Some("z"), 4 => Some("t"), 10 => Some("tile"), 6 => Some("rotation"),
            5 => Some("emission"), 9 => Some("excitation"), _ => None,
        };
        let Some(axis) = axis else {
            if n > 1 {
                return Err(unsupported(format!("{where_}: LIF dimension {} (DimID {id}) with {n} elements", names(id))));
            }
            continue;
        };
        for (v, list) in [(n, &mut size), (inc, &mut stride)] {
            match list.iter_mut().find(|(a, _)| a == axis) {
                Some(e) => e.1 = v as u64,
                None => list.push((axis.to_string(), v as u64)),
            }
        }
    }
    if !size.iter().any(|(a, _)| a == "x") || !size.iter().any(|(a, _)| a == "y") {
        return Err(unsupported(format!("{where_}: image without X and Y dimensions")));
    }
    let offsets: Vec<i64> = channels.iter().map(|c| attr_int(*c, "BytesInc", 0)).collect::<Result<_>>()?;
    let tags: Vec<i64> = channels.iter().map(|c| attr_int(*c, "ChannelTag", 0)).collect::<Result<_>>()?;
    let pixel = stride.iter().find(|(a, _)| a == "x").map(|(_, v)| *v as i64).unwrap_or(0);
    let mut first3: Vec<i64> = tags.iter().take(3).copied().collect();
    first3.sort();
    let n = channels.len();
    let (samples, sample_offsets, channel_offsets) =
        if matches!(n, 3 | 4) && offsets.iter().max().unwrap() + item as i64 <= pixel && first3 == [1, 2, 3] {
            let order: Vec<usize> = if by_tags {
                let mut o: Vec<usize> = (0..3).collect();
                o.sort_by_key(|&k| tags[k]);
                o.extend(3..n);
                o
            } else {
                let mut o: Vec<usize> = (0..n).collect();
                o.sort_by_key(|&k| offsets[k]);
                o
            };
            (n as u64, order.iter().map(|&k| offsets[k] as u64).collect(), vec![0])
        } else {
            if pixel < item as i64 {
                return Err(corrupt(format!("{where_}: pixel stride {pixel} < sample size {item}")));
            }
            (1, vec![0], offsets.iter().map(|&o| o as u64).collect::<Vec<u64>>())
        };
    size.push(("c".into(), channel_offsets.len() as u64));
    Ok(Layout { dtype: dt, itemsize: item, size, stride, samples, sample_offsets, channel_offsets })
}

/// A file a format references by a relative path (`_parts.resolve`): URL-quoted,
/// with backslashes or another letter case; each level looked up as `find` does.
pub fn resolve(dir: &Path, reference: &str, where_: &str) -> Result<PathBuf> {
    let unq = unquote(reference).replace('\\', "/");
    let rel = normpath(&unq);
    // as os.path.join with os.path.normpath's parts: the system's separator
    let path = dir.join(rel.replace('/', std::path::MAIN_SEPARATOR_STR));
    if path.exists() {
        return Ok(path);
    }
    walk(dir, &rel).ok_or_else(|| corrupt(format!("{where_}: referenced file {} not found", quoted(reference))))
}

/// `rel` (normalised, "/"-separated) looked up from `dir` one level at a time, each name as
/// `find` does (another letter case found when it is the only match); ".." and "." are steps,
/// not names: references written on Windows ("..\series001.lof") in another letter case than
/// the file were not found on Linux (2026-12-01).
fn walk(dir: &Path, rel: &str) -> Option<PathBuf> {
    let mut cur = dir.to_path_buf();
    for part in rel.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                cur = match cur.parent() {
                    Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
                    _ => cur.join(".."),
                };
            }
            _ => cur = find_name(&cur, part)?,
        }
    }
    Some(cur)
}

/// Python's `urllib.parse.unquote` (UTF-8, invalid escapes kept).
fn unquote(s: &str) -> String {
    let b = s.as_bytes();
    let mut out: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("zz"), 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Python's `os.path.normpath` for a relative path with '/' (Windows: as '\\' parts).
fn normpath(p: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for part in p.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|x| *x != "..") {
                    parts.pop();
                } else {
                    parts.push("..");
                }
            }
            x => parts.push(x),
        }
    }
    if parts.is_empty() { ".".into() } else { parts.join("/") }
}

/// `_parts.find`: `name` in `dir`, exactly or the one entry differing in case.
fn find_name(dir: &Path, name: &str) -> Option<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        let p = dir.join(name);
        return p.exists().then_some(p);
    };
    let names: Vec<String> = rd.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    if names.iter().any(|n| n == name) {
        return Some(dir.join(name));
    }
    let low = name.to_lowercase();
    let m: Vec<&String> = names.iter().filter(|n| n.to_lowercase() == low).collect();
    if m.len() == 1 { Some(dir.join(m[0])) } else { None }
}

struct Collect {
    format: Option<String>,
    sources: Vec<PathBuf>,
}

impl Collect {
    fn flavour(&mut self, name: &str) {
        if self.format.is_none() {
            self.format = Some(name.to_lowercase());
        }
    }
}

/// `_images`: every image element with pixels at and below `element`, in document
/// order, with its name path (`drop_root`: the root element's name left out).
fn images(element: roxmltree::Node, parts: Vec<String>, block_of: &dyn Fn(roxmltree::Node) -> Option<Block>,
          where_: &str, drop_root: bool, text: &str, out: &mut Vec<Entry>) {
    if find(element, "Data/Image").is_some() {
        if let Some(block) = block_of(element) {
            let name = if drop_root && parts.len() > 1 { parts[1..].join("/") } else { parts.join("/") };
            let w = format!("{} image {}", quoted(where_), quoted(&name));
            let lay = layout(element, &w, block.by_tags());
            let xml = text[element.range()].to_string();
            let facts = crate::lif::meta::facts(element);
            out.push(Entry { name, block, where_: w, layout: lay, xml, facts });
        }
    }
    for c in findall(element, "Children/Element") {
        let mut p = parts.clone();
        p.push(c.attribute("Name").unwrap_or("").to_string());
        images(c, p, block_of, where_, drop_root, text, out);
    }
}

fn binary(c: &mut Collect, path: &Path, f: &File, len: u64) -> Result<Vec<Entry>> {
    let head = read_at(f, 0, 13)?;
    let nchars = i32le(&head, 9).max(0) as usize;
    let raw = read_at(f, 13, 2 * nchars)?;
    if raw.len() != 2 * nchars {
        return Err(corrupt(format!("{}: truncated XML header", quoted(&path.to_string_lossy()))));
    }
    let text = utf16le(&raw)?;
    let where_ = name_of(path);
    let after = 13 + 2 * nchars as u64;
    let mut out = Vec::new();
    if text == LOF_TEXT {
        c.flavour("LOF");
        let (xml, block) = lof(path, f, after)?;
        let doc = parse(&xml, path)?;
        let top = child(doc.root_element(), "Element").ok_or_else(|| corrupt("LOF without an Element"))?;
        let name = top.attribute("Name").unwrap_or("").to_string();
        images(top, vec![name], &|_| Some(block.clone()), &where_, true, xml_body(&xml), &mut out);
        return Ok(out);
    }
    let doc = parse(&text, path)?;
    let root = doc.root_element();
    if root.tag_name().name() == EXT_ROOT {
        c.flavour("LIFEXT");
        let blocks = memory_blocks(f, len, after, 2, path)?;
        let block_of = by_id(&blocks, path);
        for group in children(root, "ChildrenOf") {
            for element in children(group, "Element") {
                let parts = vec![group.attribute("MemoryBlockID").unwrap_or("").to_string(),
                                 element.attribute("Name").unwrap_or("").to_string()];
                images(element, parts, &block_of, &where_, false, xml_body(&text), &mut out);
            }
        }
        return Ok(out);
    }
    c.flavour("LIF");
    let version = attr_int(root, "Version", 1)?;
    let blocks = memory_blocks(f, len, after, version, path)?;
    let block_of = by_id(&blocks, path);
    let top = child(root, "Element").ok_or_else(|| corrupt("LIF without an Element"))?;
    images(top, vec![top.attribute("Name").unwrap_or("").to_string()], &block_of, &where_, true, xml_body(&text), &mut out);
    Ok(out)
}

fn by_id<'b>(blocks: &'b [(String, u64, u64)], path: &'b Path) -> impl Fn(roxmltree::Node) -> Option<Block> + 'b {
    let index: std::collections::HashMap<&str, usize> =
        blocks.iter().enumerate().rev().map(|(k, (n, _, _))| (n.as_str(), k)).collect();
    move |element: roxmltree::Node| {
        let id = child(element, "Memory")?.attribute("MemoryBlockID")?;
        let (_, offset, size) = &blocks[*index.get(id)?];
        (*size > 0).then(|| Block::File { path: path.to_path_buf(), offset: *offset, size: *size })
    }
}

/// `_lof`: the single memory block of a LOF file and its XML (at the end).
fn lof(path: &Path, f: &File, at: u64) -> Result<(String, Block)> {
    let head = read_at(f, at, 19)?;
    if head.len() != 19 {
        return Err(corrupt(format!("{}: truncated LOF header", quoted(&path.to_string_lossy()))));
    }
    let size = u64::from_le_bytes(head[11..19].try_into().unwrap());
    if head[0] != STAR || head[5] != STAR || head[10] != STAR {
        return Err(corrupt(format!("{}: corrupt LOF header", quoted(&path.to_string_lossy()))));
    }
    let offset = at + 19;
    let tail = read_at(f, offset + size, 13)?;
    if tail.len() != 13 {
        return Err(corrupt(format!("{}: LOF data ends early (truncated file?)", quoted(&path.to_string_lossy()))));
    }
    if i32le(&tail, 0) != MAGIC || tail[8] != STAR {
        return Err(corrupt(format!("{}: no XML block after the LOF data", quoted(&path.to_string_lossy()))));
    }
    let nchars = i32le(&tail, 9).max(0) as usize;
    let mut text = utf16le(&read_at(f, offset + size + 13, 2 * nchars)?)?;
    if text.starts_with("<Data>") {
        let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        text = format!("<LMSDataContainerHeader Version=\"2\"><Element Name=\"{stem}\">{text}</Element></LMSDataContainerHeader>");
    }
    Ok((text, Block::File { path: path.to_path_buf(), offset, size }))
}

/// An XLIF's LOF frame file: its memory block (offset, size) (`_frame_source`).
pub fn lof_frame(path: &Path) -> Result<(u64, u64)> {
    let f = File::open(path)?;
    let head = read_at(&f, 0, 13)?;
    if head.len() != 13 || i32le(&head, 0) != MAGIC || head[8] != STAR {
        return Err(corrupt("not a LOF file"));
    }
    let nchars = i32le(&head, 9).max(0) as usize;
    let raw = read_at(&f, 13, 2 * nchars)?;
    let text: String = String::from_utf16_lossy(&raw.as_chunks::<2>().0.iter().map(|p| u16::from_le_bytes(*p)).collect::<Vec<_>>());
    if text != LOF_TEXT {
        return Err(corrupt("not a LOF file"));
    }
    match lof(path, &f, 13 + 2 * nchars as u64)? {
        (_, Block::File { offset, size, .. }) => Ok((offset, size)),
        _ => unreachable!(),
    }
}

fn xml(c: &mut Collect, path: &Path, data: &[u8], seen: &[PathBuf]) -> Result<Vec<Entry>> {
    let text = xml_text(data).ok_or_else(|| unsupported(format!("{}: not a Leica image file", quoted(&path.to_string_lossy()))))?;
    let doc = parse(&text, path)?;
    let body = xml_body(&text);
    let element = child(doc.root_element(), "Element")
        .ok_or_else(|| corrupt(format!("{}: no Element in the XML", quoted(&path.to_string_lossy()))))?;
    let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let where_ = name_of(path);
    let mut out = Vec::new();
    if find(element, "Data/Image").is_some() {
        c.flavour("XLIF");
        let memory = child(element, "Memory").ok_or_else(|| corrupt(format!("{where_}: image without a Memory element")))?;
        let mut frames = Vec::new();
        for fr in memory.children().filter(|n| n.is_element()) {
            let Some(file) = fr.attribute("File") else { continue };
            frames.push((resolve(&dir, file, &where_)?, attr_int(fr, "Offset", 0)? as u64, attr_int(fr, "Size", 0)? as u64));
        }
        let size = attr_int(memory, "Size", 0)? as u64;
        c.sources.extend(frames.iter().map(|(p, _, _)| p.clone()));
        if frames.is_empty() || size == 0 {
            return Ok(out);
        }
        let mut sorted = frames.clone();
        sorted.sort_by_key(|f| f.1);
        let block = Block::Frames { frames: sorted, size };
        let name = element.attribute("Name").unwrap_or("").to_string();
        images(element, vec![name], &|_| Some(block.clone()), &where_, true, body, &mut out);
        return Ok(out);
    }
    let kind = if find(element, "Data/Collection").is_some() { "XLCF" } else { "XLEF" };
    c.flavour(kind);
    let prefix = if kind == "XLCF" { element.attribute("Name").map(str::to_string) } else { None };
    for r in findall(element, "Children/Reference") {
        let Some(file) = r.attribute("File") else { continue };
        let target = resolve(&dir, file, &where_)?;
        for mut e in collect(c, &target, seen)? {
            if let Some(p) = prefix.as_ref().filter(|p| !p.is_empty()) {
                e.name = format!("{p}/{}", e.name);
            }
            out.push(e);
        }
    }
    Ok(out)
}

fn collect(c: &mut Collect, path: &Path, seen: &[PathBuf]) -> Result<Vec<Entry>> {
    let real = std::path::absolute(path).unwrap_or(path.to_path_buf());
    let key = PathBuf::from(real.to_string_lossy().to_lowercase());
    if seen.contains(&key) {
        return Err(corrupt(format!("{}: files reference each other in a cycle", quoted(&path.to_string_lossy()))));
    }
    let mut seen = seen.to_vec();
    seen.push(key);
    c.sources.push(path.to_path_buf());
    let f = File::open(path)?;
    let len = f.metadata()?.len();
    let head = read_at(&f, 0, 13)?;
    if head.len() == 13 && i32le(&head, 0) == MAGIC && head[8] == STAR {
        return binary(c, path, &f, len);
    }
    let data = read_at(&f, 0, len as usize)?;
    xml(c, path, &data, &seen)
}

/// The images of the Leica file at `path` and of the files it references.
pub fn open(path: &Path) -> Result<LeicaStructure> {
    let mut c = Collect { format: None, sources: Vec::new() };
    let entries = collect(&mut c, path, &[])?;
    Ok(LeicaStructure { format: c.format, sources: c.sources, entries })
}

#[cfg(test)]
mod tests {

    #[test]
    fn walk_steps_up_and_finds_names_in_another_case() {
        let root = std::env::temp_dir().join(format!("mr-walk-{}", std::process::id()));
        let meta = root.join("Series001").join("Metadata");
        std::fs::create_dir_all(&meta).unwrap();
        std::fs::write(root.join("Series001.lof"), b"x").unwrap();
        let want = root.join("Series001.lof");
        // "..\..\series001.lof" from Metadata, as written on Windows in lower case
        assert_eq!(walk(&meta, "../../series001.lof").unwrap(), want);
        assert_eq!(walk(&meta, "./../.././SERIES001.LOF").unwrap(), want);
        assert_eq!(walk(&meta, "../../missing.lof"), None);
        assert_eq!(walk(&root, "series001/metadata").unwrap(), meta);
        std::fs::remove_dir_all(&root).ok();
    }

    use super::*;

    #[test]
    fn python_paths() {
        assert_eq!(normpath("a/./b/../c"), "a/c");
        assert_eq!(normpath("../x"), "../x");
        assert_eq!(unquote("a%20b%zz"), "a b%zz");
    }
}
