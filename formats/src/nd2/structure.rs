//! An ND2 file's structure (version 2 and 3; the JPEG 2000 based version 1 is read
//! elsewhere): the chunk map at the end of the file, the metadata chunks decoded
//! (CLX-lite, Nikon's binary key/value format, or XML in version 2), the image
//! attributes and the experiment loops that number the frames.
//!
//! Ported from micro-reader's backends/_nd2_structure.py, itself reduced from nd2
//! (https://github.com/tlambert03/nd2, BSD-3-Clause, Copyright (c) 2021 Talley
//! Lambert), modules `_parse/_chunk_decode.py`, `_parse/_clx_lite.py` and
//! `_parse/_parse.py`.

use std::fs::File;
use std::path::Path;

use crate::error::{Error, ErrorKind, Result};
use crate::value::{set, MV};

pub const CHUNK_MAGIC: u32 = 0x0ABE_CEDA;
/// legacy (version 1) ND2: JPEG 2000 based
pub const JP2_MAGIC: u32 = 0x0C00_0000;
pub const FILE_SIGNATURE: &[u8; 32] = b"ND2 FILE SIGNATURE CHUNK NAME01!";
pub const CHUNKMAP_SIGNATURE: &[u8; 32] = b"ND2 CHUNK MAP SIGNATURE 0000001!";
pub const FILEMAP_SIGNATURE: &[u8; 32] = b"ND2 FILEMAP SIGNATURE NAME 0001!";
/// magic, name length, data length
const CHUNK_HEADER: u64 = 16;
/// the start chunk: header, name (32), data (64, "Ver3.0")
const START_CHUNK: usize = 112;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

/// Reads at offsets of one file.
pub struct Reader<'a> {
    f: &'a File,
    pub len: u64,
}

impl<'a> Reader<'a> {
    pub fn new(f: &'a File, len: u64) -> Self {
        Reader { f, len }
    }

    /// `n` bytes at `offset` (fewer at the end of the file).
    pub fn read_at(&self, offset: u64, n: usize) -> std::io::Result<Vec<u8>> {
        let n = n.min(self.len.saturating_sub(offset) as usize);
        let mut buf = vec![0u8; n];
        let mut done = 0;
        while done < n {
            #[cfg(windows)]
            let k = std::os::windows::fs::FileExt::seek_read(self.f, &mut buf[done..], offset + done as u64)?;
            #[cfg(unix)]
            let k = std::os::unix::fs::FileExt::read_at(self.f, &mut buf[done..], offset + done as u64)?;
            if k == 0 {
                break;
            }
            done += k;
        }
        buf.truncate(done);
        Ok(buf)
    }
}

fn u32le(b: &[u8], i: usize) -> Option<u32> {
    b.get(i..i + 4).map(|w| u32::from_le_bytes(w.try_into().unwrap()))
}

fn u64le(b: &[u8], i: usize) -> Option<u64> {
    b.get(i..i + 8).map(|w| u64::from_le_bytes(w.try_into().unwrap()))
}

/// (major, minor) from the first chunk.
pub fn version(head: &[u8]) -> Result<(u32, u32)> {
    if head.len() < START_CHUNK {
        return Err(corrupt("too short for an ND2 file"));
    }
    let magic = u32le(head, 0).unwrap();
    if magic == JP2_MAGIC {
        return Ok((1, 0));
    }
    if magic != CHUNK_MAGIC || &head[16..48] != FILE_SIGNATURE {
        return Err(corrupt("not an ND2 file"));
    }
    let data = &head[48..112];
    let digit = |c: u8| -> Result<u32> {
        (c as char).to_digit(10).ok_or_else(|| corrupt("ND2 version is not a number"))
    };
    Ok((digit(data[3])?, digit(data[5])?))
}

/// (file offset of a chunk's data, its length) from the chunk header at `offset`.
pub fn data_offset(r: &Reader, offset: u64) -> Result<(u64, u64)> {
    let h = r.read_at(offset, CHUNK_HEADER as usize)?;
    if h.len() < CHUNK_HEADER as usize || u32le(&h, 0) != Some(CHUNK_MAGIC) {
        return Err(corrupt(format!("no ND2 chunk at byte {offset}")));
    }
    let name_len = u32le(&h, 4).unwrap() as u64;
    Ok((offset + CHUNK_HEADER + name_len, u64le(&h, 8).unwrap()))
}

/// A chunk's data; `expect`: the name its header must have.
pub fn read_chunk(r: &Reader, offset: u64, expect: Option<&[u8]>) -> Result<Vec<u8>> {
    let (start, length) = data_offset(r, offset)?;
    if let Some(e) = expect {
        if r.read_at(offset + CHUNK_HEADER, e.len())? != e {
            return Err(corrupt(format!("expected ND2 chunk {:?} at byte {offset}",
                                       String::from_utf8_lossy(e))));
        }
    }
    Ok(r.read_at(start, length as usize)?)
}

/// Chunk name -> (offset of its header, data size), from the end of the file, in
/// the map's order (a repeated name keeps its first place and its last values).
pub fn chunkmap(r: &Reader) -> Result<Vec<(Vec<u8>, u64, u64)>> {
    if r.len < 40 {
        return Err(corrupt("ND2 chunk map signature missing (truncated file?)"));
    }
    let tail = r.read_at(r.len - 40, 40)?;
    if &tail[..32] != CHUNKMAP_SIGNATURE {
        return Err(corrupt("ND2 chunk map signature missing (truncated file?)"));
    }
    let data = read_chunk(r, u64le(&tail, 32).unwrap(), Some(FILEMAP_SIGNATURE))?;
    let mut out: Vec<(Vec<u8>, u64, u64)> = Vec::new();
    // name -> its place in `out` (a linear search per chunk was quadratic)
    let mut at: std::collections::HashMap<Vec<u8>, usize> = std::collections::HashMap::new();
    let mut pos = 0usize;
    loop {
        let end = data[pos.min(data.len())..].iter().position(|&c| c == b'!')
            .map(|k| pos + k + 1).ok_or_else(|| corrupt("ND2 chunk map without its end"))?;
        let name = &data[pos..end];
        if name == CHUNKMAP_SIGNATURE {
            return Ok(out);
        }
        let (offset, size) = (u64le(&data, end), u64le(&data, end + 8));
        let (Some(offset), Some(size)) = (offset, size) else {
            return Err(corrupt("ND2 chunk map cut short"));
        };
        match at.get(name) {
            Some(&k) => {
                out[k].1 = offset;
                out[k].2 = size;
            }
            None => {
                at.insert(name.to_vec(), out.len());
                out.push((name.to_vec(), offset, size));
            }
        }
        pos = end + 16;
    }
}

// ---------------------------------------------------------------- CLX-lite

const BOOL: u8 = 1;
const INT32: u8 = 2;
const UINT32: u8 = 3;
const INT64: u8 = 4;
const UINT64: u8 = 5;
const DOUBLE: u8 = 6;
const VOIDPTR: u8 = 7;
const STRING: u8 = 8;
const BYTES: u8 = 9;
const DEPRECATED: u8 = 10;
const LEVEL: u8 = 11;
const COMPRESS: u8 = 76;

struct Stream<'a> {
    b: &'a [u8],
    pos: usize,
}

impl Stream<'_> {
    /// Python's `stream.read(n)`: at most `n` bytes.
    fn read(&mut self, n: usize) -> &[u8] {
        let a = self.pos.min(self.b.len());
        let e = self.pos.saturating_add(n).min(self.b.len());
        self.pos = e.max(self.pos);
        &self.b[a..e]
    }
}

fn damaged(what: &str) -> Error {
    corrupt(format!("damaged ND2 metadata ({what})"))
}

/// Python's `bytes.decode("utf16")` (little-endian, a BOM taken off).
fn utf16(b: &[u8]) -> Result<String> {
    if !b.len().is_multiple_of(2) {
        return Err(damaged("UnicodeDecodeError: truncated data"));
    }
    let mut u: Vec<u16> = b.as_chunks::<2>().0.iter().map(|p| u16::from_le_bytes(*p)).collect();
    if u.first() == Some(&0xFEFF) {
        u.remove(0);
    } else if u.first() == Some(&0xFFFE) {
        u.remove(0);
        for x in u.iter_mut() {
            *x = x.swap_bytes();
        }
    }
    String::from_utf16(&u).map_err(|_| damaged("UnicodeDecodeError: illegal UTF-16 surrogate"))
}

/// Python's `s[:-1]`.
fn drop_last(s: String) -> String {
    let mut c: Vec<char> = s.chars().collect();
    c.pop();
    c.into_iter().collect()
}

fn clx_string(st: &mut Stream) -> String {
    let mut v = st.read(2).to_vec();
    while !v.ends_with(&[0, 0]) {
        let more = st.read(2);
        if more.is_empty() {
            break;
        }
        v.extend_from_slice(more);
    }
    match utf16(&v) {
        Ok(s) => drop_last(s),
        Err(_) => String::from_utf8_lossy(&v).into_owned(),
    }
}

/// `decode_clx_lite`: CLX-lite bytes as nested dicts; keys keep their type prefix
/// (`uiCount`), lists (items with empty names) become `{"i0000000000": ...}` dicts.
pub fn decode_clx_lite(data: &[u8], count: usize) -> Result<MV> {
    let mut st = Stream { b: data, pos: 0 };
    decode_stream(&mut st, count, 0)
}

fn decode_stream(st: &mut Stream, count: usize, depth: usize) -> Result<MV> {
    if depth > 256 {
        return Err(damaged("nested too deep"));
    }
    let mut out: Vec<(String, MV)> = Vec::new();
    for _ in 0..count {
        let start = st.pos;
        let header = st.read(2).to_vec();
        if header.len() < 2 {
            break;
        }
        let (kind, name_len) = (header[0], header[1] as usize);
        if kind == 0 || kind == DEPRECATED {
            return Err(corrupt(format!("unknown ND2 metadata type {kind}")));
        }
        if kind == COMPRESS {
            st.read(10);
            let rest = st.read(usize::MAX).to_vec();
            let raw = miniz_oxide::inflate::decompress_to_vec_zlib(&rest)
                .map_err(|e| damaged(&format!("error: {e:?}")))?;
            return decode_clx_lite(&raw, 1);
        }
        let name = drop_last(utf16(st.read(name_len * 2))?);
        let value = match kind {
            LEVEL => {
                let h = st.read(12).to_vec();
                let (Some(items), Some(length)) = (u32le(&h, 0), u64le(&h, 4)) else {
                    return Err(damaged("struct.error: unpack requires a buffer of 12 bytes"));
                };
                let used = (st.pos - start) as u64;
                // Python's read of a negative length reads the rest
                let n = if length >= used { (length - used) as usize } else { usize::MAX };
                let inner_bytes = st.read(n).to_vec();
                let mut sub = Stream { b: &inner_bytes, pos: 0 };
                let inner = decode_stream(&mut sub, items as usize, depth + 1)?;
                st.read(items as usize * 8);
                match inner {
                    MV::Dict(d) if d.len() == 1 && d[0].0.is_empty() => {
                        let values = match d.into_iter().next().unwrap().1 {
                            MV::List(l) => l,
                            v => vec![v],
                        };
                        MV::Dict(values.into_iter().enumerate().map(|(n, v)| (format!("i{n:010}"), v)).collect())
                    }
                    v => v,
                }
            }
            BYTES => {
                let n = u64le(st.read(8), 0).ok_or_else(|| damaged("struct.error"))?;
                MV::Bytes(st.read(n as usize).to_vec())
            }
            STRING => MV::Str(clx_string(st)),
            BOOL => MV::Int(*st.read(1).first().ok_or_else(|| damaged("struct.error"))? as i64),
            INT32 => MV::Int(u32le(st.read(4), 0).ok_or_else(|| damaged("struct.error"))? as i32 as i64),
            UINT32 => MV::Int(u32le(st.read(4), 0).ok_or_else(|| damaged("struct.error"))? as i64),
            INT64 => MV::Int(u64le(st.read(8), 0).ok_or_else(|| damaged("struct.error"))? as i64),
            UINT64 | VOIDPTR => {
                let v = u64le(st.read(8), 0).ok_or_else(|| damaged("struct.error"))?;
                if v > i64::MAX as u64 { MV::UInt(v) } else { MV::Int(v as i64) }
            }
            DOUBLE => MV::Float(f64::from_le_bytes(st.read(8).try_into().map_err(|_| damaged("struct.error"))?)),
            _ => MV::None,
        };
        if name.is_empty() {
            if let Some(i) = out.iter().position(|(k, _)| k.is_empty()) {
                let prev = std::mem::replace(&mut out[i].1, MV::None);
                out[i].1 = match prev {
                    MV::List(mut l) => {
                        l.push(value);
                        MV::List(l)
                    }
                    p => MV::List(vec![p, value]),
                };
                continue;
            }
        }
        set(&mut out, &name, value);
    }
    Ok(MV::Dict(out))
}

// ---------------------------------------------------------------- XML (version 2)

fn base64(s: &str) -> Result<Vec<u8>> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    };
    // Python's b64decode without validate: other characters are left out
    let mut bits: Vec<u32> = Vec::new();
    let mut pad = 0;
    for c in s.bytes() {
        if c == b'=' {
            pad += 1;
            continue;
        }
        if let Some(v) = val(c) {
            if pad > 0 {
                return Err(corrupt("ND2 metadata: bad base64 padding"));
            }
            bits.push(v);
        }
    }
    if bits.len() % 4 == 1 {
        return Err(corrupt("ND2 metadata: bad base64 length"));
    }
    let mut out = Vec::new();
    for q in bits.chunks(4) {
        let n = q.iter().enumerate().fold(0u32, |acc, (i, &v)| acc | (v << (18 - 6 * i)));
        out.push((n >> 16) as u8);
        if q.len() > 2 {
            out.push((n >> 8) as u8);
        }
        if q.len() > 3 {
            out.push(n as u8);
        }
    }
    Ok(out)
}

fn xml_node(n: roxmltree::Node) -> Result<MV> {
    let kids: Vec<roxmltree::Node> = n.children().filter(|c| c.is_element()).collect();
    if !kids.is_empty() {
        let mut out: Vec<(String, MV)> = Vec::new();
        let mut k = 0usize;
        for c in kids {
            let mut key = c.tag_name().name().to_string();
            if key == "no_name" {
                key = format!("i{k:010}");
                k += 1;
            }
            let v = xml_node(c)?;
            set(&mut out, &key, v);
        }
        return Ok(MV::Dict(out));
    }
    let kind = n.attribute("runtype").unwrap_or("");
    let value = n.attribute("value").unwrap_or("");
    Ok(match kind {
        "lx_uint32" | "lx_int32" | "lx_uint64" | "lx_int64" => crate::value::py_int(value).map_or(MV::Int(0), MV::Int),
        "double" | "float" => crate::value::py_float(value).map_or(MV::Int(0), MV::Float),
        "bool" => MV::Bool(value == "true"),
        "CLxByteArray" => MV::Bytes(base64(value)?),
        _ => MV::Str(value.to_string()),
    })
}

/// `decode_xml`: the metadata of a version 2 chunked file.
pub fn decode_xml(data: &[u8]) -> Result<MV> {
    let end = data.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1);
    let text = String::from_utf8_lossy(&data[..end]);
    let doc = roxmltree::Document::parse_with_options(&text, roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() })
        .map_err(|e| corrupt(format!("ND2 metadata is not XML ({e})")))?;
    match doc.root_element().children().find(|c| c.is_element()) {
        Some(first) => xml_node(first),
        None => Ok(MV::Dict(Vec::new())),
    }
}

// ---------------------------------------------------------------- what the pixels need

#[derive(Debug, Clone, PartialEq)]
pub struct Attributes {
    pub height: i64,
    pub width: i64,
    pub width_bytes: i64,
    /// values per pixel: channels x RGB components
    pub components: i64,
    pub channels: i64,
    pub bits_in_memory: i64,
    /// "lossless", "lossy", or None
    pub compression: Option<&'static str>,
    pub sequence_count: i64,
}

fn int_of(v: Option<&MV>) -> Option<i64> {
    match v? {
        MV::Int(i) => Some(*i),
        MV::UInt(u) => Some(*u as i64),
        MV::Bool(b) => Some(*b as i64),
        MV::Float(f) => Some(*f as i64),
        _ => None,
    }
}

/// Python's truthiness.
fn truthy(v: &MV) -> bool {
    match v {
        MV::None => false,
        MV::Bool(b) => *b,
        MV::Int(i) => *i != 0,
        MV::UInt(u) => *u != 0,
        MV::Float(f) => *f != 0.0,
        MV::Str(s) => !s.is_empty(),
        MV::Bytes(b) => !b.is_empty(),
        MV::List(l) | MV::Tuple(l) => !l.is_empty(),
        MV::Dict(d) => !d.is_empty(),
        _ => true,
    }
}

/// `attributes`: the image attributes (and the channel count of the picture metadata).
pub fn attributes(raw_attrs: &MV, raw_meta: &MV) -> Result<Attributes> {
    let attrs = raw_attrs.get("SLxImageAttributes").unwrap_or(raw_attrs);
    let meta = raw_meta.get("SLxPictureMetadata").unwrap_or(raw_meta);
    let need = |k: &str| int_of(attrs.get(k)).ok_or_else(|| corrupt(format!("ND2 image attributes without {k}")));
    let comp = int_of(attrs.get("eCompression")).unwrap_or(2);
    let (tw, th) = (int_of(attrs.get("uiTileWidth")).unwrap_or(0), int_of(attrs.get("uiTileHeight")).unwrap_or(0));
    let (width, height) = (need("uiWidth")?, need("uiHeight")?);
    if (0 < tw && tw != width) || (0 < th && th != height) {
        return Err(unsupported(format!("tiled ND2 frames ({th} x {tw})")));
    }
    let channels = meta.get("sPicturePlanes").and_then(|p| p.get("uiCount")).filter(|v| truthy(v))
        .and_then(|v| int_of(Some(v))).unwrap_or(1);
    Ok(Attributes {
        height, width, width_bytes: need("uiWidthBytes")?, components: need("uiComp")?, channels,
        bits_in_memory: need("uiBpcInMemory")?,
        compression: match comp { 0 => Some("lossless"), 1 => Some("lossy"), _ => None },
        sequence_count: need("uiSequenceCount")?,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct Loop {
    /// "T", "P", "Z", or "S" (a spectral marker)
    pub kind: &'static str,
    pub count: i64,
    pub level: i64,
}

fn len_of(v: Option<&MV>) -> usize {
    match v {
        Some(MV::Dict(d)) => d.len(),
        Some(MV::List(l)) | Some(MV::Tuple(l)) => l.len(),
        Some(MV::Bytes(b)) => b.len(),
        Some(MV::Str(s)) => s.chars().count(),
        _ => 0,
    }
}

/// The values of a validity list (a dict sorted by key, a list, or bytes) as flags.
fn flags(v: &MV) -> Vec<bool> {
    match v {
        MV::Dict(d) => {
            let mut d = d.clone();
            d.sort_by(|a, b| a.0.cmp(&b.0));
            d.iter().map(|(_, x)| truthy(x)).collect()
        }
        MV::List(l) | MV::Tuple(l) => l.iter().map(truthy).collect(),
        MV::Bytes(b) => b.iter().map(|&x| x != 0).collect(),
        _ => Vec::new(),
    }
}

fn single_loop(exp: &MV) -> Result<Option<Loop>> {
    let kind = int_of(exp.get("eType")).unwrap_or(0);
    let mut pars = match exp.get("uLoopPars") {
        Some(p) if truthy(p) => p,
        _ => return Ok(None),
    };
    if let MV::Dict(d) = pars {
        if d.len() == 1 && d[0].0 == "i0000000000" {
            pars = &d[0].1;
        }
    }
    let count = |k: &str| int_of(pars.get(k)).unwrap_or(0);
    let lp = |kind: &'static str, count: i64| Loop { kind, count, level: 0 };
    Ok(match kind {
        1 => {
            let n = count("uiCount");
            if n != 0 { Some(lp("T", n)) } else { None }
        }
        2 => {
            let points = pars.get("Points");
            let mut n = if matches!(points, Some(MV::Dict(_))) { len_of(points) } else { len_of(pars.get("dPosX")) } as i64;
            if let Some(valid) = exp.get("pItemValid").filter(|v| truthy(v)) {
                let f = flags(valid);
                n = f.iter().take(n.max(0) as usize).filter(|&&ok| ok).count() as i64;
            }
            Some(lp("P", n))
        }
        4 => Some(lp("Z", count("uiCount"))),
        8 => {
            let valid = pars.get("pPeriodValid").map(flags).unwrap_or_default();
            let periods = match pars.get("pPeriod") {
                Some(MV::Dict(d)) => d.iter().map(|(_, v)| v).collect::<Vec<_>>(),
                _ => return Err(corrupt("ND2 NE time loop without its periods")),
            };
            let n: i64 = periods.iter().zip(&valid).filter(|(_, &ok)| ok)
                .map(|(p, _)| int_of(p.get("uiCount")).unwrap_or(0)).sum();
            Some(lp("T", n))
        }
        6 => Some(lp("S", 0)),
        7 => return Err(unsupported("ND2 with a custom experiment loop")),
        k => return Err(unsupported(format!("ND2 experiment loop type {k}"))),
    })
}

/// `experiment`: the experiment loops, outermost first (frame numbers run over
/// them in this order).
pub fn experiment(raw: &MV, level: i64, dest: Vec<Loop>) -> Result<Vec<Loop>> {
    let raw = if level == 0 { raw.get("SLxExperiment").unwrap_or(raw) } else { raw };
    let mut dest = dest;
    let mut level = level;
    let Some(mut lp) = single_loop(raw)? else { return Ok(dest) };
    if lp.count == 0 && lp.kind != "S" {
        return Ok(dest);
    }
    if lp.kind == "S" {
        level -= 1;
    } else if dest.last().is_none_or(|d| d.level < level) {
        lp.level = level;
        dest.push(lp);
    } else {
        let prev = dest.last().unwrap();
        if prev.level == level && prev.kind == lp.kind && prev.count < lp.count {
            lp.level = level;
            *dest.last_mut().unwrap() = lp;
        }
    }
    if let Some(pars @ MV::Dict(_)) = raw.get("uLoopPars") {
        if let Some(sub) = pars.get("pSubLoops") {
            let next = sub.get("i0000000000").and_then(|x| x.get("ppNextLevelEx"));
            if let Some(first) = next.and_then(|n| n.get("i0000000000")) {
                let empty = MV::Dict(Vec::new());
                let e = first.get("SLxExperiment").unwrap_or(&empty);
                let more = experiment(e, 0, Vec::new())?;
                dest.extend(more);
            }
        }
    }
    if let Some(MV::Dict(items)) = raw.get("ppNextLevelEx") {
        for (_, item) in items {
            dest = experiment(item, level + 1, dest)?;
        }
    }
    Ok(dest)
}

// ---------------------------------------------------------------- one file

/// What the images of one ND2 file share (backends/nd2.py's `Nd2Parser`): the
/// version, the chunk map, the picture metadata and experiment as decoded, the
/// attributes, the loops, and each frame's chunk header offset.
#[derive(Debug, Clone)]
pub struct Nd2Structure {
    pub version: (u32, u32),
    pub chunks: Vec<(Vec<u8>, u64, u64)>,
    /// `ImageMetadataSeqLV|0!` decoded (version 2: with its calibration), unwrapped
    /// from `SLxPictureMetadata`
    pub picture: MV,
    pub experiment: MV,
    pub attributes: Attributes,
    pub loops: Vec<Loop>,
    /// frame number -> offset of its chunk header
    pub frames: Vec<(u64, u64)>,
}

pub fn open(path: &Path) -> Result<Nd2Structure> {
    let f = File::open(path)?;
    let len = f.metadata()?.len();
    let r = Reader::new(&f, len);
    let version = version(&r.read_at(0, START_CHUNK)?)?;
    if version.0 < 2 {
        return Err(Error::new(ErrorKind::NotFormat("ND2 version 3"), "legacy (JPEG 2000) ND2"));
    }
    let chunks = chunkmap(&r)?;
    let two = version < (3, 0);
    let decoded = |name: &[u8]| -> Result<MV> {
        let name: Vec<u8> = if two {
            String::from_utf8_lossy(name).replace("LV", "").into_bytes()
        } else {
            name.to_vec()
        };
        let Some((_, at, _)) = chunks.iter().find(|(n, _, _)| *n == name) else { return Ok(MV::Dict(Vec::new())) };
        let data = read_chunk(&r, *at, None)?;
        if two { decode_xml(&data) } else { decode_clx_lite(&data, 1) }
    };
    let mut picture = decoded(b"ImageMetadataSeqLV|0!")?;
    let experiment_raw = decoded(b"ImageMetadataLV!")?;
    if two {
        let cal = decoded(b"ImageCalibrationLV|0!")?;
        if let MV::Dict(d) = &mut picture {
            set(d, "dCalibration", cal.get("dCalibration").cloned().unwrap_or(MV::None));
            set(d, "bCalibrated", cal.get("bValid").cloned().unwrap_or(MV::Bool(false)));
            if let Some((_, MV::Dict(planes))) = d.iter_mut().find(|(k, v)| k == "sPicturePlanes" && truthy(v)) {
                if !planes.iter().any(|(k, _)| k == "sPlaneNew") {
                    let plane = planes.iter().find(|(k, _)| k == "sPlane").map(|(_, v)| v.clone())
                        .filter(truthy).unwrap_or(MV::Dict(Vec::new()));
                    planes.push(("sPlaneNew".into(), plane));
                }
            }
        }
    }
    let attributes = attributes(&decoded(b"ImageAttributesLV!")?, &picture)?;
    let loops = experiment(&experiment_raw, 0, Vec::new())?;
    let picture = picture.get("SLxPictureMetadata").cloned().unwrap_or(picture);
    let mut frames: Vec<(u64, u64)> = Vec::new();
    let mut place: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    for (name, at, _) in &chunks {
        if let Some(rest) = name.strip_prefix(b"ImageDataSeq|") {
            let n = std::str::from_utf8(&rest[..rest.len().saturating_sub(1)]).ok()
                .and_then(|t| t.trim().parse::<u64>().ok())
                .ok_or_else(|| corrupt("ND2 frame chunk without its number"))?;
            match place.get(&n) {
                Some(&k) => frames[k].1 = *at,
                None => {
                    place.insert(n, frames.len());
                    frames.push((n, *at));
                }
            }
        }
    }
    Ok(Nd2Structure { version, chunks, picture, experiment: experiment_raw, attributes, loops, frames })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utf16z(s: &str) -> Vec<u8> {
        let mut b: Vec<u8> = s.encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
        b.extend([0, 0]);
        b
    }

    fn item(kind: u8, name: &str, value: &[u8]) -> Vec<u8> {
        let mut b = vec![kind, (name.encode_utf16().count() + 1) as u8];
        b.extend(utf16z(name));
        b.extend(value);
        b
    }

    #[test]
    fn clx_scalars_and_strings() {
        let mut d = item(UINT32, "uiWidth", &512u32.to_le_bytes());
        d.extend(item(DOUBLE, "dX", &1.5f64.to_le_bytes()));
        d.extend(item(STRING, "wsName", &utf16z("DAPI")));
        let v = decode_clx_lite(&d, 3).unwrap();
        assert_eq!(v.get("uiWidth"), Some(&MV::Int(512)));
        assert_eq!(v.get("dX"), Some(&MV::Float(1.5)));
        assert_eq!(v.get("wsName"), Some(&MV::Str("DAPI".into())));
    }

    #[test]
    fn base64_as_python() {
        assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64("aGVs\nbG8=").unwrap(), b"hello");
    }
}
