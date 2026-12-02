//! Parsing a DICOM file's structure (PS3.10 file format, PS3.5 encoding).
//!
//! - **Preamble and file meta:** the 128-byte preamble and "DICM" are optional;
//!   so is the file meta group, which is always Explicit VR Little Endian.
//!   Without it, the encoding is found from the first element.
//! - **Encodings:** Implicit VR Little Endian, Explicit VR Little Endian,
//!   Explicit VR Big Endian (retired), and Deflated Explicit VR Little Endian,
//!   which is inflated into memory. Every other transfer syntax is Explicit VR
//!   Little Endian with encapsulated pixel data.
//! - **Sequences:** sequences and items of defined and of undefined length,
//!   nested to any depth. An element of VR UN with undefined length is a
//!   sequence in Implicit VR Little Endian (PS3.5, 6.2.2).
//! - **Large values are skipped:** pixel data, and any value longer than
//!   `Options::max_value`, are recorded by offset and length, not read.
//!   Encapsulated pixel data is walked fragment by fragment, reading only the
//!   8-byte item headers.
//! - **Elements stay in file order,** raw: `value.rs` turns them into numbers and
//!   strings on request.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::dicom::dict;
use crate::dicom::error::{tag_text, DicomError, ErrorKind, Result};
use crate::dicom::source::{read_at, Reader};
use crate::dicom::vr::Vr;

pub const UNDEFINED: u32 = 0xFFFF_FFFF;
pub const ITEM: u32 = 0xFFFE_E000;
pub const ITEM_DELIMITATION: u32 = 0xFFFE_E00D;
pub const SEQUENCE_DELIMITATION: u32 = 0xFFFE_E0DD;
pub const PIXEL_DATA: u32 = 0x7FE0_0010;
pub const FLOAT_PIXEL_DATA: u32 = 0x7FE0_0008;
pub const DOUBLE_FLOAT_PIXEL_DATA: u32 = 0x7FE0_0009;
pub const TRANSFER_SYNTAX_UID: u32 = 0x0002_0010;

pub const IMPLICIT_LE: &str = "1.2.840.10008.1.2";
pub const EXPLICIT_LE: &str = "1.2.840.10008.1.2.1";
pub const DEFLATED_LE: &str = "1.2.840.10008.1.2.1.99";
pub const EXPLICIT_BE: &str = "1.2.840.10008.1.2.2";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Encoding {
    pub explicit: bool,
    pub little: bool,
}

impl Encoding {
    pub const IMPLICIT_LE: Encoding = Encoding { explicit: false, little: true };
    pub const EXPLICIT_LE: Encoding = Encoding { explicit: true, little: true };
    pub const EXPLICIT_BE: Encoding = Encoding { explicit: true, little: false };
}

#[derive(Debug, Clone)]
pub struct Element {
    pub tag: u32,
    pub vr: Vr,
    /// Where the value starts (in the inflated data for deflated files).
    pub offset: u64,
    /// The value's length as written; `UNDEFINED` for sequences and encapsulated
    /// pixel data of undefined length.
    pub length: u32,
    pub value: Value,
}

#[derive(Debug, Clone)]
pub enum Value {
    Bytes(Vec<u8>),
    /// Not read: pixel data, or longer than `Options::max_value`.
    Deferred,
    Sequence(Vec<Item>),
    Fragments(Fragments),
}

#[derive(Debug, Clone)]
pub struct Item {
    /// Where the item's first element starts.
    pub offset: u64,
    pub elements: Vec<Element>,
}

#[derive(Debug, Clone)]
pub struct Fragments {
    /// The Basic Offset Table as written (often empty).
    pub offset_table: Vec<u8>,
    /// Every fragment after the offset table.
    pub items: Vec<Fragment>,
}

#[derive(Debug, Clone, Copy)]
pub struct Fragment {
    /// Where the fragment's item tag starts: offset tables count from the first one.
    pub item_offset: u64,
    /// Where its bytes start.
    pub offset: u64,
    pub length: u32,
}

#[derive(Debug, Clone)]
pub struct Options {
    /// Values longer than this are skipped, and read on request.
    pub max_value: u64,
    /// Stop at the pixel data: no fragments, no frame index.
    pub stop_before_pixels: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { max_value: 16 << 20, stop_before_pixels: false }
    }
}

#[derive(Debug)]
pub struct DicomFile {
    pub path: PathBuf,
    /// The 128-byte preamble and "DICM" were present.
    pub preamble: bool,
    /// The file meta group (0002,xxxx).
    pub meta: Vec<Element>,
    /// From the file meta, else found from the data.
    pub transfer_syntax: String,
    /// How the data set is encoded (after inflating, for deflated files).
    pub encoding: Encoding,
    pub deflated: bool,
    pub elements: Vec<Element>,
    /// The inflated data set of a deflated file: element offsets point into it.
    pub memory: Option<Arc<Vec<u8>>>,
    /// Things the parser put right, as pydicom does, named.
    pub warnings: Vec<String>,
}

/// Parses `path`.
pub fn parse_file(path: impl AsRef<Path>, options: &Options) -> Result<DicomFile> {
    let path = path.as_ref();
    let file = std::fs::File::open(path)
        .map_err(|e| DicomError::new(ErrorKind::Io, format!("{}: {e}", path.display())))?;
    let reader = Reader::from_file(file)?;
    parse(reader, path.to_path_buf(), options, None)
}

/// Parses a file held in memory (tests, data already read).
pub fn parse_bytes(data: Vec<u8>, options: &Options) -> Result<DicomFile> {
    let data = Arc::new(data);
    // offsets point into the bytes given: they are kept for value and frame reads
    parse(Reader::from_memory(data.clone()), PathBuf::new(), options, Some(data))
}

fn parse(mut r: Reader, path: PathBuf, options: &Options, source: Option<Arc<Vec<u8>>>)
    -> Result<DicomFile> {
    let mut warnings = Vec::new();
    // preamble
    let mut preamble = false;
    if r.len() >= 132 {
        let head = r.peek(132)?;
        if &head[128..132] == b"DICM" {
            preamble = true;
            r.skip(132, "the preamble")?;
        }
    }
    if !preamble && r.len() >= 4 && r.peek(4)? == b"DICM" {
        r.skip(4, "the magic")?;
        warnings.push("no 128-byte preamble before \"DICM\"".into());
    }
    // file meta
    let mut meta = Vec::new();
    if r.remaining() >= 8 {
        let b = r.peek(2)?;
        if u16::from_le_bytes([b[0], b[1]]) == 0x0002 {
            meta = read_meta(&mut r, options, &mut warnings)?;
        }
    }
    if !preamble && meta.is_empty() {
        check_looks_like_dicom(&mut r)?;
    }
    let declared = meta
        .iter()
        .find(|e| e.tag == TRANSFER_SYNTAX_UID)
        .and_then(|e| match &e.value {
            Value::Bytes(b) => Some(clean_uid(b)),
            _ => None,
        });
    let (transfer_syntax, mut encoding, deflated) = match declared.as_deref() {
        Some(ts) => {
            let (enc, defl) = encoding_of(ts);
            (ts.to_string(), enc, defl)
        }
        None => {
            let enc = guess_encoding(&mut r)?;
            warnings.push("no transfer syntax in the file meta: the encoding was found from the data".into());
            let ts = match enc {
                Encoding { explicit: false, .. } => IMPLICIT_LE,
                Encoding { little: false, .. } => EXPLICIT_BE,
                _ => EXPLICIT_LE,
            };
            (ts.to_string(), enc, false)
        }
    };
    let mut memory = source;
    let mut body = if deflated {
        let raw = r.rest()?;
        let inflated = miniz_oxide::inflate::decompress_to_vec(&raw)
            .or_else(|_| miniz_oxide::inflate::decompress_to_vec_zlib(&raw))
            .map_err(|e| DicomError::new(ErrorKind::Malformed,
                                         format!("the deflated data set does not inflate ({e:?})")))?;
        let m = Arc::new(inflated);
        memory = Some(m.clone());
        Reader::from_memory(m)
    } else {
        r
    };
    // the data set may contradict the transfer syntax (pydicom puts this right too)
    if let Some(found) = check_first_element(&mut body, encoding)? {
        warnings.push(format!(
            "the transfer syntax says {} VR, but the data set is {} VR: read as {}",
            if encoding.explicit { "explicit" } else { "implicit" },
            if found.explicit { "explicit" } else { "implicit" },
            if found.explicit { "explicit" } else { "implicit" }));
        encoding = found;
    }
    let mut ctx = Ctx { options, warnings: &mut warnings };
    let elements = read_elements(&mut body, encoding, End::Eof, 0, &mut ctx)?;
    Ok(DicomFile { path, preamble, meta, transfer_syntax, encoding, deflated, elements, memory, warnings })
}

/// Without preamble or file meta, the data must start with a plausible element.
fn check_looks_like_dicom(r: &mut Reader) -> Result<()> {
    let b = r.peek(8)?;
    if b.len() < 8 {
        return Err(DicomError::new(ErrorKind::NOT_DICOM, "too short for a DICOM element").at(r.pos()));
    }
    let group_le = u16::from_le_bytes([b[0], b[1]]);
    let group_be = u16::from_be_bytes([b[0], b[1]]);
    let plausible = |g: u16| matches!(g, 0x0002 | 0x0004 | 0x0008 | 0x0010 | 0x0018 | 0x0020 | 0x0028);
    if plausible(group_le) || plausible(group_be) {
        Ok(())
    } else {
        Err(DicomError::new(ErrorKind::NOT_DICOM,
                            format!("no \"DICM\" preamble, no file meta, and the first group {group_le:04X} is not a DICOM group"))
            .at(r.pos()))
    }
}

fn encoding_of(ts: &str) -> (Encoding, bool) {
    match ts {
        IMPLICIT_LE => (Encoding::IMPLICIT_LE, false),
        EXPLICIT_BE => (Encoding::EXPLICIT_BE, false),
        DEFLATED_LE => (Encoding::EXPLICIT_LE, true),
        _ => (Encoding::EXPLICIT_LE, false),
    }
}

fn guess_encoding(r: &mut Reader) -> Result<Encoding> {
    let b = r.peek(6)?;
    if b.len() < 6 {
        return Ok(Encoding::IMPLICIT_LE);
    }
    let explicit = Vr::from_bytes([b[4], b[5]]).is_some();
    let group_le = u16::from_le_bytes([b[0], b[1]]);
    let little = group_le <= 0x00FF || group_le == 0x7FE0 || group_le == 0xFFFE;
    Ok(match (explicit, little) {
        (true, false) => Encoding::EXPLICIT_BE,
        (true, true) => Encoding::EXPLICIT_LE,
        _ => Encoding::IMPLICIT_LE,
    })
}

/// The encoding the first element shows, when it is not the declared one.
fn check_first_element(r: &mut Reader, declared: Encoding) -> Result<Option<Encoding>> {
    let b = r.peek(6)?;
    if b.len() < 6 {
        return Ok(None);
    }
    let vr_like = Vr::from_bytes([b[4], b[5]]).is_some();
    if declared.explicit && !vr_like {
        // an implicit length (4 bytes) where the VR should be
        return Ok(Some(Encoding { explicit: false, little: declared.little }));
    }
    if !declared.explicit && vr_like {
        // two VR letters where an implicit length starts: implicit lengths below
        // 0x4141 would have zero high bytes; letters there mean explicit VR
        let tag = if declared.little { u32::from_le_bytes([b[2], b[3], b[0], b[1]]) } else { 0 };
        let dict_vr = dict::implicit_vr(tag);
        if dict_vr.0 == [b[4], b[5]] {
            return Ok(Some(Encoding { explicit: true, little: declared.little }));
        }
    }
    Ok(None)
}

fn clean_uid(b: &[u8]) -> String {
    String::from_utf8_lossy(b).trim_end_matches(['\0', ' ']).trim().to_string()
}

fn read_meta(r: &mut Reader, options: &Options, warnings: &mut Vec<String>) -> Result<Vec<Element>> {
    let mut out = Vec::new();
    loop {
        if r.remaining() < 8 {
            break;
        }
        let b = r.peek(6)?;
        if u16::from_le_bytes([b[0], b[1]]) != 0x0002 {
            break;
        }
        let enc = if Vr::from_bytes([b[4], b[5]]).is_some() {
            Encoding::EXPLICIT_LE
        } else {
            if !warnings.iter().any(|w| w.contains("file meta")) {
                warnings.push("the file meta group is written in implicit VR".into());
            }
            Encoding::IMPLICIT_LE
        };
        let mut ctx = Ctx { options, warnings };
        let el = read_element(r, enc, 0, &mut ctx)?;
        out.push(el);
    }
    Ok(out)
}

struct Ctx<'a> {
    options: &'a Options,
    warnings: &'a mut Vec<String>,
}

#[derive(Clone, Copy)]
enum End {
    Eof,
    At(u64),
    Delimiter,
}

fn read_tag(r: &mut Reader, little: bool) -> Result<u32> {
    let g = r.u16(little, "a tag")? as u32;
    let e = r.u16(little, "a tag")? as u32;
    Ok((g << 16) | e)
}

fn read_elements(r: &mut Reader, enc: Encoding, end: End, depth: usize, ctx: &mut Ctx)
    -> Result<Vec<Element>> {
    let mut out = Vec::new();
    loop {
        match end {
            End::At(e) => {
                if r.pos() == e {
                    break;
                }
                if r.remaining() == 0 && r.pos() < e {
                    ctx.warnings.push(format!("an item's length runs {} bytes past the end of the file", e - r.pos()));
                    break;
                }
                if r.pos() > e {
                    return Err(DicomError::new(ErrorKind::Malformed,
                                               format!("an element runs {} bytes past its item's end", r.pos() - e))
                        .at(e));
                }
            }
            End::Eof => {
                let left = r.remaining();
                if left == 0 {
                    break;
                }
                if left < 8 {
                    let tail = r.peek(left as usize)?;
                    if tail.iter().all(|&b| b == 0) {
                        ctx.warnings.push(format!("{left} zero bytes after the last element"));
                        r.skip(left, "trailing bytes")?;
                        break;
                    }
                    return Err(DicomError::new(ErrorKind::Truncated,
                                               format!("{left} bytes after the last element, too few for an element"))
                        .at(r.pos()));
                }
            }
            End::Delimiter => {
                if r.remaining() == 0 {
                    // pydicom reads such files too: the delimiters are missing, nothing else
                    ctx.warnings.push("the file ends inside an item of undefined length (no delimiter)".into());
                    break;
                }
            }
        }
        let start = r.pos();
        let b = r.peek(4)?;
        let tag = if b.len() == 4 {
            let (g, e) = if enc.little {
                (u16::from_le_bytes([b[0], b[1]]), u16::from_le_bytes([b[2], b[3]]))
            } else {
                (u16::from_be_bytes([b[0], b[1]]), u16::from_be_bytes([b[2], b[3]]))
            };
            ((g as u32) << 16) | e as u32
        } else {
            0
        };
        if tag == ITEM_DELIMITATION {
            r.skip(4, "an item delimiter")?;
            let _len = r.u32(enc.little, "an item delimiter")?;
            match end {
                End::Delimiter => break,
                _ => {
                    ctx.warnings.push(format!("a stray item delimiter at byte {start}, skipped"));
                    continue;
                }
            }
        }
        if tag == SEQUENCE_DELIMITATION || tag == ITEM {
            return Err(DicomError::new(ErrorKind::Malformed,
                                       format!("{} where a data element must be",
                                               if tag == ITEM { "an item" } else { "a sequence delimiter" }))
                .at(start));
        }
        if depth == 0 && tag == PIXEL_DATA && ctx.options.stop_before_pixels {
            break;
        }
        let el = read_element(r, enc, depth, ctx).map_err(|e| e.at(start))?;
        out.push(el);
    }
    Ok(out)
}

fn read_element(r: &mut Reader, enc: Encoding, depth: usize, ctx: &mut Ctx) -> Result<Element> {
    let start = r.pos();
    let tag = read_tag(r, enc.little)?;
    let (vr, length) = if enc.explicit {
        let mut vb = [0u8; 2];
        r.read_exact(&mut vb, "a VR")?;
        match Vr::from_bytes(vb) {
            Some(vr) => {
                if vr.long_length() {
                    r.skip(2, "a reserved field")?;
                    (vr, r.u32(enc.little, "a length")?)
                } else {
                    (vr, r.u16(enc.little, "a length")? as u32)
                }
            }
            None => {
                // not a VR: some writers mix in an implicit element; read it so
                r.seek_to(start + 4)?;
                ctx.warnings.push(format!(
                    "element {} has no valid VR ({:?}): read as implicit VR",
                    tag_text(tag), String::from_utf8_lossy(&vb)));
                (dict::implicit_vr(tag), r.u32(enc.little, "a length")?)
            }
        }
    } else {
        (dict::implicit_vr(tag), r.u32(enc.little, "a length")?)
    };
    let offset = r.pos();
    let name = || {
        let kw = dict::keyword(tag);
        if kw.is_empty() { tag_text(tag) } else { kw.to_string() }
    };
    // encapsulated pixel data
    if tag == PIXEL_DATA && length == UNDEFINED && depth == 0 {
        let fr = read_fragments(r, enc).map_err(|e| e.with_tag(tag))?;
        return Ok(Element { tag, vr, offset, length, value: Value::Fragments(fr) });
    }
    // UN that the dictionary knows as SQ is a sequence too (pydicom: replace_un_with_known_vr)
    let is_sequence = vr == Vr::SQ
        || (length == UNDEFINED && (vr == Vr::UN || !enc.explicit))
        || (vr == Vr::UN && dict::implicit_vr(tag) == Vr::SQ);
    if is_sequence {
        // UN of undefined length: implicit VR little endian inside (PS3.5 6.2.2)
        let inner = if vr == Vr::UN && enc.explicit { Encoding::IMPLICIT_LE } else { enc };
        let items = read_sequence(r, inner, length, depth, ctx).map_err(|e| {
            let e = e.with_tag(tag);
            if e.path.is_empty() { e } else { e.within(name()) }
        })?;
        return Ok(Element { tag, vr: Vr::SQ, offset, length, value: Value::Sequence(items) });
    }
    if length == UNDEFINED {
        return Err(DicomError::new(ErrorKind::Malformed,
                                   format!("undefined length on an element of VR {}", vr.as_str()))
            .with_tag(tag).at(start));
    }
    let pixels = matches!(tag, PIXEL_DATA | FLOAT_PIXEL_DATA | DOUBLE_FLOAT_PIXEL_DATA);
    if pixels && depth == 0 && length as u64 > r.remaining() {
        // pixel data cut short: the metadata stays readable, the frames say what is missing
        let have = r.remaining();
        ctx.warnings.push(format!("the pixel data is truncated: {have} of {length} bytes"));
        r.skip(have, "the pixel data")?;
        return Ok(Element { tag, vr, offset, length: have as u32, value: Value::Deferred });
    }
    let big = pixels || length as u64 > ctx.options.max_value;
    let value = if big {
        r.skip(length as u64, "a value").map_err(|e| e.with_tag(tag))?;
        Value::Deferred
    } else {
        Value::Bytes(r.read_vec(length as u64, "a value").map_err(|e| e.with_tag(tag))?)
    };
    Ok(Element { tag, vr, offset, length, value })
}

fn read_sequence(r: &mut Reader, enc: Encoding, length: u32, depth: usize, ctx: &mut Ctx)
    -> Result<Vec<Item>> {
    let end = (length != UNDEFINED).then(|| r.pos() + length as u64);
    let mut items = Vec::new();
    loop {
        if let Some(e) = end {
            if r.remaining() == 0 && r.pos() < e {
                ctx.warnings.push(format!("a sequence's length runs {} bytes past the end of the file", e - r.pos()));
                break;
            }
            if r.pos() >= e {
                if r.pos() > e {
                    return Err(DicomError::new(ErrorKind::Malformed,
                                               "an item runs past its sequence's end").at(e));
                }
                break;
            }
        }
        if end.is_none() && r.remaining() == 0 {
            ctx.warnings.push("the file ends inside a sequence of undefined length (no delimiter)".into());
            break;
        }
        let start = r.pos();
        let tag = read_tag(r, enc.little)?;
        let ilen = r.u32(enc.little, "an item length")?;
        if tag == SEQUENCE_DELIMITATION {
            if end.is_some() {
                ctx.warnings.push(format!("a sequence delimiter inside a sequence of defined length at byte {start}"));
            }
            break;
        }
        if tag != ITEM {
            return Err(DicomError::new(ErrorKind::Malformed,
                                       format!("element {} where an item must be", tag_text(tag)))
                .at(start).within(format!("[{}]", items.len())));
        }
        let istart = r.pos();
        let elements = if ilen == UNDEFINED {
            read_elements(r, enc, End::Delimiter, depth + 1, ctx)
        } else {
            read_elements(r, enc, End::At(istart + ilen as u64), depth + 1, ctx)
        }
        .map_err(|e| e.within(format!("[{}]", items.len())))?;
        items.push(Item { offset: istart, elements });
    }
    Ok(items)
}

fn read_fragments(r: &mut Reader, enc: Encoding) -> Result<Fragments> {
    // item headers are read one by one at their positions: the fragments between
    // them are never read (and never pass through the read buffer)
    let header = |r: &mut Reader, pos: u64| -> Result<(u32, u32)> {
        let mut b = [0u8; 8];
        r.read_small_at(pos, &mut b, "a fragment's item header")?;
        let (g, e, l) = if enc.little {
            (u16::from_le_bytes([b[0], b[1]]), u16::from_le_bytes([b[2], b[3]]),
             u32::from_le_bytes([b[4], b[5], b[6], b[7]]))
        } else {
            (u16::from_be_bytes([b[0], b[1]]), u16::from_be_bytes([b[2], b[3]]),
             u32::from_be_bytes([b[4], b[5], b[6], b[7]]))
        };
        Ok((((g as u32) << 16) | e as u32, l))
    };
    let mut pos = r.pos();
    let (tag, len) = header(r, pos)?;
    if tag != ITEM {
        return Err(DicomError::new(ErrorKind::Malformed,
                                   format!("element {} where the basic offset table must be", tag_text(tag)))
            .at(pos));
    }
    if len == UNDEFINED {
        return Err(DicomError::new(ErrorKind::Malformed, "a basic offset table of undefined length").at(pos));
    }
    r.seek_absolute(pos + 8)?;
    let offset_table = r.read_vec(len as u64, "the basic offset table")?;
    pos = r.pos();
    let mut items = Vec::new();
    loop {
        let (tag, len) = header(r, pos)?;
        if tag == SEQUENCE_DELIMITATION {
            pos += 8;
            break;
        }
        if tag != ITEM {
            return Err(DicomError::new(ErrorKind::Malformed,
                                       format!("element {} among the pixel data's fragments", tag_text(tag)))
                .at(pos));
        }
        if len == UNDEFINED {
            return Err(DicomError::new(ErrorKind::Malformed, "a fragment of undefined length").at(pos));
        }
        if pos + 8 + len as u64 > r.len() {
            return Err(DicomError::new(ErrorKind::Truncated,
                                       format!("fragment {} of {len} bytes runs past the end of the file", items.len()))
                .at(pos));
        }
        items.push(Fragment { item_offset: pos, offset: pos + 8, length: len });
        pos += 8 + len as u64;
    }
    r.seek_absolute(pos)?;
    Ok(Fragments { offset_table, items })
}

impl DicomFile {
    /// A top-level element, the file meta group included.
    pub fn get(&self, tag: u32) -> Option<&Element> {
        if tag >> 16 == 0x0002 {
            return self.meta.iter().find(|e| e.tag == tag);
        }
        self.elements.iter().find(|e| e.tag == tag)
    }

    /// The value's bytes, read from the file (or memory) when it was deferred.
    pub fn value_bytes<'a>(&self, el: &'a Element) -> Result<std::borrow::Cow<'a, [u8]>> {
        match &el.value {
            Value::Bytes(b) => Ok(std::borrow::Cow::Borrowed(b.as_slice())),
            Value::Deferred => Ok(std::borrow::Cow::Owned(
                read_at(&self.path, self.memory.as_ref(), el.offset, el.length as u64)
                    .map_err(|e| e.with_tag(el.tag))?)),
            _ => Err(DicomError::new(ErrorKind::Unsupported, "a sequence or encapsulated value has no plain bytes")
                .with_tag(el.tag)),
        }
    }

    /// Bytes at `offset` of the file (or of the inflated data set).
    pub fn read_at(&self, offset: u64, length: u64) -> Result<Vec<u8>> {
        read_at(&self.path, self.memory.as_ref(), offset, length)
    }

    pub fn is_encapsulated(&self) -> bool {
        matches!(self.get(PIXEL_DATA).map(|e| &e.value), Some(Value::Fragments(_)))
    }
}
