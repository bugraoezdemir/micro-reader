//! The metadata tree of a cellSens `.vsi` file, as micro-reader's Python reader
//! (backends/_vsi_tree.py, after slideio's vsifile.cpp, BSD-3) reads it: a tree of
//! volumes right after the 8-byte TIFF header.
//!
//! - A volume: header size 24 (u16), magic 21321 (u16), version (u32), the first field's
//!   offset from the header (i64), flags (u32; the low 28 bits count the fields).
//! - A field: type (i32: bits 0-23 the value type, bit 27 a second tag follows, bit 28
//!   an extended field holding volumes, bit 30 the value is the size itself), tag (i32;
//!   negative ends the volume), the next field's offset (i32; 0 the last), data size.

pub const VOLUME_MAGIC: u16 = 21321;
const EXTRA_TAG: i32 = 1 << 27;
const EXTENDED: i32 = 1 << 28;
const INLINE: i32 = 1 << 30;
const MAX_DEPTH: usize = 64;

#[derive(Debug, Clone, PartialEq, Default)]
pub enum Value {
    #[default]
    None,
    Int(i64),
    UInt(u64),
    Float(f64),
    Bool(bool),
    Text(String),
    Ints(Vec<i64>),
    Floats(Vec<f64>),
    Rgb(Vec<(u8, u8, u8)>),
}

#[derive(Debug, Clone)]
pub struct Node {
    pub tag: i32,
    pub code: i32,
    pub extended: bool,
    pub second: i32,
    pub value: Value,
    pub children: Vec<Node>,
}

impl Node {
    fn new(tag: i32, code: i32, extended: bool, second: i32) -> Node {
        Node { tag, code, extended, second, value: Value::None, children: Vec::new() }
    }
}

fn int_list(code: i32) -> bool {
    matches!(code, 256..=259 | 267 | 274..=277 | 8195 | 8199 | 8200 | 8470)
}

fn double_list(code: i32) -> bool {
    matches!(code, 11 | 260..=266 | 268 | 279 | 280)
}

fn decode(d: &[u8], code: i32) -> Value {
    let le = |n: usize| -> Option<u64> {
        let s = d.get(..n)?;
        let mut a = [0u8; 8];
        a[..n].copy_from_slice(s);
        Some(u64::from_le_bytes(a))
    };
    let scalar = match code {
        1 => le(1).map(|v| Value::Int(v as u8 as i8 as i64)),
        2 => le(1).map(|v| Value::Int(v as u8 as i64)),
        3 => le(2).map(|v| Value::Int(v as u16 as i16 as i64)),
        4 => le(2).map(|v| Value::Int(v as u16 as i64)),
        5 => le(4).map(|v| Value::Int(v as u32 as i32 as i64)),
        6 | 14 | 271..=273 => le(4).map(|v| Value::Int(v as u32 as i64)),
        7 => le(8).map(|v| Value::Int(v as i64)),
        8 | 17 => le(8).map(Value::UInt),
        9 => le(4).map(|v| Value::Float(f32::from_bits(v as u32) as f64)),
        10 | 18 => le(8).map(|v| Value::Float(f64::from_bits(v))),
        12 => le(1).map(|v| Value::Bool(v as u8 != 0)),
        _ => return decode_list(d, code),
    };
    scalar.unwrap_or(Value::None)
}

fn decode_list(d: &[u8], code: i32) -> Value {
    if code == 13 || code == 8192 {
        let units: Vec<u16> = d.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        let s = String::from_utf16_lossy(&units);
        return Value::Text(s.split('\0').next().unwrap_or("").to_string());
    }
    if int_list(code) {
        return Value::Ints(d.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c) as i64).collect());
    }
    if double_list(code) {
        return Value::Floats(d.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c)).collect());
    }
    if code == 269 || code == 270 {
        let mut t: Vec<(u8, u8, u8)> = Vec::new();
        let mut k = 0;
        while k + 2 < d.len() {
            t.push(if code == 270 { (d[k + 2], d[k + 1], d[k]) } else { (d[k], d[k + 1], d[k + 2]) });
            k += 3;
        }
        return Value::Rgb(t);
    }
    Value::None
}

/// `read_tree`: the root (tag -2) of the tree of a `.vsi` whose bytes are `data`.
pub fn read_tree(data: &[u8]) -> Node {
    let mut root = Node::new(-2, 0, false, -1);
    if data.len() >= 4 && &data[..4] == b"II*\0" {
        read_volume(data, 8, &mut root, 0);
    }
    root
}

fn i32_at(d: &[u8], p: usize) -> i32 {
    i32::from_le_bytes(d[p..p + 4].try_into().unwrap())
}

fn read_volume(data: &[u8], start: usize, parent: &mut Node, depth: usize) -> Option<usize> {
    let size = data.len();
    if depth > MAX_DEPTH || start + 24 > size {
        return None;
    }
    let header_size = u16::from_le_bytes([data[start], data[start + 1]]);
    let magic = u16::from_le_bytes([data[start + 2], data[start + 3]]);
    let first = i64::from_le_bytes(data[start + 8..start + 16].try_into().unwrap());
    let flags = u32::from_le_bytes(data[start + 16..start + 20].try_into().unwrap());
    if header_size != 24 || magic != VOLUME_MAGIC || first < 0 || start as i64 + first >= size as i64 {
        return None;
    }
    let mut at = start + first as usize;
    for _ in 0..(flags & 0x0FFF_FFFF) {
        if at + 16 > size {
            return None;
        }
        let (ftype, tag, nxt) = (i32_at(data, at), i32_at(data, at + 4), i32_at(data, at + 8));
        let dsize = u32::from_le_bytes(data[at + 12..at + 16].try_into().unwrap()) as usize;
        at += 16;
        let mut second = -1;
        if ftype & EXTRA_TAG != 0 {
            if at + 4 > size {
                return None;
            }
            second = i32_at(data, at);
            at += 4;
        }
        if tag < 0 {
            return None;
        }
        let code = ftype & 0xFF_FFFF;
        let mut node = Node::new(tag, code, ftype & EXTENDED != 0, second);
        if node.extended {
            if code == 0 {
                let (end, mut pos) = ((at + dsize).min(size), at);
                while pos < end {
                    match read_volume(data, pos, &mut node, depth + 1) {
                        Some(after) if after > pos => pos = after,
                        _ => break,
                    }
                }
            } else if code == 1 || code == 2 {
                read_volume(data, at, &mut node, depth + 1);
            }
        } else if ftype & INLINE != 0 {
            node.value = Value::Int(dsize as i64);
        } else if dsize > 0 {
            node.value = decode(&data[at.min(size)..(at + dsize).min(size)], code);
        }
        parent.children.push(node);
        if nxt == 0 {
            let end = start as i64 + dsize as i64 + 32;
            return (0 <= end && end < size as i64).then_some(end as usize);
        }
        let next = start as i64 + nxt as i64;
        if !(0 <= next && next < size as i64) {
            return None;
        }
        at = next as usize;
    }
    Some(at)
}
