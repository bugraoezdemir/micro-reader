//! TIFF tag values (Workplan MR25, stage 3a), as tifffile's `TiffTag.value` gives
//! them: numbers by data type, ASCII decoded (UTF-8, else cp1252, else bytes),
//! BYTE and UNDEFINED as bytes, one value as a scalar except for the tags tifffile
//! keeps as tuples. The tags with readers of their own (UIC, CZ_LSMINFO, ...) are
//! read by the metadata modules.

use super::structure::{type_size, Reader, Tag, READ_TAGS};

/// Tags tifffile keeps as tuples even with one value (TIFF.TAG_TUPLE).
pub const TUPLE_TAGS: [u16; 14] = [273, 279, 282, 283, 324, 325, 330, 338, 513, 514, 530, 531, 34736, 50838];

#[derive(Debug, Clone, PartialEq)]
pub enum Numbers {
    U(Vec<u64>),
    I(Vec<i64>),
    F(Vec<f64>),
}

impl Numbers {
    fn len(&self) -> usize {
        match self {
            Numbers::U(v) => v.len(),
            Numbers::I(v) => v.len(),
            Numbers::F(v) => v.len(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// BYTE, UNDEFINED, or ASCII that decodes neither as UTF-8 nor as cp1252
    Bytes(Vec<u8>),
    Str(String),
    /// numbers; `scalar`: one value tifffile gives alone; `array`: more than 1024
    /// read as a numpy array
    Numbers { values: Numbers, scalar: bool, array: bool },
}

/// cp1252's characters for 0x80..0x9F (None: undefined, decoding fails).
const CP1252: [Option<char>; 32] = [
    Some('\u{20AC}'), None, Some('\u{201A}'), Some('\u{0192}'), Some('\u{201E}'), Some('\u{2026}'), Some('\u{2020}'),
    Some('\u{2021}'), Some('\u{02C6}'), Some('\u{2030}'), Some('\u{0160}'), Some('\u{2039}'), Some('\u{0152}'), None,
    Some('\u{017D}'), None, None, Some('\u{2018}'), Some('\u{2019}'), Some('\u{201C}'), Some('\u{201D}'),
    Some('\u{2022}'), Some('\u{2013}'), Some('\u{2014}'), Some('\u{02DC}'), Some('\u{2122}'), Some('\u{0161}'),
    Some('\u{203A}'), Some('\u{0153}'), None, Some('\u{017E}'), Some('\u{0178}'),
];

/// Python's `bytes.decode("cp1252")`.
pub fn cp1252(b: &[u8]) -> Option<String> {
    b.iter().map(|&c| match c {
        0x80..=0x9F => CP1252[(c - 0x80) as usize],
        _ => Some(c as char),
    }).collect()
}

/// Python's `str.isspace` for one character.
pub fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// tifffile's ASCII value: trailing NULs off, UTF-8 (else cp1252), stripped.
pub fn ascii(b: &[u8]) -> Value {
    let end = b.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1);
    let b = &b[..end];
    match std::str::from_utf8(b) {
        Ok(s) => Value::Str(s.trim_matches(py_space).to_string()),
        Err(_) => match cp1252(b) {
            Some(s) => Value::Str(s.trim_matches(py_space).to_string()),
            None => Value::Bytes(b.to_vec()),
        },
    }
}

/// A tag's value as tifffile gives it. Err: tifffile raises (a value outside the
/// file, an unknown data type). The tags with readers of their own are not read here.
pub fn value(r: &Reader, t: &Tag) -> Result<Value, String> {
    if READ_TAGS.contains(&t.code) {
        return Err("a tag with a reader of its own".into());
    }
    let size = type_size(t.dtype).ok_or_else(|| format!("invalid dtype={}", t.dtype))?;
    let n = t.count;
    let total = n * size;
    let bytes: Vec<u8> = if t.wide {
        // NDPI: one LONG with high bytes, a 64-bit value
        return Ok(Value::Numbers { values: Numbers::U(r.uints(t).map_err(|e| e.to_string())?),
                                   scalar: !TUPLE_TAGS.contains(&t.code), array: false });
    } else if let Some(raw) = &t.raw {
        raw[..(total as usize).min(raw.len())].to_vec()
    } else {
        if t.value_offset < 8 || t.value_offset + total > r.len {
            return Err(format!("invalid valueoffset={}", t.value_offset));
        }
        r.read_at(t.value_offset, total as usize).map_err(|e| e.to_string())?
    };
    match t.dtype {
        1 | 7 => return Ok(Value::Bytes(bytes)),
        2 => return Ok(ascii(&bytes)),
        _ => {}
    }
    let array = t.raw.is_none() && !TUPLE_TAGS.contains(&t.code) && n > 1024;
    let little = r.header.little;
    let w = |c: &[u8]| -> [u8; 8] {
        let mut a = [0u8; 8];
        if little {
            a[..c.len()].copy_from_slice(c);
        } else {
            for (k, &x) in c.iter().rev().enumerate() {
                a[k] = x;
            }
        }
        a
    };
    let u = |c: &[u8]| u64::from_le_bytes(w(c));
    let unit = match t.dtype {
        5 | 10 => 4,
        _ => size as usize,
    };
    let chunks = bytes.chunks_exact(unit);
    let values = match t.dtype {
        3 | 4 | 5 | 13 | 16 | 18 => Numbers::U(chunks.map(u).collect()),
        6 => Numbers::I(chunks.map(|c| c[0] as i8 as i64).collect()),
        8 => Numbers::I(chunks.map(|c| u(c) as u16 as i16 as i64).collect()),
        9 | 10 => Numbers::I(chunks.map(|c| u(c) as u32 as i32 as i64).collect()),
        17 => Numbers::I(chunks.map(|c| u(c) as i64).collect()),
        11 => Numbers::F(chunks.map(|c| f32::from_bits(u(c) as u32) as f64).collect()),
        12 => Numbers::F(chunks.map(|c| f64::from_bits(u(c))).collect()),
        _ => return Err(format!("invalid dtype={}", t.dtype)),
    };
    let scalar = !array && values.len() == 1 && !TUPLE_TAGS.contains(&t.code);
    Ok(Value::Numbers { values, scalar, array })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_rules() {
        assert_eq!(ascii(b" abc \0\0"), Value::Str("abc".into()));
        assert_eq!(ascii(b"\xe9t\xe9\0"), Value::Str("\u{e9}t\u{e9}".into()));
        assert_eq!(ascii(b"a\x81b"), Value::Bytes(b"a\x81b".to_vec()));
        assert_eq!(ascii(b"\x1cx\x1f"), Value::Str("x".into()));
    }
}
