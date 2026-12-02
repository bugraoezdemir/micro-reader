//! Metadata values as Python's dicts hold them (shared by the formats whose
//! metadata must match micro-reader's Python readers value for value: TIFF's
//! tifffile dicts, ND2's CLX-lite trees): a tree the Python binding turns into
//! dicts, lists, tuples and arrays.

/// A metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum MV {
    None,
    Bool(bool),
    Int(i64),
    /// an integer above i64's range (Python's ints have none)
    UInt(u64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    /// (year, month, day, hour, minute, second, microsecond)
    DateTime([i64; 7]),
    /// a uuid.UUID
    Uuid(u128),
    /// a tuple (struct values)
    Tuple(Vec<MV>),
    List(Vec<MV>),
    /// a numpy array: shape, element kind ('f', 'u', 'i', 'M' datetime64 as DateTime
    /// values) and the values in C order
    Array(Vec<usize>, char, Vec<MV>),
    Dict(Vec<(String, MV)>),
}

impl MV {
    pub fn get(&self, key: &str) -> Option<&MV> {
        match self {
            MV::Dict(d) => d.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
}

/// Python's `str.isspace` for one character.
pub fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn underscores_ok(t: &str) -> bool {
    let c: Vec<char> = t.chars().collect();
    (0..c.len()).all(|i| c[i] != '_' || (i > 0 && i + 1 < c.len() && c[i - 1].is_ascii_digit()
                                         && c[i + 1].is_ascii_digit()))
}

/// Python's `int(str)` (within i64).
pub fn py_int(s: &str) -> Option<i64> {
    let t = s.trim_matches(py_space);
    if !underscores_ok(t) {
        return None;
    }
    let t = t.replace('_', "");
    let body = t.strip_prefix(['+', '-']).unwrap_or(&t);
    if body.is_empty() || !body.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    t.parse::<i64>().ok()
}

/// Python's `float(str)`.
pub fn py_float(s: &str) -> Option<f64> {
    let t = s.trim_matches(py_space);
    let l = t.to_ascii_lowercase();
    let neg = l.starts_with('-');
    match l.strip_prefix(['+', '-']).unwrap_or(&l) {
        "inf" | "infinity" => return Some(if neg { f64::NEG_INFINITY } else { f64::INFINITY }),
        "nan" => return Some(f64::NAN),
        _ => {}
    }
    if !underscores_ok(t) {
        return None;
    }
    let t = t.replace('_', "");
    if t.is_empty() || !t.chars().all(|x| x.is_ascii_digit() || "+-.eE".contains(x)) {
        return None;
    }
    t.parse::<f64>().ok()
}

/// A dict that keeps Python's order: a new key goes last, an existing one keeps
/// its place.
pub fn set(d: &mut Vec<(String, MV)>, key: &str, v: MV) {
    match d.iter_mut().find(|(k, _)| k == key) {
        Some(e) => e.1 = v,
        None => d.push((key.to_string(), v)),
    }
}

