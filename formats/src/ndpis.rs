//! Hamamatsu NDPIS set files in Rust (Workplan RP6; the Python backend `ndpis` is the
//! reference and its docstring the rules): the `.ndpis` INI text naming one `.ndpi` per
//! channel, each member's filter set (tag 65434, the channel name) and emission
//! wavelength (tag 65451) read on the Rust TIFF parser, and the RGB sample each member's
//! channel is rendered into (blue 380-490 nm, green 490-580, red 580-780). The members'
//! pixels are read by the TIFF route.

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::text::{self, quoted, repr, Found};
use crate::tiff::tags::{py_space, Numbers, Value};

pub const MAGIC: &[u8] = b"[NanoZoomer Digital Pathology Image Set]";
pub const TAG_CHANNEL: u16 = 65434;
pub const TAG_EMISSION: u16 = 65451;
/// Emission wavelength (nm) -> the RGB sample NDP.scan renders it into.
pub const BANDS: [(f64, f64, usize); 3] = [(380.0, 490.0, 2), (490.0, 580.0, 1), (580.0, 780.0, 0)];

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

/// `bytes.lstrip(b"\xef\xbb\xbf")`: every leading byte of the UTF-8 BOM's.
fn lstrip_bom(b: &[u8]) -> &[u8] {
    let n = b.iter().take_while(|c| matches!(c, 0xef | 0xbb | 0xbf)).count();
    &b[n..]
}

pub fn sniff(head: &[u8]) -> bool {
    lstrip_bom(head).starts_with(MAGIC)
}

/// Python's `str.splitlines()`.
fn splitlines(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut it = text.char_indices().peekable();
    while let Some((k, c)) = it.next() {
        if matches!(c, '\n' | '\r' | '\u{0b}' | '\u{0c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}') {
            out.push(&text[start..k]);
            let mut end = k + c.len_utf8();
            if c == '\r' {
                if let Some((_, '\n')) = it.peek() {
                    it.next();
                    end += 1;
                }
            }
            start = end;
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// `read_set`: the member file names, in channel order.
pub fn read_set(path: &Path) -> Result<Vec<String>> {
    use std::io::Read;
    let at = quoted(path);
    let f = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let mut raw = Vec::new();
    f.take(1 << 20).read_to_end(&mut raw).map_err(|e| io(path, e))?;
    let text = String::from_utf8_lossy(lstrip_bom(&raw)).into_owned();
    let mut values: Vec<(String, String)> = Vec::new();
    for line in splitlines(&text) {
        if let Some((key, value)) = line.split_once('=') {
            let key = key.trim_matches(py_space).to_lowercase();
            let value = value.trim_matches(py_space).to_string();
            match values.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = value,
                None => values.push((key, value)),
            }
        }
    }
    let get = |k: &str| values.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str());
    let n: i64 = get("noimages").and_then(|v| v.parse().ok())
        .ok_or_else(|| corrupt(format!("{at}: an NDPIS set file without a whole-number NoImages")))?;
    let mut names = Vec::new();
    for k in 0..n.max(0) {
        match get(&format!("image{k}")) {
            Some(name) if !name.is_empty() => names.push(name.to_string()),
            _ => return Err(corrupt(format!("{at}: NoImages={n}, but Image{k} is missing"))),
        }
    }
    if names.is_empty() {
        return Err(corrupt(format!("{at}: an NDPIS set file listing no images")));
    }
    Ok(names)
}

/// One channel's `.ndpi`.
#[derive(Debug, Clone)]
pub struct Member {
    pub path: PathBuf,
    pub name: Option<String>,
    pub wavelength: Option<f64>,
    /// The RGB sample its channel is in.
    pub band: usize,
}


/// `str(value)` of a scalar tag.
fn value_text(v: &Value) -> Option<String> {
    Some(match v {
        Value::Str(s) => s.clone(),
        Value::Bytes(b) => crate::text::bytes_repr(b),
        Value::Numbers { values, scalar: true, .. } => match values {
            Numbers::U(x) => x.first()?.to_string(),
            Numbers::I(x) => x.first()?.to_string(),
            Numbers::F(x) => text::float_repr(*x.first()?),
        },
        Value::Numbers { .. } => return None,
    })
}

/// `float(value)` of a tag.
fn value_number(v: &Value) -> Option<f64> {
    match v {
        Value::Numbers { values, scalar: true, .. } => Some(match values {
            Numbers::U(x) => *x.first()? as f64,
            Numbers::I(x) => *x.first()? as f64,
            Numbers::F(x) => *x.first()?,
        }),
        Value::Str(s) => s.trim_matches(py_space).parse().ok(),
        Value::Bytes(b) => std::str::from_utf8(b).ok()?.trim_matches(py_space).parse().ok(),
        Value::Numbers { .. } => None,
    }
}

/// `_Member`: a member's channel name, emission wavelength and band, from its first page.
pub fn member(path: &Path) -> Result<Member> {
    let at = quoted(path);
    let (header, ifd, m) = crate::tiff::structure::open_first(path)?;
    let ifd = ifd.ok_or_else(|| corrupt(format!("{at}: a TIFF without pages")))?;
    let r = m.reader(header);
    let tag = |code: u16| -> Result<Option<Value>> {
        match ifd.tags.iter().find(|t| t.code == code) {
            None => Ok(None),
            Some(t) => crate::tiff::tags::value(&r, t).map(Some).map_err(|e| corrupt(format!("{at}: tag {code}: {e}"))),
        }
    };
    let name = match tag(TAG_CHANNEL)? {
        None => None,
        Some(v) => {
            let text = value_text(&v).ok_or_else(|| corrupt(format!("{at}: tag {TAG_CHANNEL} is not one value")))?;
            let t = text.trim_matches(py_space).to_string();
            (!t.is_empty()).then_some(t)
        }
    };
    let wavelength = match tag(TAG_EMISSION)? {
        None => None,
        Some(v) => Some(value_number(&v).ok_or_else(|| corrupt(format!("{at}: tag {TAG_EMISSION} is not a number")))?),
    };
    let band = wavelength.filter(|w| *w != 0.0)
        .and_then(|w| BANDS.iter().find(|(low, high, _)| *low < w && w <= *high).map(|b| b.2))
        .ok_or_else(|| unsupported(format!(
            "{at}: an NDPIS member whose emission wavelength ({}) names no colour band (a colour image in a fluorescence set?): not read yet",
            wavelength.map_or("None".to_string(), text::float_repr))))?;
    Ok(Member { path: path.to_path_buf(), name, wavelength, band })
}

/// A set: its members in channel order (None: missing) and warnings (kind, text), kinds
/// "composite" and "missing".
#[derive(Debug, Clone)]
pub struct Set {
    pub members: Vec<Option<Member>>,
    pub warnings: Vec<(&'static str, String)>,
}

fn list_repr(names: &[String]) -> String {
    let parts: Vec<String> = names.iter().map(|n| repr(n)).collect();
    format!("[{}]", parts.join(", "))
}

pub fn open(path: &Path) -> Result<Set> {
    let at = quoted(path);
    let folder = std::path::absolute(path).ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default();
    let mut warnings = Vec::new();
    let mut members = Vec::new();
    let mut missing = Vec::new();
    for name in read_set(path)? {
        match text::find(&folder, &name) {
            Found::File(p) => members.push(Some(member(&p)?)),
            Found::None => {
                members.push(None);
                missing.push(name);
            }
            Found::Several(m) => {
                warnings.push(("composite", text::several_message(&folder, &name, &m)));
                members.push(None);
                missing.push(name);
            }
        }
    }
    if members.iter().all(Option::is_none) {
        return Err(corrupt(format!("{at}: none of its NDPI files is there ({})", list_repr(&missing))));
    }
    if !missing.is_empty() {
        warnings.push(("missing", format!("{at}: {} of its {} NDPI files are missing ({}): their channels read as zeros",
                                          missing.len(), members.len(), list_repr(&missing))));
    }
    Ok(Set { members, warnings })
}
