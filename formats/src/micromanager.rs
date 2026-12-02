//! Micro-Manager image-per-file acquisitions (1.4 and 2.0) in Rust (Workplan RP6; the
//! Python backend `micromanager` is the reference and its docstring the rules): each
//! stage position's `metadata.txt` (JSON: the Summary, then one entry per plane), which
//! position folders belong to the acquisition, each position's planes (`FrameKey-t-c-z`
//! of 1.4 with its file name, else the rule's name; `Coords-<file>` of 2.0), the sizes,
//! and the fields kept (`plates::keep_fields`). The plane TIFFs are read by the TIFF
//! route; the metadata picks (Summary against the planes' entries and the TIFFs' own
//! tags) are made by the Python backend from what this model returns.
//!
//! JSON as Python's `json` reads it, but for NaN / Infinity, which serde_json does not
//! know: they are read as null (for every value the reader uses, the same result).

#![allow(clippy::type_complexity)]

use std::path::{Path, PathBuf};

pub use serde_json;
use serde_json::{Map, Value};

pub mod model;

use crate::error::{Error, ErrorKind, Result};
use crate::plates::{keep_fields, Member};
use crate::text::{self, float_repr, quoted, repr, Found};
use crate::tiff::meta::py_int;

pub const METADATA: &str = "metadata.txt";
pub const DISPLAY: &str = "display_and_comments.txt";
/// Summary keys compared when the files carry no acquisition UUID.
pub const SAME: [&str; 10] = ["Prefix", "ChNames", "Frames", "Channels", "Slices", "Positions", "ComputerName",
                              "UserName", "MicroManagerVersion", "Directory"];

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

/// `_text`: a file's start (all of it: `size` None), UTF-8 with replacement, BOM off.
fn read_text(path: &Path, size: Option<u64>) -> std::io::Result<String> {
    use std::io::Read;
    let f = std::fs::File::open(path)?;
    let mut raw = Vec::new();
    match size {
        Some(n) => f.take(n).read_to_end(&mut raw)?,
        None => (&f).read_to_end(&mut raw)?,
    };
    let text = String::from_utf8_lossy(&raw).into_owned();
    Ok(text.trim_start_matches('\u{feff}').to_string())
}

/// NaN, Infinity and -Infinity outside strings made `null` (serde_json does not read them).
fn without_non_finite(text: &str) -> std::borrow::Cow<'_, str> {
    if !(text.contains("NaN") || text.contains("Infinity")) {
        return std::borrow::Cow::Borrowed(text);
    }
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let (mut k, mut start, mut in_str) = (0usize, 0usize, false);
    while k < b.len() {
        let c = b[k];
        if in_str {
            if c == b'\\' {
                k += 2;
                continue;
            }
            if c == b'"' {
                in_str = false;
            }
            k += 1;
            continue;
        }
        if c == b'"' {
            in_str = true;
            k += 1;
            continue;
        }
        let word = if b[k..].starts_with(b"-Infinity") {
            9
        } else if b[k..].starts_with(b"Infinity") {
            8
        } else if b[k..].starts_with(b"NaN") {
            3
        } else {
            0
        };
        if word > 0 {
            out.push_str(&text[start..k]);
            out.push_str("null");
            k += word;
            start = k;
            continue;
        }
        k += 1;
    }
    out.push_str(&text[start..]);
    std::borrow::Cow::Owned(out)
}

/// `_SUMMARY`: `\s*\{\s*"Summary"\s*:\s*` at the start: where the Summary's value starts.
fn summary_start(text: &str) -> Option<usize> {
    let ws = |s: &str| s.len() - s.trim_start().len();
    let mut k = ws(text);
    if !text[k..].starts_with('{') {
        return None;
    }
    k += 1;
    k += ws(&text[k..]);
    if !text[k..].starts_with("\"Summary\"") {
        return None;
    }
    k += 9;
    k += ws(&text[k..]);
    if !text[k..].starts_with(':') {
        return None;
    }
    k += 1;
    Some(k + ws(&text[k..]))
}

/// The keys of a plane's entry the model and the metadata read (FrameKey's file and
/// channel, Coords' indices, the metadata's values); an entry's other keys -- hundreds of
/// device properties per plane -- are skipped, not built.
pub const ENTRY_KEYS: [&str; 15] = ["FileName", "Channel", "time", "FrameIndex", "Frame", "channel", "ChannelIndex",
                                    "z", "SliceIndex", "Slice", "ElapsedTime-ms", "PixelSizeUm", "XPositionUm",
                                    "YPositionUm", "ZPositionUm"];

mod visit {
    //! metadata.txt read with visitors: the Summary whole, the plane entries pruned to
    //! `ENTRY_KEYS`, everything else skipped.
    use super::ENTRY_KEYS;
    use serde_core::de::{Deserialize, Deserializer, Error, IgnoredAny, MapAccess, SeqAccess, Visitor};
    use serde_json::{Map, Value};
    use std::fmt;

    /// An entry: an object pruned to ENTRY_KEYS; anything else null (the reader takes it as {}).
    pub struct Pruned(pub Value);

    struct PrunedVisitor;

    impl<'de> Visitor<'de> for PrunedVisitor {
        type Value = Pruned;
        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("a JSON value")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Pruned, A::Error> {
            let mut out = Map::new();
            while let Some(k) = m.next_key::<String>()? {
                if ENTRY_KEYS.contains(&k.as_str()) {
                    let v: Value = m.next_value()?;
                    out.insert(k, v);
                } else {
                    m.next_value::<IgnoredAny>()?;
                }
            }
            Ok(Pruned(Value::Object(out)))
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> Result<Pruned, A::Error> {
            while s.next_element::<IgnoredAny>()?.is_some() {}
            Ok(Pruned(Value::Null))
        }
        fn visit_bool<E: Error>(self, _: bool) -> Result<Pruned, E> { Ok(Pruned(Value::Null)) }
        fn visit_i64<E: Error>(self, _: i64) -> Result<Pruned, E> { Ok(Pruned(Value::Null)) }
        fn visit_u64<E: Error>(self, _: u64) -> Result<Pruned, E> { Ok(Pruned(Value::Null)) }
        fn visit_f64<E: Error>(self, _: f64) -> Result<Pruned, E> { Ok(Pruned(Value::Null)) }
        fn visit_str<E: Error>(self, _: &str) -> Result<Pruned, E> { Ok(Pruned(Value::Null)) }
        fn visit_unit<E: Error>(self) -> Result<Pruned, E> { Ok(Pruned(Value::Null)) }
    }

    impl<'de> Deserialize<'de> for Pruned {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            d.deserialize_any(PrunedVisitor)
        }
    }

    /// The file: its object (None: the file holds no object).
    pub struct Top(pub Option<Map<String, Value>>);

    struct TopVisitor;

    impl<'de> Visitor<'de> for TopVisitor {
        type Value = Top;
        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("a JSON value")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Top, A::Error> {
            let mut out = Map::new();
            while let Some(k) = m.next_key::<String>()? {
                if k == "Summary" {
                    let v: Value = m.next_value()?;
                    out.insert(k, v);
                } else if k.starts_with("FrameKey-") || k.starts_with("Coords-") || k.starts_with("Metadata-") {
                    let v: Pruned = m.next_value()?;
                    out.insert(k, v.0);
                } else {
                    m.next_value::<IgnoredAny>()?;
                }
            }
            Ok(Top(Some(out)))
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> Result<Top, A::Error> {
            while s.next_element::<IgnoredAny>()?.is_some() {}
            Ok(Top(None))
        }
        fn visit_bool<E: Error>(self, _: bool) -> Result<Top, E> { Ok(Top(None)) }
        fn visit_i64<E: Error>(self, _: i64) -> Result<Top, E> { Ok(Top(None)) }
        fn visit_u64<E: Error>(self, _: u64) -> Result<Top, E> { Ok(Top(None)) }
        fn visit_f64<E: Error>(self, _: f64) -> Result<Top, E> { Ok(Top(None)) }
        fn visit_str<E: Error>(self, _: &str) -> Result<Top, E> { Ok(Top(None)) }
        fn visit_unit<E: Error>(self) -> Result<Top, E> { Ok(Top(None)) }
    }

    impl<'de> Deserialize<'de> for Top {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            d.deserialize_any(TopVisitor)
        }
    }
}

/// `read_metadata`: `metadata.txt` (an object with a Summary object): the Summary and
/// the plane entries (FrameKey-, Coords-, Metadata-), each pruned to `ENTRY_KEYS`.
pub fn read_metadata(path: &Path) -> Result<Map<String, Value>> {
    let at = quoted(path);
    let text = read_text(path, None).map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", path.display())))?;
    let top: visit::Top = serde_json::from_str(&without_non_finite(&text)).map_err(|e| corrupt(format!(
        "{at} is not complete JSON ({e}): an acquisition that did not finish writing it? backend='tiff' reads a plane file alone")))?;
    match top.0 {
        Some(m) if m.get("Summary").is_some_and(Value::is_object) => Ok(m),
        _ => Err(corrupt(format!("{at}: no Micro-Manager \"Summary\""))),
    }
}

/// `read_summary`: the Summary from the file's start only (the planes after it may run
/// to megabytes); None when the file is no Micro-Manager metadata file.
pub fn read_summary(path: &Path) -> Option<Map<String, Value>> {
    let mut size: u64 = 1 << 16;
    loop {
        let text = read_text(path, Some(size)).ok()?;
        let start = summary_start(&text)?;
        let rest = without_non_finite(&text[start..]);
        let mut it = serde_json::Deserializer::from_str(&rest).into_iter::<Value>();
        match it.next() {
            Some(Ok(Value::Object(m))) => return Some(m),
            Some(Ok(_)) => return None,
            _ => {
                if (text.len() as u64) < size / 2 || size > 1 << 26 {
                    return None;
                }
                size *= 4;
            }
        }
    }
}

/// Python's `==` of two JSON values (numbers and booleans by value: 1 == 1.0 == True).
fn py_eq(a: Option<&Value>, b: Option<&Value>) -> bool {
    fn num(v: &Value) -> Option<f64> {
        match v {
            Value::Number(n) => n.as_f64(),
            Value::Bool(b) => Some(*b as u8 as f64),
            _ => None,
        }
    }
    match (a, b) {
        (None, None) => true,
        (None, Some(Value::Null)) | (Some(Value::Null), None) => true,
        (Some(x), Some(y)) => match (x, y) {
            (Value::Array(p), Value::Array(q)) => p.len() == q.len() && p.iter().zip(q).all(|(u, v)| py_eq(Some(u), Some(v))),
            (Value::Object(p), Value::Object(q)) => p.len() == q.len() && p.iter().all(|(k, v)| q.contains_key(k) && py_eq(Some(v), q.get(k))),
            _ => match (num(x), num(y)) {
                (Some(u), Some(v)) => u == v,
                _ => x == y,
            },
        },
        _ => false,
    }
}

/// `_same`: whether two Summaries are one acquisition's (its UUID when both have one).
pub fn same(a: &Map<String, Value>, b: &Map<String, Value>) -> bool {
    let truthy = |v: Option<&Value>| truthy(v);
    if truthy(a.get("UUID")) && truthy(b.get("UUID")) {
        return py_eq(a.get("UUID"), b.get("UUID"));
    }
    SAME.iter().all(|k| py_eq(a.get(*k), b.get(*k)))
}

/// Python's truth of a JSON value.
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// A JSON integer as Python's `isinstance(v, int)` sees it (booleans are not counted).
fn int(v: Option<&Value>) -> Option<i64> {
    match v {
        Some(Value::Number(n)) if n.is_i64() || n.is_u64() => n.as_i64(),
        _ => None,
    }
}

/// `_count`: a positive integer, else 0.
pub fn count(summary: &Map<String, Value>, key: &str) -> usize {
    int(summary.get(key)).filter(|n| *n > 0).map_or(0, |n| n as usize)
}

/// Python's `str` of a JSON value.
pub fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => py_repr(other),
    }
}

/// Python's `repr` of a JSON value as `json.loads` gives it.
pub fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".to_string(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        Value::Number(n) => {
            if n.is_f64() { float_repr(n.as_f64().unwrap()) } else { n.to_string() }
        }
        Value::String(s) => repr(s),
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", repr(k), py_repr(v))).collect::<Vec<_>>().join(", ")),
    }
}

/// `_labels`: the stage positions' folder names, in the Summary's order.
pub fn labels(summary: &Map<String, Value>) -> Vec<String> {
    let n = count(summary, "Positions").max(1);
    for key in ["InitialPositionList", "StagePositions"] {
        if let Some(Value::Array(listed)) = summary.get(key) {
            if listed.len() == n {
                let labels: Vec<Option<String>> = listed.iter().map(|p| match p {
                    Value::Object(o) => {
                        let label = o.get("Label").filter(|v| truthy(Some(v))).or_else(|| o.get("label"));
                        match label {
                            Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
                            _ => None,
                        }
                    }
                    _ => None,
                }).collect();
                if labels.iter().all(Option::is_some) {
                    return labels.into_iter().map(Option::unwrap).collect();
                }
            }
        }
    }
    (0..n).map(|k| format!("Pos{k}")).collect()
}

fn find(folder: &Path, name: &str, warnings: &mut Vec<(&'static str, String)>) -> Option<PathBuf> {
    match text::find(folder, name) {
        Found::File(p) => Some(p),
        Found::None => None,
        Found::Several(m) => {
            warnings.push(("composite", text::several_message(folder, name, &m)));
            None
        }
    }
}

/// `positions`: [(label, its metadata.txt or None)] of the acquisition `path` (with
/// `summary`) belongs to, in the Summary's order.
pub fn positions(path: &Path, summary: &Map<String, Value>, warnings: &mut Vec<(&'static str, String)>) -> Vec<(String, Option<PathBuf>)> {
    let labels = labels(summary);
    let folder = std::path::absolute(path).ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default();
    let name = folder.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    let own = labels.iter().position(|l| l.to_lowercase() == name).unwrap_or_else(|| {
        int(summary.get("PositionIndex")).filter(|k| *k >= 0 && (*k as usize) < labels.len()).map_or(0, |k| k as usize)
    });
    let parent = folder.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut out = Vec::new();
    for (k, label) in labels.iter().enumerate() {
        if k == own {
            out.push((label.clone(), Some(path.to_path_buf())));
            continue;
        }
        let found = find(&parent, label, warnings);
        let mut md = found.filter(|f| f.is_dir()).and_then(|f| find(&f, METADATA, warnings));
        if let Some(m) = &md {
            let ok = read_summary(m).is_some_and(|other| same(summary, &other));
            if !ok {
                warnings.push(("composite", format!("{} is not a file of the acquisition {} belongs to (position {}): not used",
                                                    quoted(m), quoted(path), repr(label))));
                md = None;
            }
        }
        out.push((label.clone(), md));
    }
    out
}

/// `_plane_path`: the path of plane file `name` of the position in `folder`.
/// `there`: the folders listed once (`plates::Files`; a position lists thousands).
fn plane_path(folder: &Path, name: &str, there: &mut crate::plates::Files) -> PathBuf {
    if !name.contains('/') && !name.contains('\\') {
        return folder.join(name);
    }
    let mut path = folder.parent().map(Path::to_path_buf).unwrap_or_default();
    for part in name.split(['/', '\\']) {
        path.push(part);
    }
    if !there.is_file(&path) {
        let bare = folder.join(path.file_name().unwrap_or_default());
        if there.is_file(&bare) {
            return bare;
        }
    }
    path
}

/// `plane_key`: (t, c, z) of a plane file called `name` by the naming rule (1.4: the
/// channel by its name in ChNames).
pub fn plane_key(name: &str, summary: &Map<String, Value>) -> Option<(i64, i64, i64)> {
    if let Some(k) = name_20(name) {
        return Some(k);
    }
    let (t, channel, z) = name_14(name)?;
    let names = match summary.get("ChNames") {
        Some(Value::Array(a)) => a.as_slice(),
        _ => &[],
    };
    let c = names.iter().position(|n| n.as_str() == Some(channel.as_str()))?;
    Some((t, c as i64, z))
}

fn strip_tif(name: &str) -> Option<&str> {
    let lower = name.to_lowercase();
    for ext in [".tiff", ".tif"] {
        if lower.ends_with(ext) && name.is_char_boundary(name.len() - ext.len()) {
            return Some(&name[..name.len() - ext.len()]);
        }
    }
    None
}

fn digits(s: &str) -> Option<i64> {
    (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())).then(|| s.parse().ok()).flatten()
}

/// `NAME_20`: img_channel<c>_position<p>_time<t>_z<z>.tif (any case) -> (t, c, z).
fn name_20(name: &str) -> Option<(i64, i64, i64)> {
    let stem = strip_tif(name)?;
    let lower = stem.to_lowercase();
    let rest = lower.strip_prefix("img_channel")?;
    let (c, rest) = rest.split_once("_position")?;
    let (_p, rest) = rest.split_once("_time")?;
    let (t, z) = rest.split_once("_z")?;
    Some((digits(t)?, digits(c)?, digits(z)?))
}

/// `NAME_14`: img_<t>_<channel>_<z>.tif (any case) -> (t, channel, z).
fn name_14(name: &str) -> Option<(i64, String, i64)> {
    let stem = strip_tif(name)?;
    if !stem.get(..4).is_some_and(|p| p.eq_ignore_ascii_case("img_")) {
        return None;
    }
    let rest = &stem[4..];
    let (t, rest) = rest.split_once('_')?;
    let (channel, z) = rest.rsplit_once('_')?;
    if channel.is_empty() {
        return None;
    }
    Some((digits(t)?, channel.to_string(), digits(z)?))
}

/// A position's planes: (t, c, z) -> the file (None: none named), and each plane's
/// entry (its metadata) in metadata.txt.
pub type Planes = (Vec<((i64, i64, i64), Option<PathBuf>)>, Vec<((i64, i64, i64), Map<String, Value>)>);

/// Planes in the order first listed, a plane listed again replacing its value (a
/// Python dict), found by hash: a position lists thousands.
struct Indexed<V> {
    list: Vec<((i64, i64, i64), V)>,
    at: std::collections::HashMap<(i64, i64, i64), usize>,
}

impl<V> Indexed<V> {
    fn new() -> Self {
        Indexed { list: Vec::new(), at: std::collections::HashMap::new() }
    }

    fn set(&mut self, key: (i64, i64, i64), v: V) {
        match self.at.get(&key) {
            Some(&k) => self.list[k].1 = v,
            None => {
                self.at.insert(key, self.list.len());
                self.list.push((key, v));
            }
        }
    }
}

/// `_coords`: (t, c, z) of a Coords- entry (Err: one is not a number).
fn coords(value: &Map<String, Value>) -> std::result::Result<(i64, i64, i64), ()> {
    let mut out = [0i64; 3];
    for (slot, keys) in [&["time", "FrameIndex", "Frame"][..], &["channel", "ChannelIndex"], &["z", "SliceIndex", "Slice"]].iter().enumerate() {
        let found = keys.iter().find_map(|k| value.get(*k));
        out[slot] = match found {
            None => 0,
            Some(Value::Number(n)) => match n.as_i64() {
                Some(i) => i,
                None => {
                    let f = n.as_f64().ok_or(())?;
                    if !f.is_finite() {
                        return Err(());
                    }
                    f.trunc() as i64
                }
            },
            Some(_) => return Err(()),
        };
    }
    Ok((out[0], out[1], out[2]))
}

/// `_planes`: the planes a position's metadata.txt lists (`data`, taken: the entries
/// are moved out, not copied); without any entry, the folder's files named by the rule.
pub fn planes(data: Map<String, Value>, folder: &Path, summary: &Map<String, Value>, path: &Path) -> Result<Planes> {
    let at = quoted(path);
    let (mut files, mut meta) = (Indexed::new(), Indexed::new());
    let mut there = crate::plates::Files::default();
    let names = match summary.get("ChNames") {
        Some(Value::Array(a)) => a.clone(),
        _ => Vec::new(),
    };
    // the 2.0.0 release's Metadata-<file> entries, looked up by the Coords entries
    let mut extras: std::collections::HashMap<String, Value> = std::collections::HashMap::new();
    let mut entries = Vec::new();
    for (key, value) in data {
        if key.starts_with("Metadata-") {
            extras.insert(key, value);
        } else if key.starts_with("FrameKey-") || key.starts_with("Coords-") {
            entries.push((key, value));
        }
    }
    for (key, value) in entries {
        if let Some(rest) = key.strip_prefix("FrameKey-") {
            let parts: Vec<Option<i64>> = rest.split('-').map(py_int).collect();
            let [Some(t), Some(c), Some(z)] = parts.as_slice() else {
                return Err(corrupt(format!("{at}: entry {} is not FrameKey-<t>-<c>-<z>", repr(&key))));
            };
            let (t, c, z) = (*t, *c, *z);
            let value = match value {
                Value::Object(m) => m,
                _ => Map::new(),
            };
            let name = match value.get("FileName") {
                Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
                _ => {
                    let channel = value.get("Channel").filter(|v| truthy(Some(v))).cloned()
                        .or_else(|| (c >= 0).then(|| names.get(c as usize).cloned()).flatten());
                    channel.filter(|v| truthy(Some(v))).map(|ch| format!("img_{t:09}_{}_{z:03}.tif", py_str(&ch)))
                }
            };
            files.set((t, c, z), name.map(|n| plane_path(folder, &n, &mut there)));
            meta.set((t, c, z), value);
        } else if let Some(name) = key.strip_prefix("Coords-") {
            let value = match value {
                Value::Object(m) => m,
                _ => Map::new(),
            };
            let key3 = coords(&value).map_err(|_| corrupt(format!("{at}: entry {} has no time / channel / z", repr(&key))))?;
            files.set(key3, Some(plane_path(folder, name, &mut there)));
            let extra = match extras.remove(&format!("Metadata-{name}")) {
                Some(Value::Object(m)) => m,
                _ => Map::new(),
            };
            meta.set(key3, extra);
        }
    }
    if files.list.is_empty() {
        if let Ok(rd) = std::fs::read_dir(folder) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if let Some(k) = plane_key(&name, summary) {
                    files.set(k, Some(folder.join(&name)));
                }
            }
        }
    }
    Ok((files.list, meta.list))
}

/// An acquisition, up to its kept fields.
#[derive(Debug, Clone)]
pub struct Acquisition {
    pub summary: Map<String, Value>,
    /// (label, its metadata.txt or None), in the Summary's order
    pub positions: Vec<(String, Option<PathBuf>)>,
    pub sizes: [usize; 3],
    /// per position kept: its number, {(t, c, z): plane file}
    pub kept: Vec<(usize, Vec<((usize, usize, usize), Member)>)>,
    /// per position (all with a folder): its planes' entries
    pub meta: Vec<(usize, Vec<((i64, i64, i64), Map<String, Value>)>)>,
    pub warnings: Vec<(&'static str, String)>,
}

pub fn open(path: &Path) -> Result<Acquisition> {
    let at = quoted(path);
    let data = read_metadata(path)?;
    let summary = data["Summary"].as_object().unwrap().clone();
    let mut warnings = Vec::new();
    let listed = positions(path, &summary, &mut warnings);
    let absent: Vec<&str> = listed.iter().filter(|(_, p)| p.is_none()).map(|(l, _)| l.as_str()).collect();
    if !absent.is_empty() {
        let shown: Vec<&str> = absent.iter().take(10).copied().collect();
        warnings.push(("missing", format!("{at}: {} of the {} stage positions its Summary lists have no folder ({}{}): left out",
                                          absent.len(), listed.len(), shown.join(", "), if absent.len() > 10 { ", ..." } else { "" })));
    }
    let mut fields: Vec<(usize, Vec<((i64, i64, i64), Option<PathBuf>)>)> = Vec::new();
    let mut metas = Vec::new();
    let mut data = Some(data);
    for (k, (_label, md)) in listed.iter().enumerate() {
        let Some(md) = md else { continue };
        let own = match (md == path).then(|| data.take()).flatten() {
            Some(d) => d,
            None => {
                let own_data = read_metadata(md).map_err(|e| e.before(&warnings))?;
                let other = own_data["Summary"].as_object().unwrap();
                if ["Frames", "Channels", "Slices"].iter().any(|key| !py_eq(other.get(*key), summary.get(*key))) {
                    warnings.push(("composite", format!("{}: its Summary's sizes differ from {at}'s: using {at}'s", quoted(md))));
                }
                own_data
            }
        };
        let folder = md.parent().map(Path::to_path_buf).unwrap_or_default();
        let (files, meta) = planes(own, &folder, &summary, md).map_err(|e| e.before(&warnings))?;
        fields.push((k, files));
        metas.push((k, meta));
    }
    let mut sizes = [count(&summary, "Frames").max(1), count(&summary, "Channels").max(1), count(&summary, "Slices").max(1)];
    for (_, planes) in &fields {
        for ((t, c, z), _) in planes {
            for (n, i) in sizes.iter_mut().zip([*t, *c, *z]) {
                if i >= 0 {
                    *n = (*n).max(i as usize + 1);
                }
            }
        }
    }
    let [nt, nc, nz] = sizes;
    let mut wanted = Vec::new();
    for t in 0..nt {
        for c in 0..nc {
            for z in 0..nz {
                wanted.push((t as i64, c as i64, z as i64));
            }
        }
    }
    let listed_members: Vec<(usize, Vec<((i64, i64, i64), Option<Member>)>)> = fields.into_iter()
        .map(|(k, planes)| (k, planes.into_iter().map(|(key, p)| (key, p.map(|path| Member { path, page: Some(0) }))).collect()))
        .collect();
    let (kept, missing) = keep_fields(&listed_members, &wanted, &at, |k: &usize| k.to_string()).map_err(|e| e.before(&warnings))?;
    if let Some(m) = missing {
        warnings.push(("missing", m));
    }
    let kept = kept.into_iter()
        .map(|(k, planes)| (k, planes.into_iter().map(|((t, c, z), m)| ((t as usize, c as usize, z as usize), m)).collect()))
        .collect();
    Ok(Acquisition { summary, positions: listed, sizes, kept, meta: metas, warnings })
}

// -- the owner rule (docs/COMPOSITE.md) --------------------------------------------

/// `sniff`: a `metadata.txt` starting with a Micro-Manager Summary.
pub fn sniff(head: &[u8], path: &Path) -> bool {
    let n = head.iter().take_while(|b| matches!(b, 0xef | 0xbb | 0xbf)).count();
    let text: String = head[n..].iter().map(|&b| b as char).collect();
    crate::parts::basename(path).to_lowercase() == METADATA && summary_start(&text).is_some()
}

pub(crate) fn is_plane_name(name: &str) -> bool {
    name_20(name).is_some() || name_14(name).is_some()
}

type MainKey = (PathBuf, u64, Option<std::time::SystemTime>);

/// `_main`'s answers by (metadata.txt, its size and time): every plane of a position asks
/// for the same one.
static MAINS: std::sync::Mutex<Vec<(MainKey, Option<PathBuf>)>> = std::sync::Mutex::new(Vec::new());
const MAINS_KEPT: usize = 256;

/// `_find_main`: the first position's metadata.txt that is there (warnings not given:
/// said again on opening), or None when `md` is no Micro-Manager metadata file.
fn find_main(md: &Path) -> Option<PathBuf> {
    let summary = read_summary(md)?;
    if count(&summary, "Positions") <= 1 {
        return Some(md.to_path_buf());
    }
    let mut ignored = Vec::new();
    positions(md, &summary, &mut ignored).into_iter().find_map(|(_, p)| p)
}

/// `_main`: the main file of the acquisition position file `md` belongs to, cached on the
/// file's size and time.
pub fn main_of(md: &Path) -> Option<PathBuf> {
    let meta = std::fs::metadata(md).ok()?;
    let key: MainKey = (std::path::absolute(md).unwrap_or_else(|_| md.to_path_buf()), meta.len(), meta.modified().ok());
    let cached = MAINS.lock().unwrap().iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone());
    let main = match cached {
        Some(m) => m,
        None => {
            let m = find_main(md);
            let mut mains = MAINS.lock().unwrap();
            if mains.len() >= MAINS_KEPT {
                mains.clear();
            }
            mains.push((key, m.clone()));
            m
        }
    };
    match main {
        Some(m) if !m.is_file() => find_main(md),
        other => other,
    }
}

/// `_folder_main`: the main file of the acquisition `folder` holds (its position folders),
/// or None. Err: the message of the error naming several acquisitions there.
pub fn folder_main(folder: &Path) -> std::result::Result<Option<PathBuf>, String> {
    let mut subs: Vec<PathBuf> = match std::fs::read_dir(folder) {
        Ok(rd) => rd.flatten().filter(|e| e.file_type().is_ok_and(|t| t.is_dir())).map(|e| e.path()).collect(),
        Err(_) => return Ok(None),
    };
    subs.sort();
    let mut mains: Vec<PathBuf> = Vec::new();
    for sub in subs {
        let md = sub.join(METADATA);
        if !(md.is_file() && crate::parts::read_head(&md).is_some_and(|h| sniff(&h, &md))) {
            continue;
        }
        if let Some(main) = main_of(&md) {
            if !mains.iter().any(|m| crate::parts::same_file(&main, m)) {
                mains.push(main);
            }
        }
    }
    if mains.len() > 1 {
        let listed: Vec<String> = mains.iter().map(|m| repr(&m.strip_prefix(folder).unwrap_or(m).to_string_lossy())).collect();
        return Err(format!("{} holds {} Micro-Manager acquisitions ([{}]): open one of their metadata.txt",
                           quoted(folder), mains.len(), listed.join(", ")));
    }
    Ok(mains.into_iter().next())
}

/// `owner`: the parts of an acquisition -- a plane TIFF named by the rule next to a
/// Micro-Manager metadata.txt, another position's metadata.txt, display_and_comments.txt,
/// a position folder or the acquisition folder -> the main metadata.txt. Err: a folder of
/// several acquisitions.
pub fn owner(path: &Path, head: Option<&[u8]>) -> std::result::Result<crate::parts::Owned, String> {
    use crate::parts::{abs_dirname, basename, find, read_head, same_file, Part};
    let mut w = Vec::new();
    let Some(head) = head else {
        if !path.is_dir() {
            return Ok((None, w));
        }
        let md = path.join(METADATA);
        let main = if md.is_file() && read_head(&md).is_some_and(|h| sniff(&h, &md)) { main_of(&md) } else { folder_main(path)? };
        return Ok((main.map(Part::of), w));
    };
    let name = basename(path);
    let lower = name.to_lowercase();
    let folder = abs_dirname(path);
    if lower == METADATA {
        if !sniff(head, path) {
            return Ok((None, w));
        }
        return Ok(match main_of(path) {
            Some(m) if !same_file(&m, path) => (Some(Part::of(m)), w),
            _ => (None, w),
        });
    }
    if lower == DISPLAY {
        return Ok((folder_main(&folder)?.map(Part::of), w));
    }
    let tiff = [b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"].iter().any(|m| head.starts_with(*m));
    if !tiff || !is_plane_name(&name) {
        return Ok((None, w));
    }
    let Some(md) = find(&folder, METADATA, &mut w) else { return Ok((None, w)) };
    if !read_head(&md).is_some_and(|h| sniff(&h, &md)) {
        return Ok((None, w));
    }
    Ok((main_of(&md).map(Part::standalone), w))
}
