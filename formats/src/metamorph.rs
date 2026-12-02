//! MetaMorph `.nd` sets in Rust (Workplan RP6; the Python backend `metamorph` is the
//! reference and its docstring the rules): the `.nd` file's keys, the set they describe
//! (with the refusals), the naming rule of the member files
//! (`<base>[_w<k><WaveName k>][_s<p>][_t<t>].TIF` / `.STK`), and which file of the folder
//! is which stage position, timepoint and wavelength -- with the warning for planes more
//! than one file fits, and the fields kept (`plates::keep_fields`). The member files are
//! read by the TIFF route, and what they record (focus and stage positions, illumination
//! names) is read there.

use std::path::{Path, PathBuf};

pub mod model;

use crate::error::{Error, ErrorKind, Result};
use crate::plates::{keep_fields, Member};
use crate::text::{self, float_repr, quoted, repr};
use crate::tiff::meta::py_int;
use crate::units;

pub const MAGIC: &[u8] = b"\"NDInfoFile\"";
pub const MEMBER_EXTENSIONS: [&str; 2] = [".tif", ".stk"];

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

/// A value as the `.nd` file writes it (`_value`).
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// a key without a value
    None,
    /// a quoted string, or text that is no number
    Str(String),
    Bool(bool),
    Int(i64),
    Float(f64),
}

impl Value {
    /// Python's repr.
    pub fn repr(&self) -> String {
        match self {
            Value::None => "None".to_string(),
            Value::Str(s) => repr(s),
            Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
            Value::Int(n) => n.to_string(),
            Value::Float(f) => float_repr(*f),
        }
    }

    /// Python's str.
    pub fn text(&self) -> String {
        match self {
            Value::Str(s) => s.clone(),
            other => other.repr(),
        }
    }
}

fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn value(raw: &str) -> Value {
    let raw = raw.trim_matches(py_space);
    if raw.chars().count() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        return Value::Str(raw[1..raw.len() - 1].to_string());
    }
    match raw.to_uppercase().as_str() {
        "TRUE" => return Value::Bool(true),
        "FALSE" => return Value::Bool(false),
        _ => {}
    }
    if let Some(n) = py_int(raw) {
        return Value::Int(n);
    }
    if let Some(f) = units::parse_number(raw).filter(|_| !raw.contains('_') && !raw.is_empty()) {
        return Value::Float(f);
    }
    Value::Str(raw.to_string())
}

/// `_KEY_LINE`: `^\s*"(key)"\s*(?:,\s*(value.*?))?\s*$` -> (key, the value's text).
fn key_line(line: &str) -> Option<(&str, Option<&str>)> {
    let l = line.trim_start_matches(py_space);
    let rest = l.strip_prefix('"')?;
    let end = rest.find('"')?;
    let key = &rest[..end];
    let after = rest[end + 1..].trim_start_matches(py_space);
    if after.is_empty() {
        return Some((key, None));
    }
    let v = after.strip_prefix(',')?;
    Some((key, Some(v.trim_matches(py_space))))
}

/// `parse_nd`: the keys in file order (a key given again keeps its place); a line that
/// starts no key continues the value before it.
pub fn parse_nd(text: &str) -> Vec<(String, Value)> {
    let mut out: Vec<(String, Value)> = Vec::new();
    let mut last: Option<usize> = None;
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    for line in text.split('\n') {
        if let Some((key, raw)) = key_line(line) {
            let v = raw.map_or(Value::None, value);
            let k = match out.iter().position(|(n, _)| n == key) {
                Some(k) => {
                    out[k].1 = v;
                    k
                }
                None => {
                    out.push((key.to_string(), v));
                    out.len() - 1
                }
            };
            last = Some(k);
        } else if let Some(k) = last {
            let strip = line.trim_matches(py_space);
            if strip.is_empty() {
                continue;
            }
            let before = &out[k].1;
            let joined = match before {
                Value::None => strip.to_string(),
                Value::Str(s) if s.is_empty() => strip.to_string(),
                b => format!("{}\n{strip}", b.text()),
            };
            out[k].1 = Value::Str(joined);
        }
    }
    out
}

/// What an `.nd` file says about its set (`Layout`).
#[derive(Debug, Clone)]
pub struct Layout {
    pub base: String,
    pub times: usize,
    pub timelapse: bool,
    /// stage names (None: not named); [None] without DoStage
    pub stages: Vec<Option<String>>,
    pub stage_on: bool,
    /// (name or None, has z); [(None, true)] without DoWave
    pub waves: Vec<(Option<String>, bool)>,
    pub wave_on: bool,
    /// None: the file does not say (WaveInFileName absent)
    pub waves_in_name: Option<bool>,
    pub nz: usize,
    pub z_step: Option<f64>,
}

impl Layout {
    pub fn depth(&self, w: usize) -> usize {
        if self.waves[w].1 { self.nz } else { 1 }
    }
}

fn get<'a>(info: &'a [(String, Value)], key: &str) -> Option<&'a Value> {
    info.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn flag(info: &[(String, Value)], key: &str, at: &str) -> Result<bool> {
    match get(info, key) {
        None => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(v) => Err(corrupt(format!("{at}: {key} is {}, not TRUE or FALSE", v.repr()))),
    }
}

fn count(info: &[(String, Value)], key: &str, at: &str) -> Result<usize> {
    match get(info, key) {
        Some(Value::Int(n)) if *n >= 1 => Ok(*n as usize),
        v => Err(corrupt(format!("{at}: {key} is {}, not a count of 1 or more", v.map_or("None".to_string(), Value::repr)))),
    }
}

fn name(v: Option<&Value>) -> Option<String> {
    match v {
        None | Some(Value::None) => None,
        Some(Value::Str(s)) if s.is_empty() => None,
        Some(v) => Some(v.text()),
    }
}

/// `layout`: the set an `.nd` file's keys describe; refuses what is not read yet.
pub fn layout(info: &[(String, Value)], path: &Path) -> Result<Layout> {
    let at = quoted(path);
    let file_name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let base = text::stem(&file_name).to_string();
    let timelapse = flag(info, "DoTimelapse", &at)?;
    let times = if timelapse { count(info, "NTimePoints", &at)? } else { 1 };
    let stage_on = flag(info, "DoStage", &at)?;
    let stages = if stage_on {
        let n = count(info, "NStagePositions", &at)?;
        (1..=n).map(|k| name(get(info, &format!("Stage{k}")))).collect()
    } else {
        vec![None]
    };
    let zseries = flag(info, "DoZSeries", &at)?;
    let nz = if zseries { count(info, "NZSteps", &at)? } else { 1 };
    let z_step = if zseries {
        match get(info, "ZStepSize") {
            Some(Value::Int(n)) if *n != 0 => Some((*n as f64).abs()),
            Some(Value::Float(f)) if *f != 0.0 => Some(f.abs()),
            _ => None,
        }
    } else {
        None
    };
    let wave_on = flag(info, "DoWave", &at)?;
    let waves = if wave_on {
        let n = count(info, "NWavelengths", &at)?;
        let mut waves = Vec::new();
        for k in 1..=n {
            let doz = match get(info, &format!("WaveDoZ{k}")) {
                None => true,
                Some(Value::Bool(b)) => *b,
                Some(v) => return Err(corrupt(format!("{at}: WaveDoZ{k} is {}, not TRUE or FALSE", v.repr()))),
            };
            waves.push((name(get(info, &format!("WaveName{k}"))), doz));
        }
        waves
    } else {
        vec![(None, true)]
    };
    let waves_in_name = match get(info, "WaveInFileName") {
        None | Some(Value::None) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(v) => return Err(corrupt(format!("{at}: WaveInFileName is {}, not TRUE or FALSE", v.repr()))),
    };
    if waves_in_name == Some(false) && waves.len() > 1 {
        return Err(unsupported(format!("{at}: {} wavelengths with WaveInFileName FALSE (several wavelengths in each file) are not read yet; backend='tiff' reads one file alone", waves.len())));
    }
    if info.iter().any(|(k, _)| k.to_lowercase().starts_with("wavepointscollected")) {
        return Err(unsupported(format!("{at}: wavelengths imaged at some timepoints only (WavePointsCollected) are not read yet; backend='tiff' reads one file alone")));
    }
    Ok(Layout { base, times, timelapse, stages, stage_on, waves, wave_on, waves_in_name, nz, z_step })
}

/// `wave_spellings`: a wave name as written, and with each `_` as `-` when they differ.
pub fn wave_spellings(name: Option<&str>) -> Vec<String> {
    let name = name.unwrap_or("");
    let dashed = name.replace('_', "-");
    if dashed == name { vec![name.to_string()] } else { vec![name.to_string(), dashed] }
}

fn wave_parts(lay: &Layout, w: usize) -> Vec<String> {
    if !lay.wave_on || lay.waves_in_name == Some(false) {
        return vec![String::new()];
    }
    let mut parts: Vec<String> = wave_spellings(lay.waves[w].0.as_deref()).iter().map(|n| format!("_w{}{n}", w + 1)).collect();
    if lay.waves_in_name.is_none() && lay.waves.len() == 1 {
        parts.push(String::new());
    }
    parts
}

fn optional(on: bool, letter: char, value: usize, count: usize) -> Vec<String> {
    if !on {
        return vec![String::new()];
    }
    let part = format!("_{letter}{}", value + 1);
    if count > 1 { vec![part] } else { vec![part, String::new()] }
}

/// `candidates`: the names the file of stage `s`, timepoint `t`, wavelength `w` may
/// have, the rule's first (`.TIF`).
pub fn candidates(lay: &Layout, s: usize, t: usize, w: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for a in wave_parts(lay, w) {
        for b in optional(lay.stage_on, 's', s, lay.stages.len()) {
            for c in optional(lay.timelapse, 't', t, lay.times) {
                let stem = format!("{}{a}{b}{c}", lay.base);
                for ext in MEMBER_EXTENSIONS {
                    let name = format!("{stem}{}", ext.to_uppercase());
                    if !seen.contains(&name.to_lowercase()) {
                        seen.push(name.to_lowercase());
                        out.push(name);
                    }
                }
            }
        }
    }
    out
}

/// A plane of a stage position: (t, wavelength, z).
pub type Plane = (usize, usize, usize);

/// A stage position's planes and their files (None: no usable file).
type Listed = Vec<(Plane, Option<Member>)>;

/// A set: its layout, the folder's entries, the fields kept per stage position ({plane:
/// (member, its plane number)}; the member holds `layout.depth(w)` planes) and the
/// warnings (kind, text): "composite", then "missing".
#[derive(Debug, Clone)]
pub struct Set {
    pub layout: Layout,
    pub folder: PathBuf,
    pub entries: Vec<String>,
    pub kept: Vec<(usize, Vec<(Plane, Member)>)>,
    pub wanted: Vec<Plane>,
    pub warnings: Vec<(&'static str, String)>,
}

/// `read_nd`: the `.nd` file's keys (Latin-1: every byte decodes).
pub fn read_nd(path: &Path) -> Result<Vec<(String, Value)>> {
    let raw = std::fs::read(path).map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", path.display())))?;
    Ok(parse_nd(&raw.iter().map(|&b| b as char).collect::<String>()))
}

/// The set of the `.nd` file at `path` (`_NDFile._images` up to the kept fields).
pub fn open(path: &Path) -> Result<Set> {
    let at = quoted(path);
    let layout = layout(&read_nd(path)?, path)?;
    let folder = std::path::absolute(path).ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default();
    let entries: Vec<String> = std::fs::read_dir(&folder)
        .map_err(|e| corrupt(format!("{at}: its folder cannot be listed ({e})")))?
        .flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    let mut by_lower: Vec<(String, Vec<String>)> = Vec::new();
    for e in &entries {
        let l = e.to_lowercase();
        match by_lower.iter_mut().find(|(k, _)| *k == l) {
            Some(slot) => slot.1.push(e.clone()),
            None => by_lower.push((l, vec![e.clone()])),
        }
    }
    let mut wanted = Vec::new();
    for t in 0..layout.times {
        for w in 0..layout.waves.len() {
            for z in 0..layout.depth(w) {
                wanted.push((t, w, z));
            }
        }
    }
    let mut listed: Vec<(usize, Listed)> = Vec::new();
    let mut ambiguous: Vec<Vec<String>> = Vec::new();
    for s in 0..layout.stages.len() {
        let mut field = Vec::new();
        for t in 0..layout.times {
            for w in 0..layout.waves.len() {
                let names = candidates(&layout, s, t, w);
                let hits: Vec<&Vec<String>> = names.iter()
                    .filter_map(|n| by_lower.iter().find(|(k, _)| *k == n.to_lowercase()).map(|(_, v)| v)).collect();
                let n = layout.depth(w);
                if hits.len() == 1 && hits[0].len() == 1 {
                    let file = folder.join(&hits[0][0]);
                    for z in 0..n {
                        field.push(((t, w, z), Some(Member { path: file.clone(), page: Some(z as u64) })));
                    }
                    continue;
                }
                let expected = if hits.is_empty() {
                    Some(Member { path: folder.join(&names[0]), page: Some(0) })
                } else {
                    let mut all: Vec<String> = hits.iter().flat_map(|h| h.iter().cloned()).collect();
                    all.sort();
                    ambiguous.push(all);
                    None
                };
                for z in 0..n {
                    field.push(((t, w, z), expected.clone().map(|m| Member { page: Some(z as u64), ..m })));
                }
            }
        }
        listed.push((s, field));
    }
    let mut warnings = Vec::new();
    if let Some(first) = ambiguous.first() {
        let shown: Vec<String> = first.iter().map(|n| repr(n)).collect();
        warnings.push(("composite", format!("{at}: {} planes have more than one file fitting the naming rule (e.g. [{}]): none of them is used",
                                            ambiguous.len(), shown.join(", "))));
    }
    let (kept, missing) = keep_fields(&listed, &wanted, &at, |s: &usize| s.to_string()).map_err(|e| e.before(&warnings))?;
    if let Some(m) = missing {
        warnings.push(("missing", m));
    }
    Ok(Set { layout, folder, entries, kept, wanted, warnings })
}

// -- the owner rule (docs/COMPOSITE.md) --------------------------------------------

/// A preview, not a member: opens alone.
pub const THUMB: &str = "_thumb";

fn digits_at(s: &[char], k: usize) -> usize {
    s[k..].iter().take_while(|c| c.is_ascii_digit()).count()
}

/// `(?:_s(\d+))?(?:_t(\d+))?` matching all of `r` (any case): (s, t).
fn rest_st(r: &[char]) -> Option<(Option<usize>, Option<usize>)> {
    let num = |s: &[char]| s.iter().collect::<String>().parse::<usize>().ok();
    let tag = |r: &[char], k: usize, l: char| r.len() >= k + 2 && r[k] == '_' && r[k + 1].eq_ignore_ascii_case(&l);
    let mut k = 0;
    let mut s = None;
    if tag(r, 0, 's') {
        let n = digits_at(r, 2);
        if n > 0 {
            s = Some(num(&r[2..2 + n])?);
            k = 2 + n;
        }
    }
    let mut t = None;
    if tag(r, k, 't') {
        let n = digits_at(r, k + 2);
        if n > 0 {
            t = Some(num(&r[k + 2..k + 2 + n])?);
            k += 2 + n;
        }
    }
    (k == r.len()).then_some((s, t))
}

/// `_REST.fullmatch`: `(?:_w(\d+).*?)?(?:_s(\d+))?(?:_t(\d+))?` on all of `rest` (any
/// case), tried in the regex's order (the longest wave number first, then the shortest
/// wave name): (w, s, t), each None when its part is not there.
pub fn rest_match(rest: &str) -> Option<(Option<usize>, Option<usize>, Option<usize>)> {
    let r: Vec<char> = rest.chars().collect();
    if r.len() >= 3 && r[0] == '_' && r[1].eq_ignore_ascii_case(&'w') {
        let n = digits_at(&r, 2);
        for len in (1..=n).rev() {
            let w: usize = r[2..2 + len].iter().collect::<String>().parse().ok()?;
            for k in 2 + len..=r.len() {
                if let Some((s, t)) = rest_st(&r[k..]) {
                    return Some((Some(w), s, t));
                }
            }
        }
    }
    rest_st(&r).map(|(s, t)| (None, s, t))
}

/// `member_key`: (s, t, w), 0-based, of the member file called `name`, or None when the
/// rule does not give that name.
pub fn member_key(lay: &Layout, name: &str) -> Option<(usize, usize, usize)> {
    let stem = text::stem(name);
    let ext = name[stem.len()..].to_lowercase();
    if !MEMBER_EXTENSIONS.contains(&ext.as_str()) || !stem.to_lowercase().starts_with(&lay.base.to_lowercase()) {
        return None;
    }
    let rest: String = stem.chars().skip(lay.base.chars().count()).collect();
    let (w, s, t) = rest_match(&rest)?;
    let (s, t, w) = (s.map_or(0, |v| v.wrapping_sub(1)), t.map_or(0, |v| v.wrapping_sub(1)), w.map_or(0, |v| v.wrapping_sub(1)));
    if s >= lay.stages.len() || t >= lay.times || w >= lay.waves.len() {
        return None;
    }
    let lower = name.to_lowercase();
    candidates(lay, s, t, w).iter().any(|c| c.to_lowercase() == lower).then_some((s, t, w))
}

/// `sniff`: an `.nd` file starts with `"NDInfoFile"` (after a BOM and blanks).
pub fn sniff(head: &[u8]) -> bool {
    let n = head.iter().take_while(|b| matches!(b, 0xef | 0xbb | 0xbf | b' ' | b'\t' | b'\r' | b'\n')).count();
    head[n..].starts_with(MAGIC)
}

/// `_bases`: the `.nd` base names a member called `stem` may have: `stem`, then every
/// prefix ending before an underscore, longest first.
pub(crate) fn bases(stem: &str) -> Vec<String> {
    let cuts: Vec<usize> = stem.match_indices('_').map(|(k, _)| k).filter(|k| *k > 0).collect();
    std::iter::once(stem.to_string()).chain(cuts.iter().rev().map(|k| stem[..*k].to_string())).collect()
}

/// `_claims`: whether the `.nd` file names a member `name` by its rule; one not read yet
/// (or damaged) claims every name of the rule's shape.
fn claims(nd: &Path, name: &str) -> bool {
    if !crate::parts::read_head(nd).is_some_and(|h| sniff(&h)) {
        return false;
    }
    let Ok(info) = read_nd(nd) else { return false };
    match layout(&info, nd) {
        Ok(lay) => member_key(&lay, name).is_some(),
        Err(_) => {
            let base = text::stem(&crate::parts::basename(nd)).to_string();
            let stem = text::stem(name);
            stem.to_lowercase().starts_with(&base.to_lowercase())
                && rest_match(&stem.chars().skip(base.chars().count()).collect::<String>()).is_some()
        }
    }
}

/// `owner`: a TIFF / STK file the naming rule derives from an `.nd` file next to it is a
/// part of that set; `_thumb` previews are not. Two `.nd` files fitting it: a warning,
/// neither is used.
pub fn owner(path: &Path, head: Option<&[u8]>) -> crate::parts::Owned {
    use crate::parts::{abs_dirname, basename, Part};
    let w = Vec::new();
    let tiff = |h: &[u8]| [b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"].iter().any(|m| h.starts_with(*m));
    if !head.is_some_and(tiff) {
        return (None, w);
    }
    let name = basename(path);
    let lower = name.to_lowercase();
    if !MEMBER_EXTENSIONS.iter().any(|e| lower.ends_with(e)) || lower.contains(THUMB) {
        return (None, w);
    }
    let folder = abs_dirname(path);
    let mut found: Vec<PathBuf> = Vec::new();
    for base in bases(text::stem(&name)) {
        let nd = [".nd", ".ND"].iter().map(|e| folder.join(format!("{base}{e}"))).find(|p| p.is_file());
        if let Some(nd) = nd {
            if claims(&nd, &name) {
                found.push(nd);
            }
        }
    }
    match found.len() {
        0 => (None, w),
        1 => (Some(Part::standalone(found.remove(0))), w),
        n => {
            let mut names: Vec<String> = found.iter().map(|p| basename(p)).collect();
            names.sort();
            let listed: Vec<String> = names.iter().map(|n| repr(n)).collect();
            (None, vec![("composite", format!("{} fits the naming rule of {n} .nd files ([{}]): none is used",
                                               quoted(path), listed.join(", ")))])
        }
    }
}
