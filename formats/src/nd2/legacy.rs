//! Legacy ND2 (Nikon NIS-Elements, format versions 1 and 2), as micro-reader's Python
//! backend reads it (backends/_nd2_legacy.py and `legacy_metadata` in _nd2_metadata.py;
//! structure after nd2 by Talley Lambert, BSD-3; Workplan MR56: the whole model in Rust).
//!
//! A JPEG 2000 box file: a box map at the end (signature `LABORATORY IMAGING ND BOX MAP 00`
//! and its offset) lists every box by type; `LUNK` boxes are the frames' JPEG 2000
//! codestreams, one per channel per frame (an RGB channel is a 3-component codestream);
//! XML boxes in Nikon's old dialect describe the image (`VIMD` per frame, `AIM1` / `AIMD`
//! the experiment loops, `TINF` the text description); `jp2h` / `ihdr` gives height,
//! width and bits per component. Images are the XY positions, axes `tczyx` (+ `s`).

use std::fs::File;
use std::path::Path;
use std::sync::Mutex;

use super::meta;
use super::model::PLAN_COLUMNS;
use crate::error::{Error, ErrorKind, Result};
use crate::text::repr;
use crate::value::{py_float, py_int, MV};

pub const JP2_SIGNATURE: &[u8] = b"\x00\x00\x00\x0cjP  \r\n\x87\n";
const MAP_SIGNATURE: &[u8] = b"LABORATORY IMAGING ND BOX MAP 00";
const MAP_ENTRY: usize = 12;
const MAP_STRIDE: usize = 16;

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

pub fn is_legacy(head: &[u8]) -> bool {
    head.len() >= 12 && &head[..12] == JP2_SIGNATURE
}


// ---------------------------------------------------------------- Nikon's old XML

/// The local name of a tag with its leading lower-case / underscore prefix taken off
/// (`_LOWER.sub("", key) or key`).
fn key_of(tag: &str) -> String {
    let rest = tag.trim_start_matches(|c: char| c.is_ascii_lowercase() || c == '_');
    if rest.is_empty() { tag.to_string() } else { rest.to_string() }
}

/// `_elem2dict`.
fn elem2dict(node: roxmltree::Node) -> MV {
    if let Some(value) = node.attribute("value") {
        return match node.attribute("runtype") {
            // bool() of a str: any non-empty text is True
            Some("bool") => MV::Bool(!value.is_empty()),
            Some("lx_uint32" | "lx_uint64" | "lx_int32" | "lx_int64") => {
                py_int(value).map(MV::Int).unwrap_or_else(|| MV::Str(value.to_string()))
            }
            Some("double") => py_float(value).map(MV::Float).unwrap_or_else(|| MV::Str(value.to_string())),
            Some("CLxByteArray") => MV::Bytes(value.as_bytes().to_vec()),
            _ => MV::Str(value.to_string()),
        };
    }
    let mut result: Vec<(String, MV)> = node.attributes()
        .filter(|a| a.name() != "runtype" && a.name() != "version")
        .map(|a| (a.name().to_string(), MV::Str(a.value().to_string()))).collect();
    for element in node.children().filter(|n| n.is_element()) {
        let key = key_of(element.tag_name().name());
        let text = element.text().filter(|t| !t.trim().is_empty());
        let value = match text {
            Some(t) => MV::Str(t.to_string()),
            None => elem2dict(element),
        };
        match result.iter_mut().find(|(k, _)| *k == key) {
            Some((_, MV::List(l))) => l.push(value),
            Some((_, old)) => {
                let first = std::mem::replace(old, MV::None);
                *old = MV::List(vec![first, value]);
            }
            None => result.push((key, value)),
        }
    }
    if let Some(pos) = result.iter().position(|(k, _)| k == "variant") {
        if !matches!(result[pos].1, MV::List(_)) {
            return result.swap_remove(pos).1;
        }
    }
    if result.len() == 1 && result[0].0 == "no_name" && !matches!(result[0].1, MV::List(_)) {
        return result.pop().unwrap().1;
    }
    MV::Dict(result)
}

/// `_parse_xml`: the box's XML after its declaration, as `_elem2dict` gives it.
fn parse_xml(raw: &[u8]) -> Result<MV> {
    let body = match raw.windows(2).position(|w| w == b"?>") {
        Some(k) => &raw[k + 2..],
        None => raw,
    };
    let text = std::str::from_utf8(body).map_err(|e| corrupt(format!("legacy ND2 metadata: {e}")))?;
    let doc = roxmltree::Document::parse(text).map_err(|e| corrupt(format!("legacy ND2 metadata: {e}")))?;
    Ok(elem2dict(doc.root_element()))
}

/// `_described_sizes`: axis sizes named in the text description ('Dimensions: T(5) x
/// XY(3) x λ(2)'), XY as 'P' and λ as 'C'.
fn described_sizes(description: &str) -> Vec<(String, i64)> {
    let s: Vec<char> = description.chars().collect();
    let word: Vec<char> = "Dimensions:".chars().collect();
    let mut group: Option<String> = None;
    'search: for i in 0..s.len() {
        if s.len() < i + word.len() || s[i..i + word.len()] != word[..] {
            continue;
        }
        let after = i + word.len();
        // \s? greedy: with the space first, then without
        let mut starts = Vec::new();
        if after < s.len() && s[after].is_whitespace() {
            starts.push(after + 1);
        }
        starts.push(after);
        for pos in starts {
            let run_end = (pos..s.len()).find(|&k| s[k] == '\r').unwrap_or(s.len());
            if run_end > pos && run_end + 1 < s.len() && s[run_end] == '\r' && s[run_end + 1] == '\n' {
                group = Some(s[pos..run_end].iter().collect());
                break 'search;
            }
            if let Some(e) = (pos + 1..run_end).rev().find(|&e| s[e] == '\n') {
                group = Some(s[pos..e].iter().collect());
                break 'search;
            }
        }
    }
    let Some(dims) = group else { return Vec::new() };
    let d: Vec<char> = dims.replace('λ', "C").replace("XY", "P").chars().collect();
    let w = |c: char| c.is_alphanumeric() || c == '_';
    let mut out: Vec<(String, i64)> = Vec::new();
    let mut k = 0;
    while k < d.len() {
        if !w(d[k]) {
            k += 1;
            continue;
        }
        let start = k;
        while k < d.len() && w(d[k]) {
            k += 1;
        }
        let mut j = k;
        if j < d.len() && d[j] == '\'' {
            j += 1;
        }
        if j < d.len() && d[j] == '(' {
            let n0 = j + 1;
            let mut n1 = n0;
            while n1 < d.len() && d[n1].is_ascii_digit() {
                n1 += 1;
            }
            if n1 > n0 && n1 < d.len() && d[n1] == ')' {
                let key: String = d[start..k].iter().collect();
                let value: i64 = d[n0..n1].iter().collect::<String>().parse().unwrap_or(i64::MAX);
                match out.iter_mut().find(|(kk, _)| *kk == key) {
                    Some(e) => e.1 = value,
                    None => out.push((key, value)),
                }
                k = n1 + 1;
            }
        }
    }
    out
}

/// A Python number's value (int, float, bool).
fn num(v: &MV) -> Option<f64> {
    match v {
        MV::Bool(b) => Some(*b as i64 as f64),
        MV::Int(i) => Some(*i as f64),
        MV::UInt(u) => Some(*u as f64),
        MV::Float(f) => Some(*f),
        _ => None,
    }
}

/// Python's `a == b` for the values loops compare.
fn py_eq(a: Option<&MV>, b: &MV) -> bool {
    match (a, b) {
        (Some(x), y) => match (num(x), num(y)) {
            (Some(p), Some(q)) => p == q,
            _ => x == y,
        },
        (None, MV::None) => true,
        _ => false,
    }
}

/// Python's `int()` of a loop count.
fn py_int_of(v: &MV) -> Option<i64> {
    match v {
        MV::Bool(b) => Some(*b as i64),
        MV::Int(i) => Some(*i),
        MV::UInt(u) => i64::try_from(*u).ok(),
        MV::Float(f) if f.is_finite() => Some(f.trunc() as i64),
        MV::Str(s) => py_int(s),
        MV::Bytes(b) => std::str::from_utf8(b).ok().and_then(py_int),
        _ => None,
    }
}

// ---------------------------------------------------------------- the file

/// One legacy ND2 file (`LegacyNd2Parser`).
pub struct LegacyFile {
    pub path: String,
    /// box type -> offsets, in the map's order of first appearance
    boxes: Vec<(Vec<u8>, Vec<u64>)>,
    pub height: i64,
    pub width: i64,
    pub dtype: &'static str,
    pub itemsize: i64,
    pub channels: i64,
    pub per_channel: i64,
    pub samples: i64,
    /// channels of the images: the channels (RGB), else every component
    pub c: i64,
    /// (axis, count), outermost first, loops of one element left out
    pub loops: Vec<(&'static str, i64)>,
    /// the z step (um) and time interval (ms) the experiment records
    pub steps: Vec<(&'static str, f64)>,
    pub stored_frames: i64,
    pub warnings: Vec<(&'static str, String)>,
    /// LUNK index -> (data offset, length), read when first needed
    lunk: Mutex<std::collections::HashMap<usize, Option<(u64, u64)>>>,
}

impl LegacyFile {
    pub fn open(path: &str) -> Result<Self> {
        let p = repr(path);
        let f = File::open(path)?;
        let len = f.metadata()?.len();
        let r = super::structure::Reader::new(&f, len);
        if len < 12 || !is_legacy(&r.read_at(0, 12)?) {
            return Err(unsupported(format!("{p}: not a legacy ND2 file")));
        }
        // the box map
        if len < 40 {
            return Err(corrupt(format!("{p}: truncated legacy ND2 file")));
        }
        let tail = r.read_at(len - 40, 40)?;
        if &tail[..32] != MAP_SIGNATURE {
            return Err(corrupt(format!("{p}: no legacy ND2 box map (truncated file?)")));
        }
        let map_start = u64::from_le_bytes(tail[32..40].try_into().unwrap());
        if map_start > len || len - map_start + 4 > len {
            return Err(corrupt(format!("{p}: truncated legacy ND2 box map")));
        }
        let at = len - map_start;
        let count = u32::from_be_bytes(r.read_at(at, 4)?.try_into().unwrap()) as usize;
        let data = r.read_at(at + 4, (len - at - 4) as usize)?;
        if count > 0 && data.len() < (count - 1) * MAP_STRIDE + MAP_ENTRY {
            return Err(corrupt(format!("{p}: truncated legacy ND2 box map")));
        }
        let mut boxes: Vec<(Vec<u8>, Vec<u64>)> = Vec::new();
        for i in 0..count {
            let e = &data[i * MAP_STRIDE..i * MAP_STRIDE + MAP_ENTRY];
            let (bx, kind) = (&e[0..4], &e[4..8]);
            let offset = u32::from_le_bytes(e[8..12].try_into().unwrap()) as u64;
            let key = if [&b"jP  "[..], b"ftyp", b"jp2h"].contains(&bx) { bx } else { kind };
            match boxes.iter_mut().find(|(k, _)| k == key) {
                Some((_, v)) => v.push(offset),
                None => boxes.push((key.to_vec(), vec![offset])),
            }
        }
        let mut lf = LegacyFile {
            path: path.to_string(), boxes, height: 0, width: 0, dtype: "<u1", itemsize: 1, channels: 1,
            per_channel: 1, samples: 1, c: 1, loops: Vec::new(), steps: Vec::new(), stored_frames: 0,
            warnings: Vec::new(), lunk: Mutex::new(Default::default()),
        };
        lf.describe(&r)?;
        Ok(lf)
    }

    fn offsets(&self, kind: &[u8]) -> &[u64] {
        self.boxes.iter().find(|(k, _)| k == kind).map(|(_, v)| &v[..]).unwrap_or(&[])
    }

    /// The contents of the `index`-th box of `kind` (without its header); None: no such box.
    fn read_box(&self, r: &super::structure::Reader, kind: &[u8], index: usize) -> Result<Option<Vec<u8>>> {
        let Some(&at) = self.offsets(kind).get(index) else { return Ok(None) };
        let head = r.read_at(at, 8).map_err(|_| corrupt(format!("{}: box {} ends early", repr(&self.path), crate::text::bytes_repr(kind))))?;
        let length = u32::from_be_bytes(head[..4].try_into().unwrap()) as u64;
        if head.len() < 8 || length < 8 {
            return Err(corrupt(format!("{}: box {} ends early", repr(&self.path), crate::text::bytes_repr(kind))));
        }
        r.read_at(at + 8, (length - 8) as usize).map(Some)
            .map_err(|_| corrupt(format!("{}: box {} ends early", repr(&self.path), crate::text::bytes_repr(kind))))
    }

    /// `_xml`: the box's XML as a dict; an empty dict for a box the file lacks.
    fn xml(&self, r: &super::structure::Reader, kind: &[u8], index: usize) -> Result<MV> {
        match self.read_box(r, kind, index)? {
            Some(data) => parse_xml(&data),
            None => Ok(MV::Dict(Vec::new())),
        }
    }

    fn describe(&mut self, r: &super::structure::Reader) -> Result<()> {
        let p = repr(&self.path);
        let Some(&jp2h) = self.offsets(b"jp2h").first() else {
            return Err(corrupt(format!("{p}: no JP2 header box")));
        };
        let head = r.read_at(jp2h + 8 + 4, 4 + 14).map_err(|_| corrupt(format!("{p}: no image header in the JP2 header")))?;
        if &head[..4] != b"ihdr" {
            return Err(corrupt(format!("{p}: no image header in the JP2 header")));
        }
        let h = &head[4..];
        self.height = i32::from_be_bytes(h[0..4].try_into().unwrap()) as i64;
        self.width = i32::from_be_bytes(h[4..8].try_into().unwrap()) as i64;
        let bits = h[10] as i64 + 1;
        if bits > 16 {
            return Err(unsupported(format!("{p}: legacy ND2 with {bits}-bit samples")));
        }
        (self.dtype, self.itemsize) = if bits <= 8 { ("<u1", 1) } else { ("<u2", 2) };
        // channels and components: frame 0's picture planes
        let vimd = self.xml(r, b"VIMD", 0)?;
        let planes = vimd.get("PicturePlanes");
        let counts = planes.and_then(|pl| match pl {
            MV::Dict(_) => Some((py_int_of(pl.get("Count")?)?, py_int_of(pl.get("CompCount")?)?)),
            _ => None,
        });
        let (channels, components) = counts.unwrap_or((1, 1));
        if channels == 0 {
            return Err(corrupt(format!("{p}: legacy ND2 metadata of 0 channels")));
        }
        if components % channels != 0 {
            return Err(unsupported(format!("{p}: {components} components for {channels} channels")));
        }
        self.channels = channels;
        self.per_channel = components / channels;
        self.samples = if self.per_channel == 3 { 3 } else { 1 };
        if self.samples > 1 {
            self.warnings.push(("user", format!(
                "{p}: the file does not state the order of its {} colour samples; they are read as stored \
                 and named R, G, B", self.samples)));
        }
        self.c = if self.samples == 3 { channels } else { components };
        self.loops = self.read_loops(r)?;
        self.stored_frames = self.offsets(b"LUNK").len() as i64 / channels.max(1);
        Ok(())
    }

    /// `_loops`.
    fn read_loops(&mut self, r: &super::structure::Reader) -> Result<Vec<(&'static str, i64)>> {
        let p = repr(&self.path);
        let bad = || corrupt(format!("{p}: its legacy ND2 experiment cannot be read"));
        let aim1 = self.xml(r, b"AIM1", 0)?;
        let mut raw = if truthy(&aim1) { aim1 } else { self.xml(r, b"AIMD", 0)? };
        let MV::Dict(_) = raw else { return Err(bad()) };
        drop_key(&mut raw, "UnknownData");
        loop {
            match &mut raw {
                MV::Dict(d) if d.len() == 1 => {
                    let (_, v) = d.pop().unwrap();
                    raw = v;
                    drop_key(&mut raw, "UnknownData");
                }
                _ => break,
            }
        }
        let mut description = String::new();
        let tinf = self.xml(r, b"TINF", 0)?;
        if let MV::List(items) = tinf.get("TextInfoItem").unwrap_or(&MV::None) {
            for item in items {
                if let (MV::Dict(_), Some(MV::Str(t))) = (item, item.get("Text")) {
                    if t.starts_with("Metadata:") {
                        description = t.clone();
                    }
                }
            }
        }
        let described = described_sizes(&description);
        let dget = |k: &str| described.iter().find(|(a, _)| a == k).map(|(_, v)| *v);
        let mut levels: Vec<MV> = Vec::new();
        match &raw {
            MV::Dict(d) if d.iter().any(|(k, _)| k == "LoopNo00") => {
                levels = d.iter().filter(|(k, _)| k != "Version").map(|(_, v)| v.clone()).collect();
            }
            MV::Dict(_) => {
                let mut level = raw.clone();
                while truthy(&level) {
                    if let MV::Dict(d) = &level {
                        if d.len() == 1 {
                            level = d[0].1.clone();
                            if let MV::List(l) = &level {
                                if !l.is_empty() {
                                    level = l[0].clone();
                                }
                            }
                        }
                    }
                    if !matches!(level, MV::Dict(_)) {
                        break;
                    }
                    levels.push(level.clone());
                    level = level.get("NextLevelEx").cloned().unwrap_or(MV::None);
                }
            }
            _ => {}
        }
        let mut loops = Vec::new();
        let mut steps = Vec::new();
        for level in &levels {
            let MV::Dict(_) = level else { return Err(bad()) };
            let kind = level.get("Type");
            let kind_num = kind.and_then(num);
            if kind.is_none() || matches!(kind, Some(MV::None)) || kind_num == Some(6.0) {
                continue;
            }
            let axis = match kind_num {
                Some(8.0) => "T",
                Some(2.0) => "P",
                Some(4.0) => "Z",
                _ => {
                    let shown = match kind.unwrap() {
                        MV::Str(s) => s.clone(),
                        MV::Float(f) => crate::text::float_repr(*f),
                        other => num(other).map(|v| (v as i64).to_string()).unwrap_or_else(|| format!("{other:?}")),
                    };
                    return Err(unsupported(format!("{p}: legacy ND2 loop type {shown}")));
                }
            };
            static EMPTY: MV = MV::Dict(Vec::new());
            let params = level.get("LoopPars").unwrap_or(&EMPTY);
            let MV::Dict(_) = params else { return Err(bad()) };
            let one = MV::Int(1);
            let count: MV = match axis {
                "T" => {
                    let periods: Vec<&MV> = match params.get("Period") {
                        Some(MV::Dict(d)) => d.iter().map(|(_, v)| v).collect(),
                        _ => Vec::new(),
                    };
                    if periods.iter().any(|q| !matches!(q, MV::Dict(_))) {
                        return Err(bad());
                    }
                    let described_t = dget("T").map(MV::Int);
                    let count = match described_t {
                        Some(c) if periods.iter().any(|q| py_eq(q.get("Count"), &c)) => c,
                        _ => {
                            if let Some(first) = periods.first() {
                                first.get("Count").cloned().ok_or_else(bad)?
                            } else {
                                params.get("Count").cloned().unwrap_or(one.clone())
                            }
                        }
                    };
                    let period = periods.iter().find(|q| py_eq(q.get("Count"), &count)).map(|q| q.get("Period"))
                        .unwrap_or_else(|| if periods.is_empty() { params.get("Period") }
                                           else { periods[0].get("Period") });
                    if let Some(v) = period.and_then(num) {
                        if v > 0.0 {
                            steps.push(("t", v));
                        }
                    }
                    count
                }
                "P" => match dget("P").filter(|v| *v != 0) {
                    Some(v) => MV::Int(v),
                    None => params.get("Count").cloned().unwrap_or(one.clone()),
                },
                _ => {
                    if let Some(v) = params.get("ZStep").and_then(num) {
                        steps.push(("z", v.abs()));
                    }
                    params.get("Count").cloned().unwrap_or(one.clone())
                }
            };
            let n = py_int_of(&count).ok_or_else(bad)?;
            if n > 1 {
                loops.push((axis, n));
            }
        }
        let axes: Vec<&str> = loops.iter().map(|l| l.0).collect();
        let mut seen = axes.clone();
        seen.sort();
        seen.dedup();
        if seen.len() != axes.len() {
            let listed: Vec<String> = axes.iter().map(|a| repr(a)).collect();
            return Err(unsupported(format!("{p}: repeated experiment loops [{}]", listed.join(", "))));
        }
        self.steps = steps;
        Ok(loops)
    }

    pub fn size(&self, axis: &str) -> i64 {
        self.loops.iter().find(|(a, _)| *a == axis).map(|(_, n)| *n).unwrap_or(1)
    }

    pub fn frame_number(&self, t: i64, p: i64, z: i64) -> i64 {
        let mut n = 0;
        for (axis, count) in &self.loops {
            let i = match *axis { "T" => t, "P" => p, _ => z };
            n = n * count + i;
        }
        n
    }

    pub fn shape(&self) -> Vec<i64> {
        let mut s = vec![self.size("T"), self.c, self.size("Z"), self.height, self.width];
        if self.samples > 1 {
            s.push(self.samples);
        }
        s
    }

    /// `legacy_metadata` of position `p` (shape c: the images' channels).
    pub fn metadata(&self, p: i64) -> Result<meta::Metadata> {
        let f = File::open(&self.path)?;
        let len = f.metadata()?.len();
        let r = super::structure::Reader::new(&f, len);
        let mut frame = self.xml(&r, b"VIMD", self.frame_number(0, p, 0) as usize)?;
        if !truthy(&frame) {
            frame = self.xml(&r, b"VIMD", 0)?;
        }
        let bad = |why: &str| corrupt(format!("{}: its metadata cannot be read ({why})", repr(&self.path)));
        if !matches!(frame, MV::Dict(_)) {
            return Err(bad("the frame's metadata is not a dict"));
        }
        let mut sizes: Vec<(&'static str, f64)> = Vec::new();
        if let Some(q) = positive(frame.get("Calibration")) {
            sizes.push(("x", q));
            sizes.push(("y", q));
        }
        let shape_of = |axis: &str| match axis { "z" => self.size("Z"), _ => self.size("T") };
        for axis in ["z", "t"] {
            if let Some((_, v)) = self.steps.iter().find(|(a, _)| *a == axis) {
                if *v != 0.0 && shape_of(axis) > 1 {
                    if let Some(q) = positive(Some(&MV::Float(*v))) {
                        sizes.push((axis, q));
                    }
                }
            }
        }
        static EMPTY: MV = MV::Dict(Vec::new());
        let pp = or_empty(frame.get("PicturePlanes"), &EMPTY);
        let planes = if matches!(pp, MV::Dict(_)) { or_empty(pp.get("Plane"), &EMPTY) } else { return Err(bad("picture planes")) };
        let MV::Dict(planes) = planes else { return Err(bad("picture planes")) };
        let mut keys: Vec<&(String, MV)> = planes.iter().collect();
        keys.sort_by_key(|(k, _)| if !k.is_empty() && k.chars().all(|c| c.is_ascii_digit()) { k.parse::<u64>().unwrap_or(0) } else { 0 });
        let mut channels = Vec::new();
        for (_, plane) in keys {
            if !matches!(plane, MV::Dict(_)) {
                return Err(bad("a picture plane"));
            }
            let fp = or_empty(plane.get("FilterPath"), &EMPTY);
            let filters = if let MV::Dict(_) = fp { or_empty(fp.get("Filter"), &EMPTY) } else { return Err(bad("a filter path")) };
            let filt: &MV = match filters {
                MV::Dict(d) if d.iter().any(|(k, _)| k == "Name") => filters,
                MV::Dict(d) => d.first().map(|(_, v)| v).unwrap_or(&EMPTY),
                _ => &EMPTY,
            };
            let filt = if matches!(filt, MV::Dict(_)) { filt } else { &EMPTY };
            let probe = or_empty(plane.get("FluorescentProbe"), &EMPTY);
            let peak = |owner: &MV, key: &str| -> Result<f64> {
                if !matches!(owner, MV::Dict(_)) {
                    return Err(bad("a spectrum"));
                }
                legacy_peak(owner.get(key)).map_err(|w| bad(&w))
            };
            let mut em = peak(probe, "EmissionSpectrum")?;
            if em == 0.0 {
                em = peak(filt, "EmissionSpectrum")?;
            }
            let mut ex = peak(probe, "ExcitationSpectrum")?;
            if ex == 0.0 {
                ex = peak(filt, "ExcitationSpectrum")?;
            }
            let name = plane.get("OpticalConfigName").filter(|v| truthy(v)).cloned();
            channels.push(meta::Channel {
                name, color: meta::abgr_of(plane.get("Color")),
                emission: positive(Some(&MV::Float(em))), excitation: positive(Some(&MV::Float(ex))),
            });
        }
        let n_c = self.c.max(1) as usize;
        if channels.len() != n_c {
            channels.clear();
        }
        channels.resize(n_c, meta::Channel { name: None, color: None, emission: None, excitation: None });
        Ok(meta::Metadata { sizes, channels, position: None, periods_warnings: 0 })
    }

    /// (data offset, length) of LUNK box `index` (its header read once).
    fn lunk(&self, index: usize, r: &super::structure::Reader) -> Option<(u64, u64)> {
        let mut cache = self.lunk.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = cache.get(&index) {
            return *v;
        }
        let at = *self.offsets(b"LUNK").get(index)?;
        let v = r.read_at(at, 8).ok().and_then(|h| {
            let length = u32::from_be_bytes(h[..4].try_into().ok()?) as u64;
            (length >= 8).then_some((at + 8, length - 8))
        });
        cache.insert(index, v);
        v
    }

    /// The read plan of position `p`'s block (as `Nd2Files::plan`): one row per frame and
    /// channel (a codestream, or one component of it), frames never acquired left out.
    pub fn plan(&self, p: i64, ranges: &[(i64, i64)], strides: &[i64]) -> Result<Vec<[i64; PLAN_COLUMNS]>> {
        let rgb = self.samples > 1;
        let n = if rgb { 6 } else { 5 };
        if ranges.len() != n || strides.len() != n {
            return Err(corrupt(format!("an ND2 read of {} axes for an image of {n}", ranges.len())));
        }
        let (t, c, z, y, x) = (ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
        let s = if rgb { ranges[5] } else { (0, 1) };
        let ss = if rgb { strides[5] } else { 0 };
        let f = File::open(&self.path)?;
        let len = f.metadata()?.len();
        let r = super::structure::Reader::new(&f, len);
        let lunks = self.offsets(b"LUNK").len() as i64;
        let mut rows = Vec::new();
        for ti in t.0..t.1 {
            for zi in z.0..z.1 {
                let number = self.frame_number(ti, p, zi);
                for ci in c.0..c.1 {
                    let (stream, component) = if self.per_channel == 1 || self.per_channel == 3 {
                        (ci, None)
                    } else {
                        (ci / self.per_channel, Some(ci % self.per_channel))
                    };
                    let index = number * self.channels + stream;
                    if number >= self.stored_frames || index >= lunks {
                        continue;                         // never acquired: zeros
                    }
                    let Some((off, length)) = self.lunk(index as usize, &r) else {
                        return Err(corrupt(format!("{}: box {} ends early", repr(&self.path), crate::text::bytes_repr(b"LUNK"))));
                    };
                    let dst = (ti - t.0) * strides[0] + (ci - c.0) * strides[1] + (zi - z.0) * strides[2];
                    let (s0, s1, sample_stride) = match component {
                        Some(k) => (k, k + 1, self.itemsize),
                        None if rgb => (s.0, s.1, ss),
                        None => (0, 1, self.itemsize),
                    };
                    rows.push([0, off as i64, length as i64, 0, -1, self.height, self.width, y.0, y.1, x.0, x.1,
                               s0, s1, dst, strides[3], strides[4], sample_stride]);
                }
            }
        }
        Ok(rows)
    }
}

fn truthy(v: &MV) -> bool {
    meta::truthy(v)
}

fn or_empty<'a>(v: Option<&'a MV>, empty: &'a MV) -> &'a MV {
    match v {
        Some(x) if truthy(x) => x,
        _ => empty,
    }
}

fn drop_key(v: &mut MV, key: &str) {
    if let MV::Dict(d) = v {
        d.retain(|(k, _)| k != key);
    }
}

/// `quantity(value)` of a positive size: `float()` of the value, finite and above 0.
fn positive(v: Option<&MV>) -> Option<f64> {
    let x = match v? {
        MV::Str(s) => py_float(s)?,
        MV::Bytes(b) => py_float(std::str::from_utf8(b).ok()?)?,
        other => num(other)?,
    };
    (x.is_finite() && x > 0.0).then_some(x)
}

/// `_legacy_peak`: one wavelength of a spectrum's points.
fn legacy_peak(spectrum: Option<&MV>) -> std::result::Result<f64, String> {
    static EMPTY: MV = MV::Dict(Vec::new());
    static ZERO: MV = MV::Int(0);
    static ZERO_F: MV = MV::Float(0.0);
    let spectrum = or_empty(spectrum, &EMPTY);
    if !matches!(spectrum, MV::Dict(_)) {
        return Err("a spectrum".into());
    }
    let points = or_empty(spectrum.get("Point"), &EMPTY);
    let MV::Dict(points) = points else { return Err("a spectrum's points".into()) };
    let mut out = Vec::new();
    for (_, q) in points {
        if matches!(q, MV::Dict(_)) {
            out.push((q.get("Type").unwrap_or(&ZERO), q.get("Wavelength").unwrap_or(&ZERO_F),
                      q.get("TValue").unwrap_or(&ZERO_F)));
        }
    }
    meta::wavelength_of_points(&out)
}

/// Whether the file at `path` is a legacy ND2 file (its head).
pub fn is_legacy_file(path: &Path) -> bool {
    use std::io::Read;
    let mut head = [0u8; 12];
    File::open(path).and_then(|mut f| f.read_exact(&mut head)).is_ok() && is_legacy(&head)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn described_sizes_as_python_finds_them() {
        assert_eq!(described_sizes("Metadata:\r\nDimensions: T(5) x XY(3) x λ(2)\r\nCamera"),
                   vec![("T".into(), 5), ("P".into(), 3), ("C".into(), 2)]);
        // \n line ends: [^\r]+ runs to the last newline, later lines included
        assert_eq!(described_sizes("Dimensions: T(5)\nZ(7)\nend"),
                   vec![("T".into(), 5), ("Z".into(), 7)]);
        assert_eq!(described_sizes("Dimensions: T(5)"), vec![]);
        assert_eq!(described_sizes("Dimensions: Z'(4) x XY(2)\r\n"), vec![("Z".into(), 4), ("P".into(), 2)]);
    }

    #[test]
    fn old_xml_as_python_reads_it() {
        let v = parse_xml(br#"<?xml version="1.0"?><variant><no_name runtype="CLxListVariant">
            <bCalibrated runtype="bool" value="false"/><dCalibration runtype="double" value="0.5"/>
            <uiCount runtype="lx_uint32" value="3"/><uiCount runtype="lx_uint32" value="4"/>
            <sName runtype="CLxStringW" value="DAPI"/></no_name></variant>"#).unwrap();
        assert_eq!(v.get("Calibrated"), Some(&MV::Bool(true)));
        assert_eq!(v.get("Calibration"), Some(&MV::Float(0.5)));
        assert_eq!(v.get("Count"), Some(&MV::List(vec![MV::Int(3), MV::Int(4)])));
        assert_eq!(v.get("Name"), Some(&MV::Str("DAPI".into())));
    }
}
