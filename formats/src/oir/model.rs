//! Stage 2 of the OIR port: the image model (backends/oir.py `_OirImage.__init__`),
//! the facts its metadata is made from (`_metadata_facts`), and read plans for the
//! engine's raw codec.
//!
//! - Planes: each UID names its plane, `[l<n>][z<n>][t<n>][_<a>_<b>]_<channel guid>_<n>`;
//!   a plane is its pixel blocks in index order (the main file's, then the continuation
//!   files'). Planes are indexed by the sorted lambda, time and z numbers and the
//!   channels in acquisition order (lsmimage `channel order`), others after, sorted.
//! - The frame: width, height and bytes per sample from the first frame-properties XML;
//!   each laser's transmissivity (which laser lit a channel).
//! - Refused as the Python reader refuses: other sample sizes, planes longer than a
//!   frame, line scans (one time point whose TIMELAPSE size is the frame's height).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::model::PLAN_COLUMNS;

use super::structure;

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

/// One plane's pixel blocks: (file index, offset, length, start within the plane's bytes).
pub type Blocks = Vec<(usize, u64, u64, u64)>;

/// A plane's key as its UID names it: (lambda, time, z, channel guid).
type UidKey = (u64, u64, u64, String);

/// A plane's pixel blocks as the UIDs list them: (file index, offset, length).
type Pieces = Vec<(usize, u64, u64)>;

/// A channel's metadata facts, from the first lsmimage `channel` with its id and a
/// `length` child (`_metadata_facts`).
#[derive(Debug, Clone, Default)]
pub struct ChannelFacts {
    /// the text of its last `name` child (stripped), or None without one
    pub name: Option<String>,
    /// its last `length` child's children: (axis, text)
    pub length: Vec<(String, Option<String>)>,
    /// its last `pixelUnit` child's children: (axis, text stripped)
    pub units: Vec<(String, String)>,
    /// every startWavelength / endWavelength text below it, in document order
    pub band: Vec<String>,
    /// its `laserDataId` children's texts (stripped, not empty)
    pub lasers: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct Oir {
    pub paths: Vec<PathBuf>,
    /// the continuation numbers missing before the last
    pub missing: Vec<u32>,
    /// whether the main file has pixel blocks and frame properties
    pub has_pairs: bool,
    pub has_frames: bool,
    pub width: u64,
    pub height: u64,
    pub depth: u64,
    pub lambdas: Vec<u64>,
    pub times: Vec<u64>,
    pub zs: Vec<u64>,
    pub channels: Vec<String>,
    /// (lambda, time, channel, z) indices -> blocks
    pub planes: HashMap<(usize, usize, usize, usize), Blocks>,
    pub luts: Vec<(String, (f64, f64, f64))>,
    /// laser id -> transmissivity (the first frame's lasers)
    pub lit: Vec<(String, f64)>,
    /// frame id -> [(axis type, position)], first frame-properties XML of each id
    pub frame_positions: Vec<(String, Vec<(String, f64)>)>,
    /// channel guid -> facts
    pub facts: Vec<(String, ChannelFacts)>,
    /// the step texts of the enabled ZSTACK axes, in document order
    pub z_steps: Vec<Option<String>>,
    pub has_lsm: bool,
}

fn local(n: &roxmltree::Node) -> String {
    n.tag_name().name().to_string()
}

fn parse(xml: &str) -> Option<roxmltree::Document<'_>> {
    let opt = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
    roxmltree::Document::parse_with_options(xml, opt).ok()
}

fn digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// `UID_PATTERN.match`: (lambda, z, t, guid) of a plane's UID, or None.
pub fn parse_uid(uid: &str) -> Option<(u64, u64, u64, String)> {
    let b = uid.as_bytes();
    let mut p = 0;
    let part = |letter: u8, p: &mut usize| -> u64 {
        if *p < b.len() && b[*p] == letter {
            let s = *p + 1;
            let mut e = s;
            while e < b.len() && b[e].is_ascii_digit() {
                e += 1;
            }
            if e > s {
                *p = e;
                return uid[s..e].parse().unwrap_or(0);
            }
        }
        0
    };
    let l = part(b'l', &mut p);
    let z = part(b'z', &mut p);
    let t = part(b't', &mut p);
    let rest = uid.get(p..)?.strip_prefix('_')?;
    let tokens: Vec<&str> = rest.split('_').collect();
    let guid_ok = |g: &str| !g.is_empty() && g.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c) || c == b'-');
    let guid = match tokens.as_slice() {
        [a, bb, g, n] if digits(a) && digits(bb) && guid_ok(g) && digits(n) => g,
        [g, n] if guid_ok(g) && digits(n) => g,
        _ => return None,
    };
    Some((l, z, t, guid.to_string()))
}

/// `FRAME_ID.match`: (lambda, z, t) of a frame id, or None.
fn parse_frame_id(fid: &str) -> Option<(u64, u64, u64)> {
    let b = fid.as_bytes();
    let mut p = 0;
    let mut vals = [0u64; 3];
    for (k, letter) in b"lzt".iter().copied().enumerate() {
        if p < b.len() && b[p] == letter {
            let mut e = p + 1;
            while e < b.len() && b[e].is_ascii_digit() {
                e += 1;
            }
            if e > p + 1 {
                vals[k] = fid[p + 1..e].parse().unwrap_or(0);
                p = e;
            }
        }
    }
    (p == b.len() || b[p] == b'_').then_some((vals[0], vals[1], vals[2]))
}

/// `_frame_positions`: frame id -> axis positions, from the frame-properties texts.
fn frame_positions(frames: &[String]) -> Vec<(String, Vec<(String, f64)>)> {
    let mut out: Vec<(String, Vec<(String, f64)>)> = Vec::new();
    for text in frames {
        // frameProperties[^>]*\sid="([^"]+)"
        let Some(id) = frame_id(text) else { continue };
        let mut values: Vec<(String, f64)> = Vec::new();
        let open_t = "<commonframe:axisType>";
        let mut from = 0;
        while let Some(k) = text[from..].find(open_t) {
            let s = from + k + open_t.len();
            from = s;
            let Some(e) = text[s..].find('<') else { break };
            let axis = &text[s..s + e];
            if axis.is_empty() || !axis.chars().all(|c| c.is_alphanumeric() || c == '_') {
                continue;
            }
            let after = &text[s + e..];
            let Some(rest) = after.strip_prefix("</commonframe:axisType>") else { continue };
            let rest_trim = rest.trim_start_matches(|c: char| c.is_whitespace());
            let Some(rest2) = rest_trim.strip_prefix("<commonframe:position>") else { continue };
            let Some(end) = rest2.find('<') else { continue };
            let value = &rest2[..end];
            if !rest2[end..].starts_with("</commonframe:position>") {
                continue;
            }
            if let Ok(v) = value.trim().parse::<f64>() {
                match values.iter_mut().find(|(a, _)| a == axis) {
                    Some(slot) => slot.1 = v,
                    None => values.push((axis.to_string(), v)),
                }
            }
        }
        if !out.iter().any(|(i, _)| *i == id) {
            out.push((id, values));
        }
    }
    out
}

/// `re.search(r'frameProperties[^>]*\sid="([^"]+)"', text)`: the greedy `[^>]*` takes
/// the last ` id="..."` before the tag's `>`.
fn frame_id(text: &str) -> Option<String> {
    let mut from = 0;
    while let Some(k) = text[from..].find("frameProperties") {
        let s = from + k + "frameProperties".len();
        let end = text[s..].find('>').map_or(text.len(), |e| s + e);
        let seg = &text[s..end];
        let mut best = None;
        let mut q = 0;
        while let Some(i) = seg[q..].find("id=\"") {
            let at = q + i;
            if at > 0 && seg.as_bytes()[at - 1].is_ascii_whitespace() {
                let v = &text[s + at + 4..];
                if let Some(e) = v.find('"') {
                    if e > 0 {
                        best = Some(v[..e].to_string());
                    }
                }
            }
            q = at + 4;
        }
        if best.is_some() {
            return best;
        }
        from = s;
    }
    None
}

fn channel_facts(elem: roxmltree::Node) -> ChannelFacts {
    let mut f = ChannelFacts::default();
    let mut length = None;
    let mut unit = None;
    for c in elem.children().filter(|c| c.is_element()) {
        match local(&c).as_str() {
            "name" => f.name = Some(c.text().unwrap_or("").trim().to_string()),
            "length" => length = Some(c),
            "pixelUnit" => unit = Some(c),
            "laserDataId" => {
                let t = c.text().unwrap_or("").trim();
                if !t.is_empty() {
                    f.lasers.push(t.to_string());
                }
            }
            _ => {}
        }
    }
    if let Some(l) = length {
        f.length = l.children().filter(|c| c.is_element()).map(|v| (local(&v), v.text().map(str::to_string))).collect();
    }
    if let Some(u) = unit {
        for v in u.children().filter(|c| c.is_element()) {
            let (k, t) = (local(&v), v.text().unwrap_or("").trim().to_string());
            match f.units.iter_mut().find(|(a, _)| *a == k) {
                Some(slot) => slot.1 = t,
                None => f.units.push((k, t)),
            }
        }
    }
    for w in elem.descendants().filter(|c| c.is_element()) {
        let n = local(&w);
        if n == "startWavelength" || n == "endWavelength" {
            if let Some(t) = w.text().filter(|t| !t.is_empty()) {
                f.band.push(t.to_string());
            }
        }
    }
    f
}

pub fn open(path: &Path) -> Result<Oir> {
    let main = structure::scan(path, 0)?;
    let mut m = Oir { paths: vec![path.to_path_buf()], has_pairs: !main.pairs.is_empty(),
                      has_frames: !main.frames.is_empty(), luts: main.luts.clone(), ..Default::default() };
    if !m.has_pairs || !m.has_frames {
        return Ok(m);
    }
    let (more, missing) = structure::continuations(path);
    m.missing = missing;
    let mut pairs = main.pairs;
    for p in more {
        let s = structure::scan(&p, m.paths.len())?;
        m.paths.push(p);
        pairs.extend(s.pairs);
    }
    // the frame
    let doc = parse(&main.frames[0]).ok_or_else(|| Error::new(ErrorKind::Malformed, "OIR: frame properties that are not XML"))?;
    let mut found: Vec<(String, String)> = Vec::new();
    for e in doc.descendants().filter(|n| n.is_element()) {
        let n = local(&e);
        if ["width", "height", "depth", "colorType"].contains(&n.as_str()) {
            if let Some(t) = e.text().filter(|t| !t.is_empty()) {
                if !found.iter().any(|(k, _)| *k == n) {
                    found.push((n.clone(), t.trim().to_string()));
                }
            }
        }
        if n == "laser" {
            if let Some(id) = e.attribute("laserDataId").filter(|s| !s.is_empty()) {
                for c in e.children().filter(|c| c.is_element() && local(c) == "transmissivity") {
                    if let Some(v) = c.text().filter(|t| !t.is_empty()).and_then(|t| t.trim().parse::<f64>().ok()) {
                        match m.lit.iter_mut().find(|(k, _)| k == id) {
                            Some(slot) => slot.1 = v,
                            None => m.lit.push((id.to_string(), v)),
                        }
                    }
                }
            }
        }
    }
    let get = |k: &str| found.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
    let num = |k: &str| get(k).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
    m.width = num("width");
    m.height = num("height");
    m.depth = num("depth");
    if m.width == 0 || m.height == 0 || ![1, 2, 4].contains(&m.depth) {
        let shown: Vec<String> = found.iter().map(|(k, v)| format!("'{k}': '{v}'")).collect();
        return Err(unsupported(format!("OIR frame {{{}}}", shown.join(", "))));
    }
    // lsmimage: channel order, enabled axes, metadata facts
    let mut order: Vec<(String, i64)> = Vec::new();
    let mut axes: Vec<(String, Option<i64>)> = Vec::new();
    m.has_lsm = !main.lsm.is_empty();
    if let Some(lsm) = main.lsm.first() {
        let doc = parse(lsm).ok_or_else(|| Error::new(ErrorKind::Malformed, "OIR: lsmimage metadata that is not XML"))?;
        for e in doc.descendants().filter(|n| n.is_element()) {
            match local(&e).as_str() {
                "channel" => {
                    if let Some(id) = e.attribute("id").filter(|s| !s.is_empty()) {
                        if !order.iter().any(|(g, _)| g == id) {
                            order.push((id.to_string(), e.attribute("order").filter(|s| !s.is_empty()).and_then(|s| s.parse().ok()).unwrap_or(0)));
                        }
                        if !m.facts.iter().any(|(g, _)| g == id) && e.children().any(|c| c.is_element() && local(&c) == "length") {
                            m.facts.push((id.to_string(), channel_facts(e)));
                        }
                    }
                }
                "axis" if e.attribute("enable") == Some("true") => {
                    let mut kind = String::new();
                    let mut max = None;
                    for c in e.children().filter(|c| c.is_element()) {
                        match local(&c).as_str() {
                            "axis" => if let Some(t) = c.text().filter(|t| !t.is_empty()) { kind = t.trim().to_string() },
                            "maxSize" => if let Some(t) = c.text().filter(|t| !t.is_empty()) { max = t.trim().parse().ok() },
                            _ => {}
                        }
                    }
                    if e.attribute("paramEnable").unwrap_or("true") == "true" {
                        let kids: Vec<(String, String)> = e.children().filter(|c| c.is_element())
                            .map(|c| (local(&c), c.text().unwrap_or("").trim().to_string())).collect();
                        let last = |k: &str| kids.iter().rev().find(|(n, _)| n == k).map(|(_, v)| v.clone());
                        if last("axis").as_deref() == Some("ZSTACK") {
                            m.z_steps.push(last("step"));
                        }
                    }
                    if !kind.is_empty() {
                        match axes.iter_mut().find(|(k, _)| *k == kind) {
                            Some(slot) => slot.1 = max,
                            None => axes.push((kind, max)),
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mut channel_order: Vec<(usize, String, i64)> = order.into_iter().enumerate().map(|(i, (g, o))| (i, g, o)).collect();
    channel_order.sort_by_key(|(i, _, o)| (*o, *i));
    let channel_order: Vec<String> = channel_order.into_iter().map(|(_, g, _)| g).collect();
    m.frame_positions = frame_positions(&main.frames);
    // planes by UID
    let mut by_key: Vec<(UidKey, Pieces)> = Vec::new();
    let mut at: HashMap<UidKey, usize> = HashMap::new();
    for (uid, file, offset, length) in &pairs {
        let Some((l, z, t, guid)) = parse_uid(uid) else { continue };
        let key = (l, t, z, guid);
        let k = *at.entry(key.clone()).or_insert_with(|| {
            by_key.push((key.clone(), Vec::new()));
            by_key.len() - 1
        });
        by_key[k].1.push((*file, *offset, *length));
    }
    let set = |f: &dyn Fn(&UidKey) -> u64| -> Vec<u64> {
        let mut v: Vec<u64> = by_key.iter().map(|(k, _)| f(k)).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    m.lambdas = set(&|k| k.0);
    m.times = set(&|k| k.1);
    m.zs = set(&|k| k.2);
    let guids: std::collections::BTreeSet<String> = by_key.iter().map(|(k, _)| k.3.clone()).collect();
    m.channels = channel_order.iter().filter(|g| guids.contains(*g)).cloned().collect();
    m.channels.extend(guids.iter().filter(|g| !channel_order.contains(g)).cloned());
    let row = m.width * m.depth;
    let plane_bytes = m.height * row;
    if by_key.iter().any(|(_, b)| b.iter().map(|x| x.2).sum::<u64>() > plane_bytes) {
        return Err(unsupported("OIR planes longer than one frame (line scan / concatenated scan)"));
    }
    if let Some((_, max)) = axes.iter().find(|(k, _)| k == "TIMELAPSE") {
        if m.times.len() == 1 && max.unwrap_or(-1) == m.height as i64 {
            return Err(unsupported("OIR line scan (kymograph)"));
        }
    }
    let pos = |v: &Vec<u64>, x: u64| v.binary_search(&x).unwrap();
    for ((l, t, z, g), blocks) in by_key {
        let c = m.channels.iter().position(|x| *x == g).unwrap();
        let mut start = 0u64;
        let b: Blocks = blocks.into_iter().map(|(f, o, n)| {
            let s = start;
            start += n;
            (f, o, n, s)
        }).collect();
        m.planes.insert((pos(&m.lambdas, l), pos(&m.times, t), c, pos(&m.zs, z)), b);
    }
    Ok(m)
}

impl Oir {
    /// `_frame_position`: the position along `axis` of frame (lambda, t, z) (file numbers).
    pub fn frame_position(&self, lam: u64, t: u64, z: u64, axis: &str) -> Option<f64> {
        for (fid, values) in &self.frame_positions {
            if parse_frame_id(fid) == Some((lam, z, t)) {
                if let Some((_, v)) = values.iter().find(|(a, _)| a == axis) {
                    return Some(*v);
                }
            }
        }
        None
    }

    /// The engine's rows for plane (`lam`, `t`, `c`, `z`) (indices), rows `y`, columns `x`;
    /// `dst` the plane's byte offset in the output, `strides` its y and x strides. FILE is
    /// the file index; CODEC 0 is raw of the sample size, CODEC 1 raw bytes: a sample that
    /// a block boundary splits (a block that does not end on a whole sample) is read as
    /// its bytes from each block, as the Python reader joins the blocks' bytes.
    pub fn plan(&self, key: (usize, usize, usize, usize), y: (u64, u64), x: (u64, u64), dst: i64, strides: [i64; 2],
                rows: &mut Vec<[i64; PLAN_COLUMNS]>) -> Result<()> {
        let Some(blocks) = self.planes.get(&key) else { return Ok(()) };
        let (item, w) = (self.depth, self.width);
        let row = w * item;
        let piece = |rows: &mut Vec<[i64; PLAN_COLUMNS]>, file: usize, offset: u64, r0: u64, r1: u64, a: u64, b: u64| {
            // rows r0..r1 of the plane, columns a..b of each (a segment of r1 - r0 rows of b - a)
            let (ya, yb) = (y.0.max(r0), y.1.min(r1));
            let (xa, xb) = (x.0.max(a), x.1.min(b));
            if ya >= yb || xa >= xb {
                return;
            }
            rows.push([file as i64, offset as i64, 0, 0, -1, (r1 - r0) as i64, (b - a) as i64,
                       (ya - r0) as i64, (yb - r0) as i64, (xa - a) as i64, (xb - a) as i64, 0, 1,
                       dst + (ya - y.0) as i64 * strides[0] + (xa - x.0) as i64 * strides[1],
                       strides[0], strides[1], item as i64]);
        };
        // bytes p..q of the plane, within one sample: that sample's bytes from this block
        let bytes = |rows: &mut Vec<[i64; PLAN_COLUMNS]>, file: usize, offset: u64, p: u64, q: u64| {
            let s = p / item;
            let (r, col) = (s * item / row, (s * item % row) / item);
            if r < y.0 || r >= y.1 || col < x.0 || col >= x.1 {
                return;
            }
            let n = (q - p) as i64;
            rows.push([file as i64, offset as i64, 0, 1, -1, 1, n, 0, 1, 0, n, 0, 1,
                       dst + (r - y.0) as i64 * strides[0] + (col - x.0) as i64 * strides[1] + (p - s * item) as i64,
                       strides[0], 1, 1]);
        };
        for &(file, offset, len, start) in blocks {
            let end = (start + len).min(self.height * row);
            if start >= end {
                continue;
            }
            // a sample split at either end of the block: its bytes here
            let (first, last) = (start.div_ceil(item) * item, end / item * item);
            if first > last {
                // the block lies inside one sample
                bytes(rows, file, offset, start, end);
                continue;
            }
            if start < first {
                bytes(rows, file, offset, start, first);
            }
            if last < end {
                bytes(rows, file, offset + (last - start), last, end);
            }
            let (base, end) = (offset + (first - start), last);
            let start = first;
            let offset = base;
            let mut p = start;
            while p < end {
                let r = p / row;
                let col = (p % row) / item;
                if col == 0 && end - p >= row {
                    // whole rows
                    let n = (end - p) / row;
                    piece(rows, file, offset + (p - start), r, r + n, 0, w);
                    p += n * row;
                } else {
                    // part of a row
                    let stop = (end - r * row).min(row) / item;
                    piece(rows, file, offset + (p - start), r, r + 1, col, stop);
                    p = r * row + stop * item;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uids() {
        assert_eq!(parse_uid("z001t002_0_1_ab-c1_3"), Some((0, 1, 2, "ab-c1".into())));
        assert_eq!(parse_uid("l2_00ff_0"), Some((2, 0, 0, "00ff".into())));
        assert_eq!(parse_uid("REF_x_0"), None);
        assert_eq!(parse_frame_id("l001z002t003_x"), Some((1, 2, 3)));
        assert_eq!(parse_frame_id("z1q"), None);
    }
}
