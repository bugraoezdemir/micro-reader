//! The metadata of ND2 images (versions 2 and 3), as micro-reader's Python backend
//! computes it (backends/_nd2_metadata.py; field meanings after nd2 by Talley
//! Lambert, BSD-3): pixel sizes, channels (names, colours, wavelengths), the
//! position of the first pixel, the XY points and the order of RGB samples.
//!
//! Every function follows Python's rules value for value (`float()` of what the
//! file holds, truthiness, sorted dict keys). Where the Python code would raise on
//! a value of an unexpected type, these return `Err` and the caller keeps the
//! Python path, so a refusal never changes what a file reads as.

use crate::value::{py_float, py_space, MV};

/// Experiment loop kinds (`eType`).
pub const TIME_LOOP: i64 = 1;
pub const XY_POS_LOOP: i64 = 2;
pub const Z_STACK_LOOP: i64 = 4;
pub const NE_TIME_LOOP: i64 = 8;
/// The camera-to-stage matrix, row by row.
pub const CAMERA_KEYS: [&str; 4] = ["dStgLgCT11", "dStgLgCT12", "dStgLgCT21", "dStgLgCT22"];
/// Periods of a time loop this close (as a ratio) ask for one interval.
pub const PERIODS_ALIKE: f64 = 1.05;
/// Spectrum point types: a band's cut-on / cut-off edge, a single line.
const BAND_START: i64 = 2;
const BAND_END: i64 = 3;
const LINE: i64 = 4;

pub type Refused<T> = Result<T, String>;

fn refuse<T>(why: &str) -> Refused<T> {
    Err(why.to_string())
}

/// Python's truthiness.
pub fn truthy(v: &MV) -> bool {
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
        MV::Array(s, _, v) => !(v.is_empty() || s.contains(&0)),
        _ => true,
    }
}

/// A Python number (bool, int, float) as f64, else None.
fn number(v: &MV) -> Option<f64> {
    match v {
        MV::Bool(b) => Some(*b as i64 as f64),
        MV::Int(i) => Some(*i as f64),
        MV::UInt(u) => Some(*u as f64),
        MV::Float(f) => Some(*f),
        _ => None,
    }
}

/// `x == k` in Python for an int `k`.
fn num_eq(v: Option<&MV>, k: i64) -> bool {
    match v {
        Some(MV::Bool(b)) => *b as i64 == k,
        Some(MV::Int(i)) => *i == k,
        Some(MV::UInt(u)) => k >= 0 && *u == k as u64,
        Some(MV::Float(f)) => *f == k as f64,
        _ => false,
    }
}

/// `float(value)` as `_metadata.quantity` takes it: None for what float() refuses.
fn float_of(v: Option<&MV>) -> Option<f64> {
    match v? {
        MV::Str(s) => py_float(s),
        MV::Bytes(b) => std::str::from_utf8(b).ok().and_then(py_float),
        v => number(v),
    }
}

/// `_metadata.quantity(value, unit, positive=...)`'s number (the units ND2 uses are
/// kept as they are): None when missing, not finite, or not positive for sizes.
fn quantity(v: Option<&MV>, positive: bool) -> Option<f64> {
    let n = float_of(v)?;
    if !n.is_finite() || (positive && n <= 0.0) {
        return None;
    }
    Some(n)
}

/// `d.get(key) or {}` for a dict `d`: the value when truthy, else an empty dict.
fn or_empty<'a>(v: Option<&'a MV>, empty: &'a MV) -> &'a MV {
    match v {
        Some(x) if truthy(x) => x,
        _ => empty,
    }
}

/// A value Python calls `.get` / `.values()` on: a dict, else refused.
fn dict<'a>(v: &'a MV, what: &str) -> Refused<&'a [(String, MV)]> {
    match v {
        MV::Dict(d) => Ok(d),
        _ => Err(format!("{what} is no dict")),
    }
}

/// A dict's items sorted by key (Python's `sorted(d)`).
fn sorted(d: &[(String, MV)]) -> Vec<&(String, MV)> {
    let mut v: Vec<&(String, MV)> = d.iter().collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

/// `uLoopPars`, unwrapped from a lone `i0000000000`.
fn loop_pars<'a>(node: &'a MV, empty: &'a MV) -> Refused<&'a MV> {
    let pars = or_empty(node.get("uLoopPars"), empty);
    let d = dict(pars, "uLoopPars")?;
    Ok(if d.len() == 1 && d[0].0 == "i0000000000" { &d[0].1 } else { pars })
}

/// `_loops`: every loop of the experiment tree, (eType, parameters), outermost first.
fn loops(raw: &MV) -> Refused<Vec<(&MV, &MV)>> {
    static EMPTY: MV = MV::Dict(Vec::new());
    static ZERO: MV = MV::Int(0);
    fn walk<'a>(node: &'a MV, out: &mut Vec<(&'a MV, &'a MV)>) -> Refused<()> {
        dict(node, "an experiment node")?;
        let node = node.get("SLxExperiment").unwrap_or(node);
        dict(node, "an experiment node")?;
        let pars = loop_pars(node, &EMPTY)?;
        out.push((node.get("eType").unwrap_or(&ZERO), pars));
        for (_, item) in dict(or_empty(node.get("ppNextLevelEx"), &EMPTY), "ppNextLevelEx")? {
            walk(item, out)?;
        }
        Ok(())
    }
    let mut out = Vec::new();
    if truthy(raw) {
        walk(raw, &mut out)?;
    }
    Ok(out)
}

/// A validity list's flags (`sorted(valid.items())` values, or `list(valid)`).
fn flags(v: &MV) -> Refused<Vec<bool>> {
    Ok(match v {
        MV::Dict(d) => sorted(d).iter().map(|(_, x)| truthy(x)).collect(),
        MV::List(l) | MV::Tuple(l) => l.iter().map(truthy).collect(),
        MV::Bytes(b) => b.iter().map(|&x| x != 0).collect(),
        MV::Str(s) => s.chars().map(|_| true).collect(),
        MV::Array(_, _, l) => l.iter().map(truthy).collect(),
        _ => return refuse("a validity list of another type"),
    })
}

/// One XY point: its stage x, y (as the file holds them) and name.
#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    pub x: MV,
    pub y: MV,
    pub name: MV,
}

fn valid_points(pars: &MV, valid: Option<&MV>) -> Refused<Vec<Point>> {
    let d = dict(pars, "the XY loop's parameters")?;
    let mut points: Vec<Point> = if let Some(MV::Dict(p)) = pars.get("Points") {
        let mut out = Vec::new();
        for (_, p) in sorted(p) {
            dict(p, "an XY point")?;
            let get = |k: &str| p.get(k).cloned().unwrap_or(MV::None);
            out.push(Point { x: get("dPosX"), y: get("dPosY"), name: get("dPosName") });
        }
        out
    } else if d.iter().any(|(k, _)| k == "dPosX") {
        let xs = dict(pars.get("dPosX").unwrap(), "dPosX")?;
        let ys = pars.get("dPosY").ok_or("dPosX without dPosY")?;
        let mut out = Vec::new();
        for (k, x) in sorted(xs) {
            let y = ys.get(k).ok_or("a dPosY missing")?;
            out.push(Point { x: x.clone(), y: y.clone(), name: MV::None });
        }
        out
    } else {
        return Ok(Vec::new());
    };
    if let Some(v) = valid.filter(|v| truthy(v)) {
        let f = flags(v)?;
        points = points.into_iter().zip(f).filter(|(_, ok)| *ok).map(|(p, _)| p).collect();
    }
    Ok(points)
}

/// `_xy_points`: the XY loop's valid points, breadth first through the tree.
pub fn xy_points(raw: &MV) -> Refused<Vec<Point>> {
    static EMPTY: MV = MV::Dict(Vec::new());
    if !truthy(raw) {
        return Ok(Vec::new());
    }
    dict(raw, "the experiment")?;
    let mut queue = std::collections::VecDeque::from([raw.get("SLxExperiment").unwrap_or(raw)]);
    while let Some(n) = queue.pop_front() {
        dict(n, "an experiment node")?;
        let n = n.get("SLxExperiment").unwrap_or(n);
        dict(n, "an experiment node")?;
        if num_eq(n.get("eType"), XY_POS_LOOP) {
            return valid_points(loop_pars(n, &EMPTY)?, n.get("pItemValid"));
        }
        for (_, item) in dict(or_empty(n.get("ppNextLevelEx"), &EMPTY), "ppNextLevelEx")? {
            queue.push_back(item);
        }
    }
    Ok(Vec::new())
}

/// `_wavelength_of` over (type, wavelength, transmission) points.
fn wavelength_of(points: &[(&MV, &MV, &MV)]) -> Refused<f64> {
    let mut kept = Vec::new();
    for &(t, w, v) in points {
        if !truthy(w) {
            continue;
        }
        let w = number(w).ok_or("a wavelength that is no number")?;
        if w > 0.0 {
            kept.push((t, w, v));
        }
    }
    let lines: Vec<_> = kept.iter().filter(|p| num_eq(Some(p.0), LINE)).collect();
    if !lines.is_empty() {
        let mut best = lines[0];
        if lines.len() > 1 {
            let mut bv = number(best.2).ok_or("a transmission that is no number")?;
            for p in &lines[1..] {
                let v = number(p.2).ok_or("a transmission that is no number")?;
                if v > bv {
                    best = p;
                    bv = v;
                }
            }
        }
        return Ok(best.1);
    }
    let starts: Vec<f64> = kept.iter().filter(|p| num_eq(Some(p.0), BAND_START)).map(|p| p.1).collect();
    let ends: Vec<f64> = kept.iter().filter(|p| num_eq(Some(p.0), BAND_END)).map(|p| p.1).collect();
    if !starts.is_empty() && !ends.is_empty() {
        return Ok((starts[0] + ends[0]) / 2.0);
    }
    Ok(kept.first().map(|p| p.1).unwrap_or(0.0))
}

fn spectrum_peak(spectrum: Option<&MV>, keys: [&str; 4]) -> Refused<f64> {
    static EMPTY: MV = MV::Dict(Vec::new());
    static ZERO: MV = MV::Int(0);
    static ZERO_F: MV = MV::Float(0.0);
    let spectrum = or_empty(spectrum, &EMPTY);
    dict(spectrum, "a spectrum")?;
    let points = dict(or_empty(spectrum.get(keys[0]), &EMPTY), "a spectrum's points")?;
    let mut out = Vec::new();
    for (_, p) in points {
        if matches!(p, MV::Dict(_)) {
            out.push((p.get(keys[1]).unwrap_or(&ZERO), p.get(keys[2]).unwrap_or(&ZERO_F),
                      p.get(keys[3]).unwrap_or(&ZERO_F)));
        }
    }
    wavelength_of(&out)
}

const PEAK_KEYS: [&str; 4] = ["pPoint", "eType", "dWavelength", "dTValue"];

/// `_wavelengths`: (excitation, emission) nm of a plane, 0 when unknown.
fn wavelengths(plane: &MV) -> Refused<(f64, f64)> {
    static EMPTY: MV = MV::Dict(Vec::new());
    let probe = or_empty(plane.get("pFluorescentProbe"), &EMPTY);
    dict(probe, "a fluorescent probe")?;
    let path = or_empty(plane.get("pFilterPath"), &EMPTY);
    dict(path, "a filter path")?;
    let filters = or_empty(path.get("m_pFilter"), &EMPTY);
    let filt = match filters {
        MV::Dict(d) => d.first().map(|(_, v)| v).unwrap_or(&EMPTY),
        _ => &EMPTY,
    };
    let mut ex = spectrum_peak(probe.get("m_ExcitationSpectrum"), PEAK_KEYS)?;
    if ex == 0.0 && truthy(filt) {
        dict(filt, "a filter")?;
        ex = spectrum_peak(filt.get("m_ExcitationSpectrum"), PEAK_KEYS)?;
    }
    let mut em = spectrum_peak(probe.get("m_EmissionSpectrum"), PEAK_KEYS)?;
    if em == 0.0 && truthy(filt) {
        dict(filt, "a filter")?;
        em = spectrum_peak(filt.get("m_EmissionSpectrum"), PEAK_KEYS)?;
    }
    Ok((ex, em))
}

/// `wavelength_of` for the legacy reader (backends/_nd2_metadata.py `_wavelength_of`).
pub fn wavelength_of_points(points: &[(&MV, &MV, &MV)]) -> Refused<f64> {
    wavelength_of(points)
}

/// `_abgr` for the legacy reader.
pub fn abgr_of(v: Option<&MV>) -> Option<String> {
    abgr(v)
}

/// `_abgr`: '#RRGGBB' of a colour NIS stores as 0x00BBGGRR (an int), else None.
fn abgr(v: Option<&MV>) -> Option<String> {
    let (r, g, b) = match v? {
        MV::Bool(x) => (*x as u64, 0, 0),
        MV::Int(i) => (*i as u64 & 255, (*i >> 8) as u64 & 255, (*i >> 16) as u64 & 255),
        MV::UInt(u) => (u & 255, u >> 8 & 255, u >> 16 & 255),
        _ => return None,
    };
    Some(format!("#{r:02X}{g:02X}{b:02X}"))
}

/// `_xy_size`: µm per pixel in x and y, None for an uncalibrated file.
pub fn xy_size(picture: &MV) -> Option<f64> {
    if picture.get("bCalibrated").is_some_and(truthy) {
        quantity(picture.get("dCalibration"), true)
    } else {
        None
    }
}

/// `camera_matrix`: (m11, m12, m21, m22), None without one or one not invertible.
pub fn camera_matrix(picture: &MV) -> Refused<Option<[f64; 4]>> {
    let mut m = [0.0; 4];
    for (i, k) in CAMERA_KEYS.iter().enumerate() {
        match picture.get(k) {
            None => return Ok(None),
            Some(v) => m[i] = number(v).ok_or("a camera matrix entry that is no number")?,
        }
    }
    Ok(if (m[0] * m[3] - m[1] * m[2]).abs() > 1e-6 { Some(m) } else { None })
}

/// `placed`: calibrated, with a camera-to-stage matrix.
pub fn placed(picture: &MV) -> Refused<bool> {
    Ok(xy_size(picture).is_some() && camera_matrix(picture)?.is_some())
}

/// `_periods_differ`: an NE time loop whose valid periods ask for different intervals.
fn periods_differ(pars: &MV) -> Refused<bool> {
    static EMPTY: MV = MV::Dict(Vec::new());
    let periods = sorted(dict(or_empty(pars.get("pPeriod"), &EMPTY), "pPeriod")?);
    let valid = match pars.get("pPeriodValid") {
        None | Some(MV::None) => None,
        Some(v) => Some(flags(v)?),
    };
    let f = match valid {
        Some(v) if v.len() == periods.len() => v,
        _ => vec![true; periods.len()],
    };
    let mut asked = Vec::new();
    for ((_, p), ok) in periods.iter().zip(f) {
        if ok && matches!(p, MV::Dict(_)) {
            let v = p.get("dPeriod");
            asked.push(match v {
                Some(x) if truthy(x) => number(x).ok_or("a period that is no number")?,
                _ => 0.0,
            });
        }
    }
    if asked.len() < 2 {
        return Ok(false);
    }
    let max = asked.iter().cloned().fold(f64::MIN, f64::max);
    let min = asked.iter().cloned().fold(f64::MAX, f64::min);
    Ok(max > min * PERIODS_ALIKE)
}

/// One channel: name (the file's value), '#RRGGBB', emission and excitation nm.
#[derive(Debug, Clone, PartialEq)]
pub struct Channel {
    pub name: Option<MV>,
    pub color: Option<String>,
    pub emission: Option<f64>,
    pub excitation: Option<f64>,
}

/// One image's metadata (`nd2_metadata`): pixel sizes in µm (x, y, z) and ms (t)
/// in the order Python fills them, channels, the first pixel's x, y in µm (in the
/// stage system), and how many time loops warn of periods that differ.
#[derive(Debug, Clone, PartialEq)]
pub struct Metadata {
    pub sizes: Vec<(&'static str, f64)>,
    pub channels: Vec<Channel>,
    pub position: Option<(f64, f64)>,
    pub periods_warnings: usize,
}

/// `nd2_metadata` for XY position `position` of an image `shape_c` channels by
/// `shape_y` x `shape_x` pixels; `time_step`: the mean interval of the frames'
/// stamps (ms).
pub fn metadata(picture: &MV, experiment: &MV, position: usize, shape_c: i64, shape_y: i64,
                shape_x: i64, time_step: Option<f64>) -> Refused<Metadata> {
    static EMPTY: MV = MV::Dict(Vec::new());
    dict(picture, "the picture metadata")?;
    let mut sizes: Vec<(&'static str, f64)> = Vec::new();
    let has = |s: &Vec<(&str, f64)>, a: &str| s.iter().any(|(k, _)| *k == a);
    if let Some(q) = xy_size(picture) {
        sizes.push(("x", q));
        sizes.push(("y", q));
    }
    if let Some(q) = time_step.filter(|v| v.is_finite() && *v > 0.0) {
        sizes.push(("t", q));
    }
    let mut periods_warnings = 0;
    for (kind, pars) in loops(experiment)? {
        if num_eq(Some(kind), NE_TIME_LOOP) && periods_differ(pars)? {
            periods_warnings += 1;
        }
        if num_eq(Some(kind), Z_STACK_LOOP) && !has(&sizes, "z") {
            let step = match pars.get("dZStep") {
                Some(v) if truthy(v) => number(v).ok_or("a z step that is no number")?.abs(),
                _ => 0.0,
            };
            if let Some(q) = quantity(Some(&MV::Float(step)), true) {
                sizes.push(("z", q));
            }
        } else if num_eq(Some(kind), TIME_LOOP) && !has(&sizes, "t") {
            if let Some(q) = quantity(pars.get("dAvgPeriodDiff"), true).or_else(|| quantity(pars.get("dPeriod"), true)) {
                sizes.push(("t", q));
            }
        } else if num_eq(Some(kind), NE_TIME_LOOP) && !has(&sizes, "t") {
            let periods = dict(or_empty(pars.get("pPeriod"), &EMPTY), "pPeriod")?;
            let first = match periods.iter().min_by(|a, b| a.0.cmp(&b.0)) {
                Some((_, f)) => f,
                None => &EMPTY,
            };
            dict(first, "a period")?;
            if let Some(q) = quantity(first.get("dAvgPeriodDiff"), true).or_else(|| quantity(first.get("dPeriod"), true)) {
                sizes.push(("t", q));
            }
        }
    }

    let pp = or_empty(picture.get("sPicturePlanes"), &EMPTY);
    dict(pp, "sPicturePlanes")?;
    let planes = dict(or_empty(pp.get("sPlaneNew"), &EMPTY), "sPlaneNew")?;
    let mut keyed: Vec<(i64, &MV)> = planes.iter().map(|(k, v)| {
        let rest: String = k.chars().skip(1).collect();
        let n = if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) { rest.parse().unwrap_or(0) } else { 0 };
        (n, v)
    }).collect();
    keyed.sort_by_key(|(n, _)| *n);                       // stable, as Python's sort
    let mut channels = Vec::new();
    for (_, plane) in keyed {
        dict(plane, "a picture plane")?;
        let (ex, em) = wavelengths(plane)?;
        channels.push(Channel {
            name: plane.get("sDescription").filter(|v| truthy(v)).cloned(),
            color: abgr(plane.get("uiColor")),
            emission: quantity(Some(&MV::Float(em)), true),
            excitation: quantity(Some(&MV::Float(ex)), true),
        });
    }
    let n_c = shape_c.max(1) as usize;
    let blank = Channel { name: None, color: None, emission: None, excitation: None };
    channels.truncate(n_c);
    channels.resize(n_c, blank);

    let points = xy_points(experiment)?;
    let (px, py) = match points.get(position) {
        Some(p) => (p.x.clone(), p.y.clone()),
        None => (picture.get("dXPos").cloned().unwrap_or(MV::None), picture.get("dYPos").cloned().unwrap_or(MV::None)),
    };
    let centre = (quantity(Some(&px), false), quantity(Some(&py), false));
    let mut position_out = None;
    let matrix = camera_matrix(picture)?;
    if let ((Some(sx), Some(sy)), Some(size_x), Some(m)) = (centre, sizes.iter().find(|(k, _)| *k == "x").map(|s| s.1), matrix) {
        let size_y = sizes.iter().find(|(k, _)| *k == "y").map(|s| s.1).unwrap_or(size_x);
        let [m11, m12, m21, m22] = m;
        let det = m11 * m22 - m12 * m21;
        let cx = (m22 * sx - m12 * sy) / det;
        let cy = (-m21 * sx + m11 * sy) / det;
        position_out = Some((cx + (0.5 - shape_x as f64 / 2.0) * size_x, cy + (0.5 - shape_y as f64 / 2.0) * size_y));
    }
    Ok(Metadata { sizes, channels, position: position_out, periods_warnings })
}

/// `nd2.stored_sample_order`: the order the file stores each pixel's RGB samples in
/// (Nikon colour cameras: B, G, R), None when the file does not settle it.
pub fn stored_sample_order(picture: &MV, samples: usize) -> Option<Vec<char>> {
    static EMPTY: MV = MV::Dict(Vec::new());
    let read: &[char] = match samples {
        3 => &['R', 'G', 'B'],
        4 => &['R', 'G', 'B', 'A'],
        _ => return None,
    };
    let pp = or_empty(picture.get("sPicturePlanes"), &EMPTY);
    let settings = or_empty(pp.get("sSampleSetting"), &EMPTY);
    let MV::Dict(settings) = settings else { return None };
    let mut orders: Vec<Vec<char>> = Vec::new();
    for (_, setting) in settings {
        let setting = or_empty(Some(setting), &EMPTY);
        let camera = or_empty(setting.get("pCameraSetting"), &EMPTY);
        let meta = or_empty(camera.get("Metadata"), &EMPTY);
        let components = or_empty(meta.get("Channels"), &EMPTY);
        let MV::Dict(c) = components else { return None };
        if c.len() != samples {
            return None;
        }
        let mut order = Vec::new();
        for i in 0..samples {
            let comp = or_empty(components.get(&format!("Channel_{i}")), &EMPTY);
            let name = match comp.get("Name") {
                Some(MV::Str(s)) => s.trim_matches(py_space).to_lowercase(),
                None => String::new(),
                Some(_) => return None,
            };
            let (letter, colour) = match name.as_str() {
                "red" => ('R', Some(0x0000FF)),
                "green" => ('G', Some(0x00FF00)),
                "blue" => ('B', Some(0xFF0000)),
                "alpha" => ('A', None),
                _ => return None,
            };
            if let Some(colour) = colour {
                if !num_eq(comp.get("Color"), colour) {
                    return None;
                }
            }
            order.push(letter);
        }
        let (mut a, mut b) = (order.clone(), read.to_vec());
        a.sort();
        b.sort();
        if a != b {
            return None;
        }
        if !orders.contains(&order) {
            orders.push(order);
        }
    }
    if orders.len() == 1 { orders.pop() } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(items: Vec<(&str, MV)>) -> MV {
        MV::Dict(items.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }

    #[test]
    fn band_middle_and_line() {
        let w = |t: i64, x: f64, v: f64| (MV::Int(t), MV::Float(x), MV::Float(v));
        let pts = [w(BAND_START, 500.0, 0.0), w(BAND_END, 550.0, 0.0)];
        let refs: Vec<_> = pts.iter().map(|(a, b, c)| (a, b, c)).collect();
        assert_eq!(wavelength_of(&refs).unwrap(), 525.0);
        let pts = [w(LINE, 488.0, 0.5), w(LINE, 561.0, 0.9), w(LINE, 640.0, 0.9)];
        let refs: Vec<_> = pts.iter().map(|(a, b, c)| (a, b, c)).collect();
        assert_eq!(wavelength_of(&refs).unwrap(), 561.0);
    }

    #[test]
    fn colour_and_sizes() {
        assert_eq!(abgr(Some(&MV::Int(0xFF0000))).as_deref(), Some("#0000FF"));
        let pic = d(vec![("bCalibrated", MV::Bool(true)), ("dCalibration", MV::Float(0.65))]);
        let m = metadata(&pic, &MV::Dict(vec![]), 0, 1, 10, 10, Some(94.0)).unwrap();
        assert_eq!(m.sizes, vec![("x", 0.65), ("y", 0.65), ("t", 94.0)]);
        assert_eq!(m.channels.len(), 1);
        assert_eq!(m.position, None);
    }
}
