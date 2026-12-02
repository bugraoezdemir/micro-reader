//! The OIF / OIB image model (decision MR-17: the whole model in Rust), as micro-reader's
//! Python reader (backends/oif.py) makes it from the main settings and the plane names:
//!
//! - Sizes from the `Axis <k> Parameters Common` sections (`AxisCode`, `MaxSize`): C, Z, T;
//!   a lambda axis `L` of more than one band makes one image per band; any other axis of
//!   more than one element is refused.
//! - Planes from the file names `s_C001Z002T003.tif` (1-based, three digits per axis).
//! - Metadata facts: the pixel size (`Reference Image Parameter`), the z and t steps, each
//!   channel's name, LUT colour and wavelengths, each band's wavelength, as numbers and the
//!   unit texts the file gives (the backend makes the quantities).
//!
//! Numbers are written in the acquiring PC's locale (`0,207.0` is 0.207): the comma becomes
//! a point and the leading number is taken (`number`).

use std::collections::BTreeMap;

use crate::error::{Error, ErrorKind, Result};

use super::{lut_color, Oif, Settings};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

/// Python's repr of a str (single quotes unless it holds one and no double quote).
fn repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::from(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

/// `number`: the leading number of a value written in any locale, or None.
pub fn number(value: Option<&str>) -> Option<f64> {
    let s: Vec<char> = value?.replace(',', ".").chars().collect();
    let digit = |i: usize| s.get(i).is_some_and(|c| c.is_ascii_digit());
    let start = (0..s.len()).find(|&i| digit(i) || ((s[i] == '-' || s[i] == '+') && digit(i + 1)))?;
    let mut e = start + if digit(start) { 0 } else { 1 };
    while digit(e) {
        e += 1;
    }
    if s.get(e) == Some(&'.') && digit(e + 1) {
        e += 1;
        while digit(e) {
            e += 1;
        }
    }
    if matches!(s.get(e), Some('e') | Some('E')) {
        let mut k = e + 1;
        if matches!(s.get(k), Some('-') | Some('+')) {
            k += 1;
        }
        if digit(k) {
            while digit(k) {
                k += 1;
            }
            e = k;
        }
    }
    s[start..e].iter().collect::<String>().parse().ok()
}

fn section<'a>(head: &'a Settings, name: &str) -> Option<&'a Vec<(String, String)>> {
    head.iter().find(|(n, _)| n == name).map(|(_, v)| v)
}

fn get<'a>(sec: Option<&'a Vec<(String, String)>>, key: &str) -> Option<&'a str> {
    sec?.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

/// The axis sections in order (`Axis 0 Parameters Common`, ..., up to the first missing).
fn axes(head: &Settings) -> Vec<&Vec<(String, String)>> {
    (0..16).map_while(|k| section(head, &format!("Axis {k} Parameters Common"))).collect()
}

/// A step and its unit text: `Interval` in `PixUnit`, or when that is 0 or missing the span
/// from `StartPosition` to `EndPosition` over `n - 1` steps in `UnitName` (else `PixUnit`).
pub type Step = (f64, Option<String>);

fn axis_step(info: &Vec<(String, String)>, n: u64) -> Option<Step> {
    let g = |k: &str| get(Some(info), k);
    if let Some(step) = number(g("Interval")).filter(|v| *v != 0.0) {
        return Some((step, g("PixUnit").map(str::to_string)));
    }
    let (start, end) = (number(g("StartPosition"))?, number(g("EndPosition"))?);
    if n < 2 {
        return None;
    }
    let unit = g("UnitName").filter(|u| !u.is_empty()).or(g("PixUnit"));
    Some(((end - start) / (n - 1) as f64, unit.map(str::to_string)))
}

/// One channel's facts: name, LUT colour, emission and excitation wavelengths (numbers).
pub type Channel = (Option<String>, Option<(u8, u8, u8)>, Option<f64>, Option<f64>);

#[derive(Debug, Clone)]
pub struct Band {
    /// the band's index (images skip bands without a plane)
    pub band: u64,
    /// (t, c, z) -> plane file name
    pub planes: BTreeMap<(i64, i64, i64), String>,
}

#[derive(Debug, Clone)]
pub struct Model {
    /// t, c, z, lambda
    pub sizes: (u64, u64, u64, u64),
    /// the first plane's name (the image's layout)
    pub first: String,
    pub bands: Vec<Band>,
    /// the number of planes missing of those the settings expect (warned)
    pub missing: (u64, u64),
    /// (x, y): value and unit text
    pub pixel: [(Option<f64>, Option<String>); 2],
    pub z_step: Option<Step>,
    pub t_step: Option<Step>,
    pub channels: Vec<Channel>,
    /// the lambda axis: its start (value, unit text) and its step
    pub band_start: Option<Step>,
    pub band_step: Option<Step>,
}

fn quoted(p: &str) -> String {
    format!("'{}'", p.replace('\\', "\\\\"))
}

/// `PLANE.match(name)`: the (letter, 1-based number) pairs of `s_C001Z002.tif` (any case).
fn plane_axes(name: &str) -> Option<Vec<(char, u64)>> {
    let lower = name.to_ascii_lowercase();
    let body = lower.strip_prefix("s_")?.strip_suffix(".tif")?;
    let b = &name[2..2 + body.len()];
    let c: Vec<char> = b.chars().collect();
    if c.is_empty() || !c.len().is_multiple_of(4) {
        return None;
    }
    c.chunks(4).map(|g| {
        (g[0].is_ascii_alphabetic() && g[1..].iter().all(|d| d.is_ascii_digit()))
            .then(|| (g[0], g[1..].iter().collect::<String>().parse().unwrap()))
    }).collect()
}

pub fn model(f: &Oif, head: &Settings) -> Result<Model> {
    let path = f.path.to_string_lossy().into_owned();
    let (mut t, mut c, mut z, mut l) = (1u64, 1u64, 1u64, 1u64);
    let mut bands_info: Option<&Vec<(String, String)>> = None;
    for info in axes(head) {
        let code = get(Some(info), "AxisCode");
        let size = number(get(Some(info), "MaxSize")).map(|v| v as i64).unwrap_or(0);
        match code {
            Some("C") => c = size.max(1) as u64,
            Some("Z") => z = size.max(1) as u64,
            Some("T") => t = size.max(1) as u64,
            Some("L") if size > 1 => {
                l = size as u64;
                bands_info = Some(info);
            }
            Some("X") | Some("Y") => {}
            _ if size > 1 => {
                let shown = code.map(repr).unwrap_or_else(|| "None".into());
                let name = get(Some(info), "AxisName").unwrap_or("None");
                return Err(unsupported(format!("{}: an axis {shown} ({name}) of {size}: not supported yet", quoted(&path))));
            }
            _ => {}
        }
    }
    let mut planes: BTreeMap<(i64, i64, i64, i64), String> = BTreeMap::new();
    for name in f.names() {
        let Some(pairs) = plane_axes(&name) else { continue };
        let mut ix = [0i64; 4]; // t, c, z, l (s_C000 gives -1, as the Python reader has it)
        for (letter, value) in pairs {
            let k = match letter.to_ascii_uppercase() {
                'T' => 0,
                'C' => 1,
                'Z' => 2,
                'L' => 3,
                _ => return Err(unsupported(format!("{}: plane {}: axis {}", quoted(&path), repr(&name), repr(&letter.to_string())))),
            };
            ix[k] = value as i64 - 1;
        }
        let sizes = [t, c, z, l];
        if ix.iter().zip(sizes).any(|(i, s)| *i >= s as i64) {
            return Err(corrupt(format!("{}: plane {} lies beyond the sizes the settings give ({{'t': {t}, 'c': {c}, 'z': {z}, 'l': {l}}})",
                                       quoted(&path), repr(&name))));
        }
        planes.insert((ix[0], ix[1], ix[2], ix[3]), name);
    }
    let Some((_, first)) = planes.iter().next() else {
        return Err(corrupt(format!("{}: no plane TIFF (s_C001Z001.tif ...)", quoted(&path))));
    };
    let first = first.clone();
    let expected = t * c * z * l;
    let mut bands = Vec::new();
    for band in 0..l {
        let own: BTreeMap<(i64, i64, i64), String> = planes.iter().filter(|(k, _)| k.3 == band as i64)
            .map(|(k, v)| ((k.0, k.1, k.2), v.clone())).collect();
        if !own.is_empty() {
            bands.push(Band { band, planes: own });
        }
    }
    let r = section(head, "Reference Image Parameter");
    let pixel = [(number(get(r, "WidthConvertValue")), get(r, "WidthUnit").map(str::to_string)),
                 (number(get(r, "HeightConvertValue")), get(r, "HeightUnit").map(str::to_string))];
    let axis = |code: &str| axes(head).into_iter().find(|i| get(Some(i), "AxisCode") == Some(code));
    let z_step = if z >= 2 { axis("Z").and_then(|i| axis_step(i, z)) } else { None };
    let t_step = if t >= 2 { axis("T").and_then(|i| axis_step(i, t)) } else { None };
    let names = f.names();
    let mut channels = Vec::new();
    for k in 0..c {
        let p = section(head, &format!("Channel {} Parameters", k + 1));
        let lut = format!("s_LUT{}.lut", k + 1);
        let color = if names.contains(&lut) { f.read_all(&lut).ok().and_then(|b| lut_color(&b)) } else { None };
        let wave = |key: &str| number(get(p, key)).filter(|v| *v > 0.0);
        channels.push((get(p, "CH Name").filter(|s| !s.is_empty()).map(str::to_string), color,
                       wave("EmissionWavelength"), wave("ExcitationWavelength")));
    }
    let (band_start, band_step) = match bands_info {
        Some(info) => {
            let g = |k: &str| get(Some(info), k);
            let unit = g("UnitName").filter(|u| !u.is_empty()).or(g("PixUnit")).map(str::to_string);
            (number(g("StartPosition")).map(|v| (v, unit)), axis_step(info, l))
        }
        None => (None, None),
    };
    Ok(Model { sizes: (t, c, z, l), first, bands, missing: (expected.saturating_sub(planes.len() as u64), expected),
               pixel, z_step, t_step, channels, band_start, band_step })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers() {
        assert_eq!(number(Some("0,207.0")), Some(0.207));
        assert_eq!(number(Some("510")), Some(510.0));
        assert_eq!(number(Some("x-1.5e3y")), Some(-1500.0));
        assert_eq!(number(Some("-x5")), Some(5.0));
        assert_eq!(number(Some("abc")), None);
        assert_eq!(plane_axes("s_C001Z002.tif"), Some(vec![('C', 1), ('Z', 2)]));
        assert_eq!(plane_axes("S_c001.TIF"), Some(vec![('c', 1)]));
        assert_eq!(plane_axes("s_C01.tif"), None);
    }
}
