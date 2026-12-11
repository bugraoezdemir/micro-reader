//! TIFF metadata the readers use (Workplan MR25, stage 3b), as tifffile gives it:
//! values as a small tree (`MV`) that the Python binding turns into dicts, lists
//! and arrays. So far: MetaMorph STK (`stk_metadata`: the UIC1 to UIC4 tags) and
//! ImageJ (`imagej_metadata`: the description and the IJMetadata tags).

use super::structure::{Ifd, Reader, Tag};
use super::tags::{ascii, cp1252, Value};

pub use crate::value::{set, MV};

/// tifffile's `bytes2str`: up to the first NUL, UTF-8, else cp1252.
pub fn bytes2str(b: &[u8]) -> String {
    let b = &b[..b.iter().position(|&c| c == 0).unwrap_or(b.len())];
    match std::str::from_utf8(b) {
        Ok(s) => s.to_string(),
        Err(_) => cp1252(b).unwrap_or_else(|| String::from_utf8_lossy(b).into_owned()),
    }
}

/// tifffile's `julian_datetime` (MetaMorph's Julian days and milliseconds).
pub fn julian_datetime(julianday: i64, millisecond: i64) -> Option<[i64; 7]> {
    if julianday <= 1721423 {
        return None;
    }
    let mut a = julianday + 1;
    if a > 2299160 {
        let alpha = ((a as f64 - 1867216.25) / 36524.25).trunc() as i64;
        a += 1 + alpha - alpha.div_euclid(4);
    }
    let b = a + 1524;
    let c = ((b as f64 - 122.1) / 365.25).trunc() as i64;
    let d = (365.25 * c as f64).trunc() as i64;
    let e = ((b - d) as f64 / 30.6001).trunc() as i64;
    let day = b - d - (30.6001 * e as f64) as i64;
    let month = e - if e <= 13 { 1 } else { 13 };
    let year = c - if month > 2 { 4716 } else { 4715 };
    let ms = millisecond;
    let (hour, ms) = (ms.div_euclid(3_600_000), ms.rem_euclid(3_600_000));
    let (minute, ms) = (ms.div_euclid(60_000), ms.rem_euclid(60_000));
    let (second, ms) = (ms.div_euclid(1000), ms.rem_euclid(1000));
    // Python's datetime refuses what is out of range
    if !(1..=9999).contains(&year) || !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 {
        return None;
    }
    Some([year, month, day, hour, minute, second, ms * 1000])
}

// ---------------------------------------------------------------- STK

/// tifffile's TIFF.UIC_TAGS: (name, kind): i int, f fraction, s string, j Julian
/// datetime, p property, N none (read as an int named with "_"), else a struct format.
const UIC_TAGS: [(&str, &str); 66] = [
    ("AutoScale", "i"), ("MinScale", "i"), ("MaxScale", "i"), ("SpatialCalibration", "i"), ("XCalibration", "f"),
    ("YCalibration", "f"), ("CalibrationUnits", "s"), ("Name", "s"), ("ThreshState", "i"), ("ThreshStateRed", "i"),
    ("tagid_10", "N"), ("ThreshStateGreen", "i"), ("ThreshStateBlue", "i"), ("ThreshStateLo", "i"),
    ("ThreshStateHi", "i"), ("Zoom", "i"), ("CreateTime", "j"), ("LastSavedTime", "j"), ("currentBuffer", "i"),
    ("grayFit", "N"), ("grayPointCount", "N"), ("grayX", "f"), ("grayY", "f"), ("grayMin", "f"), ("grayMax", "f"),
    ("grayUnitName", "s"), ("StandardLUT", "i"), ("wavelength", "i"), ("StagePosition", "(%i,2,2)u4"),
    ("CameraChipOffset", "(%i,2,2)u4"), ("OverlayMask", "N"), ("OverlayCompress", "N"), ("Overlay", "N"),
    ("SpecialOverlayMask", "N"), ("SpecialOverlayCompress", "N"), ("SpecialOverlay", "N"), ("ImageProperty", "p"),
    ("StageLabel", "%ip"), ("AutoScaleLoInfo", "f"), ("AutoScaleHiInfo", "f"), ("AbsoluteZ", "(%i,2)u4"),
    ("AbsoluteZValid", "(%i,)u4"), ("Gamma", "I"), ("GammaRed", "I"), ("GammaGreen", "I"), ("GammaBlue", "I"),
    ("CameraBin", "2I"), ("NewLUT", "i"), ("ImagePropertyEx", "N"), ("PlaneProperty", "i"),
    ("UserLutTable", "(256,3)u1"), ("RedAutoScaleInfo", "i"), ("RedAutoScaleLoInfo", "f"),
    ("RedAutoScaleHiInfo", "f"), ("RedMinScaleInfo", "i"), ("RedMaxScaleInfo", "i"), ("GreenAutoScaleInfo", "i"),
    ("GreenAutoScaleLoInfo", "f"), ("GreenAutoScaleHiInfo", "f"), ("GreenMinScaleInfo", "i"),
    ("GreenMaxScaleInfo", "i"), ("BlueAutoScaleInfo", "i"), ("BlueAutoScaleLoInfo", "f"),
    ("BlueAutoScaleHiInfo", "f"), ("BlueMinScaleInfo", "i"), ("BlueMaxScaleInfo", "i"),
];

/// A cursor over the file, little-endian (the UIC tags are).
struct Cur<'a> {
    r: &'a Reader<'a>,
    pos: u64,
}

impl Cur<'_> {
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>, ()> {
        let b = self.r.read_at(self.pos, n).map_err(|_| ())?;
        if b.len() != n {
            return Err(());
        }
        self.pos += n as u64;
        Ok(b)
    }
    fn u8(&mut self) -> Result<u64, ()> {
        Ok(self.bytes(1)?[0] as u64)
    }
    fn u16(&mut self) -> Result<u64, ()> {
        let b = self.bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]) as u64)
    }
    fn u32(&mut self) -> Result<u64, ()> {
        let b = self.bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64)
    }
    fn u32s(&mut self, n: usize) -> Result<Vec<u64>, ()> {
        let b = self.bytes(4 * n)?;
        Ok(b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64).collect())
    }
}

/// `read_uic_property`.
fn uic_property(c: &mut Cur) -> Result<MV, ()> {
    let size = c.u8()? as usize;
    let name = bytes2str(&c.bytes(size)?);
    let flags = c.u32()?;
    let prop = c.u8()?;
    let value = if prop == 1 {
        let (n, d) = (c.u32()?, c.u32()?);
        if d == 0 {
            return Err(());
        }
        MV::Float(n as f64 / d as f64)
    } else {
        let size = c.u8()? as usize;
        MV::Str(bytes2str(&c.bytes(size)?))
    };
    Ok(MV::Dict(vec![("name".into(), MV::Str(name)), ("flags".into(), MV::Int(flags as i64)), ("value".into(), value)]))
}

/// A numerator / denominator pair as numpy divides it (NaN where the denominator is 0).
fn ratio(n: u64, d: u64) -> MV {
    MV::Float(if d == 0 { f64::NAN } else { n as f64 / d as f64 })
}

/// `read_uic_tag`: (name, value); `offset`: the value (UIC1) is behind an offset.
fn uic_tag(c: &mut Cur, tagid: u64, planecount: u64, offset: bool) -> Result<(String, MV), ()> {
    let Some(&(name, kind)) = UIC_TAGS.get(tagid as usize) else {
        return Ok((format!("_TagId{tagid}"), MV::Int(c.u32()? as i64)));
    };
    let mut name = name.to_string();
    let pos = c.pos;
    if offset && !matches!(kind, "i" | "N") {
        let off = c.u32()?;
        if off < 8 {
            c.pos = pos + 4;
            return Ok((name, if kind == "s" { MV::Str(String::new()) } else { MV::Int(off as i64) }));
        }
        c.pos = off;
    }
    let value = match kind {
        "N" => {
            name = format!("_{name}");
            MV::Int(c.u32()? as i64)
        }
        "i" => MV::Int(c.u32()? as i64),
        "f" => {
            let (n, d) = (c.u32()?, c.u32()?);
            if d == 0 {
                return Err(());
            }
            MV::Float(n as f64 / d as f64)
        }
        "j" => {
            let (d, t) = (c.u32()?, c.u32()?);
            julian_datetime(d as i64, t as i64).map_or(MV::None, MV::DateTime)
        }
        "p" => uic_property(c)?,
        "s" => {
            let size = c.u32()?;
            if size < 1024 {
                let b = c.bytes(size as usize)?;
                MV::Str(bytes2str(&b[..b.len().saturating_sub(1)]))
            } else if offset {
                MV::Str(String::new())
            } else {
                return Err(());
            }
        }
        _ if planecount == 0 => MV::None,
        "%ip" => {
            let mut l = Vec::new();
            for _ in 0..planecount {
                let size = c.u32()?;
                if size < 1024 {
                    let b = c.bytes(size as usize)?;
                    l.push(MV::Str(bytes2str(&b[..b.len().saturating_sub(1)])));
                } else if !offset {
                    return Err(());
                }
            }
            MV::List(l)
        }
        "(%i,2,2)u4" | "(%i,2)u4" | "(%i,)u4" | "(256,3)u1" => {
            let (mut shape, item): (Vec<usize>, usize) = match kind {
                "(%i,2,2)u4" => (vec![planecount as usize, 2, 2], 4),
                "(%i,2)u4" => (vec![planecount as usize, 2], 4),
                "(%i,)u4" => (vec![planecount as usize], 4),
                _ => (vec![256, 3], 1),
            };
            let n: usize = shape.iter().product();
            let v: Vec<u64> = if item == 4 { c.u32s(n)? } else { c.bytes(n)?.into_iter().map(u64::from).collect() };
            if shape.last() == Some(&2) {
                shape.pop();
                let f: Vec<MV> = v.as_chunks::<2>().0.iter().map(|p| ratio(p[0], p[1])).collect();
                if shape.is_empty() {
                    f.into_iter().next().unwrap_or(MV::None)
                } else {
                    MV::Array(shape, 'f', f)
                }
            } else {
                MV::Array(shape, 'u', v.into_iter().map(|x| MV::Int(x as i64)).collect())
            }
        }
        "I" => MV::Int(c.u32()? as i64),
        "2I" => MV::Tuple(vec![MV::Int(c.u32()? as i64), MV::Int(c.u32()? as i64)]),
        _ => return Err(()),
    };
    if offset {
        c.pos = pos + 4;
    }
    Ok((name, value))
}

fn tag(ifd: &Ifd, code: u16) -> Option<&Tag> {
    ifd.tags.iter().find(|t| t.code == code)
}

/// `read_uic1tag` (with the plane count, as TiffPage reads it again for STK).
fn uic1(r: &Reader, t: &Tag, planecount: u64) -> Result<Vec<(String, MV)>, ()> {
    if !matches!(t.dtype, 4 | 5) || !r.header.little {
        return Err(());
    }
    let mut c = Cur { r, pos: t.value_offset };
    let mut out: Vec<(String, MV)> = Vec::new();
    if t.dtype == 5 {
        let v = c.u32s(2 * t.count as usize)?;
        set(&mut out, "ZDistance", MV::Array(vec![t.count as usize], 'f', v.as_chunks::<2>().0.iter().map(|p| ratio(p[0], p[1])).collect()));
        return Ok(out);
    }
    for _ in 0..t.count {
        let tagid = c.u32()?;
        if planecount > 1 && matches!(tagid, 28 | 29 | 37 | 40 | 41) {
            c.pos += 4;
            continue;
        }
        let (name, value) = uic_tag(&mut c, tagid, planecount, true)?;
        if name == "PlaneProperty" {
            let back = c.pos;
            let MV::Int(off) = value else { return Err(()) };
            c.pos = off as u64 + 4;
            let p = uic_property(&mut c)?;
            c.pos = back;
            match out.iter_mut().find(|(k, _)| k == "PlaneProperty") {
                Some((_, MV::List(l))) => l.push(p),
                _ => set(&mut out, "PlaneProperty", MV::List(vec![p])),
            }
        } else {
            set(&mut out, &name, value);
        }
    }
    Ok(out)
}

/// `read_uic4tag`.
fn uic4(r: &Reader, t: &Tag) -> Result<Vec<(String, MV)>, ()> {
    if t.dtype != 4 || !r.header.little {
        return Err(());
    }
    let mut c = Cur { r, pos: t.value_offset };
    let mut out = Vec::new();
    loop {
        let tagid = c.u16()?;
        if tagid == 0 {
            break;
        }
        let (name, value) = uic_tag(&mut c, tagid, t.count, false)?;
        set(&mut out, &name, value);
    }
    Ok(out)
}

/// `TiffFile.stk_metadata` of a file whose first page has the UIC1 tag.
pub fn stk_metadata(r: &Reader, ifd: &Ifd, description: &str) -> Option<MV> {
    let uic1t = tag(ifd, 33628)?;
    let mut out: Vec<(String, MV)> = Vec::new();
    if !description.is_empty() {
        let d = description.trim_end_matches('\0');
        set(&mut out, "PlaneDescriptions", MV::List(d.split('\0').map(|s| MV::Str(s.to_string())).collect()));
    }
    let uic2t = tag(ifd, 33629);
    let planes = uic2t.map(|t| t.count).unwrap_or(1);
    set(&mut out, "NumberPlanes", MV::Int(planes as i64));
    if let Ok(v) = uic1(r, uic1t, planes) {
        for (k, x) in v {
            set(&mut out, &k, x);
        }
    }
    if let Some(t) = tag(ifd, 33630) {
        if t.dtype == 5 && r.header.little {
            let mut c = Cur { r, pos: t.value_offset };
            if let Ok(v) = c.u32s(2 * t.count as usize) {
                set(&mut out, "Wavelengths",
                    MV::Array(vec![t.count as usize], 'f', v.as_chunks::<2>().0.iter().map(|p| ratio(p[0], p[1])).collect()));
            }
        }
    }
    if let Some(t) = tag(ifd, 33631) {
        if let Ok(v) = uic4(r, t) {
            for (k, x) in v {
                set(&mut out, &k, x);
            }
        }
    }
    if let Some(t) = uic2t {
        if t.dtype == 5 && r.header.little {
            let mut c = Cur { r, pos: t.value_offset };
            if let Ok(v) = c.u32s(6 * t.count as usize) {
                let n = t.count as usize;
                let col = |k: usize| -> Vec<u64> { v.as_chunks::<6>().0.iter().map(|row| row[k]).collect() };
                set(&mut out, "ZDistance", MV::Array(vec![n], 'f', v.as_chunks::<6>().0.iter().map(|row| ratio(row[0], row[1])).collect()));
                let ints = |x: Vec<u64>| MV::Array(vec![n], 'u', x.into_iter().map(|v| MV::Int(v as i64)).collect());
                set(&mut out, "TimeCreated", ints(col(3)));
                set(&mut out, "TimeModified", ints(col(5)));
                for (key, dk, tk) in [("Created", 2, 3), ("Modified", 4, 5)] {
                    let (ds, ts) = (col(dk), col(tk));
                    let all: Option<Vec<MV>> = ds.iter().zip(&ts)
                        .map(|(&d, &t)| julian_datetime(d as i64, t as i64).map(MV::DateTime)).collect();
                    set(&mut out, &format!("Datetime{key}"), all.map_or(MV::None, |l| MV::Array(vec![n], 'M', l)));
                }
            }
        }
    }
    Some(MV::Dict(out))
}

// ---------------------------------------------------------------- ImageJ

/// Python's `str.splitlines`.
pub fn splitlines(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        let br = matches!(c, '\n' | '\r' | '\u{0b}' | '\u{0c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}'
                          | '\u{2028}' | '\u{2029}');
        if br {
            out.push(&s[start..i]);
            let mut end = i + c.len_utf8();
            if c == '\r' {
                if let Some(&(_, '\n')) = it.peek() {
                    it.next();
                    end += 1;
                }
            }
            start = end;
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

fn py_strip(s: &str) -> &str {
    s.trim_matches(super::tags::py_space)
}

/// ImageJ's escapes (tifffile: `\\(u[0-9a-fA-F]{4}|.)`), with surrogate pairs from
/// `\uXXXX` joined (and lone ones replaced) as Python's utf-16 round trip does.
fn ij_unescape(v: &str) -> String {
    let c: Vec<char> = v.chars().collect();
    let mut units: Vec<u16> = Vec::new();
    let mut i = 0;
    while i < c.len() {
        if c[i] == '\\' && i + 1 < c.len() {
            if c[i + 1] == 'u' && i + 6 <= c.len()
                && c[i + 2..i + 6].iter().all(|x| x.is_ascii_hexdigit()) {
                let h: String = c[i + 2..i + 6].iter().collect();
                units.push(u16::from_str_radix(&h, 16).unwrap());
                i += 6;
                continue;
            }
            let r = match c[i + 1] { 't' => '\t', 'n' => '\n', 'r' => '\r', 'f' => '\u{0c}', x => x };
            let mut b = [0u16; 2];
            units.extend_from_slice(r.encode_utf16(&mut b));
            i += 2;
            continue;
        }
        let mut b = [0u16; 2];
        units.extend_from_slice(c[i].encode_utf16(&mut b));
        i += 1;
    }
    String::from_utf16_lossy(&units)
}

fn is_int(v: &str) -> bool {
    let t = v.strip_prefix(['+', '-']).unwrap_or(v);
    !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit())
}

fn is_float(v: &str) -> bool {
    if v == "NaN" {
        return true;
    }
    let t = v.strip_prefix(['+', '-']).unwrap_or(v);
    if t == "Infinity" {
        return true;
    }
    let (mant, exp) = match t.find(['e', 'E']) {
        Some(k) => (&t[..k], Some(&t[k + 1..])),
        None => (t, None),
    };
    if let Some(e) = exp {
        let e = e.strip_prefix(['+', '-']).unwrap_or(e);
        if e.is_empty() || !e.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
    }
    match mant.split_once('.') {
        None => !mant.is_empty() && mant.bytes().all(|b| b.is_ascii_digit()),
        Some((a, b)) => (a.bytes().all(|x| x.is_ascii_digit()) && b.bytes().all(|x| x.is_ascii_digit()))
            && (!a.is_empty() || !b.is_empty()),
    }
}

/// `imagej_description_metadata`; None: not an ImageJ description.
pub fn imagej_description(d: &str) -> Option<Vec<(String, MV)>> {
    let mut out: Vec<(String, MV)> = Vec::new();
    for line in splitlines(d) {
        let Some((k, v)) = line.split_once('=') else { continue };
        let key = py_strip(k);
        let mut val = py_strip(v).to_string();
        if val.contains('\\') {
            val = ij_unescape(&val);
        }
        let mv = if is_int(&val) {
            match val.parse::<i64>() {
                Ok(i) => MV::Int(i),
                Err(_) => MV::Float(val.parse::<f64>().unwrap_or(f64::NAN)),
            }
        } else if is_float(&val) {
            MV::Float(match val.as_str() {
                "NaN" => f64::NAN,
                x if x.ends_with("Infinity") => if x.starts_with('-') { f64::NEG_INFINITY } else { f64::INFINITY },
                x => x.parse::<f64>().unwrap_or(f64::NAN),
            })
        } else if val.eq_ignore_ascii_case("true") || val.eq_ignore_ascii_case("false") {
            MV::Bool(val.eq_ignore_ascii_case("true"))
        } else {
            MV::Str(val)
        };
        set(&mut out, key, mv);
    }
    if !out.iter().any(|(k, _)| k == "ImageJ" || k == "SCIFIO") {
        return None;
    }
    Some(out)
}

/// The IJMetadata tag decoded (tifffile's `imagej_metadata`); Err: tifffile keeps the
/// raw bytes.
/// The IJMetadata tag's items (tifffile's `imagej_metadata` of the tag), None where
/// tifffile raises (it then keeps the tag's bytes).
pub fn ij_items(data: &[u8], counts: &[u64], little: bool) -> Option<Vec<(String, MV)>> {
    ij_tag(data, counts, little).ok()
}

fn ij_tag(data: &[u8], counts: &[u64], little: bool) -> Result<Vec<(String, MV)>, ()> {
    if counts.is_empty() || data.len() < 4 || !matches!(&data[..4], b"IJIJ" | b"JIJI") {
        return Err(());
    }
    let header = counts[0] as usize;
    if !(12..=804).contains(&header) {
        return Err(());
    }
    let ntypes = (header - 4) / 8;
    if data.len() < 4 + ntypes * 8 {
        return Err(());
    }
    let u32at = |i: usize| -> u32 {
        let w = [data[i], data[i + 1], data[i + 2], data[i + 3]];
        if little { u32::from_le_bytes(w) } else { u32::from_be_bytes(w) }
    };
    let utf16 = |b: &[u8]| -> Result<String, ()> {
        if !b.len().is_multiple_of(2) {
            return Err(());
        }
        let u: Vec<u16> = b.as_chunks::<2>().0.iter()
            .map(|p| if little { u16::from_le_bytes([p[0], p[1]]) } else { u16::from_be_bytes([p[0], p[1]]) }).collect();
        String::from_utf16(&u).map_err(|_| ())
    };
    let mut pos = 4 + ntypes * 8;
    let mut counter = 0usize;
    let mut out: Vec<(String, MV)> = Vec::new();
    for t in 0..ntypes {
        let mtype: [u8; 4] = data[4 + 8 * t..8 + 8 * t].try_into().unwrap();
        let count = u32at(8 + 8 * t);
        let known = |m: &[u8; 4]| -> Option<(&'static str, char)> {
            Some(match m {
                b"info" => ("Info", 's'), b"labl" => ("Labels", 's'), b"rang" => ("Ranges", 'd'),
                b"luts" => ("LUTs", 'l'), b"plot" => ("Plot", 'b'), b"roi " => ("ROI", 'b'),
                b"over" => ("Overlays", 'b'), b"prop" => ("Properties", 's'),
                _ => return None,
            })
        };
        let mut rev = mtype;
        rev.reverse();
        let (name, func): (String, char) = match known(&mtype).or_else(|| known(&rev)) {
            Some((n, f)) => (n.to_string(), f),
            None => {
                let printable = mtype.iter().all(|&b| (0x20..0x7f).contains(&b));
                if printable {
                    (bytes2str(&mtype), 'b')
                } else {
                    (mtype.iter().map(|b| format!("{b:02x}")).collect(), 'b')
                }
            }
        };
        let mut values: Vec<MV> = Vec::new();
        for _ in 0..count {
            counter += 1;
            let n = *counts.get(counter).ok_or(())? as usize;
            let a = pos.min(data.len());
            let b = (pos + n).min(data.len());
            let chunk = &data[a..b];
            values.push(match func {
                's' => MV::Str(utf16(chunk)?),
                'd' => MV::Tuple(chunk.as_chunks::<8>().0.iter().map(|c| {
                    let w: [u8; 8] = *c;
                    MV::Float(if little { f64::from_le_bytes(w) } else { f64::from_be_bytes(w) })
                }).collect()),
                'l' => {
                    if !chunk.len().is_multiple_of(256) {
                        return Err(());
                    }
                    MV::Array(vec![chunk.len() / 256, 256], 'u', chunk.iter().map(|&x| MV::Int(x as i64)).collect())
                }
                _ => MV::Bytes(chunk.to_vec()),
            });
            pos += n;
        }
        let key = py_strip(&name).to_string();
        if count == 1 && !matches!(name.as_str(), "Labels" | "LUTs" | "Overlays") {
            set(&mut out, &key, values.into_iter().next().unwrap());
        } else {
            set(&mut out, &key, MV::List(values));
        }
    }
    if let Some(MV::List(p)) = out.iter().find(|(k, _)| k == "Properties").map(|(_, v)| v.clone()) {
        if p.len() % 2 == 0 {
            let d: Vec<(String, MV)> = p.as_chunks::<2>().0.iter().filter_map(|kv| match &kv[0] {
                MV::Str(k) => Some((k.clone(), kv[1].clone())),
                _ => None,
            }).collect();
            let mut dd = Vec::new();
            for (k, v) in d {
                set(&mut dd, &k, v);
            }
            set(&mut out, "Properties", MV::Dict(dd));
        }
    }
    Ok(out)
}

/// A page's IJMetadata tag (50839, with its byte counts 50838) as tifffile's
/// `page.tags[50839].value` gives it: the items as a dict; None without the tag.
pub fn ij_metadata_tag(r: &Reader, ifd: &Ifd) -> Option<MV> {
    let (t, c) = (tag(ifd, 50839)?, tag(ifd, 50838)?);
    let size = super::structure::type_size(t.dtype).unwrap_or(1);
    let data = r.read_at(t.value_offset, (t.count * size) as usize).ok()?;
    let counts = r.uints(c).ok()?;
    ij_tag(&data, &counts, r.header.little).ok().map(MV::Dict)
}

/// The raw bytes of a page's tag `code` (tifffile reads tag 51123, Micro-Manager's
/// metadata, as JSON from them).
pub fn raw_tag(r: &Reader, ifd: &Ifd, code: u16) -> Option<Vec<u8>> {
    let t = tag(ifd, code)?;
    let size = super::structure::type_size(t.dtype).unwrap_or(1);
    r.bytes(t, (t.count * size) as usize).map(|b| b.into_owned())
}

/// A plane TIFF's own Micro-Manager metadata (`micromanager._tiff_info`): the ImageJ
/// `Info` JSON (1.4, 2.0 betas), else tag 51123 (JSON of the bytes up to the first NUL,
/// cp1252); a 2.0-beta property value (`{"PropVal": v, ...}`) is unwrapped to v. Empty
/// without either. The Micro-Manager set reads its planes with it, and a TIFF opened
/// alone names its channel and pixel size from it (`metadata::own_record`).
pub fn mm_plane_info(r: &Reader, ifd: &Ifd) -> serde_json::Map<String, serde_json::Value> {
    use serde_json::Value as J;
    let loads = |t: &str| serde_json::from_str::<J>(&crate::text::json_without_non_finite(t)).ok();
    let info: Option<J> = match ij_metadata_tag(r, ifd).as_ref().and_then(|d| d.get("Info")) {
        Some(MV::Str(s)) => Some(J::String(s.clone())),
        Some(MV::Bytes(b)) => Some(J::String(String::from_utf8_lossy(b).into_owned())),
        _ => None,
    };
    let mm: Option<J> = raw_tag(r, ifd, 51123).and_then(|b| {
        let end = b.iter().position(|&x| x == 0).unwrap_or(b.len());
        crate::text::cp1252(&b[..end]).and_then(|t| loads(&t))
    });
    for value in [info, mm].into_iter().flatten() {
        let value = match value {
            J::String(s) => match loads(&s) {
                Some(v) => v,
                None => continue,
            },
            v => v,
        };
        if let J::Object(o) = value {
            return o.into_iter().map(|(k, v)| {
                let v = match v {
                    J::Object(mut p) if p.contains_key("PropVal") => p.remove("PropVal").unwrap_or(J::Null),
                    other => other,
                };
                (k, v)
            }).collect();
        }
    }
    serde_json::Map::new()
}

/// One entry of the Zeiss SEM tag (34118, SmartSEM's `CZ_SEM`; Bio-Formats' "LEO"
/// files): its key as the tag writes it (upper case, `AP_IMAGE_PIXEL_SIZE`), its label
/// (`Image Pixel Size`), its value as text and the unit when the value is a number
/// followed by one (tifffile's `read_cz_sem` split; values are left as text).
#[derive(Debug, Clone, PartialEq)]
pub struct SemEntry {
    pub key: String,
    pub label: String,
    pub value: String,
    pub unit: Option<String>,
}

/// Python's `str.isupper`: a cased character, and every cased one upper case.
fn py_isupper(s: &str) -> bool {
    let mut cased = false;
    for c in s.chars() {
        if c.is_lowercase() {
            return false;
        }
        cased |= c.is_uppercase();
    }
    cased
}

/// The entries of a Zeiss SEM tag's bytes: an upper-case line is a key, the next
/// `label = value` (or `label: value`) line its entry; the unnamed numbers at the start
/// are left out.
pub fn zeiss_sem(data: &[u8]) -> Vec<SemEntry> {
    let text = bytes2str(data);
    let mut out = Vec::new();
    let mut key: Option<String> = None;
    for line in splitlines(&text) {
        if py_isupper(line) {
            key = Some(line.to_string());
            continue;
        }
        let Some(k) = key.take() else { continue };
        let Some((label, value)) = line.split_once('=').or_else(|| line.split_once(':')) else { continue };
        let value = value.trim();
        let parts: Vec<&str> = value.split_whitespace().collect();
        let (value, unit) = match parts.as_slice() {
            [v, u] if py_float(v).is_some() => (v.to_string(), Some(u.to_string())),
            _ => (value.to_string(), None),
        };
        out.push(SemEntry { key: k, label: label.trim().to_string(), value, unit });
    }
    out
}

/// The pixel size (x = y) of a Zeiss SEM image `width` pixels wide: `Image Pixel Size`
/// (the stored image's; `Pixel Size` is the scan's, which differs when the image was
/// stored at another resolution), else `Width` (the field of view) / `width`. Lengths
/// above a millimetre in micrometres.
pub fn zeiss_sem_pixel_size(entries: &[SemEntry], width: u64) -> Option<crate::model::Quantity> {
    use crate::units;
    let find = |k: &str| entries.iter().find(|e| e.key == k && e.unit.is_some());
    if let Some(e) = find("AP_IMAGE_PIXEL_SIZE") {
        if let Some(q) = units::quantity(Some(&e.value), e.unit.as_deref(), true, None).filter(|q| units::is_space(q.unit)) {
            return Some(q);
        }
    }
    let e = find("AP_WIDTH")?;
    let q = units::quantity(Some(&e.value), e.unit.as_deref(), true, None).filter(|q| units::is_space(q.unit))?;
    (width > 0).then(|| crate::model::Quantity { value: q.value / width as f64, unit: q.unit })
}

/// `TiffFile.imagej_metadata`: the ImageJ description (the first or second
/// ImageDescription) as a dict, updated with the IJMetadata tag's items.
pub fn imagej_metadata(r: &Reader, ifd: &Ifd) -> Option<MV> {
    let descs: Vec<String> = ifd.tags.iter().filter(|t| t.code == 270).take(2)
        .filter_map(|t| {
            let b = r.bytes(t, t.count as usize)?;
            match ascii(&b) { Value::Str(s) => Some(s), _ => None }
        }).collect();
    let d = descs.iter().find(|d| d.starts_with("ImageJ=") || d.starts_with("SCIFIO="))?;
    let mut out = imagej_description(d)?;
    if let (Some(t), Some(c)) = (tag(ifd, 50839), tag(ifd, 50838)) {
        let size = super::structure::type_size(t.dtype).unwrap_or(1);
        let data = r.read_at(t.value_offset, (t.count * size) as usize).unwrap_or_default();
        let counts = r.uints(c).unwrap_or_default();
        if let Ok(v) = ij_tag(&data, &counts, r.header.little) {
            for (k, x) in v {
                set(&mut out, &k, x);
            }
        }
    }
    Some(MV::Dict(out))
}

// ---------------------------------------------------------------- LSM

/// tifffile's TIFF.CZ_LSMINFO: (name, type, count); the unnamed field is numpy's "f56".
const LSMINFO: [(&str, &str, usize); 58] = [
    ("MagicNumber", "u4", 1), ("StructureSize", "i4", 1), ("DimensionX", "i4", 1), ("DimensionY", "i4", 1),
    ("DimensionZ", "i4", 1), ("DimensionChannels", "i4", 1), ("DimensionTime", "i4", 1), ("DataType", "i4", 1),
    ("ThumbnailX", "i4", 1), ("ThumbnailY", "i4", 1), ("VoxelSizeX", "f8", 1), ("VoxelSizeY", "f8", 1),
    ("VoxelSizeZ", "f8", 1), ("OriginX", "f8", 1), ("OriginY", "f8", 1), ("OriginZ", "f8", 1), ("ScanType", "u2", 1),
    ("SpectralScan", "u2", 1), ("TypeOfData", "u4", 1), ("OffsetVectorOverlay", "u4", 1), ("OffsetInputLut", "u4", 1),
    ("OffsetOutputLut", "u4", 1), ("OffsetChannelColors", "u4", 1), ("TimeIntervall", "f8", 1),
    ("OffsetChannelDataTypes", "u4", 1), ("OffsetScanInformation", "u4", 1), ("OffsetKsData", "u4", 1),
    ("OffsetTimeStamps", "u4", 1), ("OffsetEventList", "u4", 1), ("OffsetRoi", "u4", 1), ("OffsetBleachRoi", "u4", 1),
    ("OffsetNextRecording", "u4", 1), ("DisplayAspectX", "f8", 1), ("DisplayAspectY", "f8", 1),
    ("DisplayAspectZ", "f8", 1), ("DisplayAspectTime", "f8", 1), ("OffsetMeanOfRoisOverlay", "u4", 1),
    ("OffsetTopoIsolineOverlay", "u4", 1), ("OffsetTopoProfileOverlay", "u4", 1), ("OffsetLinescanOverlay", "u4", 1),
    ("ToolbarFlags", "u4", 1), ("OffsetChannelWavelength", "u4", 1), ("OffsetChannelFactors", "u4", 1),
    ("ObjectiveSphereCorrection", "f8", 1), ("OffsetUnmixParameters", "u4", 1),
    ("OffsetAcquisitionParameters", "u4", 1), ("OffsetCharacteristics", "u4", 1), ("OffsetPalette", "u4", 1),
    ("TimeDifferenceX", "f8", 1), ("TimeDifferenceY", "f8", 1), ("TimeDifferenceZ", "f8", 1),
    ("InternalUse1", "u4", 1), ("DimensionP", "i4", 1), ("DimensionM", "i4", 1), ("DimensionsReserved", "i4", 16),
    ("OffsetTilePositions", "u4", 1), ("f56", "u4", 9), ("OffsetPositions", "u4", 1),
];

/// The LSM sub-records ported, in tifffile's CZ_LSMINFO_READERS order (ScanInformation,
/// EventList and the lookup tables are not ported yet).
pub const LSM_SUBRECORDS: [&str; 6] = ["TimeStamps", "ChannelColors", "Positions", "TilePositions",
                                       "ChannelDataTypes", "ChannelWavelength"];

fn lsm_sub(c: &mut Cur, name: &str) -> Result<MV, ()> {
    let f64s = |c: &mut Cur, n: usize| -> Result<Vec<MV>, ()> {
        let b = c.bytes(8 * n)?;
        Ok(b.as_chunks::<8>().0.iter().map(|x| MV::Float(f64::from_le_bytes(*x))).collect())
    };
    Ok(match name {
        "TimeStamps" => {
            let (size, count) = (c.u32()? as i32 as i64, c.u32()? as i32 as i64);
            if size != 8 + 8 * count || count < 0 {
                MV::Array(vec![0], 'f', Vec::new())
            } else {
                MV::Array(vec![count as usize], 'f', f64s(c, count as usize)?)
            }
        }
        "ChannelColors" => {
            let pos = c.pos;
            let v = c.u32s(6)?;
            let (size, ncolors, nnames, coffset, noffset, mono) = (v[0], v[1], v[2], v[3], v[4], v[5]);
            let mut d: Vec<(String, MV)> = vec![("Mono".into(), MV::Bool(false)), ("Colors".into(), MV::List(Vec::new())),
                                                ("ColorNames".into(), MV::List(Vec::new()))];
            if ncolors != nnames {
                return Ok(MV::Dict(d));
            }
            set(&mut d, "Mono", MV::Bool(mono != 0));
            c.pos = pos + coffset;
            let colors = c.bytes(4 * ncolors as usize)?;
            set(&mut d, "Colors", MV::List(colors.as_chunks::<4>().0.iter()
                .map(|x| MV::List(x.iter().map(|&b| MV::Int(b as i64)).collect())).collect()));
            c.pos = pos + noffset;
            let want = size.saturating_sub(noffset) as usize;
            let buf = c.r.read_at(c.pos, want).map_err(|_| ())?;
            let mut names = Vec::new();
            let mut i = 0usize;
            while i + 4 <= buf.len() {
                let n = u32::from_le_bytes(buf[i..i + 4].try_into().unwrap()) as usize;
                let (s, e) = (i + 4, i + 4 + n);
                if e > buf.len() {
                    break;
                }
                names.push(MV::Str(bytes2str(&buf[s..e])));
                i = e;
            }
            set(&mut d, "ColorNames", MV::List(names));
            MV::Dict(d)
        }
        "Positions" | "TilePositions" => {
            let n = c.u32()? as usize;
            MV::Array(vec![n, 3], 'f', f64s(c, 3 * n)?)
        }
        "ChannelDataTypes" => {
            let n = c.u32()? as usize;
            MV::Array(vec![n], 'u', c.u32s(n)?.into_iter().map(|x| MV::Int(x as i64)).collect())
        }
        "ChannelWavelength" => {
            let n = c.u32()? as i32;
            if n < 0 {
                return Err(());
            }
            MV::Array(vec![n as usize, 2], 'f', f64s(c, 2 * n as usize)?)
        }
        _ => return Err(()),
    })
}

/// `TiffFile.lsm_metadata`: the CZ_LSMINFO structure (as far as its size goes) and
/// the sub-records ported.
pub fn lsm_metadata(r: &Reader, ifd: &Ifd) -> Option<MV> {
    let t = tag(ifd, 34412)?;
    if !r.header.little {
        return None;
    }
    let mut c = Cur { r, pos: t.value_offset };
    let head = c.u32s(2).ok()?;
    if !matches!(head[0], 50350412 | 67127628) {
        return None;
    }
    let size = head[1] as i32 as i64;
    let mut fields = Vec::new();
    let mut total = 0i64;
    for f in LSMINFO {
        total += (if f.1.ends_with('8') { 8 } else if f.1 == "u2" { 2 } else { 4 }) * f.2 as i64;
        if total > (if size < 380 { size } else { i64::MAX }) {
            break;
        }
        fields.push(f);
    }
    let mut out: Vec<(String, MV)> = Vec::new();
    let mut at = t.value_offset;
    for (name, ty, n) in fields {
        let item = if ty.ends_with('8') { 8 } else if ty == "u2" { 2 } else { 4 };
        let b = r.read_at(at, item * n).ok()?;
        if b.len() != item * n {
            return None;
        }
        at += (item * n) as u64;
        let one = |x: &[u8]| -> MV {
            match ty {
                "f8" => MV::Float(f64::from_le_bytes(x.try_into().unwrap())),
                "u2" => MV::Int(u16::from_le_bytes(x.try_into().unwrap()) as i64),
                "i4" => MV::Int(i32::from_le_bytes(x.try_into().unwrap()) as i64),
                _ => MV::Int(u32::from_le_bytes(x.try_into().unwrap()) as i64),
            }
        };
        let v = if n == 1 { one(&b) } else { MV::List(b.chunks_exact(item).map(one).collect()) };
        set(&mut out, name, v);
    }
    for name in LSM_SUBRECORDS {
        let off = match out.iter().find(|(k, _)| *k == format!("Offset{name}")) {
            Some((_, MV::Int(o))) => *o,
            _ => 0,
        };
        if off < 8 {
            continue;
        }
        let mut c = Cur { r, pos: off as u64 };
        if let Ok(v) = lsm_sub(&mut c, name) {
            set(&mut out, name, v);
        }
    }
    Some(MV::Dict(out))
}

// ---------------------------------------------------------------- MetaSeries

/// Python's `float(str)`.
pub fn py_float(s: &str) -> Option<f64> {
    let t = s.trim_matches(super::tags::py_space);
    let l = t.to_ascii_lowercase();
    let body = l.strip_prefix(['+', '-']).unwrap_or(&l);
    let neg = l.starts_with('-');
    match body {
        "inf" | "infinity" => return Some(if neg { f64::NEG_INFINITY } else { f64::INFINITY }),
        "nan" => return Some(f64::NAN),
        _ => {}
    }
    // underscores only between digits
    let c: Vec<char> = t.chars().collect();
    for (i, &x) in c.iter().enumerate() {
        if x == '_' && !(i > 0 && i + 1 < c.len() && c[i - 1].is_ascii_digit() && c[i + 1].is_ascii_digit()) {
            return None;
        }
    }
    let t = t.replace('_', "");
    if !t.chars().all(|x| x.is_ascii_digit() || "+-.eE".contains(x)) {
        return None;
    }
    t.parse::<f64>().ok()
}

/// Python's `int(str)`.
pub fn py_int(s: &str) -> Option<i64> {
    let t = s.trim_matches(super::tags::py_space);
    let c: Vec<char> = t.chars().collect();
    for (i, &x) in c.iter().enumerate() {
        if x == '_' && !(i > 0 && i + 1 < c.len() && c[i - 1].is_ascii_digit() && c[i + 1].is_ascii_digit()) {
            return None;
        }
    }
    let t = t.replace('_', "");
    let body = t.strip_prefix(['+', '-']).unwrap_or(&t);
    if body.is_empty() || !body.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    t.parse::<i64>().ok()
}

/// Python's `datetime.strptime` for the directives tifffile's formats use (%Y %m
/// %d %H %I %M %S %f %p; whitespace matches any run of whitespace).
pub fn strptime(s: &str, fmt: &str) -> Option<[i64; 7]> {
    let s: Vec<char> = s.chars().collect();
    let f: Vec<char> = fmt.chars().collect();
    let (mut i, mut j) = (0usize, 0usize);
    let (mut y, mut mo, mut d, mut h, mut mi, mut se, mut us) = (1900i64, 1i64, 1i64, 0i64, 0i64, 0i64, 0i64);
    let mut pm: Option<bool> = None;
    let mut h12 = false;
    let digits = |i: &mut usize, min: usize, max: usize| -> Option<(i64, usize)> {
        let start = *i;
        while *i < s.len() && *i - start < max && s[*i].is_ascii_digit() {
            *i += 1;
        }
        if *i - start < min {
            return None;
        }
        let t: String = s[start..*i].iter().collect();
        Some((t.parse().ok()?, *i - start))
    };
    while j < f.len() {
        if f[j] == '%' && j + 1 < f.len() {
            match f[j + 1] {
                'Y' => y = digits(&mut i, 4, 4)?.0,
                'm' => mo = digits(&mut i, 1, 2)?.0,
                'd' => d = digits(&mut i, 1, 2)?.0,
                'H' => h = digits(&mut i, 1, 2)?.0,
                'I' => {
                    h = digits(&mut i, 1, 2)?.0;
                    h12 = true;
                }
                'M' => mi = digits(&mut i, 1, 2)?.0,
                'S' => se = digits(&mut i, 1, 2)?.0,
                'f' => {
                    let (v, n) = digits(&mut i, 1, 6)?;
                    us = v * 10i64.pow(6 - n as u32);
                }
                'p' => {
                    let t: String = s.get(i..i + 2)?.iter().collect::<String>().to_ascii_lowercase();
                    pm = Some(match t.as_str() { "am" => false, "pm" => true, _ => return None });
                    i += 2;
                }
                _ => return None,
            }
            j += 2;
        } else if f[j].is_whitespace() {
            while j < f.len() && f[j].is_whitespace() {
                j += 1;
            }
            let start = i;
            while i < s.len() && s[i].is_whitespace() {
                i += 1;
            }
            if i == start {
                return None;
            }
        } else {
            if i >= s.len() || s[i] != f[j] {
                return None;
            }
            i += 1;
            j += 1;
        }
    }
    if i != s.len() {
        return None;
    }
    if h12 {
        if !(1..=12).contains(&h) {
            return None;
        }
        h %= 12;
        if pm == Some(true) {
            h += 12;
        }
    }
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let days = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    if !(1..=12).contains(&mo) || d < 1 || d > days[(mo - 1) as usize] || h > 23 || mi > 59 || se > 61 {
        return None;
    }
    // Python accepts a leap second 60 or 61 only by... refusing it: datetime raises
    if se > 59 {
        return None;
    }
    Some([y, mo, d, h, mi, se, us])
}

/// tifffile's `strptime(s, fmt)`: `fmt` first, then its common formats (those
/// without time zones).
pub fn tifffile_strptime(s: &str, fmt: &str) -> Option<[i64; 7]> {
    const FORMATS: [&str; 13] = ["%Y:%m:%d %H:%M:%S", "%Y%m%d %H:%M:%S.%f", "%Y-%m-%dT%H %M %S.%f",
                                 "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y:%m:%d %H:%M:%S.%f",
                                 "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M:%S.%f", "%m/%d/%Y %I:%M:%S %p",
                                 "%m/%d/%Y %I:%M:%S.%f %p", "%Y%m%d %H:%M:%S", "%Y/%m/%d %H:%M:%S",
                                 "%Y/%m/%d %H:%M:%S.%f"];
    std::iter::once(fmt).chain(FORMATS).find_map(|f| strptime(s, f))
}

/// Python's `uuid.UUID(str)`.
fn py_uuid(s: &str) -> Option<u128> {
    let t = s.replace("urn:", "").replace("uuid:", "");
    let t = t.trim_matches(|c| c == '{' || c == '}').replace('-', "");
    if t.len() != 32 || !t.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u128::from_str_radix(&t, 16).ok()
}

fn ms_parse(node: roxmltree::Node, out: &mut Vec<(String, MV)>) {
    for child in node.children().filter(|n| n.is_element()) {
        let attrs: Vec<roxmltree::Attribute> = child.attributes().collect();
        if attrs.is_empty() {
            let mut d = Vec::new();
            ms_parse(child, &mut d);
            set(out, child.tag_name().name(), MV::Dict(d));
            continue;
        }
        if let Some(id) = child.attribute("id") {
            let t = child.attribute("type").unwrap_or("");
            let v = child.attribute("value").unwrap_or("");
            let parsed = match t {
                "float" => py_float(v).map(MV::Float),
                "int" => py_int(v).map(MV::Int),
                "bool" => {
                    let x = v.trim_matches(super::tags::py_space).to_lowercase();
                    if "on".contains(x.as_str()) {
                        Some(MV::Bool(true))
                    } else if "off".contains(x.as_str()) {
                        Some(MV::Bool(false))
                    } else {
                        None
                    }
                }
                "time" => tifffile_strptime(v, "%Y%m%d %H:%M:%S.%f").map(MV::DateTime),
                "guid" => py_uuid(v).map(MV::Uuid),
                _ => Some(MV::Str(v.to_string())),
            };
            set(out, id, parsed.unwrap_or_else(|| MV::Str(v.to_string())));
        }
    }
}

/// `TiffFile.metaseries_metadata` (a first page of MetaSeries software whose
/// description is `<MetaData>...</MetaData>`); None: not MetaSeries, or the XML
/// does not parse (tifffile raises).
pub fn metaseries_metadata(r: &Reader, ifd: &Ifd) -> Option<MV> {
    let d = ascii_tag(r, ifd, 270)?;
    if ascii_tag(r, ifd, 305).as_deref() != Some("MetaSeries") {
        return None;
    }
    metaseries_description(&d)
}

/// tifffile's `metaseries_description_metadata`: a page description's `<MetaData>` XML
/// parsed; None when it is none or does not parse (tifffile raises).
pub fn metaseries_description(d: &str) -> Option<MV> {
    if !d.starts_with("<MetaData>") || !d.ends_with("</MetaData>") {
        return None;
    }
    let doc = roxmltree::Document::parse_with_options(d, roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() }).ok()?;
    let mut out = Vec::new();
    ms_parse(doc.root_element(), &mut out);
    if let Some(MV::Str(s)) = out.iter().find(|(k, _)| k == "Description").map(|(_, v)| v.clone()) {
        set(&mut out, "Description", MV::Str(s.replace("&#13;&#10;", "\n")));
    }
    Some(MV::Dict(out))
}

/// The string value of an ASCII tag (tifffile's `tags.valueof`), if any.
pub fn ascii_tag(r: &Reader, ifd: &Ifd, code: u16) -> Option<String> {
    let t = tag(ifd, code)?;
    if t.dtype != 2 {
        return None;
    }
    let b = r.bytes(t, t.count as usize)?;
    match ascii(&b) {
        Value::Str(s) => Some(s),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeiss_sem_entries() {
        let raw = b"0\r\n1.1e-08\r\n786\r\nAP_IMAGE_PIXEL_SIZE\r\nImage Pixel Size = 3.722 nm\r\nAP_WIDTH\r\nWidth = 11.43 \xb5m\r\nDP_RECIPE\r\nRecipe = Idle\r\nAP_MAG\r\nMag = 10.00 K X\r\nSV_TIME\r\nTime :09:12:46\r\n";
        let e = zeiss_sem(raw);
        assert_eq!(e.len(), 5);
        assert_eq!(e[0], SemEntry { key: "AP_IMAGE_PIXEL_SIZE".into(), label: "Image Pixel Size".into(), value: "3.722".into(), unit: Some("nm".into()) });
        assert_eq!(e[1].unit.as_deref(), Some("\u{b5}m"));
        assert_eq!((e[2].value.as_str(), e[2].unit.as_deref()), ("Idle", None));
        assert_eq!((e[3].value.as_str(), e[3].unit.as_deref()), ("10.00 K X", None));
        assert_eq!((e[4].label.as_str(), e[4].value.as_str()), ("Time", "09:12:46"));
        let q = zeiss_sem_pixel_size(&e, 3072).unwrap();
        assert_eq!((q.value, q.unit), (3.722, "nanometer"));
        let q = zeiss_sem_pixel_size(&e[1..], 1024).unwrap();
        assert_eq!(q.unit, "micrometer");
        assert!((q.value - 11.43 / 1024.0).abs() < 1e-12);
        assert!(zeiss_sem_pixel_size(&e[2..], 1024).is_none());
    }

    #[test]
    fn julian() {
        // tifffile's doctest: julian_datetime(2451576, 54362783)
        assert_eq!(julian_datetime(2451576, 54362783), Some([2000, 2, 2, 15, 6, 2, 783000]));
        assert_eq!(julian_datetime(1721423, 0), None);
    }
}
