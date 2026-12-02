//! The TIFF series kinds of tifffile (2026.11.26) no sample of ours has (Workplan MR56
//! stage 5): Olympus FluoView and SIS, NIH Image, MD Gel, EER, Argos AVS, Trestle,
//! Indica Labs, GeoTIFF and FLIMage (Mikroscan, Motic and Huron are Aperio SVS's layout:
//! `vendors::svs_like`). Only the series' structure, as in `vendors`.
//!
//! `Err(Older)` where tifffile raises: the older route reads the file, so its error is
//! tifffile's.

use super::meta::{ascii_tag, bytes2str, py_float, py_int, raw_tag, splitlines};
use super::page::Page;
use super::series::{generic_groups, has, pyramidize, squeeze, squeeze_all, Series};
use super::structure::{Reader, TiffStructure};
use super::tags::py_space;

/// The older route reads the file (tifffile raises, or the result is not ours yet).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Older;

type Found = Result<Option<Vec<Series>>, Older>;

fn one(kind: &'static str, p: &Page, name: &str) -> Series {
    let (shape, axes) = squeeze(&p.shape, p.axes);
    Series { first_only: false, truncated: false, name: name.to_string(), kind, shape, axes, dtype: p.dtype,
             pages: vec![Some(p.offset)], frames: Vec::new(), levels: Vec::new(), subifd: false,
             reduced: p.subfiletype & 1 == 1 }
}

/// A series of `pages` (their keyframe `p`) of `shape` / `axes` before squeezing.
fn of(kind: &'static str, pages: &[Page], p: &Page, shape: Vec<u64>, axes: &str, name: &str) -> Series {
    let (shape, axes) = squeeze(&shape, axes);
    Series { first_only: false, truncated: false, name: name.to_string(), kind, shape, axes, dtype: p.dtype,
             pages: pages.iter().map(|q| Some(q.offset)).collect(), frames: Vec::new(), levels: Vec::new(),
             subifd: false, reduced: p.subfiletype & 1 == 1 }
}

/// (n, *page shape) with an `I` axis, or the page's own shape for one page.
fn stacked(n: usize, p: &Page) -> (Vec<u64>, String) {
    if n == 1 {
        (p.shape.clone(), p.axes.to_string())
    } else {
        (std::iter::once(n as u64).chain(p.shape.iter().copied()).collect(), format!("I{}", p.axes))
    }
}

/// Python's `str.strip()`.
fn strip(s: &str) -> &str {
    s.trim_matches(py_space)
}

// ---------------------------------------------------------------- FluoView

/// `MM_DIMENSIONS`: a FluoView dimension name -> axis.
fn mm_axis(name: &str) -> char {
    match name.to_uppercase().as_str() {
        "X" => 'X',
        "Y" => 'Y',
        "Z" => 'Z',
        "T" | "TIME" => 'T',
        "CH" | "WAVELENGTH" => 'C',
        "XY" => 'R',
        "EVENT" => 'V',
        "EXPOSURE" => 'L',
        _ => 'Q',
    }
}

/// `series_fluoview`: the MM_Header's dimensions (last first) over every page, named
/// by its ImageName.
pub fn fluoview(r: &Reader, s: &TiffStructure, pages: &[Page]) -> Found {
    const SIZE: usize = 1454;
    let ifd = s.ifds.first().ok_or(Older)?;
    // without an MM_Header tifffile's metadata has no dimensions: it raises
    let raw = raw_tag(r, ifd, 34361).ok_or(Older)?;
    let t = ifd.tags.iter().find(|t| t.code == 34361).ok_or(Older)?;
    let b: Vec<u8> = if raw.len() >= SIZE { raw } else { r.read_at(t.value_offset, SIZE).map_err(|_| Older)? };
    if b.len() < SIZE {
        return Err(Older);
    }
    let i32_at = |o: usize| -> i32 {
        let x: [u8; 4] = b[o..o + 4].try_into().unwrap();
        if r.header.little { i32::from_le_bytes(x) } else { i32::from_be_bytes(x) }
    };
    let name = bytes2str(&b[3..260]);
    let mut axes = String::new();
    let mut shape = Vec::new();
    for k in (0..10).rev() {
        let at = 284 + k * 100;
        let dim = strip(&bytes2str(&b[at..at + 16])).to_string();
        let size = i32_at(at + 16);
        if size < 0 {
            return Err(Older);
        }
        axes.push(mm_axis(&dim));
        shape.push(size as u64);
    }
    let p = pages.first().ok_or(Older)?;
    Ok(Some(vec![of("fluoview", pages, p, shape, &axes, &name)]))
}

/// One MM_Header dimension: name, size, origin, resolution, unit.
pub type MmDimension = (String, i32, f64, f64, String);

/// The MM_Header's dimension records (tifffile's `MM_DIMENSION`: name, size, origin,
/// resolution, unit), first to last; None without a whole MM_Header.
pub fn fluoview_dimensions(r: &Reader, ifd: &super::structure::Ifd) -> Option<Vec<MmDimension>> {
    const SIZE: usize = 1454;
    let raw = raw_tag(r, ifd, 34361)?;
    let t = ifd.tags.iter().find(|t| t.code == 34361)?;
    let b: Vec<u8> = if raw.len() >= SIZE { raw } else { r.read_at(t.value_offset, SIZE).ok()? };
    if b.len() < SIZE {
        return None;
    }
    let f64_at = |o: usize| -> f64 {
        let x: [u8; 8] = b[o..o + 8].try_into().unwrap();
        if r.header.little { f64::from_le_bytes(x) } else { f64::from_be_bytes(x) }
    };
    let i32_at = |o: usize| -> i32 {
        let x: [u8; 4] = b[o..o + 4].try_into().unwrap();
        if r.header.little { i32::from_le_bytes(x) } else { i32::from_be_bytes(x) }
    };
    Some((0..10).map(|k| {
        let at = 284 + k * 100;
        (strip(&bytes2str(&b[at..at + 16])).to_string(), i32_at(at + 16), f64_at(at + 20), f64_at(at + 28),
         strip(&bytes2str(&b[at + 36..at + 100])).to_string())
    }).collect())
}

// ---------------------------------------------------------------- Olympus SIS

/// A value of tifffile's `astype` (int, float, bool, else the text).
#[derive(Debug, Clone, PartialEq)]
enum PV {
    None,
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    List(Vec<PV>),
}

impl PV {
    /// Python's `bool(value)`.
    fn truth(&self) -> bool {
        match self {
            PV::None => false,
            PV::Int(i) => *i != 0,
            PV::Float(f) => *f != 0.0,
            PV::Bool(b) => *b,
            PV::Str(s) => !s.is_empty(),
            PV::List(l) => !l.is_empty(),
        }
    }
}

/// `astype(value)`: int, float, `asbool` ('true' / 'false'), else the text.
fn astype(v: &str) -> PV {
    if let Some(i) = py_int(v) {
        return PV::Int(i);
    }
    if let Some(f) = py_float(v) {
        return PV::Float(f);
    }
    match strip(v).to_lowercase().as_str() {
        "true" => PV::Bool(true),
        "false" => PV::Bool(false),
        _ => PV::Str(v.to_string()),
    }
}

/// `olympus_ini_metadata`'s (axes, shape) of an OlympusINI text: Ok(None) where it
/// fails in a way `read_sis_ini` catches (the INI then adds nothing), Err where the
/// failure reaches tifffile's caller.
fn sis_ini(text: &str) -> Result<Option<(String, Vec<u64>)>, Older> {
    // what the INI must have for the end of the parse not to raise (caught): a [Z]
    // and a [Time] section after [Dimension], and Z and Time among the dimensions
    let mut sections: Vec<String> = Vec::new();
    let mut dimension: Option<Vec<(String, PV)>> = None;
    let mut zpos = false;
    let mut tpos = false;
    let mut name = String::new();
    let mut bands: Option<usize> = None;
    let mut iband: i64 = 0;
    let mut asd: Option<usize> = None;
    for line in splitlines(text) {
        let line = strip(line);
        if line.is_empty() || line.starts_with(';') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            name = line[1..line.len() - 1].to_string();
            sections.push(name.clone());
            match name.as_str() {
                "Dimension" => dimension = Some(Vec::new()),
                "ASD" => asd = Some(0),
                "Z" => zpos = dimension.is_some(),
                "Time" => tpos = dimension.is_some(),
                "Band" => {
                    let Some(d) = &dimension else { return Ok(None) };       // KeyError
                    match d.iter().rev().find(|(k, _)| k == "Band") {
                        None => return Ok(None),                               // KeyError
                        Some((_, PV::Int(n))) if *n >= 0 => bands = Some(*n as usize),
                        Some((_, PV::Bool(b))) => bands = Some(usize::from(*b)),
                        Some((_, PV::Int(_))) => bands = Some(0),
                        _ => return Err(Older),                                   // TypeError
                    }
                    iband = 0;
                }
                _ => {}
            }
            continue;
        }
        let Some((key, value)) = line.split_once('=') else { return Ok(None) };   // ValueError
        let key = strip(key).to_string();
        let value = if strip(value).is_empty() {
            PV::None
        } else if value.contains(',') {
            PV::List(value.split(',').map(astype).collect())
        } else {
            astype(value)
        };
        match name.as_str() {
            "Dimension" => dimension.as_mut().unwrap().push((key, value)),
            "ASD" => {
                if key == "Count" {
                    match value {
                        PV::Int(n) => asd = Some(n.max(0) as usize),
                        PV::Bool(b) => asd = Some(usize::from(b)),
                        _ => return Err(Older),
                    }
                } else {
                    // keyindex: the list must hold the entry
                    let i = key.len() - key.trim_end_matches(|c: char| c.is_ascii_digit()).len();
                    let index = if i == 0 { 0 } else { key[key.len() - i..].parse::<i64>().map_err(|_| Older)? - 1 };
                    let n = asd.unwrap_or(0) as i64;
                    if index >= n || index < -n {
                        return Err(Older);                                        // IndexError
                    }
                }
            }
            "Band" => {
                let n = bands.unwrap_or(0) as i64;
                if key.starts_with("LUT") {
                    // bands[iband]['LUT'] gets struct.pack('<I', value)
                    let packs = matches!(value, PV::Bool(_)) || matches!(value, PV::Int(v) if (0..=u32::MAX as i64).contains(&v));
                    if iband >= n || iband < -n || !packs {
                        return Err(Older);
                    }
                } else {
                    let i = key.len() - key.trim_end_matches(|c: char| c.is_ascii_digit()).len();
                    iband = if i == 0 { 0 } else { key[key.len() - i..].parse::<i64>().map_err(|_| Older)? - 1 };
                    if iband >= n || iband < -n {
                        return Err(Older);
                    }
                }
            }
            _ => {}
        }
    }
    let Some(dims) = dimension else {
        // no [Dimension]: result['Z']['ZPos'] raises KeyError (caught)
        return Ok(None);
    };
    // the axes and shape (before the KeyErrors below): sizes > 1
    let mut axes = String::new();
    let mut shape = Vec::new();
    for (key, v) in &dims {
        let size = match v {
            PV::Int(i) => *i,
            PV::Bool(b) => i64::from(*b),
            // a float size, or text: not ours (a TypeError, or a float in the shape)
            _ => return Err(Older),
        };
        if size > 1 {
            let letter = if key == "Band" {
                'C'
            } else {
                key.chars().next().ok_or(Older)?.to_uppercase().next().unwrap_or('Q')
            };
            axes.push(letter);
            shape.push(size as u64);
        }
    }
    let has_dim = |k: &str| dims.iter().any(|(d, _)| d == k);
    if !(zpos && has_dim("Z") && tpos && has_dim("Time")) {
        return Ok(None);                                                   // KeyError, caught
    }
    Ok(Some((axes, shape)))
}

/// `read_sis`: the name of an OlympusSIS record (None: not one).
fn sis_record(r: &Reader, s: &TiffStructure) -> Option<String> {
    let ifd = s.ifds.first()?;
    let t = ifd.tags.iter().find(|t| t.code == 33560)?;
    let b = match &t.raw {
        Some(x) if x.len() >= 60 => x.to_vec(),
        _ => r.read_at(t.value_offset, 60).ok()?,
    };
    if b.len() < 60 || &b[..4] != b"SIS0" {
        return None;
    }
    Some(bytes2str(&b[26..58]))
}

/// `series_sis`: the INI's dimensions over every page (else every page as `I`),
/// named by the SIS record.
pub fn sis(r: &Reader, s: &TiffStructure, pages: &[Page]) -> Found {
    let ifd = s.ifds.first().ok_or(Older)?;
    let ini = match ifd.tags.iter().find(|t| t.code == 33471) {
        Some(t) => {
            let b = r.bytes(t, t.count as usize).ok_or(Older)?;
            let b = &b[..b.iter().position(|&c| c == 0).unwrap_or(b.len())];
            // bytes2str: UTF-8, else cp1252; undecodable text is caught (no INI)
            match std::str::from_utf8(b).ok().map(str::to_string).or_else(|| super::tags::cp1252(b)) {
                Some(text) => sis_ini(&text)?,
                None => None,
            }
        }
        None => None,
    };
    let name = sis_record(r, s);
    if ini.is_none() && name.is_none() {
        return Ok(None);
    }
    let p = pages.first().ok_or(Older)?;
    let (shape, axes) = match ini {
        Some((axes, mut shape)) => {
            shape.extend(p.shape.iter().copied());
            (shape, format!("{axes}{}", p.axes))
        }
        None => (std::iter::once(pages.len() as u64).chain(p.shape.iter().copied()).collect(), format!("I{}", p.axes)),
    };
    Ok(Some(vec![of("sis", pages, p, shape, &axes, &name.unwrap_or_default())]))
}

// ---------------------------------------------------------------- NIH, MD Gel

/// `series_nih`: `series_uniform` over every page, of kind "nih".
pub fn nih(pages: &[Page]) -> Found {
    let p = pages.first().ok_or(Older)?;
    let (shape, axes) = stacked(pages.len(), p);
    Ok(Some(vec![of("nih", pages, p, shape, &axes, "")]))
}

/// MD Gel's scaled values (`mdgel_metadata`, MDFileTag 2 or 128): (square, ScalePixel
/// numerator, denominator); None for values as stored. Err where tifffile raises (no
/// usable ScalePixel).
pub fn mdgel_values(r: &Reader, s: &TiffStructure) -> Result<Option<(bool, u64, u64)>, Older> {
    let first = s.ifds.first().ok_or(Older)?;
    let ifd = if has(first, 33445) { first } else { s.ifds.get(1).filter(|i| has(i, 33445)).ok_or(Older)? };
    let t = ifd.tags.iter().find(|t| t.code == 33445).ok_or(Older)?;
    let tag = if t.count == 1 { r.uints(t).ok().and_then(|v| v.first().copied()) } else { None };
    let square = match tag {
        Some(2) => true,
        Some(128) => false,
        _ => return Ok(None),
    };
    // ScalePixel[0] / ScalePixel[1]: a RATIONAL's numerator and denominator, or two
    // unsigned values
    let sp = ifd.tags.iter().find(|t| t.code == 33446).ok_or(Older)?;
    let (n, d) = match sp.dtype {
        5 => {
            let b = raw_tag(r, ifd, 33446).ok_or(Older)?;
            if b.len() < 8 {
                return Err(Older);
            }
            (r.u32(&b[..4]) as u64, r.u32(&b[4..8]) as u64)
        }
        1 | 3 | 4 | 16 if sp.count >= 2 => {
            let v = r.uints(sp).map_err(|_| Older)?;
            (v[0], v[1])
        }
        _ => return Err(Older),
    };
    if d == 0 {
        return Err(Older);                                     // ZeroDivisionError
    }
    Ok(Some((square, n, d)))
}

/// `series_mdgel`: the first page; scaled values (MDFileTag 2 or 128) as float32, the
/// measured values (Workplan MR-18).
pub fn mdgel(r: &Reader, s: &TiffStructure, pages: &[Page]) -> Found {
    let scaled = mdgel_values(r, s)?;
    let p = pages.first().ok_or(Older)?;
    let mut x = one("mdgel", p, "");
    if scaled.is_some() {
        x.dtype = Some("float32");
    }
    Ok(Some(vec![x]))
}

// ---------------------------------------------------------------- EER

/// `series_eer`: the frames from the first compressed page on ("frames"), then an
/// uncompressed first page ("integrated").
pub fn eer(pages: &[Page]) -> Found {
    let p0 = pages.first().ok_or(Older)?;
    let mut integrated = Vec::new();
    let mut at = 0;
    if p0.compression == 1 {
        if pages.len() < 2 {
            return Ok(None);
        }
        integrated.push(one("eer", p0, "integrated"));
        at = 1;
    }
    let p = &pages[at];
    if !matches!(p.compression, 65000..=65002) {
        return Ok(if integrated.is_empty() { None } else { Some(integrated) });
    }
    let frames = &pages[at..];
    let (shape, axes) = stacked(frames.len(), p);
    let mut out = vec![of("eer", frames, p, shape, &axes, "frames")];
    out.extend(integrated);
    Ok(Some(out))
}

// ---------------------------------------------------------------- AVS, Trestle

/// `series_avs`: the generic series, the first of kind "avs" with Z for I ("Baseline"
/// when it has levels), a second and third "Map" and "Macro".
pub fn avs(r: &Reader, s: &TiffStructure, pages: &[Page], flags: (bool, bool, bool)) -> Found {
    let mut found = generic_groups(r, s, pages, flags, false);
    if found.is_empty() {
        return Ok(None);
    }
    pyramidize(&mut found, false);
    let three = found.len() == 3;
    let s0 = &mut found[0];
    s0.kind = "avs";
    if s0.axes.starts_with('I') {
        s0.axes.replace_range(..1, "Z");
    }
    if !s0.levels.is_empty() {
        s0.name = "Baseline".into();
    }
    if three {
        for (x, name) in found[1..].iter_mut().zip(["Map", "Macro"]) {
            x.name = name.into();
            x.kind = "avs";
        }
    }
    squeeze_all(&mut found);
    Ok(Some(found))
}

/// `series_trestle`: the first page, every later tiled page a level of it.
pub fn trestle(pages: &[Page]) -> Found {
    let p0 = pages.first().ok_or(Older)?;
    let mut base = one("trestle", p0, "Baseline");
    for p in &pages[1..] {
        if p.tilewidth > 0 {
            base.levels.push(one("trestle", p, "Resolution"));
        }
    }
    Ok(Some(vec![base]))
}

// ---------------------------------------------------------------- Indica Labs

/// `series_indica`: the XML's levels (`image/pixels/dimension`: level, channel, IFD),
/// each the pages of its channels; the first is the baseline, the others its levels.
pub fn indica(pages: &[Page]) -> Found {
    let p0 = pages.first().ok_or(Older)?;
    let text = p0.description.as_str();
    // ElementTree refuses a text with an encoding declaration (ValueError)
    if strip(text).starts_with("<?xml") && text.split("?>").next().is_some_and(|d| d.contains("encoding")) {
        return Err(Older);
    }
    let Ok(doc) = roxmltree::Document::parse(text) else { return Ok(None) };
    let named = |n: roxmltree::Node, name: &str| n.is_element() && n.tag_name().namespace().is_none() && n.tag_name().name() == name;
    let mut levels: std::collections::BTreeMap<i64, std::collections::BTreeMap<i64, i64>> = Default::default();
    let root = doc.root_element();
    for image in root.children().filter(|n| named(*n, "image")) {
        for px in image.children().filter(|n| named(*n, "pixels")) {
            for dim in px.children().filter(|n| named(*n, "dimension")) {
                let get = |k: &str| dim.attribute(k).and_then(py_int);
                if let (Some(lv), Some(ch), Some(ifd)) = (get("level"), get("channel"), get("ifd")) {
                    levels.entry(lv).or_default().insert(ch, ifd);
                }
            }
        }
    }
    if levels.is_empty() {
        return Ok(None);
    }
    let n = pages.len() as i64;
    let mut all = Vec::new();
    for (i, (lv, chans)) in levels.iter().enumerate() {
        let mut list = Vec::new();
        for ifd in chans.values() {
            // TiffPages: a negative index wraps (key %= len), one past the end raises
            let k = if *ifd < 0 { ifd.rem_euclid(n.max(1)) } else { *ifd };
            if n == 0 || k >= n {
                return Err(Older);                                                // IndexError
            }
            list.push(pages[k as usize].clone());
        }
        let first = &list[0];
        let (shape, axes) = if list.len() > 1 {
            (vec![list.len() as u64, first.imagelength, first.imagewidth], "CYX")
        } else {
            (vec![first.imagelength, first.imagewidth], "YX")
        };
        let name = if i == 0 { "Baseline".to_string() } else { format!("Level {lv}") };
        all.push(of("indica", &list, first, shape, axes, &name));
    }
    let mut base = all.remove(0);
    base.levels = all;
    Ok(Some(vec![base]))
}

// ---------------------------------------------------------------- GeoTIFF

/// GDAL's structural metadata says the IFDs come before the data (a Cloud Optimized
/// GeoTIFF: its overviews are reduced images).
fn cog(r: &Reader) -> bool {
    let at = if r.header.big { 16 } else { 8 };
    let Ok(head) = r.read_at(at, 43) else { return false };
    let Ok(head) = std::str::from_utf8(&head) else { return false };
    let Some(rest) = head.strip_prefix("GDAL_STRUCTURAL_METADATA_SIZE=") else { return false };
    let Some(size) = py_int(&rest.chars().take(6).collect::<String>()) else { return false };
    if size < 0 {
        return false;
    }
    let Ok(body) = r.read_at(at + 43, size as usize) else { return false };
    let Ok(body) = std::str::from_utf8(&body) else { return false };
    let mut layout = None;
    for line in splitlines(body) {
        if let Some((k, v)) = line.split_once('=') {
            if strip(k) == "LAYOUT" {
                layout = Some(strip(v).to_string());
            }
        }
    }
    layout.as_deref() == Some("IFDS_BEFORE_DATA")
}

/// `series_geotiff`: with a valid GeoKeyDirectory (version 1), the generic grouping of
/// every page and SubIFD with data, of kind "geotiff", pyramid levels among reduced
/// images only in a COG.
pub fn geotiff(r: &Reader, s: &TiffStructure, pages: &[Page], flags: (bool, bool, bool)) -> Found {
    let ifd = s.ifds.first().ok_or(Older)?;
    let t = ifd.tags.iter().find(|t| t.code == 34735).ok_or(Older)?;
    if !matches!(t.dtype, 1 | 3 | 4 | 16) {
        return Err(Older);                                     // not ours to read
    }
    let keys = r.uints(t).map_err(|_| Older)?;
    if t.count >= 2 && keys.len() >= 2 && keys[0] != 1 {
        return Ok(None);                                    // "invalid GeoKeyDirectoryTag"
    }
    // geotiff_tags raises: one value (a scalar), fewer than 4, tie points not in sixes,
    // a transformation not of 16
    let count = |code: u16| ifd.tags.iter().find(|t| t.code == code).map(|t| t.count);
    if keys.len() < 4 || t.count < 2 || count(33922).is_some_and(|n| n % 6 != 0)
        || count(34264).is_some_and(|n| n != 16) {
        return Err(Older);
    }
    // a key of one value read from a tag that has none there (IndexError)
    for k in 0..keys[3] as usize {
        let Some(e) = keys.get(4 + k * 4..8 + k * 4) else { break };
        let (tagid, n, offset) = (e[1], e[2], e[3]);
        if tagid != 0 && n == 1 {
            if let Some(len) = count(tagid as u16) {
                if offset >= len {
                    return Err(Older);
                }
            }
        }
    }
    let mut flat = generic_groups(r, s, pages, flags, true);
    for x in flat.iter_mut() {
        x.kind = "geotiff";
    }
    pyramidize(&mut flat, cog(r));
    squeeze_all(&mut flat);
    Ok(if flat.is_empty() { None } else { Some(flat) })
}

// ---------------------------------------------------------------- FLIMage

/// `flimage_description_metadata`'s `parse_value`.
fn flim_value(v: &str) -> PV {
    let v = strip(v);
    if v.is_empty() {
        return PV::None;
    }
    if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
        return PV::Str(v[1..v.len() - 1].to_string());
    }
    if v.starts_with('[') && v.ends_with(']') {
        let inner = strip(&v[1..v.len() - 1]);
        if inner.is_empty() {
            return PV::List(Vec::new());
        }
        return PV::List(inner.split(',').map(flim_value).collect());
    }
    astype(v)
}

/// `series_flimage`: each page a linearised block of channels, lines, pixels and time
/// bins, shaped as the description's format says when its sizes fit the page.
pub fn flimage(pages: &[Page]) -> Found {
    let p0 = pages.first().ok_or(Older)?;
    let mut meta: std::collections::HashMap<String, PV> = Default::default();
    for raw in splitlines(&p0.description) {
        let mut line = strip(raw);
        if line.is_empty() || !line.contains('=') {
            continue;
        }
        if line.ends_with(';') {
            line = &line[..line.len() - 1];
        }
        let (k, v) = line.split_once('=').unwrap();
        meta.insert(strip(k).to_string(), flim_value(v));
    }
    // `_int`: int(value), else the default (a float to infinity raises: not ours)
    let int = |k: &str, default: i64| -> Result<i64, Older> {
        Ok(match meta.get(k) {
            None => default,
            Some(PV::Int(i)) => *i,
            Some(PV::Bool(b)) => i64::from(*b),
            Some(PV::Float(f)) if f.is_nan() => default,
            Some(PV::Float(f)) if f.is_infinite() => return Err(Older),
            Some(PV::Float(f)) => f.trunc() as i64,
            Some(PV::Str(s)) => py_int(s).unwrap_or(default),
            Some(_) => default,
        })
    };
    let bools = |v: Option<&PV>, n: usize| -> Vec<bool> {
        let mut out: Vec<bool> = match v {
            Some(PV::List(l)) => l.iter().map(PV::truth).collect(),
            None | Some(PV::None) => Vec::new(),
            Some(x) => vec![x.truth()],
        };
        if out.len() < n {
            out.resize(n, true);
        }
        out.truncate(n);
        out
    };
    let width = int("State.Acq.pixelsPerLine", 0)?;
    let height = int("State.Acq.linesPerFrame", 0)?;
    let nch = int("State.Acq.nChannels", 1)?.max(1) as usize;
    let ndata = int("State.Spc.spcData.n_dataPoint", 1)?.max(1);
    let acquired = bools(meta.get("State.Acq.acquisition"), nch);
    let flim = match meta.get("State.Acq.acqFLIMA") {
        None | Some(PV::None) => match meta.get("State.Acq.acqFLIM") {
            None => vec![true; nch],
            x => bools(x, nch),
        },
        x => bools(x, nch),
    };
    let save = bools(meta.get("SaveChannels"), nch);
    let ntime: Vec<i64> = (0..nch).map(|i| {
        if !save[i] { 0 } else if acquired[i] && flim[i] { ndata } else if acquired[i] { 1 } else { 0 }
    }).collect();
    let format = match meta.get("Format") {
        Some(PV::Str(s)) => s.as_str(),
        _ => "",
    };
    let mut nfastz = int("State.Acq.FastZ_nSlices", 1)?;
    if !meta.get("State.Acq.fastZScan").is_some_and(PV::truth) || nfastz < 1 {
        nfastz = 1;
    }
    let mut found: Option<(Vec<u64>, &str)> = None;
    if width > 0 && height > 0 {
        let positive: Vec<i64> = ntime.iter().copied().filter(|&t| t > 0).collect();
        if !positive.is_empty() && positive.iter().all(|&t| t == positive[0]) {
            let channels = positive.len() as i128;
            let per_plane = width as i128 * height as i128 * ntime.iter().map(|&t| t as i128).sum::<i128>();
            let elems: i128 = p0.shape.iter().map(|&x| x as i128).product();
            let zlinear = format == "ZLinear" && nfastz > 1;
            let expected = if zlinear { per_plane * nfastz as i128 } else { per_plane };
            if expected > 0 && elems == expected && channels > 0 {
                let (c, h, w, t, z) = (channels as u64, height as u64, width as u64, positive[0] as u64, nfastz as u64);
                found = Some(if zlinear {
                    (vec![z, c, h, w, t], "ZCYXH")
                } else if format == "ChTime_YX" {
                    (vec![h, w, c, t], "YXCH")
                } else if format == "ChYX_Time" {
                    (vec![t, c, h, w], "HCYX")
                } else {
                    (vec![c, h, w, t], "CYXH")
                });
            }
        }
    }
    let (shape, axes) = match found {
        Some((base, axes)) if pages.len() > 1 => {
            (std::iter::once(pages.len() as u64).chain(base).collect(), format!("I{axes}"))
        }
        Some((base, axes)) => (base, axes.to_string()),
        None => stacked(pages.len(), p0),
    };
    Ok(Some(vec![of("flimage", pages, p0, shape, &axes, "")]))
}

/// The Make tag of the first page starts with "Huron " (tifffile's `is_huron`).
pub fn is_huron(r: &Reader, s: &TiffStructure) -> bool {
    s.ifds.first().and_then(|i| ascii_tag(r, i, 271)).is_some_and(|m| m.starts_with("Huron "))
}
