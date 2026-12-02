//! Yokogawa CellVoyager plates (CV7000 / CV8000), as micro-reader's Python reader
//! (backends/cv7000.py) reads them: `MeasurementDetail.mrf` (the plate, the camera
//! channels, the settings file), `MeasurementData.mlf` (one `MeasurementRecord` per
//! plane), the settings file `.mes` (channel names, colours, light sources, filters).
//! Elements and attributes are matched by the BTS namespace or by local name, never by
//! prefix; numbers may use a decimal comma.
//!
//! - A channel is an (action, camera channel, timeline) key; the settings file's timelines
//!   are merged as Bio-Formats merges them (each timeline's timepoints counted from its own
//!   first; a plane a second timeline images with the same channel and timepoint becomes a
//!   channel of its own).
//! - Fields with actions of different z are ragged (`ragged_field`), placed by each
//!   record's `Z`.

// the records' tuples follow the Python reader's; naming each would not make them clearer
#![allow(clippy::type_complexity)]

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::units;

use super::{check_times, keep_fields, layout, quoted, ragged_field, repr, row_label, z_parts, FieldImage, FocusMap, Member};

pub const BTS: &str = "http://www.yokogawa.co.jp/BTS/BTSSchema/1.0";
pub const DETAIL: &str = "MeasurementDetail.mrf";
pub const DATA: &str = "MeasurementData.mlf";
pub const DEFAULT_TARGET: &str = "Microscope Image";

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

/// `_a`: attribute `name` in the BTS namespace (any prefix), else unprefixed.
fn attr<'a>(e: roxmltree::Node<'a, '_>, name: &str) -> Option<&'a str> {
    e.attributes().find(|a| a.name() == name && a.namespace() == Some(BTS)).map(|a| a.value())
        .or_else(|| e.attributes().find(|a| a.name() == name && a.namespace().is_none()).map(|a| a.value()))
}

/// The element's attributes as Python prints `e.attrib`.
fn attrib(e: roxmltree::Node) -> String {
    let items: Vec<String> = e.attributes().map(|a| {
        let k = match a.namespace() {
            Some(ns) => format!("{{{ns}}}{}", a.name()),
            None => a.name().to_string(),
        };
        format!("{}: {}", repr(&k), repr(a.value()))
    }).collect();
    format!("{{{}}}", items.join(", "))
}

/// `_number`: a decimal comma made a point.
fn number(v: &str) -> String {
    if v.matches(',').count() == 1 && !v.contains('.') { v.replace(',', ".") } else { v.to_string() }
}

fn int(e: roxmltree::Node, name: &str) -> Result<i64> {
    attr(e, name).and_then(|v| v.trim().parse::<i64>().ok())
        .ok_or_else(|| corrupt(format!("CV7000 record without a whole-number {name}: {}", attrib(e))))
}

fn float(e: roxmltree::Node, name: &str) -> Option<f64> {
    units::parse_number(&number(attr(e, name)?))
}

fn local_is(n: &roxmltree::Node, name: &str) -> bool {
    n.is_element() && n.tag_name().name() == name
}

fn read_xml(path: &Path) -> Result<String> {
    if !path.is_file() {
        return Err(corrupt(format!("{} is missing: a CV7000 measurement needs it", quoted(path))));
    }
    let b = std::fs::read(path)?;
    if b.starts_with(&[0xFF, 0xFE]) {
        let units: Vec<u16> = b[2..].as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        return Ok(String::from_utf16_lossy(&units));
    }
    Ok(String::from_utf8_lossy(b.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&b)).into_owned())
}

fn parse<'a>(text: &'a str, path: &Path) -> Result<roxmltree::Document<'a>> {
    let opt = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
    roxmltree::Document::parse_with_options(text, opt).map_err(|e| corrupt(format!("{}: not readable XML ({e})", quoted(path))))
}

/// Python's `datetime.fromisoformat` as microseconds since 1970 (UTC when the time names
/// its offset), or None.
pub fn iso_micros(v: &str) -> Option<i64> {
    let v = v.trim();
    let (date, rest) = if v.len() > 10 && matches!(v.as_bytes()[10], b'T' | b' ') { (&v[..10], &v[11..]) } else { (v, "") };
    let d: Vec<&str> = date.split('-').collect();
    if d.len() != 3 || d[0].len() != 4 || d[1].len() != 2 || d[2].len() != 2 {
        return None;
    }
    let (y, mo, day): (i64, i64, i64) = (d[0].parse().ok()?, d[1].parse().ok()?, d[2].parse().ok()?);
    if !(1..=12).contains(&mo) || !(1..=31).contains(&day) {
        return None;
    }
    // the time and its offset
    let (time, offset) = match rest.find(['+', '-', 'Z']) {
        Some(k) => (&rest[..k], &rest[k..]),
        None => (rest, ""),
    };
    let mut secs = 0i64;
    let mut micros = 0i64;
    if !time.is_empty() {
        let (hms, frac) = match time.split_once(['.', ',']) {
            Some((a, b)) => (a, b),
            None => (time, ""),
        };
        let t: Vec<&str> = hms.split(':').collect();
        let h: i64 = t.first()?.parse().ok()?;
        let mi: i64 = t.get(1).map_or(Some(0), |s| s.parse().ok())?;
        let s: i64 = t.get(2).map_or(Some(0), |s| s.parse().ok())?;
        if h > 23 || mi > 59 || s > 59 || t.len() > 3 {
            return None;
        }
        secs = h * 3600 + mi * 60 + s;
        if !frac.is_empty() {
            if !frac.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let six: String = frac.chars().chain(std::iter::repeat('0')).take(6).collect();
            micros = six.parse().ok()?;
        }
    }
    let off = match offset {
        "" => 0,
        "Z" => 0,
        o => {
            let sign = if o.starts_with('-') { -1 } else { 1 };
            let body = o[1..].replace(':', "");
            if body.len() < 4 {
                return None;
            }
            sign * (body[..2].parse::<i64>().ok()? * 3600 + body[2..4].parse::<i64>().ok()? * 60)
        }
    };
    // days since 1970-01-01 (proleptic Gregorian)
    let (yy, mm) = if mo <= 2 { (y - 1, mo + 9) } else { (y, mo - 3) };
    let era = yy.div_euclid(400);
    let yoe = yy - era * 400;
    let doy = (153 * mm + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    Some(((days * 86400 + secs - off) * 1_000_000) + micros)
}

/// A channel key: (action, camera channel, timeline that added it; 0 for the first).
pub type Key = (i64, i64, i64);

/// A record's stage position and time: X, Y, Z (um), time (us since 1970).
pub type Rec = (Option<f64>, Option<f64>, Option<f64>, Option<i64>);

/// A channel's description: name, colour, excitation, emission.
pub type Channel = (Option<String>, Option<String>, Option<Quantity>, Option<Quantity>);

#[derive(Debug, Clone)]
pub struct Image {
    pub image: FieldImage<Key>,
    pub pixel_sizes: Vec<(&'static str, Quantity)>,
    pub position: Vec<(&'static str, Quantity)>,
    /// per channel of the image
    pub channels: Vec<Channel>,
}

#[derive(Debug, Clone)]
pub struct Field {
    pub name: String,
    pub well: usize,
    pub field: i64,
    pub whole: Image,
    pub parts: Vec<Image>,
}

#[derive(Debug, Clone)]
pub struct Cv {
    pub name: String,
    pub rows: u64,
    pub columns: u64,
    pub wells: Vec<(u64, u64)>,
    pub warnings: Vec<(&'static str, String)>,
    pub first: Member,
    pub shape_hint: Option<(i64, i64)>,
    pub fields: Vec<Field>,
    pub folder: PathBuf,
}

/// `_channels`: (Ch, k) -> channel from the settings file (.mes); empty when it is missing.
fn settings_channels(mes: &Path) -> Result<Vec<((i64, usize), Channel)>> {
    if !mes.is_file() {
        return Ok(Vec::new());
    }
    let text = read_xml(mes)?;
    let doc = parse(&text, mes)?;
    let mut lights: Vec<(Option<String>, Option<f64>)> = Vec::new();
    for e in doc.descendants().filter(|n| local_is(n, "LightSource")) {
        let name = attr(e, "Name").map(str::to_string);
        let w = float(e, "WaveLength");
        match lights.iter_mut().find(|(n, _)| *n == name) {
            Some(slot) => slot.1 = w,
            None => lights.push((name, w)),
        }
    }
    let mut out: Vec<((i64, usize), Channel)> = Vec::new();
    let mut fallback: Vec<((i64, usize), (Option<String>, Option<String>))> = Vec::new();
    let mut seen: Vec<(i64, usize)> = Vec::new();
    for e in doc.descendants().filter(|n| local_is(n, "Channel")) {
        if attr(e, "Ch").is_none() {
            continue;
        }
        let light = e.children().find(|c| local_is(c, "LightSourceName")).and_then(|c| c.text()).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        let ex = light.as_ref().and_then(|l| lights.iter().find(|(n, _)| n.as_deref() == Some(l))).and_then(|(_, w)| *w);
        let band = attr(e, "Acquisition").unwrap_or("").to_uppercase();
        let em = if band.starts_with("BP") && band.contains('/') {
            units::quantity(Some(band[2..].split('/').next().unwrap()), Some("nm"), true, None)
        } else {
            None
        };
        let ch = int(e, "Ch")?;
        let k = match seen.iter_mut().find(|(c, _)| *c == ch) {
            Some(slot) => {
                slot.1 += 1;
                slot.1 - 1
            }
            None => {
                seen.push((ch, 1));
                0
            }
        };
        let key = (ch, k);
        let mut name = attr(e, "Target").unwrap_or("").trim().to_string();
        if name.is_empty() || name == DEFAULT_TARGET {
            fallback.push((key, (light.clone(), attr(e, "Acquisition").map(str::to_string))));
            name = light.clone().unwrap_or_default();
        }
        let channel = ((!name.is_empty()).then_some(name), units::color_hex(attr(e, "Color")),
                       ex.filter(|x| *x != 0.0).and_then(|x| units::quantity_of(x, Some("nm"), true, None)), em);
        match out.iter_mut().find(|(k2, _)| *k2 == key) {
            Some(slot) => slot.1 = channel,
            None => out.push((key, channel)),
        }
    }
    let used: Vec<String> = fallback.iter().filter_map(|(_, (l, _))| l.clone()).collect();
    for (key, (light, band)) in &fallback {
        if let (Some(light), Some(band)) = (light, band) {
            if !band.is_empty() && used.iter().filter(|u| *u == light).count() > 1 {
                if let Some(slot) = out.iter_mut().find(|(k, _)| k == key) {
                    slot.1.0 = Some(format!("{light} {band}"));
                }
            }
        }
    }
    Ok(out)
}

pub fn open(path: &Path) -> Result<Cv> {
    let at = quoted(path);
    let folder = std::path::absolute(path).ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default();
    let detail_path = folder.join(DETAIL);
    let data_path = folder.join(DATA);
    let detail_text = read_xml(&detail_path)?;
    let detail = parse(&detail_text, &detail_path)?;
    let data_text = read_xml(&data_path)?;
    let data = parse(&data_text, &data_path)?;
    let droot = detail.root_element();
    let (rows, columns) = (int(droot, "RowCount")?, int(droot, "ColumnCount")?);
    let sample = droot.children().find(|c| local_is(c, "MeasurementSamplePlate"));
    let plate_name = sample.and_then(|s| attr(s, "Name")).filter(|n| !n.is_empty()).map(str::to_string)
        .unwrap_or_else(|| folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
    let mut cameras: Vec<(i64, roxmltree::Node)> = Vec::new();
    for e in droot.children().filter(|c| local_is(c, "MeasurementChannel")) {
        let ch = int(e, "Ch")?;
        match cameras.iter_mut().find(|(c, _)| *c == ch) {
            Some(slot) => slot.1 = e,
            None => cameras.push((ch, e)),
        }
    }
    let camera = |ch: i64| cameras.iter().find(|(c, _)| *c == ch).map(|(_, e)| *e);
    let names = match attr(droot, "MeasurementSettingFileName").filter(|s| !s.is_empty()) {
        Some(s) => settings_channels(&folder.join(s))?,
        None => Vec::new(),
    };
    // every IMG record: (timeline, (row, col, field), (TimePoint, (action, ch), z), file, rec)
    type FieldKey = (i64, i64, i64);
    let mut found: Vec<(i64, FieldKey, (i64, (i64, i64), i64), Option<PathBuf>, Rec)> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    for e in data.root_element().children().filter(|c| local_is(c, "MeasurementRecord")) {
        match attr(e, "Type") {
            Some("ERR") => {
                errors.push(e.text().unwrap_or("").trim().to_string());
                continue;
            }
            Some("IMG") => {}
            _ => continue,
        }
        let timeline = if attr(e, "TimelineIndex").is_some() { int(e, "TimelineIndex")? } else { 1 };
        let key = (int(e, "Row")? - 1, int(e, "Column")? - 1, int(e, "FieldIndex")?);
        let plane = (int(e, "TimePoint")?, (int(e, "ActionIndex")?, int(e, "Ch")?), int(e, "ZIndex")?);
        let name = e.text().unwrap_or("").trim().to_string();
        let file = (!name.is_empty()).then(|| folder.join(&name));
        let rec = (float(e, "X"), float(e, "Y"), float(e, "Z"), attr(e, "Time").filter(|t| !t.is_empty()).and_then(iso_micros));
        found.push((timeline, key, plane, file, rec));
    }
    // each timeline's timepoints ranked from its own first
    let mut ranks: Vec<(i64, Vec<i64>)> = Vec::new();
    for (timeline, _, (tp, _, _), _, _) in &found {
        match ranks.iter_mut().find(|(l, _)| l == timeline) {
            Some(slot) => {
                if !slot.1.contains(tp) {
                    slot.1.push(*tp);
                }
            }
            None => ranks.push((*timeline, vec![*tp])),
        }
    }
    for (_, tps) in &mut ranks {
        tps.sort_unstable();
    }
    let rank = |line: i64, tp: i64| ranks.iter().find(|(l, _)| *l == line).unwrap().1.binary_search(&tp).unwrap() as i64;
    type Plane = (i64, Key, i64);
    let mut listed: Vec<(FieldKey, Vec<(Plane, Option<Member>)>)> = Vec::new();
    let mut records: Vec<(FieldKey, Vec<(Plane, Rec)>)> = Vec::new();
    // by hash: a plate lists thousands of fields and planes (a CV8000 plate of 2304
    // fields opened twice as slowly as the Python reader with these as linear searches)
    let mut owner: std::collections::HashMap<(FieldKey, Plane), i64> = std::collections::HashMap::new();
    let mut field_at: std::collections::HashMap<FieldKey, usize> = std::collections::HashMap::new();
    for (timeline, key, (tp, (action, ch), z), file, rec) in &found {
        let mut plane: Plane = (rank(*timeline, *tp), (*action, *ch, 0), *z);
        let k = match field_at.get(key) {
            Some(&k) => k,
            None => {
                field_at.insert(*key, listed.len());
                listed.push((*key, Vec::new()));
                records.push((*key, Vec::new()));
                listed.len() - 1
            }
        };
        let member = file.clone().map(|p| Member { path: p, page: None });
        let present = |f: &Vec<(Plane, Option<Member>)>, p: &Plane| f.iter().find(|(q, _)| q == p).map(|(_, m)| m.clone());
        if let Some(prev) = present(&listed[k].1, &plane) {
            let own = owner.get(&(*key, plane)).copied();
            if own != Some(*timeline) && prev != member {
                plane = (plane.0, (*action, *ch, *timeline), *z);
            }
        }
        if let Some(prev) = present(&listed[k].1, &plane) {
            if prev.as_ref().is_some_and(|m| m.path.is_file()) {
                continue;
            }
        }
        match listed[k].1.iter_mut().find(|(q, _)| *q == plane) {
            Some(slot) => slot.1 = member,
            None => listed[k].1.push((plane, member)),
        }
        owner.insert((*key, plane), *timeline);
        match records[k].1.iter_mut().find(|(q, _)| *q == plane) {
            Some(slot) => slot.1 = *rec,
            None => records[k].1.push((plane, *rec)),
        }
    }
    if listed.is_empty() {
        return Err(corrupt(format!("{at}: the measurement lists no images")));
    }
    let mut warnings: Vec<(&'static str, String)> = Vec::new();
    if !errors.is_empty() {
        warnings.push(("user", format!("{at}: the instrument logged {} error{} (e.g. {})", errors.len(),
                                       if errors.len() == 1 { "" } else { "s" }, repr(&errors[0]))));
    }
    let mut wanted: Vec<Plane> = listed.iter().flat_map(|(_, p)| p.iter().map(|(pl, _)| *pl)).collect();
    wanted.sort();
    wanted.dedup();
    let mut times: Vec<i64> = wanted.iter().map(|p| p.0).collect();
    times.dedup();
    check_times(&wanted, &at)?;
    let mut used: Vec<i64> = wanted.iter().map(|p| p.1 .1).collect();
    used.sort_unstable();
    used.dedup();
    let mut sizes: Vec<(Option<u64>, Option<u64>, Option<String>, Option<String>)> = Vec::new();
    for ch in &used {
        if let Some(c) = camera(*ch) {
            let s = (float(c, "HorizontalPixelDimension").map(f64::to_bits), float(c, "VerticalPixelDimension").map(f64::to_bits),
                     attr(c, "HorizontalPixels").map(str::to_string), attr(c, "VerticalPixels").map(str::to_string));
            if !sizes.contains(&s) {
                sizes.push(s);
            }
        }
    }
    if sizes.len() > 1 {
        return Err(unsupported(format!("{at}: channels with different pixel or image sizes are not read yet")));
    }
    let (kept, missing) = keep_fields(&listed, &wanted, &at, |k: &FieldKey| format!("({}, {}, {})", k.0, k.1, k.2)).map_err(|e| e.before(&warnings))?;
    let parts = z_parts(&wanted);
    let first = kept[0].1[0].1.clone();
    let cam = camera(used[0]);
    let shape_hint = match cam {
        Some(c) if attr(c, "VerticalPixels").is_some_and(|v| !v.is_empty()) && attr(c, "HorizontalPixels").is_some_and(|v| !v.is_empty()) =>
            Some((int(c, "VerticalPixels")?, int(c, "HorizontalPixels")?)),
        _ => None,
    };
    let pixel_sizes: Vec<(&'static str, Quantity)> = match cam {
        None => Vec::new(),
        Some(c) => [("x", "HorizontalPixelDimension"), ("y", "VerticalPixelDimension")].into_iter()
            .filter_map(|(a, k)| float(c, k).and_then(|v| units::quantity_of(v, Some("micrometer"), true, None)).map(|q| (a, q))).collect(),
    };
    let mut wells: Vec<(u64, u64)> = kept.iter().map(|((r, c, _), _)| (*r as u64, *c as u64)).collect();
    wells.sort_unstable();
    wells.dedup();
    let ((rows_l, cols_l), layout_warning) = layout(rows as u64, columns as u64, &wells, &at);
    warnings.extend(missing.map(|w| ("missing", w)));
    warnings.extend(layout_warning.map(|w| ("layout", w)));
    let well_of = |k: &FieldKey| wells.binary_search(&(k.0 as u64, k.1 as u64)).unwrap();
    let mut order: Vec<&(FieldKey, Vec<(Plane, Member)>)> = kept.iter().collect();
    order.sort_by_key(|(k, _)| (well_of(k), k.2));
    let mut fields = Vec::new();
    // the plane TIFFs' size is the caller's (the first member's); positions need it
    let (h, w) = match shape_hint {
        Some(s) => s,
        None => super::plane_size(&first.path)?,
    };
    for (key, files) in order {
        let recs = &records[field_at[key]].1;
        let z_at: FocusMap<Key> = recs.iter().map(|(p, r)| (*p, r.2)).collect();
        let (whole, parts_img) = ragged_field(files, &z_at, &times, &parts);
        let describe = |img: FieldImage<Key>| -> Image {
            let mut sizes = pixel_sizes.clone();
            if let Some(dz) = img.dz.filter(|d| *d != 0.0) {
                if let Some(q) = units::quantity_of(dz, Some("micrometer"), true, None) {
                    sizes.push(("z", q));
                }
            }
            let record = |t: i64, k: &Key| -> Option<&Rec> {
                let mut v: Vec<&(Plane, Rec)> = recs.iter().filter(|((tt, kk, _), _)| *tt == t && kk == k).collect();
                v.sort_by_key(|a| a.0);
                v.first().map(|(_, r)| r)
            };
            if times.len() > 1 {
                if let (Some(a), Some(b)) = (record(times[0], &img.channels[0]), record(times[1], &img.channels[0])) {
                    if let (Some(ta), Some(tb)) = (a.3, b.3) {
                        if let Some(q) = units::quantity_of((tb - ta) as f64 / 1e6, Some("second"), true, None) {
                            sizes.push(("t", q));
                        }
                    }
                }
            }
            let mut position = Vec::new();
            if let Some(first_rec) = record(times[0], &img.channels[0]) {
                for (axis, value, sign, n) in [("x", first_rec.0, 1.0, w), ("y", first_rec.1, -1.0, h)] {
                    let (Some(v), Some(px)) = (value, sizes.iter().find(|(a, _)| *a == axis).map(|(_, q)| *q)) else { continue };
                    let Some(px) = units::to(px, "micrometer") else { continue };
                    if let Some(q) = units::quantity_of(sign * v - (n - 1) as f64 / 2.0 * px.value, Some("micrometer"), false, None) {
                        position.push((axis, q));
                    }
                }
                let mut planes: Vec<(Key, usize)> = Vec::new();
                for ((tt, kk, _), _) in recs.iter() {
                    if *tt == times[0] {
                        match planes.iter_mut().find(|(k, _)| k == kk) {
                            Some(slot) => slot.1 += 1,
                            None => planes.push((*kk, 1)),
                        }
                    }
                }
                let count = |k: &Key| planes.iter().find(|(x, _)| x == k).map_or(0, |(_, n)| *n);
                let deepest = img.channels.iter().fold(&img.channels[0], |best, k| if count(k) > count(best) { k } else { best });
                if let Some(z) = record(times[0], deepest).and_then(|r| r.2) {
                    if let Some(q) = units::quantity_of(z, Some("micrometer"), false, None) {
                        position.push(("z", q));
                    }
                }
            }
            let channels = img.channels.iter().map(|(act, ch, run)| {
                let base = names.iter().find(|(k, _)| *k == (*ch, (*act - 1).max(0) as usize) && *act >= 1)
                    .or_else(|| names.iter().find(|(k, _)| *k == (*ch, 0))).map(|(_, c)| c.clone())
                    .unwrap_or((Some(format!("Action {act}, Ch {ch}")), None, None, None));
                if *run != 0 {
                    let named = base.0.clone().unwrap_or_else(|| format!("Action {act}, Ch {ch}"));
                    (Some(format!("{named} (timeline {run})")), base.1, base.2, base.3)
                } else {
                    base
                }
            }).collect();
            Image { image: img, pixel_sizes: sizes, position, channels }
        };
        fields.push(Field {
            name: format!("{plate_name} well {}{} field {}", row_label(key.0 as u64), key.1 + 1, key.2 - 1),
            well: well_of(key), field: key.2 - 1,
            whole: describe(whole), parts: parts_img.into_iter().map(describe).collect(),
        });
    }
    Ok(Cv { name: plate_name, rows: rows_l, columns: cols_l, wells, warnings, first, shape_hint, fields, folder })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times() {
        let a = iso_micros("2017-08-22T14:47:26.582+09:00").unwrap();
        let b = iso_micros("2017-08-22T14:47:28.082+09:00").unwrap();
        assert_eq!(b - a, 1_500_000);
        assert_eq!(iso_micros("1970-01-01T00:00:00"), Some(0));
        assert_eq!(iso_micros("bad"), None);
    }
}
