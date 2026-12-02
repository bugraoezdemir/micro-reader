//! Molecular Devices ImageXpress HCS.ai exports (`.jdce`), as micro-reader's Python reader
//! (backends/jdce.py) reads them: the `.jdce` JSON (`ImageStack`: the plate format, the
//! objective calibration, the wavelengths, the CSV plane lists) and the
//! `image_metadata_<n>.csv` rows (well, field, wavelength, timepoint, z index, the file,
//! positions); one image per field, metadata with the field's first pixel relative to
//! its well's centre (y down).

use std::path::{Path, PathBuf};

use serde_json::Value as Json;

use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::units;

use super::{keep_fields, layout, quoted, repr, row_label, Member};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

/// Python truthiness of a JSON value (`x or default`).
fn truthy(v: Option<&Json>) -> Option<&Json> {
    v.filter(|v| match v {
        Json::Null => false,
        Json::Bool(b) => *b,
        Json::Number(n) => n.as_f64() != Some(0.0),
        Json::String(s) => !s.is_empty(),
        Json::Array(a) => !a.is_empty(),
        Json::Object(o) => !o.is_empty(),
    })
}

fn text(v: Option<&Json>) -> Option<String> {
    match v? {
        Json::String(s) => Some(s.clone()),
        Json::Number(n) => Some(n.to_string()),
        Json::Bool(b) => Some(if *b { "True" } else { "False" }.into()),
        _ => None,
    }
}

fn quantity(value: Option<&Json>, unit: &str) -> Option<Quantity> {
    match value? {
        Json::Number(n) => units::quantity_of(n.as_f64()?, Some(unit), true, None),
        Json::String(s) => units::quantity(Some(s), Some(unit), true, None),
        Json::Bool(b) => units::quantity_of(*b as i64 as f64, Some(unit), true, None),
        _ => None,
    }
}

/// `_unit`: MetaXpress writes U+FFFD where "µ" belongs.
fn unit_text(v: Option<&Json>) -> String {
    text(truthy(v)).unwrap_or_else(|| "um".into()).replace(['\u{FFFD}', 'µ'], "u")
}

/// CSV rows as `csv.DictReader` gives them: (header, value) pairs.
fn csv_rows(text: &str) -> Vec<Vec<(String, Option<String>)>> {
    let mut records: Vec<Vec<String>> = Vec::new();
    let mut field = String::new();
    let mut record: Vec<String> = Vec::new();
    let mut quoted = false;
    let mut at_start = true;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if quoted {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    field.push('"');
                    chars.next();
                } else {
                    quoted = false;
                }
            } else {
                field.push(c);
            }
            continue;
        }
        match c {
            '"' if at_start => {
                quoted = true;
                at_start = false;
            }
            ',' => {
                record.push(std::mem::take(&mut field));
                at_start = true;
            }
            '\r' | '\n' => {
                if c == '\r' && chars.peek() == Some(&'\n') {
                    chars.next();
                }
                if !record.is_empty() || !field.is_empty() {
                    record.push(std::mem::take(&mut field));
                    records.push(std::mem::take(&mut record));
                }
                at_start = true;
            }
            _ => {
                field.push(c);
                at_start = false;
            }
        }
    }
    if !record.is_empty() || !field.is_empty() {
        record.push(field);
        records.push(record);
    }
    let mut it = records.into_iter();
    let Some(header) = it.next() else { return Vec::new() };
    it.map(|r| header.iter().enumerate().map(|(i, h)| (h.clone(), r.get(i).cloned())).collect()).collect()
}

type Row = Vec<(String, Option<String>)>;

fn cell<'a>(row: &'a Row, key: &str) -> Option<&'a str> {
    row.iter().find(|(k, _)| k == key).and_then(|(_, v)| v.as_deref())
}

fn float(row: &Row, key: &str) -> Option<f64> {
    units::parse_number(cell(row, key).unwrap_or(""))
}

/// One field's metadata as quantities.
#[derive(Debug, Clone, Default)]
pub struct Meta {
    pub pixel_sizes: Vec<(&'static str, Quantity)>,
    pub position: Vec<(&'static str, Quantity)>,
}

#[derive(Debug, Clone)]
pub struct Field {
    pub name: String,
    pub well: usize,
    pub field: i64,
    pub planes: Vec<((usize, usize, usize), Member)>,
    pub meta: Meta,
}

/// A channel: name, emission, excitation.
pub type Channel = (Option<String>, Option<Quantity>, Option<Quantity>);

#[derive(Debug, Clone)]
pub struct Jdce {
    pub name: String,
    pub rows: u64,
    pub columns: u64,
    pub wells: Vec<(u64, u64)>,
    pub warnings: Vec<(&'static str, String)>,
    pub shape: (usize, usize, usize),
    /// per channel of the image, in order
    pub channels: Vec<Channel>,
    pub fields: Vec<Field>,
}

pub fn open(path: &Path) -> Result<Jdce> {
    let at = quoted(path);
    let folder = std::path::absolute(path).ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default();
    let bytes = std::fs::read(path)?;
    let body = String::from_utf8_lossy(bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&bytes)).into_owned();
    let doc: Json = serde_json::from_str(&body).map_err(|e| corrupt(format!("{at}: not an ImageXpress .jdce index ({e})")))?;
    let stack = doc.get("ImageStack").ok_or_else(|| corrupt(format!("{at}: not an ImageXpress .jdce index ('ImageStack')")))?;
    let empty = Json::Object(Default::default());
    let protocol = truthy(stack.get("AutoLeadAcquisitionProtocol")).unwrap_or(&empty);
    if truthy(stack.get("LargeImage")).is_some() {
        return Err(unsupported(format!("{at}: LargeImage sets are not read yet")));
    }
    let names: Vec<String> = match truthy(stack.get("ImageMetadataFiles")).and_then(|v| v.as_array()) {
        Some(list) => list.iter().filter_map(|v| text(Some(v))).collect(),
        None => {
            let mut v: Vec<String> = std::fs::read_dir(&folder).into_iter().flatten().flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.starts_with("image_metadata_") && n.ends_with(".csv")).collect();
            v.sort();
            v
        }
    };
    let mut rows: Vec<Row> = Vec::new();
    for name in &names {
        let listed = folder.join(name);
        if !listed.is_file() {
            return Err(corrupt(format!("{at}: its plane list {} is missing", repr(name))));
        }
        let b = std::fs::read(&listed)?;
        rows.extend(csv_rows(&String::from_utf8_lossy(b.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&b))));
    }
    if rows.is_empty() {
        return Err(corrupt(format!("{at}: its plane lists name no planes")));
    }
    let whole = |row: &Row, key: &str| -> Result<i64> {
        cell(row, key).and_then(|v| v.trim().parse::<i64>().ok())
            .ok_or_else(|| corrupt(format!("{at}: a plane without a whole-number {key}")))
    };
    type Key = (i64, i64, i64);
    type Plane = (i64, i64, i64);
    type Rows = Vec<(Plane, usize, Option<Member>)>;
    type Files = Vec<(Plane, Option<Member>)>;
    let mut listed: Vec<(Key, Rows)> = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        let key = (whole(r, "Row")? - 1, whole(r, "Column")? - 1, whole(r, "Field")?);
        let plane = (whole(r, "Timepoint")?, whole(r, "Wavelength")?, whole(r, "ZIndex")?);
        let file_name = cell(r, "ImageFileName").ok_or_else(|| corrupt(format!("{at}: a plane without an ImageFileName")))?;
        let sub = cell(r, "ImageSubFolderPath").unwrap_or("");
        let file = folder.join(sub).join(file_name);
        let k = match listed.iter().position(|(k, _)| *k == key) {
            Some(k) => k,
            None => {
                listed.push((key, Vec::new()));
                listed.len() - 1
            }
        };
        if listed[k].1.iter().any(|(p, _, _)| *p == plane) {
            return Err(corrupt(format!("{at}: well row {} column {} field {}: plane ({}, {}, {}) is listed twice",
                                       key.0 + 1, key.1 + 1, key.2, plane.0, plane.1, plane.2)));
        }
        listed[k].1.push((plane, i, Some(Member { path: file, page: None })));
    }
    let sorted = |f: &dyn Fn(&Plane) -> i64| -> Vec<i64> {
        let mut v: Vec<i64> = listed.iter().flat_map(|(_, p)| p.iter().map(|(pl, _, _)| f(pl))).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let (ts, cs, zs) = (sorted(&|p| p.0), sorted(&|p| p.1), sorted(&|p| p.2));
    let mut wanted = Vec::new();
    for t in &ts {
        for c in &cs {
            for z in &zs {
                wanted.push((*t, *c, *z));
            }
        }
    }
    let files: Vec<(Key, Files)> = listed.iter().map(|(k, p)| (*k, p.iter().map(|(pl, _, m)| (*pl, m.clone())).collect())).collect();
    let (kept, missing) = keep_fields(&files, &wanted, &at, |k: &Key| format!("({}, {}, {})", k.0, k.1, k.2))?;
    let cal = truthy(protocol.get("ObjectiveCalibration")).unwrap_or(&empty);
    let unit = unit_text(cal.get("Unit"));
    let mut by_index: Vec<(Option<Json>, Channel)> = Vec::new();
    let mut z_step: Option<Json> = None;
    for wl in truthy(protocol.get("Wavelengths")).and_then(|v| v.as_array()).cloned().unwrap_or_default() {
        let em = truthy(wl.get("EmissionFilter")).cloned().unwrap_or(empty.clone());
        let ex = truthy(wl.get("ExcitationFilter")).cloned().unwrap_or(empty.clone());
        let name = text(truthy(em.get("Name"))).or_else(|| text(truthy(ex.get("Name"))));
        let wunit = |f: &Json| text(truthy(f.get("Unit"))).unwrap_or_else(|| "nm".into());
        let channel = (name, quantity(em.get("Wavelength"), &wunit(&em)), quantity(ex.get("Wavelength"), &wunit(&ex)));
        let index = wl.get("Index").cloned();
        match by_index.iter_mut().find(|(i, _)| *i == index) {
            Some(slot) => slot.1 = channel,
            None => by_index.push((index, channel)),
        }
        if z_step.is_none() {
            z_step = truthy(wl.get("ZStep")).cloned();
        }
    }
    let channels: Vec<Channel> = cs.iter().map(|c| {
        if let Some((_, ch)) = by_index.iter().find(|(i, _)| i.as_ref().and_then(|v| v.as_i64()) == Some(*c)) {
            return ch.clone();
        }
        // a channel the protocol does not list: the first plane's filter name
        let name = listed.iter().flat_map(|(_, p)| p.iter()).find(|(pl, _, _)| pl.1 == *c)
            .and_then(|(_, i, _)| cell(&rows[*i], "ExcitationEmissionFilter")).filter(|s| !s.is_empty()).map(str::to_string);
        (name, None, None)
    }).collect();
    let pixel_sizes: Vec<(&'static str, Quantity)> = [("x", "PixelWidth"), ("y", "PixelHeight")].into_iter()
        .filter_map(|(a, k)| quantity(cal.get(k), &unit).map(|q| (a, q))).collect();
    let plate = truthy(protocol.get("Plate")).unwrap_or(&empty);
    let holder = truthy(stack.get("SpecimenHolder")).unwrap_or(&empty);
    let name = text(truthy(holder.get("Barcode"))).or_else(|| text(truthy(stack.get("PlateId"))))
        .unwrap_or_else(|| folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
    let mut wells: Vec<(u64, u64)> = kept.iter().map(|((r, c, _), _)| (*r as u64, *c as u64)).collect();
    wells.sort_unstable();
    wells.dedup();
    let dim = |key: &str, fallback: u64| -> u64 {
        let v = truthy(plate.get(key)).and_then(|v| v.as_i64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))).unwrap_or(0);
        if v != 0 { v as u64 } else { fallback }
    };
    let ((rows_l, cols_l), layout_warning) = layout(dim("Rows", wells.iter().map(|w| w.0).max().unwrap() + 1),
                                                   dim("Columns", wells.iter().map(|w| w.1).max().unwrap() + 1), &wells, &at);
    let index = |p: &Plane| (ts.binary_search(&p.0).unwrap(), cs.binary_search(&p.1).unwrap(), zs.binary_search(&p.2).unwrap());
    let well_of = |k: &Key| wells.binary_search(&(k.0 as u64, k.1 as u64)).unwrap();
    let mut order: Vec<&(Key, Vec<(Plane, Member)>)> = kept.iter().collect();
    order.sort_by_key(|(k, _)| (well_of(k), k.2));
    let shape = (ts.len(), cs.len(), zs.len());
    let mut fields = Vec::new();
    for (key, planes) in order {
        let field_rows: Vec<((usize, usize, usize), &Row)> = listed.iter().find(|(k, _)| k == key).unwrap().1.iter()
            .map(|(p, i, _)| (index(p), &rows[*i])).collect();
        fields.push(Field {
            name: format!("{name} well {}{} field {}", row_label(key.0 as u64), key.1 + 1, key.2),
            well: well_of(key), field: key.2,
            planes: planes.iter().map(|(p, m)| (index(p), m.clone())).collect(),
            meta: {
                let mut m = meta(&field_rows, &pixel_sizes, z_step.as_ref(), shape);
                // the first pixel's place needs the field's size: its first plane's
                let (h, w) = super::plane_size(&planes[0].1.path)?;
                let first = field_rows.iter().find(|(p, _)| *p == (0, 0, 0)).or(field_rows.first()).map(|(_, r)| *r).unwrap();
                m.position = place(first, &m.pixel_sizes, h, w);
                m
            },
        });
    }
    let mut warnings = Vec::new();
    warnings.extend(missing.map(|w| ("missing", w)));
    warnings.extend(layout_warning.map(|w| ("layout", w)));
    Ok(Jdce { name, rows: rows_l, columns: cols_l, wells, warnings, shape, channels, fields })
}

/// `_JdceImage._read_metadata` without the shape of y and x (filled in by `place`).
fn meta(rows: &[((usize, usize, usize), &Row)], pixel: &[(&'static str, Quantity)], z_step: Option<&Json>,
        shape: (usize, usize, usize)) -> Meta {
    let get = |k: (usize, usize, usize)| rows.iter().find(|(p, _)| *p == k).map(|(_, r)| *r);
    let mut sizes: Vec<(&'static str, Quantity)> = pixel.to_vec();
    let (nt, _nc, nz) = shape;
    if nz > 1 {
        // the wavelength's ZStep, else the first two planes' PositionZUm
        let mut step: Option<f64> = match z_step {
            Some(Json::Number(n)) => n.as_f64(),
            Some(Json::String(s)) => units::parse_number(s),
            _ => None,
        };
        if z_step.is_none() {
            if let (Some(a), Some(b)) = (get((0, 0, 0)), get((0, 0, 1))) {
                if let (Some(za), Some(zb)) = (float(a, "PositionZUm"), float(b, "PositionZUm")) {
                    step = Some((zb - za).abs());
                }
            }
        }
        if let Some(q) = step.filter(|s| *s != 0.0).and_then(|s| units::quantity_of(s, Some("um"), true, None)) {
            sizes.push(("z", q));
        }
    }
    if nt > 1 {
        if let (Some(a), Some(b)) = (get((0, 0, 0)), get((1, 0, 0))) {
            if let (Some(ta), Some(tb)) = (float(a, "TimeStampSec"), float(b, "TimeStampSec")) {
                if let Some(q) = units::quantity_of(tb - ta, Some("s"), true, None) {
                    sizes.push(("t", q));
                }
            }
        }
    }
    Meta { pixel_sizes: sizes, position: Vec::new() }
}

/// The field's position (first pixel relative to the well's centre, y down; z when x / y
/// are known), for a field of `h` x `w` pixels: from its first row.
pub fn place(rows_first: &Row, sizes: &[(&'static str, Quantity)], h: i64, w: i64) -> Vec<(&'static str, Quantity)> {
    let mut out = Vec::new();
    for (axis, key, n) in [("x", "FieldOffsetPointX", w), ("y", "FieldOffsetPointY", h)] {
        let (Some(v), Some(px)) = (float(rows_first, key), sizes.iter().find(|(a, _)| *a == axis).map(|(_, q)| *q)) else { continue };
        let Some(px) = units::to(px, "micrometer") else { continue };
        if let Some(q) = units::quantity_of(v - (n - 1) as f64 / 2.0 * px.value, Some("um"), false, None) {
            out.push((axis, q));
        }
    }
    if !out.is_empty() {
        if let Some(q) = float(rows_first, "PositionZUm").and_then(|z| units::quantity_of(z, Some("um"), false, None)) {
            out.push(("z", q));
        }
    }
    out
}

impl Jdce {
    pub fn files(&self) -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = self.fields.iter().flat_map(|f| f.planes.iter().map(|(_, m)| m.path.clone())).collect();
        v.sort();
        v.dedup();
        v
    }
}
