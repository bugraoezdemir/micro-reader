//! GE / Cytiva IN Cell Analyzer plates (`.xdce`, root `ImageStack`), as micro-reader's
//! Python reader (backends/incell.py) reads them: one `<Image filename=...>` per plane
//! with its `Well` (1-based `Row` / `Column` numbers) and an `Identifier` (0-based
//! `field_index`, `wave_index`, `z_index`, `time_index`); the plate, the channels and the
//! pixel size from `AutoLeadAcquisitionProtocol`. A field whose channels have different z
//! is ragged (`ragged_field`), placed by each plane's `FocusPosition`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::units;

use super::{check_times, keep_fields, layout, quoted, ragged_field, repr, row_label, FieldImage, Member, Tcz};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn int(value: Option<&str>, what: &str) -> Result<i64> {
    value.and_then(|v| v.trim().parse::<i64>().ok())
        .ok_or_else(|| corrupt(format!("InCell index: {what} is not a whole number ({})", value.map(repr).unwrap_or_else(|| "None".into()))))
}

/// A channel: name, excitation, emission.
pub type Channel = (Option<String>, Option<Quantity>, Option<Quantity>);

#[derive(Debug, Clone)]
pub struct Field {
    pub name: String,
    pub well: usize,
    pub field: i64,
    pub whole: FieldImage,
    pub parts: Vec<FieldImage>,
}

#[derive(Debug, Clone)]
pub struct InCell {
    pub name: String,
    pub rows: u64,
    pub columns: u64,
    pub wells: Vec<(u64, u64)>,
    /// (kind, text)
    pub warnings: Vec<(&'static str, String)>,
    pub first: Member,
    pub pixel_sizes: Vec<(&'static str, Quantity)>,
    /// wave index -> channel
    pub channels: Vec<(i64, Channel)>,
    pub fields: Vec<Field>,
}

fn child<'a, 'i>(n: roxmltree::Node<'a, 'i>, name: &str) -> Option<roxmltree::Node<'a, 'i>> {
    n.children().find(|c| c.is_element() && c.tag_name().name() == name)
}

pub fn open(path: &Path) -> Result<InCell> {
    let at = quoted(path);
    let data = std::fs::read(path)?;
    let text = String::from_utf8_lossy(data.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&data)).into_owned();
    let opt = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
    let doc = roxmltree::Document::parse_with_options(&text, opt).map_err(|e| corrupt(format!("{at}: not readable XML ({e})")))?;
    let root = doc.root_element();
    let proto = child(root, "AutoLeadAcquisitionProtocol");
    let plate = proto.and_then(|p| child(p, "Plate")).ok_or_else(|| corrupt(format!("{at}: no plate (AutoLeadAcquisitionProtocol/Plate)")))?;
    let rows = int(plate.attribute("rows"), "the plate's rows")?;
    let columns = int(plate.attribute("columns"), "the plate's columns")?;
    let folder = std::path::absolute(path).ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default();
    let mut pixel_sizes = Vec::new();
    if let Some(cal) = proto.and_then(|p| child(p, "ObjectiveCalibration")) {
        let unit = cal.attribute("unit").filter(|u| !u.is_empty()).unwrap_or("um");
        for (axis, key) in [("x", "pixel_width"), ("y", "pixel_height")] {
            if let Some(q) = units::quantity(cal.attribute(key), Some(unit), true, Some("um")) {
                pixel_sizes.push((axis, q));
            }
        }
    }
    let mut channels: Vec<(i64, Channel)> = Vec::new();
    if let Some(waves) = proto.and_then(|p| child(p, "Wavelengths")) {
        for w in waves.children().filter(|c| c.is_element() && c.tag_name().name() == "Wavelength") {
            let (ex, em) = (child(w, "ExcitationFilter"), child(w, "EmissionFilter"));
            let index = int(w.attribute("index"), "a wavelength index")?;
            let name = w.attribute("name").filter(|n| !n.is_empty()).map(str::to_string)
                .or_else(|| ex.and_then(|e| e.attribute("name")).map(str::to_string));
            let q = |f: Option<roxmltree::Node>| f.and_then(|f| units::quantity(f.attribute("wavelength"), Some(f.attribute("unit").filter(|u| !u.is_empty()).unwrap_or("nm")), true, None));
            let entry = (name, q(ex), q(em));
            match channels.iter_mut().find(|(i, _)| *i == index) {
                Some(slot) => slot.1 = entry,
                None => channels.push((index, entry)),
            }
        }
    }
    type Key = (i64, i64, i64);
    type Listed = Vec<(Tcz, Option<Member>)>;
    let mut listed: Vec<(Key, Listed)> = Vec::new();
    let mut focus: HashMap<Key, super::FocusMap<i64>> = HashMap::new();
    let images = child(root, "Images").map(|i| i.children().filter(|c| c.is_element() && c.tag_name().name() == "Image").collect::<Vec<_>>()).unwrap_or_default();
    for e in images {
        let ident = child(e, "Identifier");
        let well = child(e, "Well");
        let r = int(well.and_then(|w| child(w, "Row")).and_then(|n| n.attribute("number")), "a well row")? - 1;
        let c = int(well.and_then(|w| child(w, "Column")).and_then(|n| n.attribute("number")), "a well column")? - 1;
        let key = (r, c, int(ident.and_then(|i| i.attribute("field_index")), "field_index")?);
        let plane = (int(ident.and_then(|i| i.attribute("time_index")), "time_index")?,
                     int(ident.and_then(|i| i.attribute("wave_index")), "wave_index")?,
                     int(ident.and_then(|i| i.attribute("z_index")), "z_index")?);
        let file = e.attribute("filename").filter(|n| !n.is_empty()).map(|n| Member { path: folder.join(n), page: None });
        let k = match listed.iter().position(|(k, _)| *k == key) {
            Some(k) => k,
            None => {
                listed.push((key, Vec::new()));
                listed.len() - 1
            }
        };
        match listed[k].1.iter_mut().find(|(p, _)| *p == plane) {
            Some(slot) => slot.1 = file,
            None => listed[k].1.push((plane, file)),
        }
        let z = child(e, "FocusPosition").and_then(|f| f.attribute("z")).and_then(units::parse_number);
        let f = focus.entry(key).or_default();
        match f.iter_mut().find(|(p, _)| *p == plane) {
            Some(slot) => slot.1 = z,
            None => f.push((plane, z)),
        }
    }
    if listed.is_empty() {
        return Err(corrupt(format!("{at}: the InCell index lists no images")));
    }
    let mut wanted: Vec<Tcz> = listed.iter().flat_map(|(_, p)| p.iter().map(|(pl, _)| *pl)).collect();
    wanted.sort_unstable();
    wanted.dedup();
    let mut times: Vec<i64> = wanted.iter().map(|p| p.0).collect();
    times.dedup();
    check_times(&wanted, &at)?;
    let (kept, missing) = keep_fields(&listed, &wanted, &at, |k: &Key| format!("({}, {}, {})", k.0, k.1, k.2))?;
    let parts = super::z_parts(&wanted);
    let mut wells: Vec<(u64, u64)> = kept.iter().map(|((r, c, _), _)| (*r as u64, *c as u64)).collect();
    wells.sort_unstable();
    wells.dedup();
    let first = kept[0].1[0].1.clone();
    let base = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let well_of = |k: &Key| wells.binary_search(&(k.0 as u64, k.1 as u64)).unwrap();
    let mut order: Vec<&(Key, Vec<(Tcz, Member)>)> = kept.iter().collect();
    order.sort_by_key(|(k, _)| (well_of(k), k.2));
    let mut fields = Vec::new();
    for (key, files) in order {
        let (r, c, f) = *key;
        let (whole, parts) = ragged_field(files, &focus[key], &times, &parts);
        fields.push(Field { name: format!("{base} well {}{} field {f}", row_label(r as u64), c + 1), well: well_of(key), field: f, whole, parts });
    }
    let ((rows_l, cols_l), layout_warning) = layout(rows as u64, columns as u64, &wells, &at);
    let mut warnings = Vec::new();
    warnings.extend(missing.map(|w| ("missing", w)));
    warnings.extend(layout_warning.map(|w| ("layout", w)));
    Ok(InCell { name: base, rows: rows_l, columns: cols_l, wells, warnings, first, pixel_sizes, channels, fields })
}

impl InCell {
    pub fn files(&self) -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = self.fields.iter().flat_map(|f| f.whole.planes.iter().map(|(_, m)| m.path.clone())).collect();
        v.sort();
        v.dedup();
        v
    }
}
