//! PerkinElmer Opera Flex plates (`.flex`), as micro-reader's Python reader
//! (backends/flex.py) reads them: each `.flex` is a TIFF of one well's planes, described by
//! the FlexXML in its first page's tag 65200; a plate is the folder's `.flex` files, one
//! plate per `Barcode`. Each `<Image BufferNo=...>` is a page: its field (`Sublayout`), z
//! (`Stack`), time point (`Timepoint`) and channel (`ExposureNo`, `CameraRef`).

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::units;

use super::{layout, quoted, repr, row_label, Member};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

pub const FLEX_TAG: u16 = 65200;

fn local_is(n: &roxmltree::Node, name: &str) -> bool {
    n.is_element() && n.tag_name().name() == name
}

/// `_first`: the first element named `name` in `e` or below it.
fn first<'a, 'i>(e: Option<roxmltree::Node<'a, 'i>>, name: &str) -> Option<roxmltree::Node<'a, 'i>> {
    e?.descendants().find(|n| local_is(n, name))
}

/// `_text`: a direct child's stripped text.
fn text(e: Option<roxmltree::Node>, name: &str) -> Option<String> {
    e?.children().find(|c| local_is(c, name)).and_then(|c| c.text()).map(|t| t.trim().to_string())
}

/// `_whole`: a direct child's whole number, `default` when it is missing or empty.
fn whole(e: Option<roxmltree::Node>, name: &str, at: &str, default: i64) -> Result<i64> {
    match text(e, name) {
        None => Ok(default),
        Some(v) if v.is_empty() => Ok(default),
        Some(v) => v.parse::<i64>().map_err(|_| corrupt(format!("{at}: <{name}> {} is not a whole number", repr(&v)))),
    }
}

/// A page's facts: what the metadata reads of its `<Image>`.
#[derive(Debug, Clone, Default)]
pub struct Facts {
    /// child name -> (text, Unit)
    pub values: Vec<(String, Option<String>, Option<String>)>,
}

impl Facts {
    /// `_value`: a length / time in the unit its element names (metres by default).
    fn value(&self, name: &str, positive: bool) -> Option<Quantity> {
        let (_, t, u) = self.values.iter().find(|(n, _, _)| n == name)?;
        units::quantity(t.as_deref(), Some(u.as_deref().filter(|u| !u.is_empty()).unwrap_or("m")), positive, None)
    }
}

#[derive(Debug, Clone)]
struct Page {
    field: i64,
    t: i64,
    z: i64,
    channel: (i64, String),
    name: String,
    facts: Facts,
}

#[derive(Debug, Clone)]
struct Parsed {
    path: PathBuf,
    well: (i64, i64),
    barcode: String,
    rows: i64,
    columns: i64,
    /// page (BufferNo) -> its facts, in page order
    pages: Vec<(u64, Page)>,
}

fn parse(path: &Path) -> Result<Parsed> {
    let at = quoted(path);
    let (header, ifd, m) = crate::tiff::structure::open_first(path).map_err(|e| corrupt(format!("{at}: {}", e.message)))?;
    let ifd = ifd.ok_or_else(|| corrupt(format!("{at}: a .flex file without its FlexXML (tag {FLEX_TAG})")))?;
    let r = m.reader(header);
    let tag = ifd.tags.iter().find(|t| t.code == FLEX_TAG).ok_or_else(|| corrupt(format!("{at}: a .flex file without its FlexXML (tag {FLEX_TAG})")))?;
    let bytes = r.bytes(tag, tag.count as usize).ok_or_else(|| corrupt(format!("{at}: a .flex file without its FlexXML (tag {FLEX_TAG})")))?;
    let xml = String::from_utf8_lossy(&bytes).trim_matches('\0').to_string();
    let opt = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
    let doc = roxmltree::Document::parse_with_options(&xml, opt).map_err(|e| corrupt(format!("{at}: its FlexXML is not readable XML ({e})")))?;
    let root = doc.root_element();
    let plate = first(Some(root), "Plate");
    let well = first(Some(root), "Well");
    let coord = first(well, "WellCoordinate").ok_or_else(|| corrupt(format!("{at}: its FlexXML names no well (WellCoordinate)")))?;
    let num = |k: &str| coord.attribute(k).and_then(|v| v.trim().parse::<i64>().ok());
    let (row, col) = match (num("Row"), num("Col")) {
        (Some(r), Some(c)) => (r - 1, c - 1),
        _ => return Err(corrupt(format!("{at}: WellCoordinate without a whole-number Row / Col"))),
    };
    if row.min(col) < 0 {
        let attrs: Vec<String> = coord.attributes().map(|a| format!("{}: {}", repr(a.name()), repr(a.value()))).collect();
        return Err(corrupt(format!("{at}: WellCoordinate {{{}}} (they count from 1)", attrs.join(", "))));
    }
    let arrays: Vec<Option<String>> = root.descendants().filter(|n| local_is(n, "Array")).map(|a| a.attribute("Name").map(str::to_string)).collect();
    let mut pages: Vec<(u64, Page)> = Vec::new();
    for e in root.descendants().filter(|n| local_is(n, "Image") && n.attribute("BufferNo").is_some_and(|v| !v.is_empty())) {
        let page: u64 = e.attribute("BufferNo").unwrap().trim().parse().map_err(|_| corrupt(format!("{at}: a BufferNo that is not a whole number")))?;
        if pages.iter().any(|(p, _)| *p == page) {
            return Err(corrupt(format!("{at}: page {page} (BufferNo) is listed twice")));
        }
        if let Some(f) = text(Some(e), "ImageFactor").filter(|f| !f.is_empty()) {
            if units::parse_number(&f) != Some(1.0) {
                return Err(unsupported(format!("{at} page {page}: ImageFactor {f} (scaled intensities) is not read yet")));
            }
        }
        let array = arrays.get(page as usize).cloned().flatten();
        let exposure = whole(Some(e), "ExposureNo", &at, 1)?;
        let camera = text(Some(e), "CameraRef").unwrap_or_default();
        let name = text(Some(e), "ChannelName").filter(|s| !s.is_empty()).or(array).unwrap_or_else(|| format!("Exp{exposure}{camera}"));
        let facts = Facts { values: e.children().filter(|c| c.is_element())
            .map(|c| (c.tag_name().name().to_string(), c.text().map(str::to_string), c.attribute("Unit").map(str::to_string))).collect() };
        pages.push((page, Page { field: whole(Some(e), "Sublayout", &at, 1)? - 1, t: whole(Some(e), "Timepoint", &at, 1)?,
                                 z: whole(Some(e), "Stack", &at, 1)?, channel: (exposure, camera), name, facts }));
    }
    if pages.is_empty() {
        return Err(corrupt(format!("{at}: its FlexXML lists no images")));
    }
    pages.sort_by_key(|(p, _)| *p);
    Ok(Parsed { path: path.to_path_buf(), well: (row, col), barcode: text(plate, "Barcode").unwrap_or_default(),
                rows: whole(plate, "XSize", &at, 0)?, columns: whole(plate, "YSize", &at, 0)?, pages })
}

#[derive(Debug, Clone)]
pub struct Field {
    pub name: String,
    pub plate: usize,
    pub well: usize,
    pub field: i64,
    /// (t, c, z) -> (file, page)
    pub planes: Vec<((usize, usize, usize), Member)>,
    pub shape: (usize, usize, usize),
    pub names: Vec<String>,
    pub pixel_sizes: Vec<(&'static str, Quantity)>,
    pub position: Vec<(&'static str, Quantity)>,
}

#[derive(Debug, Clone)]
pub struct Plate {
    pub name: String,
    pub rows: u64,
    pub columns: u64,
    pub wells: Vec<(u64, u64)>,
}

#[derive(Debug, Clone)]
pub struct Flex {
    pub plates: Vec<Plate>,
    pub fields: Vec<Field>,
    pub warnings: Vec<(&'static str, String)>,
}

/// (rows, columns) of page `page` of the TIFF at `path`.
fn page_size(path: &Path, page: u64) -> Result<(i64, i64)> {
    let (st, m) = crate::tiff::structure::open_mapped(path)?;
    let r = m.reader(st.header);
    let ifd = st.ifds.get(page as usize).ok_or_else(|| corrupt(format!("{}: no page {page}", quoted(path))))?;
    let p = crate::tiff::page::page(&r, ifd, page as usize, false, false, false);
    Ok((p.imagelength as i64, p.imagewidth as i64))
}

pub fn open(path: &Path, multifile: bool) -> Result<Flex> {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let folder = abs.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut paths: Vec<PathBuf> = if multifile {
        std::fs::read_dir(&folder).into_iter().flatten().flatten()
            .filter(|e| e.file_type().is_ok_and(|t| t.is_file()) && e.file_name().to_string_lossy().to_lowercase().ends_with(".flex"))
            .map(|e| e.path()).collect()
    } else {
        vec![abs.clone()]
    };
    paths.sort();
    let parsed: Vec<Parsed> = paths.iter().map(|p| parse(p)).collect::<Result<_>>()?;
    let folder_name = folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut by_plate: std::collections::BTreeMap<String, Vec<&Parsed>> = Default::default();
    for f in &parsed {
        by_plate.entry(if f.barcode.is_empty() { folder_name.clone() } else { f.barcode.clone() }).or_default().push(f);
    }
    let mut plates = Vec::new();
    let mut fields = Vec::new();
    let mut warnings = Vec::new();
    for (p, (name, files)) in by_plate.iter().enumerate() {
        type Key = (i64, i64, i64);
        type Pages<'a> = Vec<(&'a Parsed, u64, &'a Page)>;
        let mut listed: Vec<(Key, Pages)> = Vec::new();
        for f in files {
            for (page, info) in &f.pages {
                let key = (f.well.0, f.well.1, info.field);
                match listed.iter_mut().find(|(k, _)| *k == key) {
                    Some(slot) => slot.1.push((f, *page, info)),
                    None => listed.push((key, vec![(f, *page, info)])),
                }
            }
        }
        let mut wells: Vec<(u64, u64)> = listed.iter().map(|((r, c, _), _)| (*r as u64, *c as u64)).collect();
        wells.sort_unstable();
        wells.dedup();
        let rows = files.iter().map(|f| f.rows).max().unwrap_or(0);
        let columns = files.iter().map(|f| f.columns).max().unwrap_or(0);
        let ((rows_l, cols_l), warning) = layout(rows.max(0) as u64, columns.max(0) as u64, &wells,
                                                 &format!("{} plate {name}", folder.to_string_lossy()));
        warnings.extend(warning.map(|w| ("layout", w)));
        plates.push(Plate { name: name.clone(), rows: rows_l, columns: cols_l, wells: wells.clone() });
        let well_of = |k: &Key| wells.binary_search(&(k.0 as u64, k.1 as u64)).unwrap();
        listed.sort_by_key(|(k, _)| (well_of(k), k.2));
        for (key, planes) in &listed {
            let (r, c, field) = *key;
            let at = format!("{} well {}{} field {field}", quoted(&planes[0].0.path), row_label(r as u64), c + 1);
            let mut ts: Vec<i64> = planes.iter().map(|(_, _, i)| i.t).collect();
            ts.sort_unstable();
            ts.dedup();
            let mut zs: Vec<i64> = planes.iter().map(|(_, _, i)| i.z).collect();
            zs.sort_unstable();
            zs.dedup();
            let mut by_exposure: Vec<&(&Parsed, u64, &Page)> = planes.iter().collect();
            by_exposure.sort_by_key(|(_, _, i)| i.channel.0);
            let (mut channels, mut names): (Vec<(i64, String)>, Vec<String>) = (Vec::new(), Vec::new());
            for (_, _, i) in by_exposure {
                if !channels.contains(&i.channel) {
                    channels.push(i.channel.clone());
                    names.push(i.name.clone());
                }
            }
            let mut grid: Vec<((usize, usize, usize), Member, &Facts)> = Vec::new();
            for (f, page, i) in planes {
                let cell = (ts.binary_search(&i.t).unwrap(), channels.iter().position(|x| *x == i.channel).unwrap(), zs.binary_search(&i.z).unwrap());
                if grid.iter().any(|(k, _, _)| *k == cell) {
                    return Err(corrupt(format!("{at}: time point {}, channel ({}, {}), z {} is listed twice", i.t, i.channel.0, repr(&i.channel.1), i.z)));
                }
                grid.push((cell, Member { path: f.path.clone(), page: Some(*page) }, &i.facts));
            }
            let n = ts.len() * channels.len() * zs.len();
            if grid.len() != n {
                return Err(unsupported(format!("{at}: {} planes do not fill its {} time points x {} channels x {} z (channels sampled differently are not read yet)",
                                               grid.len(), ts.len(), channels.len(), zs.len())));
            }
            let entry = |k: (usize, usize, usize)| grid.iter().find(|(c, _, _)| *c == k).map(|(_, _, f)| *f).unwrap();
            let first_e = entry((0, 0, 0));
            let mut sizes: Vec<(&'static str, Quantity)> = [("x", "ImageResolutionX"), ("y", "ImageResolutionY")].into_iter()
                .filter_map(|(a, k)| first_e.value(k, true).map(|q| (a, q))).collect();
            if zs.len() > 1 {
                let (a, b) = (entry((0, 0, 0)).value("PositionZ", false), entry((0, 0, 1)).value("PositionZ", false));
                let z = match (a, b) {
                    (Some(a), Some(b)) if a.unit == b.unit && b.value != a.value => units::quantity_of((b.value - a.value).abs(), Some(a.unit), true, None),
                    _ => first_e.value("ImageResolutionZ", true),
                };
                sizes.extend(z.map(|q| ("z", q)));
            }
            if ts.len() > 1 {
                for name in ["TimeOffset", "MeasurementTimeOffset"] {
                    let (a, b) = (entry((0, 0, 0)).value(name, false), entry((1, 0, 0)).value(name, false));
                    if let (Some(a), Some(b)) = (a, b) {
                        if a.unit == b.unit {
                            sizes.extend(units::quantity_of(b.value - a.value, Some(a.unit), true, None).map(|q| ("t", q)));
                            break;
                        }
                    }
                }
            }
            let first_member = &grid.iter().find(|(c, _, _)| *c == (0, 0, 0)).unwrap().1;
            let (h, w) = page_size(&first_member.path, first_member.page.unwrap())?;
            let mut position = Vec::new();
            for (axis, name, n) in [("x", "PositionX", w), ("y", "PositionY", h)] {
                let (Some(q), Some(px)) = (first_e.value(name, false), sizes.iter().find(|(a, _)| *a == axis).map(|(_, q)| *q)) else { continue };
                let Some(px) = units::to(px, q.unit) else { continue };
                if let Some(v) = units::quantity_of(q.value - (n - 1) as f64 / 2.0 * px.value, Some(q.unit), false, None) {
                    position.push((axis, v));
                }
            }
            if let Some(z) = first_e.value("PositionZ", false) {
                position.push(("z", z));
            }
            fields.push(Field {
                name: format!("{name} well {}{} field {field}", row_label(r as u64), c + 1),
                plate: p, well: well_of(key), field,
                planes: grid.iter().map(|(k, m, _)| (*k, m.clone())).collect(),
                shape: (ts.len(), channels.len(), zs.len()), names, pixel_sizes: sizes, position,
            });
        }
    }
    Ok(Flex { plates, fields, warnings })
}
