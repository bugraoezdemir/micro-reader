//! PerkinElmer / Revvity Harmony plates (Operetta, Opera Phenix) and Columbus exports, as
//! micro-reader's Python reader (backends/harmony.py) reads them: an index file
//! (`Images/Index.idx.xml`) listing one `<Image>` per plane -- its file (`URL`, with a
//! `BufferNo` the page of a multi-page TIFF), well (1-based `Row` / `Col`), `FieldID`,
//! `PlaneID`, `TimepointID`, `ChannelID`.
//!
//! - One image per field, axes `t c z y x` in the order of the IDs; indices plate 0,
//!   acquisition 0, well (the wells with images, row then column), field `FieldID - 1`.
//! - Harmony 5.2 / 6 keep what a channel's planes share once in `Maps/Map/Entry`; each
//!   `<Image>` takes the entries of its channel it lacks.
//! - Metadata: pixel sizes and the z step between planes calibrated by the channel's
//!   `OrientationMatrix` (as in Harmony's stitched images), the t step, channel names and
//!   wavelengths, and the field's first pixel relative to its well's centre (y flipped).

use std::collections::hash_map::Entry as Slot;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::units;

use super::{keep_fields, layout, quoted, row_label, Member};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

/// One child of an `<Image>`: its text and its `Unit` / `BufferNo` attributes, borrowed
/// from the parsed index (which lists every plane: hundreds of thousands in a plate).
#[derive(Debug, Clone, Copy)]
struct Child<'a> {
    name: &'a str,
    text: Option<&'a str>,
    unit: Option<&'a str>,
    buffer: Option<&'a str>,
}

/// An `<Image>`, with what the Maps give its channel (`inherited`): a child it lacks is
/// looked up there.
#[derive(Debug, Default)]
struct Entry<'a, 'm> {
    children: Vec<Child<'a>>,
    inherited: &'m [Child<'a>],
}

impl<'a> Entry<'a, '_> {
    fn find(&self, name: &str) -> Option<&Child<'a>> {
        self.children.iter().find(|c| c.name == name).or_else(|| self.inherited.iter().find(|c| c.name == name))
    }

    /// `_text`: the stripped text, or None.
    fn text(&self, name: &str) -> Option<&'a str> {
        self.find(name).and_then(|c| c.text).map(str::trim)
    }

    fn int(&self, name: &str) -> Result<i64> {
        self.text(name).and_then(|v| v.parse::<i64>().ok())
            .ok_or_else(|| corrupt(format!("Harmony index: an <Image> without a whole-number <{name}>")))
    }

    /// `_value`: a length / time / wavelength with its `Unit`.
    fn value(&self, name: &str, positive: bool) -> Option<Quantity> {
        let c = self.find(name)?;
        units::quantity(c.text, c.unit, positive, None)
    }
}

fn elements<'a, 'i>(n: roxmltree::Node<'a, 'i>, name: &'a str) -> impl Iterator<Item = roxmltree::Node<'a, 'i>> + 'a {
    n.children().filter(move |c| c.is_element() && c.tag_name().name() == name)
}

/// `root.findall("{*}a/{*}b/...")`.
fn path<'a, 'i>(root: roxmltree::Node<'a, 'i>, names: &[&'a str]) -> Vec<roxmltree::Node<'a, 'i>> {
    let mut nodes = vec![root];
    for name in names {
        nodes = nodes.into_iter().flat_map(|n| elements(n, name).collect::<Vec<_>>()).collect();
    }
    nodes
}

fn child_of<'a, 'i: 'a>(n: roxmltree::Node<'a, 'i>) -> Child<'a> {
    Child { name: n.tag_name().name(), text: n.text(), unit: n.attribute("Unit"), buffer: n.attribute("BufferNo") }
}

/// Field metadata, as quantities.
#[derive(Debug, Clone, Default)]
pub struct Meta {
    pub pixel_sizes: Vec<(&'static str, Quantity)>,
    pub position: Vec<(&'static str, Quantity)>,
    /// the position of each timepoint's first plane, as `position` is the field's
    /// (issue #40, point 6: autofocus moves z from one timepoint to the next); empty
    /// when no timepoint lies elsewhere
    pub timepoints: Vec<Vec<(&'static str, Quantity)>>,
    /// name, emission, excitation
    pub channels: Vec<(Option<String>, Option<Quantity>, Option<Quantity>)>,
}

#[derive(Debug, Clone)]
pub struct Field {
    pub name: String,
    pub well: usize,
    pub field: i64,
    /// (t, c, z) indices -> file
    pub planes: Vec<((usize, usize, usize), Member)>,
    pub meta: Meta,
}

#[derive(Debug, Clone)]
pub struct Harmony {
    pub format: String,
    pub pages: bool,
    pub plate_name: String,
    pub rows: u64,
    pub columns: u64,
    /// the wells with images: (row, column)
    pub wells: Vec<(u64, u64)>,
    /// (kind: "missing" or "layout", text)
    pub warnings: Vec<(&'static str, String)>,
    /// t, c, z, y, x
    pub shape: (usize, usize, usize, i64, i64),
    pub first: Member,
    pub fields: Vec<Field>,
}

/// The index's text, a UTF-8 byte order mark kept (`open` skips it): valid UTF-8 is not
/// copied (an index can be over half a gigabyte).
fn decode(data: Vec<u8>) -> String {
    if data.starts_with(&[0xFF, 0xFE]) {
        let units: Vec<u16> = data[2..].as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        return String::from_utf16_lossy(&units);
    }
    String::from_utf8(data).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

/// `_measurement_name`: the folder above `Images`, or the folder itself.
fn measurement_name(folder: &Path) -> String {
    let mut f = folder.to_path_buf();
    if f.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase() == "images") {
        f = f.parent().map(Path::to_path_buf).unwrap_or_default();
    }
    f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

type Plane = (i64, i64, i64);
type Key = (i64, i64, i64);
/// A field's listed planes and their files (None: no usable URL).
type Listed = Vec<(Plane, Option<Member>)>;

/// `_entry(t, c, z)`: the first listed plane (by position) matching.
fn entry_at<'e, 'a, 'm>(entries: &[((usize, usize, usize), &'e Entry<'a, 'm>)], t: Option<usize>, c: Option<usize>,
                        z: Option<usize>) -> Option<&'e Entry<'a, 'm>> {
    entries.iter().find(|((tt, cc, zz), _)| t.is_none_or(|v| v == *tt) && c.is_none_or(|v| v == *cc) && z.is_none_or(|v| v == *zz))
        .map(|(_, e)| *e)
}

fn step(entries: &[((usize, usize, usize), &Entry<'_, '_>)], name: &str, a: (usize, usize, usize), b: (usize, usize, usize), absolute: bool) -> Option<Quantity> {
    let qa = entry_at(entries, Some(a.0), Some(a.1), Some(a.2))?.value(name, false)?;
    let qb = entry_at(entries, Some(b.0), Some(b.1), Some(b.2))?.value(name, false)?;
    if qa.unit != qb.unit {
        return None;
    }
    let d = qb.value - qa.value;
    units::quantity_of(if absolute { d.abs() } else { d }, Some(qa.unit), true, None)
}

pub fn open(path: &Path, columbus: bool) -> Result<Harmony> {
    let at = quoted(path);
    let text = decode(std::fs::read(path)?);
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let opt = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
    let doc = roxmltree::Document::parse_with_options(text, opt).map_err(|e| corrupt(format!("{at}: not readable XML ({e})")))?;
    let root = doc.root_element();
    // Maps: what a channel's planes share (the first value of each name)
    let mut per_channel: Vec<(Option<&str>, Vec<Child>)> = Vec::new();
    for entry in path_of(root, &["Maps", "Map", "Entry"]) {
        let id = entry.attribute("ChannelID");
        let k = match per_channel.iter().position(|(c, _)| *c == id) {
            Some(k) => k,
            None => {
                per_channel.push((id, Vec::new()));
                per_channel.len() - 1
            }
        };
        for c in entry.children().filter(|c| c.is_element()) {
            let child = child_of(c);
            if !per_channel[k].1.iter().any(|x| x.name == child.name) {
                per_channel[k].1.push(child);
            }
        }
    }
    let images: Vec<Entry> = path_of(root, &["Images", "Image"]).into_iter().map(|e| {
        let mut entry = Entry { children: e.children().filter(|c| c.is_element()).map(child_of).collect(), inherited: &[] };
        if !per_channel.is_empty() {
            let ch = entry.text("ChannelID");
            if let Some((_, values)) = per_channel.iter().find(|(id, _)| *id == ch) {
                entry.inherited = values;
            }
        }
        entry
    }).collect();
    let format = if columbus {
        "columbus".to_string()
    } else {
        let ns = root.tag_name().namespace().unwrap_or("");
        let version = ns.rsplit('/').next().unwrap_or("");
        format!("harmony-{}", version.replace("Harmony", "").to_lowercase())
    };
    let pages = path_of(root, &["Images", "Image", "URL"]).iter().any(|u| u.attribute("BufferNo").is_some());
    let plates = path_of(root, &["Plates", "Plate"]);
    if plates.len() != 1 {
        return Err(unsupported(format!("{at}: {} plates in one Harmony index; micro-reader reads one plate per index file for now", plates.len())));
    }
    let plate = Entry { children: plates[0].children().filter(|c| c.is_element()).map(child_of).collect(), inherited: &[] };
    let (rows, columns) = (plate.int("PlateRows")?, plate.int("PlateColumns")?);
    let folder = std::path::absolute(path).ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default();
    // the planes listed per field, in index order
    let mut listed: Vec<(Key, Vec<(Plane, usize)>)> = Vec::new();
    // where each field is in `listed`, and each plane in its field's list
    let mut field_at: HashMap<Key, usize> = HashMap::new();
    let mut plane_at: HashMap<(Key, Plane), usize> = HashMap::new();
    let mut flims: Vec<Option<&str>> = Vec::new();
    for (i, e) in images.iter().enumerate() {
        let key = (e.int("Row")? - 1, e.int("Col")? - 1, e.int("FieldID")?);
        let plane = (e.int("TimepointID")?, e.int("ChannelID")?, e.int("PlaneID")?);
        let k = *field_at.entry(key).or_insert_with(|| {
            listed.push((key, Vec::new()));
            listed.len() - 1
        });
        match plane_at.entry((key, plane)) {
            Slot::Occupied(at) => listed[k].1[*at.get()].1 = i,
            Slot::Vacant(at) => {
                at.insert(listed[k].1.len());
                listed[k].1.push((plane, i));
            }
        }
        let f = e.text("FlimID");
        if !flims.contains(&f) {
            flims.push(f);
        }
    }
    if flims.len() > 1 {
        return Err(unsupported(format!("{at}: FLIM plates (several FlimID) are not read yet")));
    }
    if listed.is_empty() {
        return Err(corrupt(format!("{at}: the Harmony index lists no images")));
    }
    let sorted = |f: &dyn Fn(&Plane) -> i64| -> Vec<i64> {
        let mut v: Vec<i64> = listed.iter().flat_map(|(_, p)| p.iter().map(|(pl, _)| f(pl))).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let (tps, chs, pls) = (sorted(&|p| p.0), sorted(&|p| p.1), sorted(&|p| p.2));
    let mut wanted: Vec<Plane> = Vec::with_capacity(tps.len() * chs.len() * pls.len());
    for t in &tps {
        for c in &chs {
            for z in &pls {
                wanted.push((*t, *c, *z));
            }
        }
    }
    let url = |e: &Entry| -> Result<Option<Member>> {
        let Some(u) = e.text("URL").filter(|u| !u.is_empty()) else { return Ok(None) };
        let p = folder.join(u);
        if !pages {
            return Ok(Some(Member { path: p, page: None }));
        }
        let b = e.find("URL").and_then(|c| c.buffer).filter(|s| !s.is_empty());
        let page = match b {
            None => 0,
            Some(s) => s.trim().parse::<u64>().map_err(|_| corrupt(format!("{at}: a URL BufferNo is not a whole number")))?,
        };
        Ok(Some(Member { path: p, page: Some(page) }))
    };
    let fields: Vec<(Key, Listed)> = listed.iter().map(|(k, planes)| {
        Ok((*k, planes.iter().map(|(p, i)| Ok((*p, url(&images[*i])?))).collect::<Result<Vec<_>>>()?))
    }).collect::<Result<_>>()?;
    let (kept, missing_warning) = keep_fields(&fields, &wanted, &at, |k: &Key| format!("({}, {}, {})", k.0, k.1, k.2))?;
    let mut wells_rc: Vec<(u64, u64)> = kept.iter().map(|((r, c, _), _)| (*r as u64, *c as u64)).collect();
    wells_rc.sort_unstable();
    wells_rc.dedup();
    let first_key = kept[0].0;
    let first_plane = kept[0].1[0].0;
    let first_listed = &listed[field_at[&first_key]].1;
    let first_e = &images[first_listed.iter().find(|(p, _)| *p == first_plane).unwrap().1];
    let shape_yx = (first_e.int("ImageSizeY")?, first_e.int("ImageSizeX")?);
    let first = kept[0].1[0].1.clone();
    let shape = (tps.len(), chs.len(), pls.len(), shape_yx.0, shape_yx.1);
    let index = |p: &Plane| (tps.binary_search(&p.0).unwrap(), chs.binary_search(&p.1).unwrap(), pls.binary_search(&p.2).unwrap());
    let plate_name = plate.text("Name").filter(|s| !s.is_empty())
        .or_else(|| plate.text("PlateID").filter(|s| !s.is_empty()))
        .map_or_else(|| measurement_name(&folder), str::to_string);
    let base = if plate_name.is_empty() { path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default() } else { plate_name.clone() };
    let ((rows_l, cols_l), layout_warning) = layout(rows as u64, columns as u64, &wells_rc, &at);
    let mut warnings: Vec<(&'static str, String)> = Vec::new();
    warnings.extend(missing_warning.map(|w| ("missing", w)));
    warnings.extend(layout_warning.map(|w| ("layout", w)));
    let mut order: Vec<&(Key, Vec<(Plane, Member)>)> = kept.iter().collect();
    let well_of = |k: &Key| wells_rc.binary_search(&(k.0 as u64, k.1 as u64)).unwrap();
    order.sort_by_key(|(k, _)| (well_of(k), k.2));
    let mut out = Vec::new();
    for (key, planes) in order {
        let (r, c, f) = *key;
        let entries: Vec<((usize, usize, usize), &Entry)> = {
            let mut v: Vec<((usize, usize, usize), &Entry)> = listed[field_at[key]].1.iter()
                .map(|(p, i)| (index(p), &images[*i])).collect();
            v.sort_by_key(|(p, _)| *p);
            v
        };
        let meta = field_meta(&entries, shape);
        out.push(Field {
            name: format!("{base} well {}{} field {}", row_label(r as u64), c + 1, f - 1),
            well: well_of(key), field: f - 1,
            planes: planes.iter().map(|(p, m)| (index(p), m.clone())).collect(), meta,
        });
    }
    Ok(Harmony { format, pages, plate_name, rows: rows_l, columns: cols_l, wells: wells_rc, warnings, shape, first, fields: out })
}

fn path_of<'a, 'i>(root: roxmltree::Node<'a, 'i>, names: &[&'a str]) -> Vec<roxmltree::Node<'a, 'i>> {
    path(root, names)
}

/// `_calibration`: how much the channel's `OrientationMatrix` stretches x, y and z -- the
/// length of each of the first three columns (the absolute diagonal for Harmony's
/// `[[sx,0,0,tx],[0,sy,0,ty],[0,0,sz,tz]]`); 1 for every axis without a readable matrix.
fn calibration(e: &Entry<'_, '_>) -> [f64; 3] {
    let none = [1.0; 3];
    let Some(text) = e.text("OrientationMatrix") else { return none };
    let Ok(serde_json::Value::Array(rows)) = serde_json::from_str::<serde_json::Value>(text) else { return none };
    let cell = |i: usize, j: usize| rows.get(i)?.as_array()?.get(j)?.as_f64();
    let mut s = none;
    for (j, v) in s.iter_mut().enumerate() {
        let Some(col) = (0..3).map(|i| cell(i, j)).collect::<Option<Vec<f64>>>() else { return none };
        *v = col.iter().map(|c| c * c).sum::<f64>().sqrt();
        if !v.is_finite() || *v <= 0.0 {
            return none;
        }
    }
    s
}

fn scaled(q: Option<Quantity>, by: f64) -> Option<Quantity> {
    q.and_then(|q| units::quantity_of(q.value * by, Some(q.unit), true, None))
}

/// `_HarmonyImage._read_metadata`.
fn field_meta(entries: &[((usize, usize, usize), &Entry<'_, '_>)], shape: (usize, usize, usize, i64, i64)) -> Meta {
    let mut meta = Meta::default();
    let Some(first) = entry_at(entries, None, None, None) else { return meta };
    let (nt, nc, nz, h, w) = shape;
    // pixel sizes calibrated by the OrientationMatrix, as Harmony's stitched images have them
    let [sx, sy, sz] = calibration(first);
    let mut sizes: Vec<(&'static str, Option<Quantity>)> = vec![("x", scaled(first.value("ImageResolutionX", true), sx)),
                                                                 ("y", scaled(first.value("ImageResolutionY", true), sy))];
    if nz > 1 {
        sizes.push(("z", scaled(step(entries, "PositionZ", (0, 0, 0), (0, 0, 1), true), sz)));
    }
    if nt > 1 {
        sizes.push(("t", step(entries, "MeasurementTimeOffset", (0, 0, 0), (1, 0, 0), false)));
    }
    for c in 0..nc {
        meta.channels.push(match entry_at(entries, None, Some(c), None) {
            None => (None, None, None),
            Some(e) => (e.text("ChannelName").filter(|s| !s.is_empty()).map(str::to_string), e.value("MainEmissionWavelength", true),
                        e.value("MainExcitationWavelength", true)),
        });
    }
    meta.position = field_position(first, entry_at(entries, Some(0), Some(0), Some(0)).unwrap_or(first), &sizes, h, w);
    // each timepoint's: its first plane's x and y, its plane (c 0, z 0)'s z
    if nt > 1 {
        let timepoints: Vec<Vec<(&'static str, Quantity)>> = (0..nt).map(|t| match entry_at(entries, Some(t), None, None) {
            None => Vec::new(),
            Some(e) => field_position(e, entry_at(entries, Some(t), Some(0), Some(0)).unwrap_or(e), &sizes, h, w),
        }).collect();
        if timepoints.iter().any(|p| !p.is_empty() && *p != meta.position) {
            meta.timepoints = timepoints;
        }
    }
    meta.pixel_sizes = sizes.into_iter().filter_map(|(a, q)| q.map(|q| (a, q))).collect();
    meta
}

/// `_HarmonyImage._field_position`: the centre of the first pixel of the field whose
/// plane `e` gives x and y and whose plane `z0` gives z, relative to the well's centre
/// (y up in the index).
fn field_position(e: &Entry<'_, '_>, z0: &Entry<'_, '_>, sizes: &[(&'static str, Option<Quantity>)], h: i64, w: i64)
                  -> Vec<(&'static str, Quantity)> {
    let mut out = Vec::new();
    for (axis, name, sign, n) in [("x", "PositionX", 1.0, w), ("y", "PositionY", -1.0, h)] {
        let (Some(q), Some(Some(px))) = (e.value(name, false), sizes.iter().find(|(a, _)| *a == axis).map(|(_, v)| *v)) else { continue };
        let Some(px) = units::to(px, q.unit) else { continue };
        if let Some(v) = units::quantity_of(sign * q.value - (n - 1) as f64 / 2.0 * px.value, Some(q.unit), false, None) {
            out.push((axis, v));
        }
    }
    if let Some(z) = z0.value("PositionZ", false) {
        out.push(("z", z));
    }
    out
}

impl Harmony {
    pub fn files(&self) -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = self.fields.iter().flat_map(|f| f.planes.iter().map(|(_, m)| m.path.clone())).collect();
        v.sort();
        v.dedup();
        v
    }
}
