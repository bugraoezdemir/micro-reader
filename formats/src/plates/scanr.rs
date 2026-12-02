//! Olympus / Evident scanR plates (`experiment_descriptor.xml`), as micro-reader's Python
//! reader (backends/scanr.py) reads them:
//!
//! - With `data/metadata.ome.xml` (an OME companion without a Plate): the plate comes from
//!   the descriptor (format, name) and each companion image's file names (`plan`).
//! - Older plates (no companion): the plate from the descriptor and the data file names
//!   `[<well>]--W<n>--P<n>--Z<n>--T<n>--<channel>.tif` alone, the layout checked against the
//!   descriptor's well table and format description, positions from `AcquisitionLog.dat`.
//!
//! The descriptor is LabVIEW XML that names no encoding: read as UTF-8, else Latin-1.

// the tuples follow the Python reader's dicts; naming each would not make them clearer
#![allow(clippy::type_complexity)]

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::units;

use super::{keep_fields, layout, quoted, repr, row_label, Member};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

pub const DESCRIPTOR: &str = "experiment_descriptor.xml";
pub const COMPANION: &str = "metadata.ome.xml";
pub const GUESSED_LAYOUTS: [(i64, i64); 3] = [(8, 12), (16, 24), (32, 48)];

/// A folder listed once (`_listing`; real-data matrix G4: idr0009 listed both folders
/// twice): each entry's name, path and whether it is a folder.
pub struct Listing(pub Vec<(String, PathBuf, bool)>);

impl Listing {
    pub fn of(folder: &Path) -> std::io::Result<Listing> {
        let mut out = Vec::new();
        for e in std::fs::read_dir(folder)?.flatten() {
            let is_dir = e.file_type().is_ok_and(|t| t.is_dir());
            out.push((e.file_name().to_string_lossy().into_owned(), e.path(), is_dir));
        }
        Ok(Listing(out))
    }

    /// The entry named `lower` (any case) that is a folder (`dir`) or a file.
    pub fn find(&self, lower: &str, dir: bool) -> Option<PathBuf> {
        self.0.iter().find(|(n, _, d)| *d == dir && n.to_lowercase() == lower).map(|(_, p, _)| p.clone())
    }
}

/// The descriptor: its named values (the first of each name), the channel order and the
/// well table.
#[derive(Debug, Clone, Default)]
pub struct Descriptor {
    pub settings: Vec<(String, String)>,
    pub channels: Vec<String>,
    pub table: Vec<(i64, String)>,
}

impl Descriptor {
    fn get(&self, k: &str) -> Option<&str> {
        self.settings.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str())
    }
}

fn plain(n: &roxmltree::Node, name: &str) -> bool {
    n.is_element() && n.tag_name().name() == name && n.tag_name().namespace().is_none()
}

/// `_root`'s text: UTF-16 with a byte-order mark, else UTF-8, else Latin-1; the declaration dropped.
fn text_of(raw: &[u8]) -> String {
    let t = if raw.starts_with(&[0xFF, 0xFE]) || raw.starts_with(&[0xFE, 0xFF]) {
        let le = raw[0] == 0xFF;
        let units: Vec<u16> = raw[2..].as_chunks::<2>().0.iter().map(|c| if le { u16::from_le_bytes(*c) } else { u16::from_be_bytes(*c) }).collect();
        String::from_utf16_lossy(&units)
    } else {
        match std::str::from_utf8(raw) {
            Ok(s) => s.to_string(),
            Err(_) => raw.iter().map(|&b| b as char).collect(),
        }
    };
    let t = t.trim_start_matches('\u{FEFF}');
    if t.starts_with("<?") {
        if let Some(k) = t.find("?>") {
            return t[k + 2..].to_string();
        }
    }
    t.to_string()
}

pub fn descriptor(path: &Path) -> Result<Descriptor> {
    let raw = std::fs::read(path)?;
    let text = text_of(&raw);
    let opt = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
    let doc = roxmltree::Document::parse_with_options(&text, opt).map_err(|e| corrupt(format!("{}: not readable XML ({e})", quoted(path))))?;
    let root = doc.root_element();
    let mut d = Descriptor::default();
    // _settings: every element's Name / Val children (any namespace), the first of each name
    for e in root.descendants().filter(|n| n.is_element()) {
        let name = e.children().find(|c| c.is_element() && c.tag_name().name() == "Name");
        let val = e.children().find(|c| c.is_element() && c.tag_name().name() == "Val");
        if let (Some(n), Some(v)) = (name, val) {
            if let Some(t) = n.text().filter(|t| !t.is_empty()) {
                let key = t.trim().to_string();
                if !d.settings.iter().any(|(k, _)| *k == key) {
                    d.settings.push((key, v.text().unwrap_or("").trim().to_string()));
                }
            }
        }
    }
    // _channel_order: each "channel config" Cluster that is not idle
    for cluster in root.descendants().filter(|n| plain(n, "Cluster")) {
        let label = cluster.children().find(|c| plain(c, "Name"));
        if label.and_then(|l| l.text()).map(str::trim) != Some("channel config") {
            continue;
        }
        let mut values: Vec<(String, String)> = Vec::new();
        for e in cluster.children().filter(|c| c.is_element()) {
            let find = |name: &str| e.children().find(|c| plain(c, name)).and_then(|c| c.text()).unwrap_or("").trim().to_string();
            let (k, v) = (find("Name"), find("Val"));
            match values.iter_mut().find(|(a, _)| *a == k) {
                Some(slot) => slot.1 = v,
                None => values.push((k, v)),
            }
        }
        let get = |k: &str| values.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str());
        if get("idle").unwrap_or("0") == "0" {
            if let Some(n) = get("name").filter(|n| !n.is_empty()) {
                d.channels.push(n.to_string());
            }
        }
    }
    // _well_table: "well selection table + cDNA" (number, name pairs)
    for e in root.descendants().filter(|n| plain(n, "Array")) {
        let name = e.children().find(|c| plain(c, "Name")).and_then(|c| c.text()).unwrap_or("").trim();
        if name != "well selection table + cDNA" {
            continue;
        }
        let values: Vec<String> = e.descendants().filter(|n| plain(n, "Val")).map(|v| v.text().unwrap_or("").trim().to_string()).collect();
        for pair in values.chunks(2) {
            if let [n, name] = pair {
                if !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) && !name.is_empty() && !name.chars().next().unwrap().is_ascii_digit() {
                    let k: i64 = n.parse().unwrap_or(0);
                    match d.table.iter_mut().find(|(a, _)| *a == k) {
                        Some(slot) => slot.1 = name.clone(),
                        None => d.table.push((k, name.clone())),
                    }
                }
            }
        }
        break;
    }
    Ok(d)
}

fn row_of(letters: &str) -> i64 {
    letters.to_ascii_uppercase().chars().fold(0i64, |n, c| n * 26 + (c as i64 - 'A' as i64 + 1)) - 1
}

/// A data file name: (well letters, column text, W, P, Z, T, channel).
type Name = (Option<String>, Option<String>, i64, i64, i64, i64, String);

/// `scanr.old_plate_of`: the descriptor of the older scanR plate (no
/// `data/metadata.ome.xml`) whose data file `path` is, or None: what a data TIFF opens
/// with multifile=True (Workplan MR56 stage 4).
pub fn old_plate_of(path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?.to_string_lossy().into_owned();
    parse_name(&name, true)?;
    let data = std::path::absolute(path).ok()?.parent()?.to_path_buf();
    if data.file_name()?.to_string_lossy().to_lowercase() != "data" || named(&data, "metadata.ome.xml").is_some() {
        return None;
    }
    named(data.parent()?, "experiment_descriptor.xml")
}

/// `_named`: the file in `folder` whose name is `lower` in any letter case.
fn named(folder: &Path, lower: &str) -> Option<PathBuf> {
    std::fs::read_dir(folder).ok()?.filter_map(|e| e.ok())
        .find(|e| e.file_type().is_ok_and(|t| t.is_file()) && e.file_name().to_string_lossy().to_lowercase() == lower)
        .map(|e| e.path())
}

/// `FILE_NAME` (`old` false: the well required, `.tif` / `.tiff` in lower case) or
/// `OLD_FILE_NAME` (`old`: the well optional, any letter case).
pub fn parse_name(name: &str, old: bool) -> Option<Name> {
    let lower = name.to_ascii_lowercase();
    let check = if old { lower.as_str() } else { name };
    let ext = if check.ends_with(".tiff") { 5 } else if check.ends_with(".tif") { 4 } else { return None };
    let body = &name[..name.len() - ext];
    // [<letters><digits>]--W<d>--P<d>--Z<d>--T<d>--<channel>
    let k = body.find("--")?;
    let (well, rest) = (&body[..k], &body[k + 2..]);
    let (letters, column) = if well.is_empty() {
        if !old {
            return None;
        }
        (None, None)
    } else {
        let split = well.find(|c: char| !c.is_ascii_alphabetic())?;
        let (l, c) = well.split_at(split);
        if l.is_empty() || c.is_empty() || !c.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        (Some(l.to_string()), Some(c.to_string()))
    };
    let mut parts = rest.splitn(5, "--");
    let mut num = |tag: char| -> Option<i64> {
        let p = parts.next()?;
        let first = p.chars().next()?;
        let ok = if old { first.eq_ignore_ascii_case(&tag) } else { first == tag };
        if !ok || p.len() < 2 || !p[1..].bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        p[1..].parse().ok()
    };
    let (w, p, z, t) = (num('W')?, num('P')?, num('Z')?, num('T')?);
    let channel = parts.next()?.to_string();
    if channel.is_empty() {
        return None;
    }
    Some((letters, column, w, p, z, t, channel))
}

/// The plate of a companion-backed plate (`_plan`): name, rows, columns, wells, places
/// {series: (row, column, 0, field)}.
#[derive(Debug, Clone)]
pub struct Plan {
    pub name: String,
    pub rows: i64,
    pub columns: i64,
    pub wells: Vec<(i64, i64)>,
    pub places: Vec<(usize, (i64, i64, i64, i64))>,
}

fn whole(d: &Descriptor, key: &str, at: &str) -> Result<i64> {
    match d.get(key).filter(|v| !v.is_empty()) {
        None => Ok(0),
        Some(v) => crate::tiff::meta::py_int(v).ok_or_else(|| corrupt(format!("{at}: the descriptor's {} is not a whole number", repr(key)))),
    }
}

pub fn plan(path: &Path, core: &crate::companion::Core) -> Result<Plan> {
    let at = quoted(path);
    let d = descriptor(path)?;
    let (rows, columns) = match (whole(&d, "Rows", &at), whole(&d, "Columns", &at)) {
        (Ok(r), Ok(c)) => (r, c),
        _ => return Err(corrupt(format!("{at}: the plate format's Rows / Columns are not whole numbers"))),
    };
    let mut places = Vec::new();
    let mut wells: Vec<(i64, i64)> = Vec::new();
    for s in &core.series {
        let mut keys: Vec<(String, i64, i64)> = Vec::new();
        let mut any_none = false;
        for (_, (m, _)) in &s.planes {
            let name = core.members[*m].file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            match parse_name(&name, false) {
                Some((Some(l), Some(c), _w, p, _z, _t, _ch)) => {
                    let key = (l, c.parse::<i64>().unwrap_or(0), p);
                    if !keys.contains(&key) {
                        keys.push(key);
                    }
                }
                _ => any_none = true,
            }
        }
        if keys.is_empty() {
            continue;
        }
        if keys.len() > 1 || any_none {
            keys.sort();
            let shown: Vec<String> = keys.iter().take(4).map(|(l, c, p)| format!("({}, {c}, {p})", repr(l))).collect();
            return Err(corrupt(format!("{at}: image {} has files of several wells or positions: [{}]", repr(&s.name), shown.join(", "))));
        }
        let (letters, column, position) = keys.pop().unwrap();
        let rc = (row_of(&letters), column - 1);
        if !wells.contains(&rc) {
            wells.push(rc);
        }
        places.push((s.number, (rc.0, rc.1, 0, position - 1)));
    }
    let name = d.get("plate name").filter(|n| !n.is_empty()).map(str::to_string)
        .unwrap_or_else(|| std::path::absolute(path).ok().and_then(|p| p.parent().and_then(|f| f.file_name()).map(|n| n.to_string_lossy().into_owned())).unwrap_or_default());
    let rows = if rows != 0 { rows } else { wells.iter().map(|w| w.0 + 1).max().unwrap_or(1).max(1) };
    let columns = if columns != 0 { columns } else { wells.iter().map(|w| w.1 + 1).max().unwrap_or(1).max(1) };
    Ok(Plan { name, rows, columns, wells, places })
}

/// An older plate's field.
#[derive(Debug, Clone)]
pub struct Field {
    pub name: String,
    pub well: usize,
    pub field: i64,
    pub planes: Vec<((usize, usize, usize), Member)>,
    pub position: Vec<(&'static str, Quantity)>,
}

#[derive(Debug, Clone)]
pub struct Old {
    pub name: String,
    pub rows: u64,
    pub columns: u64,
    pub wells: Vec<(u64, u64)>,
    pub warnings: Vec<(&'static str, String)>,
    pub shape: (usize, usize, usize),
    pub channels: Vec<String>,
    pub pixel_size: Option<f64>,
    pub first: Member,
    pub fields: Vec<Field>,
}

/// `_log_positions`: (W, P, T, Z) -> x / y / z (um) from `AcquisitionLog.dat`.
fn log_positions(plate: &Listing) -> Vec<((i64, i64, i64, i64), Vec<(&'static str, f64)>)> {
    let mut out = Vec::new();
    let Some(log) = plate.find("acquisitionlog.dat", false) else { return out };
    let Ok(raw) = std::fs::read(&log) else { return out };
    let text: String = raw.iter().map(|&b| b as char).collect();
    for line in text.lines() {
        let line = line.trim();
        let Some(rest) = line.strip_prefix("IMAGEPOS") else { continue };
        if rest.chars().next().is_some_and(|c| c.is_alphanumeric() || c == '_') {
            continue;
        }
        let mut fields: Vec<(&str, &str)> = Vec::new();
        for kv in rest.split_whitespace() {
            if let Some((k, v)) = kv.split_once('=') {
                match fields.iter_mut().find(|(a, _)| *a == k) {
                    Some(slot) => slot.1 = v,
                    None => fields.push((k, v)),
                }
            }
        }
        let get = |k: &str| fields.iter().find(|(a, _)| *a == k).map(|(_, v)| *v);
        let key = ["W", "P", "T", "Z"].map(|k| get(k).and_then(crate::tiff::meta::py_int));
        let [Some(w), Some(p), Some(t), Some(z)] = key else { continue };
        let mut at = Vec::new();
        let mut bad = false;
        for (a, k) in [("x", "IMAGEX"), ("y", "IMAGEY"), ("z", "IMAGEZ")] {
            if let Some(v) = get(k) {
                match units::parse_number(v) {
                    Some(f) => at.push((a, f)),
                    None => bad = true,
                }
            }
        }
        if bad || at.is_empty() {
            continue;
        }
        match out.iter_mut().find(|(k, _)| *k == (w, p, t, z)) {
            Some(slot) => slot.1 = at,
            None => out.push(((w, p, t, z), at)),
        }
    }
    out
}

/// The older plate of the descriptor at `path`, from its data folder's and its plate
/// folder's listings (each listed once, by the caller).
pub fn old(path: &Path, data: &Listing, plate: &Listing) -> Result<Old> {
    let at = quoted(path);
    let d = descriptor(path)?;
    type Group = (Option<String>, Option<String>, i64, i64);
    let mut files: Vec<(Group, Vec<((i64, String, i64), PathBuf)>)> = Vec::new();
    for (name, entry, is_dir) in &data.0 {
        if *is_dir {
            continue;
        }
        let Some((letters, column, w, p, z, t, ch)) = parse_name(name, true) else { continue };
        let key = (letters, column, w, p);
        let k = match files.iter().position(|(g, _)| *g == key) {
            Some(k) => k,
            None => {
                files.push((key, Vec::new()));
                files.len() - 1
            }
        };
        let plane = (t, ch, z);
        match files[k].1.iter_mut().find(|(q, _)| *q == plane) {
            Some(slot) => slot.1 = entry.clone(),
            None => files[k].1.push((plane, entry.clone())),
        }
    }
    if files.is_empty() {
        return Err(corrupt(format!("{at}: its data folder holds no scanR data files (--W<n>--P<n>--Z<n>--T<n>--<channel>.tif)")));
    }
    let mut warnings: Vec<(&'static str, String)> = Vec::new();
    // _layout_of
    let numbers: Vec<i64> = files.iter().map(|((_, _, w, _), _)| *w).collect();
    let most = numbers.iter().chain(d.table.iter().map(|(n, _)| n)).copied().max().unwrap_or(0);
    let mut chosen: Option<(&str, i64, i64)> = None;
    for (source, (rk, ck)) in [("plate format", ("Rows", "Columns")), ("custom format", ("custom row", "custom column"))] {
        let (r, c) = (whole(&d, rk, &at)?, whole(&d, ck, &at)?);
        if r > 0 && c > 0 && r * c >= most {
            chosen = Some((source, r, c));
            break;
        }
    }
    let (source, rows, columns) = match chosen {
        Some(c) => c,
        None => {
            let (r, c) = GUESSED_LAYOUTS.iter().copied().find(|(r, c)| r * c >= most).unwrap_or((most, 1));
            warnings.push(("layout", format!("{at}: the descriptor gives no plate format that holds well number {most}: laid out as the smallest standard plate that does, {r} x {c}")));
            ("guess", r, c)
        }
    };
    if source == "plate format" {
        let desc = d.get("Format description").unwrap_or("");
        let digits: String = desc.trim_start().chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() && digits.parse::<i64>().ok() != Some(rows * columns) {
            warnings.push(("layout", format!("{at}: the plate format is {rows} x {columns}, but its description says {}: read as {rows} x {columns}", repr(desc))));
        }
    }
    let mut table = d.table.clone();
    table.sort();
    for (number, name) in &table {
        let cell = ((number - 1).div_euclid(columns), (number - 1).rem_euclid(columns));
        if super::well_label(name) != Some(cell) {
            return Err(corrupt(format!("{at}: the descriptor's well table names well number {number} {}, but in the {rows} x {columns} {source} it is well {}{}",
                                       repr(name), row_label(cell.0 as u64), cell.1 + 1)));
        }
    }
    // channels in the descriptor's order, then the others sorted
    let mut found: Vec<String> = files.iter().flat_map(|(_, p)| p.iter().map(|((_, ch, _), _)| ch.clone())).collect();
    found.sort();
    found.dedup();
    let mut channels: Vec<String> = d.channels.iter().filter(|c| found.contains(c)).cloned().collect();
    channels.extend(found.iter().filter(|c| !d.channels.contains(c)).cloned());
    let mut times: Vec<i64> = files.iter().flat_map(|(_, p)| p.iter().map(|((t, _, _), _)| *t)).collect();
    times.sort_unstable();
    times.dedup();
    let mut zs: Vec<i64> = files.iter().flat_map(|(_, p)| p.iter().map(|((_, _, z), _)| *z)).collect();
    zs.sort_unstable();
    zs.dedup();
    type Key = (i64, i64, i64);
    let mut listed: Vec<(Key, Vec<((i64, i64, i64), Option<Member>)>)> = Vec::new();
    let mut number_of: Vec<((i64, i64), i64)> = Vec::new();
    for ((letters, column, w, p), planes) in &files {
        let cell = ((w - 1).div_euclid(columns), (w - 1).rem_euclid(columns));
        if let (Some(l), Some(c)) = (letters, column) {
            let named = (row_of(l), c.parse::<i64>().unwrap_or(0) - 1);
            if named != cell {
                return Err(corrupt(format!("{at}: data files of well {l}{c} are numbered W{w:05}, which is well {}{} of the {rows} x {columns} plate format the descriptor gives",
                                           row_label(cell.0 as u64), cell.1 + 1)));
            }
        }
        if cell.0 >= rows {
            return Err(corrupt(format!("{at}: well number {w} lies outside the {rows} x {columns} plate format")));
        }
        match number_of.iter_mut().find(|(c, _)| *c == cell) {
            Some(slot) => slot.1 = *w,
            None => number_of.push((cell, *w)),
        }
        let key = (cell.0, cell.1, p - 1);
        if listed.iter().any(|(k, _)| *k == key) {
            return Err(corrupt(format!("{at}: two sets of data files name well {w} position {p}; open one data file with multifile=False")));
        }
        let mut field: Vec<((i64, i64, i64), Option<Member>)> = Vec::new();
        for ((t, ch, z), f) in planes {
            let k = (times.binary_search(t).unwrap() as i64, channels.iter().position(|c| c == ch).unwrap() as i64, zs.binary_search(z).unwrap() as i64);
            match field.iter_mut().find(|(q, _)| *q == k) {
                Some(slot) => slot.1 = Some(Member { path: f.clone(), page: None }),
                None => field.push((k, Some(Member { path: f.clone(), page: None }))),
            }
        }
        listed.push((key, field));
    }
    let mut wanted = Vec::new();
    for t in 0..times.len() as i64 {
        for c in 0..channels.len() as i64 {
            for z in 0..zs.len() as i64 {
                wanted.push((t, c, z));
            }
        }
    }
    let (kept, missing) = keep_fields(&listed, &wanted, &at, |k: &Key| format!("({}, {}, {})", k.0, k.1, k.2)).map_err(|e| e.before(&warnings))?;
    let mut wells: Vec<(u64, u64)> = kept.iter().map(|((r, c, _), _)| (*r as u64, *c as u64)).collect();
    wells.sort_unstable();
    wells.dedup();
    let first = kept[0].1[0].1.clone();
    let pixel_size = d.get("conversion factor um/pixel").filter(|v| !v.is_empty()).and_then(units::parse_number).filter(|v| *v > 0.0);
    let plate_folder = std::path::absolute(path).ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default();
    let log = log_positions(plate);
    let name = d.get("plate name").filter(|n| !n.is_empty()).map(str::to_string)
        .unwrap_or_else(|| plate_folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
    let well_of = |k: &Key| wells.binary_search(&(k.0 as u64, k.1 as u64)).unwrap();
    let mut order: Vec<&(Key, Vec<((i64, i64, i64), Member)>)> = kept.iter().collect();
    order.sort_by_key(|(k, _)| (well_of(k), k.2));
    let mut fields = Vec::new();
    for (key, planes) in order {
        let w = number_of.iter().find(|(c, _)| *c == (key.0, key.1)).map(|(_, w)| *w).unwrap();
        let pos = log.iter().find(|(k, _)| *k == (w, key.2 + 1, times[0], zs[0])).map(|(_, v)| v.clone()).unwrap_or_default();
        let position = pos.into_iter().filter_map(|(a, v)| units::quantity_of(v, Some("micrometer"), true, None).map(|q| (a, q))).collect();
        fields.push(Field {
            name: format!("{name} well {}{} field {}", row_label(key.0 as u64), key.1 + 1, key.2),
            well: well_of(key), field: key.2,
            planes: planes.iter().map(|((t, c, z), m)| ((*t as usize, *c as usize, *z as usize), m.clone())).collect(),
            position,
        });
    }
    warnings.extend(missing.map(|w| ("missing", w)));
    let ((rows_l, cols_l), layout_warning) = layout(rows as u64, columns as u64, &wells, &at);
    warnings.extend(layout_warning.map(|w| ("layout", w)));
    Ok(Old { name, rows: rows_l, columns: cols_l, wells, warnings, shape: (times.len(), channels.len(), zs.len()),
             channels, pixel_size, first, fields })
}
