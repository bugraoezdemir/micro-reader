//! The images of a Leica file and their metadata, as micro-reader's Python backend
//! builds them (backends/lif.py `_LifFile`, backends/_lif_metadata.py; Workplan RP3,
//! MR56: the whole model in Rust, Python only binds).
//!
//! - Images: every image element with pixels is a series; each of its tiles, rotations
//!   and emission / excitation wavelengths is its own image (an index only where some
//!   image of the file has more than one), axes `tczyx` (+ `s`). With `mosaic`, a tile
//!   scan's tiles are placed on one canvas at their stage positions.
//! - Metadata: pixel sizes from the dimensions, channel names from the hardware
//!   setting, LUT colours, wavelengths of lambda scans, positions from the stage and
//!   tile positions, and the coordinate system of each series (one stage frame per
//!   session of one microscope and one LAS X run).
//! - Read plans for the engine: memory blocks in files, and XLIF blocks made of LOF
//!   frame files.

use std::path::{Path, PathBuf};

use super::meta::Facts;
use super::structure::{self, Block, Entry, Layout};
use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::text::repr;
use crate::units::{quantity_of, to};
use crate::value::{py_float, py_int};

/// Columns of one row of a read plan (the engine's `NCOL`).
pub const PLAN_COLUMNS: usize = 17;
/// image indices, in index order
pub const OTHER_INDICES: [&str; 4] = ["tile", "rotation", "emission", "excitation"];
/// LAS lookup table names -> colour; "Gray" is no colour
const LUT_COLORS: [(&str, &str); 6] = [("red", "#FF0000"), ("green", "#00FF00"), ("blue", "#0000FF"),
                                       ("cyan", "#00FFFF"), ("magenta", "#FF00FF"), ("yellow", "#FFFF00")];
/// the longest break between two acquisitions of one session, in FILETIME ticks
const SESSION_GAP: i128 = 2 * 3600 * 10_000_000;
/// files of settings beside an image's data (lower case, without suffix)
const SETTINGS_FILES: [&str; 2] = ["frameproperties", "iomanagerconfiguation"];

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

/// `_settings_file`: a file LAS X writes beside an image's data, holding no image.
pub fn settings_file(name: &str) -> bool {
    let low = name.to_lowercase();
    let (stem, suffix) = match low.rfind('.') {
        Some(k) if k > 0 => (&low[..k], &low[k..]),
        _ => (&low[..], ""),
    };
    SETTINGS_FILES.contains(&stem) && (suffix == ".xlif" || suffix == ".lof")
}

// ---------------------------------------------------------------- metadata

/// One image's metadata (`lif_metadata`).
#[derive(Debug, Clone, PartialEq)]
pub struct Metadata {
    pub pixel_sizes: Vec<(&'static str, Quantity)>,
    pub position: Vec<(&'static str, Quantity)>,
    /// (name, colour, emission)
    pub channels: Vec<(Option<String>, Option<&'static str>, Option<Quantity>)>,
    pub index_values: Vec<(&'static str, Quantity)>,
    pub system: Option<String>,
}

fn int_of(v: &Option<String>, default: i64, what: &str) -> Result<i64> {
    match v {
        None => Ok(default),
        Some(s) => py_int(s).ok_or_else(|| corrupt(format!("a dimension's {what} {} is no number", repr(s)))),
    }
}

fn float_of(v: &Option<String>) -> Option<f64> {
    v.as_deref().and_then(py_float)
}

fn set<T>(list: &mut Vec<(&'static str, T)>, key: &'static str, value: T) {
    match list.iter_mut().find(|(k, _)| *k == key) {
        Some(e) => e.1 = value,
        None => list.push((key, value)),
    }
}

/// `_dye`: a dye's name as the user knows it (LAS X's `Leica/` prefix dropped).
fn dye(name: Option<&str>) -> Option<String> {
    let mut n = name.unwrap_or("").trim();
    if let Some(rest) = n.strip_prefix("Leica/") {
        n = rest;
    }
    (!n.is_empty()).then(|| n.to_string())
}

fn nonempty(v: &Option<String>) -> Option<&str> {
    v.as_deref().filter(|s| !s.is_empty())
}

/// `_channel_names`: (names, emissions) of the image's `n_c` channels from its setting,
/// or empty when the setting does not describe exactly them.
fn channel_names(f: &Facts, n_c: usize) -> (Vec<Option<String>>, Vec<Option<Quantity>>) {
    let Some(s) = &f.setting else { return (Vec::new(), Vec::new()) };
    if s.camera {
        let mut infos: Vec<&[Option<String>; 6]> = s.infos.iter().filter(|w| w[0].as_deref() == Some("1")).collect();
        if infos.len() != n_c && f.luts.len() == n_c {
            let mut picked = Vec::new();
            let mut left = infos.clone();
            for lut in &f.luts {
                let want = lut.as_deref().unwrap_or("").to_lowercase();
                let Some(k) = left.iter().position(|w| w[1].as_deref().unwrap_or("").to_lowercase() == want) else { break };
                picked.push(left.remove(k));
            }
            infos = picked;
        }
        if infos.len() != n_c {
            return (Vec::new(), Vec::new());
        }
        let names = infos.iter().map(|w| nonempty(&w[2]).or(nonempty(&w[3])).or(nonempty(&w[4])).map(str::to_string)).collect();
        let ems = infos.iter().map(|w| w[5].as_deref().and_then(py_float).and_then(|v| quantity_of(v, Some("nanometer"), true, None))).collect();
        return (names, ems);
    }
    let mut bands: Vec<(Option<String>, Option<String>)> = Vec::new();
    for b in &s.bands {
        let dye_name = nonempty(&b[1]).map(str::to_string);
        match bands.iter_mut().find(|(c, _)| *c == b[0]) {
            Some(e) => e.1 = dye_name,
            None => bands.push((b[0].clone(), dye_name)),
        }
    }
    let active: Vec<&[Option<String>; 4]> = s.detectors.iter().filter(|d| d[0].as_deref() == Some("1")).collect();
    if active.len() != n_c {
        return (Vec::new(), Vec::new());
    }
    let names = active.iter().map(|d| {
        let own = nonempty(&d[1]).map(str::to_string)
            .or_else(|| bands.iter().find(|(c, _)| *c == d[2]).and_then(|(_, v)| v.clone()));
        dye(own.as_deref()).or_else(|| nonempty(&d[3]).map(str::to_string))
    }).collect();
    (names, Vec::new())
}

/// `_xy`: {x, y} of stage values in metres (both, else none).
fn xy(values: &[Option<String>]) -> Vec<(&'static str, Quantity)> {
    let out: Vec<(&'static str, Option<Quantity>)> = ["x", "y"].iter().zip(values)
        .map(|(a, v)| (*a, v.as_deref().and_then(py_float).and_then(|n| quantity_of(n, Some("m"), false, None))))
        .collect();
    if out.iter().all(|(_, q)| q.is_some()) {
        out.into_iter().map(|(a, q)| (a, q.unwrap())).collect()
    } else {
        Vec::new()
    }
}

/// `_placed_tiles`: the tiles of a scan whose flags are all unset ("0").
fn placed_tiles(f: &Facts) -> &[[Option<String>; 4]] {
    match &f.tile_info {
        Some(i) if i.flags.iter().all(|v| v.as_deref().unwrap_or("0") == "0") => &i.tiles,
        _ => &[],
    }
}

fn stage_position(f: &Facts, tile: Option<usize>) -> Vec<(&'static str, Quantity)> {
    if let Some(t) = tile {
        return placed_tiles(f).get(t).map(|v| xy(&v[2..4])).unwrap_or_default();
    }
    match &f.setting {
        Some(s) => xy(&s.stage),
        None => Vec::new(),
    }
}

/// `has_position`.
fn has_position(f: &Facts, tiles: u64) -> bool {
    if tiles > 1 {
        return placed_tiles(f).iter().take(tiles as usize).any(|t| !xy(&t[2..4]).is_empty());
    }
    !stage_position(f, None).is_empty()
}

/// Python's `uuid.UUID(text)`: (version, node, clock_seq), None where it raises.
fn uuid_fields(text: &str) -> Option<(Option<u32>, u64, u64)> {
    let h = text.replace("urn:", "").replace("uuid:", "");
    let h = h.trim_matches(|c| c == '{' || c == '}').replace('-', "");
    if h.chars().count() != 32 || !h.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let v = u128::from_str_radix(&h, 16).ok()?;
    let rfc = (v & (0x8000u128 << 48)) != 0 && (v & (0x4000u128 << 48)) == 0;
    let version = rfc.then_some(((v >> 76) & 0xf) as u32);
    let node = (v & 0xffff_ffff_ffff) as u64;
    let clock = ((((v >> 56) & 0xff) as u64 & 0x3f) << 8) | ((v >> 48) & 0xff) as u64;
    Some((version, node, clock))
}

/// Python's `int(text, 16)`.
fn hex_int(t: &str) -> Option<i128> {
    let t = t.trim();
    let (neg, t) = match t.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    let t = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")).unwrap_or(t);
    if t.is_empty() || t.starts_with('_') || t.ends_with('_') || t.contains("__") {
        return None;
    }
    let v = i128::from_str_radix(&t.replace('_', ""), 16).ok()?;
    Some(if neg { -v } else { v })
}

type Record = (Option<String>, Option<(u64, u64)>, Option<i128>, Option<i128>);
/// Records of one (serial number, LAS X run): their (first, last, series).
type Group = ((Option<String>, Option<(u64, u64)>), Vec<(i128, i128, usize)>);
/// A canvas: its tiles (number, corner y, x) and the canvas corner (y, x).
pub type Canvas = (Vec<(usize, i64, i64)>, [Quantity; 2]);
/// A plan's rows, its codec (itemsize, values per pixel, row bytes) and extra files.
pub type Planned = (Vec<[i64; PLAN_COLUMNS]>, (u64, u64, u64), Vec<PathBuf>);

/// `_acquisition`: (serial, LAS X run, first and last time stamp).
fn acquisition(f: &Facts) -> Record {
    let serial = f.setting.as_ref().and_then(|s| nonempty(&s.serial).map(str::to_string));
    let run = uuid_fields(f.unique_id.as_deref().unwrap_or(""))
        .and_then(|(v, node, clock)| (v == Some(1)).then_some((node, clock)));
    let text = f.timestamps.as_deref().unwrap_or("").trim();
    let (mut first, mut last) = (None, None);
    if !text.is_empty() {
        let parts: Vec<&str> = text.split_whitespace().collect();
        if let (Some(a), Some(b)) = (hex_int(parts[0]), hex_int(parts[parts.len() - 1])) {
            first = Some(a);
            last = Some(b);
        }
    }
    (serial, run, first, last)
}

/// `stage_systems`: each series' coordinate system id, from (facts, tiles) per series.
pub fn stage_systems(series: &[(&Facts, u64)]) -> Vec<Option<String>> {
    let placed: Vec<bool> = series.iter().map(|(f, t)| has_position(f, *t)).collect();
    let records: Vec<(usize, Record)> = series.iter().enumerate()
        .filter(|(n, _)| placed[*n]).map(|(n, (f, _))| (n, acquisition(f))).collect();
    if records.is_empty() {
        return vec![None; series.len()];
    }
    let known: Vec<&(usize, Record)> = records.iter()
        .filter(|(_, r)| r.0.is_some() && r.1.is_some() && r.2.is_some()).collect();
    // _sessions: by (serial, run) in order of first appearance, spans split by breaks
    let mut groups: Vec<Group> = Vec::new();
    for (n, r) in &known {
        let key = (r.0.clone(), r.1);
        let span = (r.2.unwrap(), r.3.unwrap_or(r.2.unwrap()), *n);
        match groups.iter_mut().find(|(k, _)| *k == key) {
            Some(g) => g.1.push(span),
            None => groups.push((key, vec![span])),
        }
    }
    let mut sessions: Vec<Vec<usize>> = Vec::new();
    for (_, mut spans) in groups {
        spans.sort();
        let mut current = Vec::new();
        let mut end: Option<i128> = None;
        for (first, last, n) in spans {
            if let Some(e) = end {
                if first - e > SESSION_GAP {
                    sessions.push(std::mem::take(&mut current));
                    end = None;
                }
            }
            current.push(n);
            end = Some(end.map_or(last, |e| e.max(last)));
        }
        sessions.push(current);
    }
    if sessions.len() == 1 && known.len() == records.len() {
        return placed.iter().map(|p| p.then(|| "stage".to_string())).collect();
    }
    sessions.sort_by_key(|s| *s.iter().min().unwrap());
    let mut session_of = std::collections::HashMap::new();
    for (k, members) in sessions.iter().enumerate() {
        for n in members {
            session_of.insert(*n, format!("stage-r{k}"));
        }
    }
    placed.iter().enumerate().map(|(n, p)| {
        p.then(|| session_of.get(&n).cloned().unwrap_or_else(|| format!("stage-s{n}")))
    }).collect()
}

/// `lif_metadata`: `shape_c` and `rgb` of the image, its `index`, `tile` (a tile of a
/// tile scan: its number), the series' `system`.
pub fn metadata(f: &Facts, shape_c: u64, rgb: bool, index: &[(&'static str, u64)], tile: Option<usize>,
                system: Option<&str>, where_: &str) -> Result<Metadata> {
    let bad = |e: Error| corrupt(format!("{where_}: {}", e.message));
    if !f.described {
        return Err(corrupt(format!("{where_}: image without an ImageDescription")));
    }
    let mut sizes: Vec<(&'static str, Quantity)> = Vec::new();
    for d in &f.dims {
        let id = int_of(&d[0], 0, "DimID").map_err(bad)?;
        let axis = match id { 1 => "x", 2 => "y", 3 => "z", 4 => "t", _ => "" };
        let n = int_of(&d[1], 1, "NumberOfElements").map_err(bad)?;
        if axis.is_empty() || n < 2 {
            continue;
        }
        let Some(length) = float_of(&d[2]).map(f64::abs) else { continue };
        let unit = nonempty(&d[3]).unwrap_or(if axis == "t" { "s" } else { "m" });
        if axis != "t" && unit == "m" && (length == (n - 1) as f64 || length == 1.0) {
            continue;
        }
        if let Some(q) = quantity_of(length / (n - 1) as f64, Some(unit), true, None) {
            set(&mut sizes, axis, q);
        }
    }
    let mut index_values: Vec<(&'static str, Quantity)> = Vec::new();
    for d in &f.dims {
        let id = int_of(&d[0], 0, "DimID").map_err(bad)?;
        let name = match id { 5 => "emission", 9 => "excitation", _ => "" };
        let n = int_of(&d[1], 1, "NumberOfElements").map_err(bad)?;
        let k = index.iter().find(|(a, _)| *a == name).map(|(_, v)| *v);
        let Some(k) = k.filter(|_| !name.is_empty()) else { continue };
        if n < 2 {
            continue;
        }
        let origin = match &d[4] { None => Some(0.0), Some(s) => py_float(s) };
        let (Some(origin), Some(length)) = (origin, float_of(&d[2])) else { continue };
        let unit = nonempty(&d[3]).unwrap_or("m");
        if let Some(q) = quantity_of(origin + k as f64 * length / (n - 1) as f64, Some(unit), false, None) {
            if let Some(nm) = to(q, "nanometer") {
                set(&mut index_values, name, nm);
            }
        }
    }
    let n_c = shape_c.max(1) as usize;
    let colors: Vec<Option<&'static str>> = if rgb {
        Vec::new()
    } else {
        f.luts.iter().map(|l| {
            let low = l.as_deref().unwrap_or("").to_lowercase();
            LUT_COLORS.iter().find(|(k, _)| *k == low).map(|(_, c)| *c)
        }).collect()
    };
    let (names, emissions) = channel_names(f, n_c);
    let channels = (0..n_c).map(|k| (names.get(k).cloned().flatten(), colors.get(k).copied().flatten(),
                                     emissions.get(k).copied().flatten())).collect();
    let mut position: Vec<(&'static str, Quantity)> = Vec::new();
    let stage = stage_position(f, tile);
    if !stage.is_empty() {
        for d in &f.dims {
            let id = int_of(&d[0], 0, "DimID").map_err(bad)?;
            let axis = match id { 1 => "x", 2 => "y", _ => continue };
            let Some((_, q)) = stage.iter().find(|(a, _)| *a == axis) else { continue };
            let origin = match &d[4] { None => Some(0.0), Some(s) => py_float(s) };
            let origin = origin.and_then(|o| quantity_of(o, Some(nonempty(&d[3]).unwrap_or("m")), false, None));
            let shift = origin.and_then(|o| to(o, q.unit)).map_or(0.0, |o| o.value);
            set(&mut position, axis, Quantity { value: q.value + shift, unit: q.unit });
        }
    }
    let system = if position.is_empty() { None } else { system.map(str::to_string) };
    Ok(Metadata { pixel_sizes: sizes, position, channels, index_values, system })
}

/// `tile_position`: a tile's raw (FieldX, FieldY, PosX, PosY), None past the tiles.
pub fn tile_position(f: &Facts, tile: usize) -> Result<Option<(i64, i64, f64, f64)>> {
    let Some(t) = f.all_tiles.get(tile) else { return Ok(None) };
    let i = |v: &Option<String>| v.as_deref().map_or(Some(0), py_int).ok_or_else(|| corrupt("a tile field is no number"));
    let x = |v: &Option<String>| v.as_deref().map_or(Some(0.0), py_float).ok_or_else(|| corrupt("a tile position is no number"));
    Ok(Some((i(&t[0])?, i(&t[1])?, x(&t[2])?, x(&t[3])?)))
}

// ---------------------------------------------------------------- the images

/// One image: a tile / rotation / wavelength of a series, or a tile scan on one canvas.
#[derive(Debug, Clone)]
pub struct Image {
    pub series: usize,
    pub index: Vec<(&'static str, u64)>,
    pub name: String,
    pub axes: String,
    pub shape: Vec<u64>,
    pub dtype: &'static str,
    /// the tile / rotation / wavelength's fixed byte offset in the block
    pub offset: u64,
    /// a tile of a tile scan (its metadata: its tile's position)
    pub tiled: bool,
    /// a canvas: its tiles' numbers in `Leica::tiles` with their corners (y, x), and
    /// the canvas corner (y, x) in the stage frame
    pub mosaic: Option<Canvas>,
}

/// A Leica file's images, opened (`_LifFile`).
pub struct Leica {
    pub format: Option<String>,
    pub sources: Vec<PathBuf>,
    pub entries: Vec<Entry>,
    pub layouts: Vec<Layout>,
    pub systems: Vec<Option<String>>,
    pub images: Vec<Image>,
    /// the tiles of the canvases
    pub tiles: Vec<Image>,
    /// the files read (block files and LOF frame files), by the numbers plans use
    pub files: Vec<PathBuf>,
    /// LOF frame file -> its memory block (offset, size), read when first needed
    lofs: std::sync::Mutex<std::collections::HashMap<PathBuf, (u64, u64)>>,
}

impl Leica {
    /// The images of the Leica file at `path`; `mosaic`: tile scans on one canvas.
    pub fn open(path: &str, mosaic: bool) -> Result<Leica> {
        let s = structure::open(Path::new(path))?;
        if s.entries.is_empty() {
            let name = Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let hint = if settings_file(&name) {
                ": a file of settings; open the experiment's .xlef, or the image's .xlif or .lof"
            } else {
                ""
            };
            return Err(corrupt(format!("{}: no images{hint}", repr(path))));
        }
        let mut layouts = Vec::new();
        for e in &s.entries {
            let lay = e.layout.clone()?;
            if lay.extent() > e.block.size() {
                return Err(corrupt(format!("{}: pixels need {} bytes, its memory block holds {}",
                                           e.where_, lay.extent(), e.block.size())));
            }
            layouts.push(lay);
        }
        let levels: Vec<&'static str> = OTHER_INDICES.iter().copied()
            .filter(|l| layouts.iter().any(|lay| lay.get(l).unwrap_or(1) > 1)).collect();
        let series: Vec<(&Facts, u64)> = s.entries.iter().zip(&layouts)
            .map(|(e, l)| (&e.facts, l.get("tile").unwrap_or(1))).collect();
        let systems = stage_systems(&series);
        let compose = mosaic && levels.contains(&"tile");
        let rest: Vec<&'static str> = levels.iter().copied().filter(|l| !compose || *l != "tile").collect();
        let mut files: Vec<PathBuf> = Vec::new();
        for e in &s.entries {
            if let Block::File { path, .. } = &e.block {
                if !files.contains(path) {
                    files.push(path.clone());
                }
            }
        }
        let mut lf = Leica { format: s.format.clone(), sources: s.sources.clone(), entries: Vec::new(), layouts,
                             systems, images: Vec::new(), tiles: Vec::new(), files,
                             lofs: Default::default() };
        let entries = s.entries;
        for (n, e) in entries.iter().enumerate() {
            let lay = &lf.layouts[n];
            let n_tiles = if compose { lay.get("tile").unwrap_or(1) } else { 1 };
            let counts: Vec<u64> = rest.iter().map(|l| lay.get(l).unwrap_or(1)).collect();
            let total: u64 = counts.iter().product();
            for v in 0..total {
                let mut values = vec![0u64; counts.len()];
                let mut r = v;
                for i in (0..counts.len()).rev() {
                    values[i] = r % counts[i];
                    r /= counts[i];
                }
                let mut key: Vec<(&'static str, u64)> = vec![("series", n as u64)];
                key.extend(rest.iter().copied().zip(values.iter().copied()));
                if n_tiles < 2 {
                    let im = lf.image(n, e, key);
                    lf.images.push(im);
                    continue;
                }
                let mut parts = Vec::new();
                for m in 0..n_tiles {
                    let mut k2 = key.clone();
                    k2.push(("tile", m));
                    let im = lf.image(n, e, k2);
                    parts.push(lf.tiles.len());
                    lf.tiles.push(im);
                }
                let canvas = lf.canvas(&entries, &parts, &e.name, path)?;
                let first = &lf.tiles[parts[0]];
                let mut whole = Image { index: key, tiled: false, mosaic: None, ..first.clone() };
                let (yi, xi) = (3, 4);
                let y0 = canvas.0.iter().map(|t| t.1).min().unwrap();
                let x0 = canvas.0.iter().map(|t| t.2).min().unwrap();
                let height = canvas.0.iter().map(|t| t.1 + lf.tiles[t.0].shape[yi] as i64).max().unwrap() - y0;
                let width = canvas.0.iter().map(|t| t.2 + lf.tiles[t.0].shape[xi] as i64).max().unwrap() - x0;
                whole.shape[yi] = height as u64;
                whole.shape[xi] = width as u64;
                whole.mosaic = Some(canvas);
                lf.images.push(whole);
            }
        }
        lf.entries = entries;
        Ok(lf)
    }

    fn image(&self, n: usize, e: &Entry, key: Vec<(&'static str, u64)>) -> Image {
        let lay = &self.layouts[n];
        let stride = |a: &str| lay.stride.iter().find(|(x, _)| x == a).map_or(0, |(_, v)| *v);
        let offset = OTHER_INDICES.iter()
            .map(|l| key.iter().find(|(k, _)| k == l).map_or(0, |(_, v)| *v) * stride(l)).sum();
        let mut shape: Vec<u64> = ["t", "c", "z"].iter().map(|a| lay.get(a).unwrap_or(1)).collect();
        shape.push(lay.get("y").unwrap_or(1));
        shape.push(lay.get("x").unwrap_or(1));
        let mut axes = String::from("tczyx");
        if lay.samples > 1 {
            shape.push(lay.samples);
            axes.push('s');
        }
        Image { series: n, index: key, name: e.name.clone(), axes, shape, dtype: lay.dtype, offset,
                tiled: lay.get("tile").unwrap_or(1) > 1, mosaic: None }
    }

    /// `_mosaic`: the tiles placed at their stage positions, a whole number of pixels
    /// from the canvas corner (rounded half to even, as Python's round).
    fn canvas(&self, entries: &[Entry], parts: &[usize], name: &str, path: &str)
              -> Result<Canvas> {
        let mut placed = Vec::new();
        for &t in parts {
            let md = self.tile_metadata(entries, &self.tiles[t])?;
            let get = |l: &[(&str, Quantity)], a: &str| l.iter().find(|(k, _)| *k == a).map(|(_, q)| *q);
            let (Some(py), Some(px), Some(sy), Some(sx)) = (get(&md.position, "y"), get(&md.position, "x"),
                                                            get(&md.pixel_sizes, "y"), get(&md.pixel_sizes, "x")) else {
                return Err(unsupported(format!(
                    "{}: tiles='mosaic': the tiles of {} have no stage position (TileScanInfo with SwapXY / FlipX / \
                     FlipY set is not verified): read them as separate tiles", repr(path), repr(name))));
            };
            let sy = to(sy, py.unit).ok_or_else(|| corrupt("a pixel size in another kind of unit"))?.value;
            let sx = to(sx, px.unit).ok_or_else(|| corrupt("a pixel size in another kind of unit"))?.value;
            placed.push((t, py, px, sy, sx));
        }
        let y0 = placed.iter().map(|p| p.1.value).fold(f64::INFINITY, f64::min);
        let x0 = placed.iter().map(|p| p.2.value).fold(f64::INFINITY, f64::min);
        let tiles = placed.iter().map(|(t, y, x, sy, sx)| {
            (*t, ((y.value - y0) / sy).round_ties_even() as i64, ((x.value - x0) / sx).round_ties_even() as i64)
        }).collect();
        let corner = [Quantity { value: y0, unit: placed[0].1.unit }, Quantity { value: x0, unit: placed[0].2.unit }];
        Ok((tiles, corner))
    }

    fn tile_metadata(&self, entries: &[Entry], im: &Image) -> Result<Metadata> {
        let tile = im.tiled.then(|| im.index.iter().find(|(k, _)| *k == "tile").map_or(0, |(_, v)| *v as usize));
        metadata(&entries[im.series].facts, im.shape[1], im.axes.len() == 6, &im.index, tile,
                 self.systems[im.series].as_deref(), &entries[im.series].where_)
    }

    /// The metadata of image `k` (`tile`: of tile `k` of the canvases instead).
    pub fn metadata(&self, k: usize, tile: bool) -> Result<Metadata> {
        let im = if tile { &self.tiles[k] } else { &self.images[k] };
        if let Some((tiles, corner)) = &im.mosaic {
            // the first tile's, placed at the canvas corner
            let mut md = self.tile_metadata(&self.entries, &self.tiles[tiles[0].0])?;
            set(&mut md.position, "y", corner[0]);
            set(&mut md.position, "x", corner[1]);
            return Ok(md);
        }
        self.tile_metadata(&self.entries, im)
    }

    /// The memory block (offset, size) of LOF frame file `path` (`_lof`).
    pub fn lof_block(&self, path: &Path, where_: &str) -> Result<(u64, u64)> {
        if let Some(v) = self.lofs.lock().unwrap_or_else(|e| e.into_inner()).get(path) {
            return Ok(*v);
        }
        let (offset, size) = structure::lof_frame(path)
            .map_err(|e| if e.kind == ErrorKind::Io { e } else {
                corrupt(format!("{where_}: frame {} is not a LOF file", repr(&path.to_string_lossy())))
            })?;
        self.lofs.lock().unwrap_or_else(|e| e.into_inner()).insert(path.to_path_buf(), (offset, size));
        Ok((offset, size))
    }

    /// Whether image `k`'s pixels are planned for the engine (`plan`): a block in a file
    /// or of LOF frames whose samples lie on whole samples; else None and why.
    pub fn engine_reads(&self, k: usize, tile: bool) -> Option<String> {
        let im = if tile { &self.tiles[k] } else { &self.images[k] };
        let e = &self.entries[im.series];
        let l = &self.layouts[im.series];
        if let Block::Frames { frames, .. } = &e.block {
            if !frames.iter().all(|(p, _, _)| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("lof"))) {
                return Some("frame files that are not LOF".into());
            }
        }
        let st = |a: &str| l.stride.iter().find(|(x, _)| x == a).map_or(0, |(_, v)| *v);
        let (sx, sy) = (st("x"), st("y"));
        if l.itemsize == 0 || sx == 0 || !sx.is_multiple_of(l.itemsize) || !sy.is_multiple_of(l.itemsize) {
            return Some("pixels that are no whole number of samples".into());
        }
        if l.channel_offsets.iter().chain(&l.sample_offsets).any(|o| !o.is_multiple_of(l.itemsize)) {
            return Some("samples off their size".into());
        }
        None
    }

    /// The planes of image `k`'s block (`tile`: tile `k`) for `ranges` and the output's
    /// byte `strides` along its axes: [(byte offset in the block, DST offset)], the read
    /// samples' byte offsets in the pixel, and the output's byte stride between samples.
    #[allow(clippy::type_complexity)]
    pub fn planes(&self, k: usize, tile: bool, ranges: &[(i64, i64)], strides: &[i64])
                  -> Result<(Vec<(u64, i64)>, Vec<u64>, i64)> {
        let im = if tile { &self.tiles[k] } else { &self.images[k] };
        let l = &self.layouts[im.series];
        let rgb = l.samples > 1;
        let n = if rgb { 6 } else { 5 };
        if ranges.len() != n || strides.len() != n {
            return Err(corrupt(format!("a Leica read of {} axes for an image of {n}", ranges.len())));
        }
        let st = |a: &str| l.stride.iter().find(|(xx, _)| xx == a).map_or(0, |(_, v)| *v);
        let mut planes: Vec<(u64, i64)> = Vec::new();
        for t in ranges[0].0..ranges[0].1 {
            for c in ranges[1].0..ranges[1].1 {
                for z in ranges[2].0..ranges[2].1 {
                    let base = im.offset + t as u64 * st("t") + l.channel_offsets[c as usize] + z as u64 * st("z");
                    let dst = (t - ranges[0].0) * strides[0] + (c - ranges[1].0) * strides[1] + (z - ranges[2].0) * strides[2];
                    planes.push((base, dst));
                }
            }
        }
        let (s0, s1) = if rgb { ranges[5] } else { (0, 1) };
        let samples: Vec<u64> = (s0..s1).map(|j| l.sample_offsets[j as usize]).collect();
        Ok((planes, samples, if rgb { strides[5] } else { l.itemsize as i64 }))
    }

    /// The layout and block of image `k` (`tile`: tile `k`), and its `where` text.
    pub fn layout_of(&self, k: usize, tile: bool) -> (&Layout, &Block, &str) {
        let im = if tile { &self.tiles[k] } else { &self.images[k] };
        let e = &self.entries[im.series];
        (&self.layouts[im.series], &e.block, &e.where_)
    }

    /// The values a read of rows `y`, columns `x` of `planes` planes counts (`_counted`,
    /// `_read_rows`: per row piece of `raw_task_bytes`, a span when skipping at most
    /// `separate` bytes per row).
    #[allow(clippy::too_many_arguments)]
    pub fn counted(&self, k: usize, tile: bool, planes: usize, y: (i64, i64), x: (i64, i64), raw_task_bytes: u64,
                   separate: u64) -> u64 {
        let (l, _, _) = self.layout_of(k, tile);
        let st = |a: &str| l.stride.iter().find(|(xx, _)| xx == a).map_or(0, |(_, v)| *v);
        let (sy, sx, item) = (st("y"), st("x"), l.itemsize);
        let per_task = (raw_task_bytes / sy.max(1)).max(1);
        let width = (x.1 - x.0).max(1) as u64;
        let lowest = *l.sample_offsets.iter().min().unwrap_or(&0);
        let highest = *l.sample_offsets.iter().max().unwrap_or(&0);
        let row_span = (width - 1) * sx + (highest - lowest) + item;
        let mut total = 0u64;
        let mut y0 = y.0 as u64;
        while y0 < y.1 as u64 {
            let rows_n = (y.1 as u64).min(y0 + per_task) - y0;
            let skipped = (sy as i64 - row_span as i64) * (rows_n as i64 - 1);
            if rows_n == 1 || skipped <= (rows_n as i64 - 1) * separate as i64 {
                total += ((rows_n - 1) * sy + row_span) / item;
            } else {
                total += rows_n * row_span / item;
            }
            y0 += per_task;
        }
        total * planes as u64
    }

    /// The read plan of image `k`'s block (`tile`: tile `k`): `ranges` (start, stop) along
    /// its axes (t, c, z, y, x, and s for RGB), the output's byte `strides` along them.
    /// Returns `plan`'s answer and the values read as the Python reader counts them (per
    /// plane and row piece of `raw_task_bytes`, rows read as one span when the bytes
    /// skipped are at most `separate` per row).
    #[allow(clippy::type_complexity)]
    pub fn plan_block(&self, k: usize, tile: bool, ranges: &[(i64, i64)], strides: &[i64], raw_task_bytes: u64,
                      separate: u64) -> Result<(Vec<[i64; PLAN_COLUMNS]>, (u64, u64, u64), Vec<PathBuf>, u64)> {
        let (planes, samples, sstride) = self.planes(k, tile, ranges, strides)?;
        let n = ranges.len();
        let (rows, codec, extra) = self.plan(k, tile, &planes, ranges[3], ranges[4], &samples,
                                             [strides[3], strides[4], if n == 6 { strides[5] } else { sstride }])?;
        let counted = self.counted(k, tile, planes.len(), ranges[3], ranges[4], raw_task_bytes, separate);
        Ok((rows, codec, extra, counted))
    }

    /// The read plan of image `k` (`tile`: tile `k`): `planes` (each plane's byte offset
    /// in the block and its DST offset in the output), rows `y`, columns `x`, `samples`
    /// (each read sample's byte offset in the pixel), the output's byte `strides` along
    /// rows, columns and samples. Rows give their file as a number into `files`; a block
    /// of LOF frames is mapped onto the frame files (rows no frame holds: left out, the
    /// output must be zero there). Returns the rows and (itemsize, values per pixel,
    /// stored row bytes or 0).
    #[allow(clippy::too_many_arguments)]
    pub fn plan(&self, k: usize, tile: bool, planes: &[(u64, i64)], y: (i64, i64), x: (i64, i64), samples: &[u64],
                strides: [i64; 3]) -> Result<Planned> {
        let im = if tile { &self.tiles[k] } else { &self.images[k] };
        let e = &self.entries[im.series];
        let l = &self.layouts[im.series];
        if let Some(why) = self.engine_reads(k, tile) {
            return Err(unsupported(format!("{}: read by the engine: {why}", e.where_)));
        }
        let st = |a: &str| l.stride.iter().find(|(xx, _)| xx == a).map_or(0, |(_, v)| *v);
        let (sx, sy) = (st("x"), st("y"));
        let values = sx / l.itemsize;
        let ny = l.get("y").unwrap_or(1) as i64;
        let nx = l.get("x").unwrap_or(1) as i64;
        let cols = if sy.is_multiple_of(sx) { (sy / sx) as i64 } else { nx };
        let row_bytes = if sy.is_multiple_of(sx) { 0 } else { sy };
        let mut extra: Vec<PathBuf> = Vec::new();
        let mut rows: Vec<[i64; PLAN_COLUMNS]> = Vec::new();
        let file_of = |p: &Path, extra: &mut Vec<PathBuf>| -> i64 {
            if let Some(i) = self.files.iter().position(|f| f == p) {
                return i as i64;
            }
            if let Some(i) = extra.iter().position(|f| f == p) {
                return (self.files.len() + i) as i64;
            }
            extra.push(p.to_path_buf());
            (self.files.len() + extra.len() - 1) as i64
        };
        for (base, dst) in planes {
            for (j, s) in samples.iter().enumerate() {
                let total = base + s;
                let in_pixel = total % sx;
                let idx = (in_pixel / l.itemsize) as i64;
                let start = total - in_pixel;                      // the plane's first pixel
                let at_dst = dst + j as i64 * strides[2];
                match &e.block {
                    Block::File { path, offset, .. } => {
                        let f = file_of(path, &mut extra);
                        rows.push([f, (offset + start) as i64, 0, 0, -1, ny, cols, y.0, y.1, x.0, x.1, idx, idx + 1,
                                   at_dst, strides[0], strides[1], strides[2]]);
                    }
                    Block::Frames { frames, .. } => {
                        // runs of rows that lie in one frame
                        let row_span = |r: i64| (start + r as u64 * sy + x.0 as u64 * sx,
                                                 start + r as u64 * sy + (x.1 as u64) * sx);
                        let mut r = y.0;
                        while r < y.1 {
                            let (a, b) = row_span(r);
                            let frame = frames.iter().find(|(_, o, n)| *o <= a && b <= o + n);
                            let Some((fp, fo, fsz)) = frame else {
                                if frames.iter().any(|(_, o, n)| a < o + n && *o < b) {
                                    return Err(unsupported(format!("{}: a row across XLIF frame files", e.where_)));
                                }
                                r += 1;                             // no frame: zeros
                                continue;
                            };
                            let mut r1 = r + 1;
                            while r1 < y.1 {
                                let (a2, b2) = row_span(r1);
                                if !(*fo <= a2 && b2 <= fo + fsz) {
                                    break;
                                }
                                r1 += 1;
                            }
                            let (lof_offset, _) = self.lof_block(fp, &e.where_)?;
                            let f = file_of(fp, &mut extra);
                            // the plane's start as an offset in the frame file (rows r.. of it)
                            let first_row = start + r as u64 * sy - fo;
                            rows.push([f, (lof_offset + first_row) as i64, 0, 0, -1, r1 - r, cols, 0, r1 - r, x.0, x.1,
                                       idx, idx + 1, at_dst + (r - y.0) * strides[0], strides[0], strides[1], strides[2]]);
                            r = r1;
                        }
                    }
                }
            }
        }
        Ok((rows, (l.itemsize, values, row_bytes), extra))
    }
}
