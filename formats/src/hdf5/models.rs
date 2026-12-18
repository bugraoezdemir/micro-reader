//! The images of HDF5 files, as micro-reader's HDF5 backends build them with h5py
//! (Workplan MR5 / MR56: the models in Rust, Python only binds): which layout a file has
//! (`classify`, backends/_hdf5.py), and the images of each layout -- Luxendo stacks and
//! Fiji HDF5 (backends/hdf5.py), ilastik datasets (backends/ilastik.py).
//!
//! An image is a grid of datasets (t x c cells, each `zyx` or `yx`), or one dataset read
//! in its own axis order. Every refusal and warning has the Python backend's text.

use std::path::Path;

use super::objects::TypeDesc;
use super::plan::{self, Plan};
use super::tree::{attr_value, value, Node, Tree, Value};
use crate::error::{Error, ErrorKind, Result};
use crate::model::{Channel, Metadata, Quantity};
use crate::text::repr;
use crate::units::quantity_of;

/// Datasets `classify` looks at, at most, for axistags / element_size_um.
pub const MAX_VISITED: usize = 2000;

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn basename(p: &str) -> String {
    Path::new(p).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// `^prefix\d{n,}$`.
pub(crate) fn numbered(name: &str, prefix: char, at_least: usize) -> bool {
    let mut c = name.chars();
    c.next() == Some(prefix) && {
        let rest: String = c.collect();
        rest.len() >= at_least && rest.chars().all(|d| d.is_ascii_digit())
    }
}

// ---------------------------------------------------------------- values

/// A small dataset's value (`_as_bytes`, `h5["metadata"][()]`): shape () or (1,).
pub fn small_value(tree: &Tree, n: &Node) -> Option<Value> {
    let o = tree.object(n).ok()?;
    let ds = o.dataset.as_ref()?;
    let shape = ds.shape.as_ref()?;
    if !(shape.is_empty() || shape == &vec![1]) {
        return None;
    }
    let size = ds.dtype.size as usize;
    let data = match ds.layout {
        "compact" => ds.compact.clone(),
        "contiguous" => tree.read(n.file, ds.address?, size).ok()?,
        _ => return None,
    };
    let strings = match ds.dtype.desc {
        TypeDesc::VlenString { .. } => Some(tree.vlen(n.file, &data, 1).ok()?),
        _ => None,
    };
    Some(value(&ds.dtype.desc, &data, strings.as_ref(), 1))
}

/// `_as_bytes`: a small dataset's value as bytes (b'' otherwise).
fn as_bytes(tree: &Tree, n: &Node) -> Vec<u8> {
    match small_value(tree, n) {
        Some(Value::Strs(v)) => v.first().map(|s| s.as_bytes().to_vec()).unwrap_or_default(),
        Some(Value::Bytes(v)) => v.first().cloned().unwrap_or_default(),
        Some(other) => other.text().unwrap_or_default().into_bytes(),
        None => Vec::new(),
    }
}

/// `attr_text`.
pub fn attr_text(tree: &Tree, n: &Node, key: &str) -> Option<String> {
    let a = tree.attr(n, key)?;
    attr_value(tree, n, &a).text()
}

/// A dataset's descriptor: (shape, numpy dtype, chunk shape or None).
pub fn dataset_of(tree: &Tree, n: &Node) -> Option<(Vec<u64>, String, Option<Vec<u64>>)> {
    let o = tree.object(n).ok()?;
    let ds = o.dataset.as_ref()?;
    let chunks = (ds.layout == "chunked").then(|| ds.chunk.clone());
    Some((ds.shape.clone()?, ds.dtype.numpy.clone(), chunks))
}

/// numpy's dtype in native byte order (`newbyteorder("=")`).
fn native(numpy: &str) -> String {
    match numpy.strip_prefix(['<', '>']) {
        Some(rest) => format!("={rest}"),
        None => numpy.to_string(),
    }
}

/// numpy's kind of a dtype string ('b', 'i', 'u', 'f', ...).
fn kind_of(numpy: &str) -> char {
    numpy.trim_start_matches(['<', '>', '=', '|']).chars().next().unwrap_or('V')
}

/// `datetime.fromisoformat` of a time stamp (Imaris time points, Luxendo stamps): microseconds since 0001-01-01 (exact,
/// as Python's datetime differences are).
pub fn iso_micros(text: &str) -> Option<i64> {
    let mut t = text.trim();
    // a time zone: Z or +HH:MM: the time in UTC
    let mut offset: i64 = 0;
    if let Some(r) = t.strip_suffix('Z') {
        t = r;
    } else if t.len() > 6 && t.contains(['T', ' ']) {
        let tail = &t[t.len() - 6..];
        let b = tail.as_bytes();
        if (b[0] == b'+' || b[0] == b'-') && b[3] == b':' {
            let h: i64 = tail[1..3].parse().ok()?;
            let m: i64 = tail[4..6].parse().ok()?;
            offset = (h * 60 + m) * 60_000_000 * if b[0] == b'-' { -1 } else { 1 };
            t = &t[..t.len() - 6];
        }
    }
    let (date, time) = match t.find([' ', 'T']) {
        Some(k) => (&t[..k], &t[k + 1..]),
        None => (t, ""),
    };
    let d: Vec<&str> = date.split('-').collect();
    if d.len() != 3 || d[0].len() != 4 || d[1].len() != 2 || d[2].len() != 2 {
        return None;
    }
    let (y, m, day): (i64, i64, i64) = (d[0].parse().ok()?, d[1].parse().ok()?, d[2].parse().ok()?);
    if !(1..=12).contains(&m) || !(1..=31).contains(&day) {
        return None;
    }
    let mut micros: i64 = 0;
    if !time.is_empty() {
        let (hms, frac) = match time.split_once('.') {
            Some((a, b)) => (a, b),
            None => (time, ""),
        };
        let p: Vec<&str> = hms.split(':').collect();
        if !(2..=3).contains(&p.len()) || p.iter().any(|x| x.len() != 2 || !x.chars().all(|c| c.is_ascii_digit())) {
            return None;
        }
        let h: i64 = p[0].parse().ok()?;
        let mi: i64 = p[1].parse().ok()?;
        let s: i64 = if p.len() == 3 { p[2].parse().ok()? } else { 0 };
        if !frac.is_empty() && (!frac.chars().all(|c| c.is_ascii_digit()) || frac.len() > 6) {
            return None;
        }
        let f: i64 = if frac.is_empty() { 0 } else { format!("{frac:0<6}").parse().ok()? };
        micros = ((h * 60 + mi) * 60 + s) * 1_000_000 + f;
    }
    // days from the civil date (proleptic Gregorian)
    let (yy, mm) = if m <= 2 { (y - 1, m + 9) } else { (y, m - 3) };
    let era = yy.div_euclid(400);
    let yoe = yy - era * 400;
    let doy = (153 * mm + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe;
    Some(days * 86_400_000_000 + micros - offset)
}

// ---------------------------------------------------------------- which layout

/// `_datasets_with`: paths of the datasets carrying `attribute`, in name order: at most
/// `limit`, among the first `cap` datasets.
pub fn datasets_with(tree: &Tree, attribute: &str, limit: Option<usize>, cap: Option<usize>) -> Result<Vec<String>> {
    let mut found = Vec::new();
    let mut seen = 0usize;
    tree.visit(&tree.root(), &mut |name, _node, obj| {
        if obj.kind != "dataset" {
            return false;
        }
        seen += 1;
        if obj.attrs.iter().any(|a| a.name == attribute) {
            found.push(name.to_string());
        }
        limit.is_some_and(|l| found.len() >= l) || cap.is_some_and(|c| seen >= c)
    })?;
    found.sort();
    Ok(found)
}

/// `classify`: "ims", "bdv", "ilastik-project", "ilastik", "luxendo", "fiji-hdf5" or None.
pub fn classify(tree: &Tree) -> Result<Option<&'static str>> {
    let root = tree.root();
    let names = tree.keys(&root);
    if let Some(ds) = tree.get(&root, "DataSet").filter(|n| tree.is_group(n)) {
        if tree.keys(&ds).iter().any(|n| n.starts_with("ResolutionLevel ")) {
            return Ok(Some("ims"));
        }
    }
    let setups: Vec<Node> = names.iter().filter(|n| numbered(n, 's', 2))
        .filter_map(|n| tree.get(&root, n).filter(|g| tree.is_group(g))).collect();
    if names.iter().any(|n| numbered(n, 't', 5)) && setups.iter().any(|s| tree.keys(s).iter().any(|k| k == "resolutions")) {
        return Ok(Some("bdv"));
    }
    if names.iter().any(|n| n == "workflowName" || n == "ilastikVersion") {
        return Ok(Some("ilastik-project"));
    }
    if !datasets_with(tree, "axistags", Some(1), Some(MAX_VISITED))?.is_empty() {
        return Ok(Some("ilastik"));
    }
    let data = tree.get(&root, "Data").filter(|n| tree.is_dataset(n));
    let metadata = tree.get(&root, "metadata").filter(|n| tree.is_dataset(n));
    if let (Some(_), Some(m)) = (data, metadata) {
        if as_bytes(tree, &m).windows(21).any(|w| w == b"processingInformation") {
            return Ok(Some("luxendo"));
        }
    }
    if !datasets_with(tree, "element_size_um", Some(1), Some(MAX_VISITED))?.is_empty() {
        return Ok(Some("fiji-hdf5"));
    }
    Ok(None)
}

// ---------------------------------------------------------------- images

/// Where an image's pixels are.
#[derive(Debug, Clone)]
pub enum Source {
    /// one dataset in the image's own axis order
    One(Node),
    /// t x c cells (None: missing, zeros), each a `zyx` or `yx` dataset of the image's
    /// z, y, x
    Grid { cells: Vec<Vec<Option<Node>>> },
    /// t x c files of a Luxendo experiment, opened when read and checked against their
    /// place when first read
    Files(super::luxendo::Cells),
    /// a BigDataViewer mosaic: its tiles (numbers into `Files::images`) with their
    /// corners (y, x) on the canvas, in drawing order; Python draws them
    Mosaic(Vec<(usize, i64, i64)>),
}

#[derive(Debug, Clone)]
pub struct Image {
    pub axes: String,
    pub shape: Vec<u64>,
    /// numpy's dtype string
    pub dtype: String,
    pub name: String,
    pub own_name: Option<String>,
    /// a label that tells images of one name apart (`_naming`)
    pub label: Option<String>,
    pub index: Vec<(&'static str, i64)>,
    pub read_unit: Option<Vec<u64>>,
    pub source: Source,
    /// level 0's metadata (a pyramid's other levels: None, scaled from level 0)
    pub metadata: Option<Metadata>,
    /// the images of its pyramid (numbers into `Files::images`), full size first
    pub pyramid: Vec<usize>,
    pub listed: bool,
    /// warnings given when the metadata is read: (kind, text)
    pub notes: Vec<(&'static str, String)>,
    /// a Luxendo stack that is mirrored or turned: its affine from its own coordinates
    /// (pixel index times pixel size) into Luxendo's sample frame, instead of a position
    /// (level 0 only)
    pub edge: Option<super::luxendo::M4>,
}

/// The images of an HDF5 file of one layout.
pub struct Files {
    pub format: &'static str,
    pub tree: Tree,
    pub images: Vec<Image>,
    /// (kind, text), in the order the Python backend warns
    pub warnings: Vec<(&'static str, String)>,
    /// the images' positions are in one frame: system "stage" (Imaris), "sample" (Luxendo,
    /// [`Files::system`])
    pub placed: bool,
    /// the file opened (a Luxendo experiment: its folder)
    pub path: std::path::PathBuf,
    /// a Luxendo experiment's link files that said which files should exist
    pub link_files: Vec<std::path::PathBuf>,
    /// files checked against their place (Luxendo)
    checked: std::sync::Mutex<std::collections::HashSet<std::path::PathBuf>>,
    /// a BigDataViewer dataset's placements and the roles of its images
    pub bdv: Option<super::bigdataviewer::State>,
    /// the files every image is made of (a BigDataViewer XML's pixel files), when the
    /// model says
    pub members: Option<Vec<std::path::PathBuf>>,
}

/// `_sizes`: `element_size_um` (z, y, x) as pixel sizes; none when absent, not positive,
/// or exactly 1, 1, 1 (uncalibrated).
fn element_sizes(tree: &Tree, n: &Node) -> Vec<(char, Quantity)> {
    let Some(a) = tree.attr(n, "element_size_um") else { return Vec::new() };
    let Some(values) = attr_value(tree, n, &a).floats() else { return Vec::new() };
    if values.is_empty() || values.iter().all(|v| *v == 1.0) {
        return Vec::new();
    }
    let axes: Vec<char> = "zyx".chars().collect();
    let k = values.len().min(3);
    let axes = &axes[3 - k..];
    let vals = &values[values.len() - k..];
    axes.iter().zip(vals).filter_map(|(a, v)| quantity_of(*v, Some("micrometer"), true, None).map(|q| (*a, q))).collect()
}

/// The Python reader's `quantity(value, unit)` of a JSON value.
fn json_quantity(v: Option<&serde_json::Value>, unit: &str) -> Option<Quantity> {
    let x = match v? {
        serde_json::Value::Number(n) => n.as_f64()?,
        serde_json::Value::String(s) => crate::value::py_float(s)?,
        serde_json::Value::Bool(b) => *b as i64 as f64,
        _ => return None,
    };
    quantity_of(x, Some(unit), true, None)
}

fn truthy(v: Option<&serde_json::Value>) -> bool {
    match v {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(b)) => *b,
        Some(serde_json::Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0),
        Some(serde_json::Value::String(s)) => !s.is_empty(),
        Some(serde_json::Value::Array(a)) => !a.is_empty(),
        Some(serde_json::Value::Object(o)) => !o.is_empty(),
    }
}

/// Python's `str` of a JSON value.
fn py_str(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Null => "None".into(),
        serde_json::Value::Bool(b) => if *b { "True".into() } else { "False".into() },
        other => other.to_string(),
    }
}

/// `BAND`: `(\d+(?:\.\d+)?)\s*([-/])\s*(\d+(?:\.\d+)?)`, searched: (a, sep, b).
fn band(text: &str) -> Option<(f64, char, f64)> {
    let c: Vec<char> = text.chars().collect();
    let number = |i: usize| -> Option<usize> {
        let mut k = i;
        while k < c.len() && c[k].is_ascii_digit() {
            k += 1;
        }
        if k == i {
            return None;
        }
        if k + 1 < c.len() && c[k] == '.' && c[k + 1].is_ascii_digit() {
            k += 1;
            while k < c.len() && c[k].is_ascii_digit() {
                k += 1;
            }
        }
        Some(k)
    };
    for i in 0..c.len() {
        let Some(e1) = number(i) else { continue };
        // greedy \d+ then backtracking: the first number's end can be any digit position
        for end1 in (i + 1..=e1).rev() {
            let mut k = end1;
            while k < c.len() && c[k].is_whitespace() {
                k += 1;
            }
            if k >= c.len() || !(c[k] == '-' || c[k] == '/') {
                continue;
            }
            let sep = c[k];
            k += 1;
            while k < c.len() && c[k].is_whitespace() {
                k += 1;
            }
            if let Some(e2) = number(k) {
                let a: f64 = c[i..end1].iter().collect::<String>().parse().ok()?;
                let b: f64 = c[k..e2].iter().collect::<String>().parse().ok()?;
                return Some((a, sep, b));
            }
        }
    }
    None
}

/// `_luxendo_metadata`.
pub(super) fn luxendo_metadata(tree: &Tree, root: &Node, ds: &Node) -> Metadata {
    let text = tree.get(root, "metadata").and_then(|m| small_value(tree, &m)).and_then(|v| match v {
        Value::Strs(s) => s.first().cloned(),
        Value::Bytes(b) => b.first().map(|x| String::from_utf8_lossy(x).into_owned()),
        _ => None,
    });
    let info: serde_json::Value = text.and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(serde_json::Value::Null);
    let empty = serde_json::Map::new();
    let obj = |v: Option<&serde_json::Value>| -> serde_json::Map<String, serde_json::Value> {
        v.and_then(|x| x.as_object()).cloned().unwrap_or_else(|| empty.clone())
    };
    let process = obj(info.get("processingInformation"));
    let mut sizes = element_sizes(tree, ds);
    if sizes.is_empty() {
        let voxel = obj(process.get("voxel_size_um").filter(|v| truthy(Some(v))));
        for (axis, key) in [('x', "width"), ('y', "height"), ('z', "depth")] {
            if let Some(q) = json_quantity(voxel.get(key), "micrometer") {
                sizes.push((axis, q));
            }
        }
    }
    let meta = obj(info.get("metaData"));
    let lasers: Vec<&serde_json::Value> = meta.get("lasers").and_then(|l| l.as_array()).map(|l| {
        l.iter().filter(|x| x.is_object() && truthy(x.get("on"))
                        && x.get("name").map_or(String::new(), py_str).to_uppercase() != "LED").collect()
    }).unwrap_or_default();
    let excitation = if lasers.len() == 1 { json_quantity(lasers[0].get("wavelength_nm"), "nanometer") } else { None };
    let branch = obj(obj(info.get("imagingBranch").filter(|v| truthy(Some(v)))).get("detection"));
    let mut wheels: Vec<(Option<String>, Option<serde_json::Value>)> = Vec::new();
    if let Some(list) = meta.get("filterwheels").and_then(|w| w.as_array()) {
        for w in list.iter().filter(|w| w.is_object()) {
            let key = w.get("name").map(py_str);
            let sel = w.get("selection").cloned();
            match wheels.iter_mut().find(|(k, _)| *k == key) {
                Some(e) => e.1 = sel,
                None => wheels.push((key, sel)),
            }
        }
    }
    let selected: Vec<serde_json::Value> = branch.get("filterwheels").and_then(|f| f.as_array()).map(|names| {
        names.iter().filter_map(|name| {
            let key = Some(py_str(name));
            wheels.iter().find(|(k, _)| *k == key).and_then(|(_, v)| v.clone()).filter(|v| truthy(Some(v)))
        }).collect()
    }).unwrap_or_default();
    let mut emission = None;
    if selected.len() == 1 {
        if let Some((a, sep, b)) = band(&py_str(&selected[0])) {
            emission = quantity_of(if sep == '-' { (a + b) / 2.0 } else { a }, Some("nanometer"), true, None);
        }
    }
    let name = process.get("channel_description").filter(|v| truthy(Some(v))).map(py_str);
    Metadata { pixel_sizes: sizes, channels: vec![Channel { name, emission, excitation, ..Default::default() }],
               ..Default::default() }
}

#[allow(clippy::too_many_arguments)]
fn image(axes: &str, shape: Vec<u64>, dtype: String, name: String, index: Vec<(&'static str, i64)>,
         read_unit: Option<Vec<u64>>, source: Source, metadata: Option<Metadata>) -> Image {
    Image { axes: axes.into(), shape, dtype, name, own_name: None, label: None, index, read_unit, source, metadata,
            pyramid: Vec::new(), listed: true, notes: Vec::new(), edge: None }
}

/// `_luxendo`: `Data` and its lower resolutions `Data_<a>_<b>_<c>`.
fn luxendo(tree: &Tree, path: &str, all_levels: bool) -> Result<Vec<Image>> {
    let root = tree.root();
    let base = tree.get(&root, "Data").ok_or_else(|| corrupt(format!("{}: no dataset Data", repr(path))))?;
    let (shape, _, _) = dataset_of(tree, &base).ok_or_else(|| corrupt(format!("{}: Data is no dataset", repr(path))))?;
    if shape.len() != 3 {
        return Err(unsupported(format!("{}: Luxendo Data with {} axes (z, y, x expected)", repr(path), shape.len())));
    }
    let level_name = |n: &str| -> bool {
        n.strip_prefix("Data_").is_some_and(|r| {
            let parts: Vec<&str> = r.split('_').collect();
            parts.len() == 3 && parts.iter().all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
        })
    };
    let mut levels: Vec<(String, u64)> = tree.keys(&root).into_iter().filter(|n| level_name(n))
        .map(|n| {
            let size = tree.get(&root, &n).and_then(|d| dataset_of(tree, &d)).map_or(0, |(s, _, _)| s.iter().product());
            (n, size)
        }).collect();
    levels.sort_by_key(|(_, s)| std::cmp::Reverse(*s));
    let mut meta = luxendo_metadata(tree, &root, &base);
    let edge = super::luxendo::place_alone(tree, &root, &mut meta);
    let mut images = Vec::new();
    let names: Vec<String> = std::iter::once("Data".to_string()).chain(levels.into_iter().map(|(n, _)| n)).collect();
    for (r, name) in names.iter().enumerate() {
        let ds = tree.get(&root, name).ok_or_else(|| corrupt(format!("{}: no dataset {}", repr(path), repr(name))))?;
        let (s, dtype, chunks) = dataset_of(tree, &ds).ok_or_else(|| corrupt(format!("{}: {} is no dataset", repr(path), repr(name))))?;
        let index: Vec<(&'static str, i64)> = if all_levels || r > 0 { vec![("series", 0), ("resolution", r as i64)] }
                                               else { vec![("series", 0)] };
        let mut im = image("tczyx", [1, 1].into_iter().chain(s.iter().copied()).collect(), native(&dtype), basename(path),
                           index, chunks.map(|c| [1, 1].into_iter().chain(c).collect()),
                           Source::Grid { cells: vec![vec![Some(ds)]] }, (r == 0).then(|| meta.clone()));
        im.listed = all_levels || r == 0;
        if r == 0 {
            im.edge = edge;
        }
        images.push(im);
    }
    let pyramid: Vec<usize> = (0..images.len()).collect();
    for im in images.iter_mut() {
        im.pyramid = pyramid.clone();
    }
    Ok(images)
}

/// `_fiji`: datasets with `element_size_um`; `t<n>/channel<n>` ones make one image.
fn fiji(tree: &Tree, path: &str, warnings: &mut Vec<(&'static str, String)>) -> Result<Vec<Image>> {
    let root = tree.root();
    let names = datasets_with(tree, "element_size_um", None, None)?;
    let where_ = basename(path);
    let time_channel = |n: &str| -> Option<(u64, u64)> {
        let n = n.strip_prefix('/').unwrap_or(n);
        let (t, c) = n.split_once('/')?;
        let t = t.strip_prefix('t').filter(|d| !d.is_empty() && d.chars().all(|x| x.is_ascii_digit()))?;
        let c = c.strip_prefix("channel").filter(|d| !d.is_empty() && d.chars().all(|x| x.is_ascii_digit()))?;
        Some((t.parse().ok()?, c.parse().ok()?))
    };
    let matched: Vec<Option<(u64, u64)>> = names.iter().map(|n| time_channel(n)).collect();
    let node = |n: &str| tree.get(&root, n).ok_or_else(|| corrupt(format!("{where_}: no dataset {}", repr(n))));
    if !names.is_empty() && matched.iter().all(Option::is_some) {
        let mut grid: Vec<((u64, u64), &String)> = Vec::new();
        for (m, n) in matched.iter().zip(&names) {
            let key = m.unwrap();
            match grid.iter_mut().find(|(k, _)| *k == key) {
                Some(e) => e.1 = n,
                None => grid.push((key, n)),
            }
        }
        let mut times: Vec<u64> = grid.iter().map(|(k, _)| k.0).collect();
        times.sort();
        times.dedup();
        let mut channels: Vec<u64> = grid.iter().map(|(k, _)| k.1).collect();
        channels.sort();
        channels.dedup();
        let mut shapes = Vec::new();
        let mut dtypes = Vec::new();
        for n in &names {
            let (s, d, _) = dataset_of(tree, &node(n)?).ok_or_else(|| corrupt(format!("{where_}: {} is no dataset", repr(n))))?;
            if !shapes.contains(&s) {
                shapes.push(s);
            }
            let d = native(&d);
            if !dtypes.contains(&d) {
                dtypes.push(d);
            }
        }
        if shapes.len() == 1 && dtypes.len() == 1 && matches!(shapes[0].len(), 2 | 3) {
            let shape = shapes[0].clone();
            let mut cells = Vec::new();
            let mut absent = 0;
            for t in &times {
                let mut row = Vec::new();
                for c in &channels {
                    match grid.iter().find(|(k, _)| *k == (*t, *c)) {
                        Some((_, n)) => row.push(Some(node(n)?)),
                        None => {
                            absent += 1;
                            row.push(None);
                        }
                    }
                }
                cells.push(row);
            }
            if absent > 0 {
                warnings.push(("missing", format!("{where_}: {absent} of {} t / channel datasets are missing: read as zeros",
                                                  times.len() * channels.len())));
            }
            let first = node(&names[0])?;
            let meta = Metadata { pixel_sizes: element_sizes(tree, &first),
                                  channels: vec![Channel::default(); channels.len()], ..Default::default() };
            let mut full = vec![times.len() as u64, channels.len() as u64];
            if shape.len() == 3 { full.extend(&shape) } else { full.push(1); full.extend(&shape) }
            let present = cells.iter().flatten().flatten().next().cloned().unwrap();
            let unit = dataset_of(tree, &present).and_then(|(_, _, c)| c).map(|c| [1, 1].into_iter().chain(c).collect());
            return Ok(vec![image("tczyx", full, dtypes.pop().unwrap(), where_.clone(), vec![("series", 0)], unit,
                                 Source::Grid { cells }, Some(meta))]);
        }
    }
    let mut images = Vec::new();
    for (k, name) in names.iter().enumerate() {
        let ds = node(name)?;
        let (shape, dtype, chunks) = dataset_of(tree, &ds).ok_or_else(|| corrupt(format!("{where_}: {} is no dataset", repr(name))))?;
        if !matches!(shape.len(), 2 | 3) {
            return Err(unsupported(format!("{where_}: dataset {} has {} axes; a Fiji HDF5 dataset records no axis order \
                                            beyond z, y, x", repr(name), shape.len())));
        }
        let meta = Metadata { pixel_sizes: element_sizes(tree, &ds), channels: vec![Channel::default()], ..Default::default() };
        let axes = &"zyx"[3 - shape.len()..];
        images.push(image(axes, shape, native(&dtype), format!("{where_} {name}"), vec![("series", k as i64)], chunks,
                          Source::One(ds), Some(meta)));
    }
    if images.len() > 1 {
        for (im, name) in images.iter_mut().zip(&names) {
            im.own_name = Some(name.clone());
        }
    }
    Ok(images)
}

/// `parse_axistags`: the axis letters of an `axistags` attribute, outermost first.
fn parse_axistags(text: Option<&str>, ndim: usize, where_: &str) -> Result<String> {
    let bad = |why: String| corrupt(format!("{where_}: axistags is not vigra's JSON ({why})"));
    let tags: serde_json::Value = serde_json::from_str(text.unwrap_or("null")).map_err(|e| bad(e.to_string()))?;
    let axes = tags.get("axes").and_then(|a| a.as_array()).ok_or_else(|| bad("'axes'".into()))?;
    let mut keys = Vec::new();
    for a in axes {
        let k = a.get("key").ok_or_else(|| bad("'key'".into()))?;
        keys.push(py_str(k).to_lowercase());
    }
    let stray: Vec<String> = keys.iter().filter(|k| !"tczyx".contains(k.as_str()) || k.chars().count() != 1)
        .map(|k| repr(k)).collect();
    if !stray.is_empty() {
        return Err(unsupported(format!("{where_}: axistags has axes [{}]; micro-reader reads ['t', 'c', 'z', 'y', 'x']",
                                       stray.join(", "))));
    }
    let mut unique = keys.clone();
    unique.sort();
    unique.dedup();
    let listed: Vec<String> = keys.iter().map(|k| repr(k)).collect();
    if unique.len() != keys.len() {
        return Err(corrupt(format!("{where_}: axistags names an axis twice ([{}])", listed.join(", "))));
    }
    if keys.len() != ndim {
        return Err(corrupt(format!("{where_}: axistags names {} axes ({}) for a {ndim}-D dataset", keys.len(), keys.concat())));
    }
    Ok(keys.concat())
}

/// `pixel_sizes` of an ilastik dataset: the axistags' resolutions with `axis_units`.
fn axistag_sizes(tags: Option<&str>, units: Option<&str>) -> Vec<(char, Quantity)> {
    let units: serde_json::Value = match units {
        Some(u) => match serde_json::from_str(u) { Ok(v) => v, Err(_) => return Vec::new() },
        None => serde_json::Value::Object(Default::default()),
    };
    let Some(units) = units.as_object() else { return Vec::new() };
    let Some(tags) = tags.and_then(|t| serde_json::from_str::<serde_json::Value>(t).ok()) else { return Vec::new() };
    let Some(axes) = tags.get("axes").and_then(|a| a.as_array()) else { return Vec::new() };
    let mut res: Vec<(String, Option<serde_json::Value>)> = Vec::new();
    for a in axes {
        let Some(k) = a.get("key") else { return Vec::new() };
        let key = py_str(k).to_lowercase();
        let r = a.get("resolution").cloned();
        match res.iter_mut().find(|(x, _)| *x == key) {
            Some(e) => e.1 = r,
            None => res.push((key, r)),
        }
    }
    let mut out = Vec::new();
    for axis in ['x', 'y', 'z', 't'] {
        let r = res.iter().find(|(k, _)| k.as_str() == axis.to_string()).and_then(|(_, v)| v.clone());
        let unit = units.get(&axis.to_string()).filter(|v| truthy(Some(v))).map(py_str);
        let Some(unit) = unit else { continue };
        let x = match r {
            Some(serde_json::Value::Number(n)) => n.as_f64(),
            Some(serde_json::Value::String(s)) => crate::value::py_float(&s),
            Some(serde_json::Value::Bool(b)) => Some(b as i64 as f64),
            _ => None,
        };
        if let Some(q) = x.and_then(|x| quantity_of(x, Some(&unit), true, None)) {
            out.push((axis, q));
        }
    }
    out
}

/// The ilastik backend's images: every dataset with `axistags`, in its own axis order.
fn ilastik(tree: &Tree, path: &str) -> Result<Vec<Image>> {
    let root = tree.root();
    let names = datasets_with(tree, "axistags", None, None)?;
    if names.is_empty() {
        return Err(unsupported(format!("{}: no dataset with ilastik axistags", repr(path))));
    }
    let base = basename(path);
    let mut images = Vec::new();
    for (k, name) in names.iter().enumerate() {
        let ds = tree.get(&root, name).ok_or_else(|| corrupt(format!("{base}:{name}: no such dataset")))?;
        let where_ = format!("{base}:{name}");
        let (shape, dtype, chunks) = dataset_of(tree, &ds).ok_or_else(|| corrupt(format!("{where_}: not a dataset")))?;
        let tags = attr_text(tree, &ds, "axistags");
        let axes = parse_axistags(tags.as_deref(), shape.len(), &where_)?;
        if !"biuf".contains(kind_of(&dtype)) {
            return Err(unsupported(format!("{where_}: pixel type {} is not an image type", numpy_name(&dtype))));
        }
        let sizes = axistag_sizes(tags.as_deref(), attr_text(tree, &ds, "axis_units").as_deref());
        let n_c = axes.find('c').map_or(1, |i| shape[i]).max(1) as usize;
        let meta = Metadata { pixel_sizes: sizes, channels: vec![Channel::default(); n_c], ..Default::default() };
        let name_shown = if name != "exported_data" { name.clone() } else { base.clone() };
        images.push(image(&axes, shape, dtype, name_shown, vec![("series", k as i64)], chunks, Source::One(ds), Some(meta)));
    }
    Ok(images)
}

/// numpy's name of a dtype string (`str(np.dtype)`).
fn numpy_name(d: &str) -> String {
    let t = d.trim_start_matches(['<', '>', '=', '|']);
    let (k, n) = t.split_at(1);
    let bits = n.parse::<u32>().map(|b| b * 8).unwrap_or(0);
    match k {
        "c" => format!("complex{bits}"),
        "S" => format!("|S{n}"),
        "U" => format!("<U{n}"),
        "V" => format!("|V{n}"),
        "O" => "object".into(),
        _ => d.to_string(),
    }
}

impl Files {
    /// The images of `path` as backend `backend` reads them ("hdf5": Luxendo files and
    /// Fiji HDF5; "ilastik").
    pub fn open(path: &str, backend: &str, mosaic: bool, all_levels: bool) -> Result<Files> {
        if backend == "luxendo" {
            let mut warnings = Vec::new();
            let (tree, images, link_files, root) =
                super::luxendo::open(&|p| Tree::open(p), path, mosaic, all_levels, &mut warnings)?;
            // placed in the sample frame: a position, or an edge into it
            let placed = images.iter().any(|im| im.edge.is_some() || im.metadata.as_ref().is_some_and(|m| m.coordinate_system.is_some()));
            return Ok(Files { format: "luxendo", tree, images, warnings, placed, path: root, link_files,
                              checked: Default::default(), bdv: None, members: None });
        }
        if backend == "bdv" {
            let mut warnings = Vec::new();
            let o = super::bigdataviewer::open(path, mosaic, all_levels, &mut warnings)?;
            return Ok(Files { format: o.format, tree: o.tree, images: o.images, warnings, placed: false, path: path.into(),
                              link_files: Vec::new(), checked: Default::default(), bdv: Some(o.state),
                              members: Some(o.members) });
        }
        let tree = Tree::open(Path::new(path)).map_err(|e| match e.kind {
            ErrorKind::Unsupported => e,
            _ => corrupt(format!("{}: {}", repr(path), e.message)),
        })?;
        let mut warnings = Vec::new();
        let mut placed = false;
        let (format, images) = match backend {
            "ilastik" => ("ilastik", ilastik(&tree, path)?),
            "ims" => {
                let (images, p) = super::imaris::open(&tree, path, all_levels, &mut warnings)?;
                placed = p;
                ("ims", images)
            }
            "hdf5" => match classify(&tree)? {
                Some("luxendo") => {
                    let images = luxendo(&tree, path, all_levels)?;
                    placed = images.iter().any(|im| im.edge.is_some()
                        || im.metadata.as_ref().is_some_and(|m| m.coordinate_system.is_some()));
                    ("luxendo", images)
                }
                Some("fiji-hdf5") => ("fiji-hdf5", fiji(&tree, path, &mut warnings)?),
                _ => return Err(unsupported(format!("{}: not a Luxendo or Fiji HDF5 file", repr(path)))),
            },
            other => return Err(unsupported(format!("no HDF5 model {other:?}"))),
        };
        Ok(Files { format, tree, images, warnings, placed, path: path.into(), link_files: Vec::new(),
                   checked: Default::default(), bdv: None, members: None })
    }

    /// The system the images are placed in when `placed`: Luxendo's sample frame
    /// (`affine_to_sample`), else the stage.
    pub fn system(&self) -> &'static str {
        if self.format == "luxendo" { "sample" } else { "stage" }
    }

    /// Image `k`'s metadata, or None (a pyramid level: level 0's, scaled). A
    /// BigDataViewer image's is worked out here, when first asked for.
    pub fn metadata(&self, k: usize) -> Result<Option<Metadata>> {
        let im = &self.images[k];
        let Some(state) = &self.bdv else { return Ok(im.metadata.clone()) };
        if im.pyramid.first().is_some_and(|&b| b != k) {
            return Ok(None);
        }
        let first_tile = match &im.source {
            Source::Mosaic(canvas) => canvas.first().and_then(|(t, _, _)| match state.roles[*t] {
                super::bigdataviewer::Role::Views(g) => Some(g),
                _ => None,
            }),
            _ => None,
        };
        state.metadata(state.roles[k], first_tile).map(Some)
    }

    /// The read plan of image `k`'s block (`ranges` per image axis; the output's byte
    /// `strides`).
    pub fn plan(&self, k: usize, ranges: &[(u64, u64)], strides: &[i64]) -> Result<Plan> {
        let im = &self.images[k];
        let mut out = Plan::default();
        match &im.source {
            Source::Mosaic(_) => return Err(unsupported("a mosaic is read by its tiles")),
            Source::One(n) => plan::plan(&self.tree, n, ranges, strides, 0, &mut out)?,
            Source::Files(cells) => {
                let (t, c) = (ranges[0], ranges[1]);
                for ti in t.0..t.1 {
                    for ci in c.0..c.1 {
                        let dst = (ti - t.0) as i64 * strides[0] + (ci - c.0) as i64 * strides[1];
                        let path = cells.grid.get(ti as usize).and_then(|r| r.get(ci as usize)).cloned().flatten();
                        let Some(path) = path else {
                            out.fills.push(plan::Fill { dst, shape: ranges[2..].iter().map(|(a, b)| b - a).collect(),
                                                        strides: strides[2..].to_vec(), value: vec![0; itemsize(&im.dtype)] });
                            continue;
                        };
                        let file = self.tree.add(&path)
                            .map_err(|e| corrupt(format!("{}: {}", repr(&path.to_string_lossy()), e.message)))?;
                        let first = self.checked.lock().unwrap_or_else(|e| e.into_inner()).insert(path.clone());
                        if first {
                            let checked = super::luxendo::check(&self.tree, file, cells, ti as usize, ci as usize,
                                                                &im.shape[2..], &im.dtype);
                            if let Err(e) = checked {
                                self.checked.lock().unwrap_or_else(|e| e.into_inner()).remove(&path);
                                return Err(e);
                            }
                        }
                        let n = self.tree.get(&self.tree.root_of(file), &cells.level)
                            .ok_or_else(|| corrupt(format!("{}: no dataset {}", repr(&path.to_string_lossy()), cells.level)))?;
                        plan::plan(&self.tree, &n, &ranges[2..], &strides[2..], dst, &mut out)?;
                    }
                }
            }
            Source::Grid { cells } => {
                let (t, c) = (ranges[0], ranges[1]);
                for ti in t.0..t.1 {
                    for ci in c.0..c.1 {
                        let dst = (ti - t.0) as i64 * strides[0] + (ci - c.0) as i64 * strides[1];
                        let spatial = &ranges[2..];
                        let sst = &strides[2..];
                        match cells.get(ti as usize).and_then(|row| row.get(ci as usize)).cloned().flatten() {
                            None => {
                                out.fills.push(plan::Fill { dst, shape: spatial.iter().map(|(a, b)| b - a).collect(),
                                                            strides: sst.to_vec(), value: vec![0; itemsize(&im.dtype)] });
                            }
                            Some(n) => {
                                let (shape, _, _) = dataset_of(&self.tree, &n)
                                    .ok_or_else(|| corrupt(format!("{} is no dataset", repr(&n.name))))?;
                                if shape.len() == 2 {
                                    // a plane: the image's z of 1
                                    plan::plan(&self.tree, &n, &spatial[1..], &sst[1..], dst, &mut out)?;
                                } else {
                                    plan::plan(&self.tree, &n, spatial, sst, dst, &mut out)?;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Bytes of one element of a numpy dtype string.
pub fn itemsize(dtype: &str) -> usize {
    dtype.trim_start_matches(['<', '>', '=', '|']).get(1..).and_then(|n| n.parse().ok()).unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bands_as_python_finds_them() {
        assert_eq!(band("BP 459-499"), Some((459.0, '-', 499.0)));
        assert_eq!(band("BP 525/50"), Some((525.0, '/', 50.0)));
        assert_eq!(band("LP 600"), None);
        assert_eq!(band("BP 512.5 - 530"), Some((512.5, '-', 530.0)));
    }

    #[test]
    fn axistags() {
        let t = r#"{"axes": [{"key": "z"}, {"key": "y"}, {"key": "x"}, {"key": "c"}]}"#;
        assert_eq!(parse_axistags(Some(t), 4, "w").unwrap(), "zyxc");
        assert!(parse_axistags(Some(t), 3, "w").is_err());
    }
}
