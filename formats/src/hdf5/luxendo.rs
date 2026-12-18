//! Luxendo / Bruker light-sheet experiments (TruLive3D, InVi, MuVi, LCS SPIM) as
//! micro-reader's `luxendo` backend reads them (backends/luxendo.py; Workplan MR5 / MR56:
//! the model in Rust): an experiment folder read as one file.
//!
//! ```text
//! <experiment>/raw/<stack folder>/<camera>_<t>.lux.h5   one stack per camera and time point
//! <experiment>/main_raw.lux.h5 (.ims, ims/stacks/*.ims, bdv.xml + .h5)   link files
//! ```
//!
//! Pixels always come from raw/. Every stack file's place is what its own JSON (the
//! `metadata` dataset the microscope writes into it) says: stack, grid position, channel,
//! objective, camera and time point; folder and file names are never read for it (Bugra,
//! 2026-12-14). One image per stack, grid position, objective and camera, `tczyx` (t the
//! JSON's time point, c the channels by Luxendo channel number). A file whose JSON lacks
//! its place is refused. Of two files at one place, the one whose JSON stamps its
//! acquisition later is read and a warning counts the others: a stack acquired again, which
//! Luxendo saves beside the first as `<name>_R_<n>.lux.h5`. Without a time stamp on each,
//! or with the same one, they are refused; names never decide it. Link files say
//! what should exist: a file one names that raw/ lacks is counted in a warning (it has no
//! JSON to place it). Each file's JSON and Data
//! are checked against its place again when it is first read.
//!
//! A stack scanned as a grid of tiles names each tile `<stack>-x<column>-y<row>`
//! (`stack_0-x01-y00`, JSON `"stack": "0-x01-y00"`). The index (decision ZS-6, Bugra
//! 2026-12-14): `series` the stack, `tile` its grid position row by row (when a stack has
//! several), `view` the objective and camera (when there are several).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use super::models::{dataset_of, iso_micros, luxendo_metadata, small_value, Image, Source};
use super::tree::{Tree, Value};
use crate::error::{Error, ErrorKind, Result};
use crate::model::{Channel, Metadata, Quantity};
use crate::text::repr;
use crate::units::quantity_of;

pub(crate) const RAW: &str = "raw";
pub(crate) const SUFFIX: &str = ".lux.h5";
const MAIN_FILES: [&str; 3] = ["main_raw.lux.h5", "main_processed.lux.h5", "main.lux.h5"];
pub(crate) const LINK_SUFFIXES: [&str; 3] = [".ims", ".h5", ".xml"];
/// groups looked at in a link file before giving up
const MAX_LINK_GROUPS: usize = 1_000_000;

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn text(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

fn name_of(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

fn entries(folder: &Path) -> Vec<(String, PathBuf, bool, bool)> {
    let Ok(rd) = std::fs::read_dir(folder) else { return Vec::new() };
    let mut out: Vec<(String, PathBuf, bool, bool)> = rd.flatten().map(|e| {
        let p = folder.join(e.file_name());
        (e.file_name().to_string_lossy().into_owned(), p.clone(), p.is_file(), p.is_dir())
    }).collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn holds_stacks(folder: &Path) -> bool {
    entries(folder).iter().any(|(n, _, f, _)| *f && n.to_lowercase().ends_with(SUFFIX))
}

fn is_raw(folder: &Path) -> bool {
    name_of(folder).to_lowercase() == RAW && entries(folder).iter().any(|(_, p, _, d)| *d && holds_stacks(p))
}

fn is_root(folder: &Path) -> bool {
    let raw = folder.join(RAW);
    raw.is_dir() && is_raw(&raw)
}

pub(crate) fn is_ims_folder(name: &str) -> bool {
    let l = name.to_lowercase();
    l == "ims" || l.ends_with("_ims")
}

/// `experiment_folder`: the experiment `path` is a part of (the folder holding raw/).
pub fn experiment_folder(path: &Path) -> Option<PathBuf> {
    let path = std::path::absolute(path).ok()?;
    let parent = path.parent().map(Path::to_path_buf).unwrap_or_default();
    if path.is_dir() {
        if is_root(&path) {
            return Some(path);
        }
        if is_raw(&path) {
            return Some(parent);
        }
        if name_of(&parent).to_lowercase() == RAW && holds_stacks(&path) && is_raw(&parent) {
            return parent.parent().map(Path::to_path_buf);
        }
        return None;
    }
    let folder = parent;
    let low = name_of(&path).to_lowercase();
    if low.ends_with(SUFFIX) || low.ends_with(".json") {
        let raw = folder.parent().map(Path::to_path_buf).unwrap_or_default();
        let json_twin = || {
            let t = text(&path);
            PathBuf::from(format!("{}{SUFFIX}", &t[..t.len() - ".json".len()])).exists()
        };
        if name_of(&raw).to_lowercase() == RAW && (low.ends_with(SUFFIX) || json_twin()) {
            return raw.parent().map(Path::to_path_buf);
        }
    }
    if LINK_SUFFIXES.iter().any(|s| low.ends_with(s)) && is_root(&folder) {
        return Some(folder);
    }
    if low.ends_with(".ims") && name_of(&folder).to_lowercase() == "stacks" {
        let ims = folder.parent()?;
        if is_ims_folder(&name_of(ims)) && is_root(ims.parent()?) {
            return ims.parent().map(Path::to_path_buf);
        }
    }
    None
}

// ---------------------------------------------------------------- what the JSON says

/// A value of a stack's identity: a number or text (as Python's str prints it).
#[derive(Debug, Clone, PartialEq)]
enum V {
    Int(i64),
    Str(String),
}

impl V {
    fn s(&self) -> String {
        match self {
            V::Int(i) => i.to_string(),
            V::Str(s) => s.clone(),
        }
    }

    fn repr(&self) -> String {
        match self {
            V::Int(i) => i.to_string(),
            V::Str(s) => repr(s),
        }
    }
}

#[derive(Debug, Clone, Default)]
struct Identity {
    stack: Option<V>,
    /// a grid tile's (column, row): `0-x01-y00` is (1, 0) of stack 0
    grid: Option<(i64, i64)>,
    channel: Option<V>,
    channel_description: Option<String>,
    objective: Option<V>,
    camera: Option<V>,
}

impl Identity {
    fn get(&self, key: &str) -> Option<&V> {
        match key {
            "stack" => self.stack.as_ref(),
            "channel" => self.channel.as_ref(),
            "objective" => self.objective.as_ref(),
            _ => self.camera.as_ref(),
        }
    }
}

/// A grid position as Luxendo writes it, `x01-y00` (case ignored) -> (column, row).
fn grid_of(t: &str) -> Option<(i64, i64)> {
    let low = t.trim().to_lowercase();
    let (x, y) = low.strip_prefix('x')?.split_once("-y")?;
    let num = |d: &str| (!d.is_empty() && d.chars().all(|c| c.is_ascii_digit())).then(|| d.parse::<i64>().ok()).flatten();
    Some((num(x)?, num(y)?))
}

/// A stack as Luxendo's JSON states it: `"2"`, or `"0-x01-y00"` for grid tile (1, 0) of
/// stack 0 -> (stack, grid).
fn stack_of(v: &serde_json::Value) -> Option<(V, Option<(i64, i64)>)> {
    if let Some(n) = int_of(v) {
        return Some((n, None));
    }
    let t = v.as_str()?.trim();
    let (n, grid) = t.split_once('-')?;
    let n = crate::value::py_int(n)?;
    Some((V::Int(n), Some(grid_of(grid)?)))
}

/// A stack and its grid position as Luxendo names them: `0`, `0-x01-y00`.
fn stack_shown(stack: i64, grid: Option<(i64, i64)>) -> String {
    match grid {
        Some((x, y)) => format!("{stack}-x{x:02}-y{y:02}"),
        None => stack.to_string(),
    }
}

/// `_int`: int(str(value).strip()).
fn int_of(v: &serde_json::Value) -> Option<V> {
    let s = match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::Bool(b) => (if *b { "True" } else { "False" }).into(),
        serde_json::Value::Null => return None,
        other => other.to_string(),
    };
    crate::value::py_int(&s).map(V::Int)
}

/// `_text`: str(value).strip(), None when empty.
fn text_of(v: &serde_json::Value) -> Option<V> {
    let s = match v {
        serde_json::Value::Null => return None,
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Bool(b) => (if *b { "True" } else { "False" }).into(),
        other => other.to_string(),
    };
    let t = s.trim().to_string();
    (!t.is_empty()).then_some(V::Str(t))
}

/// `_info`: a file's JSON `metadata` (empty when absent or not a JSON object).
fn info(tree: &Tree, file: usize) -> serde_json::Map<String, serde_json::Value> {
    info_at(tree, &tree.root_of(file))
}

fn info_at(tree: &Tree, root: &super::tree::Node) -> serde_json::Map<String, serde_json::Value> {
    let text = tree.get(root, "metadata").and_then(|m| small_value(tree, &m)).and_then(|v| match v {
        Value::Strs(s) => s.first().cloned(),
        Value::Bytes(b) => b.first().map(|x| String::from_utf8_lossy(x).into_owned()),
        _ => None,
    });
    text.and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()).and_then(|v| v.as_object().cloned())
        .unwrap_or_default()
}

/// `_stated`: what a file's JSON says of its place: (time_point, identity).
fn stated(info: &serde_json::Map<String, serde_json::Value>) -> (Option<V>, Identity) {
    let process = info.get("processingInformation").and_then(|p| p.as_object()).cloned().unwrap_or_default();
    let g = |k: &str| process.get(k);
    let (stack, grid) = g("stack").and_then(stack_of).map_or((None, None), |(s, g)| (Some(s), g));
    (g("time_point").and_then(int_of), Identity {
        stack, grid, channel: g("channel").and_then(int_of),
        channel_description: g("channel_description").and_then(text_of).map(|v| v.s()),
        objective: g("objective").and_then(text_of), camera: g("camera").and_then(text_of),
    })
}

// ---------------------------------------------------------------- placement

/// An affine of x, y and z: rows x, y, z and (0, 0, 0, 1), the shift last.
pub type M4 = [[f64; 4]; 4];

const EYE: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// How far a Luxendo scale may be from the pixel size and still be it: the JSON's
/// values are float32 ones (0.39000002), the file's element size may be read as either.
const SAME_SCALE: f64 = 1e-6;

fn mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[r][k] * b[k][c]).sum();
        }
    }
    out
}

/// `_to_sample`: a stack's affine from pixel index (x, y, z) into Luxendo's sample frame,
/// in micrometres: its JSON's `affine_to_sample`, every entry composed in its order (the
/// rule for affines: all of them are read, micro-reader issue #40 point 2). Luxendo writes
/// three: the centring (-1023.5 for 2048 pixels), the voxel scale (x negative for a
/// mirrored camera) with the stage's translation, and the stage's rotation (45 or 90
/// degrees on a MuVi SPIM, none on others). The result is the affine Luxendo's own
/// BigDataViewer export (bdv.xml) gives each view. None when the JSON gives no affine or
/// a malformed one.
fn to_sample(info: &serde_json::Map<String, serde_json::Value>) -> Option<M4> {
    let list = info.get("processingInformation")?.get("affine_to_sample")?.as_array()?;
    let mut entries = Vec::new();
    for e in list {
        let m = e.get("matrix")?.as_array()?;
        let t = e.get("translation")?.as_array()?;
        if m.len() != 3 || t.len() != 3 {
            return None;
        }
        let mut a = EYE;
        for r in 0..3 {
            let row = m[r].as_array().filter(|row| row.len() == 3)?;
            for c in 0..3 {
                a[r][c] = row[c].as_f64()?;
            }
            a[r][3] = t[r].as_f64()?;
        }
        if !a.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        entries.push(a);
    }
    if entries.is_empty() {
        return None;
    }
    Some(entries.iter().fold(EYE, |out, e| mul(e, &out)))
}

/// Where a stack lies in the sample frame, given its [`to_sample`] affine and pixel sizes:
/// `Ok(position)`, the first pixel's centre, when the affine only scales by the pixel
/// sizes and shifts; else `Err(edge)`, the affine from the image's own coordinates
/// (pixel index times pixel size) into the sample frame: a turned stack (the stage's
/// rotation) or a mirrored camera (a negative x scale, the second camera of a MuVi SPIM).
/// None without x, y and z pixel sizes in micrometres.
#[allow(clippy::type_complexity)]
fn placement(stage: &M4, sizes: &[(char, Quantity)]) -> Option<std::result::Result<Vec<(char, Quantity)>, M4>> {
    let size = |a: char| sizes.iter().find(|(b, _)| *b == a).filter(|(_, q)| q.unit == "micrometer").map(|(_, q)| q.value);
    let px = [size('x')?, size('y')?, size('z')?];
    let mut own = EYE;
    for r in 0..3 {
        for c in 0..3 {
            let v = stage[r][c] / px[c];
            // a scale this close to the pixel size is it
            own[r][c] = if (v.abs() - 1.0).abs() <= SAME_SCALE { v.signum() } else if v.abs() <= SAME_SCALE { 0.0 } else { v };
        }
        own[r][3] = stage[r][3] + 0.0;
    }
    if (0..3).all(|r| (0..3).all(|c| own[r][c] == if r == c { 1.0 } else { 0.0 })) {
        let position = ['x', 'y', 'z'].iter().enumerate()
            .filter_map(|(r, a)| quantity_of(own[r][3], Some("micrometer"), false, None).map(|q| (*a, q))).collect();
        return Some(Ok(position));
    }
    Some(Err(own))
}

/// A stack file opened alone (`multifile=False`): its place, as in an experiment, put
/// into `meta` (a position) or returned (an edge).
pub(super) fn place_alone(tree: &Tree, root: &super::tree::Node, meta: &mut Metadata) -> Option<M4> {
    match placement(&to_sample(&info_at(tree, root))?, &meta.pixel_sizes)? {
        Ok(position) => {
            meta.position = position;
            meta.coordinate_system = Some(0);
            None
        }
        Err(m) => Some(m),
    }
}

// ---------------------------------------------------------------- groups

/// An image's place: (stack, grid position, objective, camera), the last two lower case.
type Key = (i64, Option<(i64, i64)>, String, String);

/// The files of one stack, grid position, objective, camera and channel, by the time
/// point each file's own JSON states.
struct Group {
    /// the raw/ folder of its first file (for messages only)
    folder: String,
    files: BTreeMap<i64, PathBuf>,
    identity: Identity,
    shape: Vec<u64>,
    dtype: String,
    /// level name -> shape, in the file's order
    levels: Vec<(String, Vec<u64>)>,
    chunks: HashMap<String, Option<Vec<u64>>>,
    metadata: Option<Metadata>,
    /// its first file's affine from pixel index into the sample frame ([`to_sample`])
    stage: Option<M4>,
}

impl Group {
    fn new(folder: &str, identity: Identity) -> Group {
        Group { folder: folder.into(), files: BTreeMap::new(), identity, shape: Vec::new(), dtype: String::new(),
                levels: Vec::new(), chunks: HashMap::new(), metadata: None, stage: None }
    }

    fn key(&self) -> Key {
        let i = &self.identity;
        (match &i.stack { Some(V::Int(s)) => *s, _ => 0 }, i.grid,
         i.objective.as_ref().map_or(String::new(), V::s).to_lowercase(),
         i.camera.as_ref().map_or(String::new(), V::s).to_lowercase())
    }

    fn channel(&self) -> i64 {
        match &self.identity.channel { Some(V::Int(c)) => *c, _ => 1 << 30 }
    }
}

fn numpy_native(d: &str) -> String {
    format!("={}", d.trim_start_matches(['<', '>', '=', '|']))
}

fn level_name(n: &str) -> bool {
    n.strip_prefix("Data_").is_some_and(|r| {
        let parts: Vec<&str> = r.split('_').collect();
        parts.len() == 3 && parts.iter().all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
    })
}

/// Every `.lux.h5` file in raw/'s folders: (its folder, its path). Where a file lies
/// only finds it; its place in the experiment is what its own JSON says.
fn stack_files(raw: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    for (folder, folder_path, _, is_dir) in entries(raw) {
        if !is_dir {
            continue;
        }
        for (name, path, is_file, _) in entries(&folder_path) {
            if is_file && name.to_lowercase().ends_with(SUFFIX) {
                out.push((folder.clone(), path));
            }
        }
    }
    out
}

/// When a stack file's acquisition began: its JSON's first time stamp, in microseconds
/// (UTC). The microscope writes it as `processingInformation.acquisition[0].time_stamps[0]`;
/// a top-level `acquisition` is read where that has none.
fn first_stamp(info: &serde_json::Map<String, serde_json::Value>) -> Option<i64> {
    let stamp = |a: Option<&serde_json::Value>| -> Option<i64> {
        iso_micros(a?.get(0)?.get("time_stamps")?.get(0)?.as_str()?)
    };
    stamp(info.get("processingInformation").and_then(|p| p.get("acquisition"))).or_else(|| stamp(info.get("acquisition")))
}

/// The most threads reading the stack files' JSON at once.
const PLACE_THREADS: usize = 16;

/// One file's place: its time point (None: not stated), its identity, and when its
/// acquisition began ([`first_stamp`]).
type Place = Result<(Option<V>, Identity, Option<i64>)>;

/// What each file's own JSON (the `metadata` dataset the microscope writes into it)
/// says of its place: (time point, identity, first time stamp). Read in parallel: an
/// experiment holds a file per stack, grid position, channel, camera and time point, often
/// thousands.
fn places(paths: &[PathBuf]) -> Vec<Place> {
    let one = |path: &PathBuf| -> Place {
        let tree = Tree::open(path).map_err(|e| corrupt(format!("{}: {}", repr(&text(path)), e.message)))?;
        let info = info(&tree, 0);
        let (time_point, identity) = stated(&info);
        Ok((time_point, identity, first_stamp(&info)))
    };
    let n = std::thread::available_parallelism().map_or(4, |n| n.get()).min(PLACE_THREADS).min(paths.len()).max(1);
    let mut out: Vec<Option<Place>> = (0..paths.len()).map(|_| None).collect();
    std::thread::scope(|scope| {
        let one = &one;
        let workers: Vec<_> = (0..n).map(|k| scope.spawn(move || {
            paths.iter().enumerate().skip(k).step_by(n).map(|(i, p)| (i, one(p))).collect::<Vec<_>>()
        })).collect();
        for w in workers {
            for (i, r) in w.join().expect("a thread reading Luxendo JSON panicked") {
                out[i] = Some(r);
            }
        }
    });
    out.into_iter().map(|r| r.expect("every file read")).collect()
}

/// `_identify`: what a group's first file holds (its place is already read).
fn identify(tree: &Tree, g: &mut Group) -> Result<()> {
    let path = g.files.values().next().unwrap().clone();
    let p = repr(&text(&path));
    let file = tree.add(&path).map_err(|e| corrupt(format!("{p}: {}", e.message)))?;
    let root = tree.root_of(file);
    let data = tree.get(&root, "Data").and_then(|n| dataset_of(tree, &n).map(|d| (n, d)));
    let Some((data, (shape, dtype, _))) = data.filter(|(_, (s, _, _))| s.len() == 3) else {
        return Err(corrupt(format!("{p}: not a Luxendo stack (no 3-D Data dataset)")));
    };
    g.stage = to_sample(&info(tree, file));
    g.shape = shape;
    g.dtype = numpy_native(&dtype);
    g.levels = tree.keys(&root).into_iter().filter(|n| level_name(n))
        .filter_map(|n| tree.get(&root, &n).and_then(|d| dataset_of(tree, &d)).map(|(s, _, _)| (n, s))).collect();
    g.chunks.insert("Data".into(), dataset_of(tree, &data).and_then(|(_, _, c)| c));
    for (n, _) in g.levels.clone() {
        let c = tree.get(&root, &n).and_then(|d| dataset_of(tree, &d)).and_then(|(_, _, c)| c);
        g.chunks.insert(n, c);
    }
    g.metadata = Some(luxendo_metadata(tree, &root, &data));
    Ok(())
}

/// `_linked`: an external link's file -> (stack folder, file name) in raw/.
fn linked(filename: &str) -> Option<(String, String)> {
    let parts: Vec<&str> = filename.split(['\\', '/']).filter(|p| !p.is_empty() && *p != ".").collect();
    for k in (0..parts.len()).rev() {
        if parts[k].to_lowercase() == RAW {
            let rest = &parts[k + 1..];
            return (rest.len() == 2).then(|| (rest[0].to_string(), rest[1].to_string()));
        }
    }
    None
}

/// `_links`: the raw stack files a link file's external links name (not followed).
fn links(path: &Path, warnings: &mut Vec<(&'static str, String)>) -> Vec<(String, String)> {
    let tree = match Tree::open(path) {
        Ok(t) => t,
        Err(e) => {
            warnings.push(("composite", format!("{}: cannot be read as a link file ({}): not used", repr(&text(path)), e.message)));
            return Vec::new();
        }
    };
    let mut found = Vec::new();
    let mut seen = 0usize;
    let mut stack = vec![tree.root()];
    // depth first in each group's order, as the recursive walk
    fn walk(tree: &Tree, g: &super::tree::Node, found: &mut Vec<(String, String)>, seen: &mut usize) -> bool {
        let Ok(links) = tree.links(g) else { return false };
        for l in links {
            *seen += 1;
            if *seen > MAX_LINK_GROUPS {
                return true;
            }
            if l.kind == "external" {
                if let Some(t) = linked(&l.file) {
                    found.push(t);
                }
            } else if l.kind == "hard" {
                if let Some(n) = tree.get(g, &l.name) {
                    if tree.is_group(&n) && walk(tree, &n, found, seen) {
                        return true;
                    }
                }
            }
        }
        false
    }
    let root = stack.pop().unwrap();
    walk(&tree, &root, &mut found, &mut seen);
    found
}

/// `_bdv_target`: the `.h5` a BigDataViewer XML names.
fn bdv_target(xml: &Path) -> Option<PathBuf> {
    let data = std::fs::read_to_string(xml).ok()?;
    let doc = roxmltree::Document::parse(&data).ok()?;
    let loader = doc.descendants().find(|n| n.is_element() && n.tag_name().name() == "ImageLoader")?;
    let hdf5 = loader.children().find(|n| n.is_element() && n.tag_name().name() == "hdf5")?;
    let t = hdf5.text().unwrap_or("").trim();
    if t.is_empty() {
        return None;
    }
    Some(xml.parent().map(|p| p.join(t)).unwrap_or_else(|| PathBuf::from(t)))
}

enum LinkSource {
    Files(Vec<PathBuf>),
    Missing(PathBuf, PathBuf),
}

/// `_link_files`: the sources of what should exist, in order.
fn link_files(root: &Path) -> Vec<LinkSource> {
    let all = entries(root);
    let files: Vec<PathBuf> = all.iter().filter(|e| e.2).map(|e| e.1.clone()).collect();
    let mut sources = Vec::new();
    for n in MAIN_FILES {
        if let Some(p) = files.iter().rfind(|p| name_of(p).to_lowercase() == n) {
            sources.push(LinkSource::Files(vec![p.clone()]));
        }
    }
    sources.push(LinkSource::Files(files.iter().filter(|p| text(p).to_lowercase().ends_with(".ims")).cloned().collect()));
    let mut stacks = Vec::new();
    for (_, folder, _, is_dir) in all.iter().filter(|e| e.3 && is_ims_folder(&e.0)) {
        let _ = is_dir;
        let inner = folder.join("stacks");
        if inner.is_dir() {
            let mut names: Vec<String> = std::fs::read_dir(&inner).map(|rd| rd.flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.to_lowercase().ends_with(".ims")).collect()).unwrap_or_default();
            names.sort();
            stacks.extend(names.into_iter().map(|n| inner.join(n)));
        }
    }
    sources.push(LinkSource::Files(stacks));
    for xml in files.iter().filter(|p| text(p).to_lowercase().ends_with(".xml")) {
        let Some(target) = bdv_target(xml) else { continue };
        if !target.exists() {
            sources.push(LinkSource::Missing(xml.clone(), target));
        } else {
            sources.push(LinkSource::Files(vec![target]));
        }
    }
    sources.into_iter().filter(|s| !matches!(s, LinkSource::Files(v) if v.is_empty())).collect()
}

/// `_expected`: the files the first usable link source names, and its files.
fn expected(root: &Path, warnings: &mut Vec<(&'static str, String)>) -> (Vec<(String, String)>, Vec<PathBuf>) {
    for source in link_files(root) {
        match source {
            LinkSource::Missing(xml, target) => {
                warnings.push(("composite", format!("{} names {}, which is missing: the time points and channels come \
                                                     from raw/ alone", repr(&text(&xml)), repr(&name_of(&target)))));
            }
            LinkSource::Files(paths) => {
                let mut found = Vec::new();
                for p in &paths {
                    for t in links(p, warnings) {
                        if !found.contains(&t) {
                            found.push(t);
                        }
                    }
                }
                if !found.is_empty() {
                    return (found, paths);
                }
            }
        }
    }
    (Vec::new(), Vec::new())
}

// ---------------------------------------------------------------- the images

/// One image's cells: per t and c the stack file (None: missing), the dataset read
/// (`Data` or a level), and what each cell's file must state (its place).
#[derive(Debug, Clone)]
pub struct Cells {
    /// per t and c the stack file (None: missing)
    pub grid: Vec<Vec<Option<PathBuf>>>,
    pub level: String,
    pub t0: i64,
    /// per channel: (stack, channel, objective, camera) as V's text and repr
    places: Vec<Vec<(&'static str, String, String)>>,
}

/// `_time_step`: the mean step between the first and the last stack (their JSON's first
/// time stamp), seconds.
fn time_step(tree: &Tree, paths: [&PathBuf; 2], span: (i64, i64)) -> Option<f64> {
    let mut stamps = Vec::new();
    for path in paths {
        let t = text(path);
        let sidecar = PathBuf::from(format!("{}.json", &t[..t.len() - SUFFIX.len()]));
        let info: serde_json::Map<String, serde_json::Value> = match std::fs::read_to_string(&sidecar).ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok()) {
            Some(v) => v.as_object().cloned().unwrap_or_default(),
            None => {
                let file = tree.add(path).ok()?;
                info(tree, file)
            }
        };
        stamps.push(first_stamp(&info)?);
    }
    let steps = span.1 - span.0;
    if stamps.len() != 2 || steps <= 0 {
        return None;
    }
    Some((stamps[1] - stamps[0]) as f64 / 1e6 / steps as f64)
}

/// The images of the experiment `path` is a part of: (images, link files, warnings).
pub fn open(tree_of: &dyn Fn(&Path) -> Result<Tree>, path: &str, mosaic: bool, all_levels: bool,
            warnings: &mut Vec<(&'static str, String)>) -> Result<(Tree, Vec<Image>, Vec<PathBuf>, PathBuf)> {
    let root = experiment_folder(Path::new(path)).ok_or_else(|| unsupported(format!(
        "{} is not a part of a Luxendo experiment (a folder holding raw/ with folders of .lux.h5 stacks)", repr(path))))?;
    let raw = root.join(RAW);
    let found = stack_files(&raw);
    if found.is_empty() {
        return Err(corrupt(format!("{}: no stack file of the experiment is there (raw/ holds no .lux.h5)",
                                   repr(&text(&root)))));
    }
    let shown_path = |p: &Path| p.strip_prefix(&root).map_or(text(p), |r| r.to_string_lossy().replace('\\', "/"));
    // every file's place is what its own JSON says, never its folder's or file's name
    // (Bugra, 2026-12-14): stack, grid position, channel, objective, camera, time point
    let paths: Vec<PathBuf> = found.iter().map(|f| f.1.clone()).collect();
    let mut groups: Vec<Group> = Vec::new();
    let mut group_at: HashMap<(Key, i64), usize> = HashMap::new();
    // (the file left out, its group, its time point) per take a later one replaces
    let mut retaken: Vec<(PathBuf, usize, i64)> = Vec::new();
    // each file's first time stamp, which orders the takes of a stack acquired again
    let mut stamp_of: HashMap<PathBuf, Option<i64>> = HashMap::new();
    for ((folder, path), said) in found.iter().zip(places(&paths)) {
        let (time_point, mut ident, stamp) = said?;
        stamp_of.insert(path.clone(), stamp);
        let p = repr(&text(path));
        let t = match time_point { Some(V::Int(t)) => Some(t), _ => None };
        for (key, given) in [("stack", ident.stack.is_some()), ("channel", ident.channel.is_some()),
                             ("camera", ident.camera.is_some()), ("time_point", t.is_some())] {
            if !given {
                return Err(unsupported(format!("{p}: its metadata gives no {key} (processingInformation.{key}): \
                                                a Luxendo stack's place is read from its metadata only")));
            }
        }
        // a microscope with one detection objective may name none
        if ident.objective.is_none() {
            ident.objective = Some(V::Str(String::new()));
        }
        let t = t.unwrap();
        let g = Group::new(folder, ident);
        let at = (g.key(), g.channel());
        let i = match group_at.get(&at) {
            Some(&i) => i,
            None => {
                groups.push(g);
                group_at.insert(at, groups.len() - 1);
                groups.len() - 1
            }
        };
        if let Some(other) = groups[i].files.insert(t, path.clone()) {
            // a stack acquired again (Luxendo saves it beside the first as `_R_<n>`): the take
            // its JSON stamps later is read, never what the names say
            let why = match (stamp_of[&other], stamp) {
                (Some(a), Some(b)) if a != b => {
                    let (kept, left) = if b > a { (path.clone(), other) } else { (other, path.clone()) };
                    groups[i].files.insert(t, kept);
                    retaken.push((left, i, t));
                    continue;
                }
                (Some(_), Some(_)) => "the same acquisition time stamp",
                _ => "no acquisition time stamp to tell which was acquired later",
            };
            let (g, key) = (&groups[i], groups[i].key());
            return Err(unsupported(format!("{}: channel {} twice for stack {}, objective {}, camera {}, time point {t}: {} and {} \
                                            (their metadata give {why})",
                                           repr(&text(&root)), g.channel(), stack_shown(key.0, key.1), repr(&key.2),
                                           repr(&key.3), shown_path(&other), shown_path(path))));
        }
    }
    if let Some((left, i, t)) = retaken.first() {
        warnings.push(("composite", format!("{}: {} stack files are left out: a file at the same place was acquired \
                                             later (by its metadata's time stamp) and is read instead (e.g. {} for {})",
                                            repr(&text(&root)), retaken.len(), repr(&shown_path(&groups[*i].files[t])),
                                            repr(&shown_path(left)))));
    }
    // the link files say which files should exist; one raw/ lacks has no JSON to say
    // its place, so it is only counted
    let (named_files, link_paths) = expected(&root, warnings);
    let on_disk: std::collections::HashSet<String> = found.iter()
        .map(|(f, p)| format!("{}/{}", f, name_of(p)).to_lowercase()).collect();
    let lost: Vec<String> = named_files.iter().map(|(f, n)| format!("{f}/{n}"))
        .filter(|r| !on_disk.contains(&r.to_lowercase())).collect();
    if let Some(first) = lost.first() {
        let by = link_paths.first().map_or(String::new(), |l| repr(&name_of(l)));
        warnings.push(("missing", format!("{}: {by} names {} stack files that are missing (e.g. {}): a stack file's \
                                           place is read from its own metadata, so they are left out",
                                          repr(&text(&root)), lost.len(), repr(&format!("raw/{first}")))));
    }
    // the tree: the first file of the experiment opens it; the others are added as read
    let first_path = groups[0].files.values().next().unwrap().clone();
    let tree = tree_of(&first_path).map_err(|e| corrupt(format!("{}: {}", repr(&text(&first_path)), e.message)))?;
    for g in groups.iter_mut() {
        identify(&tree, g)?;
    }
    let mut by_image: BTreeMap<Key, Vec<usize>> = BTreeMap::new();
    for (i, g) in groups.iter().enumerate() {
        by_image.entry(g.key()).or_default().push(i);
    }
    let mut keys: Vec<Key> = by_image.keys().cloned().collect();
    // a stack's grid tiles row by row, as their tile index counts them
    keys.sort_by_key(|k| (k.0, k.1.map(|(x, y)| (y, x)), k.2.clone(), k.3.clone()));
    let mut stacks: Vec<i64> = keys.iter().map(|k| k.0).collect();
    stacks.sort();
    stacks.dedup();
    // per stack its grid positions, row by row
    let tiles_of = |stack: i64| -> Vec<Option<(i64, i64)>> {
        let mut t: Vec<Option<(i64, i64)>> = keys.iter().filter(|k| k.0 == stack).map(|k| k.1).collect();
        t.sort_by_key(|g| g.map(|(x, y)| (y, x)));
        t.dedup();
        t
    };
    let tiled = stacks.iter().any(|&s| tiles_of(s).len() > 1);
    let mut views: Vec<(String, String)> = keys.iter().map(|k| (k.2.clone(), k.3.clone())).collect();
    views.sort();
    views.dedup();
    if mosaic && tiled {
        return Err(unsupported(format!("{}: tiles='mosaic' is not built for Luxendo grid tiles yet: open them with tiles='separate' \
                                        and place them by metadata.position or coordinate_transformations", repr(&text(&root)))));
    }
    let name = name_of(&root);
    let mut images = Vec::new();
    let (mut missing, mut total, mut example): (usize, usize, Option<String>) = (0, 0, None);
    for key in &keys {
        let mut members: Vec<&Group> = by_image[key].iter().map(|&m| &groups[m]).collect();
        members.sort_by_key(|g| (g.channel(), g.folder.to_lowercase()));
        let on_disk: Vec<&Group> = members.clone();
        let mut shapes: Vec<(Vec<u64>, String)> = Vec::new();
        for g in &on_disk {
            let s = (g.shape.clone(), g.dtype.clone());
            if !shapes.contains(&s) {
                shapes.push(s);
            }
        }
        if shapes.len() != 1 {
            let mut shown: Vec<String> = shapes.iter().map(|(s, d)| format!("(({}), dtype('{}'))",
                s.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", "), super::imaris::dtype_str(d))).collect();
            shown.sort();
            return Err(unsupported(format!("{}: the channels of stack {}, objective {}, camera {} differ in size or type: [{}]",
                                           repr(&text(&root)), stack_shown(key.0, key.1), repr(&key.2), repr(&key.3),
                                           shown.iter().map(|s| repr(s)).collect::<Vec<_>>().join(", "))));
        }
        let (shape, dtype) = shapes.pop().unwrap();
        let mut times: Vec<i64> = members.iter().flat_map(|g| g.files.keys().copied()).collect();
        times.sort();
        let (t0, t1) = (times[0], times[times.len() - 1]);
        let grid: Vec<Vec<Option<PathBuf>>> = (t0..=t1).map(|t| members.iter().map(|g| g.files.get(&t).cloned()).collect()).collect();
        for (t, row) in grid.iter().enumerate() {
            for (g, p) in members.iter().zip(row) {
                if p.is_none() {
                    missing += 1;
                    if example.is_none() {
                        example = Some(format!("stack {}, channel {}, objective {}, camera {}, time point {}",
                                               stack_shown(key.0, key.1), g.channel(), repr(&key.2), repr(&key.3),
                                               t as i64 + t0));
                    }
                }
            }
        }
        total += grid.len() * members.len();
        let mut level_names: Vec<String> = on_disk[0].levels.iter().map(|(n, _)| n.clone())
            .filter(|n| on_disk.iter().all(|g| g.levels.iter().any(|(m, _)| m == n))).collect();
        let size_of = |n: &str| -> u64 { on_disk[0].levels.iter().find(|(m, _)| m == n).map_or(0, |(_, s)| s.iter().product()) };
        level_names.sort_by_key(|n| std::cmp::Reverse(size_of(n)));
        let mut index: Vec<(&'static str, i64)> = vec![("series", stacks.iter().position(|s| *s == key.0).unwrap() as i64)];
        if tiled {
            index.push(("tile", tiles_of(key.0).iter().position(|g| *g == key.1).unwrap() as i64));
        }
        if views.len() > 1 {
            index.push(("view", views.iter().position(|v| v.0 == key.2 && v.1 == key.3).unwrap() as i64));
        }
        let ident = &on_disk[0].identity;
        let shown_stack = match &ident.stack { Some(V::Int(s)) => stack_shown(*s, ident.grid), other => other.as_ref().map_or(String::new(), V::s) };
        let tag = format!("st:{} obj:{} cam:{}", shown_stack,
                          ident.objective.as_ref().map_or(String::new(), V::s), ident.camera.as_ref().map_or(String::new(), V::s));
        let label = if keys.len() == 1 { name.clone() } else { format!("{name} {tag}") };
        let firsts: Vec<(&i64, &PathBuf)> = on_disk[0].files.iter().collect();
        let span = (*firsts[0].0, *firsts[firsts.len() - 1].0);
        let base_meta = on_disk[0].metadata.clone().unwrap_or_default();
        let mut sizes = base_meta.pixel_sizes.clone();
        if span.1 > span.0 {
            if let Some(step) = time_step(&tree, [firsts[0].1, firsts[firsts.len() - 1].1], span) {
                if let Some(q) = quantity_of(step, Some("second"), true, None) {
                    sizes.retain(|(a, _)| *a != 't');
                    sizes.push(('t', q));
                }
            }
        }
        let channels: Vec<Channel> = members.iter().map(|g| match &g.metadata {
            Some(m) => m.channels.first().cloned().unwrap_or_default(),
            None => Channel { name: g.identity.channel_description.clone(), ..Default::default() },
        }).collect();
        let mut meta = Metadata { pixel_sizes: sizes, channels, ..Default::default() };
        // where the stack lies: its first channel's affine (the others should agree)
        let stage = on_disk[0].stage;
        let differs = |a: &M4, b: &M4| (0..3).any(|r| (0..4).any(|c| (a[r][c] - b[r][c]).abs() > SAME_SCALE * a[r][c].abs().max(1.0)));
        if let Some(g) = stage.and_then(|a| on_disk.iter().find(|g| g.stage.is_some_and(|b| differs(&a, &b)))) {
            warnings.push(("composite", format!("{}: the channels of stack {}, objective {}, camera {} are placed differently \
                                                 (raw/{} and raw/{}): the first one's place is used", repr(&text(&root)),
                                                stack_shown(key.0, key.1), repr(&key.2), repr(&key.3), on_disk[0].folder, g.folder)));
        }
        let mut edge = None;
        match stage.and_then(|a| placement(&a, &meta.pixel_sizes)) {
            Some(Ok(position)) => {
                meta.position = position;
                meta.coordinate_system = Some(0);
            }
            Some(Err(m)) => edge = Some(m),
            None => {}
        }
        let places: Vec<Vec<(&'static str, String, String)>> = members.iter().map(|g| {
            let mut place: Vec<(&'static str, String, String)> = ["stack", "channel", "objective", "camera"].iter().filter_map(|k| {
                g.identity.get(k).map(|v| (*k, v.s(), v.repr()))
            }).collect();
            if let Some((x, y)) = g.identity.grid {
                let at = format!("x{x:02}-y{y:02}");
                place.insert(1, ("grid", at.clone(), repr(&at)));
            }
            place
        }).collect();
        let start = images.len();
        let all: Vec<String> = std::iter::once("Data".to_string()).chain(level_names.iter().cloned()).collect();
        for (r, level) in all.iter().enumerate() {
            let level_shape = if r == 0 { shape.clone() } else {
                on_disk[0].levels.iter().find(|(m, _)| m == level).map(|(_, s)| s.clone()).unwrap()
            };
            let mut level_index = index.clone();
            if all_levels || r > 0 {
                level_index.push(("resolution", r as i64));
            }
            let mut full = vec![grid.len() as u64, members.len() as u64];
            full.extend(&level_shape);
            let chunks = on_disk[0].chunks.get(level).cloned().flatten();
            images.push(Image {
                axes: "tczyx".into(), shape: full, dtype: dtype.clone(), name: label.clone(), own_name: None, label: None,
                index: level_index, read_unit: chunks.map(|c| [1, 1].into_iter().chain(c).collect()),
                source: Source::Files(Cells { grid: grid.clone(), level: level.clone(), t0, places: places.clone() }),
                metadata: (r == 0).then(|| meta.clone()), pyramid: Vec::new(), listed: all_levels || r == 0,
                notes: Vec::new(), edge: (r == 0).then_some(edge).flatten(),
            });
            images.last_mut().unwrap().label = Some(tag.clone());
        }
        let pyramid: Vec<usize> = (start..images.len()).collect();
        for im in &mut images[start..] {
            im.pyramid = pyramid.clone();
        }
    }
    if missing > 0 {
        warnings.push(("missing", format!("{}: {missing} of {total} stack files are missing ({}; the other files' \
                                           time points and channels say it should be there): read as zeros",
                                          repr(&text(&root)), example.as_deref().unwrap_or(""))));
    }
    Ok((tree, images, link_paths, root))
}

/// The check of a stack file when first read (`_ExperimentImage._check`): its JSON states
/// its place, its dataset `level` has the image's shape and type.
pub fn check(tree: &Tree, file: usize, cells: &Cells, t: usize, c: usize, base: &[u64], dtype: &str) -> Result<()> {
    let path = tree.path(file);
    let p = repr(&text(&path));
    let (tp, st) = stated(&info(tree, file));
    let mut place: Vec<(&'static str, String, String)> = cells.places[c].clone();
    let tv = t as i64 + cells.t0;
    place.push(("time_point", tv.to_string(), tv.to_string()));
    for (key, value, value_repr) in &place {
        let said = match *key {
            "time_point" => tp.clone(),
            "grid" => st.grid.map(|(x, y)| V::Str(format!("x{x:02}-y{y:02}"))),
            _ => st.get(key).cloned(),
        };
        if let Some(s) = said {
            if s.s().to_lowercase() != value.to_lowercase() {
                return Err(corrupt(format!("{p}: its metadata says {key} {}, its place in the experiment {value_repr}", s.repr())));
            }
        }
    }
    let root = tree.root_of(file);
    let ds = tree.get(&root, &cells.level).and_then(|n| dataset_of(tree, &n));
    let fits = ds.as_ref().is_some_and(|(s, d, _)| s == base && numpy_native(d) == dtype);
    if !fits {
        let found = match &ds {
            None => "none".to_string(),
            Some((s, d, _)) => format!("({}) {}", s.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", "),
                                       super::imaris::dtype_str(d)),
        };
        return Err(corrupt(format!("{p}: {} is {found}, the experiment's ({}) {}", cells.level,
                                   base.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", "),
                                   super::imaris::dtype_str(dtype))));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(text: &str) -> serde_json::Map<String, serde_json::Value> {
        serde_json::from_str::<serde_json::Value>(text).unwrap().as_object().unwrap().clone()
    }

    #[test]
    fn the_first_stamp_is_read_where_the_microscope_writes_it() {
        // as on a MuVi SPIM (2026-05-29): only under processingInformation, local time
        let muvi = json(r#"{"processingInformation": {"acquisition": [{"time_stamps":
            ["2026-05-29T11:12:30.581+02:00", "2026-05-29T11:12:30.668+02:00"]}]}}"#);
        assert_eq!(first_stamp(&muvi), iso_micros("2026-05-29T09:12:30.581Z"));
        // a top-level acquisition, where processingInformation has none
        let top = json(r#"{"processingInformation": {}, "acquisition": [{"time_stamps": ["2025-03-17T18:13:00.000+01:00"]}]}"#);
        assert_eq!(first_stamp(&top), iso_micros("2025-03-17T18:13:00.000+01:00"));
        assert!(first_stamp(&top).is_some());
        for none in [r#"{}"#, r#"{"processingInformation": {"acquisition": [{"time_stamps": []}]}}"#,
                     r#"{"processingInformation": {"acquisition": [{"time_stamps": ["not a time"]}]}}"#] {
            assert_eq!(first_stamp(&json(none)), None, "{none}");
        }
    }
}
