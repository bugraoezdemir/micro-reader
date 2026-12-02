//! Luxendo / Bruker light-sheet experiments (TruLive3D, InVi, MuVi, LCS SPIM) as
//! micro-reader's `luxendo` backend reads them (backends/luxendo.py; Workplan MR5 / MR56:
//! the model in Rust): an experiment folder read as one file.
//!
//! ```text
//! <experiment>/raw/<stack folder>/<camera>_<t>.lux.h5   one stack per camera and time point
//! <experiment>/main_raw.lux.h5 (.ims, ims/stacks/*.ims, bdv.xml + .h5)   link files
//! ```
//!
//! Pixels always come from raw/, found by place: one image per stack, objective and
//! camera, `tczyx` (t the file number, c the channels by Luxendo channel number). Link
//! files say what should exist (a file one names that raw/ lacks reads as zeros). Each
//! file's JSON and Data are checked against its place when it is first read.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use super::models::{dataset_of, iso_micros, luxendo_metadata, small_value, Image, Source};
use super::tree::{Tree, Value};
use crate::error::{Error, ErrorKind, Result};
use crate::model::{Channel, Metadata};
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

// ---------------------------------------------------------------- names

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

fn same(a: &V, b: &V) -> bool {
    a.s().to_lowercase() == b.s().to_lowercase()
}

#[derive(Debug, Clone, Default)]
struct Identity {
    stack: Option<V>,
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

/// `STACK_FILE`: `<prefix>_<t>.lux.h5` -> (prefix, t digits).
fn stack_file(name: &str) -> Option<(String, String)> {
    let low = name.to_lowercase();
    let stem_len = low.strip_suffix(SUFFIX)?.len();
    let stem = &name[..stem_len];
    // (.+?)_(\d+): the shortest prefix whose rest is _digits to the end
    for (k, _) in stem.match_indices('_') {
        let digits = &stem[k + 1..];
        if k > 0 && !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) {
            return Some((stem[..k].to_string(), digits.to_string()));
        }
    }
    None
}

/// The parts of a stack folder's name: (stack, channel, channel description, objective).
fn named(folder: &str, prefix: &str) -> Identity {
    let low = folder.to_lowercase();
    let at_start = |k: usize| k == 0 || folder.as_bytes()[k - 1] == b'_';
    let find_num = |word: &str| -> Option<(usize, String)> {
        let mut from = 0;
        while let Some(i) = low[from..].find(word) {
            let k = from + i;
            if at_start(k) {
                let rest = &folder[k + word.len()..];
                let d: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                if !d.is_empty() {
                    return Some((k + word.len() + d.len(), d));
                }
            }
            from = k + 1;
        }
        None
    };
    let stack = find_num("stack_").map(|(_, d)| V::Int(d.parse().unwrap_or(0)));
    let (mut channel, mut description) = (None, None);
    if let Some((end, d)) = find_num("channel_") {
        channel = Some(V::Int(d.parse().unwrap_or(0)));
        let rest = &folder[end..];
        if let Some(r) = rest.strip_prefix('-') {
            let t: String = r.chars().take_while(|c| *c != '_').collect();
            if !t.is_empty() {
                description = Some(t);
            }
        }
    }
    let mut objective = None;
    let mut from = 0;
    while let Some(i) = low[from..].find("obj_") {
        let k = from + i;
        if at_start(k) {
            let t: String = folder[k + 4..].chars().take_while(|c| *c != '_').collect();
            if !t.is_empty() {
                objective = Some(V::Str(t));
                break;
            }
        }
        from = k + 1;
    }
    let camera = if prefix.to_lowercase().starts_with("cam_") && prefix.len() > 4 { &prefix[4..] } else { prefix };
    Identity { stack, channel, channel_description: description, objective, camera: Some(V::Str(camera.to_string())) }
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
    let root = tree.root_of(file);
    let text = tree.get(&root, "metadata").and_then(|m| small_value(tree, &m)).and_then(|v| match v {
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
    (g("time_point").and_then(int_of), Identity {
        stack: g("stack").and_then(int_of), channel: g("channel").and_then(int_of),
        channel_description: g("channel_description").and_then(text_of).map(|v| v.s()),
        objective: g("objective").and_then(text_of), camera: g("camera").and_then(text_of),
    })
}

// ---------------------------------------------------------------- groups

/// The files of one camera in one stack folder.
struct Group {
    folder: String,
    prefix: String,
    files: BTreeMap<i64, PathBuf>,
    expected: Vec<i64>,
    digits: usize,
    identity: Identity,
    shape: Vec<u64>,
    dtype: String,
    /// level name -> shape, in the file's order
    levels: Vec<(String, Vec<u64>)>,
    chunks: HashMap<String, Option<Vec<u64>>>,
    metadata: Option<Metadata>,
}

impl Group {
    fn new(folder: &str, prefix: &str, digits: usize) -> Group {
        Group { folder: folder.into(), prefix: prefix.into(), files: BTreeMap::new(), expected: Vec::new(), digits,
                identity: Identity::default(), shape: Vec::new(), dtype: String::new(), levels: Vec::new(),
                chunks: HashMap::new(), metadata: None }
    }

    fn name(&self, t: i64) -> String {
        format!("{}_{:0w$}{SUFFIX}", self.prefix, t, w = self.digits)
    }

    fn key(&self) -> (i64, String, String) {
        let i = &self.identity;
        (match &i.stack { Some(V::Int(s)) => *s, _ => 0 },
         i.objective.as_ref().map_or(String::new(), V::s).to_lowercase(),
         i.camera.as_ref().map_or(String::new(), V::s).to_lowercase())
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

/// `_identify`: the group's place (JSON first, else names) and what its first file holds.
fn identify(tree: &Tree, g: &mut Group, warnings: &mut Vec<(&'static str, String)>) -> Result<()> {
    let path = g.files.values().next().unwrap().clone();
    let p = repr(&text(&path));
    let file = tree.add(&path).map_err(|e| corrupt(format!("{p}: {}", e.message)))?;
    let root = tree.root_of(file);
    let data = tree.get(&root, "Data").and_then(|n| dataset_of(tree, &n).map(|d| (n, d)));
    let Some((data, (shape, dtype, _))) = data.filter(|(_, (s, _, _))| s.len() == 3) else {
        return Err(corrupt(format!("{p}: not a Luxendo stack (no 3-D Data dataset)")));
    };
    let mut ident = named(&g.folder, &g.prefix);
    let (_, st) = stated(&info(tree, file));
    for key in ["stack", "channel", "objective", "camera"] {
        if let (Some(a), Some(b)) = (st.get(key), ident.get(key)) {
            if !same(a, b) {
                warnings.push(("composite", format!("{p}: its metadata says {key} {}, its name {}: the metadata is used",
                                                    a.repr(), b.repr())));
            }
        }
    }
    if st.stack.is_some() { ident.stack = st.stack.clone(); }
    if st.channel.is_some() { ident.channel = st.channel.clone(); }
    if st.channel_description.is_some() { ident.channel_description = st.channel_description.clone(); }
    if st.objective.is_some() { ident.objective = st.objective.clone(); }
    if st.camera.is_some() { ident.camera = st.camera.clone(); }
    if ident.stack.is_none() { ident.stack = Some(V::Int(0)); }
    if ident.objective.as_ref().is_none_or(|o| o.s().is_empty()) { ident.objective = Some(V::Str(String::new())); }
    g.identity = ident;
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

// ---------------------------------------------------------------- link files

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
        let stamp = info.get("acquisition")?.get(0)?.get("time_stamps")?.get(0)?.as_str()?;
        stamps.push(iso_micros(stamp)?);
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
    // _scan: (stack folder, prefix) lower case -> group
    let mut order: Vec<(String, String)> = Vec::new();
    let mut groups: HashMap<(String, String), Group> = HashMap::new();
    for (folder, folder_path, _, is_dir) in entries(&raw) {
        if !is_dir {
            continue;
        }
        for (name, p, is_file, _) in entries(&folder_path) {
            if !is_file {
                continue;
            }
            let Some((prefix, t)) = stack_file(&name) else { continue };
            let key = (folder.to_lowercase(), prefix.to_lowercase());
            let g = groups.entry(key.clone()).or_insert_with(|| {
                order.push(key.clone());
                Group::new(&folder, &prefix, t.len())
            });
            g.files.insert(t.parse().unwrap_or(0), p);
        }
    }
    let (named_files, link_paths) = expected(&root, warnings);
    for (folder, name) in named_files {
        let Some((prefix, t)) = stack_file(&name) else { continue };
        let key = (folder.to_lowercase(), prefix.to_lowercase());
        let g = groups.entry(key.clone()).or_insert_with(|| {
            order.push(key.clone());
            Group::new(&folder, &prefix, t.len())
        });
        let t: i64 = t.parse().unwrap_or(0);
        if !g.expected.contains(&t) {
            g.expected.push(t);
        }
    }
    let present: Vec<(String, String)> = order.iter().filter(|k| !groups[*k].files.is_empty()).cloned().collect();
    // the tree: the first file of the experiment opens it; the others are added as read
    let first_path = present.first().map(|k| groups[k].files.values().next().unwrap().clone());
    let Some(first_path) = first_path else {
        return Err(corrupt(format!("{}: no stack file of the experiment is there (raw/ holds no .lux.h5)",
                                   repr(&text(&root)))));
    };
    let tree = tree_of(&first_path).map_err(|e| corrupt(format!("{}: {}", repr(&text(&first_path)), e.message)))?;
    for k in &present {
        identify(&tree, groups.get_mut(k).unwrap(), warnings)?;
    }
    // groups only a link file names take their place from their names
    for k in &order {
        let g = groups.get_mut(k).unwrap();
        if g.files.is_empty() {
            let mut ident = named(&g.folder, &g.prefix);
            if ident.stack.is_none() { ident.stack = Some(V::Int(0)); }
            if ident.objective.is_none() { ident.objective = Some(V::Str(String::new())); }
            g.identity = ident;
        }
    }
    let mut by_image: BTreeMap<(i64, String, String), Vec<(String, String)>> = BTreeMap::new();
    for k in &order {
        by_image.entry(groups[k].key()).or_default().push(k.clone());
    }
    let keys: Vec<(i64, String, String)> = by_image.iter()
        .filter(|(_, ms)| ms.iter().any(|m| !groups[m].files.is_empty())).map(|(k, _)| k.clone()).collect();
    let mut stacks: Vec<i64> = keys.iter().map(|k| k.0).collect();
    stacks.sort();
    stacks.dedup();
    let mut views: Vec<(String, String)> = keys.iter().map(|k| (k.1.clone(), k.2.clone())).collect();
    views.sort();
    views.dedup();
    if mosaic && stacks.len() > 1 {
        return Err(unsupported(format!("{}: tiles='mosaic': a Luxendo experiment does not say how its stacks are placed",
                                       repr(&text(&root)))));
    }
    let name = name_of(&root);
    let mut images = Vec::new();
    let (mut missing, mut total, mut example): (usize, usize, Option<String>) = (0, 0, None);
    for key in &keys {
        let mut members: Vec<&Group> = by_image[key].iter().map(|m| &groups[m]).collect();
        let on_disk: Vec<&Group> = members.iter().copied().filter(|g| !g.files.is_empty()).collect();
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
                                           repr(&text(&root)), key.0, repr(&key.1), repr(&key.2),
                                           shown.iter().map(|s| repr(s)).collect::<Vec<_>>().join(", "))));
        }
        let (shape, dtype) = shapes.pop().unwrap();
        members.sort_by(|a, b| {
            let ka = (match &a.identity.channel { Some(V::Int(c)) => *c, _ => 1 << 30 }, a.folder.to_lowercase());
            let kb = (match &b.identity.channel { Some(V::Int(c)) => *c, _ => 1 << 30 }, b.folder.to_lowercase());
            ka.cmp(&kb)
        });
        let mut seen: HashMap<i64, String> = HashMap::new();
        for g in &members {
            if let Some(V::Int(c)) = &g.identity.channel {
                if let Some(f) = seen.get(c) {
                    return Err(unsupported(format!("{}: channel {c} twice for stack {}, objective {}, camera {}: raw/{f} and raw/{}",
                                                   repr(&text(&root)), key.0, repr(&key.1), repr(&key.2), g.folder)));
                }
                seen.insert(*c, g.folder.clone());
            }
        }
        let mut times: Vec<i64> = members.iter().flat_map(|g| g.files.keys().copied().chain(g.expected.iter().copied())).collect();
        times.sort();
        let (t0, t1) = (times[0], times[times.len() - 1]);
        let grid: Vec<Vec<Option<PathBuf>>> = (t0..=t1).map(|t| members.iter().map(|g| g.files.get(&t).cloned()).collect()).collect();
        for (t, row) in grid.iter().enumerate() {
            for (g, p) in members.iter().zip(row) {
                if p.is_none() {
                    missing += 1;
                    if example.is_none() {
                        example = Some(format!("raw/{}/{}", g.folder, g.name(t as i64 + t0)));
                    }
                }
            }
        }
        total += grid.len() * members.len();
        let mut level_names: Vec<String> = on_disk[0].levels.iter().map(|(n, _)| n.clone())
            .filter(|n| on_disk.iter().all(|g| g.levels.iter().any(|(m, _)| m == n))).collect();
        let size_of = |n: &str| -> u64 { on_disk[0].levels.iter().find(|(m, _)| m == n).map_or(0, |(_, s)| s.iter().product()) };
        level_names.sort_by_key(|n| std::cmp::Reverse(size_of(n)));
        let mut index: Vec<(&'static str, i64)> = vec![("series", 0)];
        if stacks.len() > 1 {
            index.push(("tile", stacks.iter().position(|s| *s == key.0).unwrap() as i64));
        }
        if views.len() > 1 {
            index.push(("view", views.iter().position(|v| v.0 == key.1 && v.1 == key.2).unwrap() as i64));
        }
        let ident = &on_disk[0].identity;
        let tag = format!("st:{} obj:{} cam:{}", ident.stack.as_ref().map_or(String::new(), V::s),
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
        let meta = Metadata { pixel_sizes: sizes, channels, ..Default::default() };
        let places: Vec<Vec<(&'static str, String, String)>> = members.iter().map(|g| {
            ["stack", "channel", "objective", "camera"].iter().filter_map(|k| {
                g.identity.get(k).map(|v| (*k, v.s(), v.repr()))
            }).collect()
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
                notes: Vec::new(),
            });
            images.last_mut().unwrap().label = Some(tag.clone());
        }
        let pyramid: Vec<usize> = (start..images.len()).collect();
        for im in &mut images[start..] {
            im.pyramid = pyramid.clone();
        }
    }
    if missing > 0 {
        let source = if order.iter().any(|k| !groups[k].expected.is_empty()) { "a link file" } else { "the time numbering" };
        warnings.push(("missing", format!("{}: {missing} of {total} stack files are missing (e.g. {}, by {source}): read as zeros",
                                          repr(&text(&root)), repr(example.as_deref().unwrap_or("")))));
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
        let said = if *key == "time_point" { tp.clone() } else { st.get(key).cloned() };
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
