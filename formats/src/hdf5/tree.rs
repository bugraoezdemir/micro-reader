//! An HDF5 file and the files it links to, navigated as micro-reader's HDF5 backends
//! navigate them with h5py (Workplan MR5 / MR56: the models in Rust, no h5py): paths,
//! hard / soft / external links, h5py's iteration orders, attribute values and dataset
//! descriptors with their chunk maps.
//!
//! The rules are those of backends/_h5_rust.py (the h5py stand-in, checked against h5py
//! on every sample): a group lists its links by name, or in creation order when it
//! tracks it; `visit` walks hard links by name, depth first, each object once; an
//! external link's file is looked for beside the file that links to it, then as given;
//! a broken link or a missing name is "not there".

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use super::objects::{Link, Object, TypeDesc, H5};
use super::structure::Attribute;
use crate::error::{Error, ErrorKind, Result};

/// A chunk of a dataset: (byte offset, stored size, filter mask) by its origin.
pub type ChunkMap = HashMap<Vec<u64>, (u64, u64, u32)>;

/// An object of the tree: the file it is in, its header address, its absolute path there.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Node {
    pub file: usize,
    pub addr: u64,
    pub name: String,
}

/// The HDF5 files whose parse a tree keeps open at once by default (a Luxendo experiment
/// has thousands).
pub const DEFAULT_OPEN_FILES: usize = 64;

static OPEN_FILES: AtomicUsize = AtomicUsize::new(DEFAULT_OPEN_FILES);

/// The HDF5 files whose parse a tree keeps open at once (issue #40, point 3):
/// [`set_open_files`], else [`DEFAULT_OPEN_FILES`]. A file closed is opened again when
/// asked for; what was read from it (objects, chunk maps) stays.
pub fn open_files() -> usize {
    OPEN_FILES.load(Relaxed)
}

/// Set [`open_files`] (at least 1), for every tree from now on; None sets the default
/// back. The reader crate's `settings::set_open_hdf5_files` sets it.
pub fn set_open_files(n: Option<usize>) {
    OPEN_FILES.store(n.unwrap_or(DEFAULT_OPEN_FILES).max(1), Relaxed);
}

/// One file of a tree: its path, root group, and its open parse (None: closed).
struct Slot {
    path: PathBuf,
    root: u64,
    h5: Option<Arc<Mutex<H5>>>,
}

/// The files of one tree: the one opened, then those external links lead to (and those
/// a model adds, `add`).
pub struct Tree {
    files: Mutex<(Vec<Slot>, std::collections::VecDeque<usize>)>,
    objects: Mutex<HashMap<(usize, u64), Arc<Object>>>,
    externals: Mutex<HashMap<(usize, String), Option<usize>>>,
    chunk_maps: Mutex<HashMap<(usize, u64), Arc<ChunkMap>>>,
}

fn lock(h: &Arc<Mutex<H5>>) -> std::sync::MutexGuard<'_, H5> {
    h.lock().unwrap_or_else(|e| e.into_inner())
}

fn join(parent: &str, name: &str) -> String {
    if parent.ends_with('/') { format!("{parent}{name}") } else { format!("{parent}/{name}") }
}

impl Tree {
    pub fn open(path: &Path) -> Result<Tree> {
        let h = H5::open(path)?;
        let slot = Slot { path: path.to_path_buf(), root: h.root, h5: Some(Arc::new(Mutex::new(h))) };
        Ok(Tree { files: Mutex::new((vec![slot], std::collections::VecDeque::from([0]))), objects: Default::default(),
                  externals: Default::default(), chunk_maps: Default::default() })
    }

    fn slots(&self) -> std::sync::MutexGuard<'_, (Vec<Slot>, std::collections::VecDeque<usize>)> {
        self.files.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Keep at most [`open_files`] parses open (the least recently opened closed first).
    fn evict(files: &mut (Vec<Slot>, std::collections::VecDeque<usize>)) {
        let keep = open_files();
        while files.1.len() > keep {
            let Some(k) = files.1.pop_front() else { break };
            files.0[k].h5 = None;
        }
    }

    /// The tree's number of the HDF5 file at `path`, opened (once) and added.
    pub fn add(&self, path: &Path) -> Result<usize> {
        {
            let files = self.slots();
            if let Some(k) = files.0.iter().position(|s| s.path == path) {
                return Ok(k);
            }
        }
        let h = H5::open(path)?;
        let mut files = self.slots();
        if let Some(k) = files.0.iter().position(|s| s.path == path) {
            return Ok(k);
        }
        files.0.push(Slot { path: path.to_path_buf(), root: h.root, h5: Some(Arc::new(Mutex::new(h))) });
        let k = files.0.len() - 1;
        files.1.push_back(k);
        Self::evict(&mut files);
        Ok(k)
    }

    /// The file the tree was opened from (file 0) and every file it opened since.
    pub fn paths(&self) -> Vec<PathBuf> {
        self.slots().0.iter().map(|s| s.path.clone()).collect()
    }

    pub fn path(&self, file: usize) -> PathBuf {
        self.slots().0[file].path.clone()
    }

    /// The files whose parse is open now.
    pub fn parsed(&self) -> usize {
        self.slots().0.iter().filter(|s| s.h5.is_some()).count()
    }

    /// Close every file's parse: what was read from them stays (objects, chunk maps), and
    /// a file is opened again when asked for. A model is done with its files once open,
    /// and a read once planned (the read engine reads the pixels with its own handles):
    /// they are closed then, so that between reads a set of thousands of files keeps no
    /// parse open (issue #40, point 3).
    pub fn close_parses(&self) {
        let mut files = self.slots();
        for s in files.0.iter_mut() {
            s.h5 = None;
        }
        files.1.clear();
    }

    fn h5(&self, file: usize) -> Result<Arc<Mutex<H5>>> {
        let path = {
            let files = self.slots();
            if let Some(h) = &files.0[file].h5 {
                return Ok(h.clone());
            }
            files.0[file].path.clone()
        };
        let h = Arc::new(Mutex::new(H5::open(&path)?));
        let mut files = self.slots();
        files.0[file].h5 = Some(h.clone());
        files.1.push_back(file);
        Self::evict(&mut files);
        Ok(h)
    }

    pub fn root(&self) -> Node {
        self.root_of(0)
    }

    pub fn root_of(&self, file: usize) -> Node {
        Node { file, addr: self.slots().0[file].root, name: "/".into() }
    }

    /// The object of `n` (read once).
    pub fn object(&self, n: &Node) -> Result<Arc<Object>> {
        if let Some(o) = self.objects.lock().unwrap_or_else(|e| e.into_inner()).get(&(n.file, n.addr)) {
            return Ok(o.clone());
        }
        let o = Arc::new(lock(&self.h5(n.file)?).object(n.addr)?);
        self.objects.lock().unwrap_or_else(|e| e.into_inner()).insert((n.file, n.addr), o.clone());
        Ok(o)
    }

    pub fn is_group(&self, n: &Node) -> bool {
        self.object(n).is_ok_and(|o| o.kind == "group")
    }

    pub fn is_dataset(&self, n: &Node) -> bool {
        self.object(n).is_ok_and(|o| o.kind == "dataset")
    }

    /// A group's links in h5py's order (creation order when tracked, else by name).
    pub fn links(&self, n: &Node) -> Result<Vec<Link>> {
        let o = self.object(n)?;
        let mut links = o.links.clone();
        if o.links_tracked {
            links.sort_by_key(|l| l.corder);
        }
        Ok(links)
    }

    /// The names of a group's links (`keys()`).
    pub fn keys(&self, n: &Node) -> Vec<String> {
        self.links(n).map(|l| l.into_iter().map(|l| l.name).collect()).unwrap_or_default()
    }

    /// The external file `filename` a link of `file` names: beside it, else as given.
    fn external(&self, file: usize, filename: &str) -> Option<usize> {
        let key = (file, filename.to_string());
        if let Some(v) = self.externals.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return *v;
        }
        let own = self.path(file);
        let given = PathBuf::from(filename);
        let candidates: Vec<PathBuf> = if given.is_absolute() {
            vec![given]
        } else {
            let dir = std::path::absolute(&own).ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default();
            vec![dir.join(filename), given]
        };
        let mut found = None;
        if let Some(c) = candidates.iter().find(|c| c.is_file()) {
            found = self.add(c).ok();
        }
        self.externals.lock().unwrap_or_else(|e| e.into_inner()).insert(key, found);
        found
    }

    fn follow(&self, link: &Link, group: &Node, depth: usize) -> Option<Node> {
        match link.kind {
            "hard" => Some(Node { file: group.file, addr: link.addr, name: join(&group.name, &link.name) }),
            _ if depth > 16 => None,
            "soft" if !link.target.is_empty() => {
                let base = if link.target.starts_with('/') { self.root_of(group.file) } else { group.clone() };
                self.walk(&base, &link.target, depth + 1)
            }
            "external" => {
                let f = self.external(group.file, &link.file)?;
                self.walk(&self.root_of(f), &link.target, depth + 1)
            }
            _ => None,
        }
    }

    fn walk(&self, base: &Node, path: &str, depth: usize) -> Option<Node> {
        if path.is_empty() || path == "." {
            return Some(base.clone());
        }
        let mut node = if path.starts_with('/') { self.root_of(base.file) } else { base.clone() };
        for part in path.split('/').filter(|p| !p.is_empty() && *p != ".") {
            let o = self.object(&node).ok()?;
            if o.kind != "group" {
                return None;
            }
            let link = o.links.iter().find(|l| l.name == part)?;
            node = self.follow(link, &node, depth)?;
            self.object(&node).ok()?;
        }
        Some(node)
    }

    /// The object at `path` (relative to `base`, or absolute in its file), or None for a
    /// missing name or a broken link (h5py's `group.get(path)`).
    pub fn get(&self, base: &Node, path: &str) -> Option<Node> {
        self.walk(base, path, 0)
    }

    /// `visititems`: `f(name relative to base, node, object)` for every object under
    /// `base` reached through hard links, by name, depth first, each once; stops when
    /// `f` returns true.
    pub fn visit(&self, base: &Node, f: &mut dyn FnMut(&str, &Node, &Object) -> bool) -> Result<()> {
        let mut seen = std::collections::HashSet::from([base.addr]);
        self.visit_in(base, "", &mut seen, f).map(|_| ())
    }

    fn visit_in(&self, group: &Node, prefix: &str, seen: &mut std::collections::HashSet<u64>,
                f: &mut dyn FnMut(&str, &Node, &Object) -> bool) -> Result<bool> {
        let o = self.object(group)?;
        for link in &o.links {
            if link.kind != "hard" || !seen.insert(link.addr) {
                continue;
            }
            let name = format!("{prefix}{}", link.name);
            let node = Node { file: group.file, addr: link.addr, name: join(&group.name, &link.name) };
            let obj = self.object(&node)?;
            if f(&name, &node, &obj) {
                return Ok(true);
            }
            if obj.kind == "group" && self.visit_in(&node, &format!("{name}/"), seen, f)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The group `n` is in (in its own file: an object an external link leads to is in
    /// the other file's tree).
    pub fn parent(&self, n: &Node) -> Option<Node> {
        let parent = match n.name.rfind('/') {
            Some(0) | None => "/".to_string(),
            Some(k) => n.name[..k].to_string(),
        };
        self.get(&self.root_of(n.file), &parent)
    }

    /// The link `name` of group `group` itself, not followed (`get(getlink=True)`).
    pub fn link(&self, group: &Node, name: &str) -> Option<Link> {
        self.object(group).ok()?.links.iter().find(|l| l.name == name).cloned()
    }

    /// An attribute of `n` by name.
    pub fn attr(&self, n: &Node, name: &str) -> Option<Attribute> {
        self.object(n).ok()?.attrs.iter().find(|a| a.name == name).cloned()
    }

    pub fn has_attr(&self, n: &Node, name: &str) -> bool {
        self.object(n).is_ok_and(|o| o.attrs.iter().any(|a| a.name == name))
    }

    /// The chunk map of dataset `n` (read once).
    pub fn chunk_map(&self, n: &Node) -> Result<Arc<ChunkMap>> {
        if let Some(m) = self.chunk_maps.lock().unwrap_or_else(|e| e.into_inner()).get(&(n.file, n.addr)) {
            return Ok(m.clone());
        }
        let o = self.object(n)?;
        let ds = o.dataset.as_ref().ok_or_else(|| Error::new(ErrorKind::Malformed, "not a dataset"))?;
        let rank = ds.chunk.len();
        let chunks = lock(&self.h5(n.file)?).chunks(ds.btree, rank)?;
        let map: ChunkMap = chunks.into_iter()
            .map(|c| (c.offset[..ds.chunk.len()].to_vec(), (c.address, c.size, c.filter_mask))).collect();
        let m = Arc::new(map);
        self.chunk_maps.lock().unwrap_or_else(|e| e.into_inner()).insert((n.file, n.addr), m.clone());
        Ok(m)
    }

    /// `n` bytes of file `file` at `offset` (small datasets: JSON metadata).
    pub fn read(&self, file: usize, offset: u64, n: usize) -> Result<Vec<u8>> {
        lock(&self.h5(file)?).read(offset, n)
    }

    /// Variable-length elements' bytes (`data`: `n` heap references).
    pub fn vlen(&self, file: usize, data: &[u8], n: usize) -> Result<Vec<Vec<u8>>> {
        lock(&self.h5(file)?).vlen(data, n)
    }
}

// ---------------------------------------------------------------- attribute values

/// An attribute's value as micro-reader's backends read it with h5py: numbers (each
/// element), or text.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// integer elements (as stored; numpy's ints)
    Ints(Vec<i128>),
    /// float elements; `f32`: stored as float32 (Python's `str` of one is its shortest
    /// float32 digits)
    Floats(Vec<f64>, bool),
    /// fixed-length strings (numpy bytes_: trailing NULs dropped), one per element
    Bytes(Vec<Vec<u8>>),
    /// variable-length strings (str)
    Strs(Vec<String>),
    Other,
}

fn int_of(b: &[u8], signed: bool, big: bool) -> i128 {
    let mut v: i128 = 0;
    let n = b.len();
    for k in 0..n {
        let byte = if big { b[k] } else { b[n - 1 - k] };
        v = (v << 8) | byte as i128;
    }
    if signed && n > 0 && n < 16 && v >= (1i128 << (8 * n - 1)) {
        v -= 1i128 << (8 * n);
    }
    v
}

/// The elements of an attribute (or a small dataset's data, `data` with `shape` and
/// `desc`) as h5py gives them.
pub fn value(desc: &TypeDesc, data: &[u8], strings: Option<&Vec<Vec<u8>>>, count: usize) -> Value {
    match desc {
        TypeDesc::Int { size, signed, big } => {
            let s = *size as usize;
            Value::Ints((0..count).filter_map(|k| data.get(k * s..(k + 1) * s).map(|b| int_of(b, *signed, *big))).collect())
        }
        TypeDesc::Enum { base, .. } => value(base, data, strings, count),
        TypeDesc::Float { size, big } => {
            let s = *size as usize;
            let get = |b: &[u8]| -> f64 {
                let mut a = b.to_vec();
                if *big {
                    a.reverse();
                }
                match s {
                    4 => f32::from_le_bytes(a[..4].try_into().unwrap()) as f64,
                    8 => f64::from_le_bytes(a[..8].try_into().unwrap()),
                    2 => half(u16::from_le_bytes(a[..2].try_into().unwrap())),
                    _ => f64::NAN,
                }
            };
            Value::Floats((0..count).filter_map(|k| data.get(k * s..(k + 1) * s).map(get)).collect(), s == 4)
        }
        TypeDesc::String { size, .. } => {
            let s = *size as usize;
            Value::Bytes((0..count).filter_map(|k| data.get(k * s..(k + 1) * s)).map(|b| {
                let end = b.iter().rposition(|&c| c != 0).map_or(0, |p| p + 1);
                b[..end].to_vec()
            }).collect())
        }
        TypeDesc::VlenString { .. } => match strings {
            Some(v) => Value::Strs(v.iter().map(|b| String::from_utf8_lossy(b).into_owned()).collect()),
            None => Value::Other,
        },
        _ => Value::Other,
    }
}

fn half(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as f64;
    sign * match exp {
        0 => frac * 2f64.powi(-24),
        31 => if frac == 0.0 { f64::INFINITY } else { f64::NAN },
        e => (1.0 + frac / 1024.0) * 2f64.powi(e - 15),
    }
}

impl Value {
    /// `attr_text`: an attribute as text -- str, bytes, an array of 1-byte strings
    /// (Imaris), or 1-byte integers that are all printable ASCII codes (Imaris files
    /// Luxendo writes); else the first element as Python's `str` gives it.
    pub fn text(&self) -> Option<String> {
        match self {
            Value::Strs(v) => v.first().cloned(),
            Value::Bytes(v) if v.len() > 1 => {
                Some(String::from_utf8_lossy(&v.iter().flatten().copied().collect::<Vec<u8>>()).into_owned())
            }
            Value::Bytes(v) => v.first().map(|b| String::from_utf8_lossy(b).into_owned()).or(Some(String::new())),
            Value::Ints(v) if !v.is_empty() && v.iter().all(|c| (32..=126).contains(c)) => {
                Some(v.iter().map(|&c| c as u8 as char).collect())
            }
            Value::Ints(v) => Some(v.first().map(|i| i.to_string()).unwrap_or_default()),
            Value::Floats(v, f32_) => Some(v.first().map(|f| py_float_str(*f, *f32_)).unwrap_or_default()),
            Value::Other => None,
        }
    }

    /// The elements as floats, as `float(str(v))` gives them (a float32 by its shortest
    /// float32 digits: 0.26, not 0.25999999).
    pub fn floats(&self) -> Option<Vec<f64>> {
        match self {
            Value::Ints(v) => Some(v.iter().map(|&i| i as f64).collect()),
            Value::Floats(v, true) => Some(v.iter().map(|&f| format!("{}", f as f32).parse().unwrap_or(f)).collect()),
            Value::Floats(v, false) => Some(v.clone()),
            Value::Bytes(v) => v.iter().map(|b| std::str::from_utf8(b).ok().and_then(crate::value::py_float)).collect(),
            Value::Strs(v) => v.iter().map(|s| crate::value::py_float(s)).collect(),
            Value::Other => None,
        }
    }
}

/// Python's `str` of a float element (numpy float32 / float64).
fn py_float_str(f: f64, f32_: bool) -> String {
    if f32_ {
        let s = format!("{}", f as f32);
        if s.contains('.') || s.contains('e') || s.contains("inf") || s.contains("NaN") { s } else { format!("{s}.0") }
    } else {
        crate::text::float_repr(f)
    }
}

/// An attribute's value (its elements).
pub fn attr_value(tree: &Tree, n: &Node, a: &Attribute) -> Value {
    let count = a.shape.as_ref().map_or(0, |s| s.iter().product::<u64>().max(if s.is_empty() { 1 } else { 0 }) as usize);
    let strings = a.strings.clone().or_else(|| {
        matches!(a.dtype.desc, TypeDesc::VlenString { .. }).then(|| tree.vlen(n.file, &a.data, count).ok()).flatten()
    });
    value(&a.dtype.desc, &a.data, strings.as_ref(), count)
}
