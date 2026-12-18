//! The VSI image model (decision MR-17: the whole model in Rust), as micro-reader's
//! Python reader (backends/vsi.py, after slideio and Bio-Formats) makes it:
//!
//! - The volumes: each `MULTIDIM_IMAGE_VOLUME` of the tree's collection with its stack
//!   id, name, type, size (the first frame's `IMAGE_BOUNDARY`), dimension slots (each
//!   `DIMENSION_DESCRIPTION` holds its kind at coordinate `k + 2`), steps and channels.
//! - The images: one per stack folder with an ETS file, in stack-number order, paired
//!   with the volume of its stack id whose size fits the tiles (else the first fitting
//!   volume no folder names); slots reconciled with the ETS (slideio's
//!   `fitDimensionOrderToTiles`). The label (type 256) and overview (type 1) by role.
//! - A bare ETS (its `.vsi` missing): a 2-D pyramid sized by its tiles.

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::model::PLAN_COLUMNS;

use super::ets::{self, Ets};
use super::tree::{self, Node, Value};

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn quoted(p: &Path) -> String {
    format!("'{}'", p.to_string_lossy().replace('\\', "\\\\"))
}

const COLLECTION: i32 = 2000;
const IMAGE_VOLUME: i32 = 2001;
const FRAME: i32 = 2002;
const STACK_PROPERTIES: i32 = 2005;
const DIMENSION_DESCRIPTION: i32 = 2007;
const DIMENSION_PARAMETERS: i32 = 2008;
const DIMENSION_INDEX: i32 = 2023;
const STEP: i32 = 2013;
const EXTERNAL_FILE: i32 = 2018;
const IMAGE_BOUNDARY: i32 = 2053;
const PIXEL_IFD: i32 = 2016;
const STACK_NAME: i32 = 2030;
const STACK_TYPE: i32 = 2074;
const FRAME_SCALE: i32 = 2019;
const FRAME_UNIT: i32 = 2020;
/// `RWC_FRAME_ORIGIN` in the stack properties (in a frame, the same tag is `EXTERNAL_FILE`)
const FRAME_ORIGIN: i32 = 2018;
const FRAME_PROPERTIES: i32 = 2006;
/// The stage z of a frame, in its frame properties (slideio does not name it)
const FRAME_Z: i32 = 2014;
const CHANNEL_NAME: i32 = 2419;
const CHANNEL_WAVELENGTH: i32 = 2417;
const DISPLAY_COLOR: i32 = 2008;
const DISPLAY_LUT: i32 = 2004;
const UNITS: i32 = 268435456;
const VALUE: i32 = 268435458;

impl Node {
    pub fn child(&self, tag: i32) -> Option<&Node> {
        self.children.iter().find(|c| c.tag == tag)
    }

    pub fn all(&self, tag: i32) -> impl Iterator<Item = &Node> {
        self.children.iter().filter(move |c| c.tag == tag)
    }

    pub fn path(&self, tags: &[i32]) -> Option<&Node> {
        tags.iter().try_fold(self, |n, t| n.child(*t))
    }
}

fn kind_of(v: &Value) -> Option<&'static str> {
    let k = match v {
        Value::Int(i) => *i as f64,
        Value::UInt(u) => *u as f64,
        Value::Float(f) => *f,
        Value::Bool(b) => *b as i64 as f64,
        _ => return None,
    };
    if k == 1.0 {
        Some("z")
    } else if k == 2.0 {
        Some("t")
    } else if k == 3.0 {
        Some("lambda")
    } else if k == 4.0 {
        Some("c")
    } else if k == 9.0 {
        Some("phase")
    } else {
        None
    }
}

fn list_f64(v: &Value) -> Option<Vec<f64>> {
    match v {
        Value::Ints(x) => Some(x.iter().map(|&i| i as f64).collect()),
        Value::Floats(x) => Some(x.clone()),
        _ => None,
    }
}

/// One `MULTIDIM_IMAGE_VOLUME` (`_Volume`).
#[derive(Debug, Clone)]
pub struct Volume {
    pub node: Node,
    pub stack: i32,
    pub name: Value,
    pub kind: i64,
    /// (rows, columns)
    pub size: Option<(f64, f64)>,
    /// dimension -> coordinate slot, in the order the description names them
    pub slots: Vec<(&'static str, i64)>,
    /// dimension -> (step value, unit value)
    pub steps: Vec<(&'static str, Value, Value)>,
    /// channel index -> its DIMENSION_PARAMETERS node
    pub channels: Vec<(i32, Node)>,
}

fn set<T>(v: &mut Vec<(&'static str, T)>, k: &'static str, x: T) {
    match v.iter_mut().find(|(a, _)| *a == k) {
        Some(slot) => slot.1 = x,
        None => v.push((k, x)),
    }
}

impl Volume {
    fn new(node: &Node) -> Volume {
        let props = node.child(STACK_PROPERTIES);
        let name = props.and_then(|p| p.child(STACK_NAME)).map(|n| n.value.clone()).unwrap_or(Value::None);
        let kind = match props.and_then(|p| p.child(STACK_TYPE)).map(|n| &n.value) {
            Some(Value::Int(i)) => *i,
            Some(Value::UInt(u)) => *u as i64,
            Some(Value::Float(f)) => *f as i64,
            Some(Value::Bool(b)) => *b as i64,
            _ => 0,
        };
        let frames: Vec<&Node> = node.all(FRAME).filter(|f| f.child(EXTERNAL_FILE).is_some() || f.child(PIXEL_IFD).is_some()).collect();
        let size = frames.first().and_then(|f| f.path(&[EXTERNAL_FILE, IMAGE_BOUNDARY]))
            .and_then(|b| list_f64(&b.value)).filter(|v| v.len() == 4).map(|v| (v[3], v[2]));
        let mut slots = Vec::new();
        let mut steps = Vec::new();
        let mut by_kind: Vec<(&'static str, &Node)> = Vec::new();
        for described in node.all(DIMENSION_DESCRIPTION) {
            for params in described.all(DIMENSION_PARAMETERS) {
                let Some(kind) = params.child(DIMENSION_INDEX).and_then(|i| kind_of(&i.value)) else { continue };
                set(&mut by_kind, kind, described);
                set(&mut slots, kind, described.second as i64 + 2);
                if let (Some(s), Some(u)) = (params.path(&[STEP, VALUE]), params.path(&[STEP, UNITS])) {
                    match steps.iter_mut().find(|(a, _, _)| *a == kind) {
                        Some(slot) => *slot = (kind, s.value.clone(), u.value.clone()),
                        None => steps.push((kind, s.value.clone(), u.value.clone())),
                    }
                }
            }
        }
        let mut channels: Vec<(i32, Node)> = Vec::new();
        if let Some((_, c)) = by_kind.iter().find(|(k, _)| *k == "c") {
            for params in c.all(DIMENSION_PARAMETERS).filter(|p| p.second >= 0) {
                match channels.iter_mut().find(|(i, _)| *i == params.second) {
                    Some(slot) => slot.1 = params.clone(),
                    None => channels.push((params.second, params.clone())),
                }
            }
        }
        Volume { node: node.clone(), stack: node.second, name, kind, size, slots, steps, channels }
    }

    /// `fit_slots`: the slots reconciled with an ETS of `ndim` coordinates.
    pub fn fit_slots(&self, ndim: i64, pyramid: bool) -> Vec<(&'static str, i64)> {
        let mut slots = self.slots.clone();
        let level = if pyramid { ndim - 1 } else { -1 };
        let upper = if pyramid { ndim - 1 } else { ndim };
        slots.retain(|(k, v)| !((*k == "z" || *k == "t") && *v == level));
        if !slots.is_empty() && slots.iter().all(|(_, v)| *v >= upper) {
            for s in &mut slots {
                s.1 -= 1;
            }
        }
        let has = |s: &Vec<(&str, i64)>, k: &str| s.iter().find(|(a, _)| *a == k).map(|x| x.1);
        if has(&slots, "z").is_none() && has(&slots, "t").is_none() && ndim > 4 {
            let stated_c = has(&slots, "c");
            let mut wanted: Vec<(&'static str, i64)> = vec![("c", stated_c.unwrap_or(2))];
            wanted.push(("t", stated_c.map_or(3, |c| c + 2)));
            if ndim > 5 {
                wanted.push(("z", stated_c.map_or(4, |c| c + 1)));
            }
            for (kind, slot) in wanted {
                if has(&slots, kind).is_none() && 2 <= slot && slot < upper && !slots.iter().any(|(_, v)| *v == slot) {
                    slots.push((kind, slot));
                }
            }
        }
        slots.retain(|(_, v)| 2 <= *v && *v < upper);
        slots
    }
}

/// What the metadata reads of an image's volume (`_VsiImage._read_metadata`).
#[derive(Debug, Clone, Default)]
pub struct Facts {
    pub scale: Option<Vec<f64>>,
    /// the stage position of the first pixel, x and y, in `unit`
    pub origin: Option<Vec<f64>>,
    pub unit: Value,
    /// the stage z of the first frame that records one, (value, unit)
    pub z: Option<(Value, Value)>,
    /// (dimension, step value, unit value)
    pub steps: Vec<(&'static str, Value, Value)>,
    /// per channel: name, emission wavelength, colour (the last entry of DISPLAY_COLOR or
    /// the LUT's VALUE), each Value::None where the file has none
    pub channels: Vec<(Value, Value, Value)>,
}

/// One image (a stack's ETS, or a bare ETS).
#[derive(Debug, Clone)]
pub struct VsiImage {
    pub stack: i32,
    pub ets_path: PathBuf,
    pub ets: Ets,
    /// the image's name and its own name (None: the name is not the file's)
    pub name: String,
    pub own_name: Option<String>,
    /// level 0 (rows, columns)
    pub size: (i64, i64),
    pub slots: Vec<(&'static str, i64)>,
    /// t, c, z
    pub extents: (i64, i64, i64),
    /// None for a bare ETS
    pub facts: Option<Facts>,
}

#[derive(Debug, Clone)]
pub struct Vsi {
    pub path: PathBuf,
    pub images: Vec<VsiImage>,
    pub warnings: Vec<String>,
    pub bare: bool,
}

fn value_text(v: &Value) -> Option<String> {
    match v {
        Value::Text(s) if !s.is_empty() => Some(s.clone()),
        Value::Int(i) if *i != 0 => Some(i.to_string()),
        Value::UInt(u) if *u != 0 => Some(u.to_string()),
        Value::Float(f) if *f != 0.0 => Some(f.to_string()),
        _ => None,
    }
}

/// Every node with `tag` below `n`, depth first, in file order.
fn below<'a>(n: &'a Node, tag: i32, out: &mut Vec<&'a Node>) {
    for c in &n.children {
        if c.tag == tag {
            out.push(c);
        }
        below(c, tag, out);
    }
}

/// The stage z of a volume: the first `FRAME_Z` in the frame properties of its first frame
/// that records a number there, (value, unit). cellSens records it for multi-tile
/// acquisitions; a single-tile one has none.
fn frame_z(volume: &Node) -> Option<(Value, Value)> {
    let mut frames = Vec::new();
    below(volume, FRAME_PROPERTIES, &mut frames);
    frames.into_iter().find_map(|f| {
        let mut zs = Vec::new();
        below(f, FRAME_Z, &mut zs);
        let z = zs.first()?;
        let (v, u) = (z.child(VALUE)?, z.child(UNITS)?);
        matches!(v.value, Value::Int(_) | Value::UInt(_) | Value::Float(_)).then(|| (v.value.clone(), u.value.clone()))
    })
}

fn facts(v: &Volume, n_c: i64) -> Facts {
    let props = v.node.child(STACK_PROPERTIES);
    let mut f = Facts {
        scale: props.and_then(|p| p.child(FRAME_SCALE)).and_then(|s| list_f64(&s.value)).filter(|s| s.len() == 2),
        origin: props.and_then(|p| p.child(FRAME_ORIGIN)).and_then(|s| list_f64(&s.value)).filter(|s| s.len() == 2),
        unit: props.and_then(|p| p.child(FRAME_UNIT)).map(|u| u.value.clone()).unwrap_or(Value::None),
        z: frame_z(&v.node),
        steps: v.steps.clone(),
        channels: Vec::new(),
    };
    for c in 0..n_c {
        let mut node = v.channels.iter().find(|(i, _)| *i as i64 == c).map(|(_, n)| n);
        let mut is_props = false;
        if n_c == 1 {
            if let Some(p) = props.filter(|p| p.child(CHANNEL_NAME).is_some()) {
                if node.is_none_or(|n| n.child(CHANNEL_NAME).is_none()) {
                    node = Some(p);
                    is_props = true;
                }
            }
        }
        let name = node.and_then(|n| n.child(CHANNEL_NAME)).map(|n| n.value.clone()).unwrap_or(Value::None);
        let wave = node.and_then(|n| n.path(&[CHANNEL_WAVELENGTH, VALUE])).map(|n| n.value.clone()).unwrap_or(Value::None);
        let mut color = Value::None;
        if let Some(n) = node.filter(|_| !is_props) {
            for source in [n.child(DISPLAY_COLOR), n.path(&[DISPLAY_LUT, VALUE])].into_iter().flatten() {
                let last = match &source.value {
                    Value::Rgb(t) if !t.is_empty() => Some(Value::Rgb(vec![*t.last().unwrap()])),
                    Value::Ints(t) if !t.is_empty() => Some(Value::Int(*t.last().unwrap())),
                    Value::Floats(t) if !t.is_empty() => Some(Value::Float(*t.last().unwrap())),
                    _ => None,
                };
                if let Some(l) = last {
                    color = l;
                    break;
                }
            }
        }
        f.channels.push((name, wave, color));
    }
    f
}

/// `_ets_files`: (stack number, its first `frame_t*.ets`) of each `stack<N>` folder.
fn ets_files(folder: &Path) -> Vec<(i64, PathBuf)> {
    let mut found = Vec::new();
    let Ok(rd) = std::fs::read_dir(folder) else { return found };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let lower = name.to_lowercase();
        let Some(num) = lower.strip_prefix("stack").filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())) else { continue };
        let stack = folder.join(&name);
        if !stack.is_dir() {
            continue;
        }
        let mut frames: Vec<String> = std::fs::read_dir(&stack).into_iter().flatten().flatten()
            .map(|f| f.file_name().to_string_lossy().into_owned())
            .filter(|f| { let l = f.to_lowercase(); l.starts_with("frame_t") && l.ends_with(".ets") }).collect();
        frames.sort();
        if let Some(first) = frames.first() {
            found.push((num.parse::<i64>().unwrap_or(0), stack.join(first)));
        }
    }
    found.sort();
    found
}

fn extents(e: &Ets, slots: &[(&'static str, i64)], at: &str) -> Result<(i64, i64, i64)> {
    let (mut t, mut c, mut z) = (1, 1, 1);
    for (kind, slot) in slots {
        let n = e.top.get(*slot as usize).copied().unwrap_or(0) as i64 + 1;
        match *kind {
            "t" => t = n,
            "c" => c = n,
            "z" => z = n,
            k if n > 1 => return Err(unsupported(format!("{at}: a {k} dimension of {n}: not supported yet"))),
            _ => {}
        }
    }
    let unknown: Vec<i64> = (2..2 + e.extra_dims as i64).filter(|k| !slots.iter().any(|(_, v)| v == k) && e.top[*k as usize] > 0).collect();
    if !unknown.is_empty() {
        let shown: Vec<String> = unknown.iter().map(|k| k.to_string()).collect();
        return Err(unsupported(format!("{at}: tile coordinates [{}] vary but the metadata names no dimension for them", shown.join(", "))));
    }
    Ok((t, c, z))
}

fn rel(p: &Path, base: &Path) -> String {
    p.strip_prefix(base).map(|r| r.to_string_lossy().into_owned()).unwrap_or_else(|_| p.to_string_lossy().into_owned())
}

/// The `.vsi` at `path` with its image folder `folder` (None: missing), or a bare ETS.
pub fn open(path: &Path, folder: Option<&Path>) -> Result<Vsi> {
    let head = {
        use std::io::Read;
        let mut h = [0u8; 4];
        let mut f = std::fs::File::open(path)?;
        let n = f.read(&mut h)?;
        h[..n].to_vec()
    };
    if head.starts_with(b"SIS") {
        let e = ets::open(path)?;
        if (2..2 + e.extra_dims.max(0) as usize).any(|k| e.top[k] > 0) {
            return Err(unsupported(format!("{}: an ETS file with {} dimensions besides x / y: only its .vsi says which is z, t or channel; open the .vsi", quoted(path), e.extra_dims)));
        }
        let size = ((e.top[1] as i64 + 1) * e.tile.0 as i64, (e.top[0] as i64 + 1) * e.tile.1 as i64);
        let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        return Ok(Vsi { path: path.to_path_buf(), bare: true, warnings: Vec::new(), images: vec![VsiImage {
            stack: 0, ets_path: path.to_path_buf(), ets: e, name, own_name: None, size, slots: Vec::new(), extents: (1, 1, 1), facts: None }] });
    }
    let data = std::fs::read(path)?;
    let root = tree::read_tree(&data);
    let volumes: Vec<Volume> = root.child(COLLECTION).map(|c| c.all(IMAGE_VOLUME).map(Volume::new).collect()).unwrap_or_default();
    let at = quoted(path);
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let files = folder.filter(|f| f.is_dir()).map(ets_files).unwrap_or_default();
    let mut warnings = Vec::new();
    if files.is_empty() && volumes.iter().any(|v| v.size.is_some()) {
        warnings.push(format!("{at}: its image folder '_{stem}_' is missing: only the macro picture is read"));
    }
    let claimed: Vec<i64> = files.iter().map(|(s, _)| *s).collect();
    let mut pool: Vec<&Volume> = volumes.iter().filter(|v| v.size.is_some()).collect();
    let base = path.parent().unwrap_or(Path::new(""));
    let mut images = Vec::new();
    for (stack, ets_path) in &files {
        let e = ets::open(ets_path)?;
        let (th, tw) = (e.tile.0 as f64, e.tile.1 as f64);
        let (top_x, top_y) = (e.top[0] as f64, e.top[1] as f64);
        let fits: Vec<usize> = (0..pool.len()).filter(|&i| {
            let (r, c) = pool[i].size.unwrap();
            top_y * th <= r && r <= (top_y + 1.0) * th && top_x * tw <= c && c <= (top_x + 1.0) * tw
        }).collect();
        let pick = fits.iter().copied().find(|&i| pool[i].stack as i64 == *stack)
            .or_else(|| fits.iter().copied().find(|&i| !claimed.contains(&(pool[i].stack as i64))));
        let Some(i) = pick else {
            warnings.push(format!("{at}: '{}' matches no image of the metadata: left out", rel(ets_path, base).replace('\\', "\\\\")));
            continue;
        };
        let v = pool.remove(i);
        let slots = v.fit_slots(e.ndim as i64, e.pyramid);
        let ext = extents(&e, &slots, &format!("{at} stack {stack}"))?;
        if e.components > 1 && ext.1 > 1 {
            return Err(unsupported(format!("{at} stack {stack}: RGB tiles along a channel dimension")));
        }
        let role = match v.kind { 256 => Some("label"), 1 => Some("overview"), _ => None };
        let own = role.map(str::to_string).or_else(|| value_text(&v.name));
        let name = own.clone().unwrap_or_else(|| format!("stack{stack}"));
        let (r, c) = v.size.unwrap();
        let f = facts(v, ext.1);
        images.push(VsiImage { stack: *stack as i32, ets_path: ets_path.clone(), ets: e, name, own_name: own, size: (r as i64, c as i64),
                               slots, extents: ext, facts: Some(f) });
    }
    Ok(Vsi { path: path.to_path_buf(), images, warnings, bare: false })
}

/// `_halved`: level `k` of `n` pixels (rounded up).
pub fn halved(n: i64, level: i32) -> i64 {
    -((-n).div_euclid(1 << level))
}

impl Vsi {
    /// The engine's rows of image `k`'s `level` for (t, c, z) planes [(t, c, z, byte offset of
    /// the plane in the output)], rows `y`, columns `x`, components `s`; tiles the table
    /// lacks have none (the caller fills them with the background).
    #[allow(clippy::too_many_arguments)]
    pub fn plan(&self, k: usize, index: &std::collections::HashMap<Vec<i32>, (u64, u32)>, level: i32,
                planes: &[(i64, i64, i64, i64)], y: (i64, i64), x: (i64, i64), s: (i64, i64), strides: [i64; 3])
                -> Vec<[i64; PLAN_COLUMNS]> {
        let Some(im) = self.images.get(k) else { return Vec::new() };
        let n_extra = im.ets.extra_dims.max(0) as usize;
        let coords: Vec<(Vec<i32>, i64)> = planes.iter().map(|&(t, c, z, dst)| {
            let mut extra = vec![0i32; n_extra];
            for (kind, value) in [("t", t), ("c", c), ("z", z)] {
                if let Some((_, slot)) = im.slots.iter().find(|(a, _)| *a == kind) {
                    if let Some(e) = extra.get_mut(*slot as usize - 2) {
                        *e = value as i32;
                    }
                }
            }
            (extra, dst)
        }).collect();
        ets::plan(&im.ets, index, level, &coords, y, x, s, strides)
    }
}
