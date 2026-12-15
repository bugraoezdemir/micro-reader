//! BigDataViewer / BigStitcher datasets (a SpimData XML and its HDF5 file) as
//! micro-reader's `bdv` backend reads them (backends/bdv.py; Workplan MR5 / RP6 / MR56:
//! the model in Rust, Python only binds). The XML is `crate::bdv`'s.
//!
//! Images: one per tile, angle and illumination (indices `tile`, `view`, `illumination`,
//! each only when it takes several values), channels on `c`, time points on `t`; stored
//! levels as resolutions; `tiles="mosaic"` places each angle / illumination's tiles on
//! one canvas. Placement (plan 4.8, 9.16): the nominal transforms of an image's views
//! (one shared placement, else none) give a position in `global` when they scale and
//! shift, else an affine edge into it; the transforms listed before them (stitching,
//! registrations) an edge into `global-registered`. Placements are worked out when the
//! declarations or an image's metadata first ask (a malformed registration is refused
//! then, as in Python).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::models::{attr_text, dataset_of, numbered, Image, Source};
use super::tree::{Node, Tree};
use crate::bdv::{Setup, Transforms, Xml};
use crate::error::{Error, ErrorKind, Result};
use crate::model::{Channel, Metadata, Quantity};
use crate::text::{float_repr, repr};
use crate::units::{quantity_of, to};

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

/// A 4 x 4 matrix, rows first.
pub type M4 = [[f64; 4]; 4];

/// Two views share a placement when their nominal matrices agree this closely.
const SAME_PLACEMENT: f64 = 1e-9;
/// A turning placement gives one global unit the same length along x, y, z to this.
const ISOTROPIC: f64 = 1e-6;
/// A placement whose determinant is this small next to its column lengths flattens.
const SINGULAR: f64 = 1e-12;
/// An edge whose linear part is this close to the identity is a translation.
const IDENTITY: f64 = 1e-12;
/// ViewTransform names that place a view where the acquisition put it.
const NOMINAL: [&str; 3] = ["calibration", "translation to regular grid", "translation from tile configuration"];
/// What an attribute of a view setup becomes, in this order.
const ATTRIBUTE_INDEX: [(&str, &str); 3] = [("tile", "tile"), ("angle", "view"), ("illumination", "illumination")];
/// An HDF5 file read alone: XMLs of its folder checked for naming it.
const MAX_NAMING_XMLS: usize = 32;
const SETTINGS: &str = ".settings.xml";

fn eye() -> M4 {
    let mut m = [[0.0; 4]; 4];
    for (k, row) in m.iter_mut().enumerate() {
        row[k] = 1.0;
    }
    m
}

fn mul(a: &M4, b: &M4) -> M4 {
    let mut c = [[0.0; 4]; 4];
    for (i, row) in c.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    c
}

fn of12(v: &[f64; 12]) -> M4 {
    [[v[0], v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]], [v[8], v[9], v[10], v[11]], [0.0, 0.0, 0.0, 1.0]]
}

/// numpy's `isclose(a, b, rtol, atol)`: |a - b| <= atol + rtol |b|.
fn close(a: f64, b: f64, rtol: f64, atol: f64) -> bool {
    a == b || (a - b).abs() <= atol + rtol * b.abs()
}

fn same(a: Option<&M4>, b: Option<&M4>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => (0..4).all(|i| (0..4).all(|j| close(a[i][j], b[i][j], SAME_PLACEMENT, SAME_PLACEMENT))),
        _ => false,
    }
}

/// `np.allclose(linear, np.diag(np.diag(linear)))` (rtol 1e-5, atol 1e-8).
fn diagonal(l: &M4) -> bool {
    (0..3).all(|i| (0..3).all(|j| close(l[i][j], if i == j { l[i][i] } else { 0.0 }, 1e-5, 1e-8)))
}

/// `_scales_and_shifts`: only positive scales and shifts.
fn scales_and_shifts(m: &M4) -> bool {
    diagonal(m) && (0..3).all(|k| m[k][k] > 0.0)
}

/// Where an image's views put it (`_Placement`): a position in `global`, or an edge
/// into it (`nominal`); an edge into `global-registered`. Edges map the image's
/// coordinates (pixel index times voxel size, plus the position) over x, y, z.
#[derive(Debug, Clone, Default)]
pub struct Placement {
    pub position: Vec<(char, Quantity)>,
    pub nominal: Option<M4>,
    pub registered: Option<M4>,
}

/// `_pixel_sizes` of a view setup.
fn pixel_sizes(s: &Setup) -> Vec<(char, Quantity)> {
    let unit = s.unit.clone().unwrap_or_else(|| "None".into());
    if matches!(unit.trim().to_lowercase().as_str(), "pixel" | "pixels") {
        let given: Vec<(char, f64)> = ['x', 'y', 'z'].iter().zip(&s.voxel).filter(|(_, v)| **v != 0.0)
            .map(|(a, v)| (*a, *v)).collect();
        if given.iter().all(|(_, v)| *v == 1.0) {
            return Vec::new();
        }
        return given.into_iter().map(|(a, v)| (a, Quantity { value: v, unit: "pixel" })).collect();
    }
    ['x', 'y', 'z'].iter().zip(&s.voxel)
        .filter_map(|(a, v)| quantity_of(*v, s.unit.as_deref(), true, None).map(|q| (*a, q))).collect()
}

fn get(v: &[(char, Quantity)], a: char) -> Option<Quantity> {
    v.iter().find(|(k, _)| *k == a).map(|(_, q)| *q)
}

/// `_lengths`: one global unit along x, y, z in the image's voxel unit.
fn lengths(l: &M4, sizes: &[(char, Quantity)]) -> Option<[f64; 3]> {
    let (x, y, z) = (get(sizes, 'x')?, get(sizes, 'y')?, get(sizes, 'z')?);
    if sizes.len() != 3 || x.unit != y.unit || y.unit != z.unit {
        return None;
    }
    let voxel = [x.value, y.value, z.value];
    let diag = diagonal(l);
    let steps: [f64; 3] = if diag {
        [l[0][0].abs(), l[1][1].abs(), l[2][2].abs()]
    } else {
        std::array::from_fn(|k| (l[0][k] * l[0][k] + l[1][k] * l[1][k] + l[2][k] * l[2][k]).sqrt())
    };
    let det = l[0][0] * (l[1][1] * l[2][2] - l[1][2] * l[2][1]) - l[0][1] * (l[1][0] * l[2][2] - l[1][2] * l[2][0])
        + l[0][2] * (l[1][0] * l[2][1] - l[1][1] * l[2][0]);
    if steps.iter().any(|s| *s <= 0.0) || det.abs() <= SINGULAR * steps.iter().product::<f64>() {
        return None;
    }
    let len = [voxel[0] / steps[0], voxel[1] / steps[1], voxel[2] / steps[2]];
    if diag {
        return Some(len);
    }
    let lo = len.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = len.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if hi - lo > ISOTROPIC * hi {
        return None;
    }
    Some([(len[0] + len[1] + len[2]) / 3.0; 3])
}

/// What an image of the model is: the views of setup group `g` (a level or a tile), or
/// mosaic `n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Views(usize),
    Mosaic(usize),
}

/// A dataset's XML and what each image's placement is worked out from.
pub struct State {
    xml: Option<Xml>,
    timepoints: Vec<i64>,
    missing: HashSet<(i64, i64)>,
    channel_names: Vec<(i64, Option<String>)>,
    groups: Vec<Vec<Setup>>,
    placements: Mutex<HashMap<usize, Placement>>,
    by_view: Mutex<Option<HashMap<(i64, i64), Transforms>>>,
    /// each mosaic's position: its first tile's, at the canvas corner along y and x
    mosaic_corners: Vec<Vec<(char, Quantity)>>,
    /// the role of each image of `Files::images`
    pub roles: Vec<Role>,
}

impl State {
    /// `_Xml.transforms` of a view: its transforms as listed (the first ViewRegistration
    /// of the view), None without any or with a malformed one.
    fn transforms(&self, tp: i64, setup: i64) -> Result<Transforms> {
        let xml = self.xml.as_ref().expect("an XML");
        let mut by_view = self.by_view.lock().unwrap_or_else(|e| e.into_inner());
        if by_view.is_none() {
            let regs = xml.registrations.as_ref().map_err(|e| e.clone())?;
            let mut map = HashMap::new();
            for (k, t) in regs {
                map.entry(*k).or_insert_with(|| t.clone());
            }
            *by_view = Some(map);
        }
        Ok(by_view.as_ref().and_then(|m| m.get(&(tp, setup)).cloned()).flatten())
    }

    /// `_Xml.split`: (nominal, placed, registered) of a view; None: no transforms.
    fn split(&self, tp: i64, setup: i64) -> Result<Option<(M4, bool, Option<M4>)>> {
        let Some(listed) = self.transforms(tp, setup)? else { return Ok(None) };
        let (mut nominal, mut placed, mut n) = (eye(), false, listed.len());
        for (name, values) in listed.iter().rev() {
            let lower = name.as_ref().map(|s| s.to_lowercase());
            if lower.as_deref().is_some_and(|nm| !NOMINAL.contains(&nm)) {
                break;
            }
            let m = of12(values);
            nominal = mul(&m, &nominal);
            placed = placed || lower.as_deref() != Some("calibration") || (0..3).any(|k| m[k][3] != 0.0);
            n -= 1;
        }
        let mut registered: Option<M4> = None;
        for (_, values) in &listed[..n] {
            let m = of12(values);
            registered = Some(match registered { None => m, Some(r) => mul(&r, &m) });
        }
        Ok(Some((nominal, placed, registered)))
    }

    /// The placement of an image of role `role` (worked out once per group).
    pub fn placement(&self, role: Role) -> Result<Placement> {
        let g = match role {
            Role::Mosaic(n) => return Ok(Placement { position: self.mosaic_corners[n].clone(), ..Default::default() }),
            Role::Views(g) => g,
        };
        if let Some(p) = self.placements.lock().unwrap_or_else(|e| e.into_inner()).get(&g) {
            return Ok(p.clone());
        }
        let p = self.place(g)?;
        self.placements.lock().unwrap_or_else(|e| e.into_inner()).insert(g, p.clone());
        Ok(p)
    }

    /// `_place`.
    fn place(&self, g: usize) -> Result<Placement> {
        if self.xml.is_none() {
            return Ok(Placement::default());
        }
        let group = &self.groups[g];
        let mut first: Option<(M4, bool, Option<M4>)> = None;
        let mut one_registration = true;
        for &tp in &self.timepoints {
            for s in group {
                if self.missing.contains(&(tp, s.id)) {
                    continue;
                }
                let Some(parts) = self.split(tp, s.id)? else { return Ok(Placement::default()) };
                match &first {
                    None => first = Some(parts),
                    Some(f) => {
                        if parts.1 != f.1 || !same(Some(&parts.0), Some(&f.0)) {
                            return Ok(Placement::default());
                        } else if !same(parts.2.as_ref(), f.2.as_ref()) {
                            one_registration = false;
                        }
                    }
                }
            }
        }
        let Some((nominal, placed, registered)) = first else { return Ok(Placement::default()) };
        let sizes = pixel_sizes(&group[0]);
        let mut position = Vec::new();
        if placed && !sizes.is_empty() && scales_and_shifts(&nominal) {
            for (k, axis) in ['x', 'y', 'z'].iter().enumerate() {
                if let Some(q) = get(&sizes, *axis) {
                    position.push((*axis, Quantity { value: nominal[k][3] * q.value / nominal[k][k], unit: q.unit }));
                }
            }
        }
        let Some(len) = lengths(&nominal, &sizes) else { return Ok(Placement { position, ..Default::default() }) };
        let mut to_image = eye();
        let mut to_pixels = eye();
        for (k, a) in ['x', 'y', 'z'].iter().enumerate() {
            to_image[k][k] = len[k];
            to_pixels[k][k] = 1.0 / get(&sizes, *a).map_or(1.0, |q| q.value);
        }
        if !position.is_empty() {
            // an edge starts at the image as placed (3.21)
            let mut shift = eye();
            for (k, a) in ['x', 'y', 'z'].iter().enumerate() {
                shift[k][3] = -get(&position, *a).map_or(0.0, |q| q.value);
            }
            to_pixels = mul(&to_pixels, &shift);
        }
        let edge = (placed && position.is_empty()).then(|| mul(&mul(&to_image, &nominal), &to_pixels));
        let registered = match registered {
            Some(r) if one_registration => Some(mul(&mul(&mul(&to_image, &r), &nominal), &to_pixels)),
            _ => None,
        };
        Ok(Placement { position, nominal: edge, registered })
    }

    /// `_metadata` of the views of group `g`.
    fn views_metadata(&self, g: usize) -> Result<Metadata> {
        let group = &self.groups[g];
        if self.xml.is_none() {
            return Ok(Metadata { channels: vec![Channel::default(); group.len().max(1)], ..Default::default() });
        }
        let channels = group.iter().map(|s| {
            let channel = s.attributes.iter().find(|(k, _)| k == "channel").map(|(_, v)| *v);
            let name = channel.and_then(|c| self.channel_names.iter().find(|(id, _)| *id == c).and_then(|(_, n)| n.clone()));
            // an id for a name says nothing
            let name = name.filter(|n| channel.is_none_or(|c| *n != c.to_string()));
            Channel { name, ..Default::default() }
        }).collect();
        let position = self.placement(Role::Views(g))?.position;
        let system = (!position.is_empty()).then_some(0);
        Ok(Metadata { pixel_sizes: pixel_sizes(&group[0]), position, channels, coordinate_system: system, ..Default::default() })
    }

    /// The metadata of an image of role `role`; a mosaic's is its first tile's (of group
    /// `first_tile`), placed at the canvas corner.
    pub fn metadata(&self, role: Role, first_tile: Option<usize>) -> Result<Metadata> {
        match (role, first_tile) {
            (Role::Mosaic(n), Some(g)) => {
                let mut md = self.views_metadata(g)?;
                for (a, q) in self.mosaic_corners[n].iter().filter(|(a, _)| *a == 'y' || *a == 'x') {
                    match md.position.iter_mut().find(|(k, _)| k == a) {
                        Some(e) => e.1 = *q,
                        None => md.position.push((*a, *q)),
                    }
                }
                Ok(md)
            }
            (Role::Views(g), _) => self.views_metadata(g),
            _ => Ok(Metadata::default()),
        }
    }
}

/// `_edge`: an edge over `axes` as ("translation", [the shift per axis]) or ("affine",
/// rows, the shift last); None when an x, y or z axis the image lacks is not at 0.
pub fn edge(m: &M4, axes: &str) -> Option<(&'static str, Vec<Vec<f64>>)> {
    let xyz = ['x', 'y', 'z'];
    for (k, axis) in xyz.iter().enumerate() {
        if !axes.contains(*axis) {
            let mut kept: Vec<usize> = xyz.iter().enumerate().filter(|(_, o)| axes.contains(**o)).map(|(j, _)| j).collect();
            kept.push(3);
            if !kept.iter().all(|&j| close(m[k][j], 0.0, 0.0, SAME_PLACEMENT)) {
                return None;
            }
        }
    }
    let mut rows = Vec::new();
    for a in axes.chars() {
        let row: Vec<f64> = match xyz.iter().position(|x| *x == a) {
            Some(k) => axes.chars().map(|b| xyz.iter().position(|x| *x == b).map_or(0.0, |j| m[k][j]))
                .chain([m[k][3]]).collect(),
            None => axes.chars().map(|b| if b == a { 1.0 } else { 0.0 }).chain([0.0]).collect(),
        };
        rows.push(row.into_iter().map(|v| v + 0.0).collect::<Vec<f64>>());     // + 0.0: no -0.0
    }
    let n = axes.chars().count();
    if (0..n).all(|i| (0..n).all(|j| close(rows[i][j], if i == j { 1.0 } else { 0.0 }, 0.0, IDENTITY))) {
        return Some(("translation", vec![rows.iter().map(|r| r[n]).collect()]));
    }
    Some(("affine", rows))
}

// ---------------------------------------------------------------- the images

/// numpy's dtype code of a BigDataViewer `dataType` (`np.dtype(name)`), None when numpy
/// knows no such type.
fn data_type_code(name: &str) -> Option<&'static str> {
    Some(match name {
        "uint8" | "u1" | "|u1" | "B" | "ubyte" => "u1",
        "int8" | "i1" | "|i1" | "b" | "byte" => "i1",
        "uint16" | "u2" | "<u2" | "H" | "ushort" => "u2",
        "int16" | "i2" | "<i2" | "h" | "short" => "i2",
        "uint32" | "u4" | "<u4" | "I" | "uintc" => "u4",
        "int32" | "i4" | "<i4" | "i" | "intc" => "i4",
        "uint64" | "u8" | "<u8" | "Q" | "uint" => "u8",
        "int64" | "i8" | "<i8" | "q" | "int" | "l" => "i8",
        "float16" | "f2" | "<f2" | "e" | "half" => "f2",
        "float32" | "f4" | "<f4" | "f" | "single" => "f4",
        "float64" | "f8" | "<f8" | "d" | "double" | "float" => "f8",
        "bool" | "?" | "b1" => "b1",
        "complex64" | "c8" | "F" => "c8",
        "complex128" | "c16" | "D" | "complex" => "c16",
        _ => return None,
    })
}

/// `_pixel_type`: the image's dtype (the stored values viewed as `dataType` when it
/// names another kind; the original format's int16 as uint16).
fn pixel_type(stored: &[String], declared: &[String], where_: &str) -> Result<String> {
    let mut kinds: Vec<String> = stored.to_vec();
    kinds.sort();
    kinds.dedup();
    let mut decl = declared.to_vec();
    decl.sort();
    decl.dedup();
    if kinds.len() != 1 || decl.len() > 1 {
        let mut all: Vec<String> = kinds.iter().map(|d| super::imaris::dtype_str(d)).chain(decl.iter().cloned()).collect();
        all.sort();
        all.dedup();
        return Err(unsupported(format!("{where_}: views of one image differ in type [{}]",
                                       all.iter().map(|s| repr(s)).collect::<Vec<_>>().join(", "))));
    }
    let code = kinds[0].trim_start_matches(['<', '>', '=', '|']).to_string();
    let size = &code[1..];
    if let Some(name) = decl.first() {
        let want = data_type_code(name).ok_or_else(|| unsupported(format!("{where_}: BigDataViewer dataType {}", repr(name))))?;
        if &want[1..] != size || !"iuf".contains(&want[..1]) {
            return Err(corrupt(format!("{where_}: dataType {} but the data is {}", repr(name), super::imaris::dtype_str(&kinds[0]))));
        }
        return Ok(format!("={want}"));
    }
    if code == "i2" {
        return Ok("=u2".into());                 // the original format: uint16 stored as int16
    }
    Ok(format!("={code}"))
}

fn cells(tp: i64, setup: i64, level: usize) -> String {
    format!("t{tp:05}/s{setup:02}/{level}/cells")
}

/// Python's repr of an index dict ({'series': 0, 'tile': 1}).
fn index_repr(index: &[(&str, i64)]) -> String {
    format!("{{{}}}", index.iter().map(|(k, v)| format!("'{k}': {v}")).collect::<Vec<_>>().join(", "))
}

fn tuple(v: &[u64]) -> String {
    if v.len() == 1 { format!("({},)", v[0]) } else { format!("({})", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")) }
}

/// Python's `round(x, n)`.
fn round_to(x: f64, n: usize) -> f64 {
    format!("{x:.n$}").parse().unwrap_or(x)
}

fn floats(v: &[f64]) -> String {
    format!("[{}]", v.iter().map(|x| float_repr(*x)).collect::<Vec<_>>().join(", "))
}

/// Setups grouped into images: (the values of the grouping attributes, the setups).
type SetupGroups = Vec<(Vec<i64>, Vec<Setup>)>;

/// A pyramid of one setup group: (group, its levels).
type Pyramid = (usize, Vec<Image>);

/// A BigDataViewer dataset opened: its tree, images (the listed ones' pyramids, then
/// the tiles of mosaics, unlisted), their placement state, format and member files.
pub struct Opened {
    pub tree: Tree,
    pub images: Vec<Image>,
    pub state: State,
    pub format: &'static str,
    pub members: Vec<PathBuf>,
}

/// The images of a BigDataViewer dataset (`path` the XML, or the HDF5 file alone).
pub fn open(path: &str, mosaic: bool, all_levels: bool, warnings: &mut Vec<(&'static str, String)>) -> Result<Opened> {
    let is_xml = path.to_lowercase().ends_with(".xml");
    let (xml, h5_path, members) = if is_xml {
        let x = crate::bdv::open(Path::new(path))?;
        let files = x.pixel_files.clone()?;
        let h5 = files[0].clone();
        (Some(x), h5, files)
    } else {
        let others = naming_xmls(Path::new(path));
        let hint = if others.is_empty() { "open the dataset's .xml for them".to_string() } else {
            format!("open one of the XMLs naming it, {}, for them", others.iter().map(|n| repr(n)).collect::<Vec<_>>().join(", "))
        };
        warnings.push(("composite", format!("{}: a BigDataViewer HDF5 file without the XML of its name: its view setups are \
                                             read as the 'sequence' index, without pixel sizes or channel names ({hint})",
                                            repr(path))));
        (None, PathBuf::from(path), Vec::new())
    };
    let tree = Tree::open(&h5_path).map_err(|e| match e.kind {
        ErrorKind::Unsupported => e,
        _ => corrupt(format!("{}: {}", repr(&h5_path.to_string_lossy()), e.message)),
    })?;
    let where_ = Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let root = tree.root();
    let (mut setups, timepoints, missing, names) = match &xml {
        Some(x) => (x.setups.clone()?, x.timepoints.clone()?, x.missing.clone()?, x.attribute_names.clone()),
        None => {
            // a setup behind a broken link is no setup (h5py: KeyError), as in classify
            let keys = tree.keys(&root);
            let mut ids: Vec<i64> = keys.iter().filter(|n| numbered(n, 's', 2)).filter(|n| {
                tree.get(&root, n).is_some_and(|g| tree.is_group(&g) && tree.keys(&g).iter().any(|k| k == "resolutions"))
            }).filter_map(|n| n[1..].parse().ok()).collect();
            ids.sort();
            let setups = ids.iter().map(|&i| Setup { id: i, name: None, size: None, unit: None, voxel: Vec::new(),
                                                    attributes: vec![("sequence".into(), i)] }).collect();
            let mut tps: Vec<i64> = keys.iter().filter(|n| numbered(n, 't', 5)).filter_map(|n| n[1..].parse().ok()).collect();
            tps.sort();
            (setups, tps, Vec::new(), Vec::new())
        }
    };
    if setups.is_empty() || timepoints.is_empty() {
        return Err(corrupt(format!("{where_}: no view setups or no time points")));
    }
    let missing: HashSet<(i64, i64)> = missing.into_iter().collect();
    let attr = |s: &Setup, a: &str| s.attributes.iter().find(|(k, _)| k == a).map_or(0, |(_, v)| *v);
    let group_by = |setups: &[Setup], dims: &[String]| -> SetupGroups {
        let mut out: SetupGroups = Vec::new();
        let mut at: HashMap<Vec<i64>, usize> = HashMap::new();
        for s in setups {
            let key: Vec<i64> = dims.iter().map(|a| attr(s, a)).collect();
            match at.get(&key) {
                Some(&k) => out[k].1.push(s.clone()),
                None => {
                    at.insert(key.clone(), out.len());
                    out.push((key, vec![s.clone()]));
                }
            }
        }
        out
    };
    let distinct = |setups: &[Setup], a: &str| -> Vec<i64> {
        let mut v: Vec<i64> = setups.iter().map(|s| attr(s, a)).collect();
        v.sort();
        v.dedup();
        v
    };
    // images: setups grouped by their non-channel attributes; channels stacked
    let (dims, mut groups, ranks): (Vec<String>, SetupGroups, Vec<Vec<i64>>) = if xml.is_some() {
        let mut dims: Vec<String> = ATTRIBUTE_INDEX.iter().map(|(a, _)| a.to_string())
            .filter(|a| distinct(&setups, a).len() > 1).collect();
        let mut groups = group_by(&setups, &dims);
        for (_, m) in groups.iter_mut() {
            m.sort_by_key(|s| (attr(s, "channel"), s.id));
        }
        if groups.iter().any(|(_, m)| distinct(m, "channel").len() != m.len()) {
            // setups that no attribute micro-reader knows tells apart: each an image of
            // its own, index "sequence"
            for s in setups.iter_mut() {
                let id = s.id;
                match s.attributes.iter_mut().find(|(k, _)| k == "sequence") {
                    Some(e) => e.1 = id,
                    None => s.attributes.push(("sequence".into(), id)),
                }
            }
            dims.push("sequence".into());
            groups = group_by(&setups, &dims);
        }
        let ranks = dims.iter().map(|a| distinct(&setups, a)).collect();
        (dims, groups, ranks)
    } else {
        (vec!["sequence".into()], setups.iter().map(|s| (vec![s.id], vec![s.clone()])).collect(),
         vec![setups.iter().map(|s| s.id).collect()])
    };
    let index_names: Vec<&'static str> = dims.iter()
        .map(|a| ATTRIBUTE_INDEX.iter().find(|(k, _)| k == a).map_or("sequence", |(_, v)| *v)).collect();
    groups.sort_by(|a, b| a.0.cmp(&b.0));
    let mut absent: Vec<String> = Vec::new();
    let mut pyramids: Vec<Pyramid> = Vec::new();
    let mut state_groups: Vec<Vec<Setup>> = Vec::new();
    for (gkey, group) in &groups {
        let g = state_groups.len();
        state_groups.push(group.clone());
        let mut index: Vec<(&'static str, i64)> = vec![("series", 0)];
        for ((name, rank), v) in index_names.iter().zip(&ranks).zip(gkey) {
            index.push((name, rank.iter().position(|r| r == v).unwrap_or(0) as i64));
        }
        let mut n_levels: Vec<u64> = group.iter().map(|s| {
            tree.get(&root, &format!("s{:02}/resolutions", s.id)).and_then(|n| dataset_of(&tree, &n))
                .map_or(1, |(sh, _, _)| sh.first().copied().unwrap_or(1))
        }).collect();
        n_levels.sort();
        n_levels.dedup();
        if n_levels.len() != 1 {
            return Err(unsupported(format!("{where_}: the channels of {} store different numbers of levels [{}]", index_repr(&index),
                                           n_levels.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", "))));
        }
        let declared: Vec<String> = group.iter().filter_map(|s| {
            tree.get(&root, &format!("s{:02}", s.id)).and_then(|n| attr_text(&tree, &n, "dataType")).filter(|d| !d.is_empty())
        }).collect();
        let mut pyramid = Vec::new();
        for level in 0..n_levels[0] as usize {
            let mut grid: Vec<Vec<Option<Node>>> = Vec::new();
            for &tp in &timepoints {
                let mut row = Vec::new();
                for s in group {
                    let name = cells(tp, s.id, level);
                    let listed_missing = missing.contains(&(tp, s.id));
                    let ds = if listed_missing { None } else { tree.get(&root, &name).filter(|n| tree.is_dataset(n)) };
                    if ds.is_none() && level == 0 && !listed_missing {
                        absent.push(name);
                    }
                    row.push(ds);
                }
                grid.push(row);
            }
            let present: Vec<&Node> = grid.iter().flatten().flatten().collect();
            if present.is_empty() {
                break;                                   // nothing stored at this level
            }
            let mut shapes: Vec<Vec<u64>> = Vec::new();
            let mut stored: Vec<String> = Vec::new();
            let mut chunks = None;
            for (j, n) in present.iter().enumerate() {
                let (sh, d, c) = dataset_of(&tree, n).ok_or_else(|| corrupt(format!("{where_}: {} is no dataset", repr(&n.name))))?;
                if j == 0 {
                    chunks = c;
                }
                if !shapes.contains(&sh) {
                    shapes.push(sh);
                }
                stored.push(d);
            }
            if shapes.len() != 1 || shapes[0].len() != 3 {
                shapes.sort();
                return Err(unsupported(format!("{where_}: the views of {} at level {level} have different shapes [{}]",
                                               index_repr(&index), shapes.iter().map(|s| tuple(s)).collect::<Vec<_>>().join(", "))));
            }
            let zyx = shapes[0].clone();
            if level == 0 && xml.is_some() {
                let mut sizes: Vec<[i64; 3]> = group.iter().filter_map(|s| s.size).collect();
                sizes.sort();
                sizes.dedup();
                let data: Vec<i64> = zyx.iter().map(|v| *v as i64).collect();
                if !sizes.is_empty() && (sizes.len() != 1 || sizes[0].to_vec() != data) {
                    return Err(corrupt(format!("{where_}: view setup size [{}] (z, y, x) but the HDF5 data is {}",
                                               sizes.iter().map(|s| format!("({}, {}, {})", s[0], s[1], s[2])).collect::<Vec<_>>().join(", "),
                                               tuple(&zyx))));
                }
            }
            let dtype = pixel_type(&stored, &declared, &where_)?;
            let label = dims.iter().zip(gkey).map(|(a, v)| format!("{a} {v}")).collect::<Vec<_>>().join(" ");
            let mut level_index = index.clone();
            if level > 0 || all_levels {
                level_index.push(("resolution", level as i64));
            }
            let mut shape = vec![timepoints.len() as u64, group.len() as u64];
            shape.extend(&zyx);
            pyramid.push(Image {
                axes: "tczyx".into(), shape, dtype, name: format!("{where_} {label}").trim().to_string(), own_name: None,
                label: None, index: level_index, read_unit: chunks.map(|c| [1, 1].into_iter().chain(c).collect()),
                source: Source::Grid { cells: grid }, metadata: None, pyramid: Vec::new(), listed: true, notes: Vec::new(), edge: None,
            });
        }
        if pyramid.is_empty() {
            continue;
        }
        // the setup's own name, when every setup of the image (its channels) gives the
        // same one; a name that is the setup's id says nothing
        let mut given: Vec<Option<String>> = group.iter().map(|s| s.name.clone()).collect();
        given.sort();
        given.dedup();
        let own = if given.len() == 1 { given[0].clone() } else { None };
        let own = own.filter(|o| o.trim() != group[0].id.to_string());
        for im in pyramid.iter_mut() {
            im.own_name = own.clone();
        }
        pyramids.push((g, pyramid));
    }
    let lost = xml.as_ref().map(|x| x.missing_files.clone()).unwrap_or_default();
    let channel_names = names.iter().find(|(k, _)| k.as_deref() == Some("channel")).map(|(_, v)| v.clone()).unwrap_or_default();
    let mut state = State { xml, timepoints, missing, channel_names, groups: state_groups, placements: Default::default(),
                            by_view: Default::default(), mosaic_corners: Vec::new(), roles: Vec::new() };
    let mut images = Vec::new();
    if mosaic && index_names.contains(&"tile") && !pyramids.is_empty() {
        images = mosaics(pyramids, &where_, &mut state, all_levels)?;
    } else {
        for (g, pyramid) in pyramids {
            push_pyramid(&mut images, &mut state.roles, pyramid, Role::Views(g), all_levels);
        }
    }
    let lost_text = if lost.is_empty() { String::new() } else {
        format!("; {} of the partition files the XML lists are missing (e.g. {})", lost.len(), repr(&lost[0]))
    };
    if !absent.is_empty() && !images.is_empty() {
        warnings.push(("missing", format!("{where_}: {} views are neither stored nor listed as missing (e.g. {}): read as zeros{lost_text}",
                                          absent.len(), repr(&absent[0]))));
    }
    if images.is_empty() {
        return Err(corrupt(format!("{where_}: no view is stored in the HDF5 file{lost_text}")));
    }
    Ok(Opened { tree, images, state, format: if is_xml { "bdv-xml" } else { "bdv-hdf5" }, members })
}

/// Append a pyramid's levels to `images` (level 0 listed; all with `all_levels`); where
/// it starts.
fn push_pyramid(images: &mut Vec<Image>, roles: &mut Vec<Role>, pyramid: Vec<Image>, role: Role, all_levels: bool) -> usize {
    let start = images.len();
    let n = pyramid.len();
    for (k, mut im) in pyramid.into_iter().enumerate() {
        im.listed = all_levels || k == 0;
        im.pyramid = (start..start + n).collect();
        images.push(im);
        roles.push(role);
    }
    start
}

/// `_mosaic_refusal`: why the tile pyramids `members` cannot be one mosaic, or None.
fn mosaic_refusal(members: &[Pyramid], what: &str, state: &State) -> Result<Option<String>> {
    let mut placed = Vec::new();
    let mut sizes = Vec::new();
    for (g, _) in members {
        placed.push(state.placement(Role::Views(*g))?.position);
        sizes.push(state.views_metadata(*g)?.pixel_sizes);
    }
    if placed.iter().any(|p| get(p, 'x').is_none() || get(p, 'y').is_none()) {
        return Ok(Some(format!("{what}: a tile has no position on the acquisition grid (its views turn, shear or mirror, or \
                                disagree): read the tiles with tiles='separate'")));
    }
    let mut others: Vec<char> = placed.iter().flatten().map(|(a, _)| *a).filter(|a| *a != 'x' && *a != 'y').collect();
    others.sort();
    others.dedup();
    for axis in others {
        let Some(unit) = get(&placed[0], axis).map(|q| q.unit) else {
            // the first tile lacks the axis another has: Python's KeyError
            return Err(corrupt(format!("{what}: the first tile has no position along {axis}")));
        };
        let mut values: Vec<f64> = placed.iter().filter_map(|p| get(p, axis))
            .map(|q| round_to(to(q, unit).map_or(q.value, |c| c.value), 9)).collect();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        values.dedup();
        if values.len() > 1 || placed.iter().any(|p| get(p, axis).is_none()) {
            return Ok(Some(format!("{what}: the tiles lie apart along {axis} ({}); a mosaic places tiles in y and x only: \
                                    read them with tiles='separate'", floats(&values))));
        }
    }
    let unit = get(&placed[0], 'x').map_or("pixel", |q| q.unit);
    for axis in ['y', 'x'] {
        if sizes.iter().any(|s| get(s, axis).is_none()) {
            return Ok(Some(format!("{what}: a tile has no pixel size along {axis}")));
        }
        let mut values: Vec<f64> = sizes.iter().filter_map(|s| get(s, axis))
            .map(|q| round_to(to(q, unit).map_or(q.value, |c| c.value), 12)).collect();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        values.dedup();
        if values.len() != 1 {
            return Ok(Some(format!("{what}: the tiles' pixel sizes along {axis} differ ({})", floats(&values))));
        }
    }
    let mut counts: Vec<usize> = members.iter().map(|(_, p)| p.len()).collect();
    counts.sort();
    counts.dedup();
    if counts.len() != 1 {
        return Ok(Some(format!("{what}: the tiles store different numbers of levels [{}]",
                               counts.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(", "))));
    }
    Ok(None)
}

/// The index of an image without its tile (`_groups_of_tiles`' key).
fn tile_key(im: &Image) -> Vec<(&'static str, i64)> {
    im.index.iter().filter(|(k, _)| *k != "tile").cloned().collect()
}

type TileGroups = Vec<(Vec<(&'static str, i64)>, Vec<Pyramid>)>;

fn groups_of_tiles(pyramids: Vec<Pyramid>) -> TileGroups {
    let mut groups: TileGroups = Vec::new();
    for p in pyramids {
        let key = tile_key(&p.1[0]);
        match groups.iter_mut().find(|(k, _)| *k == key) {
            Some(g) => g.1.push(p),
            None => groups.push((key, vec![p])),
        }
    }
    groups
}

/// `_BdvFile._mosaic_levels`' test: whether every group of the tile pyramids `bases`
/// (images of `images`, each its pyramid's level 0) could be one mosaic.
pub fn mosaic_possible(images: &[Image], state: &State, bases: &[usize]) -> bool {
    let pyramids: Vec<Pyramid> = bases.iter().filter_map(|&k| match state.roles.get(k) {
        Some(Role::Views(g)) => Some((*g, images[k].pyramid.iter().map(|&j| images[j].clone()).collect())),
        _ => None,
    }).collect();
    if pyramids.len() != bases.len() {
        return false;
    }
    groups_of_tiles(pyramids).iter()
        .all(|(_, m)| m.len() <= 1 || matches!(mosaic_refusal(m, "", state), Ok(None)))
}

/// One level of a mosaic planned: the image, and its tiles as (tile pyramid, level,
/// corner y, corner x).
type Level = (Image, Vec<(usize, usize, i64, i64)>);

/// `_mosaics`: each angle / illumination's tile pyramids as one pyramid of canvases: every
/// level's tiles at their nominal positions, in pixels of that level from the canvas
/// corner, rounded to whole pixels; drawn in tile order. Returns the images: the mosaics'
/// levels, then the tiles' pyramids (unlisted).
fn mosaics(pyramids: Vec<Pyramid>, where_: &str, state: &mut State, all_levels: bool) -> Result<Vec<Image>> {
    let mut planned: Vec<Vec<Level>> = Vec::new();
    let mut tiles: Vec<Pyramid> = Vec::new();
    for (key, mut members) in groups_of_tiles(pyramids) {
        members.sort_by_key(|(_, p)| p[0].index.iter().find(|(k, _)| *k == "tile").map_or(0, |(_, v)| *v));
        let label = key.iter().filter(|(k, _)| *k != "series").map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(" ");
        let what = format!("{where_}: tiles='mosaic'{}", if label.is_empty() { String::new() } else { format!(" ({label})") });
        if let Some(r) = mosaic_refusal(&members, &what, state)? {
            return Err(unsupported(r));
        }
        let mut placed = Vec::new();
        let mut sizes = Vec::new();
        for (g, _) in &members {
            placed.push(state.placement(Role::Views(*g))?.position);
            sizes.push(state.views_metadata(*g)?.pixel_sizes);
        }
        // the refusal checked x and y of every position and size
        let unit = get(&placed[0], 'x').map_or("pixel", |q| q.unit);
        let conv = |q: Option<Quantity>| q.map_or(0.0, |q| to(q, unit).map_or(q.value, |c| c.value));
        let steps = [round_to(conv(get(&sizes[0], 'y')), 12), round_to(conv(get(&sizes[0], 'x')), 12)];
        let y0 = placed.iter().map(|p| conv(get(p, 'y'))).fold(f64::INFINITY, f64::min);
        let x0 = placed.iter().map(|p| conv(get(p, 'x'))).fold(f64::INFINITY, f64::min);
        let offsets: Vec<(f64, f64)> = placed.iter()
            .map(|p| ((conv(get(p, 'y')) - y0) / steps[0], (conv(get(p, 'x')) - x0) / steps[1])).collect();
        let mut corner = placed[0].clone();
        for (a, v) in [('y', y0), ('x', x0)] {
            let q = Quantity { value: v, unit };
            match corner.iter_mut().find(|(k, _)| *k == a) {
                Some(e) => e.1 = q,
                None => corner.push((a, q)),
            }
        }
        state.mosaic_corners.push(corner);
        let first_tile = tiles.len();
        let mut levels = Vec::new();
        for level in 0..members[0].1.len() {
            let mut canvas = Vec::new();
            for (t, ((_, p), (dy, dx))) in members.iter().zip(&offsets).enumerate() {
                let (base, image) = (&p[0], &p[level]);
                let fy = base.shape[3] as f64 / image.shape[3] as f64;     // this level's downsampling
                let fx = base.shape[4] as f64 / image.shape[4] as f64;
                canvas.push((first_tile + t, level, (dy / fy).round_ties_even() as i64, (dx / fx).round_ties_even() as i64));
            }
            let first = &members[0].1[level];
            let y_min = canvas.iter().map(|c| c.2).min().unwrap_or(0);
            let x_min = canvas.iter().map(|c| c.3).min().unwrap_or(0);
            let ys = members.iter().zip(&canvas).map(|((_, p), c)| c.2 + p[level].shape[3] as i64).max().unwrap_or(0);
            let xs = members.iter().zip(&canvas).map(|((_, p), c)| c.3 + p[level].shape[4] as i64).max().unwrap_or(0);
            let mut shape = first.shape.clone();
            shape[3] = (ys - y_min) as u64;
            shape[4] = (xs - x_min) as u64;
            let im = Image { name: format!("{where_} {label}").trim().to_string(), own_name: None, label: None,
                             index: tile_key(first), shape, axes: first.axes.clone(), dtype: first.dtype.clone(),
                             read_unit: None, source: Source::Mosaic(Vec::new()), metadata: None, pyramid: Vec::new(),
                             listed: true, notes: Vec::new(), edge: None };
            levels.push((im, canvas));
        }
        tiles.extend(members);
        planned.push(levels);
    }
    let mut images = Vec::new();
    let mut roles = Vec::new();
    // the tile pyramids follow the mosaics' levels
    let mut tile_start = Vec::new();
    let mut at: usize = planned.iter().map(Vec::len).sum();
    for (_, p) in &tiles {
        tile_start.push(at);
        at += p.len();
    }
    for (n, levels) in planned.into_iter().enumerate() {
        let pyramid = levels.into_iter().map(|(mut im, canvas)| {
            im.source = Source::Mosaic(canvas.into_iter().map(|(t, level, y, x)| (tile_start[t] + level, y, x)).collect());
            im
        }).collect();
        push_pyramid(&mut images, &mut roles, pyramid, Role::Mosaic(n), all_levels);
    }
    for (g, pyramid) in tiles {
        let start = push_pyramid(&mut images, &mut roles, pyramid, Role::Views(g), true);
        for im in &mut images[start..] {
            im.listed = false;
        }
    }
    state.roles = roles;
    Ok(images)
}

/// `naming_xmls`: the BigDataViewer XMLs in the HDF5 file's folder that name it.
fn naming_xmls(path: &Path) -> Vec<String> {
    let Ok(abs) = std::path::absolute(path) else { return Vec::new() };
    let folder = abs.parent().map(Path::to_path_buf).unwrap_or_default();
    let Ok(rd) = std::fs::read_dir(&folder) else { return Vec::new() };
    let mut names: Vec<String> = rd.flatten().filter(|e| e.path().is_file()).map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| {
            let l = n.to_lowercase();
            l.ends_with(".xml") && !l.ends_with(SETTINGS)
        }).collect();
    names.sort();
    names.into_iter().take(MAX_NAMING_XMLS).filter(|n| crate::bdv::listing(&folder.join(n), path)).collect()
}
