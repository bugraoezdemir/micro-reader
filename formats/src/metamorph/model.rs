//! A MetaMorph `.nd` set as micro-reader's images, made in Rust (Workplan MR56; the
//! Python backend `metamorph` is the reference and its docstring the rules): one image
//! per stage position, ragged when its wavelengths have different z (`ragged_field`,
//! placed by the members' own focus positions), and each image's metadata -- the `.nd`
//! file wins, the members fill its gaps, a disagreement warns: x / y pixel sizes from
//! the first member's own metadata, the stage coordinates and the illumination names
//! from its MetaSeries `PlaneInfo`, the z step from `ZStepSize` (else the members' focus
//! step), the time step from the first and last timepoint's `acquisition-time-local`.
//! The members are opened by the set's `PlaneSet` (`At::Stack`), which also plans the
//! reads.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::{open as open_set, Set};
use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::plates::{ragged_field, z_parts, FieldImage, FocusMap, Member};
use crate::text::{float_repr, quoted, repr};
use crate::tiff::fileset::PlaneSet;
use crate::tiff::meta;
use crate::tiff::structure::{self, Reader};
use crate::units::quantity_of;
use crate::value::{py_float, MV};

/// Members open at once (`_fileset.OPEN_MEMBERS`).
pub const OPEN_MEMBERS: usize = 32;
/// Relative tolerance when the `.nd` file and a member give one value.
const TOLERANCE: f64 = 1e-3;

/// What MetaMorph reads of a member file's tags (`_RustTags`): its first page's STK and
/// MetaSeries metadata; the focus position of each plane, worked out once.
struct Tags {
    stk: Option<MV>,
    metaseries: Option<MV>,
    focus: OnceLock<Option<Vec<Option<f64>>>>,
}

impl Tags {
    fn read(path: &Path) -> Result<Tags> {
        let s = structure::open(path)?;
        let f = std::fs::File::open(path).map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", quoted(path))))?;
        let len = f.metadata().map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", quoted(path))))?.len();
        let r = Reader::new(&f, len, s.header);
        let first = s.ifds.first();
        let stk = first.and_then(|i| meta::stk_metadata(&r, i, &meta::ascii_tag(&r, i, 270).unwrap_or_default()));
        let metaseries = first.and_then(|i| meta::metaseries_metadata(&r, i));
        Ok(Tags { stk, metaseries, focus: OnceLock::new() })
    }

    /// `metaseries_plane_info`: the first page's MetaSeries `PlaneInfo` value `key`
    /// (None for STK members, as `tif.is_stk` skips them).
    fn plane_info(&self, key: &str) -> Option<&MV> {
        if self.stk.is_some() {
            return None;
        }
        match self.metaseries.as_ref()?.get("PlaneInfo")? {
            d @ MV::Dict(_) => d.get(key),
            _ => None,
        }
    }

    /// `_NDFile._focus_of`: each plane's focus position (STK `AbsoluteZ` when all valid,
    /// MetaSeries `z-position` per page), or None.
    fn focus(&self, path: &Path) -> Result<Option<Vec<Option<f64>>>> {
        if let Some(found) = self.focus.get() {
            return Ok(found.clone());
        }
        let found = if let Some(stk) = &self.stk {
            let (absolute, valid) = (stk.get("AbsoluteZ"), stk.get("AbsoluteZValid"));
            match (absolute, valid) {
                (Some(a), Some(v)) if !matches!(a, MV::None) && !matches!(v, MV::None) && all_true(v) => {
                    Some(flat(a).iter().map(py_number).collect())
                }
                _ => None,
            }
        } else if self.metaseries.is_some() {
            let s = structure::open(path)?;
            let f = std::fs::File::open(path).map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", quoted(path))))?;
            let len = f.metadata().map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", quoted(path))))?.len();
            let r = Reader::new(&f, len, s.header);
            Some(s.ifds.iter().map(|ifd| {
                let md = meta::ascii_tag(&r, ifd, 270).and_then(|d| meta::metaseries_description(&d))?;
                match md.get("PlaneInfo")? {
                    d @ MV::Dict(_) => py_number(d.get("z-position")?),
                    _ => None,
                }
            }).collect())
        } else {
            None
        };
        let _ = self.focus.set(found.clone());
        Ok(found)
    }
}

/// The values of an array (C order), or the value itself (`np.atleast_1d`).
fn flat(v: &MV) -> Vec<MV> {
    match v {
        MV::Array(_, _, x) | MV::List(x) | MV::Tuple(x) => x.clone(),
        other => vec![other.clone()],
    }
}

/// `np.all(np.asarray(v))`.
fn all_true(v: &MV) -> bool {
    flat(v).iter().all(|x| match x {
        MV::Bool(b) => *b,
        MV::Int(n) => *n != 0,
        MV::UInt(n) => *n != 0,
        MV::Float(f) => *f != 0.0,
        MV::Str(s) => !s.is_empty(),
        MV::None => false,
        _ => true,
    })
}

/// Python's `float(v)`, None where it raises.
fn py_number(v: &MV) -> Option<f64> {
    match v {
        MV::Float(f) => Some(*f),
        MV::Int(n) => Some(*n as f64),
        MV::UInt(n) => Some(*n as f64),
        MV::Bool(b) => Some(*b as u8 as f64),
        MV::Str(s) => py_float(s),
        _ => None,
    }
}

/// `_name`: None for None or "", else Python's `str`.
fn py_name(v: Option<&MV>) -> Option<String> {
    match v? {
        MV::None => None,
        MV::Str(s) if s.is_empty() => None,
        MV::Str(s) => Some(s.clone()),
        MV::Int(n) => Some(n.to_string()),
        MV::UInt(n) => Some(n.to_string()),
        MV::Float(f) => Some(float_repr(*f)),
        MV::Bool(b) => Some(if *b { "True" } else { "False" }.to_string()),
        _ => None,
    }
}

/// Microseconds since 0001-01-01 of a date-time (y, m, d, H, M, S, us).
fn micros(d: &[i64; 7]) -> i128 {
    let (y, m, day) = (d[0], d[1], d[2]);
    let (y, m) = if m <= 2 { (y - 1, m + 12) } else { (y, m) };
    // days from the civil calendar (proleptic Gregorian), any fixed origin
    let days = 365 * y + y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400) + (153 * (m - 3) + 2) / 5 + day;
    (((days * 24 + d[3]) * 60 + d[4]) * 60 + d[5]) as i128 * 1_000_000 + d[6] as i128
}

/// A plane's (t, c, z) in its image.
pub type Tcz = (usize, usize, usize);
/// (member, plane in it, planes it holds).
pub type StackPlane = (PathBuf, usize, usize);
/// (z, plane in the member) of one member's planes.
type ZPlanes = Vec<(usize, usize)>;

/// One image of the set: a stage position's whole, or one of its parts.
#[derive(Debug, Clone)]
pub struct NdImage {
    pub name: String,
    /// the stage position (index `series`)
    pub series: usize,
    pub part: Option<usize>,
    /// (t, c, z) -> (member, plane in it, planes it holds)
    pub planes: Vec<(Tcz, StackPlane)>,
    pub shape: (usize, usize, usize),
    /// the wavelengths (0-based) it holds
    pub channels: Vec<usize>,
    /// its z step from the members' focus positions (None: unknown or one plane)
    pub dz: Option<f64>,
    pub readable: bool,
    /// `_naming`: the `.nd` file's name for one stage position (wholes only)
    pub own_name: Option<String>,
    /// the Stage label for several (wholes only)
    pub label: Option<String>,
    /// the number of its whole, for a part
    pub whole: Option<usize>,
    /// the numbers of its parts, for a ragged whole
    pub parts: Vec<usize>,
}

/// One image's metadata, as `_NDImage._read_metadata` makes it.
#[derive(Debug, Clone, Default)]
pub struct NdMetadata {
    pub pixel_sizes: Vec<(char, Quantity)>,
    pub stage_position: Vec<(char, Quantity)>,
    pub channels: Vec<Option<String>>,
    /// (kind, text): "composite", "user" (a member's own metadata)
    pub warnings: Vec<(&'static str, String)>,
}

/// A set opened: its images and what reads them.
pub struct NdFiles {
    pub path: PathBuf,
    pub set: Set,
    /// wholes, each followed by its parts
    pub images: Vec<NdImage>,
    pub dtype: String,
    pub unit: Option<(u64, u64)>,
    pub shape_yx: (u64, u64),
    /// the members: opened, checked and planned here
    pub plane_set: Arc<PlaneSet>,
    /// the `_thumb` previews (associated images)
    pub side_files: Vec<PathBuf>,
    tags: Mutex<HashMap<PathBuf, Arc<Tags>>>,
    names: Mutex<Option<Vec<Option<String>>>>,
    z_told: AtomicBool,
    /// members whose own metadata warnings were said
    told_members: Mutex<std::collections::HashSet<PathBuf>>,
}

impl NdFiles {
    /// The set of the `.nd` file at `path`; `turbo`: the codecs link libjpeg-turbo.
    pub fn open(path: &Path, turbo: bool) -> Result<NdFiles> {
        let set = open_set(path)?;
        let warned = set.warnings.clone();
        let plane_set = Arc::new(PlaneSet::new(true, OPEN_MEMBERS, HashMap::new(), turbo));
        let mut out = NdFiles {
            path: path.to_path_buf(), images: Vec::new(), dtype: String::new(), unit: None, shape_yx: (0, 0), plane_set,
            side_files: Vec::new(), tags: Mutex::new(HashMap::new()), names: Mutex::new(None), z_told: AtomicBool::new(false),
            told_members: Mutex::new(Default::default()), set,
        };
        out.build().map_err(|e| e.before(&warned))?;
        Ok(out)
    }

    fn build(&mut self) -> Result<()> {
        let lay = self.set.layout.clone();
        let wanted: Vec<(i64, i64, i64)> = self.set.wanted.iter().map(|&(t, w, z)| (t as i64, w as i64, z as i64)).collect();
        let parts = z_parts(&wanted);
        let first = self.set.kept.first().and_then(|(_, f)| f.first()).map(|(_, m)| m.path.clone())
            .ok_or_else(|| Error::new(ErrorKind::Malformed, format!("{}: no member file", quoted(&self.path))))?;
        let (dtype, unit, yx, _) = self.plane_set.stack_info(&first)?;
        (self.dtype, self.unit, self.shape_yx) = (dtype, unit, yx);
        let times: Vec<i64> = (0..lay.times as i64).collect();
        let kept = self.set.kept.clone();
        for (s, field) in &kept {
            let name = self.image_name(*s);
            let files: Vec<((i64, i64, i64), Member)> = field.iter()
                .map(|&((t, w, z), ref m)| ((t as i64, w as i64, z as i64), m.clone())).collect();
            let z_at: FocusMap<i64> = if parts.len() > 1 { self.focus_of(field)? } else { Vec::new() };
            let (whole, part_images) = ragged_field(&files, &z_at, &times, &parts);
            let w = self.images.len();
            let mut img = self.image(&whole, &name, *s, None);
            img.own_name = (!lay.stage_on).then(|| lay.base.clone());
            img.label = if lay.stage_on { lay.stages[*s].clone() } else { None };
            img.parts = (0..part_images.len()).map(|k| w + 1 + k).collect();
            self.images.push(img);
            for p in &part_images {
                let mut part = self.image(p, &name, *s, Some(w));
                part.part = p.part;
                self.images.push(part);
            }
        }
        let prefix = format!("{}_", lay.base.to_lowercase());
        self.side_files = self.set.entries.iter().filter(|e| {
            let l = e.to_lowercase();
            l.starts_with(&prefix) && l.contains(super::THUMB) && [".tif", ".stk", ".tiff"].iter().any(|x| l.ends_with(x))
        }).map(|e| self.set.folder.join(e)).collect();
        Ok(())
    }

    fn image(&self, f: &FieldImage<i64>, name: &str, s: usize, whole: Option<usize>) -> NdImage {
        let lay = &self.set.layout;
        let channels: Vec<usize> = f.channels.iter().map(|c| *c as usize).collect();
        let planes = f.planes.iter().map(|(k, m)| (k, m)).map(|(&(t, c, z), m)| {
            ((t, c, z), (m.path.clone(), m.page.unwrap_or(0) as usize, lay.depth(channels[c])))
        }).collect();
        let name = match f.part {
            Some(k) => format!("{name} part {k}"),
            None => name.to_string(),
        };
        NdImage { name, series: s, part: f.part, planes, shape: f.shape, channels, dz: f.dz, readable: f.readable,
                  own_name: None, label: None, whole, parts: Vec::new() }
    }

    /// `_image_name`.
    fn image_name(&self, s: usize) -> String {
        let lay = &self.set.layout;
        if !lay.stage_on {
            return lay.base.clone();
        }
        match &lay.stages[s] {
            Some(label) => format!("{} {label}", lay.base),
            None => format!("{} stage {}", lay.base, s + 1),
        }
    }

    fn tags(&self, path: &Path) -> Result<Arc<Tags>> {
        if let Some(t) = self.tags.lock().unwrap().get(path) {
            return Ok(t.clone());
        }
        let t = Arc::new(Tags::read(path)?);
        self.tags.lock().unwrap().insert(path.to_path_buf(), t.clone());
        Ok(t)
    }

    /// `_focus`: (0, c, z) -> the member's focus position of that plane, at the first
    /// timepoint (ragged sets only).
    fn focus_of(&self, field: &[((usize, usize, usize), Member)]) -> Result<FocusMap<i64>> {
        let mut files: Vec<((usize, PathBuf), ZPlanes)> = Vec::new();
        for (&(t, c, z), m) in field.iter().map(|(k, m)| (k, m)) {
            if t != 0 {
                continue;
            }
            let key = (c, m.path.clone());
            let k = m.page.unwrap_or(0) as usize;
            match files.iter_mut().find(|(f, _)| *f == key) {
                Some(e) => e.1.push((z, k)),
                None => files.push((key, vec![(z, k)])),
            }
        }
        let mut out: FocusMap<i64> = Vec::new();
        for ((c, path), planes) in files {
            let zs = self.tags(&path)?.focus(&path)?;
            for (z, k) in planes {
                let v = zs.as_ref().and_then(|zs| zs.get(k).copied().flatten());
                let key = (0i64, c as i64, z as i64);
                match out.iter_mut().find(|(kk, _)| *kk == key) {
                    Some(e) => e.1 = v,
                    None => out.push((key, v)),
                }
            }
        }
        Ok(out)
    }

    /// `_NDImage._read_metadata` of image `k`.
    pub fn metadata(&self, k: usize) -> Result<NdMetadata> {
        let img = self.images.get(k).ok_or_else(|| Error::new(ErrorKind::Malformed, format!("no image {k}")))?;
        let mut out = NdMetadata::default();
        let first = img.planes.iter().min_by_key(|(key, _)| *key).map(|(_, m)| m.0.clone());
        if let Some(first) = &first {
            let found = self.plane_set.with_model(first, |m| m.metadata(0, true))?;
            if let Some(found) = found {
                out.pixel_sizes = found.pixel_sizes.iter().filter(|(a, _)| *a == 'x' || *a == 'y').copied().collect();
                if self.told_members.lock().unwrap().insert(first.clone()) {
                    out.warnings.extend(found.warnings.into_iter().map(|w| ("user", w)));
                }
            }
            let tags = self.tags(first)?;
            let stage: Vec<(char, Option<Quantity>)> = ['x', 'y'].iter().map(|a| {
                let v = tags.plane_info(&format!("stage-position-{a}")).and_then(py_number);
                (*a, v.and_then(|v| quantity_of(v, Some("micrometer"), false, None)))
            }).collect();
            if stage.iter().all(|(_, q)| q.is_some()) {
                out.stage_position = stage.into_iter().map(|(a, q)| (a, q.unwrap())).collect();
            }
        }
        if img.shape.2 > 1 {
            if let Some(q) = self.z_size(img.dz, &img.name, &mut out.warnings) {
                out.pixel_sizes.push(('z', q));
            }
        }
        if img.shape.0 > 1 {
            if let Some(q) = self.time_step(img)? {
                out.pixel_sizes.push(('t', q));
            }
        }
        let names = self.channel_names(&mut out.warnings)?;
        out.channels = img.channels.iter().map(|c| names.get(*c).cloned().flatten()).collect();
        Ok(out)
    }

    /// `_z_size`: `ZStepSize` (the `.nd` file wins), else the members' focus step; a
    /// disagreement warns once.
    fn z_size(&self, dz: Option<f64>, name: &str, warnings: &mut Vec<(&'static str, String)>) -> Option<Quantity> {
        let dz = dz.filter(|d| *d != 0.0);
        match self.set.layout.z_step {
            Some(step) => {
                if let Some(d) = dz {
                    if (d - step).abs() > TOLERANCE * step && !self.z_told.swap(true, Ordering::Relaxed) {
                        warnings.push(("composite", format!(
                            "{}: ZStepSize is {} um, the member files' focus positions step by {} ({}): using ZStepSize",
                            quoted(&self.path), float_repr(step), float_repr(d), repr(name))));
                    }
                }
                quantity_of(step, Some("micrometer"), true, None)
            }
            None => dz.and_then(|d| quantity_of(d, Some("micrometer"), true, None)),
        }
    }

    /// `_time_step`: the mean time between timepoints from the first and last timepoint's
    /// first plane's `acquisition-time-local`.
    fn time_step(&self, img: &NdImage) -> Result<Option<Quantity>> {
        let Some(first) = img.planes.iter().map(|(k, _)| *k).min() else { return Ok(None) };
        let last = img.planes.iter().map(|(k, _)| *k).filter(|k| (k.1, k.2) == (first.1, first.2)).max();
        let Some(last) = last.filter(|l| l.0 != first.0) else { return Ok(None) };
        let path = |key| img.planes.iter().find(|(k, _)| *k == key).map(|(_, m)| m.0.clone()).unwrap();
        let (a, b) = (path(first), path(last));
        let mut stamps = Vec::new();
        for p in [&a, &b] {
            stamps.push(match self.tags(p)?.plane_info("acquisition-time-local") {
                Some(MV::DateTime(d)) => Some(*d),
                _ => None,
            });
        }
        if a == b {
            return Ok(None);
        }
        let (Some(s0), Some(s1)) = (stamps[0], stamps[1]) else { return Ok(None) };
        let seconds = (micros(&s1) - micros(&s0)) as f64 / 1e6 / (last.0 - first.0) as f64;
        Ok(quantity_of(seconds, Some("second"), true, None))
    }

    /// `_channel_names`: each wavelength's name, `WaveName` (the `.nd` file wins), else
    /// the illumination setting its member files record; worked out once.
    fn channel_names(&self, warnings: &mut Vec<(&'static str, String)>) -> Result<Vec<Option<String>>> {
        if let Some(n) = self.names.lock().unwrap().as_ref() {
            return Ok(n.clone());
        }
        let lay = &self.set.layout;
        let mut names: Vec<Option<String>> = lay.waves.iter().map(|w| w.0.clone()).collect();
        let mut firsts: Vec<(usize, PathBuf)> = Vec::new();
        'all: for img in self.images.iter().filter(|i| i.whole.is_none()) {
            let parts: Vec<&NdImage> = if img.parts.is_empty() { vec![img] } else { img.parts.iter().map(|k| &self.images[*k]).collect() };
            for part in parts {
                for ((_, c, _), m) in &part.planes {
                    let w = part.channels[*c];
                    if !firsts.iter().any(|(x, _)| *x == w) {
                        firsts.push((w, m.0.clone()));
                    }
                    if firsts.len() == names.len() {
                        break 'all;
                    }
                }
            }
        }
        firsts.sort();
        let mut told = Vec::new();
        for (w, path) in &firsts {
            let tags = self.tags(path)?;
            let Some(setting) = py_name(tags.plane_info("_IllumSetting_")) else { continue };
            match &names[*w] {
                None => names[*w] = Some(setting),
                Some(n) if *n != setting => {
                    let base = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    told.push(format!("wavelength {}: {} in the .nd file, {} in {}", w + 1, repr(n), repr(&setting), repr(&base)));
                }
                _ => {}
            }
        }
        if !told.is_empty() {
            warnings.push(("composite", format!("{}: channel names differ ({}): using the .nd file's", quoted(&self.path), told.join("; "))));
        }
        *self.names.lock().unwrap() = Some(names.clone());
        Ok(names)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn date_times() {
        let a = [2021, 12, 31, 23, 59, 59, 500_000];
        let b = [2022, 1, 1, 0, 0, 1, 0];
        assert_eq!(micros(&b) - micros(&a), 1_500_000);
        let c = [2024, 2, 28, 12, 0, 0, 0];
        let d = [2024, 3, 1, 12, 0, 0, 0];
        assert_eq!(micros(&d) - micros(&c), 2 * 86_400_000_000);
    }
}
