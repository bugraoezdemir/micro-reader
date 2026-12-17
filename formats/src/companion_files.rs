//! An OME companion's images, metadata and member views (Workplan MR56 stage 4), ported
//! from micro-reader's `backends/companion.py` with its rules and messages: which images
//! have files (`keep_fields`, one missing-files warning), the plate index, the images'
//! order, shape and sample type (each image's first plane, from the members opened in
//! Rust: `tiff::fileset::PlaneSet`), the metadata (the OME rules of `tiff::metadata`,
//! then the PositionZ z step, the DeltaT time step and the members' own sizes, each with
//! its warning), and a member file opened alone with its companion's metadata (CO-2):
//! following its `BinaryOnly` stub, the checks of its pages, the block of its image its
//! planes form.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::companion::{Core, Plate};
use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::plates::{layout, row_label, Files};
use crate::text::repr;
use crate::tiff::fileset::{MemberCheck, PlaneSet};
use crate::tiff::metadata::{channels, fmt_g, ome_image, ome_plane_position, ImageMeta};
use crate::units::quantity_of;

/// A plane of an image: (t, c, z), its member and IFD.
pub type PlaneOf = ((i64, i64, i64), PathBuf, usize);
/// Sizes a member's own metadata gives, and the member.
type MemberSizes = (Vec<(char, Quantity)>, Option<PathBuf>);

/// How evenly the planes' PositionZ must step to give a z step.
pub const Z_STEP_TOLERANCE: f64 = 0.01;

fn corrupt(m: String) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

/// Where Viventis keeps the stage positions of an acquisition, next to its position folders.
pub const VIVENTIS_STAGE: &str = "Settings/STAGE_PositionSettings.json";

/// `companion._viventis_stage`: the stage position Viventis records for the image named
/// `image_name` of the companion at `path`, as recorded (micrometres; which point of the
/// field it is, is not stated). Viventis names the image `<Name>_Settings <k>`
/// (`Position 1_Settings 1`) in the companion's OME-XML, and the acquisition's
/// `Settings/STAGE_PositionSettings.json` lists `{"Name", "PositionX", "PositionY",
/// "PositionZ"}` per position (micro-reader issue #40, point 9). The name comes from the
/// OME-XML, not from the folder, so a renamed folder keeps its position; the folder only
/// locates the Settings file (its parent's, else its own). Empty without such a name, the
/// file or an entry of that name.
pub fn viventis_stage(path: &Path, image_name: Option<&str>) -> Vec<(char, Quantity)> {
    let Some(name) = image_name.and_then(|n| n.split_once("_Settings")).map(|(head, _)| head.trim().to_string())
        .filter(|n| !n.is_empty()) else { return Vec::new() };
    let Some(folder) = path.parent() else { return Vec::new() };
    let Some(text) = folder.parent().into_iter().chain([folder])
        .find_map(|f| std::fs::read_to_string(f.join(VIVENTIS_STAGE)).ok()) else { return Vec::new() };
    let Ok(serde_json::Value::Array(entries)) = serde_json::from_str::<serde_json::Value>(&text) else { return Vec::new() };
    let Some(entry) = entries.iter().find(|e| e.get("Name").and_then(|n| n.as_str()).map(str::trim) == Some(name.as_str()))
        else { return Vec::new() };
    [('x', "PositionX"), ('y', "PositionY"), ('z', "PositionZ")].into_iter()
        .filter_map(|(axis, key)| entry.get(key)?.as_f64().and_then(|v| quantity_of(v, Some("micrometer"), false, None)).map(|q| (axis, q)))
        .collect()
}

fn unsupported(m: String) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

/// One image a companion (or a member opened alone) gives.
#[derive(Debug, Clone)]
pub struct CImage {
    pub series: usize,
    /// (t, c, z) -> (member, IFD), in the order the planes are wanted
    pub planes: Vec<((i64, i64, i64), PathBuf, usize)>,
    /// t, c, z, y, x
    pub shape: [u64; 5],
    pub dtype: String,
    pub unit: Option<(u64, u64)>,
    pub samples: usize,
    pub name: String,
    pub own_name: Option<String>,
    pub index: Vec<(&'static str, i64)>,
    /// a member's block: where it starts in its companion image (t, c, z)
    pub start: (i64, i64, i64),
    /// axes of size 1 the metadata says nothing about (a member's block): left out
    pub drop: String,
}

#[derive(Debug, Clone)]
pub struct CPlate {
    pub name: String,
    pub row_names: Vec<String>,
    pub column_names: Vec<String>,
    pub wells: Vec<(u64, u64, String)>,
    pub acquisitions: Vec<(usize, String)>,
}

#[derive(Debug, Clone, Default)]
pub struct CFile {
    pub images: Vec<CImage>,
    pub plates: Vec<CPlate>,
    /// (kind, text): "missing", "layout", "companion"
    pub warnings: Vec<(&'static str, String)>,
}

/// A companion parsed, its members opened in Rust, its metadata worked out once.
pub struct Companion {
    pub core: Arc<Core>,
    pub set: Arc<PlaneSet>,
    summary: Option<Arc<crate::tiff::omexml::OmeSummary>>,
    meta: Mutex<HashMap<usize, ImageMeta>>,
    sizes: Mutex<HashMap<(PathBuf, String), MemberSizes>>,
    turbo: bool,
}

/// `Core.check_member`'s expectations per member, for the plane set.
pub fn checks(core: &Core) -> HashMap<PathBuf, MemberCheck> {
    let companion = core.path.to_string_lossy().into_owned();
    core.members.iter().enumerate().map(|(k, path)| {
        let pages = core.member_pages[k].iter().map(|&(s, _plane, ifd)| {
            let se = &core.series[s];
            (ifd as usize, se.sizes[3] as u64, se.sizes[4] as u64, se.dtype.map(str::to_string), se.samples as usize)
        }).collect();
        (path.clone(), MemberCheck { listed: core.member_uuid[k].clone(), companion_uuid: core.uuid.clone(),
                                     companion: companion.clone(), pages })
    }).collect()
}

/// Parsed companions, by path, modification time, size and `own_planes`: the most recent
/// `PARSED` kept (a companion is parsed once while it does not change, as the Python
/// route's `load` caches it; members opened alone each ask for theirs).
pub const PARSED: usize = 8;
type ParseKey = (PathBuf, Option<std::time::SystemTime>, u64, bool);
static CORES: Mutex<Vec<(ParseKey, Arc<Core>)>> = Mutex::new(Vec::new());
static PARSES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many companions were parsed (not taken from the cache) in this process.
pub fn parses() -> usize {
    PARSES.load(std::sync::atomic::Ordering::Relaxed)
}

/// The companion at `path`, parsed once while it does not change.
pub fn parsed(path: &Path, own_planes: bool) -> Result<Arc<Core>> {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let meta = std::fs::metadata(&abs).map_err(|e| corrupt(format!("{}: {e}", repr(&path.to_string_lossy()))))?;
    let key: ParseKey = (abs, meta.modified().ok(), meta.len(), own_planes);
    {
        let mut cores = CORES.lock().unwrap();
        if let Some(i) = cores.iter().position(|(k, _)| *k == key) {
            let e = cores.remove(i);
            let core = e.1.clone();
            cores.push(e);
            return Ok(core);
        }
    }
    let core = Arc::new(crate::companion::open(path, own_planes)?);
    PARSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut cores = CORES.lock().unwrap();
    cores.push((key, core.clone()));
    while cores.len() > PARSED {
        cores.remove(0);
    }
    Ok(core)
}

/// `_parts.only_file`: the one file of `folder` ending in `suffix` (lower case).
fn only_file(folder: &Path, suffix: &str) -> Option<PathBuf> {
    let names: Vec<String> = std::fs::read_dir(folder).ok()?.filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.to_lowercase().ends_with(suffix)).collect();
    (names.len() == 1).then(|| folder.join(&names[0]))
}

fn attr<'a>(a: &'a [(&'static str, String)], name: &str) -> Option<&'a str> {
    a.iter().find(|(k, _)| *k == name).map(|(_, v)| v.as_str())
}

impl Companion {
    /// `checks`: whether members are checked against the companion (a companion's own
    /// file; not a member opened alone).
    pub fn new(core: Arc<Core>, limit: usize, check: bool, turbo: bool) -> Self {
        let checks = if check { checks(&core) } else { HashMap::new() };
        // one summary per parse, shared (`Core.summary`)
        let summary = core.summary.get_or_init(|| crate::tiff::omexml::summary(&core.xml).ok().map(Arc::new)).clone();
        Companion { set: Arc::new(PlaneSet::new(true, limit, checks, turbo)), core, summary, meta: Mutex::new(HashMap::new()),
                    sizes: Mutex::new(HashMap::new()), turbo }
    }

    fn core_text(&self) -> String {
        repr(&self.core.path.to_string_lossy())
    }

    /// `_CompanionFile`: the images of the companion (`path_text`: the file opened, as
    /// given); `plates`: as plates (`plan`: the plates when they come from elsewhere).
    pub fn file(&self, path_text: &str, plates: bool, plan: Option<&[Plate]>) -> Result<CFile> {
        let core = &self.core;
        let at = repr(path_text);
        let mut out = CFile::default();
        if let Some((written, used)) = core.moved.first() {
            out.warnings.push(("companion", format!(
                "{at}: {} member paths are absolute and do not exist; read from the companion's folder instead (e.g. {} -> {})",
                core.moved.len(), repr(written), repr(&used.to_string_lossy()))));
        }
        // keep_fields per series, one tally
        let mut files = Files::default();
        let mut held: Vec<(usize, Vec<PlaneOf>)> = Vec::new();
        let (mut partial, mut empty, mut fields) = (0u64, 0u64, 0u64);
        let mut missing: std::collections::HashSet<String> = Default::default();
        let mut example: Option<String> = None;
        for (number, s) in core.series.iter().enumerate() {
            fields += 1;
            let listed: HashMap<(i64, i64, i64), (usize, i64)> = s.planes.iter().map(|&(k, v)| (k, v)).collect();
            let mut kept = Vec::new();
            for i in 0..s.n_planes() {
                let plane = s.place(i);
                match listed.get(&plane) {
                    Some(&(m, ifd)) if files.is_file(&core.members[m]) => kept.push((plane, core.members[m].clone(), ifd as usize)),
                    other => {
                        let (id, ex) = match other {
                            Some(&(m, _)) => {
                                let p = &core.members[m];
                                (p.to_string_lossy().into_owned(),
                                 p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default())
                            }
                            None => (format!("\u{0}{number}\u{0}{plane:?}"), format!("{number}: no file listed")),
                        };
                        missing.insert(id);
                        example.get_or_insert(ex);
                    }
                }
            }
            if kept.is_empty() {
                empty += 1;
                continue;
            }
            partial += u64::from((kept.len() as i64) < s.n_planes());
            held.push((number, kept));
        }
        if !missing.is_empty() {
            let mut told = Vec::new();
            if partial > 0 {
                told.push(format!("{partial} fields miss some planes, which read as zeros"));
            }
            if empty > 0 {
                told.push(format!("{empty} fields have no files and are left out"));
            }
            out.warnings.push(("missing", format!("{at}: {} image files are missing (e.g. {}): {} (of {fields} fields)",
                                                  missing.len(), repr(example.as_deref().unwrap_or("")), told.join("; "))));
        }
        if held.is_empty() {
            let abs = std::path::absolute(path_text).unwrap_or_else(|_| PathBuf::from(path_text));
            let above = abs.parent().and_then(Path::parent).and_then(|g| only_file(g, ".companion.ome"));
            return Err(corrupt(format!("{at}: none of its images has any of its files{}",
                                       above.map(|a| format!("; {} above it may be the set's companion", repr(&a.to_string_lossy())))
                                           .unwrap_or_default())));
        }
        // the plate index
        let mut index: HashMap<usize, Vec<(&'static str, i64)>> = HashMap::new();
        if plates {
            let list: Vec<Plate> = match plan {
                Some(p) => p.to_vec(),
                None => core.plates.clone().map_err(corrupt)?,
            };
            let numbers: std::collections::HashSet<usize> = held.iter().map(|(n, _)| *n).collect();
            for plate in &list {
                let mine: Vec<(usize, (i64, i64, i64, i64))> = plate.places.iter().filter(|(n, _)| numbers.contains(n)).copied().collect();
                if mine.is_empty() {
                    continue;
                }
                let mut wells: Vec<(i64, i64)> = mine.iter().map(|(_, a)| (a.0, a.1)).collect();
                wells.sort_unstable();
                wells.dedup();
                let mut runs: Vec<i64> = mine.iter().map(|(_, a)| a.2).collect();
                runs.sort_unstable();
                runs.dedup();
                let p = out.plates.len() as i64;
                for &(n, (r, c, a, f)) in &mine {
                    index.insert(n, vec![("plate", p), ("acquisition", runs.iter().position(|x| *x == a).unwrap() as i64),
                                         ("well", wells.iter().position(|x| *x == (r, c)).unwrap() as i64), ("field", f)]);
                }
                let shown = if plate.name.is_empty() { p.to_string() } else { plate.name.clone() };
                let plate_wells: Vec<(u64, u64)> = plate.wells.iter().map(|&(r, c)| (r as u64, c as u64)).collect();
                let ((rows, columns), warn) = layout(plate.rows as u64, plate.columns as u64, &plate_wells,
                                                     &format!("{} plate {shown}", core.path.to_string_lossy()));
                if let Some(w) = warn {
                    out.warnings.push(("layout", w));
                }
                out.plates.push(CPlate {
                    name: plate.name.clone(),
                    row_names: (0..rows).map(row_label).collect(),
                    column_names: (0..columns).map(|c| (c + 1).to_string()).collect(),
                    wells: wells.iter().map(|&(r, c)| (r as u64, c as u64, format!("{}{}", row_label(r as u64), c + 1))).collect(),
                    acquisitions: runs.iter().enumerate().filter(|(_, &a)| (a as usize) < plate.acquisitions.len())
                        .map(|(k, &a)| (k, plate.acquisitions[a as usize].clone())).collect(),
                });
            }
        }
        held.sort_by_key(|(n, _)| (!index.contains_key(n), index.get(n).map(|v| v.iter().map(|x| x.1).collect::<Vec<_>>()).unwrap_or_default(), *n));
        for (number, planes) in held {
            let s = &core.series[number];
            let (_, member, ifd) = &planes[0];
            let (dtype, unit, (y, x)) = self.set.info(member, Some(*ifd), s.samples as usize, None)?;
            out.images.push(CImage {
                series: number, shape: [s.sizes[0] as u64, s.sizes[1] as u64, s.sizes[2] as u64, y, x], dtype, unit,
                samples: s.samples as usize, name: s.name.clone(),
                own_name: s.name_attr.as_deref().map(str::trim).filter(|n| !n.is_empty()).map(str::to_string),
                index: index.remove(&number).unwrap_or_else(|| vec![("series", number as i64)]),
                planes, start: (0, 0, 0), drop: String::new(),
            });
        }
        Ok(out)
    }

    /// `_Series.companion_metadata`: what the companion says about image `number`, worked
    /// out once (its warning the first time).
    fn companion_metadata(&self, number: usize, warnings: &mut Vec<(&'static str, String)>) -> ImageMeta {
        if let Some(m) = self.meta.lock().unwrap().get(&number) {
            return m.clone();
        }
        let s = &self.core.series[number];
        let shape: Vec<(char, u64)> = "tczyx".chars().zip(s.sizes.iter().map(|&v| v as u64)).collect();
        let n = s.sizes[1] as usize;
        let mut meta = self.summary.as_ref().and_then(|sum| sum.images.get(number)
            .and_then(|e| ome_image(e, &sum.annotations, &shape, &[("series", number as i64)], n, false)))
            .unwrap_or_else(|| ImageMeta { channels: channels(Vec::new(), n), ..Default::default() });
        // the warnings ome_image collected (the stamps) come first
        for w in meta.warnings.drain(..) {
            warnings.push(("user", w));
        }
        if !meta.pixel_sizes.iter().any(|(a, _)| *a == 'z') && s.sizes[2] > 1 {
            if let Some(step) = position_z_step(s) {
                meta.pixel_sizes.push(('z', step));
                warnings.push(("companion", format!(
                    "{} image {number}: no PhysicalSizeZ; the z step {} {} is taken from the planes' PositionZ",
                    self.core_text(), fmt_g(step.value), step.unit)));
            }
        }
        if meta.position.is_empty() && meta.stage_position.is_empty() {
            meta.stage_position = viventis_stage(&self.core.path, s.name_attr.as_deref());
        }
        self.meta.lock().unwrap().insert(number, meta.clone());
        meta
    }

    /// `_series_metadata`: image `number`'s metadata as an image beginning at `start`
    /// with `n_channels` channels (None: all); `planes`: its member planes, whose own
    /// metadata fills sizes the companion lacks (None: not asked, a member opened alone).
    pub fn metadata(&self, number: usize, start: (i64, i64, i64), n_channels: Option<usize>,
                    planes: Option<&[(PathBuf, usize)]>) -> Result<(ImageMeta, Vec<(&'static str, String)>)> {
        let mut warnings = Vec::new();
        let mut meta = self.companion_metadata(number, &mut warnings);
        let s = &self.core.series[number];
        let n = n_channels.unwrap_or(s.sizes[1] as usize);
        let c0 = start.1.max(0) as usize;
        meta.channels = meta.channels.iter().skip(c0).take(n).cloned().collect();
        if start != (0, 0, 0) {
            let size_of = |a: char| "tczyx".find(a).map(|k| s.sizes[k] as u64);
            if let Some(plane) = plane_at(s, start) {
                let position = ome_plane_position(plane, &meta.pixel_sizes, size_of);
                meta.system = (!position.is_empty()).then_some("stage");
                meta.position = position;
            }
            // each timepoint's from the block's own first channel and z (issue #40, point 6)
            if !meta.timepoints.is_empty() {
                let int = |a: &Vec<(&'static str, String)>, k: &str| attr(a, k).and_then(crate::value::py_int).unwrap_or(0);
                let mut timepoints = vec![Vec::new(); (s.sizes[0] - start.0).max(0) as usize];
                for plane in &s.plane_attrs {
                    let (t, c, z) = (int(plane, "TheT"), int(plane, "TheC"), int(plane, "TheZ"));
                    if (c, z) == (start.1, start.2) && t >= start.0 {
                        if let Some(slot) = timepoints.get_mut((t - start.0) as usize) {
                            if slot.is_empty() {
                                *slot = ome_plane_position(plane, &meta.pixel_sizes, size_of);
                            }
                        }
                    }
                }
                meta.timepoints = timepoints;
            }
        }
        if !meta.pixel_sizes.iter().any(|(a, _)| *a == 't') && s.sizes[0] > 1 {
            if let Some(step) = delta_t_step(s) {
                meta.pixel_sizes.push(('t', step));
            }
        }
        let missing: Vec<char> = "xyzt".chars().filter(|&a| !meta.pixel_sizes.iter().any(|(x, _)| *x == a)
            && (a == 'x' || a == 'y' || s.sizes["tczyx".find(a).unwrap()] > 1)).collect();
        if let (false, Some(planes)) = (missing.is_empty(), planes) {
            let (found, source) = self.members_sizes(planes, &missing);
            if !found.is_empty() {
                let mut names: Vec<String> = found.iter().map(|(a, _)| a.to_string()).collect();
                names.sort();
                meta.pixel_sizes.extend(found);
                let base = source.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                warnings.push(("companion", format!(
                    "{} image {number}: the companion gives no {} size; taken from the member file {}",
                    self.core_text(), names.join(", "), repr(&base))));
            }
        }
        Ok((meta, warnings))
    }

    /// `_members_sizes`: the sizes along `axes` the first readable member's own metadata
    /// gives (never the bare resolution tags), and that member.
    fn members_sizes(&self, planes: &[(PathBuf, usize)], axes: &[char]) -> MemberSizes {
        let mut sorted: Vec<&(PathBuf, usize)> = planes.iter().collect();
        sorted.sort_by_key(|p| p.1);
        let key_axes: String = axes.iter().collect();
        for (path, _) in sorted {
            if !path.is_file() {
                continue;
            }
            let key = (path.clone(), key_axes.clone());
            if let Some(found) = self.sizes.lock().unwrap().get(&key) {
                return found.clone();
            }
            let opts = crate::tiff::model::Options { mosaic: false, all_levels: false, rename: Vec::new(), turbo: self.turbo,
                                                     path_text: path.to_string_lossy().into_owned() };
            let Ok(model) = crate::tiff::model::ImageModel::open(path, false, &opts) else { continue };
            let own = if model.images.is_empty() { None } else { model.metadata(0, false).ok().flatten() };
            let sizes: Vec<(char, Quantity)> = own.map(|m| m.pixel_sizes.into_iter().filter(|(a, _)| axes.contains(a)).collect())
                .unwrap_or_default();
            let found = (sizes, Some(path.clone()));
            let mut cache = self.sizes.lock().unwrap();
            if cache.len() > 4096 {
                cache.clear();
            }
            cache.insert(key, found.clone());
            return found;
        }
        (Vec::new(), None)
    }

    /// `_member_file`: member `key` of this companion (the file `path`) as its own file:
    /// the block of its image its planes form; `where_`: the file the metadata came from.
    pub fn member_file(&self, path: &Path, key: &Path, where_: &str) -> Result<CFile> {
        let core = &self.core;
        let k = core.member_at.get(key).copied().ok_or_else(|| corrupt(format!("{}: not a member", repr(&key.to_string_lossy()))))?;
        let at = repr(&path.to_string_lossy());
        #[allow(clippy::type_complexity)]
        let mut by_series: Vec<(usize, Vec<((i64, i64, i64), i64)>)> = Vec::new();
        for &(s, plane, ifd) in &core.member_pages[k] {
            match by_series.iter_mut().find(|(x, _)| *x == s) {
                Some((_, v)) => match v.iter_mut().find(|(p, _)| *p == plane) {
                    Some(e) => e.1 = ifd,
                    None => v.push((plane, ifd)),
                },
                None => by_series.push((s, vec![(plane, ifd)])),
            }
        }
        let mut out = CFile::default();
        for (number, mine) in by_series {
            let s = &core.series[number];
            let mut axis: [Vec<i64>; 3] = Default::default();
            for (d, v) in axis.iter_mut().enumerate() {
                *v = mine.iter().map(|(p, _)| [p.0, p.1, p.2][d]).collect();
                v.sort_unstable();
                v.dedup();
            }
            let spans: Vec<i64> = axis.iter().map(|v| v[v.len() - 1] - v[0] + 1).collect();
            if mine.len() as i64 != spans[0] * spans[1] * spans[2] {
                return Err(unsupported(format!("{at}: its pages are not one block of {} in the OME-XML of {}; open that file to read the set",
                                               repr(&s.name), repr(where_))));
            }
            let start = (axis[0][0], axis[1][0], axis[2][0]);
            let planes: Vec<((i64, i64, i64), PathBuf, usize)> = mine.iter()
                .map(|&((t, c, z), ifd)| ((t - start.0, c - start.1, z - start.2), path.to_path_buf(), ifd as usize)).collect();
            let (dtype, unit, (y, x)) = self.set.info(path, Some(planes[0].2), s.samples as usize, None)?;
            let (meta, warnings) = self.metadata(number, start, Some(spans[1] as usize), None)?;
            out.warnings.extend(warnings);
            let explicit = |a: char| meta.pixel_sizes.iter().any(|(x, _)| *x == a);
            let channel_info = meta.channels.iter().any(|c| c.name.is_some() || c.color.is_some() || c.emission.is_some()
                || c.excitation.is_some());
            let mut drop = String::new();
            if spans[0] == 1 && !explicit('t') {
                drop.push('t');
            }
            if spans[1] == 1 && !channel_info {
                drop.push('c');
            }
            if spans[2] == 1 && !explicit('z') {
                drop.push('z');
            }
            let n = out.images.len();
            out.images.push(CImage {
                series: number, planes, shape: [spans[0] as u64, spans[1] as u64, spans[2] as u64, y, x], dtype, unit,
                samples: s.samples as usize, name: s.name.clone(), own_name: None, index: vec![("series", n as i64)],
                start, drop,
            });
        }
        Ok(out)
    }

    /// `_misfit`: why member `key`'s pages (`pages`: (rows, columns, samples, dtype) per
    /// IFD of the file) do not fit what the companion says of them, or None.
    pub fn misfit(&self, key: &Path, pages: &[(u64, u64, u64, Option<&str>)]) -> Option<String> {
        let k = *self.core.member_at.get(key)?;
        for &(s, _plane, ifd) in &self.core.member_pages[k] {
            let se = &self.core.series[s];
            let Some(&(y, x, samples, dtype)) = pages.get(ifd as usize) else {
                return Some(format!("lists its page {ifd}, which it does not have"));
            };
            if (y, x) != (se.sizes[3] as u64, se.sizes[4] as u64) || samples != se.samples as u64
                || se.dtype.is_some_and(|d| Some(d) != dtype) {
                return Some("describes it with another size or pixel type".into());
            }
        }
        None
    }

    /// The member key of file `path` (`own`: its own OME UUID): by UUID, else by path.
    pub fn key_of(&self, path: &Path, own: Option<&str>) -> Option<PathBuf> {
        let core = &self.core;
        if let Some(u) = own.filter(|u| !u.is_empty()) {
            if let Some(k) = core.member_uuid.iter().position(|m| m.as_deref() == Some(u)) {
                return Some(core.members[k].clone());
            }
        }
        let me = normcase(&std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()));
        core.members.iter().find(|m| normcase(&std::path::absolute(m).unwrap_or_else(|_| m.to_path_buf())) == me).cloned()
    }
}

fn normcase(p: &Path) -> String {
    let s = p.to_string_lossy().into_owned();
    if cfg!(windows) { s.replace('/', "\\").to_lowercase() } else { s }
}

/// `_Series.plane_at`: the Plane attributes of (t, c, z).
fn plane_at(s: &crate::companion::Series, at: (i64, i64, i64)) -> Option<&Vec<(&'static str, String)>> {
    let int = |a: &Vec<(&'static str, String)>, k: &str| attr(a, k).and_then(crate::value::py_int).unwrap_or(0);
    s.plane_attrs.iter().find(|a| (int(a, "TheT"), int(a, "TheC"), int(a, "TheZ")) == at)
}

/// `_delta_t_step`: the mean time step from the first and last time point's DeltaT.
fn delta_t_step(s: &crate::companion::Series) -> Option<Quantity> {
    let n = s.sizes[0];
    let first = plane_at(s, (0, 0, 0))?;
    let last = plane_at(s, (n - 1, 0, 0))?;
    let span = crate::units::parse_number(attr(last, "DeltaT")?)? - crate::units::parse_number(attr(first, "DeltaT")?)?;
    let unit = attr(first, "DeltaTUnit").filter(|u| !u.is_empty()).unwrap_or("s");
    quantity_of(span / (n - 1) as f64, Some(unit), true, None)
}

/// `_position_z_step`: the z step from the planes' PositionZ at the first t and c, when
/// they step evenly.
fn position_z_step(s: &crate::companion::Series) -> Option<Quantity> {
    let mut at: Vec<(i64, f64)> = Vec::new();
    let mut unit: Option<String> = None;
    for plane in &s.plane_attrs {
        let int = |k: &str| attr(plane, k).and_then(crate::value::py_int).unwrap_or(0);
        if int("TheT") != 0 || int("TheC") != 0 {
            continue;
        }
        let Some(v) = attr(plane, "PositionZ").and_then(crate::units::parse_number) else { continue };
        let z = int("TheZ");
        match at.iter_mut().find(|(k, _)| *k == z) {
            Some(e) => e.1 = v,
            None => at.push((z, v)),
        }
        unit = Some(attr(plane, "PositionZUnit").filter(|u| !u.is_empty()).unwrap_or("\u{b5}m").to_string());
    }
    if at.len() as i64 != s.sizes[2] || at.len() < 2 {
        return None;
    }
    at.sort_by_key(|(k, _)| *k);
    let zs: Vec<f64> = at.iter().map(|(_, v)| *v).collect();
    let steps: Vec<f64> = zs.windows(2).map(|w| w[1] - w[0]).collect();
    let step = steps[0];
    if step == 0.0 || !step.is_finite() || steps.iter().any(|d| (d - step).abs() > Z_STEP_TOLERANCE * step.abs()) {
        return None;
    }
    quantity_of(step.abs(), unit.as_deref(), true, None)
}

/// A file's `BinaryOnly` stub (`_stub`): (its own UUID, the companion as written, the
/// companion UUID it points to); None when its OME-XML is no stub.
pub fn stub(ome: &str) -> Option<(Option<String>, String, Option<String>)> {
    if !ome.contains("BinaryOnly") {
        return None;
    }
    let doc = roxmltree::Document::parse(ome).ok()?;
    let root = doc.root_element();
    let s = root.children().find(|e| e.is_element() && e.tag_name().name() == "BinaryOnly")?;
    let file = s.attribute("MetadataFile").filter(|f| !f.is_empty())?;
    Some((root.attribute("UUID").map(str::to_string), file.to_string(), s.attribute("UUID").map(str::to_string)))
}

/// Why a stub's metadata file cannot be followed: (why, the file as written).
pub type NotFollowed = (String, String);

/// `_follow`: the metadata file TIFF `path`'s stub (`ome`: its OME-XML) points to, the
/// companion parsed and the file's key in it; Ok(None) when the file is no stub; Err(why,
/// written) when it cannot be followed. `pages`: the file's pages (rows, columns,
/// samples, dtype) for the misfit check. Also the warnings (an absolute path that does
/// not exist, used from the file's folder).
#[allow(clippy::type_complexity)]
pub fn follow(path: &Path, ome: &str, pages: &[(u64, u64, u64, Option<&str>)], limit: usize, turbo: bool)
    -> (std::result::Result<Option<(PathBuf, Companion, PathBuf)>, NotFollowed>, Vec<(&'static str, String)>) {
    let mut warnings = Vec::new();
    let Some((own, written, points_to)) = stub(ome) else { return (Ok(None), warnings) };
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let folder = abs.parent().map(Path::to_path_buf).unwrap_or_default();
    let w = Path::new(&written);
    let mut where_ = if w.is_absolute() { w.to_path_buf() } else { folder.join(w) };
    where_ = PathBuf::from(crate::text::normpath(&where_.to_string_lossy()));
    if w.is_absolute() && !where_.is_file() {
        let name = written.replace('\\', "/").rsplit('/').next().unwrap_or("").to_string();
        let here = folder.join(name);
        if here.is_file() {
            warnings.push(("companion", format!("{}: its companion {} does not exist; {} is used", repr(&path.to_string_lossy()),
                                                repr(&written), repr(&here.to_string_lossy()))));
            where_ = here;
        }
    }
    if !where_.is_file() {
        return (Err((format!("is not there ({})", repr(&where_.to_string_lossy())), written)), warnings);
    }
    let core = match parsed(&where_, false) {
        Ok(c) => c,
        Err(e) => return (Err((format!("cannot be read ({})", e.message), written)), warnings),
    };
    let c = Companion::new(core, limit, false, turbo);
    let Some(key) = c.key_of(path, own.as_deref()) else { return (Err(("does not list it".into(), written)), warnings) };
    let listed = c.core.member_at.get(&key).and_then(|&k| c.core.member_uuid[k].clone());
    let checks = [match (&own, &listed) { (Some(a), Some(b)) => Some(a == b), _ => None },
                  match (&points_to, &c.core.uuid) { (Some(a), Some(b)) => Some(a == b), _ => None }];
    if checks.contains(&Some(false)) && !checks.contains(&Some(true)) {
        return (Err(("describes another set (its UUIDs do not match)".into(), written)), warnings);
    }
    if let Some(m) = c.misfit(&key, pages) {
        return (Err((m, written)), warnings);
    }
    (Ok(Some((where_, c, key))), warnings)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stub() {
        let x = r#"<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" UUID="urn:a"><BinaryOnly MetadataFile="s.companion.ome" UUID="urn:c"/></OME>"#;
        assert_eq!(stub(x), Some((Some("urn:a".into()), "s.companion.ome".into(), Some("urn:c".into()))));
        assert_eq!(stub("<OME/>"), None);
    }

    /// Members of one set opened alone each make a Companion on the one parse; the XML's
    /// summary is worked out once and shared (eubi's join keeps 1,024 members open:
    /// before 2026-12-07 each held a summary of the whole companion of its own).
    #[test]
    fn members_share_one_summary() {
        let dir = std::env::temp_dir().join(format!("mr-companion-summary-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.companion.ome");
        let ns = "http://www.openmicroscopy.org/Schemas/OME/2016-06";
        let data: String = (0..3).map(|z| format!(
            r#"<TiffData FirstC="0" FirstZ="{z}" FirstT="0" IFD="0" PlaneCount="1"><UUID FileName="p{z}.tif">urn:p{z}</UUID></TiffData>"#)).collect();
        std::fs::write(&path, format!(
            r#"<?xml version="1.0" encoding="UTF-8"?><OME xmlns="{ns}" UUID="urn:c"><Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="8" SizeY="8" SizeZ="3" SizeC="1" SizeT="1"><Channel ID="Channel:0:0" SamplesPerPixel="1"/>{data}</Pixels></Image></OME>"#)).unwrap();
        let core = parsed(&path, false).unwrap();
        let a = Companion::new(core.clone(), 4, false, false);
        let b = Companion::new(core, 4, false, false);
        let (sa, sb) = (a.summary.as_ref().expect("a summary"), b.summary.as_ref().expect("a summary"));
        assert!(Arc::ptr_eq(sa, sb), "each Companion summarised the XML again");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
