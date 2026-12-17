//! A CZI file's images (Workplan RP1, stage 2), as micro-reader's Python reader
//! builds them (backends/czi.py: `_CziFile._build`, `_CziImage`, `_mixed`,
//! `_resolution_levels`, `_attached_images`, `canvas`; `_czi_metadata.czi_metadata`):
//!
//! - images by their index values: the scene (series), the mosaic tile when tiles
//!   are separate, and rotation, view, illumination, phase and block where the file
//!   has several; a plate's scenes become wells and fields (plates=True);
//! - each image a plane per (T, C, Z) with its subblocks in drawing order (scene,
//!   tile, directory order: later ones cover earlier ones), placed in the box
//!   around them;
//! - resolution levels from the pyramid subblocks of whole scenes, one per zoom;
//! - an image whose channels differ in pixel type: one part per pixel type;
//! - the label and slide preview, CZIs embedded as attachments, as further series.
//!
//! Metadata is computed when asked for (`Czi::metadata`): it reads the tags of the
//! first subblock (and of the first at the last timepoint, for the time step), which
//! opening a file of many images must not.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use super::meta::{focus_from_tags, position_from_tags, subblock_tags, time_from_tags, Xml};
use super::structure::{self, Damage, Entry, View};
use crate::error::{Error, ErrorKind, Result};
use crate::model::{Channel, CodecSpec, DType, Level, Metadata, Placed, PlacedTile, PlanePlacement, PlanePositions,
                   Quantity, Resolved, Storage};
use crate::units;

/// pixel type -> (dtype, samples)
pub fn pixel_type(t: i32) -> Option<(DType, usize)> {
    Some(match t {
        0 => (DType::U8, 1),
        1 => (DType::U16, 1),
        2 => (DType::F32, 1),
        3 => (DType::U8, 3),
        4 => (DType::U16, 3),
        8 => (DType::F32, 3),
        9 => (DType::U8, 4),
        _ => return None,
    })
}

pub const UNCOMPRESSED: i32 = 0;
pub const JPEG: i32 = 1;
pub const LZW: i32 = 2;
pub const JPEG_LOSSLESS: i32 = 3;
pub const JPEG_XR: i32 = 4;
pub const ZSTD0: i32 = 5;
pub const ZSTD1: i32 = 6;
pub const CHUNKED: i32 = 7;
pub const JPEG_XL: i32 = 8;
/// bytes worth skipping in one read rather than one more read
pub const SEPARATE_READ_BYTES: usize = 32 << 10;
/// the axes a plane is indexed by, in the order they become axes
pub const AXIS_DIMS: [&str; 3] = ["T", "C", "Z"];
/// the image indices of other dimensions, in index order
pub const KEY_DIMS: [(&str, &str); 5] = [("rotation", "R"), ("view", "V"), ("illumination", "I"),
                                         ("phase", "H"), ("block", "B")];
const PLANE_DIMS: [&str; 8] = ["T", "C", "Z", "R", "V", "I", "H", "B"];
/// the attachments that are pictures, and the role each gets
pub const ATTACHED_IMAGES: [(&str, &str); 2] = [("Label", "label"), ("SlidePreview", "slide preview")];

fn compression_name(c: i32) -> Option<&'static str> {
    Some(match c {
        UNCOMPRESSED => "none",
        JPEG => "JPEG",
        LZW => "LZW",
        JPEG_LOSSLESS => "JPEG lossless",
        JPEG_XR => "JPEG XR",
        ZSTD0 => "zstd",
        ZSTD1 => "zstd with header",
        CHUNKED => "chunked",
        JPEG_XL => "JPEG XL",
        _ => return None,
    })
}

/// The 0-based plate row's letters: A ... Z, AA, AB ...
pub fn row_label(row: i64) -> String {
    let mut label = String::new();
    let mut n = row + 1;
    while n > 0 {
        let r = (n - 1) % 26;
        n = (n - 1) / 26;
        label.insert(0, (b'A' + r as u8) as char);
    }
    label
}

/// Python's round(x, 6): the nearest double to x rounded to 6 decimals.
fn round6(x: f64) -> f64 {
    format!("{x:.6}").parse().unwrap_or(x)
}

/// An image index: (name, value) in index order.
pub type Index = Vec<(&'static str, i64)>;

/// One subblock a placed tile reads: its entry and the CZI it lies in.
#[derive(Debug, Clone)]
pub struct Source {
    pub entry: Entry,
    /// the view (main file or embedded CZI) it lies in: index into `Czi::views`
    pub view: usize,
}

/// One readable image: a level-0 image, one of its levels, or a part of an image of
/// mixed pixel types; what reading it needs.
#[derive(Debug, Clone)]
pub struct Readable {
    pub dtype: DType,
    pub samples: usize,
    /// "tczyx" or "tczyxs"
    pub axes: &'static str,
    pub level: Level,
    /// the box's corner in the file's pixel coordinates (x, y); with a box per plane,
    /// the first plane's
    pub origin: (i64, i64),
    /// per timepoint (index along t): the first subblock drawn of its first plane
    /// (index into `Czi::sources`) and that plane's box corner (x, y); None where the
    /// timepoint has no plane
    pub timepoints: Vec<Option<(usize, (i64, i64))>>,
    /// each plane in its own box (a plane of one subblock: a camera frame), not one
    /// box around all planes (issue #40, point 6)
    pub own_boxes: bool,
    /// the first subblock drawn of the first plane (metadata), index into `Czi::sources`
    pub first: Option<usize>,
    /// (steps from the first plane's timepoint to the last, the first subblock drawn at
    /// the last), the time step measured from them; None with one timepoint
    pub last: Option<(usize, usize)>,
    /// a part: the file's channel numbers it holds
    pub channel_ids: Option<Vec<i32>>,
    pub view: usize,
    /// a resolution level: its zoom
    pub zoom: Option<f64>,
    /// the label or slide preview: never placed
    pub attachment: bool,
}

/// An image of the file as Python's `File.images` lists it (level 0).
#[derive(Debug, Clone)]
pub struct CziImage {
    /// the provisional name (`_naming` names level-0 images later)
    pub name: String,
    /// the index, in index order
    pub index: Vec<(&'static str, i64)>,
    /// rule 2 of MR-2: an attachment's role
    pub own_name: Option<String>,
    /// rule 3: the scene's name
    pub label: Option<String>,
    /// readable ids: full resolution, then the levels (empty for a stack of parts)
    pub levels: Vec<usize>,
    /// an image of mixed pixel types: its parts (readable ids, part k has index part=k)
    /// and per channel of the whole (part, channel in the part)
    pub parts: Vec<(usize, String, Index)>,
    pub part_order: Vec<(usize, usize)>,
    pub attachment: bool,
}

/// What a plate CZI says of its plate (plates=True): rows, columns, the wells that
/// hold scenes (row, column, name) in well order.
#[derive(Debug, Clone)]
pub struct PlateModel {
    pub rows: i64,
    pub columns: i64,
    pub wells: Vec<(i64, i64, String)>,
}

/// A CZI view's own facts (the main file, or an embedded label / preview).
pub struct ViewInfo {
    pub base: u64,
    pub len: u64,
    pub xml: Option<Xml>,
    pub dim_starts: BTreeMap<String, i32>,
    pub dim_sizes: BTreeMap<String, i32>,
    /// the full-resolution entries of the view
    pub level0: Vec<Entry>,
}

/// A CZI file opened as micro-reader's model.
pub struct Czi {
    pub path: PathBuf,
    pub views: Vec<ViewInfo>,
    pub sources: Vec<Source>,
    pub readables: Vec<Readable>,
    pub images: Vec<CziImage>,
    /// the damage the check at open found (`damage()` adds what reads found)
    damage_at_open: Option<Damage>,
    pub plate: Option<PlateModel>,
    /// separate tiles: series -> resolution levels its mosaic has (summary hint)
    pub mosaic_series: Vec<(i32, usize)>,
    /// the index names besides "series"
    pub levels: Vec<&'static str>,
    pub warnings: Vec<String>,
    offsets: Vec<OnceLock<(u64, u64)>>,
    /// per view: the recovery a read ran on finding a subblock that is not its entry's
    /// (a large file is only checked on a sample at open: `structure::check`)
    late: Vec<OnceLock<std::result::Result<Recovery, String>>>,
    /// the warning for damage found by a read was given
    late_told: AtomicBool,
    file: File,
}

/// What `recover` found when a read met a subblock that is not its entry's: the damage,
/// and the real position of each full-resolution entry (by `order`; -1: not found).
struct Recovery {
    damage: Option<Damage>,
    positions: HashMap<usize, i64>,
}

fn recover_view(view: &View, level0: &[Entry]) -> std::result::Result<Recovery, String> {
    let mut entries = level0.to_vec();
    let damage = structure::recover(view, &mut entries).map_err(|e| e.message)?;
    Ok(Recovery { damage, positions: entries.iter().map(|e| (e.order, e.position)).collect() })
}

/// The warning for a damaged file (`n` full-resolution subblocks).
fn damage_warning(path: &Path, d: &Damage, n: usize) -> String {
    let lost = if d.unrecoverable > 0 {
        format!("; {} subblocks could NOT be found (series {:?}) and cannot be read", d.unrecoverable, d.series_unreadable)
    } else {
        String::new()
    };
    format!(
        "DAMAGED CZI FILE: {:?}. Its subblock directory does not match the data from byte {} on ({} of {} \
         subblocks misplaced, series {:?}). micro-reader recovered the real position of {} of them (shift {:?} \
         bytes), each verified against the subblock's own header{lost}. Other readers (pylibCZIrw, aicspylibczi, \
         Bio-Formats) fail or return wrong pixels on this file: check the file or copy it again.",
        path.display().to_string(), d.first_bad_offset, d.misplaced, n, d.series_affected, d.recovered, d.shifts)
}

struct Builder<'a> {
    path: &'a Path,
    base_name: String,
    sources: Vec<Source>,
    readables: Vec<Readable>,
    view: usize,
}

impl<'a> Builder<'a> {
    fn source(&mut self, e: &Entry) -> u32 {
        self.sources.push(Source { entry: e.clone(), view: self.view });
        (self.sources.len() - 1) as u32
    }

    /// `_CziImage(...)`: one readable over `subblocks`, in the box around them or `bx`
    /// (x0, y0, x1, y1). With `own_boxes`, an image whose every plane is one subblock
    /// reads each plane in its own box when they differ (a tile whose stage moved
    /// between timepoints: issue #40, point 6), the planes as large as the largest.
    #[allow(clippy::too_many_arguments)]
    fn readable(&mut self, info: &ViewInfo, subblocks: &[Entry], bx: Option<(i64, i64, i64, i64)>,
                channels: Option<Vec<i32>>, zoom: Option<f64>, attachment: bool, own_boxes: bool)
        -> Result<usize> {
        let p = self.path.display();
        if subblocks.is_empty() {
            return Err(Error::new(ErrorKind::Malformed, format!("{p:?}: series without subblocks")));
        }
        let types: BTreeSet<i32> = subblocks.iter().map(|s| s.pixel_type).collect();
        let t = *types.iter().next().unwrap();
        let Some((dtype, samples)) = pixel_type(t).filter(|_| types.len() == 1) else {
            return Err(Error::new(ErrorKind::Unsupported, format!("{p:?}: CZI pixel types {types:?}")));
        };
        let unsupported: BTreeSet<i32> = subblocks.iter().map(|s| s.compression)
            .filter(|&c| compression_name(c).is_none()).collect();
        if !unsupported.is_empty() {
            return Err(Error::new(ErrorKind::Unsupported, format!(
                "{p:?}: CZI compression {unsupported:?}: codes 100-999 (camera RAW) and 1000+ (system RAW) are \
                 vendor-specific formats without a public description; other codes are unknown")));
        }
        let start = |d: &str| *info.dim_starts.get(d).unwrap_or(&0);
        let mut sorted: Vec<&Entry> = subblocks.iter().collect();
        sorted.sort_by_key(|s| (s.series, s.mosaic, s.order));
        // plane -> its subblocks in drawing order
        let mut planes: BTreeMap<Vec<usize>, Vec<&Entry>> = BTreeMap::new();
        for s in sorted {
            let mut key = Vec::with_capacity(3);
            for d in AXIS_DIMS {
                let v = *s.plane.get(d).unwrap_or(&start(d));
                key.push(match (&channels, d) {
                    (Some(ids), "C") => ids.iter().position(|&c| c == v).ok_or_else(|| Error::new(
                        ErrorKind::Malformed, "a part's subblock of another channel"))?,
                    _ => (v - start(d)) as usize,
                });
            }
            planes.entry(key).or_default().push(s);
        }
        let corner = |s: &Entry| (s.x as i64, s.y as i64);
        let own = own_boxes && bx.is_none() && planes.values().all(|p| p.len() == 1)
            && planes.values().any(|p| corner(p[0]) != corner(planes.values().next().unwrap()[0]));
        let (x0, y0, x1, y1) = match bx {
            Some(b) => b,
            None if own => {
                let (x, y) = corner(planes.values().next().unwrap()[0]);
                (x, y, x + subblocks.iter().map(|s| s.width as i64).max().unwrap(),
                 y + subblocks.iter().map(|s| s.height as i64).max().unwrap())
            }
            None => (subblocks.iter().map(|s| s.x as i64).min().unwrap(),
                     subblocks.iter().map(|s| s.y as i64).min().unwrap(),
                     subblocks.iter().map(|s| s.x as i64 + s.width as i64).max().unwrap(),
                     subblocks.iter().map(|s| s.y as i64 + s.height as i64).max().unwrap()),
        };
        let mut by_plane: BTreeMap<Vec<usize>, Vec<PlacedTile>> = BTreeMap::new();
        let mut first_of: BTreeMap<Vec<usize>, (usize, (i64, i64))> = BTreeMap::new();
        for (key, tiles) in planes {
            let (ox, oy) = if own { corner(tiles[0]) } else { (x0, y0) };
            for s in tiles {
                let src = self.source(s);
                first_of.entry(key.clone()).or_insert((src as usize, (ox, oy)));
                by_plane.entry(key.clone()).or_default().push(PlacedTile {
                    rect: [s.y as i64 - oy, s.y as i64 - oy + s.height as i64, s.x as i64 - ox,
                           s.x as i64 - ox + s.width as i64],
                    rows: s.height as usize, cols: s.width as usize, source: src,
                });
            }
        }
        let first = first_of.values().next().map(|&(src, _)| src);
        // planes in index order, the timepoint first
        let t0 = first_of.keys().next().map_or(0, |k| k[0]);
        let t1 = first_of.keys().map(|k| k[0]).max().unwrap_or(0);
        let last = first_of.iter().find(|(k, _)| k[0] == t1).map(|(_, &(src, _))| (t1 - t0, src))
            .filter(|&(steps, _)| steps > 0);
        let mut shape: Vec<usize> = AXIS_DIMS.iter().map(|d| match (&channels, *d) {
            (Some(ids), "C") => ids.len(),
            _ => *info.dim_sizes.get(*d).unwrap_or(&1) as usize,
        }).collect();
        let mut timepoints = vec![None; shape[0]];
        for (k, &found) in &first_of {
            if let Some(slot) = timepoints.get_mut(k[0]) {
                slot.get_or_insert(found);
            }
        }
        shape.push((y1 - y0) as usize);
        shape.push((x1 - x0) as usize);
        if samples > 1 {
            shape.push(samples);
        }
        let placed = Placed { planes: by_plane.into_iter().map(|(k, v)| (k, PlanePlacement::new(v))).collect() };
        let codecs = codec_list(dtype.itemsize(), samples);
        self.readables.push(Readable {
            dtype, samples, axes: if samples > 1 { "tczyxs" } else { "tczyx" },
            level: Level { shape, storage: Storage::Placed(placed), codecs, extra: Vec::new() },
            origin: (x0, y0), timepoints, own_boxes: own, first, last, channel_ids: channels, view: self.view,
            zoom, attachment,
        });
        Ok(self.readables.len() - 1)
    }
}

/// Every codec a CZI level may need, in a fixed order: `codec_for` gives the index.
fn codec_list(itemsize: usize, samples: usize) -> Vec<CodecSpec> {
    let bgr = samples > 1;
    vec![
        CodecSpec { bgr, gap: SEPARATE_READ_BYTES, ..CodecSpec::new("raw", itemsize, samples) },
        CodecSpec { bgr, ..CodecSpec::new("zstd", itemsize, samples) },
        CodecSpec { bgr, ..CodecSpec::new("zstd-czi", itemsize, samples) },
        CodecSpec { bgr, ..CodecSpec::new("lzw", itemsize, samples) },
        CodecSpec::new("jpeg", itemsize, samples),
        CodecSpec { bgr, ..CodecSpec::new("jpegxr", itemsize, samples) },
        CodecSpec::new("jxl", itemsize, samples),
        CodecSpec { bgr, ..CodecSpec::new("chunked-czi", itemsize, samples) },
    ]
}

fn codec_for(compression: i32) -> Option<u16> {
    Some(match compression {
        ZSTD0 => 1,
        ZSTD1 => 2,
        LZW => 3,
        JPEG | JPEG_LOSSLESS => 4,
        JPEG_XR => 5,
        JPEG_XL => 6,
        CHUNKED => 7,
        _ => return None,
    })
}

fn dims_of(level0: &[Entry]) -> (BTreeMap<String, i32>, BTreeMap<String, i32>) {
    let (mut starts, mut sizes) = (BTreeMap::new(), BTreeMap::new());
    for d in PLANE_DIMS {
        let values: Vec<i32> = level0.iter().filter_map(|e| e.plane.get(d).copied()).collect();
        if let (Some(&lo), Some(&hi)) = (values.iter().min(), values.iter().max()) {
            starts.insert(d.to_string(), lo);
            sizes.insert(d.to_string(), hi - lo + 1);
        }
    }
    (starts, sizes)
}

fn file_name(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

impl Czi {
    /// Opens `path` as Python's reader does with `tiles` ("separate" or "mosaic")
    /// and `plates`.
    pub fn open(path: &Path, mosaic: bool, plates: bool) -> Result<Czi> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut b = Builder { path, base_name: file_name(path), sources: Vec::new(), readables: Vec::new(), view: 0 };
        let mut views = Vec::new();
        let mut warnings = Vec::new();
        let opened = open_view(&file, &mut b, &mut views, 0, len, mosaic, plates, false, &mut warnings)?;
        let OpenedView { mut images, damage, plate, mosaic_series, levels, attachments } = opened;
        // the slide's label and preview: CZIs embedded as attachments
        let mut series = images.iter().filter_map(|im| im.index.iter().find(|(k, _)| *k == "series").map(|(_, v)| *v))
            .max().unwrap_or(-1) + 1;
        for (attachment, role) in ATTACHED_IMAGES {
            for a in attachments.iter().filter(|a| a.name == attachment && a.content_type.to_uppercase() == "CZI") {
                b.view = views.len();
                let inner = open_view(&file, &mut b, &mut views, a.data_offset, a.data_size, true, false, true, &mut warnings);
                let inner = match inner {
                    Ok(v) => v,
                    Err(e) => {
                        warnings.push(format!("{:?}: the {role} picture (attachment {attachment:?}) cannot be read: {}",
                                              path.display().to_string(), e.message));
                        continue;
                    }
                };
                for mut picture in inner.images {
                    picture.index = vec![("series", series)];
                    picture.name = format!("{} {role}", b.base_name);
                    picture.own_name = Some(role.to_string());
                    picture.label = None;
                    picture.attachment = true;
                    for &r in picture.levels.iter().chain(picture.parts.iter().map(|(r, _, _)| r)) {
                        b.readables[r].attachment = true;
                    }
                    images.push(picture);
                    series += 1;
                }
            }
        }
        let offsets = (0..b.sources.len()).map(|_| OnceLock::new()).collect();
        let late = (0..views.len()).map(|_| OnceLock::new()).collect();
        Ok(Czi { path: path.to_path_buf(), views, sources: b.sources, readables: b.readables, images,
                 damage_at_open: damage, plate, mosaic_series, levels, warnings, offsets, late,
                 late_told: AtomicBool::new(false), file })
    }

    /// The damage report of a damaged file, or None: found at open, or by a read (a
    /// large file is checked on a sample at open, and each subblock when it is read).
    pub fn damage(&self) -> Option<Damage> {
        self.damage_at_open.clone().or_else(|| self.late_damage().map(|(_, d)| d.clone()))
    }

    fn late_damage(&self) -> Option<(usize, &Damage)> {
        self.late.iter().enumerate()
            .find_map(|(v, l)| l.get().and_then(|r| r.as_ref().ok()).and_then(|r| r.damage.as_ref()).map(|d| (v, d)))
    }

    /// The warning for damage a read found, the first time it is asked for.
    pub fn take_late_warning(&self) -> Option<String> {
        let (v, d) = self.late_damage()?;
        if self.late_told.swap(true, Ordering::Relaxed) {
            return None;
        }
        Some(damage_warning(&self.path, d, self.views[v].level0.len()))
    }

    /// The subblock's pixel data (offset in the file, size), read on first use. The
    /// read checks that the subblock there is the entry's; when it is not, the view's
    /// directory is recovered (once) and the subblock read where it really is.
    pub fn data(&self, source: usize) -> Result<(u64, u64)> {
        if let Some(r) = self.offsets[source].get() {
            return Ok(*r);
        }
        let s = &self.sources[source];
        let v = &self.views[s.view];
        let path = self.path.display().to_string();
        let lost = || Error::new(ErrorKind::Malformed, format!(
            "{path:?} is damaged: the subblock for series {}, tile {}, plane {:?} could not be found",
            s.entry.series, s.entry.mosaic, s.entry.plane));
        if s.entry.position < 0 {
            return Err(lost());
        }
        let view = View { f: &self.file, base: v.base, len: v.len };
        let named = |e: Error| Error::new(e.kind, format!("{path:?}: {}", e.message));
        let mut found = structure::checked_data_range(&view, s.entry.position, &s.entry.key).map_err(named)?;
        if found.is_none() {
            match self.recovered(source, &view).map_err(|m| Error::new(ErrorKind::Malformed, format!("{path:?}: {m}")))? {
                Some(p) if p >= 0 => found = structure::checked_data_range(&view, p, &s.entry.key).map_err(named)?,
                Some(_) => return Err(lost()),
                None => {}
            }
        }
        let (offset, size) = found.ok_or_else(|| Error::new(ErrorKind::Malformed, format!(
            "{path:?} is damaged: no subblock for series {}, tile {}, plane {:?} at byte {}, where its directory \
             says it is", s.entry.series, s.entry.mosaic, s.entry.plane, s.entry.position)))?;
        let r = (v.base + offset, size);
        let _ = self.offsets[source].set(r);
        Ok(r)
    }

    /// Where the subblock of `source` really is, by its view's recovery: run once, by the
    /// first read that finds a segment holding another entry (a large file is only
    /// checked on a sample at open). Some(-1) when it could not be found; None for an
    /// entry recovery does not cover (pyramid levels).
    fn recovered(&self, source: usize, view: &View) -> std::result::Result<Option<i64>, String> {
        let s = &self.sources[source];
        let v = &self.views[s.view];
        if !v.level0.iter().any(|e| e.order == s.entry.order) {
            return Ok(None);
        }
        let rec = self.late[s.view].get_or_init(|| recover_view(view, &v.level0)).as_ref().map_err(|m| m.clone())?;
        Ok(rec.positions.get(&s.entry.order).copied())
    }

    /// The `Tags` of the subblock of `source` (stage position, focus, acquisition time),
    /// checked as `data` checks a read: the segment must hold the source's entry, else
    /// the subblock is read where recovery finds it. Empty when it has none or cannot be
    /// found.
    fn tags(&self, source: usize) -> Vec<(String, String)> {
        let s = &self.sources[source];
        let v = &self.views[s.view];
        if s.entry.position < 0 {
            return Vec::new();
        }
        let view = View { f: &self.file, base: v.base, len: v.len };
        if let Some(tags) = subblock_tags(&view, s.entry.position, &s.entry.key) {
            return tags;
        }
        match self.recovered(source, &view) {
            Ok(Some(p)) if p >= 0 => subblock_tags(&view, p, &s.entry.key).unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    /// How the engine reads a placed tile, or None when micro-reader's Python path
    /// must (chunked subblocks, a compressed tile above `stream_bytes`, JPEG XR
    /// without jxrlib).
    pub fn resolve(&self, t: &PlacedTile, readable: &Readable, stream_bytes: u64, jxr: bool) -> Result<Resolved> {
        let src = t.source as usize;
        let (offset, size) = self.data(src)?;
        let c = self.sources[src].entry.compression;
        let nbytes = (t.rows * t.cols * readable.samples * readable.dtype.itemsize()) as u64;
        let image_codec = matches!(c, JPEG | JPEG_LOSSLESS | JPEG_XR | JPEG_XL);
        if c == UNCOMPRESSED || (size == nbytes && !image_codec) {
            return Ok(Resolved { file: 0, offset, length: 0, codec: Some(0), raw: true });
        }
        let codec = codec_for(c).filter(|_| nbytes < stream_bytes && (c != JPEG_XR || jxr));
        Ok(Resolved { file: 0, offset, length: size, codec, raw: false })
    }

    /// The metadata of readable `r` (`czi_metadata`); a level's is its image's, scaled
    /// by the caller.
    pub fn metadata(&self, r: usize) -> Metadata {
        let rd = &self.readables[r];
        let info = &self.views[rd.view];
        let xml = info.xml.as_ref();
        let mut sizes = xml.map(|x| x.pixel_sizes()).unwrap_or_default();
        let n_c = rd.level.shape[1];
        let mut position: Vec<(char, Quantity)> = Vec::new();
        let mut measured = None;
        if let Some(first) = rd.first {
            let (found, tags) = self.plane_position(rd, first, rd.origin, &sizes, None);
            position = found;
            // the time step: the first subblock's at the first and at the last timepoint
            // apart, over the steps between them
            if let Some((steps, src)) = rd.last {
                let end = time_from_tags(&self.tags(src));
                if let (Some(a), Some(b)) = (time_from_tags(&tags), end) {
                    measured = units::quantity_of((b - a) as f64 / 1e6 / steps as f64, Some("second"), true, None);
                }
            }
        }
        // no Increment: the step measured, else the one the experiment set
        if !sizes.iter().any(|(a, _)| *a == 't') {
            if let Some(q) = measured.or_else(|| xml.and_then(|x| x.time_series_interval())) {
                sizes.push(('t', q));
            }
        }
        let channels: Vec<Channel> = match (&rd.channel_ids, xml) {
            (Some(ids), _) => {
                let every = xml.map(|x| x.channels(0, (*ids.iter().max().unwrap_or(&0) + 1) as usize))
                    .unwrap_or_else(|| vec![Channel::default(); (*ids.iter().max().unwrap_or(&0) + 1) as usize]);
                ids.iter().map(|&k| every[k as usize].clone()).collect()
            }
            (None, Some(x)) => x.channels(*info.dim_starts.get("C").unwrap_or(&0) as usize, n_c),
            (None, None) => (0..n_c.max(1)).map(|_| Channel::default()).collect(),
        };
        let placed = !position.is_empty() && !rd.attachment;
        Metadata {
            pixel_sizes: sizes,
            channels,
            position: if placed { position } else { Vec::new() },
            coordinate_system: if placed { Some(0) } else { None },
            ..Metadata::default()
        }
    }

    /// The position of the first pixel of a plane of readable `rd` whose first subblock
    /// drawn is `src`, in a box with corner `origin` (x, y), and that subblock's tags:
    /// from its stage tags, else (`scene` None: not decided yet; Some(true)) the scene's
    /// position as the centre of the whole scene; z its focus.
    fn plane_position(&self, rd: &Readable, src: usize, origin: (i64, i64), sizes: &[(char, Quantity)],
                      scene: Option<bool>) -> (Vec<(char, Quantity)>, Tags) {
        let info = &self.views[rd.view];
        let s = &self.sources[src].entry;
        let mut position = Vec::new();
        let mut tags = Vec::new();
        if s.position >= 0 {
            tags = self.tags(src);
            if scene != Some(true) {
                let centre = position_from_tags(&tags);
                position = first_pixel_position(origin, &centre, (s.x, s.y, s.width, s.height), sizes);
            }
        }
        if position.is_empty() && scene != Some(false) {
            // the scene's position, taken as the centre of the whole scene
            let tiles: Vec<&Entry> = info.level0.iter().filter(|e| e.series == s.series).collect();
            if !tiles.is_empty() {
                let x0 = tiles.iter().map(|e| e.x).min().unwrap();
                let y0 = tiles.iter().map(|e| e.y).min().unwrap();
                let x1 = tiles.iter().map(|e| e.x + e.width).max().unwrap();
                let y1 = tiles.iter().map(|e| e.y + e.height).max().unwrap();
                let centre = info.xml.as_ref().map(|x| x.scene_position(s.series as i64)).unwrap_or_default();
                position = first_pixel_position(origin, &centre, (x0, y0, x1 - x0, y1 - y0), sizes);
            }
        }
        // the focus of the plane: its first subblock may lie further down the stack (a
        // plane missing in a stitched scene), its planes above taken off
        let start = *info.dim_starts.get("Z").unwrap_or(&0);
        let below = (*s.plane.get("Z").unwrap_or(&start) - start) as f64;
        let focus = focus_from_tags(&tags).and_then(|f| {
            if below == 0.0 {
                return Some(f);
            }
            let (_, step) = sizes.iter().find(|(a, _)| *a == 'z')?;
            let step = units::to(*step, f.unit)?.value;
            Some(Quantity { value: f.value - below * step, unit: f.unit })
        });
        if let Some(z) = focus.filter(|_| !position.is_empty()) {
            position.push(('z', z));
        }
        (position, tags)
    }

    /// Where each timepoint's first plane lies (issue #40, point 6): `metadata(r)`'s
    /// position per timepoint, over (t, c, z) with c and z of size 1. None for an image
    /// without a position, or whose timepoints all lie at it. Reads one subblock's tags
    /// per timepoint.
    pub fn plane_positions(&self, r: usize) -> Option<PlanePositions> {
        let rd = &self.readables[r];
        let md = self.metadata(r);
        if md.position.is_empty() {
            return None;
        }
        let sizes = self.views[rd.view].xml.as_ref().map(|x| x.pixel_sizes()).unwrap_or_default();
        // as the first timepoint was placed: by its stage tags, or by the scene
        let first = rd.first?;
        let staged = !self.plane_position(rd, first, rd.origin, &sizes, Some(false)).0.is_empty();
        let timepoints: Vec<Vec<(char, Quantity)>> = rd.timepoints.iter().map(|found| match *found {
            None => Vec::new(),
            Some((src, _)) if src == first => md.position.clone(),
            Some((src, origin)) => self.plane_position(rd, src, origin, &sizes, Some(!staged)).0,
        }).collect();
        PlanePositions::per_timepoint(&md.position, &timepoints)
            .map(|p| PlanePositions { coordinate_system: md.coordinate_system, ..p })
    }

    /// `canvas(**key)`: every full-resolution subblock of the main file with these
    /// values of the key dimensions, on one canvas; a new readable id.
    pub fn canvas(&mut self, key: &[(String, i32)]) -> Result<usize> {
        let info = &self.views[0];
        let start = |d: &str| *info.dim_starts.get(d).unwrap_or(&0);
        let chosen: Vec<Entry> = info.level0.iter().filter(|e| key.iter().all(|(k, v)| {
            let d = KEY_DIMS.iter().find(|(name, _)| name == k).map(|(_, d)| *d).unwrap_or("");
            *e.plane.get(d).unwrap_or(&start(d)) == *v
        })).cloned().collect();
        if chosen.is_empty() {
            return Err(Error::new(ErrorKind::Malformed, format!("canvas: no subblocks with {key:?}")));
        }
        let mut b = Builder { path: &self.path.clone(), base_name: String::new(), sources: std::mem::take(&mut self.sources),
                              readables: std::mem::take(&mut self.readables), view: 0 };
        let r = b.readable(&self.views[0], &chosen, None, None, None, false, false);
        self.sources = b.sources;
        self.readables = b.readables;
        self.offsets.resize_with(self.sources.len(), OnceLock::new);
        r
    }
}

/// `first_pixel_position`: the stage position of the centre of the image's first
/// pixel, from `centre`, the stage position of the centre of the field (x, y, width,
/// height in the file's pixel coordinates).
fn first_pixel_position(origin: (i64, i64), centre: &[(char, Quantity)], field: (i32, i32, i32, i32),
                        sizes: &[(char, Quantity)]) -> Vec<(char, Quantity)> {
    let mut out = Vec::new();
    for (axis, q) in centre {
        let Some((_, size)) = sizes.iter().find(|(a, _)| a == axis) else { continue };
        let Some(step) = units::to(*size, q.unit).map(|s| s.value) else { continue };
        let (start, extent, o) = match axis {
            'x' => (field.0, field.2, origin.0),
            _ => (field.1, field.3, origin.1),
        };
        let offset = q.value - (start as f64 + extent as f64 / 2.0) * step;
        out.push((*axis, Quantity { value: offset + (o as f64 + 0.5) * step, unit: q.unit }));
    }
    out
}

/// A subblock's tags: (tag, text), in order.
type Tags = Vec<(String, String)>;

struct OpenedView {
    images: Vec<CziImage>,
    damage: Option<Damage>,
    plate: Option<PlateModel>,
    mosaic_series: Vec<(i32, usize)>,
    levels: Vec<&'static str>,
    attachments: Vec<structure::Attachment>,
}

#[allow(clippy::too_many_arguments)]
fn open_view(file: &File, b: &mut Builder, views: &mut Vec<ViewInfo>, base: u64, len: u64, mosaic: bool,
             plates: bool, embedded: bool, warnings: &mut Vec<String>) -> Result<OpenedView> {
    let view = View { f: file, base, len };
    let st = structure::open_view(&view)?;
    let any0 = st.entries.iter().any(|e| e.level0);
    let level0: Vec<Entry> = st.entries.iter().filter(|e| !any0 || e.level0).cloned().collect();
    let pyramid: Vec<Entry> = if any0 { st.entries.iter().filter(|e| !e.level0).cloned().collect() } else { Vec::new() };
    if let Some(d) = &st.damage {
        warnings.push(damage_warning(b.path, d, level0.len()));
    }
    let (dim_starts, dim_sizes) = dims_of(&level0);
    let xml = Xml::read(&view);
    views.push(ViewInfo { base, len, xml, dim_starts: dim_starts.clone(), dim_sizes: dim_sizes.clone(), level0: level0.clone() });
    let info_idx = views.len() - 1;
    b.view = info_idx;
    // series -> its tiles
    let mut per_series: Vec<(i32, BTreeSet<i32>)> = Vec::new();
    for e in &level0 {
        match per_series.iter_mut().find(|(s, _)| *s == e.series) {
            Some(slot) => {
                slot.1.insert(e.mosaic);
            }
            None => per_series.push((e.series, [e.mosaic].into_iter().collect())),
        }
    }
    let tiled = per_series.iter().any(|(_, m)| m.len() > 1);
    let mut mosaic_series = Vec::new();
    if tiled && !mosaic {
        for (s, marks) in &per_series {
            if marks.len() > 1 {
                let zooms: BTreeSet<u64> = if st.damage.is_some() { BTreeSet::new() } else {
                    pyramid.iter().filter(|e| e.series == *s && e.width != 0)
                        .map(|e| round6(e.stored_width as f64 / e.width as f64).to_bits()).collect()
                };
                mosaic_series.push((*s, 1 + zooms.len()));
            }
        }
    }
    let mut levels: Vec<&'static str> = if tiled && !mosaic { vec!["tile"] } else { Vec::new() };
    for (name, d) in KEY_DIMS {
        if *dim_sizes.get(d).unwrap_or(&1) > 1 {
            levels.push(name);
        }
    }
    let key_of = |e: &Entry| -> Vec<i64> {
        let mut v = vec![e.series as i64];
        for l in &levels {
            if *l == "tile" {
                v.push(e.mosaic.max(0) as i64);
            } else {
                let d = KEY_DIMS.iter().find(|(n, _)| n == l).unwrap().1;
                v.push(*e.plane.get(d).unwrap_or(&dim_starts[d]) as i64);
            }
        }
        v
    };
    let mut groups: BTreeMap<Vec<i64>, Vec<Entry>> = BTreeMap::new();
    for e in &level0 {
        groups.entry(key_of(e)).or_default().push(e.clone());
    }
    let with_levels = !levels.contains(&"tile") && !pyramid.is_empty() && st.damage.is_none();
    // a plate (opt-in): scenes become wells and fields, in well order
    let (well_field, plate) = if plates { plate_map(views[info_idx].xml.as_ref(), &groups) } else { (None, None) };
    let mut order: Vec<Vec<i64>> = groups.keys().cloned().collect();
    if let Some(wf) = &well_field {
        order.sort_by(|a, b| (wf[&a[0]], &a[1..]).cmp(&(wf[&b[0]], &b[1..])));
    }
    let mut images = Vec::new();
    for values in order {
        let members = &groups[&values];
        let (key, shown): (Index, Vec<(String, String)>) = match &well_field {
            Some(wf) => {
                let (well, field) = wf[&values[0]];
                let mut key = vec![("plate", 0), ("acquisition", 0), ("well", well), ("field", field)];
                key.extend(levels.iter().copied().zip(values[1..].iter().copied()));
                let wells = &plate.as_ref().unwrap().wells;
                let mut shown = vec![("well".to_string(), wells[well as usize].2.clone()), ("field".to_string(), field.to_string())];
                shown.extend(levels.iter().zip(values[1..].iter()).map(|(k, v)| (k.to_string(), v.to_string())));
                (key, shown)
            }
            None => {
                let names = std::iter::once("series").chain(levels.iter().copied());
                let key: Index = names.zip(values.iter().copied()).collect();
                let shown = key.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
                (key, shown)
            }
        };
        let name = format!("{} {}", b.base_name,
                           shown.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(" "));
        let mixed = members.iter().map(|s| s.pixel_type).collect::<BTreeSet<_>>().len() > 1;
        let mut image = CziImage { name: name.clone(), index: key.clone(), own_name: None, label: None, levels: Vec::new(),
                                   parts: Vec::new(), part_order: Vec::new(), attachment: embedded };
        let info = &views[info_idx];
        if mixed {
            mixed_parts(b, info, members, &name, &key, &mut image, embedded)?;
        } else {
            // a box per plane only where no resolution levels are built from one box
            let r = b.readable(info, members, None, None, None, embedded, !with_levels)?;
            image.levels.push(r);
            if with_levels {
                let lv = resolution_levels(b, info, r, &pyramid, &values, &levels, &dim_starts, embedded)?;
                image.levels.extend(lv);
            }
        }
        images.push(image);
    }
    let scenes: BTreeSet<i64> = images.iter().filter_map(|im| im.index.iter().find(|(k, _)| *k == "series").map(|(_, v)| *v)).collect();
    if scenes.len() > 1 {
        let named = views[info_idx].xml.as_ref().map(|x| x.scene_names()).unwrap_or_default();
        for im in &mut images {
            let s = im.index.iter().find(|(k, _)| *k == "series").map(|(_, v)| *v);
            im.label = s.and_then(|s| named.iter().find(|(k, _)| *k == s).map(|(_, n)| n.clone()));
        }
    }
    Ok(OpenedView { images, damage: st.damage, plate, mosaic_series, levels, attachments: st.attachments })
}

type WellField = HashMap<i64, (i64, i64)>;

fn plate_map(xml: Option<&Xml>, groups: &BTreeMap<Vec<i64>, Vec<Entry>>) -> (Option<WellField>, Option<PlateModel>) {
    let Some((rows, columns, layout)) = xml.and_then(|x| x.plate_layout()) else { return (None, None) };
    let scenes: BTreeSet<i64> = groups.keys().map(|v| v[0]).collect();
    let find = |s: i64| layout.iter().find(|(k, _)| *k == s).map(|(_, v)| v.clone());
    if scenes.iter().any(|&s| find(s).is_none()) {
        return (None, None);
    }
    let mut names: Vec<((i64, i64), String)> = Vec::new();
    for &s in &scenes {
        let (row, column, name) = find(s).unwrap();
        if !names.iter().any(|(p, _)| *p == (row, column)) {
            let shown = if name.is_empty() { format!("{}{}", row_label(row), column + 1) } else { name };
            names.push(((row, column), shown));
        }
    }
    let mut wells: Vec<(i64, i64)> = scenes.iter().map(|&s| { let (r, c, _) = find(s).unwrap(); (r, c) }).collect();
    wells.sort();
    wells.dedup();
    let mut well_field = HashMap::new();
    let mut fields: HashMap<(i64, i64), i64> = HashMap::new();
    for &s in &scenes {
        let (r, c, _) = find(s).unwrap();
        let n = wells.iter().position(|&w| w == (r, c)).unwrap() as i64;
        let f = fields.entry((r, c)).or_insert(0);
        well_field.insert(s, (n, *f));
        *f += 1;
    }
    let plate = PlateModel {
        rows, columns,
        wells: wells.iter().map(|&(r, c)| (r, c, names.iter().find(|(p, _)| *p == (r, c)).unwrap().1.clone())).collect(),
    };
    (Some(well_field), Some(plate))
}

fn mixed_parts(b: &mut Builder, info: &ViewInfo, members: &[Entry], name: &str, key: &[(&'static str, i64)],
               image: &mut CziImage, embedded: bool) -> Result<()> {
    let p = b.path.display().to_string();
    let c_of = |s: &Entry| *s.plane.get("C").unwrap_or(info.dim_starts.get("C").unwrap_or(&0));
    let mut by_channel: BTreeMap<i32, BTreeSet<i32>> = BTreeMap::new();
    for s in members {
        by_channel.entry(c_of(s)).or_default().insert(s.pixel_type);
    }
    if by_channel.values().any(|t| t.len() > 1) {
        return Err(Error::new(ErrorKind::Unsupported, format!("{p:?}: a CZI channel with several pixel types")));
    }
    let types: BTreeSet<i32> = by_channel.values().flatten().copied().collect();
    let samples: BTreeSet<usize> = types.iter().filter_map(|&t| pixel_type(t).map(|x| x.1)).collect();
    if types.iter().any(|&t| pixel_type(t).is_none()) || samples.len() > 1 {
        return Err(Error::new(ErrorKind::Unsupported, format!(
            "{p:?}: CZI channels mix pixel types {types:?} of different samples (grey and colour)")));
    }
    // pixel type -> its channels, in order of each type's first channel
    let mut groups: Vec<(i32, Vec<i32>)> = Vec::new();
    for (&c, ts) in &by_channel {
        let t = *ts.iter().next().unwrap();
        match groups.iter_mut().find(|(x, _)| *x == t) {
            Some(g) => g.1.push(c),
            None => groups.push((t, vec![c])),
        }
    }
    groups.sort_by_key(|g| g.1[0]);
    let mut order: Vec<(i32, usize, usize)> = Vec::new();
    for (k, (_, channels)) in groups.iter().enumerate() {
        let chosen: Vec<Entry> = members.iter().filter(|s| channels.contains(&c_of(s))).cloned().collect();
        let r = b.readable(info, &chosen, None, Some(channels.clone()), None, embedded, true)?;
        let mut part_key = key.to_vec();
        part_key.push(("part", k as i64));
        image.parts.push((r, format!("{name} part {k}"), part_key));
        for (j, &c) in channels.iter().enumerate() {
            order.push((c, k, j));
        }
    }
    order.sort();
    image.part_order = order.into_iter().map(|(_, k, j)| (k, j)).collect();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn resolution_levels(b: &mut Builder, info: &ViewInfo, base: usize, pyramid: &[Entry], values: &[i64],
                     levels: &[&'static str], dim_starts: &BTreeMap<String, i32>, embedded: bool) -> Result<Vec<usize>> {
    let key_of = |e: &Entry| -> Vec<i64> {
        let mut v = vec![e.series as i64];
        for l in levels {
            let d = KEY_DIMS.iter().find(|(n, _)| n == l).unwrap().1;
            v.push(*e.plane.get(d).unwrap_or(&dim_starts[d]) as i64);
        }
        v
    };
    let mine: Vec<&Entry> = pyramid.iter().filter(|e| key_of(e) == values).collect();
    if mine.is_empty() {
        return Ok(Vec::new());
    }
    let (x0, y0) = b.readables[base].origin;
    let shape = &b.readables[base].level.shape;
    let (ny, nx) = (shape[3] as f64, shape[4] as f64);
    let mut by_zoom: Vec<(f64, Vec<&Entry>)> = Vec::new();
    for e in mine {
        let z = round6(e.stored_width as f64 / e.width as f64);
        match by_zoom.iter_mut().find(|(k, _)| *k == z) {
            Some(slot) => slot.1.push(e),
            None => by_zoom.push((z, vec![e])),
        }
    }
    by_zoom.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let mut out = Vec::new();
    for (zoom, entries) in by_zoom {
        let ox = (x0 as f64 * zoom).floor() as i64;
        let oy = (y0 as f64 * zoom).floor() as i64;
        let placed: Vec<Entry> = entries.iter().map(|e| {
            let mut p = (*e).clone();
            p.x = (ox + ((e.x as i64 - x0) as f64 * zoom).floor() as i64) as i32;
            p.y = (oy + ((e.y as i64 - y0) as f64 * zoom).floor() as i64) as i32;
            p.width = e.stored_width;
            p.height = e.stored_height;
            p
        }).collect();
        let bx = (ox, oy, ox + (nx * zoom) as i64, oy + (ny * zoom) as i64);
        out.push(b.readable(info, &placed, Some(bx), None, Some(zoom), embedded, false)?);
    }
    Ok(out)
}
