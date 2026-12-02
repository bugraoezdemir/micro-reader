//! A Micro-Manager image-per-file acquisition as micro-reader's images, made in Rust
//! (Workplan MR56; the Python backend `micromanager` is the reference and its docstring
//! the rules): one image per stage position, and each image's metadata --
//! `metadata.txt` wins, the first plane TIFF's own Micro-Manager metadata fills gaps, a
//! disagreement warns: x / y `PixelSize_um` / `PixelSizeUm`, z `z-step_um`, t the planes'
//! `ElapsedTime-ms` before the Summary's interval, the first plane's stage coordinates,
//! channel names and colours from `ChNames` / `ChColors`. The planes are opened by the
//! acquisition's `PlaneSet`, which also plans the reads.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::serde_json::{Map, Value};
use super::{open as open_acquisition, py_str, Acquisition, DISPLAY};
use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::parts;
use crate::text::{self, fmt_g, float_repr, quoted, repr};
use crate::tiff::fileset::PlaneSet;
use crate::tiff::meta;
use crate::tiff::structure::{self, Reader};
use crate::units::quantity_of;
use crate::value::MV;

/// Members open at once (`_fileset.OPEN_MEMBERS`).
pub const OPEN_MEMBERS: usize = 32;
/// Relative tolerance when metadata.txt and a plane's TIFF give one value.
const TOLERANCE: f64 = 1e-6;
/// A time step by the planes' stamps that differs from the declared interval by more
/// than this share is said.
const STAMP_TOLERANCE: f64 = 0.05;

/// One stage position's image.
#[derive(Debug, Clone)]
pub struct MmImage {
    pub name: String,
    /// the position (index `series`)
    pub series: usize,
    pub label: String,
    /// `_naming`: the acquisition's name for one position
    pub own_name: Option<String>,
    /// (t, c, z) -> its plane file
    pub planes: Vec<((usize, usize, usize), PathBuf)>,
}

/// One image's metadata, as `_MMImage._read_metadata` makes it.
#[derive(Debug, Clone, Default)]
pub struct MmMetadata {
    pub pixel_sizes: Vec<(char, Quantity)>,
    pub stage_position: Vec<(char, Quantity)>,
    /// (name, colour '#RRGGBB')
    pub channels: Vec<(Option<String>, Option<String>)>,
    pub warnings: Vec<(&'static str, String)>,
}

/// An acquisition opened.
pub struct MmFiles {
    pub path: PathBuf,
    pub acquisition: Acquisition,
    pub images: Vec<MmImage>,
    pub dtype: String,
    pub unit: Option<(u64, u64)>,
    pub shape_yx: (u64, u64),
    /// the planes: opened, checked and planned here
    pub plane_set: Arc<PlaneSet>,
    /// the other positions' metadata.txt and display_and_comments.txt
    pub side_files: Vec<PathBuf>,
    meta: HashMap<usize, usize>,
}

/// `_unwrap`: a 2.0-beta property value (`{"PropVal": v, ...}`) -> v.
fn unwrap(v: Option<&Value>) -> Option<&Value> {
    match v {
        Some(Value::Object(o)) if o.contains_key("PropVal") => o.get("PropVal"),
        other => other,
    }
}

/// `_number`: an int or float (not a bool) as a float.
fn number(v: Option<&Value>) -> Option<f64> {
    match unwrap(v) {
        Some(Value::Number(n)) => n.as_f64(),
        _ => None,
    }
}

/// `_positive`: `_number` above 0.
fn positive(v: Option<&Value>) -> Option<f64> {
    number(v).filter(|x| *x > 0.0)
}

fn differ(a: f64, b: f64) -> bool {
    (a - b).abs() > TOLERANCE * a.abs().max(b.abs()).max(1.0)
}

/// `_argb`: a Java ARGB colour int -> '#RRGGBB'.
fn argb(v: &Value) -> Option<String> {
    let Value::Number(n) = v else { return None };
    let v = match (n.as_i64(), n.as_u64()) {
        (Some(i), _) => i as u64,
        (None, Some(u)) => u,
        _ => return None,
    } & 0xFFFF_FFFF;
    Some(format!("#{:02X}{:02X}{:02X}", (v >> 16) & 255, (v >> 8) & 255, v & 255))
}

/// JSON text as Python's `json.loads` reads it (NaN / Infinity as null).
fn loads(text: &str) -> Option<Value> {
    super::serde_json::from_str(&super::without_non_finite(text)).ok()
}

/// `_tiff_info_rust`: a plane TIFF's own Micro-Manager metadata: the ImageJ `Info` JSON,
/// else tag 51123 (JSON of the bytes up to the first NUL, cp1252); {} without either.
fn tiff_info(path: &Path) -> Result<Map<String, Value>> {
    let s = structure::open(path)?;
    let f = std::fs::File::open(path).map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", quoted(path))))?;
    let len = f.metadata().map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", quoted(path))))?.len();
    let r = Reader::new(&f, len, s.header);
    let Some(first) = s.ifds.first() else { return Ok(Map::new()) };
    let ij = meta::ij_metadata_tag(&r, first);
    let mm: Option<Value> = meta::raw_tag(&r, first, 51123).and_then(|b| {
        let end = b.iter().position(|&x| x == 0).unwrap_or(b.len());
        text::cp1252(&b[..end]).and_then(|t| loads(&t))
    });
    let info: Option<Value> = match ij.as_ref().and_then(|d| d.get("Info")) {
        Some(MV::Str(s)) => Some(Value::String(s.clone())),
        Some(MV::Bytes(b)) => Some(Value::String(String::from_utf8_lossy(b).into_owned())),
        _ => None,
    };
    for value in [info, mm].into_iter().flatten() {
        let value = match value {
            Value::String(s) => match loads(&s) {
                Some(v) => v,
                None => continue,
            },
            v => v,
        };
        if let Value::Object(o) = value {
            return Ok(o.into_iter().map(|(k, v)| {
                let v = unwrap(Some(&v)).cloned().unwrap_or(Value::Null);
                (k, v)
            }).collect());
        }
    }
    Ok(Map::new())
}

impl MmFiles {
    /// The acquisition of the position file `path`; `turbo`: the codecs link libjpeg-turbo.
    pub fn open(path: &Path, turbo: bool) -> Result<MmFiles> {
        let acquisition = open_acquisition(path)?;
        let warned = acquisition.warnings.clone();
        let plane_set = Arc::new(PlaneSet::new(true, OPEN_MEMBERS, HashMap::new(), turbo));
        let first = acquisition.kept.first().and_then(|(_, f)| f.first()).map(|(_, m)| m.path.clone())
            .ok_or_else(|| Error::new(ErrorKind::Malformed, format!("{}: no plane file", quoted(path))))?;
        let (dtype, unit, shape_yx) = plane_set.info(&first, Some(0), 1, None).map_err(|e| e.before(&warned))?;
        let folder = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        let acq_folder = folder.parent().and_then(Path::parent).map(Path::to_path_buf).unwrap_or_default();
        let base = match acquisition.summary.get("Prefix") {
            Some(v) if super::truthy(Some(v)) => py_str(v),
            _ => {
                let b = parts::basename(&acq_folder);
                if b.is_empty() { "micromanager".to_string() } else { b }
            }
        };
        let listed = &acquisition.positions;
        let mut images = Vec::new();
        for (k, planes) in &acquisition.kept {
            let label = listed[*k].0.clone();
            let one = listed.len() == 1;
            images.push(MmImage {
                name: if one { base.clone() } else { format!("{base} {label}") },
                series: *k, label, own_name: one.then(|| base.clone()),
                planes: planes.iter().map(|(key, m)| (*key, m.path.clone())).collect(),
            });
        }
        let mut side_files: Vec<PathBuf> = listed.iter().filter_map(|(_, p)| p.clone()).filter(|p| p != path).collect();
        let mut ignored = Vec::new();
        if let Some(d) = super::find(&acq_folder, DISPLAY, &mut ignored) {
            if !side_files.contains(&d) {
                side_files.push(d);
            }
        }
        let meta = acquisition.meta.iter().enumerate().map(|(i, (k, _))| (*k, i)).collect();
        Ok(MmFiles { path: path.to_path_buf(), acquisition, images, dtype, unit, shape_yx, plane_set, side_files, meta })
    }

    /// The image's sizes (t, c, z).
    pub fn sizes(&self) -> [usize; 3] {
        self.acquisition.sizes
    }

    /// `_MMFile._time_step`: ms, `Interval_ms`, else `CustomIntervals_ms` when its
    /// intervals after the first are all one value.
    fn declared_step(&self) -> Option<f64> {
        let summary = &self.acquisition.summary;
        if let Some(step) = positive(summary.get("Interval_ms")) {
            return Some(step);
        }
        if let Some(Value::Array(custom)) = summary.get("CustomIntervals_ms") {
            if custom.len() > 1 {
                let rest: Vec<Option<f64>> = custom[1..].iter().map(|v| positive(Some(v))).collect();
                if rest.iter().all(|v| v.is_some()) {
                    let first = rest[0].unwrap();
                    // a set of floats: one value (Python's == on floats)
                    if rest.iter().all(|v| v.unwrap() == first) {
                        return Some(first);
                    }
                }
            }
        }
        None
    }

    /// `_MMImage._elapsed_step`: ms between the first and last frame's `ElapsedTime-ms`.
    fn elapsed_step(entries: &[((i64, i64, i64), Map<String, Value>)]) -> Option<f64> {
        let first = entries.iter().map(|(k, _)| *k).min()?;
        let last = entries.iter().map(|(k, _)| *k).filter(|k| (k.1, k.2) == (first.1, first.2)).max().unwrap_or(first);
        if last.0 == first.0 {
            return None;
        }
        let at = |key| entries.iter().rev().find(|(k, _)| *k == key).map(|(_, m)| m);
        let time = |key| match unwrap(at(key)?.get("ElapsedTime-ms")) {
            Some(Value::Number(n)) => n.as_f64(),
            _ => None,
        };
        let (a, b) = (time(first)?, time(last)?);
        if b <= a {
            return None;
        }
        Some((b - a) / (last.0 - first.0) as f64)
    }

    /// `_MMFile._channels`.
    fn channels(&self) -> Vec<(Option<String>, Option<String>)> {
        let summary = &self.acquisition.summary;
        let names: &[Value] = match summary.get("ChNames") {
            Some(Value::Array(a)) => a,
            _ => &[],
        };
        let colors: &[Value] = match summary.get("ChColors") {
            Some(Value::Array(a)) if a.len() == names.len() => a,
            _ => &[],
        };
        let mut out: Vec<(Option<String>, Option<String>)> = (0..self.acquisition.sizes[1]).map(|c| {
            let name = names.get(c).filter(|v| !matches!(v, Value::Null) && v.as_str() != Some("")).map(py_str);
            (name, colors.get(c).and_then(argb))
        }).collect();
        // `without_placeholder_white`
        if out.len() > 1 && out.iter().all(|(_, c)| c.as_deref().is_some_and(|c| c.eq_ignore_ascii_case("#FFFFFF"))) {
            for c in &mut out {
                c.1 = None;
            }
        }
        out
    }

    /// `_MMImage._read_metadata` of image `k`.
    pub fn metadata(&self, k: usize) -> Result<MmMetadata> {
        let img = self.images.get(k).ok_or_else(|| Error::new(ErrorKind::Malformed, format!("no image {k}")))?;
        let summary = &self.acquisition.summary;
        let [nt, _, nz] = self.acquisition.sizes;
        let empty = Vec::new();
        let entries = self.meta.get(&img.series).map(|i| &self.acquisition.meta[*i].1).unwrap_or(&empty);
        let first = img.planes.iter().min_by_key(|(key, _)| *key);
        let no_entry = Map::new();
        let listed = first.and_then(|((t, c, z), _)| {
            entries.iter().rev().find(|(key, _)| *key == (*t as i64, *c as i64, *z as i64)).map(|(_, m)| m)
        }).unwrap_or(&no_entry);
        let info = match first {
            Some((_, p)) => tiff_info(p)?,
            None => Map::new(),
        };
        let tif_name = first.map(|(_, p)| parts::basename(p)).unwrap_or_default();
        let mut told: Vec<String> = Vec::new();
        let mut pick = |what: &str, values: &[(&str, Option<f64>)]| -> Option<f64> {
            let found: Vec<(&str, f64)> = values.iter().filter_map(|(s, v)| v.map(|v| (*s, v))).collect();
            let (source, v0) = *found.first()?;
            for (s, v) in &found[1..] {
                if differ(v0, *v) {
                    told.push(format!("{what}: {} in {source}, {} in {s}", float_repr(v0), float_repr(*v)));
                }
            }
            Some(v0)
        };
        let mut out = MmMetadata::default();
        let tif_size = if info.contains_key("PixelSizeUm") { info.get("PixelSizeUm") } else { info.get("PixelSize_um") };
        let xy = pick("pixel size (um)", &[("the Summary", positive(summary.get("PixelSize_um"))),
                                            ("metadata.txt", positive(listed.get("PixelSizeUm"))),
                                            (&tif_name, positive(tif_size))]);
        if let Some(q) = xy.and_then(|v| quantity_of(v, Some("micrometer"), true, None)) {
            out.pixel_sizes.push(('x', q));
            out.pixel_sizes.push(('y', q));
        }
        if let Some(dz) = positive(summary.get("z-step_um")).filter(|_| nz > 1) {
            if let Some(q) = quantity_of(dz, Some("micrometer"), true, None) {
                out.pixel_sizes.push(('z', q));
            }
        }
        let stamped = if nt > 1 { Self::elapsed_step(entries) } else { None };
        let declared = self.declared_step();
        let dt = stamped.or(declared);
        if let (Some(s), Some(d)) = (stamped, declared) {
            if (s - d).abs() > STAMP_TOLERANCE * d {
                told.push(format!("time step (ms): {} by the planes' ElapsedTime-ms, {} asked for in the Summary", fmt_g(s), fmt_g(d)));
            }
        }
        if let Some(q) = dt.filter(|_| nt > 1).and_then(|v| quantity_of(v, Some("millisecond"), true, None)) {
            out.pixel_sizes.push(('t', q));
        }
        for axis in ['x', 'y', 'z'] {
            let key = format!("{}PositionUm", axis.to_ascii_uppercase());
            let mut pick = |what: &str, values: &[(&str, Option<f64>)]| -> Option<f64> {
                let found: Vec<(&str, f64)> = values.iter().filter_map(|(s, v)| v.map(|v| (*s, v))).collect();
                let (source, v0) = *found.first()?;
                for (s, v) in &found[1..] {
                    if differ(v0, *v) {
                        told.push(format!("{what}: {} in {source}, {} in {s}", float_repr(v0), float_repr(*v)));
                    }
                }
                Some(v0)
            };
            let v = pick(&format!("stage {axis} (um)"), &[("metadata.txt", number(listed.get(&key))),
                                                          (&tif_name, number(info.get(&key)))]);
            if let Some(q) = v.and_then(|v| quantity_of(v, Some("micrometer"), false, None)) {
                out.stage_position.push((axis, q));
            }
        }
        if !told.is_empty() {
            out.warnings.push(("composite", format!("{} ({}): {}: using the first", quoted(&self.path), repr(&img.name), told.join("; "))));
        }
        out.channels = self.channels();
        Ok(out)
    }
}
