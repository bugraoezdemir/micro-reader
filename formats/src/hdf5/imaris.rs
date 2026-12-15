//! Imaris (.ims) as micro-reader's `ims` backend reads it (backends/ims.py; Workplan MR5 /
//! MR56: the model in Rust):
//!
//! ```text
//! /DataSet/ResolutionLevel r/TimePoint t/Channel c/Data      3-D (z, y, x), chunked
//! /DataSet/ResolutionLevel r/TimePoint t/Channel c  .attrs   ImageSizeZ / Y / X
//! ```
//!
//! One image, axes `tczyx`, cropped to the `ImageSize` attributes (Imaris pads every
//! dataset to whole chunks); every resolution level in its pyramid. A time point /
//! channel part of a multi-file set that is missing reads as zeros. Metadata from
//! `DataSetInfo`: the extent's pixel sizes and the first pixel's x and y (system
//! `stage`), the time points' mean step, each channel's name, colour and wavelengths.
//! An HDF5 file of another layout is refused naming the backend that reads it.

use super::models::{attr_text, classify, dataset_of, iso_micros, Image, Source};
use super::tree::{Node, Tree};
use crate::error::{Error, ErrorKind, Result};
use crate::model::{Channel, Metadata, Quantity};
use crate::text::{fmt_g, repr};
use crate::units::{quantity, quantity_of};

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

/// Time points whose largest gap is more than this many times their smallest are uneven.
const UNEVEN: f64 = 1.1;

/// Python's `str(np.dtype(numpy))`.
pub fn dtype_str(numpy: &str) -> String {
    let little = !numpy.starts_with('>');
    let t = numpy.trim_start_matches(['<', '>', '=', '|']);
    let (k, n) = t.split_at(1.min(t.len()));
    let bytes: u32 = n.parse().unwrap_or(0);
    let named = match k {
        "u" => format!("uint{}", bytes * 8),
        "i" => format!("int{}", bytes * 8),
        "f" => format!("float{}", bytes * 8),
        "b" => "bool".into(),
        "c" => format!("complex{}", bytes * 8),
        _ => return numpy.to_string(),
    };
    if little || bytes == 1 { named } else { numpy.to_string() }
}

/// `_numbered`: the indices of `'{prefix} {n}'` members, which must be 0..n-1.
fn numbered(tree: &Tree, group: &Node, prefix: &str) -> Result<Vec<u64>> {
    let mut found: Vec<u64> = tree.keys(group).iter().filter_map(|k| {
        let rest = k.strip_prefix(prefix)?.strip_prefix(' ')?;
        (!rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit())).then(|| rest.parse().ok()).flatten()
    }).collect();
    found.sort();
    if found.is_empty() || found.iter().enumerate().any(|(k, v)| *v != k as u64) {
        let listed: Vec<String> = found.iter().map(|v| v.to_string()).collect();
        return Err(unsupported(format!("Imaris file with {prefix} groups [{}]", listed.join(", "))));
    }
    Ok(found)
}

/// `_link_target`: where `TimePoint t / Channel c` (or its Data) links to, for messages.
fn link_target(tree: &Tree, group: &Node, t: u64, c: u64) -> String {
    for name in [format!("TimePoint {t}/Channel {c}"), format!("TimePoint {t}/Channel {c}/Data")] {
        let (parent, last) = name.rsplit_once('/').unwrap();
        if let Some(p) = tree.get(group, parent) {
            if let Some(l) = tree.link(&p, last) {
                if l.kind == "external" {
                    return l.file;
                }
            }
        }
    }
    format!("TimePoint {t}/Channel {c}")
}

/// `_image_size`: the real (z, y, x) of a Data dataset (its group's ImageSize attributes).
fn image_size(tree: &Tree, ds: &Node, stored: &[u64]) -> Vec<u64> {
    let parent = tree.parent(ds);
    ["Z", "Y", "X"].iter().zip(stored).map(|(axis, &s)| {
        let size = parent.as_ref().and_then(|p| attr_text(tree, p, &format!("ImageSize{axis}")))
            .and_then(|t| crate::value::py_int(&t));
        match size {
            Some(v) if v > 0 && (v as u64) <= s => v as u64,
            _ => s,
        }
    }).collect()
}

/// A level: its image and its (t, c) parts missing.
struct Level {
    image: Image,
    missing: Vec<(u64, u64)>,
    channel_ids: Vec<u64>,
    group: Node,
}

fn level(tree: &Tree, path: &str, r: u64, index: Vec<(&'static str, i64)>) -> Result<Level> {
    let root = tree.root();
    let base = format!("DataSet/ResolutionLevel {r}");
    let group = tree.get(&root, &base).ok_or_else(|| unsupported(format!("{}: HDF5 file without Imaris {}", repr(path), repr(&base))))?;
    let times = numbered(tree, &group, "TimePoint")?;
    let first_t = tree.get(&group, &format!("TimePoint {}", times[0]))
        .ok_or_else(|| unsupported("Imaris file with TimePoint groups []"))?;
    let channels = numbered(tree, &first_t, "Channel")?;
    let mut cells: Vec<Vec<Option<Node>>> = Vec::new();
    let mut missing = Vec::new();
    for (ti, t) in times.iter().enumerate() {
        let mut row = Vec::new();
        for (ci, c) in channels.iter().enumerate() {
            let ds = tree.get(&group, &format!("TimePoint {t}/Channel {c}/Data")).filter(|n| tree.is_dataset(n));
            if ds.is_none() {
                missing.push((ti as u64, ci as u64));
            }
            row.push(ds);
        }
        cells.push(row);
    }
    let all: Vec<&Node> = cells.iter().flatten().flatten().collect();
    if all.is_empty() {
        return Err(corrupt(format!("{}: none of its Imaris data is there (missing parts, e.g. {})", repr(path),
                                   repr(&link_target(tree, &group, times[0], channels[0])))));
    }
    let mut sizes: Vec<Vec<u64>> = Vec::new();
    let mut dtypes: Vec<String> = Vec::new();
    let mut chunks = None;
    for (k, n) in all.iter().enumerate() {
        let (shape, dtype, c) = dataset_of(tree, n).ok_or_else(|| corrupt(format!("{}: an Imaris Data is no dataset", repr(path))))?;
        if k == 0 {
            chunks = c;
        }
        let s = image_size(tree, n, &shape);
        if !sizes.contains(&s) {
            sizes.push(s);
        }
        let d = dtype_str(&format!("={}", dtype.trim_start_matches(['<', '>', '=', '|'])));
        if !dtypes.contains(&d) {
            dtypes.push(d);
        }
    }
    if sizes.len() != 1 || dtypes.len() != 1 {
        let s: Vec<String> = sizes.iter().map(|v| format!("({})", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", "))).collect();
        let d: Vec<String> = dtypes.iter().map(|v| format!("dtype('{v}')")).collect();
        return Err(unsupported(format!("{}: channels / time points differ in size {{{}}} or type {{{}}}", repr(path),
                                       s.join(", "), d.join(", "))));
    }
    let (first, _, _) = dataset_of(tree, all[0]).unwrap();
    let numpy = {
        let (_, d, _) = dataset_of(tree, all[0]).unwrap();
        format!("={}", d.trim_start_matches(['<', '>', '=', '|']))
    };
    let _ = first;
    let mut shape = vec![times.len() as u64, channels.len() as u64];
    shape.extend(&sizes[0]);
    // DataSetInfo/Image Name: the image's own name; a path or Imaris's placeholder is none
    let own = tree.get(&root, "DataSetInfo/Image").and_then(|i| attr_text(tree, &i, "Name"))
        .filter(|n| !n.is_empty() && !n.contains('/') && !n.contains('\\') && n != "(name not specified)");
    let name = std::path::Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let image = Image {
        axes: "tczyx".into(), shape, dtype: numpy, name, own_name: own, label: None, index,
        read_unit: chunks.map(|c| [1, 1].into_iter().chain(c).collect()), source: Source::Grid { cells },
        metadata: None, pyramid: Vec::new(), listed: true, notes: Vec::new(), edge: None,
    };
    Ok(Level { image, missing, channel_ids: channels, group })
}

/// `_extent`: (pixel sizes, position of the first pixel's centre in x and y).
/// Values by axis (pixel sizes, positions).
pub type ByAxis = Vec<(char, Quantity)>;

/// `_extent`.
pub fn extent(tree: &Tree, shape: &[u64]) -> (ByAxis, ByAxis) {
    let root = tree.root();
    let image = tree.get(&root, "DataSetInfo/Image");
    let text = |k: &str| image.as_ref().and_then(|i| attr_text(tree, i, k));
    let unit = text("Unit").filter(|u| !u.is_empty()).unwrap_or_else(|| "um".into());
    let (nz, ny, nx) = (shape[2], shape[3], shape[4]);
    let (mut sizes, mut position) = (Vec::new(), Vec::new());
    for (k, (axis, n)) in [('x', nx), ('y', ny), ('z', nz)].into_iter().enumerate() {
        if axis == 'z' && n <= 1 {
            continue;                    // one plane: Imaris writes a made-up z extent
        }
        let lo = quantity(text(&format!("ExtMin{k}")).as_deref(), Some(&unit), false, None);
        let hi = quantity(text(&format!("ExtMax{k}")).as_deref(), Some(&unit), false, None);
        let (Some(lo), Some(hi)) = (lo, hi) else { continue };
        let Some(size) = quantity_of((hi.value - lo.value) / n as f64, Some(lo.unit), true, None) else { continue };
        sizes.push((axis, size));
        if axis != 'z' {
            position.push((axis, Quantity { value: lo.value + size.value / 2.0, unit: lo.unit }));
        }
    }
    (sizes, position)
}

/// `_metadata` of level 0 (`shape`: its tczyx shape): None without DataSetInfo; the
/// warning of unevenly spaced time points.
fn metadata(tree: &Tree, path: &str, shape: &[u64], channel_ids: &[u64], warnings: &mut Vec<(&'static str, String)>)
            -> Option<Metadata> {
    let root = tree.root();
    let info = tree.get(&root, "DataSetInfo")?;
    let (mut sizes, position) = extent(tree, shape);
    let mut times = Vec::new();
    if let Some(ti) = tree.get(&info, "TimeInfo") {
        let n = tree.object(&ti).map(|o| o.attrs.len()).unwrap_or(0);
        for k in 1..=n {
            let Some(t) = attr_text(tree, &ti, &format!("TimePoint{k}")) else { break };
            match iso_micros(&t) {
                Some(s) => times.push(s),
                None => {
                    times.clear();
                    break;
                }
            }
        }
    }
    if times.len() > 1 && shape[0] > 1 {
        // timedelta.total_seconds(): whole microseconds / 10**6
        let secs = |d: i64| d as f64 / 1e6;
        let step = secs(times[times.len() - 1] - times[0]) / (times.len() - 1) as f64;
        if let Some(q) = quantity_of(step, Some("second"), true, None) {
            sizes.push(('t', q));
            let gaps: Vec<f64> = times.windows(2).map(|w| secs(w[1] - w[0])).collect();
            let lo = gaps.iter().cloned().fold(f64::INFINITY, f64::min);
            let hi = gaps.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            if lo <= 0.0 || hi > UNEVEN * lo {
                warnings.push(("user", format!(
                    "{}: the time points are unevenly spaced ({} s to {} s apart): the t step is their mean, {} s, and \
                     no one step describes the series", repr(path), fmt_g(lo), fmt_g(hi), fmt_g(q.value))));
            }
        }
    }
    let mut channels: Vec<Channel> = channel_ids.iter().map(|c| {
        let node = tree.get(&info, &format!("Channel {c}"));
        let text = |k: &str| node.as_ref().and_then(|n| attr_text(tree, n, k));
        let name = text("Name").filter(|n| !n.is_empty() && n != "(name not specified)");
        let rgb: Vec<String> = text("Color").unwrap_or_default().split_whitespace().map(str::to_string).collect();
        let color = if rgb.len() >= 3 {
            let v: Option<Vec<f64>> = rgb[..3].iter().map(|x| crate::value::py_float(x)).collect();
            v.map(|v| {
                let round = |x: f64| x.round_ties_even() as i64;
                let (mut r, mut g, mut b) = (round(v[0]), round(v[1]), round(v[2]));
                if r.max(g).max(b) <= 1 {
                    (r, g, b) = (round(v[0] * 255.0), round(v[1] * 255.0), round(v[2] * 255.0));
                }
                format!("#{:02X}{:02X}{:02X}", r & 255, g & 255, b & 255)
            })
        } else {
            None
        };
        let nm = |k: &str| quantity(text(k).as_deref(), Some("nanometer"), true, None);
        Channel { name, color, emission: nm("LSMEmissionWavelength"), excitation: nm("LSMExcitationWavelength"),
                  ..Default::default() }
    }).collect();
    // without_placeholder_white
    if channels.len() > 1 && channels.iter().all(|c| c.color.as_deref().unwrap_or("").to_uppercase() == "#FFFFFF") {
        for c in channels.iter_mut() {
            c.color = None;
        }
    }
    let placed = !position.is_empty();
    Some(Metadata { pixel_sizes: sizes, position, channels, coordinate_system: placed.then_some(0), ..Default::default() })
}

/// The HDF5 layouts another backend reads: what the file is, and which backend.
fn other_layout(found: &str) -> Option<(&'static str, &'static str)> {
    Some(match found {
        "bdv" => ("a BigDataViewer HDF5 file", "bdv"),
        "ilastik" => ("an ilastik HDF5 file", "ilastik"),
        "luxendo" => ("a Luxendo HDF5 file", "hdf5"),
        "fiji-hdf5" => ("a Fiji HDF5 file", "hdf5"),
        _ => return None,
    })
}

/// `_hdf5.datasets`: "name shape dtype" of the first datasets, for messages.
fn datasets(tree: &Tree, limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    let _ = tree.visit(&tree.root(), &mut |name, _n, obj| {
        if let Some(ds) = obj.dataset.as_ref() {
            let shape = match &ds.shape {
                Some(s) if s.len() == 1 => format!("({},)", s[0]),
                Some(s) => format!("({})", s.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")),
                None => "None".into(),
            };
            out.push(format!("{name} {shape} {}", dtype_str(&ds.dtype.numpy)));
        }
        out.len() >= limit
    });
    out
}

/// The images of an Imaris file (backend `ims`): its pyramid, level 0 first; the
/// level-0 metadata; whether it is placed; the warnings of opening.
pub fn open(tree: &Tree, path: &str, all_levels: bool, warnings: &mut Vec<(&'static str, String)>)
            -> Result<(Vec<Image>, bool)> {
    let found = classify(tree)?;
    if found != Some("ims") {
        if found == Some("ilastik-project") {
            return Err(unsupported(format!("{} is an ilastik project (.ilp), not an image: open the data it was made from, \
                                            or the files ilastik exported", repr(path))));
        }
        if let Some((what, backend)) = found.and_then(other_layout) {
            return Err(unsupported(format!("{} is {what}, not an Imaris file: the {} backend reads it (backend={}, or no \
                                            backend= to choose by content)", repr(path), repr(backend), repr(backend))));
        }
        let shown = datasets(tree, 8);
        let shown = if shown.is_empty() { "no datasets".to_string() } else { shown.join("; ") };
        return Err(unsupported(format!("{}: an HDF5 file of no layout micro-reader reads (Imaris, ilastik with axistags, \
                                        BigDataViewer, Luxendo, Fiji HDF5): without axistags a dataset does not say what its \
                                        axes are, and micro-reader does not guess them; h5py reads it. Its datasets: {shown}",
                                       repr(path))));
    }
    let root = tree.root();
    let ds = tree.get(&root, "DataSet");
    let names: Vec<String> = ds.as_ref().map(|d| tree.keys(d)).unwrap_or_default();
    let mut levels: Vec<u64> = names.iter().filter_map(|n| {
        let rest = n.strip_prefix("ResolutionLevel ")?;
        let last = n.rsplit(' ').next()?;
        (!rest.is_empty() && !last.is_empty() && last.chars().all(|c| c.is_ascii_digit())).then(|| last.parse().ok()).flatten()
    }).collect();
    levels.sort();
    if !levels.contains(&0) {
        let mut shown: Vec<String> = names.iter().filter(|n| n.starts_with("ResolutionLevel ")).cloned().collect();
        shown.sort();
        let shown: Vec<String> = shown.iter().take(8).map(|s| repr(s)).collect();
        return Err(corrupt(format!("{}: Imaris DataSet without 'ResolutionLevel 0' (its levels: [{}])", repr(path),
                                   shown.join(", "))));
    }
    let mut built = Vec::new();
    for &r in &levels {
        let index = if all_levels || r > 0 { vec![("series", 0), ("resolution", r as i64)] } else { vec![("series", 0)] };
        built.push(level(tree, path, r, index)?);
    }
    let first = &built[0];
    if let Some(&(t, c)) = first.missing.first() {
        let total = first.image.shape[0] * first.image.shape[1];
        let target = link_target(tree, &first.group, t, first.channel_ids[c as usize]);
        warnings.push(("missing", format!("{}: {} of {total} time point / channel parts are missing (e.g. {}): read as zeros",
                                          repr(path), first.missing.len(), repr(&target))));
    }
    let shape0 = first.image.shape.clone();
    let placed = !extent(tree, &shape0).1.is_empty();
    let mut notes = Vec::new();
    let md = metadata(tree, path, &shape0, &first.channel_ids.clone(), &mut notes);
    let n = built.len();
    let mut images: Vec<Image> = built.into_iter().map(|l| l.image).collect();
    images[0].metadata = md;
    images[0].notes = notes;
    for (k, im) in images.iter_mut().enumerate() {
        im.pyramid = (0..n).collect();
        im.listed = all_levels || k == 0;
    }
    Ok((images, placed))
}
