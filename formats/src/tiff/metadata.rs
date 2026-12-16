//! The metadata of TIFF-family images (Workplan MR56, stage 2), ported from
//! micro-reader's `_tiff_metadata.py` with its rules and their order: OME-XML, then
//! Zeiss LSM's CZ_LSMINFO, the ImageJ description, MetaMorph STK's calibration,
//! MetaSeries' calibration, NDTiff's index and first frame, the whole-slide formats'
//! own records (Aperio SVS, Leica SCN, Ventana BIF, QPTIFF, Philips), Zeiss SEM, and
//! last the plain resolution tags (centimetres only), ScanImage's frame rate and an
//! Imaris export's z step. The first of them a file has is used.
//!
//! Positions: OME `Plane` PositionX / Y are the field's centre (as Bio-Formats writes
//! them), moved to the first pixel, in the file's `stage` system; the slide formats'
//! corners (SVS, SCN, a QPTIFF scan and thumbnail) or centres (a QPTIFF overview and
//! label) are moved to the first pixel, in the `slide` system. Values are computed in
//! the order the Python code computes them, so they are equal to the last bit.

use crate::model::{Channel, Quantity};
use crate::units::{color_hex, quantity, quantity_of, to};
use crate::value::MV;

use super::model::{ImageModel, PageRef};
use super::structure::{Ifd, Reader};
use super::tags::{self, Numbers, Value};

/// One image's metadata as micro-reader gives it; `system`: the shared coordinate
/// system `position` is in ("stage", "slide"), set exactly when it is not empty.
#[derive(Debug, Clone, Default)]
pub struct ImageMeta {
    pub pixel_sizes: Vec<(char, Quantity)>,
    pub channels: Vec<Channel>,
    pub position: Vec<(char, Quantity)>,
    pub system: Option<&'static str>,
    pub index_values: Vec<(&'static str, Quantity)>,
    /// stage coordinates the file records whose convention is not verified (no system)
    pub stage_position: Vec<(char, Quantity)>,
    /// what the user should hear of when the metadata is read
    pub warnings: Vec<String>,
    /// each timepoint's position, as `position` (empty: none recorded there), when the
    /// OME planes list more than one timepoint; empty otherwise
    pub timepoints: Vec<Vec<(char, Quantity)>>,
}

/// Per OME Image: its first IFD in this file, and (file name, IFD) where its TiffData start.
type OmeStarts = (Option<i64>, Vec<(String, i64)>);

/// How far a declared time step may differ from the planes' stamps before a warning.
const STAMP_TOLERANCE: f64 = 0.05;

fn set(v: &mut Vec<(char, Quantity)>, axis: char, q: Quantity) {
    match v.iter_mut().find(|(a, _)| *a == axis) {
        Some(x) => x.1 = q,
        None => v.push((axis, q)),
    }
}

fn get(v: &[(char, Quantity)], axis: char) -> Option<Quantity> {
    v.iter().find(|(a, _)| *a == axis).map(|(_, q)| *q)
}

/// `_channels`: `found` padded with unknown channels / cut to the image's `n`.
pub(crate) fn channels(mut found: Vec<Channel>, n: usize) -> Vec<Channel> {
    let n = n.max(1);
    found.truncate(n);
    while found.len() < n {
        found.push(Channel::default());
    }
    found
}

/// A metadata value as Python's `float(value)` reads it.
fn mv_float(v: Option<&MV>) -> Option<f64> {
    match v? {
        MV::Int(i) => Some(*i as f64),
        MV::UInt(u) => Some(*u as f64),
        MV::Float(f) => Some(*f),
        MV::Bool(b) => Some(*b as i64 as f64),
        MV::Str(s) => crate::units::parse_number(s),
        _ => None,
    }
}

fn mv_str(v: Option<&MV>) -> Option<String> {
    match v? {
        MV::Str(s) => Some(s.clone()),
        MV::Int(i) => Some(i.to_string()),
        MV::Float(f) => Some(crate::text::float_repr(*f)),
        _ => None,
    }
}

/// Python's truth of a metadata value.
fn truthy(v: Option<&MV>) -> bool {
    match v {
        None | Some(MV::None) => false,
        Some(MV::Bool(b)) => *b,
        Some(MV::Int(i)) => *i != 0,
        Some(MV::UInt(u)) => *u != 0,
        Some(MV::Float(f)) => *f != 0.0,
        Some(MV::Str(s)) => !s.is_empty(),
        Some(MV::Bytes(b)) => !b.is_empty(),
        Some(MV::List(l)) | Some(MV::Tuple(l)) => !l.is_empty(),
        Some(MV::Dict(d)) => !d.is_empty(),
        Some(_) => true,
    }
}

/// `quantity` of a metadata value.
fn q_of(v: Option<&MV>, unit: Option<&str>, positive: bool) -> Option<Quantity> {
    quantity_of(mv_float(v)?, unit, positive, None)
}

pub use crate::text::fmt_g;

/// A tag's value as `_rational` reads it: a rational's num / den, else the number;
/// None when missing or not positive.
fn rational(r: &Reader, ifd: &Ifd, code: u16) -> Option<f64> {
    let t = ifd.tags.iter().find(|t| t.code == code)?;
    let Ok(Value::Numbers { values, .. }) = tags::value(r, t) else { return None };
    let v: Vec<f64> = match values {
        Numbers::U(v) => v.into_iter().map(|x| x as f64).collect(),
        Numbers::I(v) => v.into_iter().map(|x| x as f64).collect(),
        Numbers::F(v) => v,
    };
    let number = if matches!(t.dtype, 5 | 10) && v.len() >= 2 {
        if v[1] == 0.0 {
            return None;
        }
        v[0] / v[1]
    } else {
        *v.first()?
    };
    (number > 0.0).then_some(number)
}

fn int_tag(r: &Reader, ifd: &Ifd, code: u16) -> Option<i64> {
    let t = ifd.tags.iter().find(|t| t.code == code)?;
    match tags::value(r, t).ok()? {
        Value::Numbers { values: Numbers::U(v), .. } => v.first().map(|&x| x as i64),
        Value::Numbers { values: Numbers::I(v), .. } => v.first().copied(),
        Value::Numbers { values: Numbers::F(v), .. } => v.first().map(|&x| x as i64),
        _ => None,
    }
}

/// `_resolution_tags`: X / YResolution only with an explicit centimetre unit, and not 1.
fn tag_sizes(r: &Reader, ifd: &Ifd) -> Vec<(char, Quantity)> {
    if int_tag(r, ifd, 296) != Some(3) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (axis, code) in [('x', 282u16), ('y', 283)] {
        if let Some(per) = rational(r, ifd, code).filter(|&p| p != 1.0) {
            if let Some(q) = quantity_of(1.0 / per, Some("centimeter"), true, None) {
                out.push((axis, q));
            }
        }
    }
    out
}

/// `_xml`: an XML document from a description, its declaration dropped.
fn xml(text: &str) -> Option<roxmltree::Document<'_>> {
    if text.is_empty() {
        return None;
    }
    let t = text.trim_start();
    let t = if t.starts_with("<?xml") { t.find("?>").map(|e| &t[e + 2..]).unwrap_or(t) } else { text };
    roxmltree::Document::parse(t).ok()
}

fn local<'a>(n: &roxmltree::Node<'a, '_>) -> &'a str {
    n.tag_name().name()
}

/// `_corner_to_first_pixel`.
fn corner_to_first(corner: &[(char, Option<Quantity>)], sizes: &[(char, Quantity)]) -> Vec<(char, Quantity)> {
    let mut out = Vec::new();
    for &(axis, q) in corner {
        if let (Some(q), Some(size)) = (q, get(sizes, axis)) {
            if let Some(s) = to(size, q.unit) {
                out.push((axis, Quantity { value: q.value + 0.5 * s.value, unit: q.unit }));
            }
        }
    }
    out
}

/// `_centre_to_first_pixel`.
fn centre_to_first(centre: &[(char, Option<Quantity>)], sizes: &[(char, Quantity)], counts: &[(char, u64)])
                   -> Vec<(char, Quantity)> {
    let mut out = Vec::new();
    for &(axis, q) in centre {
        let n = counts.iter().find(|(a, _)| *a == axis).map(|(_, n)| *n).unwrap_or(0);
        if let (Some(q), Some(size)) = (q, get(sizes, axis)) {
            if n > 0 {
                if let Some(s) = to(size, q.unit) {
                    out.push((axis, Quantity { value: q.value - 0.5 * (n as f64 - 1.0) * s.value, unit: q.unit }));
                }
            }
        }
    }
    out
}

fn on_slide(mut m: ImageMeta, position: Vec<(char, Quantity)>) -> ImageMeta {
    m.system = (!position.is_empty()).then_some("slide");
    m.position = position;
    m
}

/// `color_hex` of (r, g, b).
fn rgb_hex(r: i64, g: i64, b: i64) -> String {
    format!("#{:02X}{:02X}{:02X}", r & 255, g & 255, b & 255)
}

/// `_ome_color`: OME's signed RGBA int (-1: no colour), or Micro-Manager's ARGB.
fn ome_color(value: Option<&str>, argb: bool) -> Option<String> {
    let v = value.filter(|v| !v.is_empty())?;
    let number = crate::value::py_int(v)?;
    if argb {
        return Some(format!("#{:06X}", number & 0xFFFFFF));
    }
    if number == -1 {
        return None;
    }
    let u = (number as u64) & 0xFFFF_FFFF;
    Some(rgb_hex(((u >> 24) & 255) as i64, ((u >> 16) & 255) as i64, ((u >> 8) & 255) as i64))
}

fn attr<'a>(a: &'a [(&'static str, String)], name: &str) -> Option<&'a str> {
    a.iter().find(|(k, _)| *k == name).map(|(_, v)| v.as_str())
}

/// `_tiff_metadata.ome_xy`: x / y as an OME Plane's or WellSample's PositionX / Y (with
/// their units) record them.
fn ome_xy(a: &[(&'static str, String)]) -> Vec<(char, Quantity)> {
    [('x', "PositionX"), ('y', "PositionY")].into_iter()
        .filter_map(|(axis, n)| quantity(attr(a, n), attr(a, &format!("{n}Unit")), false, None).map(|q| (axis, q)))
        .collect()
}

/// `_tiff_metadata.ome_plane_position`: the stage position of an OME Plane's first
/// pixel: x / y from its PositionX / Y, the field's centre as Bio-Formats writes them,
/// moved by half the field; unknown without a pixel size or a length unit (OME's
/// "reference frame"). PositionZ is no part of it (spatial plan 4.6).
pub fn ome_plane_position(plane: &[(&'static str, String)], sizes: &[(char, Quantity)],
                          size_of: impl Fn(char) -> Option<u64>) -> Vec<(char, Quantity)> {
    let mut position = Vec::new();
    for (axis, q) in ome_xy(plane) {
        if let (Some(size), Some(count)) = (get(sizes, axis), size_of(axis)) {
            if let Some(step) = to(size, q.unit) {
                position.push((axis, Quantity { value: q.value - (count as f64 / 2.0 - 0.5) * step.value, unit: q.unit }));
            }
        }
    }
    position
}

impl ImageModel {
    fn has(&self, kind: &str) -> bool {
        self.kinds.contains(&kind)
    }

    /// The metadata of image `k` (None: the file says nothing; unknown then).
    /// `resolution_tags` false: the file's own metadata only, never the bare
    /// resolution tags (a companion's members fill its gaps so). The first of the rules
    /// in the module docstring a file has gives it; then `own_record` fills in what a
    /// MetaSeries or Micro-Manager plane TIFF records of itself.
    pub fn metadata(&self, k: usize, resolution_tags: bool) -> crate::error::Result<Option<ImageMeta>> {
        let found = self.metadata_by_rules(k, resolution_tags)?;
        if self.has("ome") || self.has("ndtiff") {
            return Ok(found);
        }
        let im = &self.images[k];
        let n = im.axes.find('c').map(|i| im.shape[i] as usize).unwrap_or(1);
        let o = self.sources[0].get()?;
        let r = o.m.reader(o.header);
        let Some((first_ifd, _)) = o.first.as_ref() else { return Ok(found) };
        Ok(own_record(found, &r, first_ifd, n, self.has("stk")))
    }

    fn metadata_by_rules(&self, k: usize, resolution_tags: bool) -> crate::error::Result<Option<ImageMeta>> {
        let im = &self.images[k];
        let st = &self.stores[im.stored];
        let n = im.axes.find('c').map(|i| im.shape[i] as usize).unwrap_or(1);
        let o = self.sources[0].get()?;
        let r = o.m.reader(o.header);
        let Some((first_ifd, first)) = o.first.as_ref() else { return Ok(None) };
        let (key_ifd, _, key_o) = self.page_full(st.key_file, st.key.offset)?;
        let kr = key_o.m.reader(key_o.header);
        let first_desc = description(&r, first_ifd);
        let name = self.names.get(im.series_index).cloned().unwrap_or_default();
        // OME-XML
        if self.has("ome") {
            if let Some(m) = self.ome(k, &first_desc, n, first_ifd.tags.iter().any(|t| t.code == 51123)) {
                return Ok(Some(m));
            }
        }
        if self.has("lsm") {
            if let Some(lm) = super::meta::lsm_metadata(&r, first_ifd).filter(|m| truthy(Some(m))) {
                return Ok(Some(lsm(&lm, n)));
            }
        }
        if self.has("imagej") {
            if let Some(ij) = super::meta::imagej_metadata(&r, first_ifd) {
                return Ok(Some(imagej(&ij, &kr, &key_ifd, n)));
            }
        }
        if self.has("stk") {
            let md = super::meta::stk_metadata(&r, first_ifd, &super::meta::ascii_tag(&r, first_ifd, 270).unwrap_or_default());
            if let Some(md) = md.filter(|m| truthy(Some(m))) {
                if let Some(m) = calibration(md.get("CalibrationUnits"), md.get("XCalibration"), md.get("YCalibration"), n) {
                    return Ok(Some(m));
                }
            }
        }
        if let Some(md) = super::meta::metaseries_metadata(&r, first_ifd) {
            if let Some(info) = md.get("PlaneInfo").filter(|i| matches!(i, MV::Dict(_))) {
                if matches!(info.get("spatial-calibration-state"), Some(MV::Bool(true))) {
                    if let Some(m) = calibration(info.get("spatial-calibration-units"), info.get("spatial-calibration-x"),
                                                 info.get("spatial-calibration-y"), n) {
                        return Ok(Some(m));
                    }
                }
            }
        }
        if self.has("ndtiff") {
            let dir = self.sources[0].path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
            let (names, size) = super::kinds::ndtiff_record(&dir);
            let mut sizes = Vec::new();
            if let Some(q) = size.and_then(|s| quantity_of(s, Some("micrometer"), true, None)) {
                sizes = vec![('x', q), ('y', q)];
            }
            if !sizes.is_empty() || !names.is_empty() {
                let found = if im.axes.contains('c') || names.len() == 1 {
                    names.into_iter().map(|n| Channel { name: Some(n), ..Default::default() }).collect()
                } else {
                    Vec::new()
                };
                return Ok(Some(ImageMeta { pixel_sizes: sizes, channels: channels(found, n), ..Default::default() }));
            }
        }
        if let Some(variant) = ["svs", "scn", "bif", "qpi", "philips"].into_iter().find(|v| self.has(v)) {
            let found = match variant {
                "svs" => svs(&name, &first_desc, n),
                "scn" => self.scn(im.series_index, &first_desc, n),
                "bif" => bif(&name, &kr, &key_ifd, n),
                "qpi" => self.qpi(k, &name, &kr, &key_ifd, n),
                _ => philips(&name, &first_desc, n),
            };
            if found.is_some() {
                return Ok(found);
            }
        }
        if first_ifd.tags.iter().any(|t| t.code == 34118) {
            if let Some(raw) = super::meta::raw_tag(&r, first_ifd, 34118) {
                let entries = super::meta::zeiss_sem(&raw);
                if let Some(q) = super::meta::zeiss_sem_pixel_size(&entries, first.imagewidth)
                    .and_then(|q| quantity_of(q.value, Some(q.unit), true, None)) {
                    return Ok(Some(ImageMeta { pixel_sizes: vec![('x', q), ('y', q)], channels: channels(Vec::new(), n),
                                               ..Default::default() }));
                }
            }
        }
        // the plain resolution tags; a BinaryOnly stub's are no pixel size
        let stub = self.has("ome") && first_desc.contains("BinaryOnly");
        let mut sizes = if stub || !resolution_tags { Vec::new() } else { tag_sizes(&kr, &key_ifd) };
        if let Some(rate) = self.scanimage_rate(&r, first).filter(|&x| x != 0.0) {
            if let Some(q) = quantity_of(1.0 / rate, Some("second"), true, None) {
                set(&mut sizes, 't', q);
            }
        }
        if let Some(z) = imaris_z_step(&first_desc) {
            set(&mut sizes, 'z', z);
        }
        if sizes.is_empty() {
            return Ok(None);
        }
        Ok(Some(ImageMeta { pixel_sizes: sizes, channels: channels(Vec::new(), n), ..Default::default() }))
    }

    /// `scanimage_frame_rate`: of a one-slice recording, else None (0.0: no rate).
    fn scanimage_rate(&self, r: &Reader, p: &super::page::Page) -> Option<f64> {
        if !self.has("scanimage") {
            return None;
        }
        let d: Vec<char> = p.description.chars().collect();
        let tail: String = d[d.len().saturating_sub(256)..].iter().collect();
        if !(p.software.starts_with("SI.") || p.description.starts_with("state.") || tail.contains("scanimage.SI")) {
            return None;
        }
        let meta = super::vendors::scanimage_metadata(r);
        let frame = meta.get("FrameData");
        let slices = frame.and_then(|f| f.get("SI.hStackManager.actualNumSlices").or_else(|| f.get("SI.hStackManager.numSlices")));
        if !matches!(slices, Some(MV::Int(1)) | Some(MV::Bool(true))) && !matches!(slices, Some(MV::Float(f)) if *f == 1.0) {
            return None;
        }
        match frame.and_then(|f| f.get("SI.hRoiManager.scanFrameRate")) {
            Some(MV::Int(i)) if *i > 0 => Some(*i as f64),
            Some(MV::Float(f)) if *f > 0.0 => Some(*f),
            Some(MV::Bool(true)) => Some(1.0),
            _ => Some(0.0),
        }
    }

    /// `_ome`: the OME Image of image `k` and its metadata (None: no such Image, or
    /// it has no Pixels).
    fn ome(&self, k: usize, xml: &str, n: usize, argb: bool) -> Option<ImageMeta> {
        let im = &self.images[k];
        let st = &self.stores[im.stored];
        let summary = super::omexml::summary(xml).ok()?;
        let here = self.sources[0].name.clone();
        let here_low = here.to_lowercase();
        let base = |name: &Option<String>| -> String {
            let n = name.as_deref().unwrap_or(&here).replace('\\', "/");
            n.rsplit('/').next().unwrap_or("").to_lowercase()
        };
        let images: Vec<OmeStarts> = summary.images.iter().map(|e| {
            let mut first: Option<i64> = None;
            let mut starts = Vec::new();
            for (name, ifds) in &e.starts {
                let low = base(name);
                for &i in ifds {
                    starts.push((low.clone(), i));
                }
                if low == here_low {
                    let m = *ifds.iter().min().unwrap_or(&0);
                    first = Some(first.map_or(m, |f| f.min(m)));
                }
            }
            (first, starts)
        }).collect();
        let index_of = |name: &str| im.index.iter().find(|(n, _)| *n == name).map(|(_, v)| *v);
        let chosen = if st.kind == "mmstack" && index_of("series").is_some() {
            Some(index_of("series").unwrap() as usize)
        } else {
            let first_ifd = self.chain_index(st.key_file, st.key.offset).map(|i| i as i64);
            let own = self.sources[st.key_file as usize].name.to_lowercase();
            let matches: Vec<usize> = (0..images.len()).filter(|&j| match first_ifd {
                None => false,
                Some(f) if own != here_low => images[j].1.iter().any(|(nm, i)| *nm == own && *i == f),
                Some(f) => images[j].0 == Some(f),
            }).collect();
            if matches.len() == 1 { Some(matches[0]) } else { Some(im.series_index) }
        }?;
        let e = summary.images.get(chosen)?;
        let shape: Vec<(char, u64)> = im.axes.chars().zip(im.shape.iter().copied()).collect();
        ome_image(e, &summary.annotations, &shape, &im.index, n, argb)
    }

    /// `_scn`: the image's `view` over its `pixels` (nm), its offset the corner.
    fn scn(&self, series: usize, desc: &str, n: usize) -> Option<ImageMeta> {
        let doc = xml(desc)?;
        let name = self.series_scn_name(series);
        let element = doc.descendants().find(|e| e.is_element() && local(e) == "image" && e.attribute("name") == Some(name.as_str()))?;
        let pixels = element.children().find(|e| e.is_element() && local(e) == "pixels")?;
        let view = element.children().find(|e| e.is_element() && local(e) == "view")?;
        let mut sizes = Vec::new();
        for (axis, a) in [('x', "sizeX"), ('y', "sizeY")] {
            let (Some(v), Some(p)) = (view.attribute(a).and_then(crate::units::parse_number),
                                      pixels.attribute(a).and_then(crate::units::parse_number)) else { continue };
            if p == 0.0 {
                continue;
            }
            if let Some(q) = quantity_of(v / p, Some("nanometer"), true, None) {
                sizes.push((axis, q));
            }
        }
        let corner = [('x', quantity(view.attribute("offsetX"), Some("nanometer"), false, None)),
                      ('y', quantity(view.attribute("offsetY"), Some("nanometer"), false, None))];
        let found = element.descendants().filter(|c| c.is_element() && local(c) == "channel").map(|c| Channel {
            name: c.attribute("name").filter(|s| !s.is_empty()).map(str::to_string),
            color: color_hex(c.attribute("rgb")), ..Default::default()
        }).collect();
        let position = corner_to_first(&corner, &sizes);
        Some(on_slide(ImageMeta { pixel_sizes: sizes, channels: channels(found, n), ..Default::default() }, position))
    }

    fn series_scn_name(&self, series: usize) -> String {
        self.series_names.get(series).map(|(_, name, scn)| scn.clone().unwrap_or_else(|| name.clone())).unwrap_or_default()
    }

    /// `_qpi`: resolution tags, the X/YPosition tags (corner or centre by the page's
    /// ImageType), channel names and colours from each channel page's description.
    fn qpi(&self, k: usize, name: &str, kr: &Reader, key_ifd: &Ifd, n: usize) -> Option<ImageMeta> {
        let im = &self.images[k];
        let st = &self.stores[im.stored];
        let sizes = tag_sizes(kr, key_ifd);
        let unit = match int_tag(kr, key_ifd, 296).unwrap_or(2) {
            2 => Some("inch"),
            3 => Some("centimeter"),
            _ => None,
        };
        let mut recorded = Vec::new();
        for (axis, code) in [('x', 286u16), ('y', 287)] {
            if let (Some(v), Some(u)) = (rational(kr, key_ifd, code), unit) {
                recorded.push((axis, quantity_of(v, Some(u), false, None)));
            }
        }
        let point = if recorded.is_empty() { None } else {
            let image_type = xml(&description(kr, key_ifd)).and_then(|d| {
                d.root_element().children().find(|e| e.is_element() && local(e) == "ImageType").map(|e| e.text().unwrap_or("").to_string())
            });
            match image_type.filter(|t| !t.is_empty()) {
                Some(t) => match t.trim() {
                    "FullResolution" | "Thumbnail" => Some("corner"),
                    "Overview" | "Label" => Some("centre"),
                    _ => None,
                },
                None => match name {
                    "Baseline" | "thumbnail" => Some("corner"),
                    _ => None,
                },
            }
        };
        let position = match point {
            Some("corner") => corner_to_first(&recorded, &sizes),
            Some("centre") => {
                let counts: Vec<(char, u64)> = im.axes.chars().zip(im.shape.iter().copied()).filter(|(a, _)| *a == 'x' || *a == 'y').collect();
                centre_to_first(&recorded, &sizes, &counts)
            }
            _ => Vec::new(),
        };
        let mut found = Vec::new();
        if im.axes.contains('c') {
            for rf in st.pages.iter().take(n) {
                let text = match *rf {
                    PageRef::Ifd(f, off) => self.page_full(f, off).ok().map(|(i, _, o)| description(&o.m.reader(o.header), &i)),
                    _ => None,
                }.unwrap_or_default();
                let doc = xml(&text);
                let child = |tag: &str| doc.as_ref().and_then(|d| d.root_element().children()
                    .find(|e| e.is_element() && local(e) == tag).map(|e| e.text().unwrap_or("").to_string()));
                let color = child("Color").filter(|c| !c.is_empty()).and_then(|c| {
                    let v: Option<Vec<i64>> = c.split(',').map(crate::value::py_int).collect();
                    v.filter(|v| v.len() >= 3).map(|v| rgb_hex(v[0], v[1], v[2]))
                });
                found.push(Channel { name: child("Name").filter(|s| !s.is_empty()), color, ..Default::default() });
            }
        }
        if sizes.is_empty() && found.is_empty() {
            return None;
        }
        Some(on_slide(ImageMeta { pixel_sizes: sizes, channels: channels(found, n), ..Default::default() }, position))
    }
}

/// `ome_image_metadata`: the metadata an OME `Image` (the summary's) gives, or None
/// without Pixels: sizes (the planes' stamps over a declared increment, with the same
/// warning), channels, the first plane's stage position moved from the field's centre to
/// the first pixel, Modulo lambda / lifetime values. `shape`: axis -> size of the image
/// it describes; `index`: that image's index; `argb`: Micro-Manager's ARGB colours.
/// Shared by OME-TIFF and companion files.
#[allow(clippy::type_complexity)]
pub fn ome_image(e: &super::omexml::OmeImage, annotations: &[(Option<String>, Vec<super::omexml::Attrs>)],
                 shape: &[(char, u64)], index: &[(&'static str, i64)], n: usize, argb: bool) -> Option<ImageMeta> {
    let px = e.pixels.as_ref()?;
    let index_of = |name: &str| index.iter().find(|(n, _)| *n == name).map(|(_, v)| *v);
    let size_of = |a: char| shape.iter().find(|(x, _)| *x == a).map(|(_, n)| *n);
    let p = &px.attrs;
    let mut sizes = Vec::new();
    for (axis, a) in [('x', "PhysicalSizeX"), ('y', "PhysicalSizeY"), ('z', "PhysicalSizeZ")] {
        let unit = attr(p, &format!("{a}Unit")).filter(|u| !u.is_empty()).unwrap_or("\u{b5}m");
        if let Some(q) = quantity(attr(p, a), Some(unit), true, None) {
            sizes.push((axis, q));
        }
    }
    let tu = attr(p, "TimeIncrementUnit").filter(|u| !u.is_empty()).unwrap_or("s");
    if let Some(q) = quantity(attr(p, "TimeIncrement"), Some(tu), true, None) {
        sizes.push(('t', q));
    }
    let mut warnings = Vec::new();
    if let Some(stamped) = stamped(&px.stamps, size_of('t').unwrap_or(1)) {
        if let Some(declared) = get(&sizes, 't') {
            if let Some(asked) = to(declared, stamped.unit).map(|q| q.value) {
                if (stamped.value - asked).abs() > STAMP_TOLERANCE * asked {
                    warnings.push(format!(
                        "time step: {} {} by the planes' DeltaT, {} {} declared (TimeIncrement): using the planes'",
                        fmt_g(stamped.value), stamped.unit, fmt_g(asked), stamped.unit));
                }
            }
        }
        set(&mut sizes, 't', stamped);
    }
    let found: Vec<Channel> = px.channels.iter().map(|c| {
        let w = |a: &str| attr(c, &format!("{a}Unit")).filter(|u| !u.is_empty()).unwrap_or("nm").to_string();
        Channel {
            name: attr(c, "Name").filter(|s| !s.is_empty()).map(str::to_string),
            color: ome_color(attr(c, "Color"), argb),
            emission: quantity(attr(c, "EmissionWavelength"), Some(&w("EmissionWavelength")), true, None),
            excitation: quantity(attr(c, "ExcitationWavelength"), Some(&w("ExcitationWavelength")), true, None),
            extra: Vec::new(),
        }
    }).collect();
    let position = px.first_plane.as_ref().map(|p| ome_plane_position(p, &sizes, size_of)).unwrap_or_default();
    // each timepoint's, when the planes list more than one (issue #40, point 6)
    let nt = size_of('t').unwrap_or(1);
    let mut timepoints = Vec::new();
    if nt >= 2 && !px.timepoints.is_empty() {
        timepoints = vec![Vec::new(); nt as usize];
        for (t, p) in &px.timepoints {
            if let Some(slot) = usize::try_from(*t).ok().and_then(|t| timepoints.get_mut(t)) {
                *slot = ome_plane_position(p, &sizes, size_of);
            }
        }
    }
    // Modulo index values (lambda, lifetime)
    let mut index_values: Vec<(&'static str, Quantity)> = Vec::new();
    for id in &e.refs {
        let Some((_, along)) = annotations.iter().rev().find(|(a, _)| a == id) else { continue };
        for a in along {
            let name = match attr(a, "Type").unwrap_or("") {
                "lambda" => "emission",
                "lifetime" => "lifetime",
                _ => continue,
            };
            let (Some(kv), Some(start)) = (index_of(name), attr(a, "Start")) else { continue };
            let (Some(start), Some(step)) = (crate::units::parse_number(start),
                                             crate::units::parse_number(attr(a, "Step").unwrap_or("1"))) else { continue };
            if let Some(q) = quantity_of(start + kv as f64 * step, attr(a, "Unit"), false, None) {
                let q = if name == "emission" { to(q, "nanometer").unwrap_or(q) } else { q };
                match index_values.iter_mut().find(|(n, _)| *n == name) {
                    Some(x) => x.1 = q,
                    None => index_values.push((name, q)),
                }
            }
        }
    }
    // without a plane position: its plate WellSample's, as recorded (Harmony's stitched
    // images; which point of the image it is, and the y direction, are not stated)
    let stage_position = match (position.is_empty(), &e.well_sample) {
        (true, Some(ws)) => ome_xy(ws),
        _ => Vec::new(),
    };
    Some(ImageMeta { system: (!position.is_empty()).then_some("stage"), pixel_sizes: sizes, position,
                     channels: channels(found, n), index_values, warnings, stage_position, timepoints })
}

/// The first ImageDescription of an IFD as tifffile decodes it.
fn description(r: &Reader, ifd: &Ifd) -> String {
    ifd.tags.iter().find(|t| t.code == 270).and_then(|t| r.bytes(t, t.count as usize))
        .and_then(|b| match tags::ascii(&b) {
            Value::Str(s) => Some(s),
            _ => None,
        }).unwrap_or_default()
}

/// The mean time step from the first and last time point's DeltaT (`_stamped_time_step`).
fn stamped(stamps: &[(i64, String, Option<String>)], n_t: u64) -> Option<Quantity> {
    if n_t < 2 {
        return None;
    }
    let last = n_t as i64 - 1;
    let mut at: [Option<(&str, &str)>; 2] = [None, None];
    for (t, delta, unit) in stamps {
        let u = unit.as_deref().filter(|u| !u.is_empty()).unwrap_or("s");
        if *t == 0 {
            at[0] = Some((delta, u));
        }
        if *t == last {
            at[1] = Some((delta, u));
        }
    }
    let (Some(a), Some(b)) = (at[0], at[1]) else { return None };
    let span = crate::units::parse_number(b.0)? - crate::units::parse_number(a.0)?;
    if a.1 != b.1 {
        return None;
    }
    quantity_of(span / (n_t as f64 - 1.0), Some(a.1), true, None)
}

/// `_own_record`: what a plane TIFF of a MetaMorph or Micro-Manager set records of
/// itself, filled into `found` where it says nothing: the channel name of a one-channel
/// image (MetaSeries `_IllumSetting_`, as the MetaMorph set names a wavelength without a
/// `WaveName`; Micro-Manager's `Channel`), and Micro-Manager's `PixelSizeUm` (0 is "no
/// calibration") when no x / y size was found. Such a file opened on its own (no set
/// file next to it, or `independent_files`) so keeps what it holds. `stk`: MetaMorph
/// STK files are skipped, as the MetaMorph set skips them.
fn own_record(found: Option<ImageMeta>, r: &Reader, first_ifd: &Ifd, n: usize, stk: bool) -> Option<ImageMeta> {
    use serde_json::Value as J;
    let mut name: Option<String> = None;
    let mut size: Option<f64> = None;
    let metaseries = super::meta::ascii_tag(r, first_ifd, 305).as_deref() == Some("MetaSeries")
        && super::meta::ascii_tag(r, first_ifd, 270).is_some_and(|d| d.starts_with("<MetaData>"));
    if metaseries {
        let md = if stk { None } else { super::meta::metaseries_metadata(r, first_ifd) };
        if let Some(info @ MV::Dict(_)) = md.as_ref().and_then(|m| m.get("PlaneInfo")) {
            name = match info.get("_IllumSetting_") {
                None | Some(MV::None) => None,
                Some(MV::Str(s)) if s.is_empty() => None,
                Some(MV::Bool(b)) => Some(if *b { "True" } else { "False" }.to_string()),
                v => mv_str(v),
            };
        }
    } else if first_ifd.tags.iter().any(|t| t.code == 50839 || t.code == 51123) {
        let info = super::meta::mm_plane_info(r, first_ifd);
        name = match info.get("Channel") {
            Some(J::String(s)) if !s.is_empty() => Some(s.clone()),
            _ => None,
        };
        let px = if info.contains_key("PixelSizeUm") { info.get("PixelSizeUm") } else { info.get("PixelSize_um") };
        size = match px {
            Some(J::Number(v)) => v.as_f64().filter(|x| *x > 0.0),
            _ => None,
        };
    }
    let name = name.filter(|_| n == 1);
    if name.is_none() && size.is_none() {
        return found;
    }
    let mut m = found.unwrap_or_else(|| ImageMeta { channels: channels(Vec::new(), n), ..Default::default() });
    if let (Some(name), Some(c)) = (name, m.channels.first_mut()) {
        if c.name.is_none() {
            c.name = Some(name);
        }
    }
    if let Some(v) = size {
        if get(&m.pixel_sizes, 'x').is_none() && get(&m.pixel_sizes, 'y').is_none() {
            if let Some(q) = quantity_of(v, Some("micrometer"), true, None) {
                set(&mut m.pixel_sizes, 'x', q);
                set(&mut m.pixel_sizes, 'y', q);
            }
        }
    }
    Some(m)
}

/// `_stk` / `_metaseries`: an x / y calibration in a unit; None without one.
fn calibration(unit: Option<&MV>, x: Option<&MV>, y: Option<&MV>, n: usize) -> Option<ImageMeta> {
    let unit = if truthy(unit) { mv_str(unit) } else { None };
    let mut sizes = Vec::new();
    for (axis, v) in [('x', x), ('y', y)] {
        if let Some(q) = q_of(v, unit.as_deref(), true) {
            sizes.push((axis, q));
        }
    }
    if sizes.is_empty() {
        return None;
    }
    Some(ImageMeta { pixel_sizes: sizes, channels: channels(Vec::new(), n), ..Default::default() })
}

/// `_lsm`: voxel sizes (metres), the time interval, channel names, colours and bands.
fn lsm(lm: &MV, n: usize) -> ImageMeta {
    let mut sizes = Vec::new();
    for (axis, key) in [('x', "VoxelSizeX"), ('y', "VoxelSizeY"), ('z', "VoxelSizeZ")] {
        if axis == 'z' && mv_float(lm.get("DimensionZ")).filter(|_| truthy(lm.get("DimensionZ"))).map_or(0, |v| v as i64) <= 1 {
            continue;
        }
        if let Some(q) = q_of(lm.get(key), Some("meter"), true) {
            sizes.push((axis, q));
        }
    }
    if let Some(q) = q_of(lm.get("TimeIntervall"), Some("second"), true) {
        sizes.push(('t', q));
    }
    let colors = lm.get("ChannelColors");
    let rgbs: Vec<Vec<i64>> = match colors.and_then(|c| c.get("Colors")) {
        Some(MV::List(l)) => l.iter().map(|c| match c {
            MV::List(v) | MV::Tuple(v) => v.iter().map(|x| mv_float(Some(x)).unwrap_or(0.0) as i64).collect(),
            _ => Vec::new(),
        }).collect(),
        _ => Vec::new(),
    };
    let names: Vec<Option<String>> = match colors.and_then(|c| c.get("ColorNames")) {
        Some(MV::List(l)) => l.iter().map(|x| match x {
            MV::Str(s) if !s.is_empty() => Some(s.clone()),
            _ => None,
        }).collect(),
        _ => Vec::new(),
    };
    let bands: Vec<Option<Quantity>> = match lm.get("ChannelWavelength") {
        Some(MV::Array(shape, _, values)) if shape.len() == 2 && shape[1] == 2 => (0..shape[0]).map(|k| {
            let low = mv_float(values.get(2 * k)).unwrap_or(0.0);
            let high = mv_float(values.get(2 * k + 1)).unwrap_or(0.0);
            if low > 0.0 && high > 0.0 { quantity_of((low + high) / 2.0 * 1e9, Some("nanometer"), true, None) } else { None }
        }).collect(),
        _ => Vec::new(),
    };
    let found = (0..rgbs.len().max(names.len())).map(|k| Channel {
        name: names.get(k).cloned().flatten(),
        color: rgbs.get(k).filter(|c| c.len() >= 3).map(|c| rgb_hex(c[0], c[1], c[2])),
        emission: bands.get(k).copied().flatten(),
        ..Default::default()
    }).collect();
    ImageMeta { pixel_sizes: sizes, channels: channels(found, n), ..Default::default() }
}

/// `_imagej_unit`: µm as 'micron' or escaped; 'pixel' is no unit.
fn imagej_unit(v: Option<&MV>) -> Option<String> {
    if !truthy(v) {
        return None;
    }
    let text = mv_str(v)?;
    if matches!(text.to_lowercase().as_str(), "pixel" | "pixels") {
        return None;
    }
    Some(text.replace("\\u00B5", "\u{b5}").replace("\\u00b5", "\u{b5}"))
}

/// `_imagej`: the calibration (resolution tags in the ImageJ unit), spacing, the frame
/// interval (only with frames), channel colours from the LUTs.
fn imagej(ij: &MV, kr: &Reader, key_ifd: &Ifd, n: usize) -> ImageMeta {
    let unit = imagej_unit(ij.get("unit"));
    let mut sizes = Vec::new();
    let has_t = mv_float(ij.get("frames")).filter(|_| truthy(ij.get("frames"))).is_some_and(|f| f as i64 > 1)
        && !matches!(ij.get("frames"), Some(MV::Str(s)) if crate::value::py_int(s).is_none());
    if let Some(unit) = &unit {
        for (axis, code, key) in [('x', 282u16, "xunit"), ('y', 283, "yunit")] {
            let here = imagej_unit(ij.get(key)).unwrap_or_else(|| unit.clone());
            if let Some(per) = rational(kr, key_ifd, code) {
                if let Some(q) = quantity_of(1.0 / per, Some(&here), true, None) {
                    sizes.push((axis, q));
                }
            }
        }
        let zu = imagej_unit(ij.get("zunit")).unwrap_or_else(|| unit.clone());
        if let Some(q) = q_of(ij.get("spacing"), Some(&zu), true) {
            sizes.push(('z', q));
        }
    }
    let tu = if truthy(ij.get("tunit")) { mv_str(ij.get("tunit")) } else { Some("second".into()) };
    if let Some(q) = q_of(ij.get("finterval"), tu.as_deref(), true) {
        if has_t {
            sizes.push(('t', q));
        }
    }
    let mut found = Vec::new();
    if let Some(MV::List(luts)) = ij.get("LUTs") {
        for lut in luts {
            let color = match lut {
                MV::Array(shape, _, values) if shape.len() == 2 && shape[0] >= 3 && shape[1] > 0 => {
                    let w = shape[1];
                    let at = |row: usize| mv_float(values.get(row * w + w - 1)).map(|v| v as i64);
                    match (at(0), at(1), at(2)) {
                        (Some(r), Some(g), Some(b)) => Some(rgb_hex(r, g, b)),
                        _ => None,
                    }
                }
                _ => None,
            };
            found.push(Channel { color, ..Default::default() });
        }
    }
    ImageMeta { pixel_sizes: sizes, channels: channels(found, n), ..Default::default() }
}

/// `_svs`: MPP (µm per pixel) and Left / Top (mm, the corner) of the slide.
fn svs(name: &str, desc: &str, n: usize) -> Option<ImageMeta> {
    if name != "Baseline" {
        return None;
    }
    let mut fields: Vec<(String, String)> = Vec::new();
    for part in desc.split('|').skip(1) {
        if let Some((k, v)) = part.split_once('=') {
            let k = k.trim().to_string();
            let v = v.trim().to_string();
            match fields.iter_mut().find(|(x, _)| *x == k) {
                Some(f) => f.1 = v,
                None => fields.push((k, v)),
            }
        }
    }
    let field = |k: &str| fields.iter().find(|(x, _)| x == k).map(|(_, v)| v.as_str());
    let q = quantity(field("MPP"), Some("micrometer"), true, None)?;
    let sizes = vec![('x', q), ('y', q)];
    let corner = [('x', quantity(field("Left"), Some("millimeter"), false, None)),
                  ('y', quantity(field("Top"), Some("millimeter"), false, None))];
    let position = corner_to_first(&corner, &sizes);
    Some(on_slide(ImageMeta { pixel_sizes: sizes, channels: channels(Vec::new(), n), ..Default::default() }, position))
}

/// `_bif`: the iScan element's ScanRes (µm per pixel), for the slide.
fn bif(name: &str, kr: &Reader, key_ifd: &Ifd, n: usize) -> Option<ImageMeta> {
    if name != "Baseline" {
        return None;
    }
    let text = super::slides::xmp_text(&super::meta::raw_tag(kr, key_ifd, 700)?);
    let doc = roxmltree::Document::parse(&text).ok()?;
    let root = doc.root_element();
    let iscan = root.children().find(|e| e.is_element() && local(e) == "SlideInfo" && e.tag_name().namespace().is_none())?
        .children().find(|e| e.is_element() && local(e) == "iScan" && e.tag_name().namespace().is_none())?;
    let q = quantity(iscan.attribute("ScanRes"), Some("micrometer"), true, None)?;
    Some(ImageMeta { pixel_sizes: vec![('x', q), ('y', q)], channels: channels(Vec::new(), n), ..Default::default() })
}

/// `_philips`: the first PixelDataRepresentation's DICOM_PIXEL_SPACING (mm, rows first).
fn philips(name: &str, desc: &str, n: usize) -> Option<ImageMeta> {
    if name != "Baseline" {
        return None;
    }
    let doc = xml(desc)?;
    let element = doc.descendants().find(|e| e.is_element() && e.tag_name().name() == "DataObject"
        && e.tag_name().namespace().is_none() && e.attribute("ObjectType") == Some("PixelDataRepresentation"))?;
    for a in element.descendants().filter(|e| e.is_element() && e.tag_name().name() == "Attribute" && e.tag_name().namespace().is_none()) {
        if a.attribute("Name") != Some("DICOM_PIXEL_SPACING") {
            continue;
        }
        let Some(text) = a.text().filter(|t| !t.is_empty()) else { continue };
        let cleaned = text.replace('"', "");
        let values: Vec<&str> = cleaned.split_whitespace().collect();
        if values.len() >= 2 {
            let y = quantity(Some(values[0]), Some("millimeter"), true, None);
            let x = quantity(Some(values[1]), Some("millimeter"), true, None);
            let sizes: Vec<(char, Quantity)> = [('x', x), ('y', y)].into_iter().filter_map(|(a, q)| q.map(|q| (a, q))).collect();
            if !sizes.is_empty() {
                return Some(ImageMeta { pixel_sizes: sizes, channels: channels(Vec::new(), n), ..Default::default() });
            }
        }
    }
    None
}

/// `_imaris_z_step`: the z step in an Imaris TIFF export's description.
fn imaris_z_step(desc: &str) -> Option<Quantity> {
    if !desc.starts_with("[ImarisDataSet]") {
        return None;
    }
    let field = |name: &str| desc.lines().find_map(|l| {
        let rest = l.strip_prefix(name)?;
        let rest = rest.trim_start_matches([' ', '\t']).strip_prefix('=')?;
        rest.split_whitespace().next().map(str::to_string)
    });
    quantity(field("Dz").as_deref(), field("Unit").as_deref(), true, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_g_format() {
        assert_eq!(fmt_g(1.12), "1.12");
        assert_eq!(fmt_g(0.001), "0.001");
        assert_eq!(fmt_g(1e-5), "1e-05");
        assert_eq!(fmt_g(1234567.0), "1.23457e+06");
        assert_eq!(fmt_g(100.0), "100");
        assert_eq!(fmt_g(0.1 + 0.2), "0.3");
    }

    #[test]
    fn ome_colours() {
        assert_eq!(ome_color(Some("-1"), false), None);
        assert_eq!(ome_color(Some("-16776961"), false).as_deref(), Some("#FF0000"));
        assert_eq!(ome_color(Some("-13369549"), true).as_deref(), Some("#33FF33"));
    }
}
