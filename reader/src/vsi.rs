//! cellSens VSI through the Rust API: `micro_reader_formats::vsi::model::Vsi` (Workplan
//! RP4, MR-17: the metadata tree, the volumes paired with the ETS files of the image
//! folder, the images, their facts and read plans in Rust) and the read engine, as
//! micro-reader's Python route (`backends/_vsi_rust.py`) drives them.
//!
//! One image per volume (index `series`, `resolution`), its levels halved and rounded
//! up; RGB volumes as three samples folded into c. Tiles an ETS does not store take its
//! background value. The `.vsi`'s first TIFF page, the slide photo, is the image
//! `macro`, read through the TIFF adapter. A bare ETS (without its `.vsi`) is read alone.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use micro_reader_formats::units::quantity_of;
use micro_reader_formats::vsi::model::{self as vm, Vsi};
use micro_reader_formats::vsi::tree::Value;

use crate::engine::{self, Engine};
use crate::{engine_error, engine_rows, fold_read_samples, Channel, DType, Error, ErrorKind, FormatFile, ImageInfo,
            LevelInfo, Metadata, ReadContext, Result};

pub struct VsiFile {
    v: Vsi,
    index: Vec<HashMap<Vec<i32>, (u64, u32)>>,
    dtypes: Vec<Option<DType>>,
    /// the slide photo: the `.vsi` read as a TIFF, its first image
    macro_file: Option<Box<crate::tiff::TiffFile>>,
    files: Mutex<HashMap<usize, u64>>,
}

/// A level's size: level 0's halved `level` times, rounded up (`vsi._halved`).
fn halved(n: i64, level: i32) -> usize {
    (n + (1 << level) - 1).div_euclid(1 << level) as usize
}

/// `vsi._unit`: ("meter" | "second", factor) of a unit text (`10^-6m^1`).
fn unit(text: &Value) -> Option<(&'static str, f64)> {
    let Value::Text(t) = text else { return None };
    let t: String = t.chars().filter(|c| !c.is_whitespace()).collect();
    let (exp, rest) = match t.strip_prefix("10^") {
        Some(r) => {
            let end = r.find(['m', 's']).unwrap_or(r.len());
            (r[..end].parse::<i32>().ok()?, &r[end..])
        }
        None => (0, t.as_str()),
    };
    let (kind, tail) = match rest.chars().next()? {
        'm' => ("meter", &rest[1..]),
        's' => ("second", &rest[1..]),
        _ => return None,
    };
    matches!(tail, "" | "^1" | "^+1").then_some((kind, 10f64.powi(exp)))
}

fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Int(i) => Some(*i as f64),
        Value::UInt(u) => Some(*u as f64),
        Value::Float(f) => Some(*f),
        _ => None,
    }
}

/// `vsi._length`: a size (its magnitude) or, `signed`, a position.
fn length(value: Option<f64>, unit_text: &Value, signed: bool) -> Option<crate::Quantity> {
    let (kind, factor) = unit(unit_text)?;
    if kind != "meter" {
        return None;
    }
    let v = value? * factor;
    quantity_of(if signed { v } else { v.abs() }, Some("meter"), !signed, None)
}

/// `color_hex` of a VSI colour: an (r, g, b) list's entry, or an RGBA int.
fn color(v: &Value) -> Option<String> {
    match v {
        Value::Rgb(t) => t.last().map(|(r, g, b)| format!("#{r:02X}{g:02X}{b:02X}")),
        Value::Int(i) => {
            let u = *i as u32;
            Some(format!("#{:02X}{:02X}{:02X}", (u >> 24) & 255, (u >> 16) & 255, (u >> 8) & 255))
        }
        _ => None,
    }
}

impl VsiFile {
    pub fn open(path: &Path, head: &[u8], engine: &Arc<Engine>) -> Result<Self> {
        let bare = head.starts_with(b"SIS");
        let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let folder = if bare {
            None
        } else {
            let dir = path.parent().unwrap_or(Path::new("."));
            micro_reader_formats::parts::find(dir, &format!("_{stem}_"), &mut Vec::new()).filter(|f| f.is_dir())
        };
        let v = vm::open(path, folder.as_deref())?;
        let index = v.images.iter().map(|im| im.ets.index()).collect();
        let dtypes = v.images.iter().map(|im| crate::dtype_of(im.ets.dtype)).collect();
        let macro_file = if v.bare {
            None
        } else {
            // its own pages, as a plain TIFF (`tiff.open_pages`)
            match crate::tiff::TiffFile::open_member(path, engine) {
                Ok(crate::tiff::Opened::File(f)) if !f.images().is_empty() => Some(f),
                _ => None,
            }
        };
        if !v.bare && v.images.is_empty() && macro_file.is_none() {
            return Err(Error::new(ErrorKind::Malformed, format!(
                "{:?}: no image (no ETS file matches the metadata)", path.display().to_string())));
        }
        Ok(Self { v, index, dtypes, macro_file, files: Mutex::new(HashMap::new()) })
    }

    fn engine_file(&self, engine: &Engine, k: usize) -> Result<u64> {
        let mut files = self.files.lock().unwrap();
        if let Some(&id) = files.get(&k) {
            return Ok(id);
        }
        let p = &self.v.images[k].ets_path;
        let text = p.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
            format!("{}: the read engine needs a path in Unicode", p.display())))?;
        let id = engine.files.open(text).map_err(|e| Error::new(ErrorKind::Io, format!("{text}: {e}")))?;
        files.insert(k, id);
        Ok(id)
    }

    fn read_stored(&self, cx: &ReadContext<'_>, k: usize, level: usize, region: &[(usize, usize)],
                   strides: &[i64; 6], out: &mut [u8]) -> Result<()> {
        let im = &self.v.images[k];
        let ets = &im.ets;
        let dtype = self.dtypes[k].unwrap_or(DType::U8);
        let item = dtype.itemsize();
        let comps = ets.components as usize;
        let mut planes = Vec::new();
        for t in region[0].0..region[0].1 {
            for c in region[1].0..region[1].1 {
                for z in region[2].0..region[2].1 {
                    let dst = (t - region[0].0) as i64 * strides[0] + (c - region[1].0) as i64 * strides[1]
                        + (z - region[2].0) as i64 * strides[2];
                    planes.push((t as i64, c as i64, z as i64, dst));
                }
            }
        }
        let (y, x) = ((region[3].0 as i64, region[3].1 as i64), (region[4].0 as i64, region[4].1 as i64));
        // the components asked for: a sixth range in `region` (one channel of an RGB slide,
        // `fold_read_samples`), else all; the output starts at the first of them
        let ss = region.get(5).copied().unwrap_or((0, comps));
        let rows = self.v.plan(k, &self.index[k], level as i32, &planes, y, x, (ss.0 as i64, ss.1 as i64),
                               [strides[3], strides[4], strides[5]]);
        let (th, tw) = (ets.tile.0 as i64, ets.tile.1 as i64);
        let covered = planes.len() as i64 * ((y.1 - 1) / th - y.0 / th + 1) * ((x.1 - 1) / tw - x.0 / tw + 1);
        if (rows.len() as i64) < covered {
            // tiles the file does not store take the background value
            let bytes: Vec<u8> = ets.background.iter().flat_map(|v| v.to_le_bytes()).collect();
            let n = comps.min(40 / item);
            let mut fill = vec![0u8; comps * item];
            for s in 0..n {
                let mut one = bytes[s * item..(s + 1) * item].to_vec();
                if cfg!(target_endian = "big") {
                    one.reverse();
                }
                fill[s * item..(s + 1) * item].copy_from_slice(&one);
            }
            if fill.iter().any(|&b| b != 0) {
                let (ny, nx) = (region[3].1 - region[3].0, region[4].1 - region[4].0);
                for &(_, _, _, dst) in &planes {
                    for yy in 0..ny as i64 {
                        for xx in 0..nx as i64 {
                            for s in ss.0..ss.1 {
                                let at = (dst + yy * strides[3] + xx * strides[4] + (s - ss.0) as i64 * strides[5])
                                    as usize;
                                out[at..at + item].copy_from_slice(&fill[s * item..(s + 1) * item]);
                            }
                        }
                    }
                }
            }
        }
        if rows.is_empty() {
            crate::count_decoded(0); // nothing stored there: nothing read
            return Ok(());
        }
        let file = self.engine_file(cx.engine, k)?;
        let addr = out.as_mut_ptr() as usize;
        let flat = engine_rows(&rows, addr, |_| Ok(file as i64))?;
        let kind = match ets.compression {
            0 => "raw",
            2 | 5 => "jpeg",
            3 => "jpeg2k",
            8 => "png",
            c => return Err(Error::new(ErrorKind::Unsupported, format!("ETS compression {c}"))),
        };
        let codec = engine::Codec { kind: engine::Kind::parse(kind).expect("a codec the engine decodes"),
                                    itemsize: item, samples: comps, ..crate::codec_defaults() };
        codec.check().map_err(engine_error)?;
        let plan = engine::Plan::new(&flat, vec![codec], Vec::new(), (addr, out.len())).map_err(engine_error)?;
        cx.read_jobs(&plan).map_err(engine_error)?;
        Ok(())
    }
}

impl FormatFile for VsiFile {
    /// The macro's unit (read through the TIFF adapter); the ETS volumes declare none.
    fn read_unit(&self, image: usize, level: usize) -> Option<Vec<usize>> {
        if image >= self.v.images.len() {
            return self.macro_file.as_ref()?.read_unit(0, level);
        }
        None
    }

    fn format(&self) -> &str {
        if self.v.bare { "ets" } else { "vsi" }
    }

    fn images(&self) -> Vec<ImageInfo> {
        let mut out: Vec<ImageInfo> = self.v.images.iter().enumerate().map(|(k, im)| {
            let comps = im.ets.components as usize;
            let (t, c, z) = im.extents;
            ImageInfo {
                name: im.name.clone(),
                index: vec![("series", k as i64), ("resolution", 0)],
                axes: "tczyx".into(),
                native_axes: String::new(),
                samples: comps,
                dtype: self.dtypes[k].unwrap_or(DType::U8),
                levels: (0..im.ets.levels).map(|level| LevelInfo {
                    shape: vec![t as usize, c as usize * comps, z as usize, halved(im.size.0, level),
                                halved(im.size.1, level)],
                    tile: (im.ets.tile.0 as usize, im.ets.tile.1 as usize),
                }).collect(),
                own_name: (!self.v.bare).then(|| im.own_name.clone()).flatten(),
                main_scan: false,
                role: None,
                label: None,
                attachment: false,
                unreadable: self.dtypes[k].is_none().then(|| format!(
                    "pixel type {}: not one of the Rust API's types yet", im.ets.dtype)),
            }
        }).collect();
        if let Some(f) = &self.macro_file {
            let mut m = f.images().swap_remove(0);
            m.name = "macro".into();
            m.index = vec![("series", out.len() as i64)];
            m.levels.truncate(1);
            m.attachment = true;
            // `vsi._macro`: its role is its name (naming rule 2)
            (m.own_name, m.main_scan, m.role, m.label) = (Some("macro".into()), false, None, None);
            out.push(m);
        }
        out
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        self.v.warnings.iter().map(|t| crate::Warning::new(crate::Category::Composite, t.clone())).collect()
    }

    /// `vsi._VsiImage._read_metadata` over the model's facts.
    fn metadata(&self, image: usize) -> Result<Metadata> {
        let Some(im) = self.v.images.get(image) else {
            // the macro: its resolution tags are a display default, not a pixel size
            return Ok(Metadata { channels: vec![Channel::default()], ..Default::default() });
        };
        let mut md = Metadata::default();
        let Some(f) = &im.facts else { return Ok(md) };
        let (t, _, z) = im.extents;
        // the pixel size, and the stack's RWC_FRAME_ORIGIN as recorded (the stage's
        // directions are not checked); `facts` keeps only pairs
        for (pair, signed, out) in [(&f.scale, false, &mut md.pixel_sizes), (&f.origin, true, &mut md.stage_position)] {
            for (axis, v) in ['x', 'y'].into_iter().zip(pair.iter().flatten()) {
                if let Some(q) = length(Some(*v), &f.unit, signed) {
                    out.push((axis, q));
                }
            }
        }
        // the stage z of the first frame that records one (multi-tile acquisitions), as recorded
        if let Some(q) = f.z.as_ref().and_then(|(v, u)| length(number(v), u, true)) {
            md.stage_position.push(('z', q));
        }
        let step = |d: &str| f.steps.iter().find(|(k, _, _)| *k == d);
        if let Some((_, v, u)) = step("z").filter(|_| z > 1) {
            if let Some(q) = length(number(v), u, false) {
                md.pixel_sizes.push(('z', q));
            }
        }
        if let Some((_, v, u)) = step("t").filter(|_| t > 1) {
            if let (Some(("second", factor)), Some(value)) = (unit(u), number(v).filter(|v| *v != 0.0)) {
                if let Some(q) = quantity_of(value.abs() * factor, Some("second"), true, None) {
                    md.pixel_sizes.push(('t', q));
                }
            }
        }
        md.channels = f.channels.iter().map(|(name, wave, colour)| Channel {
            name: match name {
                Value::Text(s) if !s.is_empty() && Some(s) != im.own_name.as_ref() => Some(s.clone()),
                _ => None,
            },
            color: color(colour),
            emission: number(wave).filter(|w| *w > 0.0).and_then(|w| quantity_of(w, Some("nanometer"), true, None)),
            ..Default::default()
        }).collect();
        Ok(md)
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        if image >= self.v.images.len() {
            let f = self.macro_file.as_ref().ok_or_else(|| Error::new(ErrorKind::Malformed, format!("no image {image}")))?;
            return f.read(cx, 0, 0, region, out);
        }
        let comps = self.v.images[image].ets.components as usize;
        let item = self.dtypes[image].unwrap_or(DType::U8).itemsize();
        // only the components asked for (a sixth range in `stored`)
        fold_read_samples(region, comps, item, out, |stored, strides, buf| {
            self.read_stored(cx, image, level, stored, &strides, buf)
        })
    }

    fn close(&self, engine: &Engine) {
        for (_, id) in self.files.lock().unwrap().drain() {
            engine.cache.lock().unwrap().forget(id);
            engine.files.close(id);
        }
        if let Some(f) = &self.macro_file {
            f.close(engine);
        }
    }
}
