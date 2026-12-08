//! Olympus OIR files through the Rust API: `micro_reader_formats::oir::model::Oir`
//! (Workplan RP4: the blocks, continuation files, planes, frame, channel order and the
//! metadata's facts in Rust) and the read engine, as micro-reader's Python route
//! (`backends/_oir_rust.py`) drives them.
//!
//! One image of t, c, z planes; a lambda scan gives one image per emission band (index
//! `emission`), which the file then shows as one image (`lambda`). The metadata is made
//! from the model's facts as micro-reader's Python `_OirImage._read_metadata` makes it.
//! A sample that a block boundary splits is read as its bytes from each block.

use micro_reader_formats::text::repr;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use micro_reader_formats::oir::model::{self as om, Oir};
use micro_reader_formats::units::quantity_of;

use crate::engine::{self, Engine};
use crate::{engine_error, engine_rows, fold_read, Channel, DType, Error, ErrorKind, FormatFile, ImageInfo,
            LevelInfo, Metadata, ReadContext, Result};

/// Bytes worth skipping rather than issuing one more read (`oir.SEPARATE_READ_BYTES`).
const SEPARATE_READ_BYTES: usize = 32 << 10;

pub struct OirFile {
    m: Oir,
    name: String,
    dtype: DType,
    warnings: Vec<String>,
    files: Mutex<HashMap<usize, u64>>,
}

/// `oir.OIR_UNITS`: the file's unit names, as micro-reader spells them.
fn oir_unit(u: &str) -> &str {
    match u {
        "MICRO_METER" => "micrometer",
        "NANO_METER" => "nanometer",
        "MILLI_METER" => "millimeter",
        "METER" => "meter",
        "PICO_METER" => "picometer",
        other => other,
    }
}

/// Python's `float(text)`.
fn float(text: &str) -> Option<f64> {
    text.trim().parse().ok()
}

/// The laser's wavelength in its id: `re.match(r"\D*(\d{3,4})", id)`.
fn laser_nm(id: &str) -> Option<f64> {
    let rest = id.trim_start_matches(|c: char| !c.is_ascii_digit());
    let digits: String = rest.chars().take_while(char::is_ascii_digit).take(4).collect();
    (digits.len() >= 3).then(|| digits.parse().ok()).flatten()
}

/// `color_hex` of an (r, g, b) LUT colour in 0..1.
fn color(rgb: (f64, f64, f64)) -> String {
    let v = [rgb.0, rgb.1, rgb.2];
    let rounded: Vec<i64> = v.iter().map(|x| x.round() as i64).collect();
    let scaled: Vec<i64> = if rounded.iter().all(|&x| x <= 1) {
        v.iter().map(|x| (x * 255.0).round() as i64).collect()
    } else {
        rounded
    };
    format!("#{:02X}{:02X}{:02X}", scaled[0] & 255, scaled[1] & 255, scaled[2] & 255)
}

impl OirFile {
    pub fn open(path: &Path) -> Result<Self> {
        let m = om::open(path)?;
        let text = path.display().to_string();
        if !m.has_frames || !m.has_pairs {
            let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let folder = path.parent().unwrap_or(Path::new("."));
            let pixels = micro_reader_formats::parts::find(folder, &format!("{stem}.hdf5"), &mut Vec::new());
            if !m.has_pairs {
                if let Some(p) = pixels {
                    return Err(Error::new(ErrorKind::Unsupported, format!(
                        "{}: a FluoView overview map, its pixels in {}: not read yet", repr(&text),
                        repr(&p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()))));
                }
            }
            return Err(Error::new(ErrorKind::Unsupported, format!("{}: OIR file without image data", repr(&text))));
        }
        let dtype = match m.depth {
            1 => DType::U8,
            2 => DType::U16,
            _ => DType::F32,
        };
        let mut warnings = Vec::new();
        if !m.missing.is_empty() {
            let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let mut shown: Vec<String> = m.missing.iter().take(5).map(|n| format!("{stem}_{n:05}")).collect();
            if m.missing.len() > 5 {
                shown.push(format!("... ({} in all)", m.missing.len()));
            }
            let many = m.missing.len() > 1;
            warnings.push(format!(
                "{}: continuation file{} {} {} missing: the frames {} held are not read; the {} other \
                 continuation files are", repr(&text), if many { "s" } else { "" }, shown.join(", "), if many { "are" } else { "is" },
                if many { "they" } else { "it" }, m.paths.len() - 1));
        }
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        Ok(Self { m, name, dtype, warnings, files: Mutex::new(HashMap::new()) })
    }

    fn engine_file(&self, engine: &Engine, k: usize) -> Result<u64> {
        let mut files = self.files.lock().unwrap();
        if let Some(&id) = files.get(&k) {
            return Ok(id);
        }
        let p = self.m.paths.get(k).ok_or_else(|| Error::new(ErrorKind::Malformed,
            format!("an OIR read plan names file {k}, which the model does not list")))?;
        let text = p.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
            format!("{}: the read engine needs a path in Unicode", p.display())))?;
        let id = engine.files.open(text).map_err(|e| Error::new(ErrorKind::Io, format!("{text}: {e}")))?;
        files.insert(k, id);
        Ok(id)
    }

    fn read_stored(&self, cx: &ReadContext<'_>, lam: usize, region: &[(usize, usize)], strides: &[i64; 6],
                   out: &mut [u8]) -> Result<()> {
        let mut rows = Vec::new();
        let (y, x) = ((region[3].0 as u64, region[3].1 as u64), (region[4].0 as u64, region[4].1 as u64));
        for t in region[0].0..region[0].1 {
            for c in region[1].0..region[1].1 {
                for z in region[2].0..region[2].1 {
                    let dst = (t - region[0].0) as i64 * strides[0] + (c - region[1].0) as i64 * strides[1]
                        + (z - region[2].0) as i64 * strides[2];
                    self.m.plan((lam, t, c, z), y, x, dst, [strides[3], strides[4]], &mut rows)?;
                }
            }
        }
        if rows.is_empty() {
            crate::count_decoded(0); // nothing stored there: nothing read
            return Ok(());
        }
        let addr = out.as_mut_ptr() as usize;
        let flat = engine_rows(&rows, addr, |f| Ok(self.engine_file(cx.engine, f as usize)? as i64))?;
        let gap = SEPARATE_READ_BYTES.min(crate::settings::read_gap());
        let codec = engine::Codec { itemsize: self.dtype.itemsize(), gap, ..crate::codec_defaults() };
        codec.check().map_err(engine_error)?;
        // codec 1: the bytes of a sample split between blocks (`Oir::plan`)
        let bytes = engine::Codec { itemsize: 1, gap, ..crate::codec_defaults() };
        let plan = engine::Plan::new(&flat, vec![codec, bytes], Vec::new(), (addr, out.len())).map_err(engine_error)?;
        cx.read_jobs(&plan).map_err(engine_error)?;
        Ok(())
    }
}

impl FormatFile for OirFile {
    fn format(&self) -> &str {
        "oir"
    }

    fn images(&self) -> Vec<ImageInfo> {
        let m = &self.m;
        let shape = vec![m.times.len(), m.channels.len(), m.zs.len(), m.height as usize, m.width as usize];
        let one = |index: Vec<(&'static str, i64)>| ImageInfo {
            name: self.name.clone(),
            index,
            axes: "tczyx".into(),
            native_axes: String::new(),
            samples: 1,
            dtype: self.dtype,
            levels: vec![LevelInfo { shape: shape.clone(), tile: (shape[3], shape[4]) }],
            own_name: None,
            main_scan: false,
            role: None,
            label: None,
            attachment: false,
            unreadable: None,
        };
        if m.lambdas.len() > 1 {
            (0..m.lambdas.len()).map(|k| one(vec![("series", 0), ("emission", k as i64)])).collect()
        } else {
            vec![one(vec![("series", 0)])]
        }
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        self.warnings.iter().map(|t| crate::Warning::new(crate::Category::MissingImages, t.clone())).collect()
    }

    /// `_OirImage._read_metadata`.
    fn metadata(&self, image: usize) -> Result<Metadata> {
        let m = &self.m;
        let mut md = Metadata::default();
        if !m.has_lsm {
            return Ok(md);
        }
        let nm = |v: f64| quantity_of(v, Some("nanometer"), true, None);
        let mut sizes: Vec<(char, crate::Quantity)> = Vec::new();
        for guid in &m.channels {
            let Some((_, f)) = m.facts.iter().find(|(g, _)| g == guid) else {
                md.channels.push(Channel::default());
                continue;
            };
            if sizes.is_empty() {
                for (axis, text) in &f.length {
                    if axis == "x" || axis == "y" {
                        let unit = f.units.iter().find(|(a, _)| a == axis).map(|(_, u)| oir_unit(u));
                        if let Some(q) = text.as_deref().and_then(float).and_then(|v| quantity_of(v, unit, true, None)) {
                            sizes.push((if axis == "x" { 'x' } else { 'y' }, q));
                        }
                    }
                }
            }
            let band: Vec<f64> = f.band.iter().filter_map(|t| float(t)).collect();
            // the channel's laser: the one it lists, or of several the one with light let through
            let mut listed: Vec<&String> = f.lasers.iter().collect();
            if listed.len() > 1 {
                let on: Vec<&String> = listed.iter().copied()
                    .filter(|i| m.lit.iter().find(|(k, _)| k == *i).is_some_and(|(_, v)| *v > 0.0)).collect();
                listed = if on.len() == 1 { on } else { Vec::new() };
            }
            let rgb = m.luts.iter().find(|(g, _)| g == guid).map(|(_, v)| *v);
            md.channels.push(Channel {
                name: f.name.clone().filter(|n| !n.is_empty()),
                color: rgb.filter(|v| *v != (1.0, 1.0, 1.0)).map(color),
                emission: if band.len() >= 2 { nm((band[0] + band[1]) / 2.0) } else { None },
                excitation: listed.first().and_then(|id| laser_nm(id)).and_then(nm),
                ..Default::default()
            });
        }
        let lam = m.lambdas.get(image).or(m.lambdas.first()).copied().unwrap_or(0);
        let (t0, z0) = (m.times.first().copied().unwrap_or(0), m.zs.first().copied().unwrap_or(0));
        if m.lambdas.len() > 1 {
            if let Some(q) = m.frame_position(lam, t0, z0, "LAMBDA").and_then(nm) {
                md.index_values.push(("emission", q));
            }
        }
        if m.times.len() > 1 {
            let a = m.frame_position(lam, t0, z0, "TIMELAPSE");
            let b = m.frame_position(lam, m.times[1], z0, "TIMELAPSE");
            if let (Some(a), Some(b)) = (a, b) {
                if let Some(q) = quantity_of(b - a, Some("millisecond"), true, None) {
                    sizes.push(('t', q));
                }
            }
        }
        if m.zs.len() > 1 {
            for step in &m.z_steps {
                let v = step.as_deref().filter(|s| !s.is_empty()).map_or(Some(0.0), float).unwrap_or(0.0);
                if let Some(q) = quantity_of(v.abs(), Some("micrometer"), true, None) {
                    sizes.push(('z', q));
                    break;
                }
            }
        }
        md.pixel_sizes = sizes;
        Ok(md)
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, _level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        let lam = if self.m.lambdas.len() > 1 { image } else { 0 };
        fold_read(region, 1, self.dtype.itemsize(), out, |stored, strides, buf| {
            self.read_stored(cx, lam, stored, &strides, buf)
        })
    }

    fn close(&self, engine: &Engine) {
        for (_, id) in self.files.lock().unwrap().drain() {
            engine.cache.lock().unwrap().forget(id);
            engine.files.close(id);
        }
    }
}
