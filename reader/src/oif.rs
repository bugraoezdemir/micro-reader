//! Olympus OIF / OIB through the Rust API: `micro_reader_formats::oif` (Workplan RP4,
//! MR-17: the file set, settings, plane layouts and the image model in Rust) and the
//! read engine, as micro-reader's Python route (`backends/_oif_rust.py`) drives them.
//!
//! An OIB's compound file, or an OIF and its storage folder (`<name>.oif.files`): one
//! image of t, c, z planes, each plane a TIFF (`s_C001Z002T003.tif`); a lambda scan
//! gives one image per band (index `emission`), which the file shows as one image
//! (`lambda`). Raw planes are read by the engine, compressed ones decoded in Rust
//! (`oif_planes`); a missing plane reads as 0.

use micro_reader_formats::text::repr;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use micro_reader_formats::oif::model::{self as model, Model};
use micro_reader_formats::oif::{self, Layout, Oif};
use micro_reader_formats::units::{quantity_of, to};

use crate::engine::{self, Engine};
use crate::{engine_error, engine_rows, fold_read, Channel, DType, Error, ErrorKind, FormatFile, ImageInfo,
            LevelInfo, Metadata, Quantity, ReadContext, Result};

/// An OIF's storage folder: the OIF's name and this (`oif.STORAGE_SUFFIX`).
const STORAGE_SUFFIX: &str = ".files";

pub struct OifFile {
    m: Oif,
    model: Model,
    stem: String,
    first: Layout,
    dtype: DType,
    /// each listed band's emission wavelength, when the lambda axis gives it
    emission: Vec<Option<Quantity>>,
    warnings: Vec<String>,
    layouts: Mutex<HashMap<String, Layout>>,
    files: Mutex<HashMap<usize, u64>>,
}

/// A layout's pixel type, its byte order left to the codec.
fn dtype_of(layout: &Layout) -> Option<DType> {
    crate::dtype_of(layout.dtype.trim_start_matches(['<', '>', '|', '=']))
}

impl OifFile {
    pub fn open(path: &Path, head: &[u8]) -> Result<Self> {
        let text = path.display().to_string();
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let oib = name.to_lowercase().ends_with(".oib") || oif::is_oib(head);
        let folder = if oib {
            None
        } else {
            let dir = path.parent().unwrap_or(Path::new("."));
            let found = micro_reader_formats::parts::find(dir, &format!("{name}{STORAGE_SUFFIX}"), &mut Vec::new());
            match found.filter(|f| f.is_dir()) {
                Some(f) => Some(f),
                None => return Err(Error::new(ErrorKind::Malformed, format!(
                    "{}: its storage folder {} is missing", repr(&text), repr(&format!("{name}{STORAGE_SUFFIX}"))))),
            }
        };
        let m = oif::open(path, folder.as_deref())?;
        let settings = oif::settings(&m.main()?);
        let model = model::model(&m, &settings)?;
        let mut warnings = Vec::new();
        let (missing, expected) = model.missing;
        if missing > 0 {
            warnings.push(format!("{}: {missing} of {expected} planes are missing: they read as zeros", repr(&text)));
        }
        let first = m.layout(&model.first)?;
        let dtype = dtype_of(&first).ok_or_else(|| Error::new(ErrorKind::Unsupported,
            format!("{}: pixel type {}: not one of the Rust API's types yet", repr(&text), first.dtype)))?;
        // a band's wavelength: the lambda axis' start plus its step per band
        let start = model.band_start.as_ref().and_then(|(v, u)| quantity_of(*v, u.as_deref(), false, None));
        let step = model.band_step.as_ref().and_then(|(v, u)| quantity_of(*v, u.as_deref(), true, None));
        let emission = model.bands.iter().map(|b| match (start, step) {
            (Some(s), Some(st)) => to(st, s.unit).map(|st| Quantity { value: s.value + b.band as f64 * st.value, unit: s.unit }),
            _ => None,
        }).collect();
        let stem = path.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        Ok(Self { m, model, stem, first, dtype, emission, warnings, layouts: Mutex::new(HashMap::new()),
                  files: Mutex::new(HashMap::new()) })
    }

    /// Plane `name`'s layout, which must match the first plane's.
    fn layout(&self, name: &str) -> Result<Layout> {
        if let Some(l) = self.layouts.lock().unwrap().get(name) {
            return Ok(l.clone());
        }
        let l = self.m.layout(name)?;
        let f = &self.first;
        if (l.rows, l.cols, &l.dtype) != (f.rows, f.cols, &f.dtype) {
            return Err(Error::new(ErrorKind::Malformed, format!(
                "{}: plane {} is {} x {} {}, the first {} x {} {}", repr(&self.m.path.display().to_string()), repr(name),
                l.rows, l.cols, l.dtype, f.rows, f.cols, f.dtype)));
        }
        self.layouts.lock().unwrap().insert(name.to_string(), l.clone());
        Ok(l)
    }

    fn engine_file(&self, engine: &Engine, k: usize) -> Result<u64> {
        let mut files = self.files.lock().unwrap();
        if let Some(&id) = files.get(&k) {
            return Ok(id);
        }
        let paths = self.m.files();
        let p = paths.get(k).ok_or_else(|| Error::new(ErrorKind::Malformed,
            format!("an OIF read plan names file {k}, which the set does not list")))?;
        let text = p.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
            format!("{}: the read engine needs a path in Unicode", p.display())))?;
        let id = engine.files.open(text).map_err(|e| Error::new(ErrorKind::Io, format!("{text}: {e}")))?;
        files.insert(k, id);
        Ok(id)
    }

    fn read_stored(&self, cx: &ReadContext<'_>, image: usize, region: &[(usize, usize)], strides: &[i64; 6],
                   out: &mut [u8]) -> Result<()> {
        let band = &self.model.bands[image];
        let (y, x) = ((region[3].0 as u64, region[3].1 as u64), (region[4].0 as u64, region[4].1 as u64));
        let item = self.dtype.itemsize();
        let mut rows = Vec::new();
        for t in region[0].0..region[0].1 {
            for c in region[1].0..region[1].1 {
                for z in region[2].0..region[2].1 {
                    let Some(name) = band.planes.get(&(t as i64, c as i64, z as i64)) else { continue };
                    let dst = (t - region[0].0) as i64 * strides[0] + (c - region[1].0) as i64 * strides[1]
                        + (z - region[2].0) as i64 * strides[2];
                    let l = self.layout(name)?;
                    if l.raw {
                        self.m.plan(name, &l, y, x, dst, [strides[3], strides[4]], &mut rows)?;
                        continue;
                    }
                    // a compressed plane, decoded whole in Rust
                    let plane = crate::oif_planes::decode_plane(&self.m, name, &l)?;
                    let row = l.cols as usize * item;
                    for yy in y.0..y.1 {
                        let from = yy as usize * row + x.0 as usize * item;
                        let n = (x.1 - x.0) as usize * item;
                        let at = (dst + (yy - y.0) as i64 * strides[3]) as usize;
                        out[at..at + n].copy_from_slice(&plane[from..from + n]);
                    }
                }
            }
        }
        if rows.is_empty() {
            crate::count_decoded(0); // nothing stored there: nothing read
            return Ok(());
        }
        let addr = out.as_mut_ptr() as usize;
        let flat = engine_rows(&rows, addr, |f| Ok(self.engine_file(cx.engine, f as usize)? as i64))?;
        let codec = engine::Codec { itemsize: item, big_endian: self.first.big_endian, ..crate::codec_defaults() };
        codec.check().map_err(engine_error)?;
        let plan = engine::Plan::new(&flat, vec![codec], Vec::new(), (addr, out.len())).map_err(engine_error)?;
        cx.read_jobs(&plan).map_err(engine_error)?;
        Ok(())
    }
}

impl FormatFile for OifFile {
    fn format(&self) -> &str {
        self.m.format
    }

    fn images(&self) -> Vec<ImageInfo> {
        let (t, c, z, n_bands) = self.model.sizes;
        let shape = vec![t as usize, c as usize, z as usize, self.first.rows as usize, self.first.cols as usize];
        self.model.bands.iter().enumerate().map(|(k, b)| ImageInfo {
            name: self.stem.clone(),
            index: if n_bands > 1 { vec![("series", 0), ("emission", b.band as i64)] } else { vec![("series", k as i64)] },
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
        }).collect()
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        self.warnings.iter().map(|t| crate::Warning::new(crate::Category::MissingImages, t.clone())).collect()
    }

    /// `RustOifImage._read_metadata`.
    fn metadata(&self, image: usize) -> Result<Metadata> {
        let m = &self.model;
        let (t, c, z, _) = m.sizes;
        let mut md = Metadata::default();
        for (axis, (value, unit)) in ['x', 'y'].into_iter().zip(&m.pixel) {
            if let Some(q) = value.and_then(|v| quantity_of(v, unit.as_deref(), true, None)) {
                md.pixel_sizes.push((axis, q));
            }
        }
        for (axis, n, step) in [('z', z, &m.z_step), ('t', t, &m.t_step)] {
            if let Some((v, u)) = step.as_ref().filter(|_| n >= 2) {
                if let Some(q) = quantity_of(*v, u.as_deref(), true, None) {
                    md.pixel_sizes.push((axis, q));
                }
            }
        }
        let nm = |v: Option<f64>| v.filter(|v| *v != 0.0).and_then(|v| quantity_of(v, Some("nanometer"), true, None));
        md.channels = m.channels.iter().take(c as usize).map(|(name, rgb, em, ex)| Channel {
            name: name.clone(),
            color: rgb.map(|(r, g, b)| format!("#{r:02X}{g:02X}{b:02X}")),
            emission: nm(*em),
            excitation: nm(*ex),
            ..Default::default()
        }).collect();
        if let Some(q) = self.emission.get(image).copied().flatten() {
            md.index_values.push(("emission", q));
        }
        Ok(md)
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, _level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        fold_read(region, 1, self.dtype.itemsize(), out, |stored, strides, buf| {
            self.read_stored(cx, image, stored, &strides, buf)
        })
    }

    fn close(&self, engine: &Engine) {
        for (_, id) in self.files.lock().unwrap().drain() {
            engine.cache.lock().unwrap().forget(id);
            engine.files.close(id);
        }
        self.m.forget();
    }
}
