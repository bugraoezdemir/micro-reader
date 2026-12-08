//! Nikon ND2 through the Rust API: `micro_reader_formats::nd2::model::Nd2Files` (Workplan
//! RP2, MR56: the images and read plans in Rust) and the read engine, as micro-reader's
//! Python wrapper (`backends/_nd2_model.py`) drives them.
//!
//! ND2 versions 2 and 3 (one image per XY position; a file whose XY points are named
//! after wells as a plate), NIS-Elements well-plate runs (a folder of run files read as
//! one plate), and legacy ND2 (JPEG 2000).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use micro_reader_formats::nd2::model::{Image, Nd2Files};
use micro_reader_formats::value::MV;

use crate::engine::{self, Engine};
use crate::{engine_error, engine_rows, fold_read, Channel, DType, Error, ErrorKind, FormatFile, ImageInfo,
            LevelInfo, Metadata, OpenOptions, Quantity, ReadContext, Result};

/// Bytes worth skipping between rows rather than reading again (`nd2.SEPARATE_READ_BYTES`).
const SEPARATE_READ_BYTES: i64 = 32 << 10;

pub struct Nd2File {
    model: Nd2Files,
    /// the path opened, as the metadata warnings name it
    path: String,
    /// the engine's number of each of the model's files, opened when first read
    files: Mutex<HashMap<usize, u64>>,
}

/// The size of the image's `s` axis (1 without one).
fn samples(im: &Image) -> usize {
    if im.axes.len() == 6 { im.shape[5] as usize } else { 1 }
}

/// An image's shape over (t, c, z, y, x), its samples folded into c.
fn canonical_shape(im: &Image) -> Vec<usize> {
    let mut out: Vec<usize> = im.shape[..5].iter().map(|&n| n as usize).collect();
    out[1] *= samples(im);
    out
}

/// A channel name as the file gives it: text, or a number written out.
fn name_of(v: &MV) -> Option<String> {
    match v {
        MV::Str(s) => Some(s.clone()),
        MV::Int(i) => Some(i.to_string()),
        MV::UInt(u) => Some(u.to_string()),
        MV::Float(f) => Some(f.to_string()),
        _ => None,
    }
}

impl Nd2File {
    pub fn open(path: &Path, options: &OpenOptions) -> Result<Self> {
        let text = path.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
            format!("{}: the ND2 reader needs a path in Unicode", path.display())))?;
        let model = Nd2Files::open(text, options.plates, options.multifile)?;
        Ok(Self { model, path: text.to_string(), files: Mutex::new(HashMap::new()) })
    }

    /// The engine's number of the model's file `k`, opened now if not yet.
    fn engine_file(&self, engine: &Engine, k: usize) -> Result<u64> {
        let mut files = self.files.lock().unwrap();
        if let Some(&id) = files.get(&k) {
            return Ok(id);
        }
        let paths = self.model.paths();
        let path = paths.get(k).ok_or_else(|| Error::new(ErrorKind::Malformed,
            format!("an ND2 read plan names file {k}, which the model does not list")))?;
        let id = engine.files.open(path).map_err(|e| Error::new(ErrorKind::Io, format!("{path}: {e}")))?;
        files.insert(k, id);
        Ok(id)
    }

    /// `region` over (t, stored c, z, y, x) of image `k` into an output of byte
    /// `strides` along (t, stored c, z, y, x, sample).
    fn read_stored(&self, cx: &ReadContext<'_>, k: usize, region: &[(usize, usize)], strides: &[i64; 6],
                   out: &mut [u8]) -> Result<()> {
        let im = &self.model.images[k];
        let s = samples(im);
        let mut ranges: Vec<(i64, i64)> = region.iter().map(|&(a, b)| (a as i64, b as i64)).collect();
        let mut st = strides[..5].to_vec();
        if im.axes.len() == 6 {
            ranges.push((0, s as i64));
            st.push(strides[5]);
        }
        let plan = self.model.plan(k, &ranges, &st, SEPARATE_READ_BYTES)?;
        if plan.rows.is_empty() {
            crate::count_decoded(0); // nothing stored there: nothing read
            return Ok(());
        }
        let codecs = plan.codecs.iter().map(|&(kind, item, samples, row_bytes)| {
            let kind = engine::Kind::parse(kind).ok_or_else(|| Error::new(ErrorKind::Unsupported,
                format!("codec {kind:?}: not one the read engine decodes")))?;
            // "lossless" frames over the memory budget: streamed, their rows only
            // (`_Nd2Image._streamed`, which the Python route left to the Python reader)
            // legacy JPEG 2000 frames above the stream threshold: decoded by area, in bands
            // within the budget (as `tiff.rs` and `czi.rs`)
            let (stream, area) = match kind {
                engine::Kind::Zlib => (crate::memory::stream_bytes(), 0),
                engine::Kind::Jpeg2k => (crate::memory::stream_threshold(),
                                         (8usize << 20).min(crate::memory::limit() / 4)),
                _ => (0, 0),
            };
            let c = engine::Codec { kind, itemsize: item as usize, samples: samples as usize,
                                    row_bytes: row_bytes.max(0) as usize, gap: SEPARATE_READ_BYTES as usize,
                                    stream, area, ..crate::codec_defaults() };
            c.check().map_err(engine_error)?;
            Ok(c)
        }).collect::<Result<Vec<_>>>()?;
        let addr = out.as_mut_ptr() as usize;
        let flat = engine_rows(&plan.rows, addr, |f| Ok(self.engine_file(cx.engine, f as usize)? as i64))?;
        let plan = engine::Plan::new(&flat, codecs, Vec::new(), (addr, out.len())).map_err(engine_error)?;
        cx.read_jobs(&plan).map_err(engine_error)?;
        Ok(())
    }
}

impl FormatFile for Nd2File {
    /// `_nd2_model.ModelImage.read_unit`: the model's.
    fn read_unit(&self, image: usize, _level: usize) -> Option<Vec<usize>> {
        let unit = self.model.images[image].read_unit.as_ref()?;
        (!unit.is_empty()).then(|| unit.iter().map(|&n| n as usize).collect())
    }

    /// `_nd2_model.ModelImage.sample_order`: an RGB image's stored sample order.
    fn image_facts(&self, image: usize, _level: usize) -> crate::ImageFacts {
        let im = &self.model.images[image];
        let order = im.sample_order.clone().filter(|o| !o.is_empty() && im.axes.len() == 6);
        crate::ImageFacts { sample_order: Some(order), ..Default::default() }
    }

    /// A well-plate run's files the fields are read from (Python
    /// `_nd2_model.ModelImage._run_member_paths`); none for one ND2 file.
    fn member_files(&self) -> Vec<std::path::PathBuf> {
        if self.model.format != "nd2-run" {
            return Vec::new();
        }
        let paths = self.model.paths();
        self.model.images.iter().flat_map(|im| im.parts.iter())
            .filter_map(|p| paths.get(p.file).map(std::path::PathBuf::from)).collect()
    }

    fn format(&self) -> &str {
        self.model.format
    }

    fn images(&self) -> Vec<ImageInfo> {
        self.model.images.iter().enumerate().map(|(k, im)| {
            let dt = crate::dtype_of(im.dtype);
            // without an index of its own (not a plate) an image is the file's series k,
            // as micro-reader's Python `Image` numbers it
            let index = if im.index.is_empty() { vec![("series", k as i64)] } else { im.index.clone() };
            let shape = canonical_shape(im);
            ImageInfo {
                name: im.name.clone(),
                index,
                axes: "tczyx".into(),
                native_axes: im.axes.clone(),
                samples: samples(im),
                dtype: dt.unwrap_or(DType::U8),
                // an ND2 frame is a whole plane
                levels: vec![LevelInfo { tile: (shape[3], shape[4]), shape }],
                own_name: None,
                main_scan: false,
                role: None,
                label: im.label.clone(),
                attachment: false,
                unreadable: dt.is_none().then(|| format!(
                    "pixel type {}: not one of the Rust API's types yet", im.dtype)),
            }
        }).collect()
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        self.model.warnings.iter().map(|(k, text)| crate::Warning::of_kind(k, text.clone())).collect()
    }

    /// The well plates the file's XY points lie in (`_nd2_model.ModelFile`): wells named
    /// by their row and column names.
    fn plates(&self) -> Vec<crate::Plate> {
        self.model.plates.iter().map(|p| crate::Plate {
            name: p.name.clone(),
            row_names: p.row_names.clone(),
            column_names: p.column_names.clone(),
            wells: p.wells.iter().map(|&(r, c)| crate::Well {
                row: r as usize, column: c as usize,
                name: format!("{}{}", p.row_names.get(r as usize).map_or("", |s| s.as_str()),
                              p.column_names.get(c as usize).map_or("", |s| s.as_str())),
            }).collect(),
            acquisitions: Vec::new(),
        }).collect()
    }

    fn metadata(&self, image: usize) -> Result<Metadata> {
        let m = self.model.metadata(image)?;
        let unit = |axis: &str| if axis == "t" { "millisecond" } else { "micrometer" };
        let nm = |v: Option<f64>| v.map(|value| Quantity { value, unit: "nanometer" });
        Ok(Metadata {
            pixel_sizes: m.sizes.iter().filter_map(|&(axis, value)| {
                axis.chars().next().map(|a| (a, Quantity { value, unit: unit(axis) }))
            }).collect(),
            channels: m.channels.iter().map(|c| Channel {
                name: c.name.as_ref().and_then(name_of),
                color: c.color.clone(),
                emission: nm(c.emission),
                excitation: nm(c.excitation),
                ..Default::default()
            }).collect(),
            position: m.position.map_or_else(Vec::new, |(x, y)| vec![
                ('x', Quantity { value: x, unit: "micrometer" }), ('y', Quantity { value: y, unit: "micrometer" })]),
            // the stage, when declared (`coordinate_systems`)
            coordinate_system: (m.position.is_some() && !self.coordinate_systems().is_empty()).then_some(0),
            // a time loop whose periods ask for different intervals, once per loop
            // (`_nd2_metadata`)
            warnings: (0..m.periods_warnings).map(|_| crate::Warning::new(crate::Category::User, format!(
                "{}: the time loop has periods of different intervals: the t step is their mean, and no one step describes the series", micro_reader_formats::text::repr(&self.path)))).collect(),
            ..Default::default()
        })
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, _level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        let im = &self.model.images[image];
        let item = crate::dtype_of(im.dtype).map_or(1, |d| d.itemsize());
        fold_read(region, samples(im), item, out, |stored, strides, buf| {
            self.read_stored(cx, image, stored, &strides, buf)
        })
    }

    /// `_nd2_model._declare_coordinate_systems`: the stage, when the picture metadata
    /// places the images (a camera matrix and an XY size).
    fn coordinate_systems(&self) -> Vec<crate::CoordinateSystem> {
        if self.model.placed().unwrap_or(false) { vec![crate::CoordinateSystem::new("stage")] } else { Vec::new() }
    }

    fn close(&self, engine: &Engine) {
        for (_, id) in self.files.lock().unwrap().drain() {
            engine.cache.lock().unwrap().forget(id);
            engine.files.close(id);
        }
    }
}
