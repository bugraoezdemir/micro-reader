//! Gatan Digital Micrograph (DM3 / DM4) through the Rust API: `micro_reader_formats::gatan`
//! (the tag tree, its images and their read plans) and the read engine, as
//! micro-reader's Python backend (`backends/gatan.py`) drives them.
//!
//! One image per image of the file's ImageList, its thumbnail an attachment; a third
//! dimension is z or t by its calibration unit, else one image per plane (index
//! "sequence").

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use micro_reader_formats::gatan::{self, Dm};
use micro_reader_formats::units::{is_space, quantity_of, unit_name, TIME_UNITS};

use crate::engine::{self, Engine};
use crate::{engine_error, engine_rows, fold_read, Channel, DType, Error, ErrorKind, FormatFile, ImageInfo,
            LevelInfo, Metadata, ReadContext, Result};

/// The engine's gap for raw pixels (the Python reader's `_GAP`).
const GAP: usize = 1 << 16;

struct DmPicture {
    /// the model's image
    k: usize,
    index: Vec<(&'static str, i64)>,
    /// the plane of a sequence image
    plane: u64,
    /// z, t, "sequence" or none
    third: Option<&'static str>,
    dtype: DType,
    shape: Vec<usize>,
}

pub struct GatanFile {
    d: Dm,
    pictures: Vec<DmPicture>,
    file: Mutex<Option<u64>>,
}

/// `_third_axis`: the third dimension's role by its calibration unit.
fn third_axis(im: &gatan::DmImage) -> &'static str {
    let unit = im.calibration.get(2).and_then(|c| unit_name(Some(&c.2)));
    match unit {
        Some(u) if is_space(u) => "z",
        Some(u) if TIME_UNITS.iter().any(|(n, _)| *n == u) => "t",
        _ => "sequence",
    }
}

impl GatanFile {
    pub fn open(path: &Path) -> Result<Self> {
        let d = gatan::open(path)?;
        let main: Vec<&gatan::DmImage> = d.images.iter().filter(|i| !i.thumbnail).collect();
        if !main.is_empty() && main.iter().all(|i| i.dtype.is_none()) {
            return Err(Error::new(ErrorKind::Unsupported, format!(
                "{}: Gatan DM pixel type {} (complex or RGB) is not read yet", path.display(), main[0].data_type)));
        }
        let mut pictures = Vec::new();
        for (k, im) in d.images.iter().enumerate() {
            let Some(code) = im.dtype else { continue };
            let dims = &im.dims;
            if dims.len() > 3 {
                return Err(Error::new(ErrorKind::Unsupported, format!(
                    "{}: a Gatan DM image of {} dimensions", micro_reader_formats::text::repr(&path.display().to_string()), dims.len())));
            }
            let dtype = crate::dtype_of(code).ok_or_else(|| Error::new(ErrorKind::Unsupported,
                format!("{}: pixel type {code}", path.display())))?;
            let (x, y) = (dims[0] as usize, dims.get(1).map_or(1, |n| *n as usize));
            let third = (dims.len() > 2).then(|| third_axis(im));
            let n3 = dims.get(2).map_or(1, |n| *n as usize);
            let t = if third == Some("t") { n3 } else { 1 };
            let z = if third == Some("z") { n3 } else { 1 };
            if third == Some("sequence") {
                for q in 0..n3 as u64 {
                    pictures.push(DmPicture { k, index: vec![("series", k as i64), ("sequence", q as i64)], plane: q,
                                              third, dtype, shape: vec![1, 1, 1, y, x] });
                }
            } else {
                let position = pictures.len() as i64;
                pictures.push(DmPicture { k, index: vec![("series", position)], plane: 0, third, dtype,
                                          shape: vec![t, 1, z, y, x] });
            }
        }
        Ok(Self { d, pictures, file: Mutex::new(None) })
    }

    fn engine_file(&self, engine: &Engine) -> Result<u64> {
        let mut file = self.file.lock().unwrap();
        if let Some(id) = *file {
            return Ok(id);
        }
        let p: &PathBuf = &self.d.path;
        let text = p.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
            format!("{}: the read engine needs a path in Unicode", p.display())))?;
        let id = engine.files.open(text).map_err(|e| Error::new(ErrorKind::Io, format!("{text}: {e}")))?;
        *file = Some(id);
        Ok(id)
    }
}

impl FormatFile for GatanFile {
    fn format(&self) -> &str {
        "gatan-dm"
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        Vec::new()
    }

    fn images(&self) -> Vec<ImageInfo> {
        self.pictures.iter().map(|p| {
            let im = &self.d.images[p.k];
            let name = if im.thumbnail { "thumbnail".to_string() } else {
                im.name.clone().filter(|n| !n.is_empty()).unwrap_or_else(|| format!("image{}", p.index[0].1))
            };
            ImageInfo {
                name,
                index: p.index.clone(),
                axes: "tczyx".into(),
                native_axes: String::new(),
                samples: 1,
                dtype: p.dtype,
                levels: vec![LevelInfo { shape: p.shape.clone(), tile: (p.shape[3], p.shape[4]) }],
                own_name: if im.thumbnail { Some("thumbnail".into()) } else { im.name.clone().filter(|n| !n.is_empty()) },
                main_scan: false,
                role: im.thumbnail.then(|| "thumbnail".to_string()),
                label: None,
                attachment: im.thumbnail,
                unreadable: None,
            }
        }).collect()
    }

    /// `_DmImage._read_metadata`: x, y and the third axis from the calibration.
    fn metadata(&self, image: usize) -> Result<Metadata> {
        let p = &self.pictures[image];
        let cal = &self.d.images[p.k].calibration;
        let mut sizes = Vec::new();
        for (axis, k) in [("x", 0), ("y", 1), (p.third.unwrap_or(""), 2)] {
            if matches!(axis, "x" | "y" | "z" | "t") && k < cal.len() {
                if let Some(q) = quantity_of(cal[k].0, Some(&cal[k].2), true, None) {
                    sizes.push((axis.chars().next().unwrap(), q));
                }
            }
        }
        Ok(Metadata { pixel_sizes: sizes, channels: vec![Channel::default()], ..Default::default() })
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, _level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        let p = &self.pictures[image];
        let item = p.dtype.itemsize();
        fold_read(region, 1, item, out, |stored, st, buf| {
            let (ts, zs) = (stored[0], stored[2]);
            let mut planes = Vec::new();
            for t in ts.0..ts.1 {
                for z in zs.0..zs.1 {
                    let plane = match p.third {
                        Some("t") => t as u64,
                        Some("z") => z as u64,
                        _ => p.plane,
                    };
                    planes.push((plane, (t - ts.0) as i64 * st[0] + (z - zs.0) as i64 * st[2]));
                }
            }
            let (ys, xs) = (stored[3], stored[4]);
            let rows = gatan::plan(&self.d, p.k, &planes, (ys.0 as i64, ys.1 as i64), (xs.0 as i64, xs.1 as i64),
                                   [st[3], st[4]]);
            if rows.is_empty() {
                crate::count_decoded(0); // nothing stored there: nothing read
                return Ok(());
            }
            let addr = buf.as_mut_ptr() as usize;
            let id = self.engine_file(cx.engine)? as i64;
            let flat = engine_rows(&rows, addr, |_| Ok(id))?;
            let codec = engine::Codec { itemsize: item, big_endian: !self.d.little, gap: GAP, ..crate::codec_defaults() };
            let plan = engine::Plan::new(&flat, vec![codec], Vec::new(), (addr, buf.len())).map_err(engine_error)?;
            cx.read_jobs(&plan).map_err(engine_error)?;
            Ok(())
        })
    }

    fn close(&self, engine: &Engine) {
        if let Some(id) = self.file.lock().unwrap().take() {
            engine.cache.lock().unwrap().forget(id);
            engine.files.close(id);
        }
    }
}
