//! Zeiss CZI through the Rust API: `micro_reader_formats::czi::image::Czi` (the model
//! of Workplan RP1) and the read engine, as micro-reader's Python wrapper
//! (`backends/_czi_rust.py`) drives them, without Python.
//!
//! An image whose channels have different pixel types reads as micro-reader's
//! Python API reads it (`_stack.py`): its parts stacked along c in the type that
//! holds every part's values unchanged; each part reads in its own type too
//! (`File::parts`, Python `image.parts`).
//!
//! Not here yet: the canvas of all series, and the names of MR-2 (the model's names
//! are the provisional ones `_naming.py` finishes).

use std::path::Path;

use micro_reader_codecs::decode::HAS_JXRLIB;
use micro_reader_formats::czi::image::{Czi, Readable};
use micro_reader_formats::model::{plan_placed, PlacedTile};

use crate::engine::{self, Engine};
use crate::{engine_error, engine_rows, fold_read, promote, widen, DType, Error, ErrorKind, FormatFile, ImageInfo, LevelInfo, Metadata, OpenOptions,
            ReadContext, Result};

/// Uncompressed tiles go to the engine in row bands of this size, so a large plane
/// reads on several threads (czi.py's RAW_TASK_BYTES).
const BAND_BYTES: usize = 8 << 20;

pub struct CziFile {
    czi: Czi,
    /// the engine's number for the file
    file: u64,
    /// per image: the readable of each level, full resolution first
    levels: Vec<Vec<usize>>,
    /// per image: its parts when its channels have different pixel types
    stacks: Vec<Option<Stack>>,
    /// the plate the scenes' wells lay out (opened with `plates`)
    plates: Vec<crate::Plate>,
    /// what laying the plate out warned about
    plate_warnings: Vec<String>,
    /// the file and how it was opened (a canvas opens it again)
    path: std::path::PathBuf,
    mosaic: bool,
    plates_asked: bool,
}

/// An image whose channels have different pixel types: one level, its parts (one
/// readable per pixel type) stacked along c.
struct Stack {
    parts: Vec<usize>,
    /// per stored channel of the whole: (part, stored channel of that part)
    order: Vec<(usize, usize)>,
    /// the type that holds every part's values; None when there is none here
    dtype: Option<DType>,
}

impl CziFile {
    pub fn open(path: &Path, options: &OpenOptions, engine: &Engine) -> Result<Self> {
        let czi = Czi::open(path, options.mosaic, options.plates)?;
        Self::over(czi, path, options.mosaic, options.plates, engine)
    }

    /// The file over the model `czi` of `path`.
    fn over(czi: Czi, path: &Path, mosaic: bool, plates_asked: bool, engine: &Engine) -> Result<Self> {
        let name = path.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
            format!("{}: the read engine needs a path in Unicode", path.display())))?;
        let file = engine.files.open(name)
            .map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", path.display())))?;
        let levels = czi.images.iter().map(|im| im.levels.clone()).collect();
        let stacks = czi.images.iter().map(|im| (!im.parts.is_empty()).then(|| {
            let parts: Vec<usize> = im.parts.iter().map(|p| p.0).collect();
            let dtype = parts.iter().map(|&r| Some(czi.readables[r].dtype))
                .reduce(|a, b| promote(a?, b?)).flatten();
            Stack { parts, order: im.part_order.clone(), dtype }
        })).collect();
        // `_RustCziFile._plate`: the layout grown to hold every well
        let mut plate_warnings = Vec::new();
        let plates = czi.plate.iter().map(|p| {
            let wells: Vec<(usize, usize)> = p.wells.iter().map(|(r, c, _)| (*r as usize, *c as usize)).collect();
            let (row_names, column_names, warned) = crate::spatial::layout_names(
                p.rows.max(0) as usize, p.columns.max(0) as usize, &wells, &path.display().to_string());
            plate_warnings.extend(warned);
            crate::Plate {
                name: String::new(), row_names, column_names, acquisitions: Vec::new(),
                wells: p.wells.iter().map(|(r, c, name)| crate::Well { row: *r as usize, column: *c as usize, name: name.clone() })
                    .collect(),
            }
        }).collect();
        Ok(Self { czi, file, levels, stacks, plates, plate_warnings, path: path.to_path_buf(), mosaic, plates_asked })
    }
}

impl FormatFile for CziFile {
    fn format(&self) -> &str {
        "czi"
    }

    /// `_RustCziImage.origin` (the readable's box corner, (y, x)) and a level's `zoom`.
    fn image_facts(&self, image: usize, level: usize) -> crate::ImageFacts {
        let rid = match &self.stacks[image] {
            Some(st) if level == 0 => Some(st.parts[0]),
            _ => self.levels.get(image).and_then(|l| l.get(level)).copied(),
        };
        rid.map_or_else(Default::default, |r| {
            let rd = &self.czi.readables[r];
            crate::ImageFacts { origin: Some((rd.origin.1, rd.origin.0)), zoom: rd.zoom, ..Default::default() }
        })
    }

    /// `_RustCziFile.damage`: the damage report, empty for a sound file.
    fn file_facts(&self) -> crate::FileFacts {
        crate::FileFacts { damage: Some(self.czi.damage()), ..Default::default() }
    }

    /// Damage a read found (the file was only checked on a sample at open), once.
    fn late_warnings(&self) -> Vec<crate::Warning> {
        self.czi.take_late_warning().map(|t| crate::Warning::new(crate::Category::DamagedFile, t)).into_iter().collect()
    }

    fn images(&self) -> Vec<ImageInfo> {
        self.czi.images.iter().zip(&self.stacks).map(|(im, stack)| {
            let first = &self.czi.readables[match stack {
                Some(st) => st.parts[0],
                None => im.levels[0],
            }];
            let (dtype, levels, unreadable) = match stack {
                // one level: the first part's shape with the whole's channels
                Some(st) => {
                    let mut shape = folded(&first.level.shape, first.samples);
                    shape[1] = st.order.len() * first.samples;
                    let why = st.dtype.is_none().then(|| format!(
                        "channels of pixel types {} no one pixel type here holds unchanged",
                        st.parts.iter().map(|&r| self.czi.readables[r].dtype.name()).collect::<Vec<_>>().join(", ")));
                    (st.dtype.unwrap_or(first.dtype), vec![LevelInfo { shape, tile: first.level.tile() }], why)
                }
                None => (first.dtype, im.levels.iter().map(|&r| {
                    let rd = &self.czi.readables[r];
                    LevelInfo { shape: folded(&rd.level.shape, rd.samples), tile: rd.level.tile() }
                }).collect(), None),
            };
            ImageInfo {
                name: im.name.clone(),
                index: im.index.clone(),
                axes: first.axes.trim_end_matches('s').to_string(),
                native_axes: first.axes.to_string(),
                samples: first.samples,
                dtype,
                levels,
                own_name: im.own_name.clone(),
                main_scan: false,
                role: None,
                label: im.label.clone(),
                attachment: im.attachment,
                unreadable,
            }
        }).collect()
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        // a damaged directory is `DamagedFileWarning`, an unreadable label or preview a
        // plain warning; the layout's warnings `PlateLayoutWarning`
        self.czi.warnings.iter().map(|t| crate::Warning::new(
            if t.starts_with("DAMAGED CZI FILE") { crate::Category::DamagedFile } else { crate::Category::User }, t.clone()))
            .chain(self.plate_warnings.iter().map(|t| crate::Warning::new(crate::Category::PlateLayout, t.clone())))
            .collect()
    }

    /// An image of mixed pixel types: one part per pixel type (`_czi_rust`'s
    /// `_RustCziImage` parts of a `ChannelStack`), each one readable, index `part`.
    fn parts(&self, image: usize) -> Vec<ImageInfo> {
        let im = &self.czi.images[image];
        im.parts.iter().map(|(r, name, index)| {
            let rd = &self.czi.readables[*r];
            ImageInfo {
                name: name.clone(),
                index: index.clone(),
                axes: rd.axes.trim_end_matches('s').to_string(),
                native_axes: rd.axes.to_string(),
                samples: rd.samples,
                dtype: rd.dtype,
                levels: vec![LevelInfo { shape: folded(&rd.level.shape, rd.samples), tile: rd.level.tile() }],
                own_name: None,
                main_scan: false,
                role: None,
                label: None,
                attachment: im.attachment,
                unreadable: None,
            }
        }).collect()
    }

    /// `_RustCziFile.canvas(**key)`: every full-resolution subblock with these values of
    /// the key dimensions (rotation, view, illumination, phase, block) on one canvas, as
    /// a file of that one image, "<file name> canvas", its index the key.
    fn canvas(&self, key: &[(&str, i64)], engine: &Engine) -> Result<Box<dyn FormatFile>> {
        use micro_reader_formats::czi::image::{CziImage, KEY_DIMS};
        use micro_reader_formats::text::repr;
        let list = |names: &[&str]| format!("[{}]", names.iter().map(|n| repr(n)).collect::<Vec<_>>().join(", "));
        let mut takes: Vec<&str> = KEY_DIMS.iter().map(|(n, _)| *n).collect();
        takes.sort_unstable();
        let mut unknown: Vec<&str> = key.iter().map(|(k, _)| *k).filter(|k| !takes.contains(k)).collect();
        unknown.sort_unstable();
        unknown.dedup();
        if !unknown.is_empty() {
            return Err(Error::new(ErrorKind::Argument, format!(
                "canvas: unknown indices {}; it takes {}", list(&unknown), list(&takes))));
        }
        let missing: Vec<&str> = self.czi.levels.iter().copied()
            .filter(|l| takes.contains(l) && !key.iter().any(|(k, _)| k == l)).collect();
        if let Some(first) = missing.first() {
            return Err(Error::new(ErrorKind::Argument, format!(
                "{} has several {}s: canvas({first}=...) picks one", repr(&self.path.to_string_lossy()),
                missing.join(" and "))));
        }
        let mut czi = Czi::open(&self.path, self.mosaic, self.plates_asked)?;
        let wanted: Vec<(String, i32)> = key.iter().map(|(k, v)| (k.to_string(), *v as i32)).collect();
        let rid = czi.canvas(&wanted).map_err(|e| Error::new(ErrorKind::Argument, e.message))?;
        let index = key.iter().map(|(k, v)| (KEY_DIMS.iter().find(|(n, _)| n == k).map(|(n, _)| *n).unwrap(), *v))
            .collect();
        let base = self.path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        czi.images = vec![CziImage { name: format!("{base} canvas"), index, own_name: None, label: None,
                                     levels: vec![rid], parts: Vec::new(), part_order: Vec::new(), attachment: false }];
        czi.plate = None;
        Ok(Box::new(CziFile::over(czi, &self.path, self.mosaic, self.plates_asked, engine)?))
    }

    /// `_RustCziFile._mosaic_levels`: the model's levels of a series a mosaic places.
    fn mosaic_levels(&self, series: i64, _images: &[usize]) -> Option<usize> {
        self.czi.mosaic_series.iter().find(|(s, _)| *s as i64 == series).map(|(_, n)| *n)
    }

    fn part_metadata(&self, image: usize, part: usize) -> Result<Metadata> {
        Ok(self.czi.metadata(self.czi.images[image].parts[part].0))
    }

    fn read_part(&self, cx: &ReadContext<'_>, image: usize, part: usize, _level: usize, region: &[(usize, usize)],
                 out: &mut [u8]) -> Result<()> {
        self.read_readable(cx, &self.czi.readables[self.czi.images[image].parts[part].0], region, out)
    }

    fn plates(&self) -> Vec<crate::Plate> {
        self.plates.clone()
    }

    fn metadata(&self, image: usize) -> Result<Metadata> {
        let Some(st) = &self.stacks[image] else {
            return Ok(self.czi.metadata(self.levels[image][0]));
        };
        // the first part's, with the channels in the whole's order
        let parts: Vec<Metadata> = st.parts.iter().map(|&r| self.czi.metadata(r)).collect();
        let mut md = parts[0].clone();
        md.channels = st.order.iter().map(|&(k, j)| parts[k].channels.get(j).cloned().unwrap_or_default())
            .collect();
        Ok(md)
    }

    /// Each timepoint's position (issue #40, point 6); a stack's, its first part's.
    fn plane_positions(&self, image: usize) -> Result<Option<crate::PlanePositions>> {
        let r = match &self.stacks[image] {
            Some(st) => st.parts[0],
            None => self.levels[image][0],
        };
        Ok(self.czi.plane_positions(r))
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        match &self.stacks[image] {
            Some(st) => self.read_stack(cx, st, region, out),
            None => self.read_readable(cx, &self.czi.readables[self.levels[image][level]], region, out),
        }
    }

    /// `_czi_rust._declare_coordinate_systems`: the stage, always (the model's position
    /// index 0).
    fn coordinate_systems(&self) -> Vec<crate::CoordinateSystem> {
        vec![crate::CoordinateSystem::new("stage")]
    }

    fn close(&self, engine: &Engine) {
        engine.cache.lock().unwrap().forget(self.file);
        engine.files.close(self.file);
    }
}

impl CziFile {
    /// `region` over (t, folded c, z, y, x) of readable `rd`.
    fn read_readable(&self, cx: &ReadContext<'_>, rd: &Readable, region: &[(usize, usize)],
                     out: &mut [u8]) -> Result<()> {
        fold_read(region, rd.samples, rd.dtype.itemsize(), out, |stored, strides, buf| {
            self.read_stored(cx, rd, stored, &strides, buf)
        })
    }

    /// `region` over (t, folded c, z, y, x) of a stack: folded channel k of the whole
    /// is sample k % S of stored channel k / S, which is a part's stored channel; each
    /// run of channels from one part reads in the part's type and widens.
    fn read_stack(&self, cx: &ReadContext<'_>, st: &Stack, region: &[(usize, usize)], out: &mut [u8])
        -> Result<()> {
        let to = st.dtype.expect("images() marks a stack without a common type unreadable");
        let n = |d: usize| region[d].1 - region[d].0;
        let px = n(2) * n(3) * n(4);
        let s = self.czi.readables[st.parts[0]].samples;
        // a folded channel of the whole -> (part, folded channel of the part)
        let place = |k: usize| {
            let (p, j) = st.order[k / s];
            (p, j * s + k % s)
        };
        let (a, b) = region[1];
        let mut k = a;
        while k < b {
            let (p, c) = place(k);
            let mut m = 1;
            while k + m < b && place(k + m) == (p, c + m) {
                m += 1;
            }
            let rd = &self.czi.readables[st.parts[p]];
            let mut part = region.to_vec();
            part[1] = (c, c + m);
            let (fi, ti) = (rd.dtype.itemsize(), to.itemsize());
            let mut tmp = vec![0u8; n(0) * m * px * fi];
            self.read_readable(cx, rd, &part, &mut tmp)?;
            for t in 0..n(0) {
                let src = &tmp[t * m * px * fi..(t + 1) * m * px * fi];
                let at = (t * n(1) + (k - a)) * px * ti;
                widen(src, rd.dtype, &mut out[at..at + m * px * ti], to);
            }
            k += m;
        }
        Ok(())
    }

    /// `region` over (t, stored c, z, y, x) into an output of byte `strides` along
    /// (t, stored c, z, y, x, sample).
    fn read_stored(&self, cx: &ReadContext<'_>, rd: &Readable, region: &[(usize, usize)], strides: &[i64; 6],
                   out: &mut [u8]) -> Result<()> {
        let (s, item) = (rd.samples, rd.dtype.itemsize());
        let mut resolve = |t: &PlacedTile| self.czi.resolve(t, rd, u64::MAX, HAS_JXRLIB);
        let (rows, left) = plan_placed(&rd.level, &region[..3], region[3], region[4], s, item,
                                       strides, BAND_BYTES, &mut resolve)?;
        if !left.is_empty() {
            return Err(Error::new(ErrorKind::Unsupported, format!(
                "{}: {} pieces the read engine cannot decode (JPEG XR without jxrlib)",
                self.czi.path.display(), left.len())));
        }
        if rows.is_empty() {
            crate::count_decoded(0); // nothing stored there: nothing read
            return Ok(());
        }
        let addr = out.as_mut_ptr() as usize;
        let flat = engine_rows(&rows, addr, |_| Ok(self.file as i64))?;
        // subblocks over the memory budget are not decoded whole (`czi._draw`): zstd and
        // LZW streamed by rows, JPEG XL and JPEG with restart markers by area
        let limit = crate::memory::stream_bytes();
        let band = (8usize << 20).min(crate::memory::limit() / 4);
        let codecs = rd.level.codecs.iter().map(|spec| crate::codec(spec).map(|mut c| {
            match c.kind {
                engine::Kind::Zstd | engine::Kind::ZstdCzi | engine::Kind::Lzw => c.stream = limit,
                engine::Kind::Jpeg | engine::Kind::Jxl => (c.stream, c.area) = (limit, band),
                _ => {}
            }
            c
        })).collect::<Result<Vec<_>>>()?;
        let plan = engine::Plan::new(&flat, codecs, Vec::new(), (addr, out.len())).map_err(engine_error)?;
        cx.read_jobs(&plan).map_err(engine_error)?;
        Ok(())
    }
}

/// A level's stored shape (t, c, z, y, x[, samples]) with the samples folded into c.
fn folded(shape: &[usize], samples: usize) -> Vec<usize> {
    let mut out = shape[..5].to_vec();
    out[1] *= samples;
    out
}
