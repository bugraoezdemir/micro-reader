//! DICOM whole-slide images through the Rust API: `micro_reader_formats::dicom::slide`
//! (the series, its instances, levels, tile grids, codecs and metadata in Rust: a
//! `FileModel`) and the read engine, as micro-reader's Python backend
//! (`backends/dicom.py`) drives them.
//!
//! One image per scan or associated image (label, overview, thumbnail: an attachment),
//! its levels full size first; a tile the series does not store reads as 0. A file
//! that is DICOM but not a whole-slide image is refused by the model, by name.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use micro_reader_formats::model::{self as model, FileModel, Naming, Region, Storage};

use crate::engine::{self, Engine};
use crate::{engine_error, engine_rows, fold_read_samples, Error, ErrorKind, FormatFile, ImageInfo, LevelInfo, Metadata,
            ReadContext, Result};

pub struct DicomFile {
    m: FileModel,
    stem: String,
    files: Mutex<HashMap<usize, u64>>,
}

impl DicomFile {
    /// Image `k`'s information alone (read_unit asks per image: building every
    /// image's each time made opening a file of thousands of images quadratic).
    fn image_info(&self, k: usize) -> Option<ImageInfo> {
        let im = self.m.images.get(k)?;
        let samples = self.samples(k);
        let grid = im.levels.iter().all(|l| matches!(l.storage, Storage::Grid(_)));
        Some(ImageInfo {
            name: match &im.naming {
                Naming::MainScan => self.stem.clone(),
                Naming::Own(name) => name.clone(),
            },
            index: im.index.clone(),
            axes: "tczyx".into(),
            native_axes: im.axes.to_string(),
            samples,
            dtype: im.dtype,
            levels: im.levels.iter().map(|l| LevelInfo {
                shape: vec![1, l.shape[0] * samples, l.shape[1], l.shape[2], l.shape[3]],
                tile: l.tile(),
            }).collect(),
            own_name: match &im.naming { Naming::Own(n) => Some(n.clone()), Naming::MainScan => None },
            main_scan: matches!(im.naming, Naming::MainScan),
            role: im.role.map(String::from),
            label: None,
            attachment: im.role.is_some(),
            unreadable: (!grid).then(|| "a level not stored on a tile grid".to_string()),
        })
    }

    /// A series (any of its instances) or a folder of them / a DICOMDIR.
    pub fn open(path: &Path) -> Result<Self> {
        // a refusal stays one (a DICOM instance of another class: UnsupportedFormatError,
        // as in Python); anything else is a damaged file, named
        let m = micro_reader_formats::dicom::slide::open(path).map_err(|e| match e.kind {
            ErrorKind::Unsupported => e,
            _ => Error::new(ErrorKind::Malformed, format!("{}: {e}", path.display())),
        })?;
        let stem = m.path.file_stem().map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        Ok(Self { m, stem, files: Mutex::new(HashMap::new()) })
    }

    fn engine_file(&self, engine: &Engine, k: usize) -> Result<u64> {
        let mut files = self.files.lock().unwrap();
        if let Some(&id) = files.get(&k) {
            return Ok(id);
        }
        let p = self.m.files.get(k).ok_or_else(|| Error::new(ErrorKind::Malformed,
            format!("a DICOM read plan names file {k}, which the series does not list")))?;
        let text = p.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
            format!("{}: the read engine needs a path in Unicode", p.display())))?;
        let id = engine.files.open(text).map_err(|e| Error::new(ErrorKind::Io, format!("{text}: {e}")))?;
        files.insert(k, id);
        Ok(id)
    }

    fn samples(&self, image: usize) -> usize {
        let im = &self.m.images[image];
        if im.axes.ends_with('s') { im.levels[0].shape[4] } else { 1 }
    }
}

impl FormatFile for DicomFile {
    /// `_DicomImage`'s read unit: a tile, every sample.
    fn read_unit(&self, image: usize, level: usize) -> Option<Vec<usize>> {
        crate::tiled_unit(&self.image_info(image)?, level)
    }

    /// Every file of the series (Python `_DicomImage._member_paths`: the model's files).
    fn member_files(&self) -> Vec<PathBuf> {
        self.m.files.clone()
    }

    fn format(&self) -> &str {
        self.m.format
    }

    fn images(&self) -> Vec<ImageInfo> {
        (0..self.m.images.len()).filter_map(|k| self.image_info(k)).collect()
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        self.m.warnings.iter().map(|t| crate::Warning::new(crate::Category::User, t.clone())).collect()
    }

    /// `_DicomImage._read_metadata`: the position only where a coordinate system
    /// places it.
    fn metadata(&self, image: usize) -> Result<Metadata> {
        let mut md = self.m.images[image].metadata.clone();
        if md.coordinate_system.is_none() {
            md.position.clear();
        }
        Ok(md)
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        let im = &self.m.images[image];
        let lv = &im.levels[level];
        let samples = self.samples(image);
        let item = im.dtype.itemsize();
        // only the samples asked for (a sixth range in `stored`: one channel of an RGB slide)
        fold_read_samples(region, samples, item, out, |stored, st, buf| {
            if stored[0].0 > 0 {
                return Ok(());
            }
            let s = stored.get(5).copied().unwrap_or((0, samples));
            let r = Region { c: stored[1], z: stored[2], y: stored[3], x: stored[4], s };
            let (rows, _missing) = model::plan(lv, r, [st[1], st[2], st[3], st[4], st[5]]);
            if rows.is_empty() {
                crate::count_decoded(0); // nothing stored there: nothing read
                return Ok(());
            }
            let addr = buf.as_mut_ptr() as usize;
            let flat = engine_rows(&rows, addr, |f| Ok(self.engine_file(cx.engine, f as usize)? as i64))?;
            let codecs = lv.codecs.iter().map(crate::codec).collect::<Result<Vec<_>>>()?;
            let plan = engine::Plan::new(&flat, codecs, Vec::new(), (addr, buf.len())).map_err(engine_error)?;
            cx.read_jobs(&plan).map_err(engine_error)?;
            Ok(())
        })
    }

    /// `_DicomFile._declare_coordinate_systems`: one slide system per frame of reference
    /// that places images ("slide", or "slide-1", "slide-2", ... when there are several).
    fn coordinate_systems(&self) -> Vec<crate::CoordinateSystem> {
        self.m.systems.iter().map(|s| crate::CoordinateSystem::new(crate::spatial::system_id(s, &[]))).collect()
    }

    /// The series' folder (`_DicomFile.path`).
    fn path(&self) -> Option<&std::path::Path> {
        Some(&self.m.path)
    }

    /// A slide whose image axes are turned or mirrored on the slide: an affine edge
    /// into its slide system instead of a position.
    fn edges(&self, image: usize) -> Vec<(usize, [[f64; 4]; 3])> {
        self.m.images[image].edges.iter().map(|e| (e.system, e.matrix)).collect()
    }

    fn close(&self, engine: &Engine) {
        for (_, id) in self.files.lock().unwrap().drain() {
            engine.cache.lock().unwrap().forget(id);
            engine.files.close(id);
        }
    }
}
