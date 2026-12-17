//! `resolutions="all"` (micro-reader's Python `open(resolutions="all")`): every
//! resolution level of an image listed as an image of its own, right after its full
//! resolution, its index `resolution` k.
//!
//! A level image's levels are the pyramid from its own level down (`levels[0]` is its
//! own shape); its metadata is the full resolution's with the pixel sizes scaled by the
//! shape ratio along x, y and z (Python `Image.metadata` of a level); its edges are its
//! full resolution's, keyed alike, so they are given once, for the full resolution.
//! Formats that do not list levels in Python (VSI, KLB, FluoView tiling sets ...) list
//! their full resolutions only, as with `resolutions="base"`.

use std::path::Path;

use crate::engine::Engine;
use crate::{CoordinateSystem, FormatFile, ImageInfo, Metadata, Plate, Quantity, ReadContext, Result};

/// The formats whose Python backend lists the levels with `resolutions="all"`.
pub const LISTS_LEVELS: [&str; 12] = ["tiff", "czi", "mrxs", "vms", "ndpis", "dicom", "trestle", "bdv", "hdf5",
                                      "ims", "luxendo", "ilastik"];

/// A format's file with each image's lower levels listed as images of their own.
pub(crate) struct AllLevels {
    inner: Box<dyn FormatFile>,
    /// per image listed: (the format's image, its level)
    at: Vec<(usize, usize)>,
    images: Vec<ImageInfo>,
}

impl AllLevels {
    pub(crate) fn new(inner: Box<dyn FormatFile>) -> Self {
        let (mut images, mut at) = (Vec::new(), Vec::new());
        for (k, im) in inner.images().into_iter().enumerate() {
            let levels = im.levels.clone();
            images.push(im.clone());
            at.push((k, 0));
            for lv in 1..levels.len() {
                let mut level = im.clone();
                level.levels = levels[lv..].to_vec();
                level.index.retain(|(name, _)| *name != "resolution");
                level.index.push(("resolution", lv as i64));
                images.push(level);
                at.push((k, lv));
            }
        }
        Self { inner, at, images }
    }
}

/// The metadata of a level whose pixels are `base` / `level` (shapes over t, c, z, y, x)
/// times larger along x, y and z than level 0's (Python `Metadata.scaled`).
pub(crate) fn scaled(mut md: Metadata, base: &[usize], level: &[usize]) -> Metadata {
    for (axis, q) in md.pixel_sizes.iter_mut() {
        let at = match axis {
            'z' => 2,
            'y' => 3,
            'x' => 4,
            _ => continue,
        };
        if let (Some(&b), Some(&l)) = (base.get(at), level.get(at)) {
            if l > 0 {
                *q = Quantity { value: q.value * (b as f64 / l as f64), unit: q.unit };
            }
        }
    }
    md
}

impl FormatFile for AllLevels {
    fn format(&self) -> &str {
        self.inner.format()
    }

    fn images(&self) -> Vec<ImageInfo> {
        self.images.clone()
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        self.inner.warnings()
    }

    fn metadata(&self, image: usize) -> Result<Metadata> {
        let (k, lv) = self.at[image];
        let md = self.inner.metadata(k)?;
        if lv == 0 {
            return Ok(md);
        }
        let own = &self.images[image].levels[0].shape;
        let base = self.images.iter().zip(&self.at).find(|(_, a)| **a == (k, 0)).map(|(im, _)| &im.levels[0].shape);
        Ok(base.map_or(md.clone(), |b| scaled(md, b, own)))
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        let (k, lv) = self.at[image];
        self.inner.read(cx, k, lv + level, region, out)
    }

    fn close(&self, engine: &Engine) {
        self.inner.close(engine)
    }

    /// A level's planes lie where the full resolution's do (as its position).
    fn plane_positions(&self, image: usize) -> Result<Option<crate::PlanePositions>> {
        self.inner.plane_positions(self.at[image].0)
    }

    fn coordinate_systems(&self) -> Vec<CoordinateSystem> {
        self.inner.coordinate_systems()
    }

    fn edges(&self, image: usize) -> Vec<(usize, [[f64; 4]; 3])> {
        match self.at[image] {
            (k, 0) => self.inner.edges(k),
            _ => Vec::new(),
        }
    }

    fn plates(&self) -> Vec<Plate> {
        self.inner.plates()
    }

    fn path(&self) -> Option<&Path> {
        self.inner.path()
    }

    fn member_files(&self) -> Vec<std::path::PathBuf> {
        self.inner.member_files()
    }

    fn side_files(&self) -> Vec<std::path::PathBuf> {
        self.inner.side_files()
    }

    fn read_unit(&self, image: usize, level: usize) -> Option<Vec<usize>> {
        let (k, lv) = self.at[image];
        self.inner.read_unit(k, lv + level)
    }

    fn exact_reads(&self, image: usize, level: usize) -> bool {
        let (k, lv) = self.at[image];
        self.inner.exact_reads(k, lv + level)
    }

    fn image_facts(&self, image: usize, level: usize) -> crate::ImageFacts {
        let (k, lv) = self.at[image];
        self.inner.image_facts(k, lv + level)
    }

    fn file_facts(&self) -> crate::FileFacts {
        self.inner.file_facts()
    }

    fn late_warnings(&self) -> Vec<crate::Warning> {
        self.inner.late_warnings()
    }

    fn open_members(&self) -> usize {
        self.inner.open_members()
    }

    fn named(&self, names: &[(usize, String)]) {
        let full: Vec<(usize, String)> = names.iter()
            .filter_map(|(image, name)| self.at.get(*image).filter(|(_, lv)| *lv == 0).map(|(k, _)| (*k, name.clone())))
            .collect();
        self.inner.named(&full);
    }

    fn canvas(&self, key: &[(&str, i64)], engine: &Engine) -> Result<Box<dyn FormatFile>> {
        self.inner.canvas(key, engine)
    }

    fn check_members(&self, threads: usize) -> Result<(usize, Vec<String>)> {
        self.inner.check_members(threads)
    }

    fn mosaic_levels(&self, series: i64, images: &[usize]) -> Option<usize> {
        let inner: Vec<usize> = images.iter().map(|&k| self.at[k].0).collect();
        self.inner.mosaic_levels(series, &inner)
    }

    fn parts(&self, image: usize) -> Vec<ImageInfo> {
        match self.at[image] {
            (k, 0) => self.inner.parts(k),
            _ => Vec::new(),
        }
    }

    fn part_metadata(&self, image: usize, part: usize) -> Result<Metadata> {
        self.inner.part_metadata(self.at[image].0, part)
    }

    fn read_part(&self, cx: &ReadContext<'_>, image: usize, part: usize, level: usize, region: &[(usize, usize)],
                 out: &mut [u8]) -> Result<()> {
        self.inner.read_part(cx, self.at[image].0, part, level, region, out)
    }
}
