//! Micro-Manager image-per-file acquisitions through the Rust API:
//! `micro_reader_formats::micromanager::model::MmFiles` (Workplan RP6, MR56: the
//! acquisition, its images and metadata in Rust), its planes read through the plane set
//! (`planes`), as micro-reader's Python backend (`backends/micromanager.py`) drives them.
//!
//! The main file is a position's `metadata.txt`; one image per stage position (index
//! `series`), its planes stacked to t, c, z, a missing plane read as 0.

use std::path::Path;

use micro_reader_codecs::decode::HAS_LIBJPEG_TURBO;
use micro_reader_formats::micromanager::model::{MmFiles, OPEN_MEMBERS};

use crate::engine::Engine;
use crate::planes::Planes;
use crate::{fold_read, Channel, DType, FormatFile, ImageInfo, LevelInfo, Metadata, ReadContext, Result};

pub struct MicromanagerFile {
    model: MmFiles,
    planes: Planes,
    /// the plane set's number of each image
    set_images: Vec<usize>,
    dtype: Option<DType>,
}

impl MicromanagerFile {
    /// Image `k`'s information alone (read_unit asks per image: building every
    /// image's each time made opening a file of thousands of images quadratic).
    fn image_info(&self, k: usize) -> Option<ImageInfo> {
        let [nt, nc, nz] = self.model.sizes();
        let (ny, nx) = (self.model.shape_yx.0 as usize, self.model.shape_yx.1 as usize);
        let im = self.model.images.get(k)?;
        Some(ImageInfo {
            name: im.name.clone(),
            index: vec![("series", im.series as i64)],
            axes: "tczyx".into(),
            native_axes: String::new(),
            samples: 1,
            dtype: self.dtype.unwrap_or(DType::U8),
            levels: vec![LevelInfo { shape: vec![nt, nc, nz, ny, nx], tile: (ny, nx) }],
            own_name: im.own_name.clone(),
            main_scan: false,
            role: None,
            label: Some(im.label.clone()).filter(|l| !l.is_empty()),
            attachment: false,
            unreadable: self.dtype.is_none().then(|| format!(
                "pixel type {}: not one of the Rust API's types yet", self.model.dtype)),
        })
    }

    pub fn open(path: &Path) -> Result<Self> {
        let model = MmFiles::open(path, HAS_LIBJPEG_TURBO)?;
        let (ny, nx) = model.shape_yx;
        let set_images = model.images.iter().map(|im| {
            let planes: Vec<_> = im.planes.iter()
                .map(|&((t, c, z), ref p)| ((t as i64, c as i64, z as i64), p.clone(), Some(0)))
                .collect();
            model.plane_set.add_image(&planes, ny, nx, &model.dtype, 1, &im.name)
        }).collect();
        let planes = Planes::new(model.plane_set.clone(), OPEN_MEMBERS);
        let dtype = crate::dtype_of(&model.dtype);
        Ok(Self { model, planes, set_images, dtype })
    }
}

impl FormatFile for MicromanagerFile {
    fn named(&self, names: &[(usize, String)]) {
        for (k, name) in names {
            if let Some(&s) = self.set_images.get(*k) {
                self.model.plane_set.rename(s, name);
            }
        }
    }

    /// `_MMModelImage.read_unit`: (1, 1, 1) + the planes' (y, x) unit.
    fn read_unit(&self, image: usize, _level: usize) -> Option<Vec<usize>> {
        let (y, x) = self.model.unit?;
        Some(crate::plane_unit(&self.image_info(image)?, (y as usize, x as usize)))
    }

    fn check_members(&self, threads: usize) -> Result<(usize, Vec<String>)> {
        self.planes.check_members(&self.set_images, threads)
    }

    /// The plane files (`_MMImage._member_paths`, `PlaneImage`).
    fn member_files(&self) -> Vec<std::path::PathBuf> {
        self.model.images.iter().flat_map(|im| im.planes.iter().map(|(_, p)| p.clone())).collect()
    }

    /// The other positions' `metadata.txt` and `display_and_comments.txt`
    /// (`_MMFile._side_files`).
    fn side_files(&self) -> Vec<std::path::PathBuf> {
        self.model.side_files.clone()
    }

    fn format(&self) -> &str {
        "micromanager-files"           // image-per-file; MMStack stacks are TIFF's "micromanager"
    }

    fn images(&self) -> Vec<ImageInfo> {
        (0..self.model.images.len()).filter_map(|k| self.image_info(k)).collect()
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        self.model.acquisition.warnings.iter().map(|(k, text)| crate::Warning::of_kind(k, text.clone())).collect()
    }

    fn metadata(&self, image: usize) -> Result<Metadata> {
        let m = self.model.metadata(image)?;
        Ok(Metadata {
            pixel_sizes: m.pixel_sizes,
            stage_position: m.stage_position,
            channels: m.channels.into_iter().map(|(name, color)| Channel { name, color, ..Default::default() })
                .collect(),
            // a disagreement between the acquisition's sources (said once per image by File)
            warnings: m.warnings.into_iter().map(|(k, text)| crate::Warning::of_kind(k, text)).collect(),
            ..Default::default()
        })
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, _level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        let dtype = self.dtype.unwrap_or(DType::U8);
        fold_read(region, 1, dtype.itemsize(), out, |stored, strides, buf| {
            self.planes.read(cx, self.set_images[image], dtype, 1, stored, &strides, buf)
        })
    }

    fn close(&self, engine: &Engine) {
        self.planes.close(engine);
    }
}
