//! MetaMorph `.nd` sets through the Rust API:
//! `micro_reader_formats::metamorph::model::NdFiles` (Workplan RP6, MR56: the set, its
//! images and metadata in Rust), the members' planes read through the plane set
//! (`planes`), as micro-reader's Python backend (`backends/metamorph.py`) drives them.
//!
//! One image per stage position (index `series`), each wavelength's member files
//! stacked to t, c, z. A position whose wavelengths have different z samplings that
//! share no grid is listed but not readable whole: its parts are (`File::parts`, Python
//! `image.parts`), one per z sampling, index `part`.

use std::path::Path;

use micro_reader_codecs::decode::HAS_LIBJPEG_TURBO;
use micro_reader_formats::metamorph::model::{NdFiles, OPEN_MEMBERS};
use micro_reader_formats::tiff::fileset::At;

use crate::engine::Engine;
use crate::planes::Planes;
use crate::{fold_read, Channel, DType, FormatFile, ImageInfo, LevelInfo, Metadata, ReadContext, Result};

pub struct MetamorphFile {
    model: NdFiles,
    planes: Planes,
    /// the model's number and the plane set's number of each image (the wholes)
    listed: Vec<(usize, Option<usize>)>,
    /// per whole listed: its parts' model and plane set numbers (none when it is not ragged)
    parts: Vec<Vec<(usize, Option<usize>)>>,
    dtype: Option<DType>,
}

impl MetamorphFile {
    pub fn open(path: &Path) -> Result<Self> {
        let model = NdFiles::open(path, HAS_LIBJPEG_TURBO)?;
        let (ny, nx) = model.shape_yx;
        let added = |k: usize| {
            let im = &model.images[k];
            let set = im.readable.then(|| {
                let planes: Vec<_> = im.planes.iter().map(|&((t, c, z), (ref p, i, n))| {
                    ((t as i64, c as i64, z as i64), p.clone(), At::Stack(i, n))
                }).collect();
                model.plane_set.add_planes(&planes, ny, nx, &model.dtype, 1, &im.name)
            });
            (k, set)
        };
        let (mut listed, mut parts) = (Vec::new(), Vec::new());
        for (k, im) in model.images.iter().enumerate().filter(|(_, im)| im.whole.is_none()) {
            listed.push(added(k));
            parts.push(im.parts.iter().map(|&p| added(p)).collect());
        }
        let planes = Planes::new(model.plane_set.clone(), OPEN_MEMBERS);
        let dtype = crate::dtype_of(&model.dtype);
        Ok(Self { model, planes, listed, parts, dtype })
    }

    /// The listing of the model's image `k`, on the plane set as `set`.
    fn info_of(&self, k: usize, set: Option<usize>) -> ImageInfo {
        let (ny, nx) = (self.model.shape_yx.0 as usize, self.model.shape_yx.1 as usize);
        let im = &self.model.images[k];
        let mut index = vec![("series", im.series as i64)];
        if let Some(p) = im.part {
            index.push(("part", p as i64));
        }
        let (nt, nc, nz) = im.shape;
        ImageInfo {
            name: im.name.clone(),
            index,
            axes: "tczyx".into(),
            native_axes: String::new(),
            samples: 1,
            dtype: self.dtype.unwrap_or(DType::U8),
            levels: vec![LevelInfo { shape: vec![nt, nc, nz, ny, nx], tile: (ny, nx) }],
            own_name: im.own_name.clone(),
            main_scan: false,
            role: None,
            label: im.label.clone(),
            attachment: false,
            unreadable: if self.dtype.is_none() {
                Some(format!("pixel type {}: not one of the Rust API's types yet", self.model.dtype))
            } else if set.is_none() {
                Some(crate::RAGGED.to_string())
            } else {
                None
            },
        }
    }

    /// The metadata of the model's image `k`.
    fn metadata_of(&self, k: usize) -> Result<Metadata> {
        let m = self.model.metadata(k)?;
        Ok(Metadata {
            pixel_sizes: m.pixel_sizes,
            stage_position: m.stage_position,
            channels: m.channels.into_iter().map(|name| Channel { name, ..Default::default() }).collect(),
            // a member's own metadata warnings and the .nd file's disagreements, each said
            // once by the model
            warnings: m.warnings.into_iter().map(|(k, text)| crate::Warning::of_kind(k, text)).collect(),
            ..Default::default()
        })
    }

    /// Reads the plane set's image `set`.
    fn read_set(&self, cx: &ReadContext<'_>, set: Option<usize>, region: &[(usize, usize)], out: &mut [u8])
                -> Result<()> {
        let dtype = self.dtype.unwrap_or(DType::U8);
        // an unreadable image never reaches here (`File::read` refuses it)
        let Some(set) = set else { return Ok(()) };
        fold_read(region, 1, dtype.itemsize(), out, |stored, strides, buf| {
            self.planes.read(cx, set, dtype, 1, stored, &strides, buf)
        })
    }
}

impl FormatFile for MetamorphFile {
    fn named(&self, names: &[(usize, String)]) {
        for (k, name) in names {
            if let Some(&(_, Some(s))) = self.listed.get(*k) {
                self.model.plane_set.rename(s, name);
            }
        }
    }

    /// `_NDModelImage.read_unit`: (1, 1, 1) + the planes' (y, x) unit.
    fn read_unit(&self, image: usize, _level: usize) -> Option<Vec<usize>> {
        let (y, x) = self.model.unit?;
        let &(k, set) = self.listed.get(image)?;
        Some(crate::plane_unit(&self.info_of(k, set), (y as usize, x as usize)))
    }

    /// The stack files the positions' planes are in, their parts' too (`_NDImage`'s
    /// `_member_paths`, `PlaneImage`).
    fn member_files(&self) -> Vec<std::path::PathBuf> {
        self.model.images.iter().flat_map(|im| im.planes.iter().map(|(_, p)| p.0.clone())).collect()
    }

    /// The set's `_thumb` previews (`_NDFile._side_files`): images on their own when opened.
    fn side_files(&self) -> Vec<std::path::PathBuf> {
        self.model.side_files.clone()
    }

    fn format(&self) -> &str {
        "metamorph"
    }

    fn images(&self) -> Vec<ImageInfo> {
        self.listed.iter().map(|&(k, set)| self.info_of(k, set)).collect()
    }

    fn check_members(&self, threads: usize) -> Result<(usize, Vec<String>)> {
        let sets: Vec<usize> = self.listed.iter().zip(&self.parts)
            .flat_map(|(w, ps)| std::iter::once(w).chain(ps)).filter_map(|(_, set)| *set).collect();
        self.planes.check_members(&sets, threads)
    }

    fn parts(&self, image: usize) -> Vec<ImageInfo> {
        self.parts[image].iter().map(|&(k, set)| self.info_of(k, set)).collect()
    }

    fn part_metadata(&self, image: usize, part: usize) -> Result<Metadata> {
        self.metadata_of(self.parts[image][part].0)
    }

    fn read_part(&self, cx: &ReadContext<'_>, image: usize, part: usize, _level: usize, region: &[(usize, usize)],
                 out: &mut [u8]) -> Result<()> {
        self.read_set(cx, self.parts[image][part].1, region, out)
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        self.model.set.warnings.iter().map(|(k, text)| crate::Warning::of_kind(k, text.clone())).collect()
    }

    fn metadata(&self, image: usize) -> Result<Metadata> {
        self.metadata_of(self.listed[image].0)
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, _level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        self.read_set(cx, self.listed[image].1, region, out)
    }

    fn close(&self, engine: &Engine) {
        self.planes.close(engine);
    }
}
