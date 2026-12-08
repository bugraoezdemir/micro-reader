//! Leica files through the Rust API: `micro_reader_formats::lif::model::Leica` (Workplan
//! RP3, MR56: the images and read plans in Rust) and the read engine, as micro-reader's
//! Python wrapper (`backends/_lif_model.py`) drives them.
//!
//! LIF, LOF, LIFEXT and the XML sets (XLIF, XLEF, XLCF) with the files they reference.
//! Memory blocks in files and XLIF blocks of LOF frame files are read by the engine;
//! XLIF blocks of TIFF, JPEG, PNG or BMP frame files and layouts the engine does not
//! express are read in Rust without it (`leica_frames::read`). With `mosaic`, a tile
//! scan is one image: its tiles placed at their corners, later tiles on top, as
//! micro-reader's Python `Mosaic` places them.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use micro_reader_formats::lif::model::{Image, Leica};

use crate::engine::{self, Engine};
use crate::leica_frames::{self, Frames};
use crate::{engine_error, engine_rows, fold_read, Channel, DType, Error, ErrorKind, FormatFile, ImageInfo,
            LevelInfo, Metadata, OpenOptions, ReadContext, Result};

/// Planes are read in row bands of about this size (`lif.RAW_TASK_BYTES`).
const RAW_TASK_BYTES: u64 = 8 << 20;
/// Bytes worth skipping rather than issuing one more read (`lif.SEPARATE_READ_BYTES`).
const SEPARATE_READ_BYTES: u64 = 32 << 10;

pub struct LifFile {
    m: Leica,
    /// decoded TIFF / JPEG / PNG / BMP frame files of XLIF blocks
    frames: Frames,
    /// the engine's number of each file read, opened when first read
    files: Mutex<HashMap<PathBuf, u64>>,
}

/// The size of the image's `s` axis (1 without one).
fn samples(im: &Image) -> usize {
    im.axes.chars().position(|a| a == 's').map_or(1, |p| im.shape[p] as usize)
}

/// The size of axis `a` of an image (1 without it).
fn size(im: &Image, a: char) -> u64 {
    im.axes.chars().position(|x| x == a).map_or(1, |p| im.shape[p])
}

impl LifFile {
    pub fn open(path: &Path, options: &OpenOptions) -> Result<Self> {
        let text = path.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
            format!("{}: the Leica reader needs a path in Unicode", path.display())))?;
        let m = Leica::open(text, options.mosaic)?;
        Ok(Self { m, frames: Frames::default(), files: Mutex::new(HashMap::new()) })
    }

    /// Image `k`'s shape over (t, c, z, y, x), samples folded into c; a canvas: as wide
    /// and high as its tiles reach.
    fn canonical_shape(&self, im: &Image) -> Vec<usize> {
        let (mut ny, mut nx) = (size(im, 'y'), size(im, 'x'));
        if let Some((tiles, _)) = &im.mosaic {
            let (y0, x0) = self.corner(tiles);
            ny = tiles.iter().map(|&(t, y, _)| (y - y0) as u64 + size(&self.m.tiles[t], 'y')).max().unwrap_or(0);
            nx = tiles.iter().map(|&(t, _, x)| (x - x0) as u64 + size(&self.m.tiles[t], 'x')).max().unwrap_or(0);
        }
        vec![size(im, 't') as usize, size(im, 'c') as usize * samples(im), size(im, 'z') as usize, ny as usize,
             nx as usize]
    }

    /// The canvas corner: the smallest tile corner (y, x).
    fn corner(&self, tiles: &[(usize, i64, i64)]) -> (i64, i64) {
        (tiles.iter().map(|t| t.1).min().unwrap_or(0), tiles.iter().map(|t| t.2).min().unwrap_or(0))
    }

    fn engine_file(&self, engine: &Engine, path: &Path) -> Result<u64> {
        let mut files = self.files.lock().unwrap();
        if let Some(&id) = files.get(path) {
            return Ok(id);
        }
        let name = path.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
            format!("{}: the read engine needs a path in Unicode", path.display())))?;
        let id = engine.files.open(name).map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", path.display())))?;
        files.insert(path.to_path_buf(), id);
        Ok(id)
    }

    /// Image `k` (`tile`: tile `k` of the canvases) for `ranges` over its axes into `out`
    /// from byte `at` on, the output's byte `strides` along its axes.
    #[allow(clippy::too_many_arguments)]
    fn read_piece(&self, cx: &ReadContext<'_>, k: usize, tile: bool, ranges: &[(i64, i64)], strides: &[i64],
                  out: &mut [u8], at: usize) -> Result<()> {
        let addr = out.as_mut_ptr() as usize;
        if self.m.engine_reads(k, tile).is_some() {
            leica_frames::read(&self.m, &self.frames, k, tile, ranges, strides, (addr + at, out.len() - at),
                               RAW_TASK_BYTES, SEPARATE_READ_BYTES, cx.threads)?;
            return Ok(());
        }
        let (rows, (item, values, row_bytes), extra, _) =
            self.m.plan_block(k, tile, ranges, strides, RAW_TASK_BYTES, SEPARATE_READ_BYTES)?;
        if rows.is_empty() {
            crate::count_decoded(0); // nothing stored there: nothing read
            return Ok(());
        }
        let paths: Vec<&PathBuf> = self.m.files.iter().chain(&extra).collect();
        let flat = engine_rows(&rows, addr + at, |f| {
            let p = paths.get(f as usize).ok_or_else(|| Error::new(ErrorKind::Malformed,
                format!("a Leica read plan names file {f}, which the model does not list")))?;
            Ok(self.engine_file(cx.engine, p)? as i64)
        })?;
        let codec = engine::Codec { itemsize: item as usize, samples: values as usize, row_bytes: row_bytes as usize,
                                    gap: SEPARATE_READ_BYTES as usize, ..crate::codec_defaults() };
        codec.check().map_err(engine_error)?;
        let plan = engine::Plan::new(&flat, vec![codec], Vec::new(), (addr, out.len())).map_err(engine_error)?;
        cx.read_jobs(&plan).map_err(engine_error)?;
        Ok(())
    }

    /// `region` over (t, stored c, z, y, x) of image `k` into an output of byte `strides`
    /// along (t, stored c, z, y, x, sample).
    fn read_stored(&self, cx: &ReadContext<'_>, k: usize, region: &[(usize, usize)], strides: &[i64; 6],
                   out: &mut [u8]) -> Result<()> {
        let im = &self.m.images[k];
        let rgb = im.axes.contains('s');
        let s = samples(im) as i64;
        let mut st = strides[..5].to_vec();
        if rgb {
            st.push(strides[5]);
        }
        let ranges = |y: (i64, i64), x: (i64, i64)| {
            let mut r: Vec<(i64, i64)> = vec![(region[0].0 as i64, region[0].1 as i64),
                                              (region[1].0 as i64, region[1].1 as i64),
                                              (region[2].0 as i64, region[2].1 as i64), y, x];
            if rgb {
                r.push((0, s));
            }
            r
        };
        let (ry, rx) = ((region[3].0 as i64, region[3].1 as i64), (region[4].0 as i64, region[4].1 as i64));
        let Some((tiles, _)) = &im.mosaic else {
            return self.read_piece(cx, k, false, &ranges(ry, rx), &st, out, 0);
        };
        // a canvas: each tile's part of the region, in drawing order (later on top)
        let (y0, x0) = self.corner(tiles);
        for &(t, ty, tx) in tiles {
            let (ty, tx) = (ty - y0, tx - x0);
            let tile = &self.m.tiles[t];
            let (a0, a1) = (ry.0.max(ty), ry.1.min(ty + size(tile, 'y') as i64));
            let (b0, b1) = (rx.0.max(tx), rx.1.min(tx + size(tile, 'x') as i64));
            if a0 >= a1 || b0 >= b1 {
                continue;
            }
            let at = (a0 - ry.0) * st[3] + (b0 - rx.0) * st[4];
            self.read_piece(cx, t, true, &ranges((a0 - ty, a1 - ty), (b0 - tx, b1 - tx)), &st, out, at as usize)?;
        }
        Ok(())
    }
}

impl FormatFile for LifFile {
    /// `LifImage.exact_reads`: Leica pixels are stored uncompressed (a mosaic's canvas
    /// is composed from its tiles: no).
    fn exact_reads(&self, image: usize, _level: usize) -> bool {
        self.m.images.get(image).is_some_and(|im| im.mosaic.is_none())
    }

    /// A tile scan's canvas (`_mosaic.Mosaic`): its corner in the stage's pixel grid and
    /// its tiles, each with the index it has opened with separate tiles.
    fn image_facts(&self, image: usize, _level: usize) -> crate::ImageFacts {
        let Some(im) = self.m.images.get(image) else {
            return Default::default();
        };
        let Some((tiles, _)) = im.mosaic.as_ref() else {
            // `LifImage.tile_position` (deprecated): a tile's raw position, None untiled
            let position = im.tiled.then(|| {
                let t = im.index.iter().find(|(a, _)| *a == "tile").map_or(0, |(_, v)| *v as usize);
                micro_reader_formats::lif::model::tile_position(&self.m.entries[im.series].facts, t).ok().flatten()
            }).flatten();
            return crate::ImageFacts { tile_position: Some(position), ..Default::default() };
        };
        let (y0, x0) = self.corner(tiles);
        crate::ImageFacts {
            origin: Some((y0, x0)),
            tiles: Some(tiles.iter().map(|&(t, y, x)| crate::MosaicTile {
                index: self.m.tiles[t].index.iter().map(|&(k, v)| (k, v as i64)).collect(), y: y - y0, x: x - x0,
            }).collect()),
            ..Default::default()
        }
    }

    /// The referenced files (XLEF / XLCF / XLIF) and frame files the images come from
    /// (Python `_lif_model.ModelFile._member_files`).
    fn member_files(&self) -> Vec<PathBuf> {
        self.m.sources.clone()
    }

    fn format(&self) -> &str {
        self.m.format.as_deref().unwrap_or("lif")
    }

    fn images(&self) -> Vec<ImageInfo> {
        self.m.images.iter().map(|im| {
            let dt = crate::dtype_of(im.dtype);
            ImageInfo {
                name: im.name.clone(),
                index: im.index.iter().map(|&(k, v)| (k, v as i64)).collect(),
                axes: "tczyx".into(),
                native_axes: im.axes.clone(),
                samples: samples(im),
                dtype: dt.unwrap_or(DType::U8),
                levels: vec![LevelInfo { shape: self.canonical_shape(im), tile: (0, 0) }],
                own_name: Some(im.name.clone()).filter(|n| !n.is_empty()),
                main_scan: false,
                role: None,
                label: None,
                attachment: false,
                unreadable: dt.is_none().then(|| format!(
                    "pixel type {}: not one of the Rust API's types yet", im.dtype)),
            }
        }).collect()
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        Vec::new()
    }

    /// `_LifModelFile._mosaic_levels`: a mosaic needs the tiles' stage positions and pixel
    /// sizes; a scan's flags are the same for all its tiles, so the first tells.
    fn mosaic_levels(&self, _series: i64, images: &[usize]) -> Option<usize> {
        let md = self.metadata(*images.first()?).ok()?;
        let has = |list: &[(char, crate::Quantity)], a: char| list.iter().any(|(b, _)| *b == a);
        "xy".chars().all(|a| has(&md.position, a) && has(&md.pixel_sizes, a)).then_some(0)
    }

    fn metadata(&self, image: usize) -> Result<Metadata> {
        let m = self.m.metadata(image, false)?;
        let axis = |a: &str| a.chars().next().unwrap_or('?');
        Ok(Metadata {
            pixel_sizes: m.pixel_sizes.iter().map(|(a, q)| (axis(a), *q)).collect(),
            position: m.position.iter().map(|(a, q)| (axis(a), *q)).collect(),
            channels: m.channels.iter().map(|(name, color, em)| Channel {
                name: name.clone(),
                color: color.map(str::to_string),
                emission: *em,
                ..Default::default()
            }).collect(),
            index_values: m.index_values,
            coordinate_system: m.system.as_deref()
                .and_then(|s| self.coordinate_systems().iter().position(|c| c.id == s)),
            ..Default::default()
        })
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, _level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        let im = &self.m.images[image];
        let item = crate::dtype_of(im.dtype).map_or(1, |d| d.itemsize());
        fold_read(region, samples(im), item, out, |stored, strides, buf| {
            self.read_stored(cx, image, stored, &strides, buf)
        })
    }

    /// `_lif_model._declare_coordinate_systems`: each series' stage system ("stage", or
    /// "stage-r<k>" / "stage-s<n>" when sessions differ), once each, in series order.
    fn coordinate_systems(&self) -> Vec<crate::CoordinateSystem> {
        let mut ids: Vec<&str> = Vec::new();
        for s in self.m.systems.iter().flatten() {
            if !ids.contains(&s.as_str()) {
                ids.push(s);
            }
        }
        ids.into_iter().map(crate::CoordinateSystem::new).collect()
    }

    fn close(&self, engine: &Engine) {
        for (_, id) in self.files.lock().unwrap().drain() {
            engine.cache.lock().unwrap().forget(id);
            engine.files.close(id);
        }
    }
}
