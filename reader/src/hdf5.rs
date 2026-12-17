//! The HDF5 family through the Rust API: `micro_reader_formats::hdf5::models::Files`
//! (Workplan MR5 / MR56: the file, its layout, images, metadata and read plans in Rust)
//! and the read engine, as micro-reader's Python `_h5_model.py` drives them.
//!
//! - Imaris (`ims`), BigDataViewer (`bdv`: the XML and its HDF5 files), ilastik
//!   (`ilastik`), Luxendo experiments (`luxendo`, a folder) and Luxendo / Fiji HDF5
//!   files (`hdf5`).
//! - An image is listed over t, c, z, y, x whatever its datasets' own axis order (an
//!   ilastik dataset's `zyxc`): the read plans take the output's strides per axis.
//! - A pyramid's levels are the model's images of that pyramid, full size first.
//! - A BigDataViewer mosaic (`mosaic`) draws its tiles in the model's order, later ones
//!   on top, as micro-reader's Python `Mosaic` does.
//! - The engine keeps at most `settings::open_hdf5_files` of the files read open between reads (a
//!   Luxendo experiment has thousands).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use micro_reader_formats::hdf5::models::{Files, Source};
use micro_reader_formats::hdf5::plan::{Fill, Plan};

use crate::engine::{self, Engine};
use crate::{engine_error, engine_rows, DType, Error, ErrorKind, FormatFile, ImageInfo, LevelInfo, Metadata,
            ReadContext, Result};

/// Raw rows this close are read as one span (`_hdf5.ChunkReader.CONTIGUOUS_GAP`).
const CONTIGUOUS_GAP: usize = 256 << 10;
const CANONICAL: &str = "tczyx";

/// An engine file: (engine number, reads holding it, last use).
type Held = (u64, usize, u64);

pub struct H5File {
    m: Files,
    /// the model's numbers of the images listed
    listed: Vec<usize>,
    /// each listed image's levels: the model's numbers, full size first
    levels: Vec<Vec<usize>>,
    dtypes: Vec<Option<(DType, bool)>>,
    files: Mutex<(HashMap<usize, Held>, u64)>,
}

/// A numpy dtype string as the Rust API's type and whether it is big-endian.
fn dtype_of(numpy: &str) -> Option<(DType, bool)> {
    let big = numpy.starts_with('>');
    crate::dtype_of(numpy.trim_start_matches(['<', '>', '|', '='])).map(|d| (d, big))
}

/// Write `f` into `out` (its byte strides are relative to `out`'s first byte).
fn fill(out: &mut [u8], f: &Fill) -> Result<()> {
    let item = f.value.len();
    if f.shape.contains(&0) || item == 0 {
        return Ok(());
    }
    let total: u64 = f.shape.iter().product();
    for v in 0..total {
        let mut rest = v;
        let mut at = f.dst;
        for k in (0..f.shape.len()).rev() {
            at += (rest % f.shape[k]) as i64 * f.strides[k];
            rest /= f.shape[k];
        }
        if at < 0 || at as usize + item > out.len() {
            return Err(Error::new(ErrorKind::Malformed, "an HDF5 read plan fills outside the output"));
        }
        out[at as usize..at as usize + item].copy_from_slice(&f.value);
    }
    Ok(())
}

impl H5File {
    /// `path` as micro-reader's HDF5 backend `backend` reads it ("ims", "bdv", "ilastik",
    /// "hdf5", "luxendo").
    pub fn open(path: &Path, backend: &str, mosaic: bool) -> Result<Self> {
        let text = path.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
            format!("{}: the HDF5 reader needs a path in Unicode", path.display())))?;
        let m = Files::open(text, backend, mosaic, false)?;
        // the model is built: its files' parses are closed (issue #40, point 3)
        m.tree.close_parses();
        let listed: Vec<usize> = (0..m.images.len()).filter(|&k| m.images[k].listed).collect();
        let levels = listed.iter().map(|&k| {
            let p = &m.images[k].pyramid;
            if p.len() > 1 { p.clone() } else { vec![k] }
        }).collect();
        let dtypes = m.images.iter().map(|im| dtype_of(&im.dtype)).collect();
        Ok(Self { m, listed, levels, dtypes, files: Mutex::new((HashMap::new(), 0)) })
    }

    /// An image's size along each of t, c, z, y, x (1 where it has no such axis).
    fn canonical(&self, k: usize) -> Vec<usize> {
        let im = &self.m.images[k];
        CANONICAL.chars().map(|a| im.axes.find(a).map_or(1, |i| im.shape[i] as usize)).collect()
    }

    /// The engine's numbers of the tree's `files`, opened if not yet, held for a read.
    fn hold(&self, engine: &Engine, files: &[usize]) -> Result<HashMap<usize, u64>> {
        let mut guard = self.files.lock().unwrap();
        let (open, clock) = &mut *guard;
        let mut out = HashMap::new();
        for &k in files {
            *clock += 1;
            if let Some(h) = open.get_mut(&k) {
                h.1 += 1;
                h.2 = *clock;
                out.insert(k, h.0);
                continue;
            }
            let path = self.m.tree.path(k);
            let text = path.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
                format!("{}: the read engine needs a path in Unicode", path.display())))?;
            let id = engine.files.open(text).map_err(|e| Error::new(ErrorKind::Io, format!("{text}: {e}")))?;
            open.insert(k, (id, 1, *clock));
            out.insert(k, id);
        }
        Ok(out)
    }

    /// End a read's hold; then close the least recently used files no read holds, past
    /// `settings::open_hdf5_files`.
    fn release(&self, engine: &Engine, files: &[usize]) {
        let mut guard = self.files.lock().unwrap();
        let (open, _) = &mut *guard;
        for k in files {
            if let Some(h) = open.get_mut(k) {
                h.1 = h.1.saturating_sub(1);
            }
        }
        let keep = crate::settings::open_hdf5_files();
        if open.len() <= keep {
            return;
        }
        let mut idle: Vec<(u64, usize)> = open.iter().filter(|(_, h)| h.1 == 0).map(|(k, h)| (h.2, *k)).collect();
        idle.sort_unstable();
        for (_, k) in idle.into_iter().take(open.len() - keep) {
            if let Some((id, _, _)) = open.remove(&k) {
                engine.cache.lock().unwrap().forget(id);
                engine.files.close(id);
            }
        }
    }

    /// Model image `k`'s `region` over t, c, z, y, x into `out`, whose byte `strides`
    /// along t, c, z, y, x are given (`out` starts at the region's first element).
    fn read_model(&self, cx: &ReadContext<'_>, k: usize, region: &[(usize, usize)], strides: &[i64; 5],
                  out: &mut [u8]) -> Result<()> {
        let im = &self.m.images[k];
        if let Source::Mosaic(tiles) = &im.source {
            return self.read_mosaic(cx, tiles, region, strides, out);
        }
        if self.dtypes[k].is_none() {
            return Err(Error::new(ErrorKind::Unsupported, format!("pixel type {}: not one of the Rust API's types yet", im.dtype)));
        }
        // the image's own axes: their ranges and the output's strides
        let mut ranges = Vec::with_capacity(im.axes.len());
        let mut st = Vec::with_capacity(im.axes.len());
        for a in im.axes.chars() {
            let i = CANONICAL.find(a).ok_or_else(|| Error::new(ErrorKind::Unsupported,
                format!("{}: axis {a:?}: not one of t, c, z, y, x", im.name)))?;
            ranges.push((region[i].0 as u64, region[i].1 as u64));
            st.push(strides[i]);
        }
        let plan = self.m.plan(k, &ranges, &st);
        // planned: the engine reads with its own handles, the parses can go
        self.m.tree.close_parses();
        let plan: Plan = plan?;
        for f in &plan.fills {
            fill(out, f)?;
        }
        if plan.rows.is_empty() {
            crate::count_decoded(0); // nothing stored there: nothing read
            return Ok(());
        }
        let mut used: Vec<usize> = plan.rows.iter().map(|r| r[engine::FILE] as usize).collect();
        used.sort_unstable();
        used.dedup();
        let numbers = self.hold(cx.engine, &used)?;
        let read = (|| {
            let addr = out.as_mut_ptr() as usize;
            let flat = engine_rows(&plan.rows, addr, |f| Ok(numbers[&(f as usize)] as i64))?;
            let mut codecs = Vec::with_capacity(plan.codecs.len());
            for c in &plan.codecs {
                let kind = engine::Kind::parse(c.kind).ok_or_else(|| Error::new(ErrorKind::Unsupported,
                    format!("codec {:?}: not one the read engine decodes", c.kind)))?;
                let codec = engine::Codec {
                    kind, itemsize: c.itemsize, samples: c.samples, big_endian: c.big_endian,
                    gap: if c.kind == "raw" { CONTIGUOUS_GAP.min(crate::settings::read_gap()) } else { crate::codec_defaults().gap },
                    hdf5: c.filters.clone(), hdf5_mask: c.mask, ..crate::codec_defaults()
                };
                codec.check().map_err(engine_error)?;
                codecs.push(codec);
            }
            let plan_ = engine::Plan::new(&flat, codecs, Vec::new(), (addr, out.len())).map_err(engine_error)?;
            cx.read_jobs(&plan_)
                .map_err(|e| engine_error(format!("{}: {e}", plan.datasets.join(", "))))?;
            Ok(())
        })();
        self.release(cx.engine, &used);
        read
    }

    /// A mosaic's `region`: each tile's part of it, later tiles on top.
    fn read_mosaic(&self, cx: &ReadContext<'_>, tiles: &[(usize, i64, i64)], region: &[(usize, usize)],
                   strides: &[i64; 5], out: &mut [u8]) -> Result<()> {
        let (ys, xs) = (region[3], region[4]);
        for &(t, ty, tx) in tiles {
            let shape = self.canonical(t);
            let y0 = (ys.0 as i64).max(ty);
            let y1 = (ys.1 as i64).min(ty + shape[3] as i64);
            let x0 = (xs.0 as i64).max(tx);
            let x1 = (xs.1 as i64).min(tx + shape[4] as i64);
            if y0 >= y1 || x0 >= x1 {
                continue;
            }
            let mut key = region.to_vec();
            key[3] = ((y0 - ty) as usize, (y1 - ty) as usize);
            key[4] = ((x0 - tx) as usize, (x1 - tx) as usize);
            let at = (y0 - ys.0 as i64) * strides[3] + (x0 - xs.0 as i64) * strides[4];
            self.read_model(cx, t, &key, strides, &mut out[at as usize..])?;
        }
        Ok(())
    }
}

impl FormatFile for H5File {
    /// The engine's files and the model's open parses (none between reads).
    fn open_members(&self) -> usize {
        self.files.lock().unwrap().0.len() + self.m.tree.parsed()
    }
    /// A BigDataViewer mosaic level (`_mosaic.Mosaic`): its corner and its tiles at that
    /// level, each with the index its tile image has opened with separate tiles.
    fn image_facts(&self, image: usize, level: usize) -> crate::ImageFacts {
        let Some(&k) = self.levels.get(image).and_then(|l| l.get(level)) else {
            return Default::default();
        };
        let Source::Mosaic(canvas) = &self.m.images[k].source else {
            return Default::default();
        };
        let y0 = canvas.iter().map(|c| c.1).min().unwrap_or(0);
        let x0 = canvas.iter().map(|c| c.2).min().unwrap_or(0);
        crate::ImageFacts {
            origin: Some((y0, x0)),
            tiles: Some(canvas.iter().map(|&(t, y, x)| crate::MosaicTile {
                index: self.m.images[t].index.clone(), y: y - y0, x: x - x0,
            }).collect()),
            ..Default::default()
        }
    }

    /// `_h5_model.ModelImage.read_unit`: the model's (a chunk; none when contiguous).
    fn read_unit(&self, image: usize, level: usize) -> Option<Vec<usize>> {
        let unit = self.m.images[*self.levels[image].get(level)?].read_unit.as_ref()?;
        (!unit.is_empty()).then(|| unit.iter().map(|&n| n as usize).collect())
    }

    /// `_h5_model.ModelFile.link_files`: the files the layout's external links name.
    fn file_facts(&self) -> crate::FileFacts {
        crate::FileFacts { link_files: Some(self.m.link_files.clone()), ..Default::default() }
    }

    /// `_H5ModelFile._mosaic_levels`: a BigDataViewer set whose tile pyramids `images`
    /// could be one mosaic per angle / illumination (the checks of `mosaic`).
    fn mosaic_levels(&self, _series: i64, images: &[usize]) -> Option<usize> {
        let state = self.m.bdv.as_ref().filter(|_| self.m.format.starts_with("bdv"))?;
        let bases: Vec<usize> = images.iter().map(|&k| self.levels[k][0]).collect();
        micro_reader_formats::hdf5::bigdataviewer::mosaic_possible(&self.m.images, state, &bases).then_some(0)
    }

    /// The files the images are made of (Python `_h5_model.ModelImage._member_paths`): a
    /// Luxendo experiment's stack files, a BigDataViewer XML's pixel files.
    fn member_files(&self) -> Vec<std::path::PathBuf> {
        use micro_reader_formats::hdf5::models::Source;
        self.listed.iter().flat_map(|&k| match &self.m.images[k].source {
            Source::Files(c) => c.grid.iter().flatten().flatten().cloned().collect::<Vec<_>>(),
            _ => self.m.members.clone().unwrap_or_default(),
        }).collect()
    }

    fn format(&self) -> &str {
        self.m.format
    }

    fn images(&self) -> Vec<ImageInfo> {
        self.listed.iter().zip(&self.levels).map(|(&k, levels)| {
            let im = &self.m.images[k];
            let tile = |j: usize| -> (usize, usize) {
                let unit = self.m.images[j].read_unit.as_ref();
                let axis = |a: char| self.m.images[j].axes.find(a).and_then(|i| unit.and_then(|u| u.get(i)))
                    .map_or(0, |&n| n as usize);
                (axis('y'), axis('x'))
            };
            ImageInfo {
                name: im.name.clone(),
                index: im.index.clone(),
                axes: CANONICAL.into(),
                native_axes: im.axes.clone(),
                samples: 1,
                dtype: self.dtypes[k].map_or(DType::U8, |d| d.0),
                levels: levels.iter().map(|&j| LevelInfo { shape: self.canonical(j), tile: tile(j) }).collect(),
                own_name: im.own_name.clone(),
                main_scan: false,
                role: None,
                label: im.label.clone(),
                attachment: false,
                unreadable: self.dtypes[k].is_none().then(|| format!(
                    "pixel type {}: not one of the Rust API's types yet", im.dtype)),
            }
        }).collect()
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        self.m.warnings.iter().map(|(k, t)| crate::Warning::of_kind(k, t.clone())).collect()
    }

    fn metadata(&self, image: usize) -> Result<Metadata> {
        let k = self.levels[image][0];
        let mut md = self.m.metadata(k)?.unwrap_or_default();
        // what reading it warns about (Imaris' unevenly spaced time points), as
        // `_h5_model._metadata_of` warns it
        md.warnings = self.m.images[k].notes.iter().map(|(kind, text)| crate::Warning::of_kind(kind, text.clone())).collect();
        Ok(md)
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        let k = self.levels[image][level];
        let item = self.dtypes[self.listed[image]].map_or(1, |d| d.0.itemsize()) as i64;
        let mut strides = [0i64; 5];
        let mut s = item;
        for i in (0..5).rev() {
            strides[i] = s;
            s *= (region[i].1 - region[i].0) as i64;
        }
        self.read_model(cx, k, region, &strides, out)
    }

    /// `_h5_model._declare_coordinate_systems`: BigDataViewer's "global" when an image is
    /// placed in it or has an edge into it, then its estimated twin "global-registered"
    /// when one has a registration; otherwise "stage" (Luxendo: "sample") when the images
    /// are placed.
    fn coordinate_systems(&self) -> Vec<crate::CoordinateSystem> {
        use crate::CoordinateSystem;
        let Some(state) = &self.m.bdv else {
            return if self.m.placed { vec![CoordinateSystem::new(self.m.system())] } else { Vec::new() };
        };
        let (mut global, mut registered) = (false, false);
        let mut seen = Vec::new();
        for &k in &self.listed {
            let role = state.roles[k];
            if seen.contains(&role) {
                continue;
            }
            seen.push(role);
            if let Ok(p) = state.placement(role) {
                global |= !p.position.is_empty() || p.nominal.is_some();
                registered |= p.registered.is_some();
            }
        }
        let mut out = Vec::new();
        if global {
            out.push(CoordinateSystem::new("global"));
        }
        if registered {
            out.push(CoordinateSystem::estimated("global-registered"));
        }
        out
    }

    /// BigDataViewer's affine views and registrations: an edge into "global" and one
    /// into "global-registered" per image that has them. A Luxendo stack that is mirrored
    /// or turned: its edge into "sample".
    fn edges(&self, image: usize) -> Vec<(usize, [[f64; 4]; 3])> {
        let Some(state) = &self.m.bdv else {
            return self.m.images[self.levels[image][0]].edge.map(|m| vec![(0, [m[0], m[1], m[2]])]).unwrap_or_default();
        };
        let Ok(p) = state.placement(state.roles[self.levels[image][0]]) else { return Vec::new() };
        let systems = self.coordinate_systems();
        let at = |id: &str| systems.iter().position(|s| s.id == id);
        [(p.nominal, "global"), (p.registered, "global-registered")].into_iter()
            .filter_map(|(m, id)| Some((at(id)?, m?)))
            .map(|(s, m)| (s, [m[0], m[1], m[2]])).collect()
    }

    fn close(&self, engine: &Engine) {
        for (_, (id, _, _)) in self.files.lock().unwrap().0.drain() {
            engine.cache.lock().unwrap().forget(id);
            engine.files.close(id);
        }
    }
}
