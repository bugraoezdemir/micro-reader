//! FluoView tiling sets (`.omp2info`) through the Rust API: `micro_reader_formats::oir::
//! omp2info` (the protocol's groups, their tiles, corners and steps) over the reader's
//! own file of each tile, as micro-reader's Python backend (`backends/omp2info.py`)
//! composes them.
//!
//! Separate tiles: one image per tile file there (index "series" = group, "tile"); a
//! mosaic: one canvas per group, its tiles drawn in the protocol's order (later on top),
//! what no tile covers 0 (`_mosaic.Mosaic`). Each tile file opens when first read.

use micro_reader_formats::text::repr;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use micro_reader_formats::units::{quantity_of, to};

use crate::engine::Engine;
use crate::{Error, ErrorKind, File, FormatFile, ImageInfo, LevelInfo, Metadata, ReadContext, Reader, Result};

/// One tile: its file, the nominal corner of its first pixel (x, y, nm) and its index
/// as an image of the set opened with separate tiles.
#[derive(Clone)]
struct Tile {
    path: PathBuf,
    corner: (f64, f64),
    index: Vec<(&'static str, i64)>,
}

/// An image of the set: one tile, or a group's tiles on a canvas with their corners
/// (y, x) on it.
enum Picture {
    One(Tile),
    Canvas { tiles: Vec<(Tile, usize, usize)>, corner: (f64, f64), origin: (i64, i64) },
}

pub struct Omp2File {
    reader: Reader,
    like: ImageInfo,
    images: Vec<(ImageInfo, Picture)>,
    warnings: Vec<String>,
    open: Mutex<HashMap<PathBuf, Arc<File>>>,
    /// the overview map the index names: its `.oir` and the `.hdf5` beside it
    /// (`_TilingFile._side_files`)
    sides: Vec<PathBuf>,
    /// opening with `mosaic` would place the tiles (the outline's hint)
    can_mosaic: bool,
}

/// The tile file at `path`, opened once.
fn tile_file(reader: &Reader, open: &Mutex<HashMap<PathBuf, Arc<File>>>, path: &Path) -> Result<Arc<File>> {
    if let Some(f) = open.lock().unwrap().get(path) {
        return Ok(f.clone());
    }
    let f = Arc::new(reader.open(path)?);
    Ok(open.lock().unwrap().entry(path.to_path_buf()).or_insert(f).clone())
}

/// `_first_pixel`: `md` placed with x / y the centre of the first pixel of a tile whose
/// corner is `corner` (nm); z as the tile file has it.
fn first_pixel(mut md: Metadata, corner: (f64, f64)) -> Metadata {
    for (axis, value) in [('x', corner.0), ('y', corner.1)] {
        let px = md.pixel_sizes.iter().find(|(a, _)| *a == axis).and_then(|(_, q)| to(*q, "micrometer"));
        if let Some(px) = px {
            if let Some(q) = quantity_of(value / 1000.0 + px.value / 2.0, Some("micrometer"), false, None) {
                md.position.retain(|(a, _)| *a != axis);
                md.position.push((axis, q));
            }
        }
    }
    // the set declares one system, the stage (`STAGE`)
    md.coordinate_system = (!md.position.is_empty()).then_some(0);
    md
}

impl Omp2File {
    pub fn open(path: &Path, reader: Reader, mosaic: bool) -> Result<Self> {
        let set = micro_reader_formats::oir::omp2info::set(path)?;
        let at = path.display();
        let where_ = crate::native::file_name(path);
        let found: Vec<&PathBuf> = set.groups.iter().flat_map(|(tiles, _)| tiles.iter().filter_map(|t| t.found.as_ref()))
            .collect();
        let Some(first_path) = found.first() else {
            return Err(Error::new(ErrorKind::Malformed, format!("{}: none of its {} tile files is there (e.g. {})",
                repr(&at.to_string()), set.missing.len(), repr(set.missing.first().map_or("", |s| s.as_str())))));
        };
        let mut warnings = Vec::new();
        if let Some(m) = set.missing.first() {
            warnings.push(format!("{}: {} of its tile files are missing (e.g. {}); the others are read",
                                  repr(&at.to_string()), set.missing.len(), repr(m)));
        }
        let open = Mutex::new(HashMap::new());
        let first = tile_file(&reader, &open, first_path)?;
        if first.images().len() != 1 {
            return Err(Error::new(ErrorKind::Unsupported, format!(
                "{}: its tiles hold {} images each (lambda scans?): a tiling set of such tiles is not read yet",
                repr(&at.to_string()), first.images().len())));
        }
        let mut like = first.images()[0].clone();
        // a tile's image is no tile file's: none of their names, labels or roles
        (like.own_name, like.main_scan, like.role, like.label, like.attachment) = (None, false, None, None, false);
        let px = first.metadata(0)?.pixel_sizes;
        let nm = |axis: char| px.iter().find(|(a, _)| *a == axis).and_then(|(_, q)| to(*q, "nanometer")).map(|q| q.value);
        let (px_x, px_y) = (nm('x'), nm('y'));
        if mosaic && (px_x.is_none() || px_y.is_none()) {
            return Err(Error::new(ErrorKind::Unsupported, format!("{}: tiles='mosaic': its tiles have no pixel size", repr(&at.to_string()))));
        }
        let (ny, nx) = (like.levels[0].shape[3], like.levels[0].shape[4]);
        let mut images = Vec::new();
        for (g, (tiles, step)) in set.groups.iter().enumerate() {
            let mut placed = Vec::new();
            for (k, t) in tiles.iter().enumerate() {
                let Some(hit) = &t.found else { continue };
                let tile = Tile { path: hit.clone(), corner: t.corner, index: vec![("series", g as i64), ("tile", k as i64)] };
                if mosaic {
                    placed.push((tile, t.x_index, t.y_index));
                } else {
                    let stem = Path::new(&t.name).file_stem().map_or_else(String::new, |s| s.to_string_lossy().into_owned());
                    let mut info = like.clone();
                    info.name = format!("{where_} group {g} tile {k} ({stem})");
                    info.index = vec![("series", g as i64), ("tile", k as i64)];
                    images.push((info, Picture::One(tile)));
                }
            }
            if mosaic && !placed.is_empty() {
                let (sx, sy) = (step.0 / px_x.unwrap(), step.1 / px_y.unwrap());
                let corners: Vec<(i64, i64)> = placed.iter()
                    .map(|(_, xi, yi)| ((*yi as f64 * sy).round_ties_even() as i64, (*xi as f64 * sx).round_ties_even() as i64))
                    .collect();
                let y0 = corners.iter().map(|c| c.0).min().unwrap();
                let x0 = corners.iter().map(|c| c.1).min().unwrap();
                let height = corners.iter().map(|c| c.0 + ny as i64).max().unwrap() - y0;
                let width = corners.iter().map(|c| c.1 + nx as i64).max().unwrap() - x0;
                let corner = (placed.iter().map(|(t, _, _)| t.corner.0).fold(f64::INFINITY, f64::min),
                              placed.iter().map(|(t, _, _)| t.corner.1).fold(f64::INFINITY, f64::min));
                let mut info = like.clone();
                info.name = format!("{where_} group {g}");
                info.index = vec![("series", g as i64)];
                let mut shape = like.levels[0].shape.clone();
                shape[3] = height as usize;
                shape[4] = width as usize;
                info.levels = vec![LevelInfo { shape, tile: like.levels[0].tile }];
                let tiles = placed.into_iter().zip(&corners)
                    .map(|((t, _, _), c)| (t, (c.0 - y0) as usize, (c.1 - x0) as usize)).collect();
                images.push((info, Picture::Canvas { tiles, corner, origin: (y0, x0) }));
            }
        }
        // the overview map: its .oir, and the .hdf5 beside it when the .oir is there
        let mut sides = Vec::new();
        if let Some(map) = set.map.as_deref().filter(|m| !m.is_empty()) {
            let folder = std::path::absolute(path).ok().and_then(|a| a.parent().map(Path::to_path_buf)).unwrap_or_default();
            if let Some(hit) = micro_reader_formats::parts::find(&folder, map, &mut Vec::new()) {
                sides.push(hit);
                // os.path.splitext(map)[0]: a folder in the name kept
                let stem = match map.rfind('.') {
                    Some(i) if i > 0 && !map[i..].contains(['/', '\\']) => &map[..i],
                    _ => map,
                };
                sides.extend(micro_reader_formats::parts::find(&folder, &format!("{stem}.hdf5"), &mut Vec::new()));
            }
        }
        // `_can_mosaic`: the tiles have pixel sizes along x and y
        let can_mosaic = ['x', 'y'].iter().all(|a| px.iter().any(|(b, _)| b == a));
        Ok(Self { reader, like, images, warnings, open, sides, can_mosaic })
    }

    /// The tile file at `path`, checked to hold one image like the set's.
    fn tile(&self, path: &Path) -> Result<Arc<File>> {
        let f = tile_file(&self.reader, &self.open, path)?;
        let ok = f.images().len() == 1 && {
            let im = &f.images()[0];
            im.levels[0].shape == self.like.levels[0].shape && im.dtype == self.like.dtype && im.samples == self.like.samples
        };
        if !ok {
            return Err(Error::new(ErrorKind::Malformed, format!(
                "{}: a tile of the set holds other images than its first tile", path.display())));
        }
        Ok(f)
    }
}

impl FormatFile for Omp2File {
    /// A group's canvas (`_mosaic.Mosaic`): its corner in the tiles' pixel grid and its
    /// tiles, each with the index it has opened with separate tiles.
    fn image_facts(&self, image: usize, _level: usize) -> crate::ImageFacts {
        let Some((_, Picture::Canvas { tiles, origin, .. })) = self.images.get(image) else {
            return Default::default();
        };
        crate::ImageFacts {
            origin: Some(*origin),
            tiles: Some(tiles.iter().map(|(t, y, x)| crate::MosaicTile { index: t.index.clone(), y: *y as i64, x: *x as i64 })
                .collect()),
            ..Default::default()
        }
    }

    fn mosaic_levels(&self, _series: i64, _images: &[usize]) -> Option<usize> {
        self.can_mosaic.then_some(0)
    }

    /// The tile files (`_TilingFile._member_files`).
    fn member_files(&self) -> Vec<PathBuf> {
        self.images.iter().flat_map(|(_, p)| match p {
            Picture::One(t) => vec![t.path.clone()],
            Picture::Canvas { tiles, .. } => tiles.iter().map(|(t, _, _)| t.path.clone()).collect(),
        }).collect()
    }

    fn side_files(&self) -> Vec<PathBuf> {
        self.sides.clone()
    }

    fn format(&self) -> &str {
        "omp2info"
    }

    fn images(&self) -> Vec<ImageInfo> {
        self.images.iter().map(|(info, _)| info.clone()).collect()
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        self.warnings.iter().map(|t| crate::Warning::new(crate::Category::MissingImages, t.clone())).collect()
    }

    fn metadata(&self, image: usize) -> Result<Metadata> {
        match &self.images[image].1 {
            Picture::One(t) => Ok(first_pixel(self.tile(&t.path)?.metadata(0)?, t.corner)),
            Picture::Canvas { tiles, corner, .. } => Ok(first_pixel(self.tile(&tiles[0].0.path)?.metadata(0)?, *corner)),
        }
    }

    fn read(&self, _cx: &ReadContext<'_>, image: usize, level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        let tiles = match &self.images[image].1 {
            Picture::One(t) => return self.tile(&t.path)?.read(0, level, region, out),
            Picture::Canvas { tiles, .. } => tiles,
        };
        let info = &self.images[image].0;
        let item = info.dtype.itemsize();
        out.fill(0);
        let (ys, xs) = (region[3], region[4]);
        let lead: usize = region[..3].iter().map(|(a, b)| b - a).product();
        let (oh, ow) = (ys.1 - ys.0, xs.1 - xs.0);
        let (ny, nx) = (self.like.levels[0].shape[3], self.like.levels[0].shape[4]);
        for (t, ty, tx) in tiles {
            let (y0, y1) = (ys.0.max(*ty), ys.1.min(ty + ny));
            let (x0, x1) = (xs.0.max(*tx), xs.1.min(tx + nx));
            if y0 >= y1 || x0 >= x1 {
                continue;
            }
            let r = [region[0], region[1], region[2], (y0 - ty, y1 - ty), (x0 - tx, x1 - tx)];
            let data = self.tile(&t.path)?.read_vec(0, level, &r)?;
            let row = (x1 - x0) * item;
            for p in 0..lead {
                for y in 0..y1 - y0 {
                    let from = (p * (y1 - y0) + y) * row;
                    let to = ((p * oh + (y0 - ys.0 + y)) * ow + (x0 - xs.0)) * item;
                    out[to..to + row].copy_from_slice(&data[from..from + row]);
                }
            }
        }
        Ok(())
    }

    /// `_TilingFile._declare_coordinate_systems`: the stage, always (`first_pixel`
    /// places every tile in it).
    fn coordinate_systems(&self) -> Vec<crate::CoordinateSystem> {
        vec![crate::CoordinateSystem::new("stage")]
    }

    fn close(&self, _engine: &Engine) {
        self.open.lock().unwrap().clear();
    }
}
