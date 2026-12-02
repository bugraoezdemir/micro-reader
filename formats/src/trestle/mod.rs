//! MedScan Trestle slides, read in Rust (Workplan WP20): a pyramidal tiled TIFF whose
//! tiles overlap their neighbours. tifffile reads its pages but does not place the
//! tiles (it reports them as if they touched), so micro-reader's TIFF reading put them
//! in the wrong place; this module places them as OpenSlide does, the reference it is
//! checked against:
//!
//! - Detection: `Software` starting with "MedScan", an `ImageDescription`, every page
//!   tiled.
//! - The description: `key = value` pairs separated by ";". `OverlapsXY` gives per
//!   level (page) an x and a y overlap in that level's pixels; levels past the list
//!   overlap 0.
//! - A level's tiles advance by the tile size less the overlap, later tiles (row by
//!   row, then column) covering earlier ones; its size is the page's less
//!   (tiles - 1) overlaps, where the page holds more than one tile.
//! - XResolution / YResolution hold µm per pixel (not standard TIFF), the
//!   `Background Color` is RRGGBB in hex, the macro image is the JPEG `<name>.Full`.

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::model::{PlacedTile, PlanePlacement, PLAN_COLUMNS};
use crate::tiff::page::page;
use crate::tiff::structure::{self, Ifd};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

#[derive(Debug, Clone)]
pub struct Level {
    pub width: u64,
    pub height: u64,
    pub tile_w: u64,
    pub tile_h: u64,
    pub overlap: (u64, u64),
    pub tiles: Vec<(u64, u64)>,
    pub placement: PlanePlacement,
    /// the JPEG tables of the page (TIFF tag 347)
    pub tables: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct Trestle {
    pub path: PathBuf,
    pub levels: Vec<Level>,
    /// µm per pixel (x, y) of the full resolution
    pub mpp: (Option<f64>, Option<f64>),
    pub background: Option<(u8, u8, u8)>,
    /// the description's key-value pairs
    pub keys: Vec<(String, String)>,
    /// the macro image: path, rows, columns
    pub macro_image: Option<(PathBuf, u64, u64)>,
}

fn tag(ifd: &Ifd, code: u16) -> Option<&structure::Tag> {
    ifd.tags.iter().find(|t| t.code == code)
}

/// The description's pairs, as OpenSlide splits them.
fn pairs(description: &str) -> Vec<(String, String)> {
    description.split(';').filter_map(|item| {
        let (k, v) = item.split_once('=')?;
        Some((k.trim().to_string(), v.trim().to_string()))
    }).collect()
}

/// The rows and columns of a JPEG (its SOF marker).
fn jpeg_size(b: &[u8]) -> Option<(u64, u64)> {
    let mut p = 2;
    while p + 9 < b.len() {
        if b[p] != 0xFF {
            p += 1;
            continue;
        }
        let m = b[p + 1];
        if (0xC0..=0xCF).contains(&m) && !matches!(m, 0xC4 | 0xC8 | 0xCC) {
            return Some((u16::from_be_bytes([b[p + 5], b[p + 6]]) as u64, u16::from_be_bytes([b[p + 7], b[p + 8]]) as u64));
        }
        if m == 0xD8 || m == 0x01 || (0xD0..=0xD7).contains(&m) {
            p += 2;
            continue;
        }
        p += 2 + u16::from_be_bytes([b[p + 2], b[p + 3]]) as usize;
    }
    None
}

/// Whether `path` is a Trestle slide, from its first page only (Software "MedScan...",
/// an ImageDescription, tiled): cheap enough to ask of every TIFF.
pub fn is_trestle(path: &Path) -> bool {
    let Ok((header, Some(ifd0), m)) = structure::open_first(path) else { return false };
    let r = m.reader(header);
    let p0 = page(&r, &ifd0, 0, false, false, false);
    p0.software.starts_with("MedScan") && tag(&ifd0, 270).is_some() && tag(&ifd0, 322).is_some()
}

pub fn open(path: &Path) -> Result<Trestle> {
    let (st, m) = structure::open_mapped(path)?;
    let r = m.reader(st.header);
    let ifd0 = st.ifds.first().ok_or_else(|| corrupt("a TIFF without pages"))?;
    let p0 = page(&r, ifd0, 0, false, false, false);
    if !p0.software.starts_with("MedScan") || tag(ifd0, 270).is_none() {
        return Err(Error::new(ErrorKind::NotFormat("Trestle"), "not a MedScan slide"));
    }
    let keys = pairs(&p0.description);
    let overlaps: Vec<u64> = keys.iter().find(|(k, _)| k == "OverlapsXY")
        .map(|(_, v)| v.split_whitespace().filter_map(|x| x.parse::<u64>().ok()).collect())
        .unwrap_or_default();
    let mut levels = Vec::new();
    for (k, ifd) in st.ifds.iter().enumerate() {
        let p = page(&r, ifd, k, false, false, false);
        if p.tilewidth == 0 || p.tilelength == 0 {
            return Err(corrupt(format!("Trestle: page {k} is not tiled")));
        }
        if p.compression != 7 || p.samplesperpixel != 3 || p.bitspersample.first() != Some(&8) {
            return Err(unsupported(format!("Trestle: page {k} of compression {} with {} samples", p.compression, p.samplesperpixel)));
        }
        let (ox, oy) = (overlaps.get(2 * k).copied().unwrap_or(0), overlaps.get(2 * k + 1).copied().unwrap_or(0));
        let (tw, th) = (p.tilewidth, p.tilelength);
        if ox >= tw || oy >= th {
            return Err(corrupt(format!("Trestle: page {k} overlaps {ox} x {oy} for tiles of {tw} x {th}")));
        }
        let across = p.imagewidth.div_ceil(tw);
        let down = p.imagelength.div_ceil(th);
        let width = if p.imagewidth >= tw { p.imagewidth - (across - 1) * ox } else { p.imagewidth };
        let height = if p.imagelength >= th { p.imagelength - (down - 1) * oy } else { p.imagelength };
        let tiles: Vec<(u64, u64)> = p.dataoffsets.iter().zip(&p.databytecounts).map(|(&o, &n)| (o, n)).collect();
        if tiles.len() < (across * down) as usize {
            return Err(corrupt(format!("Trestle: page {k} lists {} tiles, {} expected", tiles.len(), across * down)));
        }
        let placed: Vec<PlacedTile> = (0..down).flat_map(|ty| (0..across).map(move |tx| (ty, tx))).enumerate()
            .map(|(i, (ty, tx))| {
                let (y, x) = ((ty * (th - oy)) as i64, (tx * (tw - ox)) as i64);
                PlacedTile { rect: [y, y + th as i64, x, x + tw as i64], rows: th as usize, cols: tw as usize, source: i as u32 }
            }).collect();
        let tables = tag(ifd, 347).and_then(|t| r.bytes(t, t.count as usize)).map(|c| c.into_owned()).unwrap_or_default();
        levels.push(Level { width, height, tile_w: tw, tile_h: th, overlap: (ox, oy), tiles,
                            placement: PlanePlacement::new(placed), tables });
    }
    let rational = |code: u16| -> Option<f64> {
        let t = tag(ifd0, code)?;
        let b = r.bytes(t, 8)?;
        let (n, d) = if st.header.little {
            (u32::from_le_bytes(b[0..4].try_into().ok()?), u32::from_le_bytes(b[4..8].try_into().ok()?))
        } else {
            (u32::from_be_bytes(b[0..4].try_into().ok()?), u32::from_be_bytes(b[4..8].try_into().ok()?))
        };
        (d != 0 && n != 0).then(|| n as f64 / d as f64)
    };
    let background = keys.iter().find(|(k, _)| k == "Background Color")
        .and_then(|(_, v)| u64::from_str_radix(v.trim(), 16).ok())
        .map(|bg| (((bg >> 16) & 0xFF) as u8, ((bg >> 8) & 0xFF) as u8, (bg & 0xFF) as u8));
    let s = path.to_string_lossy();
    let macro_image = s.rfind('.').map(|k| PathBuf::from(format!("{}.Full", &s[..k])))
        .filter(|p| p.is_file())
        .and_then(|p| {
            let head = std::fs::read(&p).ok()?;
            let (rows, cols) = jpeg_size(&head)?;
            Some((p, rows, cols))
        });
    let mpp = (rational(282), rational(283));
    Ok(Trestle { path: path.to_path_buf(), levels, mpp, background, keys, macro_image })
}

/// The engine's plan rows for rows `y`, columns `x`, samples `s` of level `level`: the
/// visible part of each tile (OpenSlide's drawing order). FILE 0, CODEC 0 (JPEG), TABLE
/// the level's JPEG tables; DST a byte offset into the output (`strides`: y, x, samples).
pub fn plan(t: &Trestle, level: usize, y: (u64, u64), x: (u64, u64), s: (u64, u64), strides: [i64; 3])
            -> Vec<[i64; PLAN_COLUMNS]> {
    let mut rows = Vec::new();
    let Some(lv) = t.levels.get(level) else { return rows };
    let (y1, x1) = (y.1.min(lv.height), x.1.min(lv.width));
    if y.0 >= y1 || x.0 >= x1 {
        return rows;
    }
    let region = [y.0 as i64, y1 as i64, x.0 as i64, x1 as i64];
    for i in lv.placement.query(region, -1) {
        let tile = lv.placement.tiles[i];
        let (off, n) = lv.tiles[tile.source as usize];
        if n == 0 {
            continue;
        }
        for [a, b, l, r] in lv.placement.visible(i, region) {
            rows.push([0, off as i64, n as i64, 0, level as i64, lv.tile_h as i64, lv.tile_w as i64,
                       a - tile.rect[0], b - tile.rect[0], l - tile.rect[2], r - tile.rect[2], s.0 as i64, s.1 as i64,
                       (a - region[0]) * strides[0] + (l - region[2]) * strides[1], strides[0], strides[1], strides[2]]);
        }
    }
    rows
}
