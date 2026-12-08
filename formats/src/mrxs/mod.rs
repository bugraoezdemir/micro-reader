//! 3DHISTECH MIRAX (.mrxs) slides (Workplan MR34), read in Rust only: a `.mrxs` file
//! next to a folder of the same name holding `Slidedat.ini` (the slide's settings),
//! `Index.dat` (where every stored image is) and `Data*.dat` (the images).
//!
//! The layout follows OpenSlide's MIRAX description and its reader's geometry, the
//! reference this module is checked against (brightfield; OpenSlide reads no
//! fluorescence channels):
//!
//! - The camera takes overlapping photos, each split into `CameraImageDivisionsPerSide`²
//!   images that do not overlap; `IMAGENUMBER_X` x `IMAGENUMBER_Y` such images cover the
//!   slide. A zoom level's stored image covers 2^(sum of IMAGE_CONCAT_FACTOR so far)
//!   images per side, downsampled; it is cut into tiles, each from one camera photo.
//! - Each photo's position (level-0 pixels) comes from the position map
//!   (`VIMSLIDE_POSITION_BUFFER`: per photo a flag byte, x and y as int32), else from the
//!   nominal grid less the overlap. A tile is placed at its photo's position plus its
//!   place in the photo, divided by the level's concatenation; later tiles (by row,
//!   then column of the tile grid) cover earlier ones.
//! - Brightfield slides are RGB. Fluorescence slides store up to three filters in the
//!   components of one image (`STORING_CHANNEL_NUMBER` 0, 1, 2: blue, green, red), read
//!   here as channels named after the filters.
//! - Associated images: `ScanDataLayer_SlideThumbnail` (macro), `_SlideBarcode`
//!   (label), `_SlidePreview` (thumbnail), JPEG.
//!
//! Not read yet (refused by name): BMP images.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::model::{PlacedTile, PlanePlacement, PLAN_COLUMNS};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

// -------------------------------------------------------------------- Slidedat.ini

/// A key file as GLib reads it: `[section]`, `key = value`; comments start with `#`.
#[derive(Debug, Clone, Default)]
pub struct Ini {
    sections: HashMap<String, HashMap<String, String>>,
}

impl Ini {
    pub fn parse(text: &str) -> Ini {
        let mut out = Ini::default();
        let mut current = String::new();
        for line in text.trim_start_matches('\u{feff}').lines() {
            let l = line.trim();
            if l.is_empty() || l.starts_with('#') {
                continue;
            }
            if l.starts_with('[') && l.ends_with(']') {
                current = l[1..l.len() - 1].to_string();
                out.sections.entry(current.clone()).or_default();
                continue;
            }
            if let Some((k, v)) = l.split_once('=') {
                out.sections.entry(current.clone()).or_default().insert(k.trim().to_string(), v.trim().to_string());
            }
        }
        out
    }

    pub fn get(&self, section: &str, key: &str) -> Option<&str> {
        self.sections.get(section)?.get(key).map(|s| s.as_str())
    }

    fn need(&self, section: &str, key: &str) -> Result<&str> {
        self.get(section, key).ok_or_else(|| corrupt(format!("Slidedat.ini without {section}.{key}")))
    }

    pub fn int(&self, section: &str, key: &str) -> Result<i64> {
        let v = self.need(section, key)?;
        v.parse::<i64>().map_err(|_| corrupt(format!("Slidedat.ini: {section}.{key} = {v:?} is not an integer")))
    }

    pub fn float(&self, section: &str, key: &str) -> Result<f64> {
        let v = self.need(section, key)?;
        v.parse::<f64>().map_err(|_| corrupt(format!("Slidedat.ini: {section}.{key} = {v:?} is not a number")))
    }
}

// -------------------------------------------------------------------- Index.dat

fn i32_at(b: &[u8], at: usize) -> Result<i64> {
    b.get(at..at + 4).map(|w| i32::from_le_bytes(w.try_into().unwrap()) as i64)
        .ok_or_else(|| corrupt(format!("Index.dat ends before byte {}", at + 4)))
}

fn ptr(b: &[u8], at: usize) -> Result<usize> {
    let v = i32_at(b, at)?;
    usize::try_from(v).map_err(|_| corrupt(format!("Index.dat: a negative pointer at byte {at}")))
}

/// The items of the page list a record at `record` points to (a leading 0, then the
/// first page; a page: its item count, the next page, the items of `width` int32s).
fn record_items(b: &[u8], record: usize, width: usize) -> Result<Vec<Vec<i64>>> {
    if i32_at(b, record)? != 0 {
        return Err(corrupt(format!("Index.dat: a record at byte {record} without its leading 0")));
    }
    let mut page = ptr(b, record + 4)?;
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    loop {
        if !seen.insert(page) {
            return Err(corrupt("Index.dat: pages that loop"));
        }
        let count = i32_at(b, page)?;
        let next = ptr(b, page + 4)?;
        if count < 0 {
            return Err(corrupt("Index.dat: a page of a negative count"));
        }
        for k in 0..count as usize {
            let at = page + 8 + k * 4 * width;
            out.push((0..width).map(|j| i32_at(b, at + 4 * j)).collect::<Result<Vec<_>>>()?);
        }
        if next == 0 {
            break;
        }
        page = next;
    }
    Ok(out)
}

// -------------------------------------------------------------------- the slide

/// Where one stored image is: data file, byte offset, length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stored {
    pub file: usize,
    pub offset: u64,
    pub length: u64,
}

/// A tile of a level: the part of one stored image (`src` y, x, rows, cols) placed at
/// `rect` (y0, y1, x0, x1) in the level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tile {
    pub rect: [i64; 4],
    pub src: [i64; 2],
    pub stored: Stored,
    /// the stored image's rows and columns
    pub image: [i64; 2],
}

#[derive(Debug, Clone)]
pub struct Level {
    pub width: i64,
    pub height: i64,
    pub downsample: f64,
    /// "jpeg" or "png"
    pub codec: &'static str,
    pub tiles: Vec<Tile>,
    pub placement: PlanePlacement,
    pub mpp: (f64, f64),
}

/// A filter of a fluorescence slide: its name, colour and the component it is stored in.
#[derive(Debug, Clone, PartialEq)]
pub struct Filter {
    pub name: String,
    pub color: Option<String>,
    /// 0, 1, 2: the blue, green, red component of the stored images
    pub storing: usize,
}

/// An associated image: its name (macro, label, thumbnail), where it is, its size.
#[derive(Debug, Clone, PartialEq)]
pub struct Associated {
    pub name: &'static str,
    pub stored: Stored,
    pub rows: i64,
    pub cols: i64,
}

#[derive(Debug, Clone)]
pub struct Slide {
    pub path: PathBuf,
    /// the data files, in [DATAFILE] order
    pub files: Vec<PathBuf>,
    pub levels: Vec<Level>,
    /// fluorescence filters (empty: a brightfield, RGB slide)
    pub filters: Vec<Filter>,
    /// level 0's fill colour, (r, g, b)
    pub fill: (u8, u8, u8),
    pub associated: Vec<Associated>,
    pub ini: Ini,
}

/// The `.mrxs` file's folder: same name, without the extension.
pub fn folder_of(path: &Path) -> PathBuf {
    path.with_extension("")
}

/// Whether `path` is a MIRAX slide (a `.mrxs` with its folder holding Slidedat.ini).
pub fn is_slide(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("mrxs"))
        && folder_of(path).join("Slidedat.ini").is_file()
}

fn read_stored(files: &[PathBuf], s: Stored) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let p = files.get(s.file).ok_or_else(|| corrupt(format!("data file {} not listed", s.file)))?;
    let mut f = std::fs::File::open(p)?;
    f.seek(SeekFrom::Start(s.offset))?;
    let mut buf = vec![0u8; s.length as usize];
    f.read_exact(&mut buf).map_err(|_| Error::new(ErrorKind::Truncated,
        format!("{}: data at byte {} ends early (truncated file?)", p.display(), s.offset)))?;
    Ok(buf)
}

/// The rows and columns of a JPEG (its SOF marker) or PNG (its IHDR).
fn image_size(b: &[u8]) -> Option<(i64, i64)> {
    if b.starts_with(b"\x89PNG\r\n\x1a\n") && b.len() >= 24 {
        let w = u32::from_be_bytes(b[16..20].try_into().ok()?) as i64;
        let h = u32::from_be_bytes(b[20..24].try_into().ok()?) as i64;
        return Some((h, w));
    }
    let mut p = 2;
    while p + 9 < b.len() {
        if b[p] != 0xFF {
            p += 1;
            continue;
        }
        let m = b[p + 1];
        if (0xC0..=0xCF).contains(&m) && m != 0xC4 && m != 0xC8 && m != 0xCC {
            let h = u16::from_be_bytes([b[p + 5], b[p + 6]]) as i64;
            let w = u16::from_be_bytes([b[p + 7], b[p + 8]]) as i64;
            return Some((h, w));
        }
        if m == 0xD8 || m == 0x01 || (0xD0..=0xD7).contains(&m) {
            p += 2;
            continue;
        }
        let len = u16::from_be_bytes([b[p + 2], b[p + 3]]) as usize;
        p += 2 + len;
    }
    None
}

fn colour(r: i64, g: i64, b: i64) -> Option<String> {
    if r == 0 && g == 0 && b == 0 {
        None
    } else {
        Some(format!("#{:02X}{:02X}{:02X}", r.clamp(0, 255), g.clamp(0, 255), b.clamp(0, 255)))
    }
}

struct LevelParams {
    image_concat: i64,
    tile_count_divisor: i64,
    tiles_per_image: i64,
    positions_per_tile: i64,
    tile_w: f64,
    tile_h: f64,
    image_w: i64,
    image_h: i64,
    codec: &'static str,
    mpp: (f64, f64),
}

/// The position map's records: per camera photo a flag byte (0 or 1), x and y (int32),
/// in level-0 pixels once multiplied by level 0's concatenation.
fn parse_positions(b: &[u8], n: usize, concat0: i64) -> Result<Vec<(i64, i64)>> {
    (0..n).map(|i| {
        let r = &b[9 * i..9 * i + 9];
        if r[0] & 0xfe != 0 {
            return Err(corrupt(format!("MIRAX: position flag {:#x}", r[0])));
        }
        let x = i32::from_le_bytes(r[1..5].try_into().unwrap()) as i64;
        let y = i32::from_le_bytes(r[5..9].try_into().unwrap()) as i64;
        Ok((x * concat0, y * concat0))
    }).collect()
}

pub fn open(path: &Path) -> Result<Slide> {
    let dir = folder_of(path);
    let ini_path = dir.join("Slidedat.ini");
    let raw = std::fs::read(&ini_path).map_err(|e| Error::new(ErrorKind::NotFormat("MIRAX"),
        format!("{}: no Slidedat.ini in {} ({e})", path.display(), dir.display())))?;
    let ini = Ini::parse(&String::from_utf8_lossy(&raw));
    let g = "GENERAL";
    let slide_id = ini.need(g, "SLIDE_ID")?.to_string();
    let images_x = ini.int(g, "IMAGENUMBER_X")?;
    let images_y = ini.int(g, "IMAGENUMBER_Y")?;
    if images_x <= 0 || images_y <= 0 {
        return Err(corrupt("Slidedat.ini: no images (IMAGENUMBER_X / _Y)"));
    }
    let divs = ini.int(g, "CameraImageDivisionsPerSide").unwrap_or(1);
    if divs <= 0 {
        return Err(corrupt("Slidedat.ini: CameraImageDivisionsPerSide must be positive"));
    }
    let h = "HIERARCHICAL";
    if ini.need(h, "HIER_0_NAME")? != "Slide zoom level" {
        return Err(unsupported("MIRAX: a slide whose first hierarchy is not its zoom levels"));
    }
    let nonhier_count = ini.int(h, "NONHIER_COUNT")?.max(0);
    let n_levels = ini.int(h, "HIER_0_COUNT")?;
    if n_levels <= 0 {
        return Err(corrupt("Slidedat.ini: no zoom levels"));
    }
    // the data files
    let d = "DATAFILE";
    let n_files = ini.int(d, "FILE_COUNT")?;
    let files: Vec<PathBuf> = (0..n_files).map(|k| ini.need(d, &format!("FILE_{k}")).map(|f| dir.join(f)))
        .collect::<Result<_>>()?;
    // nonhierarchical records: (name, value) -> record number
    let mut nonhier: HashMap<(String, String), usize> = HashMap::new();
    let mut nonhier_section: HashMap<(String, String), String> = HashMap::new();
    let mut rec = 0usize;
    for n in 0..nonhier_count {
        let name = ini.need(h, &format!("NONHIER_{n}_NAME"))?.to_string();
        let count = ini.int(h, &format!("NONHIER_{n}_COUNT"))?.max(0);
        for v in 0..count {
            let val = ini.need(h, &format!("NONHIER_{n}_VAL_{v}"))?.to_string();
            if let Some(sec) = ini.get(h, &format!("NONHIER_{n}_VAL_{v}_SECTION")) {
                nonhier_section.insert((name.clone(), val.clone()), sec.to_string());
            }
            nonhier.insert((name.clone(), val), rec);
            rec += 1;
        }
    }
    // the index
    let index_name = ini.get(h, "INDEXFILE").unwrap_or("Index.dat");
    let index = std::fs::read(dir.join(index_name))?;
    if index.len() < 5 + slide_id.len() + 8 || &index[..5] != b"01.02" {
        return Err(corrupt(format!("{index_name}: not a MIRAX index (version 01.02)")));
    }
    if index[5..5 + slide_id.len()] != *slide_id.as_bytes() {
        return Err(corrupt(format!("{index_name}: the index of another slide (SLIDE_ID)")));
    }
    let hier_root = ptr(&index, 5 + slide_id.len())?;
    let nonhier_root = ptr(&index, 5 + slide_id.len() + 4)?;
    let nonhier_item = |name: &str, val: &str| -> Result<Option<Stored>> {
        let Some(&r) = nonhier.get(&(name.to_string(), val.to_string())) else { return Ok(None) };
        let record = ptr(&index, nonhier_root + 4 * r)?;
        let items = record_items(&index, record, 5)?;
        Ok(items.first().map(|it| Stored { file: it[4] as usize, offset: it[2] as u64, length: it[3] as u64 }))
    };
    // levels
    let has_vimslide = nonhier.contains_key(&("VIMSLIDE_POSITION_BUFFER".to_string(), "default".to_string()));
    let has_stitch = nonhier.keys().any(|(n, _)| n == "StitchingIntensityLayer");
    let mut params: Vec<LevelParams> = Vec::new();
    let mut total_exp = 0i64;
    let sec0 = ini.need(h, "HIER_0_VAL_0_SECTION")?.to_string();
    let (ov0x, ov0y) = (ini.float(&sec0, "OVERLAP_X")?, ini.float(&sec0, "OVERLAP_Y")?);
    for z in 0..n_levels {
        let sec = ini.need(h, &format!("HIER_0_VAL_{z}_SECTION"))?.to_string();
        let exp = ini.int(&sec, "IMAGE_CONCAT_FACTOR")?;
        if exp < 0 || (z > 0 && exp <= 0) {
            return Err(corrupt(format!("Slidedat.ini: {sec}.IMAGE_CONCAT_FACTOR {exp}")));
        }
        total_exp += exp;
        if total_exp > 30 {
            return Err(corrupt("Slidedat.ini: zoom levels concatenate too far"));
        }
        let image_concat = 1i64 << total_exp;
        let positions_per_image = (image_concat / divs).max(1);
        let (tile_count_divisor, tiles_per_image, positions_per_tile) =
            if has_vimslide || has_stitch || ov0x != 0.0 || ov0y != 0.0 {
                (image_concat.min(divs), positions_per_image, 1)
            } else {
                (image_concat, 1, positions_per_image)
            };
        let image_w = ini.int(&sec, "DIGITIZER_WIDTH")?;
        let image_h = ini.int(&sec, "DIGITIZER_HEIGHT")?;
        if image_w <= 0 || image_h <= 0 {
            return Err(corrupt(format!("Slidedat.ini: {sec} images of no size")));
        }
        let codec = match ini.need(&sec, "IMAGE_FORMAT")? {
            "JPEG" => "jpeg",
            "PNG" => "png",
            "BMP24" => return Err(unsupported("MIRAX slides of BMP images are not read yet")),
            f => return Err(unsupported(format!("MIRAX images of format {f:?}"))),
        };
        params.push(LevelParams {
            image_concat, tile_count_divisor, tiles_per_image, positions_per_tile,
            tile_w: image_w as f64 / tiles_per_image as f64, tile_h: image_h as f64 / tiles_per_image as f64,
            image_w, image_h, codec,
            mpp: (ini.float(&sec, "MICROMETER_PER_PIXEL_X").unwrap_or(0.0), ini.float(&sec, "MICROMETER_PER_PIXEL_Y").unwrap_or(0.0)),
        });
    }
    let (image0_w, image0_h, concat0) = (params[0].image_w, params[0].image_h, params[0].image_concat);
    // the camera positions, level-0 pixels
    let per_x = images_x / divs;
    let npositions = (per_x * (images_y / divs)) as usize;
    let positions: Vec<(i64, i64)> = if has_vimslide {
        let s = nonhier_item("VIMSLIDE_POSITION_BUFFER", "default")?
            .ok_or_else(|| corrupt("MIRAX: the position map's record holds nothing"))?;
        let b = read_stored(&files, s)?;
        if b.len() != 9 * npositions {
            return Err(corrupt(format!("MIRAX: the position map holds {} bytes, {} positions need {}",
                                       b.len(), npositions, 9 * npositions)));
        }
        parse_positions(&b, npositions, concat0)?
    } else if has_stitch {
        // slide version 2.2: the same records, deflate-compressed (a zlib stream)
        let s = nonhier_item("StitchingIntensityLayer", "StitchingIntensityLevel")?
            .ok_or_else(|| corrupt("MIRAX: the position map's record holds nothing"))?;
        let packed = read_stored(&files, s)?;
        let b = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&packed, 9 * npositions + 1)
            .map_err(|e| corrupt(format!("MIRAX: the compressed position map: {e:?}")))?;
        if b.len() != 9 * npositions {
            return Err(corrupt(format!("MIRAX: the position map holds {} bytes, {} positions need {}",
                                       b.len(), npositions, 9 * npositions)));
        }
        parse_positions(&b, npositions, concat0)?
    } else {
        (0..npositions as i64).map(|i| {
            (((i % per_x) as f64 * ((image0_w * divs) as f64 - ov0x)) as i64,
             ((i / per_x) as f64 * ((image0_h * divs) as f64 - ov0y)) as i64)
        }).collect()
    };
    // level 0's size (OpenSlide: the overlap left out at the last image of each photo)
    let mut base_w: i64 = 0;
    for i in 0..images_x {
        base_w = if i % divs != divs - 1 || i == images_x - 1 {
            base_w + image0_w
        } else {
            (base_w as f64 + (image0_w as f64 - ov0x)) as i64
        };
    }
    let mut base_h: i64 = 0;
    for i in 0..images_y {
        base_h = if i % divs != divs - 1 || i == images_y - 1 {
            base_h + image0_h
        } else {
            (base_h as f64 + (image0_h as f64 - ov0y)) as i64
        };
    }
    // the tiles of every level
    let mut active = vec![false; npositions];
    let mut levels = Vec::new();
    for (z, lp) in params.iter().enumerate() {
        let record = ptr(&index, hier_root + 4 * z)?;
        let items = record_items(&index, record, 4)?;
        let mut tiles: Vec<(i64, i64, Tile)> = Vec::new();
        for it in items {
            let (image_index, offset, length, fileno) = (it[0], it[1], it[2], it[3]);
            if image_index < 0 || offset < 0 || length < 0 || fileno < 0 {
                return Err(corrupt("Index.dat: a negative image entry"));
            }
            let (x, y) = (image_index % images_x, image_index / images_x);
            if y >= images_y || x % lp.image_concat != 0 || y % lp.image_concat != 0 {
                return Err(corrupt(format!("Index.dat: image {image_index} off the level-{z} grid")));
            }
            let stored = Stored { file: fileno as usize, offset: offset as u64, length: length as u64 };
            for yi in 0..lp.tiles_per_image {
                let yy = y + yi * divs;
                if yy >= images_y {
                    continue;
                }
                for xi in 0..lp.tiles_per_image {
                    let xx = x + xi * divs;
                    if xx >= images_x {
                        continue;
                    }
                    let (xp, yp) = (xx / divs, yy / divs);
                    let cp = (yp * per_x + xp) as usize;
                    let Some(&(cx, cy)) = positions.get(cp) else { continue };
                    if z == 0 {
                        if cx == 0 && cy == 0 && (xp != 0 || yp != 0) {
                            continue;
                        }
                        active[cp] = true;
                    } else {
                        let mut any = false;
                        for dy in 0..lp.positions_per_tile {
                            for dx in 0..lp.positions_per_tile {
                                let (qx, qy) = (xp + dx, yp + dy);
                                if qx < per_x && qy < images_y / divs && active[(qy * per_x + qx) as usize] {
                                    any = true;
                                }
                            }
                        }
                        if !any {
                            continue;
                        }
                    }
                    let pos0_x = cx + image0_w * (xx - xp * divs);
                    let pos0_y = cy + image0_h * (yy - yp * divs);
                    let pos_x = pos0_x as f64 / lp.image_concat as f64;
                    let pos_y = pos0_y as f64 / lp.image_concat as f64;
                    let (sx0, sx1) = ((lp.tile_w * xi as f64) as i64, (lp.tile_w * (xi + 1) as f64) as i64);
                    let (sy0, sy1) = ((lp.tile_h * yi as f64) as i64, (lp.tile_h * (yi + 1) as f64) as i64);
                    let (px, py) = (pos_x.round() as i64, pos_y.round() as i64);
                    let tile_x = x / lp.tile_count_divisor + xi;
                    let tile_y = y / lp.tile_count_divisor + yi;
                    tiles.push((tile_y, tile_x, Tile {
                        rect: [py, py + (sy1 - sy0), px, px + (sx1 - sx0)], src: [sy0, sx0], stored,
                        image: [lp.image_h, lp.image_w],
                    }));
                }
            }
        }
        // drawing order: the tile grid's rows, then columns (later covers earlier)
        tiles.sort_by_key(|(ty, tx, _)| (*ty, *tx));
        let tiles: Vec<Tile> = tiles.into_iter().map(|(_, _, t)| t).collect();
        let placed: Vec<PlacedTile> = tiles.iter().enumerate().map(|(k, t)| PlacedTile {
            rect: t.rect, rows: t.image[0] as usize, cols: t.image[1] as usize, source: k as u32 }).collect();
        levels.push(Level {
            width: base_w / lp.image_concat, height: base_h / lp.image_concat,
            downsample: (lp.image_concat / concat0) as f64,
            codec: lp.codec, placement: PlanePlacement::new(placed), tiles, mpp: lp.mpp,
        });
    }
    // fluorescence filters
    let mut filters = Vec::new();
    if ini.get(g, "SLIDE_TYPE") == Some("SLIDE_TYPE_FLUORESCENCE") {
        let hier_count = ini.int(h, "HIER_COUNT")?;
        if let Some(fh) = (0..hier_count).find(|k| ini.get(h, &format!("HIER_{k}_NAME")) == Some("Slide filter level")) {
            let n = ini.int(h, &format!("HIER_{fh}_COUNT"))?;
            for v in 0..n {
                let sec = ini.need(h, &format!("HIER_{fh}_VAL_{v}_SECTION"))?.to_string();
                let storing = ini.int(&sec, "STORING_CHANNEL_NUMBER")?;
                if !(0..3).contains(&storing) {
                    return Err(unsupported(format!("MIRAX: a filter stored in component {storing}")));
                }
                let c = |k: &str| ini.int(&sec, k).unwrap_or(0);
                let color = colour(c("COLOR_R"), c("COLOR_G"), c("COLOR_B"))
                    .or_else(|| colour(c("MODIFIED_COLOR_R"), c("MODIFIED_COLOR_G"), c("MODIFIED_COLOR_B")));
                filters.push(Filter { name: ini.get(&sec, "FILTER_NAME").unwrap_or("").to_string(), color,
                                      storing: storing as usize });
            }
        }
    }
    let bgr = ini.int(&sec0, "IMAGE_FILL_COLOR_BGR").unwrap_or(0xFFFFFF);
    let fill = ((bgr & 0xFF) as u8, ((bgr >> 8) & 0xFF) as u8, ((bgr >> 16) & 0xFF) as u8);
    // associated images
    let mut associated = Vec::new();
    for (val, name, key) in [("ScanDataLayer_SlideThumbnail", "macro", "THUMBNAIL_IMAGE_TYPE"),
                             ("ScanDataLayer_SlideBarcode", "label", "BARCODE_IMAGE_TYPE"),
                             ("ScanDataLayer_SlidePreview", "thumbnail", "PREVIEW_IMAGE_TYPE")] {
        let k = ("Scan data layer".to_string(), val.to_string());
        let kind = nonhier_section.get(&k).and_then(|s| ini.get(s, key)).unwrap_or("JPEG");
        if kind != "JPEG" {
            continue;
        }
        let Some(s) = nonhier_item("Scan data layer", val)? else { continue };
        if s.length == 0 {
            continue;
        }
        let head = read_stored(&files, Stored { length: s.length.min(1 << 16), ..s })?;
        if let Some((rows, cols)) = image_size(&head) {
            associated.push(Associated { name, stored: s, rows, cols });
        }
    }
    Ok(Slide { path: path.to_path_buf(), files, levels, filters, fill, associated, ini })
}

/// The engine's plan rows for rows `y` and columns `x` of level `level` (OpenSlide's
/// drawing order: the visible part of each tile). `channels`: per output channel the
/// stored component it takes and its byte offset in the output (an RGB read: one entry,
/// components 0..3 at 0); `strides`: the output's byte strides along y, x and samples.
/// FILE is an index into `Slide::files`, CODEC 0, DST a byte offset into the output.
pub fn plan(slide: &Slide, level: usize, y: (i64, i64), x: (i64, i64), channels: &[((usize, usize), i64)],
            strides: [i64; 3]) -> Vec<[i64; PLAN_COLUMNS]> {
    let mut rows = Vec::new();
    let Some(lv) = slide.levels.get(level) else { return rows };
    let region = [y.0, y.1, x.0, x.1];
    if region[0] >= region[1] || region[2] >= region[3] {
        return rows;
    }
    for i in lv.placement.query(region, -1) {
        let t = lv.tiles[i];
        for [a, b, l, r] in lv.placement.visible(i, region) {
            let (sy, sx) = (t.src[0] + a - t.rect[0], t.src[1] + l - t.rect[2]);
            for &((c0, c1), base) in channels {
                let dst = base + (a - region[0]) * strides[0] + (l - region[2]) * strides[1];
                rows.push([t.stored.file as i64, t.stored.offset as i64, t.stored.length as i64, 0, -1,
                           t.image[0], t.image[1], sy, sy + (b - a), sx, sx + (r - l), c0 as i64, c1 as i64,
                           dst, strides[0], strides[1], strides[2]]);
            }
        }
    }
    rows
}

/// The plan rows of a region of image `image` (0: the scan, then the associated images)
/// at level `level`: `region` (start, stop) along c, z, y, x and samples, `strides` the
/// output's byte strides along the same five (a fluorescence scan has no samples: its
/// last stride is the item size). FILE indexes `Slide::files`, CODEC 0 (`codec`), DST a
/// byte offset into the output; parts no tile covers are left as they are. Err: no such
/// image or level.
pub fn region_plan(slide: &Slide, image: usize, level: usize, region: [(i64, i64); 5], strides: [i64; 5])
    -> std::result::Result<Vec<[i64; PLAN_COLUMNS]>, &'static str> {
    let mut rows: Vec<[i64; PLAN_COLUMNS]> = Vec::new();
    if region[1].0 > 0 || region[1].1 <= 0 {
        return Ok(rows);
    }
    if image == 0 {
        if level >= slide.levels.len() {
            return Err("no such level");
        }
        let channels: Vec<((usize, usize), i64)> = if !slide.filters.is_empty() {
            (region[0].0..region[0].1).map(|c| {
                let k = 2 - slide.filters[c as usize].storing;     // B, G, R as stored
                ((k, k + 1), (c - region[0].0) * strides[0])
            }).collect()
        } else {
            vec![((region[4].0 as usize, region[4].1 as usize), 0)]
        };
        rows = plan(slide, level, region[2], region[3], &channels, [strides[2], strides[3], strides[4]]);
    } else {
        let a = slide.associated.get(image - 1).ok_or("no such image")?;
        let (y, x) = (region[2], region[3]);
        let (y0, y1, x0, x1) = (y.0.max(0), y.1.min(a.rows), x.0.max(0), x.1.min(a.cols));
        if y0 < y1 && x0 < x1 {
            rows.push([a.stored.file as i64, a.stored.offset as i64, a.stored.length as i64, 0, -1,
                       a.rows, a.cols, y0, y1, x0, x1, region[4].0, region[4].1,
                       (y0 - y.0) * strides[2] + (x0 - x.0) * strides[3], strides[2], strides[3], strides[4]]);
        }
    }
    Ok(rows)
}

/// The codec of image `image`'s level `level`: "jpeg" or "png".
pub fn codec(slide: &Slide, image: usize, level: usize) -> &'static str {
    if image == 0 { slide.levels.get(level).map(|l| l.codec).unwrap_or("jpeg") } else { "jpeg" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ini_as_glib() {
        let i = Ini::parse("\u{feff}[GENERAL]\nA = 1\n# c\nB=x y\n[S]\nA = 2.5\n");
        assert_eq!(i.int("GENERAL", "A").unwrap(), 1);
        assert_eq!(i.get("GENERAL", "B"), Some("x y"));
        assert_eq!(i.float("S", "A").unwrap(), 2.5);
    }

    #[test]
    fn pages_of_a_record() {
        // record at 0: 0, page at 8; page: 0 items, next 16; page at 16: 1 item of 4, next 0
        let mut b = Vec::new();
        for v in [0i32, 8, 0, 16, 1, 0, 7, 100, 50, 2] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(record_items(&b, 0, 4).unwrap(), vec![vec![7, 100, 50, 2]]);
    }
}
