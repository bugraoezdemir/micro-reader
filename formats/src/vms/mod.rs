//! Hamamatsu VMS slides (`.vms`: a key file naming a grid of large JPEG files, a map
//! file and a macro image), read in Rust only (Workplan WP20, a new format). Layout as
//! OpenSlide documents and reads it, the reference this module is checked against:
//!
//! - `[Virtual Microscope Specimen]`: `NoJpegColumns` x `NoJpegRows` JPEG files
//!   (`ImageFile(x,y)`, focal plane 0 only), `MapFile` (the slide at a lower resolution),
//!   `MacroImage`, `OptimisationFile`, `PhysicalWidth` / `PhysicalHeight` (nm).
//! - Each JPEG has restart markers at a fixed interval: a tile is one restart interval
//!   wide and one MCU row high, decoded alone with the JPEG's header patched to the
//!   tile's size (as NDPI's tiles: `tiff::page::ndpi_jpeg_tile`).
//! - Tile starts: each MCU row's first one from the optimisation file (40-byte records,
//!   the first 8 bytes the file offset), checked for the restart marker before it;
//!   the others found by scanning for restart markers, row by row, when first read.
//! - Levels: the JPEG grid, then the map file. OpenSlide adds levels decoded at 1/2,
//!   1/4 and 1/8 scale by libjpeg; they are not stored, and are left out here.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::error::{Error, ErrorKind, Result};
use crate::model::PLAN_COLUMNS;
use crate::tiff::page::ndpi_jpeg_tile;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

const GROUP: &str = "Virtual Microscope Specimen";

/// The key file: the VMS group's keys (GLib key-file syntax).
fn keys(text: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let mut inside = false;
    for line in text.trim_start_matches('\u{feff}').lines() {
        let l = line.trim();
        if l.starts_with('[') && l.ends_with(']') {
            inside = &l[1..l.len() - 1] == GROUP;
            continue;
        }
        if inside && !l.starts_with('#') {
            if let Some((k, v)) = l.split_once('=') {
                out.insert(k.trim().to_string(), v.trim().to_string());
            }
        }
    }
    out
}

/// One JPEG of the grid (or the map): its file, size, tile size, header patched to a
/// tile, header length, and its tile starts as found so far.
#[derive(Debug)]
pub struct Jpeg {
    pub path: PathBuf,
    pub file_len: u64,
    pub width: u64,
    pub height: u64,
    pub tile_w: u64,
    pub tile_h: u64,
    pub tiles_across: u64,
    pub tiles_down: u64,
    /// the JPEG header (up to the scan data) with its SOF patched to one tile
    pub header: Vec<u8>,
    pub header_len: u64,
    /// per tile row, the optimisation file's start of its first tile (unchecked)
    pub hints: Vec<Option<u64>>,
    /// per tile row: the start of each tile, then the next row's start (or the end)
    rows: Mutex<HashMap<u64, Vec<u64>>>,
}

/// The header of a JPEG: (bytes up to the scan data, (width, height, components)).
fn jpeg_header(path: &Path) -> Result<(Vec<u8>, u64, u64, u64)> {
    let mut f = std::fs::File::open(path)?;
    let mut buf = vec![0u8; 1 << 16];
    let n = f.read(&mut buf)?;
    buf.truncate(n);
    let mut i = 2usize;
    if buf.get(..2) != Some(&[0xFF, 0xD8]) {
        return Err(corrupt(format!("{}: not a JPEG", path.display())));
    }
    let (mut w, mut h, mut comps) = (0u64, 0u64, 0u64);
    loop {
        while i + 4 > buf.len() {
            let mut more = vec![0u8; 1 << 16];
            let k = f.read(&mut more)?;
            if k == 0 {
                return Err(corrupt(format!("{}: a JPEG header without its scan", path.display())));
            }
            buf.extend_from_slice(&more[..k]);
        }
        if buf[i] != 0xFF {
            return Err(corrupt(format!("{}: a JPEG header out of step at byte {i}", path.display())));
        }
        let marker = buf[i + 1];
        let len = u16::from_be_bytes([buf[i + 2], buf[i + 3]]) as usize;
        while i + 2 + len > buf.len() {
            let mut more = vec![0u8; 1 << 16];
            let k = f.read(&mut more)?;
            if k == 0 {
                return Err(corrupt(format!("{}: a JPEG header cut short", path.display())));
            }
            buf.extend_from_slice(&more[..k]);
        }
        if (0xC0..=0xCF).contains(&marker) && !matches!(marker, 0xC4 | 0xC8 | 0xCC) {
            h = u16::from_be_bytes([buf[i + 5], buf[i + 6]]) as u64;
            w = u16::from_be_bytes([buf[i + 7], buf[i + 8]]) as u64;
            comps = buf[i + 9] as u64;
        }
        i += 2 + len;
        if marker == 0xDA {
            buf.truncate(i);
            return Ok((buf, w, h, comps));
        }
    }
}

impl Jpeg {
    fn open(path: PathBuf, tiled: bool) -> Result<Jpeg> {
        let file_len = std::fs::metadata(&path)?.len();
        let (header, width, height, comps) = jpeg_header(&path)?;
        if comps != 3 {
            return Err(unsupported(format!("{}: a JPEG of {comps} components", path.display())));
        }
        let header_len = header.len() as u64;
        let (tile_h, tile_w, patched) = match ndpi_jpeg_tile(&header) {
            Some((tl, tw, p)) if tiled || tw < width || tl < height => (tl, tw, p),
            _ => (height, width, header.clone()),
        };
        if tiled && tile_w == width && tile_h == height && width > 4096 {
            return Err(corrupt(format!("{}: no restart markers", path.display())));
        }
        Ok(Jpeg {
            tiles_across: (width / tile_w).max(1), tiles_down: (height / tile_h).max(1),
            path, file_len, width, height, tile_w, tile_h, header: patched, header_len,
            hints: Vec::new(), rows: Mutex::new(HashMap::new()),
        })
    }

    fn whole(&self) -> bool {
        self.tile_w == self.width && self.tile_h == self.height
    }

    /// The tile starts of tile row `r` and the next row's start (or the JPEG's end).
    pub fn row(&self, r: u64) -> Result<Vec<u64>> {
        if let Some(v) = self.rows.lock().unwrap_or_else(|e| e.into_inner()).get(&r) {
            return Ok(v.clone());
        }
        if self.whole() {
            return Ok(vec![self.header_len, self.file_len]);
        }
        // where the row starts: the header's end, a checked hint, or the last row's end
        let start = if r == 0 {
            self.header_len
        } else {
            let mut f = std::fs::File::open(&self.path)?;
            let hinted = self.hints.get(r as usize).copied().flatten().filter(|&off| {
                let mut b = [0u8; 2];
                off >= 2 && off < self.file_len && f.seek(SeekFrom::Start(off - 2)).is_ok()
                    && f.read_exact(&mut b).is_ok() && b[0] == 0xFF && (0xD0..=0xD7).contains(&b[1])
            });
            match hinted {
                Some(s) => s,
                None => *self.row(r - 1)?.last().unwrap(),
            }
        };
        let need = self.tiles_across as usize;
        let mut starts = vec![start];
        let mut f = std::fs::File::open(&self.path)?;
        f.seek(SeekFrom::Start(start))?;
        let mut pos = start;
        let mut buf = vec![0u8; 1 << 16];
        let mut prev_ff = false;
        'scan: loop {
            let k = f.read(&mut buf)?;
            if k == 0 {
                break;
            }
            for (j, &b) in buf[..k].iter().enumerate() {
                if prev_ff && (0xD0..=0xD7).contains(&b) {
                    starts.push(pos + j as u64 + 1);
                    if starts.len() > need {
                        break 'scan;
                    }
                }
                prev_ff = b == 0xFF;
            }
            pos += k as u64;
        }
        if starts.len() <= need {
            if r + 1 < self.tiles_down || starts.len() < need {
                return Err(corrupt(format!("{}: tile row {r} has {} restart intervals, {need} expected",
                                           self.path.display(), starts.len())));
            }
            starts.push(self.file_len);                      // the last row ends with the file
        }
        self.rows.lock().unwrap_or_else(|e| e.into_inner()).insert(r, starts.clone());
        Ok(starts)
    }
}

#[derive(Debug)]
pub struct Vms {
    pub path: PathBuf,
    /// the grid's JPEGs, row by row
    pub jpegs: Vec<Jpeg>,
    pub cols: usize,
    pub rows: usize,
    pub width: u64,
    pub height: u64,
    pub map: Option<Jpeg>,
    pub macro_image: Option<Jpeg>,
    /// µm per pixel (x, y) of the full resolution
    pub mpp: (Option<f64>, Option<f64>),
    pub objective: Option<f64>,
    /// every key of the VMS group
    pub keys: Vec<(String, String)>,
}

/// Whether `path` is a VMS key file (its group, with JPEG columns and rows).
pub fn is_vms(path: &Path) -> bool {
    let Ok(raw) = std::fs::read(path) else { return false };
    if raw.len() > 64 << 10 {
        return false;
    }
    let k = keys(&String::from_utf8_lossy(&raw));
    k.get("NoJpegColumns").and_then(|v| v.parse::<i64>().ok()).is_some_and(|v| v >= 1)
        && k.get("NoJpegRows").and_then(|v| v.parse::<i64>().ok()).is_some_and(|v| v >= 1)
}

pub fn open(path: &Path) -> Result<Vms> {
    let raw = std::fs::read(path)?;
    let k = keys(&String::from_utf8_lossy(&raw));
    let dir = path.parent().unwrap_or(Path::new("."));
    let int = |key: &str| -> Option<i64> { k.get(key).and_then(|v| v.trim_end_matches(';').trim().parse().ok()) };
    let cols = int("NoJpegColumns").filter(|&v| v >= 1)
        .ok_or_else(|| Error::new(ErrorKind::NotFormat("Hamamatsu VMS"), "no NoJpegColumns"))? as usize;
    let rows = int("NoJpegRows").filter(|&v| v >= 1)
        .ok_or_else(|| Error::new(ErrorKind::NotFormat("Hamamatsu VMS"), "no NoJpegRows"))? as usize;
    let mut names: Vec<Option<String>> = vec![None; cols * rows];
    for (key, value) in &k {
        let Some(rest) = key.strip_prefix("ImageFile") else { continue };
        let inner = rest.trim().trim_start_matches('(').trim_end_matches(')');
        let parts: Vec<&str> = if inner.is_empty() { Vec::new() } else { inner.split(',').map(str::trim).collect() };
        let nums: Vec<i64> = parts.iter().map(|p| p.parse::<i64>()).collect::<std::result::Result<_, _>>()
            .map_err(|_| corrupt(format!("VMS: a key {key:?}")))?;
        let (layer, col, row) = match nums.as_slice() {
            [] => (0, 0, 0),
            [z] => (*z, 0, 0),
            [x, y] => (0, *x, *y),
            [z, x, y] => (*z, *x, *y),
            _ => return Err(corrupt(format!("VMS: a key {key:?}"))),
        };
        if layer != 0 {
            continue;
        }
        if col < 0 || row < 0 || col as usize >= cols || row as usize >= rows {
            return Err(corrupt(format!("VMS: {key} off the {cols} x {rows} grid")));
        }
        let slot = row as usize * cols + col as usize;
        if names[slot].is_some() {
            return Err(corrupt(format!("VMS: two image files for column {col}, row {row}")));
        }
        names[slot] = Some(value.clone());
    }
    let mut jpegs = Vec::with_capacity(names.len());
    for (i, n) in names.iter().enumerate() {
        let n = n.as_ref().ok_or_else(|| corrupt(format!("VMS: no image file for column {}, row {}", i % cols, i / cols)))?;
        jpegs.push(Jpeg::open(dir.join(n), true)?);
    }
    let first = &jpegs[0];
    for (i, j) in jpegs.iter().enumerate() {
        if j.tile_w != first.tile_w || j.tile_h != first.tile_h
            || (i % cols != cols - 1 && j.tiles_across != first.tiles_across)
            || (i / cols != rows - 1 && j.tiles_down != first.tiles_down) {
            return Err(corrupt(format!("VMS: {} does not fit the grid of {}", j.path.display(), first.path.display())));
        }
    }
    // the optimisation file: per JPEG in order, per tile row a 40-byte record
    if let Some(name) = k.get("OptimisationFile").filter(|v| !v.is_empty()) {
        if let Ok(data) = std::fs::read(dir.join(name)) {
            let mut at = 0usize;
            for j in jpegs.iter_mut() {
                let mut hints = Vec::with_capacity(j.tiles_down as usize);
                for _ in 0..j.tiles_down {
                    let v = data.get(at..at + 8).map(|b| i64::from_le_bytes(b.try_into().unwrap()));
                    at += 40;
                    hints.push(v.filter(|&x| x > 0).map(|x| x as u64));
                }
                j.hints = hints;
            }
        }
    }
    let width: u64 = jpegs[..cols].iter().map(|j| j.width).sum();
    let height: u64 = (0..rows).map(|r| jpegs[r * cols].height).sum();
    let map = match k.get("MapFile").filter(|v| !v.is_empty()) {
        Some(n) => Some(Jpeg::open(dir.join(n), false)?),
        None => None,
    };
    let macro_image = match k.get("MacroImage").filter(|v| !v.is_empty()) {
        Some(n) => Jpeg::open(dir.join(n), false).ok(),
        None => None,
    };
    let mpp_of = |key: &str, px: u64| int(key).filter(|&v| v > 0).map(|v| v as f64 / (1000.0 * px as f64));
    let mut kv: Vec<(String, String)> = k.iter().map(|(a, b)| (a.clone(), b.clone())).collect();
    kv.sort();
    Ok(Vms {
        path: path.to_path_buf(), cols, rows, width, height, map, macro_image,
        mpp: (mpp_of("PhysicalWidth", width), mpp_of("PhysicalHeight", height)),
        objective: k.get("SourceLens").and_then(|v| v.parse::<f64>().ok()), keys: kv, jpegs,
    })
}

/// The engine's plan for rows `y`, columns `x` and samples `s` of the grid: one row per
/// tile piece. FILE indexes `Vms::jpegs`, TABLE the same (each JPEG's patched header),
/// CODEC 0 (JPEG with a header); DST a byte offset into the output (`strides`: y, x,
/// samples). Parts of the level no tile covers are left as they are.
pub fn plan(v: &Vms, y: (u64, u64), x: (u64, u64), s: (u64, u64), strides: [i64; 3])
            -> Result<Vec<[i64; PLAN_COLUMNS]>> {
    let mut rows = Vec::new();
    let j0 = &v.jpegs[0];
    let (tw, th) = (j0.tile_w, j0.tile_h);
    if y.0 >= y.1 || x.0 >= x.1 {
        return Ok(rows);
    }
    for tr in y.0 / th..=(y.1 - 1) / th {
        let jr = (tr / j0.tiles_down) as usize;
        let lr = tr % j0.tiles_down;
        if jr >= v.rows {
            continue;
        }
        for tc in x.0 / tw..=(x.1 - 1) / tw {
            let jc = (tc / j0.tiles_across) as usize;
            let lc = tc % j0.tiles_across;
            if jc >= v.cols {
                continue;
            }
            let k = jr * v.cols + jc;
            let j = &v.jpegs[k];
            if lr >= j.tiles_down || lc >= j.tiles_across {
                continue;
            }
            let starts = j.row(lr)?;
            let (start, end) = (starts[lc as usize], starts[lc as usize + 1]);
            let (ty, tx) = (tr * th, tc * tw);
            let (a, b) = (y.0.max(ty), y.1.min(ty + th));
            let (l, r) = (x.0.max(tx), x.1.min(tx + tw));
            if a >= b || l >= r {
                continue;
            }
            let dst = (a - y.0) as i64 * strides[0] + (l - x.0) as i64 * strides[1];
            rows.push([k as i64, start as i64, (end - start) as i64, 0, k as i64, th as i64, tw as i64,
                       (a - ty) as i64, (b - ty) as i64, (l - tx) as i64, (r - tx) as i64, s.0 as i64, s.1 as i64,
                       dst, strides[0], strides[1], strides[2]]);
        }
    }
    Ok(rows)
}

/// The plan of a whole-JPEG image (the map, the macro): one piece of the region.
pub fn plan_whole(j: &Jpeg, file: usize, y: (u64, u64), x: (u64, u64), s: (u64, u64), strides: [i64; 3])
                  -> Result<Vec<[i64; PLAN_COLUMNS]>> {
    if y.0 >= y.1 || x.0 >= x.1 || !j.whole() {
        if !j.whole() {
            // a map with restart markers: its tiles, as the grid's
            let mut rows = Vec::new();
            for tr in y.0 / j.tile_h..=(y.1 - 1) / j.tile_h {
                if tr >= j.tiles_down {
                    continue;
                }
                let starts = j.row(tr)?;
                for tc in x.0 / j.tile_w..=(x.1 - 1) / j.tile_w {
                    if tc >= j.tiles_across {
                        continue;
                    }
                    let (ty, tx) = (tr * j.tile_h, tc * j.tile_w);
                    let (a, b) = (y.0.max(ty), y.1.min(ty + j.tile_h));
                    let (l, r) = (x.0.max(tx), x.1.min(tx + j.tile_w));
                    if a >= b || l >= r {
                        continue;
                    }
                    let (start, end) = (starts[tc as usize], starts[tc as usize + 1]);
                    rows.push([file as i64, start as i64, (end - start) as i64, 0, file as i64, j.tile_h as i64,
                               j.tile_w as i64, (a - ty) as i64, (b - ty) as i64, (l - tx) as i64, (r - tx) as i64,
                               s.0 as i64, s.1 as i64,
                               (a - y.0) as i64 * strides[0] + (l - x.0) as i64 * strides[1], strides[0], strides[1], strides[2]]);
                }
            }
            return Ok(rows);
        }
        return Ok(Vec::new());
    }
    // the whole file decoded as one segment (the plain JPEG codec: no header table)
    Ok(vec![[file as i64, 0, j.file_len as i64, 1, -1, j.height as i64, j.width as i64,
             y.0 as i64, y.1.min(j.height) as i64, x.0 as i64, x.1.min(j.width) as i64, s.0 as i64, s.1 as i64,
             0, strides[0], strides[1], strides[2]]])
}
