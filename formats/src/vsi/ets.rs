//! An ETS file (`_<name>_/stack<N>/frame_t*.ets` beside a VSI): the SIS header, the
//! ETS header and the tile table. Ported from micro-reader's backends/_ets.py (its
//! layout as slideio reads it: Stanislav Melnikov, BSD-3, `etsfile.cpp`).

use std::fs::File;
use std::path::Path;

use crate::error::{Error, ErrorKind, Result};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn quoted(p: &Path) -> String {
    format!("'{}'", p.to_string_lossy().replace('\\', "\\\\"))
}

#[derive(Debug, Clone)]
pub struct Ets {
    pub version: u32,
    pub ndim: u32,
    pub components: u32,
    pub color_space: u32,
    pub compression: u32,
    pub quality: u32,
    /// (rows, columns) of a tile
    pub tile: (u32, u32),
    pub background: [u32; 10],
    pub pyramid: bool,
    /// numpy's code of a component ("u1", "<u2", ...)
    pub dtype: &'static str,
    pub itemsize: usize,
    /// (level, then the tile's coordinates without the level) -> (offset, size), in table order
    pub tiles: Vec<(Vec<i32>, u64, u32)>,
    /// the largest value of each coordinate (0 at least)
    pub top: Vec<i32>,
    pub levels: i32,
    /// the coordinates between the tile row and the level
    pub extra_dims: i32,
}

fn read_at(f: &File, offset: u64, n: usize) -> std::io::Result<Vec<u8>> {
    let mut buf = vec![0u8; n];
    let mut done = 0;
    while done < n {
        #[cfg(windows)]
        let k = std::os::windows::fs::FileExt::seek_read(f, &mut buf[done..], offset + done as u64)?;
        #[cfg(unix)]
        let k = std::os::unix::fs::FileExt::read_at(f, &mut buf[done..], offset + done as u64)?;
        if k == 0 {
            break;
        }
        done += k;
    }
    buf.truncate(done);
    Ok(buf)
}

fn u32at(b: &[u8], i: usize) -> Result<u32> {
    b.get(i..i + 4).map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .ok_or_else(|| corrupt("an ETS header cut short"))
}

/// `EtsFile(path)`: the header and the tile table.
pub fn open(path: &Path) -> Result<Ets> {
    let f = File::open(path)?;
    let head = read_at(&f, 0, 64)?;
    if head.len() < 64 || &head[..3] != b"SIS" {
        return Err(corrupt(format!("{}: no ETS file (no SIS header)", quoted(path))));
    }
    let (header_size, version, ndim) = (u32at(&head, 4)?, u32at(&head, 8)?, u32at(&head, 12)?);
    let extra_at = u64::from_le_bytes(head[16..24].try_into().unwrap());
    let extra_size = u32at(&head, 24)?;
    let chunks_at = u64::from_le_bytes(head[32..40].try_into().unwrap());
    let n_chunks = u32at(&head, 40)? as usize;
    if header_size != 64 || ndim < 2 {
        return Err(corrupt(format!("{}: ETS header size {header_size}, {ndim} dimensions", quoted(path))));
    }
    let extra = read_at(&f, extra_at, (extra_size as usize).max(228))?;
    if extra.len() < 3 || &extra[..3] != b"ETS" {
        return Err(corrupt(format!("{}: no ETS header at byte {extra_at}", quoted(path))));
    }
    let v: Vec<u32> = (0..9).map(|k| u32at(&extra, 4 + 4 * k)).collect::<Result<_>>()?;
    let (component_type, components, color_space, compression, quality) = (v[1], v[2], v[3], v[4], v[5]);
    let (tile_x, tile_y) = (v[6], v[7]);
    let mut background = [0u32; 10];
    for (k, b) in background.iter_mut().enumerate() {
        *b = u32at(&extra, 40 + 17 * 4 + 4 * k)?;
    }
    let pyramid = u32at(&extra, 40 + 27 * 4 + 4)? != 0;
    let (dtype, itemsize) = match component_type {
        1 => ("i1", 1), 2 => ("u1", 1), 3 => ("<i2", 2), 4 => ("<u2", 2), 5 => ("<i4", 4), 6 => ("<u4", 4),
        7 => ("<i8", 8), 8 => ("<u8", 8), 9 => ("<f4", 4), 10 => ("<f8", 8),
        t => return Err(unsupported(format!("{}: ETS component type {t}", quoted(path)))),
    };
    let name = match compression {
        0 => "raw", 2 => "JPEG", 3 => "JPEG 2000", 5 => "lossless JPEG", 8 => "PNG", 9 => "BMP",
        _ => "",
    };
    if name.is_empty() || compression == 9 {
        let shown = if name.is_empty() { compression.to_string() } else { name.to_string() };
        return Err(unsupported(format!("{}: ETS compression {shown} is not supported", quoted(path))));
    }
    let nd = ndim as usize;
    let record = 4 + 4 * nd + 8 + 4 + 4;
    let table = read_at(&f, chunks_at, record * n_chunks)?;
    if table.len() != record * n_chunks {
        return Err(corrupt(format!("{}: the ETS tile table ends early", quoted(path))));
    }
    let mut tiles: Vec<(Vec<i32>, u64, u32)> = Vec::with_capacity(n_chunks);
    let mut at: std::collections::HashMap<Vec<i32>, usize> = std::collections::HashMap::new();
    let mut top = vec![0i32; nd];
    for k in 0..n_chunks {
        let r = &table[k * record..(k + 1) * record];
        let coords: Vec<i32> = (0..nd).map(|d| i32::from_le_bytes(r[4 + 4 * d..8 + 4 * d].try_into().unwrap())).collect();
        let offset = u64::from_le_bytes(r[4 + 4 * nd..12 + 4 * nd].try_into().unwrap());
        let size = u32::from_le_bytes(r[12 + 4 * nd..16 + 4 * nd].try_into().unwrap());
        let level = if pyramid { coords[nd - 1] } else { 0 };
        let mut key = vec![level];
        key.extend_from_slice(if pyramid { &coords[..nd - 1] } else { &coords[..] });
        match at.get(&key) {
            Some(&i) => {
                tiles[i].1 = offset;
                tiles[i].2 = size;
            }
            None => {
                at.insert(key.clone(), tiles.len());
                tiles.push((key, offset, size));
            }
        }
        for (t, c) in top.iter_mut().zip(&coords) {
            *t = (*t).max(*c);
        }
    }
    let levels = if pyramid { top[nd - 1] + 1 } else { 1 };
    let extra_dims = ndim as i32 - 2 - pyramid as i32;
    Ok(Ets { version, ndim, components, color_space, compression, quality, tile: (tile_y, tile_x), background,
             pyramid, dtype, itemsize, tiles, top, levels, extra_dims })
}

impl Ets {
    /// The tiles by key (level, tile column, tile row, the other coordinates).
    pub fn index(&self) -> std::collections::HashMap<Vec<i32>, (u64, u32)> {
        self.tiles.iter().map(|(k, o, s)| (k.clone(), (*o, *s))).collect()
    }
}

/// The engine's rows for rows `y`, columns `x`, components `s` of `level` at the other
/// coordinates of each plane in `planes` ((coordinates, byte offset of the plane in the
/// output)), `strides` the output's byte strides along y, x and components; a tile the
/// table lacks has no row (the caller fills it with the background). FILE 0, CODEC 0
/// (the ETS's compression), COUNT the tile's size (0 for raw tiles).
#[allow(clippy::too_many_arguments)]
pub fn plan(e: &Ets, index: &std::collections::HashMap<Vec<i32>, (u64, u32)>, level: i32, planes: &[(Vec<i32>, i64)],
            y: (i64, i64), x: (i64, i64), s: (i64, i64), strides: [i64; 3]) -> Vec<[i64; crate::model::PLAN_COLUMNS]> {
    let (th, tw) = (e.tile.0 as i64, e.tile.1 as i64);
    let mut rows = Vec::new();
    if y.0 >= y.1 || x.0 >= x.1 || th == 0 || tw == 0 {
        return rows;
    }
    let mut key = Vec::with_capacity(3 + e.extra_dims.max(0) as usize);
    for (extra, dst) in planes {
        for ty in y.0 / th..=(y.1 - 1) / th {
            for tx in x.0 / tw..=(x.1 - 1) / tw {
                key.clear();
                key.extend_from_slice(&[level, tx as i32, ty as i32]);
                key.extend_from_slice(extra);
                let Some(&(offset, size)) = index.get(&key) else { continue };
                let (y0, y1) = (y.0.max(ty * th), y.1.min((ty + 1) * th));
                let (x0, x1) = (x.0.max(tx * tw), x.1.min((tx + 1) * tw));
                rows.push([0, offset as i64, if e.compression == 0 { 0 } else { size as i64 }, 0, -1, th, tw,
                           y0 - ty * th, y1 - ty * th, x0 - tx * tw, x1 - tx * tw, s.0, s.1,
                           dst + (y0 - y.0) * strides[0] + (x0 - x.0) * strides[1], strides[0], strides[1], strides[2]]);
            }
        }
    }
    rows
}
