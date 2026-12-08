//! Leica reads without the engine's plans (Workplan MR56, Leica step 2), as
//! backends/lif.py's `_FrameBlock` and `_LifImage._read_rows` read them:
//!
//! - an XLIF memory block assembled from frame files, each at its byte offset in the
//!   block: LOF frames read in place, TIFF frames decoded through the TIFF model and the
//!   read engine, JPEG / PNG / BMP frames decoded whole (`picture`); decoded frames are
//!   kept in a bounded cache; bytes no frame provides read as 0. A frame decoded as RGB
//!   where the block holds one sample per pixel gives its first sample.
//! - the samples of each plane taken from the block's bytes: one read spanning the rows
//!   when the bytes skipped between them cost less than separate reads.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use micro_reader_formats::error::{Error, ErrorKind, Result};
use micro_reader_formats::lif::model::Leica;
use micro_reader_formats::lif::structure::Block;
use micro_reader_formats::text::repr;

/// Decoded frame files kept (`FRAME_CACHE_BYTES`).
const CACHE_BYTES: usize = 128 << 20;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

/// Decoded frames by file, their use order (oldest first) and their bytes.
type Lru = (HashMap<PathBuf, Arc<Vec<u8>>>, VecDeque<PathBuf>, usize);

/// The decoded frame files of one Leica file (a least-recently-used cache).
#[derive(Default)]
pub struct Frames {
    cache: Mutex<Lru>,
}

impl Frames {
    fn get(&self, path: &Path) -> Option<Arc<Vec<u8>>> {
        let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let hit = c.0.get(path).cloned();
        if hit.is_some() {
            c.1.retain(|p| p != path);
            c.1.push_back(path.to_path_buf());
        }
        hit
    }

    fn put(&self, path: &Path, data: Arc<Vec<u8>>) {
        if data.len() > CACHE_BYTES {
            return;
        }
        let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if c.0.insert(path.to_path_buf(), data.clone()).is_none() {
            c.2 += data.len();
            c.1.push_back(path.to_path_buf());
        }
        while c.2 > CACHE_BYTES {
            let Some(old) = c.1.pop_front() else { break };
            if let Some(v) = c.0.remove(&old) {
                c.2 -= v.len();
            }
        }
    }
}

fn pread(f: &File, buf: &mut [u8], at: u64) -> std::io::Result<usize> {
    let mut done = 0;
    while done < buf.len() {
        #[cfg(windows)]
        let k = std::os::windows::fs::FileExt::seek_read(f, &mut buf[done..], at + done as u64)?;
        #[cfg(unix)]
        let k = std::os::unix::fs::FileExt::read_at(f, &mut buf[done..], at + done as u64)?;
        if k == 0 {
            break;
        }
        done += k;
    }
    Ok(done)
}

/// `n` bytes of a file at `at`; short: "pixel data ends early".
fn file_bytes(path: &Path, at: u64, buf: &mut [u8]) -> Result<()> {
    let f = File::open(path)?;
    if pread(&f, buf, at)? != buf.len() {
        return Err(corrupt(format!("{}: pixel data ends early", repr(&path.to_string_lossy()))));
    }
    Ok(())
}

/// The read engine of frame decodes (its own: a frame file is opened, read whole and
/// closed; nothing cached there).
fn engine() -> &'static crate::engine::Engine {
    static ENGINE: OnceLock<crate::engine::Engine> = OnceLock::new();
    ENGINE.get_or_init(|| crate::engine::Engine::new(0, 0))
}

/// The pixels of a TIFF frame file's first image, C order, native, and its shape, its
/// segments decoded on `threads` threads (the Python reader decodes them on its pool).
fn tiff_pixels(path: &Path, threads: usize) -> Result<(Vec<u8>, Vec<u64>)> {
    use micro_reader_formats::tiff::model::{ImageModel, Options};
    let opts = Options { mosaic: false, all_levels: false, rename: Vec::new(), turbo: true,
                         path_text: path.to_string_lossy().into_owned() };
    let m = ImageModel::open(path, false, &opts)?;
    if let Some(why) = &m.served {
        return Err(unsupported(format!("{}: {why}", repr(&path.to_string_lossy()))));
    }
    let k = m.images.iter().position(|im| im.listed).ok_or_else(|| corrupt("a TIFF frame without an image"))?;
    let im = &m.images[k];
    let st = &m.stores[im.stored];
    let item = match im.dtype {
        "uint8" | "int8" | "bool" => 1,
        "uint16" | "int16" | "float16" => 2,
        "uint32" | "int32" | "float32" => 4,
        _ => 8,
    };
    let shape = im.shape.clone();
    let mut strides = vec![item as i64; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1] as i64;
    }
    let total: u64 = shape.iter().product::<u64>() * item as u64;
    let region: Vec<(u64, u64)> = shape.iter().map(|&n| (0, n)).collect();
    let plan = m.plan(k, &region, &strides, 8 << 20)?;
    let mut out = vec![0u8; total as usize];
    if plan.rows.is_empty() {
        return Ok((out, shape));
    }
    let c = st.codec.as_ref().ok_or_else(|| corrupt("a TIFF frame without a codec"))?;
    let codec = crate::engine::Codec {
        kind: crate::engine::Kind::parse(c.kind).ok_or_else(|| unsupported(format!("codec {}", c.kind)))?,
        itemsize: c.itemsize, samples: c.samples, predictor: c.predictor, big_endian: c.big_endian,
        colour: micro_reader_codecs::decode::JpegColour::parse(c.colour)
            .ok_or_else(|| unsupported(format!("JPEG colour {}", c.colour)))?,
        jpeg_header: c.jpeg_header, eer: c.eer, gap: c.gap, bgr: false, hdf5: Vec::new(), hdf5_mask: 0,
        bits: c.bits, reverse_bits: c.reverse_bits,
        scaled: c.scaled.map(|(stored, signed, square, scale)| crate::engine::Scaled { stored, signed, square, scale }),
        row_bytes: 0, area: 0, stream: 0,
    };
    let eng = engine();
    let files: Vec<u64> = m.files().iter().map(|p| eng.files.open(&p.to_string_lossy()))
        .collect::<std::io::Result<_>>()?;
    let addr = out.as_mut_ptr() as i64;
    let mut flat = Vec::with_capacity(plan.rows.len() * 17);
    for r in &plan.rows {
        let mut r = *r;
        r[0] = files[r[0] as usize] as i64;
        r[3] = 0;
        r[13] += addr;
        flat.extend_from_slice(&r);
    }
    let tables = plan.tables.iter().map(|t| t.as_ref().clone()).collect();
    let result = crate::engine::Plan::new(&flat, vec![codec], tables, (addr as usize, out.len()))
        .and_then(|p| eng.read_jobs(&p, threads.max(1)));
    for id in files {
        eng.files.close(id);
    }
    result.map_err(corrupt)?;
    Ok((out, shape))
}

/// The first sample of each pixel of 3-sample pixels (`array[..., 0]`).
fn first_samples(data: &[u8], item: usize) -> Vec<u8> {
    // one allocation (a Vec per pixel made a 1600 x 1200 frame take 50 ms, 2026-12-01)
    let mut out = Vec::with_capacity(data.len() / 3);
    for p in data.chunks_exact(3 * item) {
        out.extend_from_slice(&p[..item]);
    }
    out
}

/// A frame file's bytes as the XLIF block holds them (`_FrameBlock._page` / `_copy`).
fn frame_bytes(frames: &Frames, path: &Path, frame_size: u64, where_: &str, threads: usize) -> Result<Arc<Vec<u8>>> {
    if let Some(hit) = frames.get(path) {
        return Ok(hit);
    }
    let at = repr(&path.to_string_lossy());
    let ext = path.extension().map(|e| format!(".{}", e.to_string_lossy().to_lowercase())).unwrap_or_default();
    let data = match ext.as_str() {
        ".tif" | ".tiff" => {
            let (pixels, shape) = tiff_pixels(path, threads)?;
            let total = pixels.len() as u64;
            let item = (total / shape.iter().product::<u64>().max(1)) as usize;
            if total == 3 * frame_size && shape.last() == Some(&3) {
                first_samples(&pixels, item)
            } else if total == frame_size {
                pixels
            } else {
                return Err(corrupt(format!("{where_}: frame {at} holds {total} bytes, the XLIF says {frame_size}")));
            }
        }
        ".jpg" | ".jpeg" | ".png" | ".bmp" => {
            let raw = std::fs::read(path)?;
            let wrap = |e: Error| Error::new(e.kind, format!("{where_}: frame {at}: {}", e.message));
            let info = micro_reader_formats::raster::info_of(&raw).map_err(wrap)?;
            let mut pixels = crate::picture::decode(&raw, &info).map_err(|m| wrap(corrupt(m)))?;
            let mut samples = info.samples as usize;
            if let Some((palette, cols)) = &info.palette {
                pixels = crate::picture::apply_palette(&pixels, palette, *cols);
                samples = *cols;
            }
            let item = if info.dtype == "<u2" { 2 } else { 1 };
            let n = pixels.len() as u64;
            if n == frame_size {
                pixels
            } else if samples == 3 && n == 3 * frame_size {
                first_samples(&pixels, item)
            } else {
                return Err(corrupt(format!("{where_}: frame {at} decodes to {n} bytes, the XLIF says {frame_size}")));
            }
        }
        _ => return Err(unsupported(format!("{where_}: frame file type {} ({at})", repr(&ext)))),
    };
    let data = Arc::new(data);
    frames.put(path, data.clone());
    Ok(data)
}

/// Bytes `at..at + buf.len()` of a memory block (`readinto`); bytes no frame provides: 0.
fn block_bytes(m: &Leica, frames: &Frames, block: &Block, where_: &str, at: u64, buf: &mut [u8],
               threads: usize) -> Result<()> {
    match block {
        Block::File { path, offset, .. } => file_bytes(path, offset + at, buf),
        Block::Frames { frames: list, .. } => {
            buf.fill(0);
            let end = at + buf.len() as u64;
            for (path, offset, size) in list {
                let (lo, hi) = (at.max(*offset), end.min(offset + size));
                if lo >= hi {
                    continue;
                }
                let piece = &mut buf[(lo - at) as usize..(hi - at) as usize];
                let lof = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("lof"));
                if lof {
                    let (data, _) = m.lof_block(path, where_)?;
                    file_bytes(path, data + (lo - offset), piece)?;
                } else {
                    let bytes = frame_bytes(frames, path, *size, where_, threads)?;
                    let a = (lo - offset) as usize;
                    let b = (hi - offset) as usize;
                    let src = bytes.get(a..b).ok_or_else(|| corrupt(format!("{where_}: frame {} ends early",
                                                                             repr(&path.to_string_lossy()))))?;
                    piece.copy_from_slice(src);
                }
            }
            Ok(())
        }
    }
}

/// `width` values of `N` bytes from `from` (step `sx` bytes) to `to` (step `sc` bytes).
///
/// # Safety
/// Every source and destination value of the run must lie in memory the caller may read and write.
unsafe fn gather<const N: usize>(from: *const u8, to: *mut u8, width: u64, sx: u64, sc: i64) {
    for x in 0..width as usize {
        let v = std::ptr::read_unaligned(from.add(x * sx as usize) as *const [u8; N]);
        std::ptr::write_unaligned(to.offset(x as isize * sc as isize) as *mut [u8; N], v);
    }
}

/// Image `k`'s block (`tile`: of tile `k`) for `ranges` into the output at `out`
/// (address, length; its byte `strides` along the image's axes). Returns the values read
/// as the Python reader counts them.
#[allow(clippy::too_many_arguments)]
pub fn read(m: &Leica, frames: &Frames, k: usize, tile: bool, ranges: &[(i64, i64)], strides: &[i64],
            out: (usize, usize), raw_task_bytes: u64, separate: u64, threads: usize) -> Result<u64> {
    let (planes, samples, sstride) = m.planes(k, tile, ranges, strides)?;
    let (l, block, where_) = m.layout_of(k, tile);
    let st = |a: &str| l.stride.iter().find(|(xx, _)| xx == a).map_or(0, |(_, v)| *v);
    let (sy, sx, item) = (st("y"), st("x"), l.itemsize);
    let (ys, xs) = (ranges[3], ranges[4]);
    let width = (xs.1 - xs.0) as u64;
    let lowest = *l.sample_offsets.iter().min().unwrap_or(&0);
    let highest = *l.sample_offsets.iter().max().unwrap_or(&0);
    let row_span = (width.max(1) - 1) * sx + (highest - lowest) + item;
    let per_task = (raw_task_bytes / sy.max(1)).max(1);
    let rel: Vec<u64> = samples.iter().map(|s| s - lowest).collect();
    let (sr, sc) = (strides[3], strides[4]);
    let item_us = item as usize;
    // one row of one sample: `width` values from `buf` at `src` (step `sx`) to the output at
    // `dst` (step `sc`), the bounds of both checked once (2026-12-01: a check and a slice per
    // value made warm reads of cached frames 5-40x slower than the Python reader's numpy copy)
    let row = |buf: &[u8], src: u64, dst: i64| -> Result<()> {
        if width == 0 {
            return Ok(());
        }
        let last_dst = dst + (width as i64 - 1) * sc;
        if dst.min(last_dst) < 0 || dst.max(last_dst) as usize + item_us > out.1 {
            return Err(corrupt("a Leica read outside its output"));
        }
        if (src + (width - 1) * sx) as usize + item_us > buf.len() {
            return Err(corrupt("a Leica read outside its frame"));
        }
        let from = buf[src as usize..].as_ptr();
        let to = (out.0 as i64 + dst) as *mut u8;
        // SAFETY: both ends of the source and the output run were checked above, and the
        // caller holds the output buffer for the call
        unsafe {
            if sx == item && sc == item as i64 {
                std::ptr::copy_nonoverlapping(from, to, width as usize * item_us);
            } else {
                match item_us {
                    1 => gather::<1>(from, to, width, sx, sc),
                    2 => gather::<2>(from, to, width, sx, sc),
                    4 => gather::<4>(from, to, width, sx, sc),
                    8 => gather::<8>(from, to, width, sx, sc),
                    _ => for x in 0..width as usize {
                        std::ptr::copy_nonoverlapping(from.add(x * sx as usize), to.offset(x as isize * sc as isize), item_us);
                    },
                }
            }
        }
        Ok(())
    };
    for (base, dst) in &planes {
        let mut y0 = ys.0 as u64;
        while y0 < ys.1 as u64 {
            let rows = (ys.1 as u64).min(y0 + per_task) - y0;
            let first = base + y0 * sy + xs.0 as u64 * sx + lowest;
            let skipped = (sy as i64 - row_span as i64) * (rows as i64 - 1);
            let row_dst = |r: u64| dst + (y0 + r - ys.0 as u64) as i64 * sr;
            if rows == 1 || skipped <= (rows as i64 - 1) * separate as i64 {
                let span = (rows - 1) * sy + row_span;
                let mut buf = vec![0u8; span as usize];
                block_bytes(m, frames, block, where_, first, &mut buf, threads)?;
                for r in 0..rows {
                    for (j, off) in rel.iter().enumerate() {
                        row(&buf, r * sy + off, row_dst(r) + j as i64 * sstride)?;
                    }
                }
            } else {
                let mut buf = vec![0u8; row_span as usize];
                for r in 0..rows {
                    block_bytes(m, frames, block, where_, first + r * sy, &mut buf, threads)?;
                    for (j, off) in rel.iter().enumerate() {
                        row(&buf, *off, row_dst(r) + j as i64 * sstride)?;
                    }
                }
            }
            y0 += per_task;
        }
    }
    Ok(m.counted(k, tile, planes.len(), ys, xs, raw_task_bytes, separate))
}
