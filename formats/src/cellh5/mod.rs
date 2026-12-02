//! CellH5 (CellCognition's HDF5 layout; Workplan WP20, a new format, Rust only), on the
//! crate's HDF5 reader (`hdf5::objects`):
//!
//! - `/sample/<s>/plate/<plate>/experiment/<well>/position/<pos>/image/channel`: the
//!   position's pixels, (c, t, z, y, x); one image per position.
//! - `/definition/image/channel`: per channel its name, description, voxel size
//!   (x, y, z; 0 when unknown) and colour.
//! - `/.../image/time_lapse`: per frame its index and time stamps (seconds); the
//!   time step is their mean interval when they rise from every frame to the next.
//!
//! Reads are planned here for the read engine: each chunk is one segment decoded
//! through its HDF5 filter pipeline (the engine's "hdf5" codec), placed plane by plane.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::hdf5::objects::{DatasetInfo, Object, TypeDesc, H5};
use crate::model::PLAN_COLUMNS;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

/// A hard-linked child of a group, by name.
fn child(h: &H5, group: &Object, name: &str) -> Result<Option<(u64, Object)>> {
    for l in &group.links {
        if l.name == name && l.kind == "hard" {
            return Ok(Some((l.addr, h.object(l.addr)?)));
        }
    }
    Ok(None)
}

fn path(h: &H5, root: &Object, parts: &[&str]) -> Result<Option<(u64, Object)>> {
    let mut cur: Option<(u64, Object)> = None;
    for p in parts {
        let g = cur.as_ref().map(|c| &c.1).unwrap_or(root);
        match child(h, g, p)? {
            Some(c) => cur = Some(c),
            None => return Ok(None),
        }
    }
    Ok(cur)
}

/// The names of a group's hard-linked children, by name.
fn names(group: &Object) -> Vec<String> {
    group.links.iter().filter(|l| l.kind == "hard").map(|l| l.name.clone()).collect()
}

/// numpy's code of a plain number type (the image's samples).
fn number(t: &TypeDesc) -> Option<(&'static str, usize, bool)> {
    match t {
        TypeDesc::Int { size: 1, signed: false, .. } => Some(("uint8", 1, false)),
        TypeDesc::Int { size: 1, signed: true, .. } => Some(("int8", 1, false)),
        TypeDesc::Int { size: 2, signed: false, big } => Some(("uint16", 2, *big)),
        TypeDesc::Int { size: 2, signed: true, big } => Some(("int16", 2, *big)),
        TypeDesc::Int { size: 4, signed: false, big } => Some(("uint32", 4, *big)),
        TypeDesc::Int { size: 4, signed: true, big } => Some(("int32", 4, *big)),
        TypeDesc::Float { size: 4, big } => Some(("float32", 4, *big)),
        TypeDesc::Float { size: 8, big } => Some(("float64", 8, *big)),
        _ => None,
    }
}

/// A dataset's elements as stored, C order: compact, contiguous, or chunked with the
/// deflate and shuffle filters (small metadata tables; the image goes through the engine).
fn read_all(h: &H5, ds: &DatasetInfo) -> Result<Vec<u8>> {
    let shape = ds.shape.clone().unwrap_or_default();
    let item = ds.dtype.size as usize;
    let n: usize = shape.iter().product::<u64>() as usize;
    match ds.layout {
        "compact" => Ok(ds.compact.clone()),
        "contiguous" => match ds.address {
            Some(a) => h.read(a, n * item),
            None => Ok(vec![0u8; n * item]),
        },
        "chunked" if shape.len() == 1 => {
            let c = ds.chunk[0] as usize;
            let mut out = vec![0u8; n * item];
            for ch in h.chunks(ds.btree, 1)? {
                let mut data = h.read(ch.address, ch.size as usize)?;
                for (i, f) in ds.filters.iter().enumerate().rev() {
                    if ch.filter_mask & (1 << i) != 0 {
                        continue;
                    }
                    data = match f.id {
                        1 => miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&data, c * item + 64)
                            .map_err(|e| corrupt(format!("CellH5: a deflate chunk: {e:?}")))?,
                        2 => {
                            let k = data.len() / item.max(1);
                            let mut o = vec![0u8; data.len()];
                            for b in 0..item {
                                for j in 0..k {
                                    o[j * item + b] = data[b * k + j];
                                }
                            }
                            o
                        }
                        id => return Err(unsupported(format!("CellH5: a table with HDF5 filter {id}"))),
                    };
                }
                let start = ch.offset[0] as usize * item;
                let end = (start + data.len()).min(out.len());
                if start < end {
                    out[start..end].copy_from_slice(&data[..end - start]);
                }
            }
            Ok(out)
        }
        l => Err(unsupported(format!("CellH5: a table stored as {l}"))),
    }
}

/// A field of a compound element: its offset and type.
fn field<'a>(t: &'a TypeDesc, name: &str) -> Option<(usize, &'a TypeDesc)> {
    match t {
        TypeDesc::Compound { members, .. } => members.iter().find(|m| m.0 == name).map(|m| (m.1 as usize, &m.2)),
        _ => None,
    }
}

fn text(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).trim().to_string()
}

fn f64_le(b: &[u8]) -> f64 {
    f64::from_le_bytes(b[..8].try_into().unwrap())
}

#[derive(Debug, Clone, PartialEq)]
pub struct Channel {
    pub name: Option<String>,
    pub color: Option<String>,
}

/// One position's image: its name, shape (c, t, z, y, x), sample type and chunks.
#[derive(Debug, Clone)]
pub struct Image {
    pub name: String,
    pub plate: String,
    pub well: String,
    pub position: String,
    pub shape: Vec<u64>,
    pub dtype: &'static str,
    pub itemsize: usize,
    pub big_endian: bool,
    pub chunk: Vec<u64>,
    /// chunk origin -> (byte offset, size, filter mask)
    pub chunks: HashMap<Vec<u64>, (u64, u64, u32)>,
    /// the filter pipeline: (id, parameters)
    pub filters: Vec<(u16, Vec<u32>)>,
    /// the time step (seconds), when the stamps say
    pub time_step: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct CellH5 {
    pub path: PathBuf,
    pub images: Vec<Image>,
    pub channels: Vec<Channel>,
    /// voxel size x, y, z (µm), when not 0
    pub voxel: [Option<f64>; 3],
}

/// Whether the HDF5 file at `path` is CellH5 (its /definition and /sample groups).
pub fn is_cellh5(path: &Path) -> bool {
    let Ok(h) = H5::open(path) else { return false };
    let Ok(root) = h.object(h.root) else { return false };
    let n = names(&root);
    n.iter().any(|x| x == "definition") && n.iter().any(|x| x == "sample")
}

pub fn open(file: &Path) -> Result<CellH5> {
    let h = H5::open(file)?;
    let root = h.object(h.root)?;
    let (_, sample_group) = child(&h, &root, "sample")?
        .ok_or_else(|| Error::new(ErrorKind::NotFormat("CellH5"), "no /sample group"))?;
    // channels and voxel size
    let mut channels = Vec::new();
    let mut voxel = [None; 3];
    if let Some((_, o)) = path(&h, &root, &["definition", "image", "channel"])? {
        if let Some(ds) = &o.dataset {
            let data = read_all(&h, ds)?;
            let t = &ds.dtype.desc;
            let size = ds.dtype.size as usize;
            for (k, e) in data.chunks_exact(size.max(1)).enumerate() {
                let get = |n: &str| field(t, n);
                let name = get("channel_name").and_then(|(o, ft)| match ft {
                    TypeDesc::String { size, .. } => Some(text(&e[o..o + *size as usize])),
                    _ => None,
                });
                let color = get("color").and_then(|(o, ft)| match ft {
                    TypeDesc::String { size, .. } => Some(text(&e[o..o + *size as usize])),
                    _ => None,
                }).filter(|c| c.len() == 7 && c.starts_with('#')).map(|c| c.to_uppercase());
                if k == 0 {
                    if let Some((o, TypeDesc::Array { dims, base })) = get("voxel_size") {
                        if matches!(**base, TypeDesc::Float { size: 8, big: false }) && dims == &[3] {
                            for (j, v) in voxel.iter_mut().enumerate() {
                                let x = f64_le(&e[o + 8 * j..]);
                                *v = (x.is_finite() && x > 0.0).then_some(x);
                            }
                        }
                    }
                }
                channels.push(Channel { name: name.filter(|s| !s.is_empty()), color });
            }
        }
    }
    // the positions
    let mut images = Vec::new();
    for s in names(&sample_group) {
        let Some((_, sg)) = child(&h, &sample_group, &s)? else { continue };
        let Some((_, plates)) = child(&h, &sg, "plate")? else { continue };
        for plate in names(&plates) {
            let Some((_, pg)) = child(&h, &plates, &plate)? else { continue };
            let Some((_, exps)) = child(&h, &pg, "experiment")? else { continue };
            for well in names(&exps) {
                let Some((_, wg)) = child(&h, &exps, &well)? else { continue };
                let Some((_, positions)) = child(&h, &wg, "position")? else { continue };
                for pos in names(&positions) {
                    let Some((_, pgp)) = child(&h, &positions, &pos)? else { continue };
                    let Some((_, img)) = path(&h, &pgp, &["image", "channel"])? else { continue };
                    let Some(ds) = &img.dataset else { continue };
                    let shape = ds.shape.clone().unwrap_or_default();
                    if shape.len() != 5 {
                        return Err(unsupported(format!("CellH5: {plate} {well} {pos}: an image of {} axes", shape.len())));
                    }
                    let (dtype, itemsize, big_endian) = number(&ds.dtype.desc)
                        .ok_or_else(|| unsupported(format!("CellH5: {plate} {well} {pos}: samples of an unknown type")))?;
                    if ds.layout != "chunked" {
                        return Err(unsupported(format!("CellH5: {plate} {well} {pos}: an image stored {}", ds.layout)));
                    }
                    let mut chunks = HashMap::new();
                    for c in h.chunks(ds.btree, ds.chunk.len())? {
                        chunks.insert(c.offset.clone(), (c.address, c.size, c.filter_mask));
                    }
                    // the time step: the stamps' mean interval (timestamp_rel, else _abs)
                    let mut time_step = None;
                    if let Some((_, tl)) = path(&h, &pgp, &["image", "time_lapse"])? {
                        if let Some(tds) = &tl.dataset {
                            if let Ok(data) = read_all(&h, tds) {
                                let size = tds.dtype.size as usize;
                                for key in ["timestamp_rel", "timestamp_abs"] {
                                    if let Some((o, TypeDesc::Int { size: 4, .. })) = field(&tds.dtype.desc, key) {
                                        let v: Vec<i64> = data.chunks_exact(size.max(1))
                                            .map(|e| i32::from_le_bytes(e[o..o + 4].try_into().unwrap()) as i64).collect();
                                        // only stamps that rise from every frame to the next
                                        // say when the frames were taken (some files stamp
                                        // when they were written: 93 frames in 4 s)
                                        if v.len() > 1 && v.windows(2).all(|w| w[1] > w[0]) {
                                            time_step = Some((v[v.len() - 1] - v[0]) as f64 / (v.len() - 1) as f64);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    images.push(Image {
                        name: format!("{plate} {well} {pos}"), plate: plate.clone(), well: well.clone(),
                        position: pos.clone(), shape, dtype, itemsize, big_endian, chunk: ds.chunk.clone(),
                        chunks, filters: ds.filters.iter().map(|f| (f.id, f.values.clone())).collect(), time_step,
                    });
                }
            }
        }
    }
    if images.is_empty() {
        return Err(corrupt("CellH5: no position holds an image"));
    }
    Ok(CellH5 { path: file.to_path_buf(), images, channels, voxel })
}

/// The engine's plan for `region` ((start, stop) along c, t, z, y, x) of image `k`:
/// one row per chunk and leading index (c, t, z) of the part read, the chunk a segment
/// of prod(chunk[..4]) rows of chunk[4] columns. `strides`: the output's byte strides
/// along c, t, z, y, x. CODEC indexes `masks` (the chunks' filter masks, in the order
/// first seen; the caller makes one engine codec per mask); FILE is 0; DST a byte
/// offset into the output. Chunks never written are left out (the caller fills 0).
pub fn plan(f: &CellH5, k: usize, region: [(u64, u64); 5], strides: [i64; 5], masks: &mut Vec<u32>)
            -> Vec<[i64; PLAN_COLUMNS]> {
    let mut rows = Vec::new();
    let Some(im) = f.images.get(k) else { return rows };
    let ch = &im.chunk;
    if region.iter().zip(&im.shape).any(|(r, n)| r.0 >= r.1 || r.1 > *n) {
        return rows;
    }
    let seg_rows = (ch[0] * ch[1] * ch[2] * ch[3]) as i64;
    let ranges: Vec<Vec<u64>> = (0..5).map(|d| {
        let c = ch[d];
        (region[d].0 / c * c..region[d].1).step_by(c as usize).collect()
    }).collect();
    for &o0 in &ranges[0] {
        for &o1 in &ranges[1] {
            for &o2 in &ranges[2] {
                for &o3 in &ranges[3] {
                    for &o4 in &ranges[4] {
                        let origin = vec![o0, o1, o2, o3, o4];
                        let Some(&(addr, size, mask)) = im.chunks.get(&origin) else { continue };
                        let codec = match masks.iter().position(|&m| m == mask) {
                            Some(p) => p,
                            None => {
                                masks.push(mask);
                                masks.len() - 1
                            }
                        } as i64;
                        let lo: Vec<u64> = (0..5).map(|d| region[d].0.max(origin[d])).collect();
                        let hi: Vec<u64> = (0..5).map(|d| region[d].1.min(origin[d] + ch[d])).collect();
                        for c in lo[0]..hi[0] {
                            for t in lo[1]..hi[1] {
                                for z in lo[2]..hi[2] {
                                    let flat = (((c - o0) * ch[1] + (t - o1)) * ch[2] + (z - o2)) as i64;
                                    let y0 = flat * ch[3] as i64 + (lo[3] - o3) as i64;
                                    let dst = (c - region[0].0) as i64 * strides[0] + (t - region[1].0) as i64 * strides[1]
                                        + (z - region[2].0) as i64 * strides[2] + (lo[3] - region[3].0) as i64 * strides[3]
                                        + (lo[4] - region[4].0) as i64 * strides[4];
                                    rows.push([0, addr as i64, size as i64, codec, -1, seg_rows, ch[4] as i64,
                                               y0, y0 + (hi[3] - lo[3]) as i64, (lo[4] - o4) as i64, (hi[4] - o4) as i64,
                                               0, 1, dst, strides[3], strides[4], im.itemsize as i64]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    rows
}
