//! Read plans for HDF5 datasets (Workplan MR5 / MR56): a region of a dataset into an
//! output array, as rows of the read engine (backends/_hdf5.py `ChunkReader._plan_engine`
//! and `_plan_contiguous`, now in Rust).
//!
//! - Contiguous data: one engine row per index of the leading axes, reading the rows and
//!   columns of the last two axes in place (raw codec); data never written reads as the
//!   fill value.
//! - Chunked data: every chunk the region covers, one engine row per leading index of
//!   each chunk's part, decoded by the engine's `hdf5` codec (the dataset's filter
//!   pipeline, the chunk's filter mask) or read in place when the dataset has no filter;
//!   chunks never written read as the fill value.
//! - Trailing axes read whole across a chunk fold into the axis before them, and a short
//!   last axis (channels last, at most `SAMPLE_AXIS_MAX`) is a pixel's samples, so a row
//!   of the engine is a row of pixels.

use super::objects::{DatasetInfo, TypeDesc};
use super::tree::{Node, Tree};
use crate::error::{Error, ErrorKind, Result};
use crate::text::repr;

/// Columns of one engine row.
pub const PLAN_COLUMNS: usize = 17;
/// A last axis this short is read as a pixel's samples.
pub const SAMPLE_AXIS_MAX: u64 = 64;

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

/// A codec the plan's rows name: "raw" (in place) or "hdf5" (the filter pipeline with a
/// chunk's filter mask).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Codec {
    pub kind: &'static str,
    pub itemsize: usize,
    pub samples: usize,
    pub big_endian: bool,
    pub filters: Vec<(u16, Vec<u32>)>,
    pub mask: u32,
}

/// A rectangle of the output to fill with a value: its first byte, extent and byte
/// strides per axis.
#[derive(Debug, Clone, PartialEq)]
pub struct Fill {
    pub dst: i64,
    pub shape: Vec<u64>,
    pub strides: Vec<i64>,
    pub value: Vec<u8>,
}

/// What a read needs: the engine's rows (column 0: the tree's file number; column 3: the
/// codec's number in `codecs`; column 13: a byte offset in the output), and the output's
/// rectangles that take a fill value.
#[derive(Debug, Default)]
pub struct Plan {
    pub rows: Vec<[i64; PLAN_COLUMNS]>,
    pub codecs: Vec<Codec>,
    pub fills: Vec<Fill>,
    /// the datasets read (`where_text`), for the engine's errors
    pub datasets: Vec<String>,
}

impl Plan {
    fn codec(&mut self, c: Codec) -> i64 {
        if let Some(k) = self.codecs.iter().position(|x| *x == c) {
            return k as i64;
        }
        self.codecs.push(c);
        (self.codecs.len() - 1) as i64
    }
}

/// HDF5 filters by number (errors name them).
pub fn filter_name(id: u16) -> Option<&'static str> {
    Some(match id {
        1 => "deflate", 2 => "shuffle", 3 => "Fletcher-32", 4 => "szip", 6 => "scaleoffset", 307 => "bzip2",
        32000 => "LZF", 32001 => "Blosc", 32004 => "LZ4", 32008 => "bitshuffle", 32013 => "zfp", 32015 => "zstd",
        32017 => "SZ", 32026 => "Blosc2",
        _ => return None,
    })
}

/// Whether the read engine decodes HDF5 filter `id` with parameters `p` (its
/// `hdf5_filters::supported`): deflate, shuffle, Fletcher-32, LZF, LZ4, zstd, and
/// scaleoffset of integers.
pub fn decoded(id: u16, p: &[u32]) -> bool {
    match id {
        1 | 2 | 3 | 32000 | 32004 | 32015 => true,
        6 => p.len() == 20 && p[0] == 2 && p[3] == 0 && [1, 2, 4, 8].contains(&p[4]),
        _ => false,
    }
}

/// (itemsize, big-endian) of a dataset's numbers; refused for other element types.
pub fn element(info: &DatasetInfo, where_: &str) -> Result<(usize, bool)> {
    match &info.dtype.desc {
        TypeDesc::Int { size, big, .. } | TypeDesc::Float { size, big } | TypeDesc::Bitfield { size, big } => {
            Ok((*size as usize, *big))
        }
        TypeDesc::Enum { base, .. } => match base.as_ref() {
            TypeDesc::Int { size, big, .. } => Ok((*size as usize, *big)),
            _ => Err(unsupported(format!("{where_}: elements of type {} are not pixels", info.dtype.numpy))),
        },
        _ => Err(unsupported(format!("{where_}: elements of type {} are not pixels", info.dtype.numpy))),
    }
}

/// `where_text`: the file and dataset, for errors.
pub fn where_text(tree: &Tree, n: &Node) -> String {
    format!("{}, dataset {}", repr(&tree.path(n.file).to_string_lossy()), repr(&n.name))
}

/// Plan `region` ((start, stop) per dataset axis) of dataset `n` into the output at
/// byte offset `dst` with byte `strides` per dataset axis.
pub fn plan(tree: &Tree, n: &Node, region: &[(u64, u64)], strides: &[i64], dst: i64, out: &mut Plan) -> Result<()> {
    let o = tree.object(n)?;
    let where_ = where_text(tree, n);
    let info = o.dataset.as_ref().ok_or_else(|| unsupported(format!("{where_}: not a dataset")))?;
    let shape = info.shape.clone().ok_or_else(|| unsupported(format!("{where_}: a dataset without a dataspace")))?;
    if region.len() != shape.len() {
        return Err(unsupported(format!("{where_}: a read of {} axes of a {}-D dataset", region.len(), shape.len())));
    }
    if region.iter().any(|(a, b)| a >= b) {
        return Ok(());
    }
    if !out.datasets.contains(&where_) {
        out.datasets.push(where_.clone());
    }
    let (item, big) = element(info, &where_)?;
    let fill = info.fill.clone().filter(|f| f.len() == item).unwrap_or_else(|| vec![0; item]);
    match info.layout {
        "contiguous" => {
            if info.external > 0 {
                return Err(unsupported(format!("{where_}: data in external raw files")));
            }
            let Some(address) = info.address else {
                out.fills.push(Fill { dst, shape: region.iter().map(|(a, b)| b - a).collect(), strides: strides.to_vec(), value: fill });
                return Ok(());
            };
            contiguous(n.file, address, &shape, region, strides, dst, item, big, out);
            Ok(())
        }
        "chunked" => chunked(tree, n, info, &shape, region, strides, dst, item, big, fill, out),
        "compact" => Err(unsupported(format!("{where_}: compact datasets are not read as images"))),
        other => Err(unsupported(format!("{where_}: {other} datasets are not read"))),
    }
}

/// Rows of a contiguous dataset's `region` (raw reads in place).
#[allow(clippy::too_many_arguments)]
fn contiguous(file: usize, address: u64, shape: &[u64], region: &[(u64, u64)], strides: &[i64], dst: i64, item: usize,
              big: bool, out: &mut Plan) {
    // as a stack of 2-D arrays: (rows, columns) the last two axes (a 1-D dataset: one row)
    let (mut shp, mut reg, mut st) = (shape.to_vec(), region.to_vec(), strides.to_vec());
    if shp.is_empty() {
        shp = vec![1];
        reg = vec![(0, 1)];
        st = vec![item as i64];
    }
    if shp.len() == 1 {
        shp.insert(0, 1);
        reg.insert(0, (0, 1));
        st.insert(0, 0);
    }
    let elem_all: Vec<u64> = (0..shp.len()).map(|k| shp[k + 1..].iter().product::<u64>()).collect();
    // a short last axis (channels last): the pixels' samples
    let (mut samples, mut s_range, mut s_stride) = (1u64, (0u64, 1u64), item as i64);
    if shp.len() >= 3 && *shp.last().unwrap() <= SAMPLE_AXIS_MAX {
        samples = shp.pop().unwrap();
        s_range = reg.pop().unwrap();
        s_stride = st.pop().unwrap();
    }
    let codec = out.codec(Codec { kind: "raw", itemsize: item, samples: samples as usize, big_endian: big,
                                  filters: Vec::new(), mask: 0 });
    let d = shp.len();
    let elem = &elem_all[..d];
    let lead = d - 2;
    let counts: Vec<u64> = reg[..lead].iter().map(|(a, b)| b - a).collect();
    let total: u64 = counts.iter().product();
    for v in 0..total {
        let mut rest = v;
        let mut idx = vec![0u64; lead];
        for k in (0..lead).rev() {
            idx[k] = rest % counts[k];
            rest /= counts[k];
        }
        let mut offset = address;
        let mut at = dst;
        for k in 0..lead {
            offset += (reg[k].0 + idx[k]) * elem[k] * item as u64;
            at += idx[k] as i64 * st[k];
        }
        out.rows.push([file as i64, offset as i64, 0, codec, -1, shp[d - 2] as i64, shp[d - 1] as i64,
                       reg[d - 2].0 as i64, reg[d - 2].1 as i64, reg[d - 1].0 as i64, reg[d - 1].1 as i64,
                       s_range.0 as i64, s_range.1 as i64, at, st[d - 2], st[d - 1], s_stride]);
    }
}

/// A chunk's part: its start and stop in the chunk, where it goes, and the chunk's
/// (offset, size, filter mask).
type Part = (Vec<u64>, Vec<u64>, i64, (u64, u64, u32));

/// Rows of a chunked dataset's `region` (`ChunkReader._plan_engine`).
#[allow(clippy::too_many_arguments)]
fn chunked(tree: &Tree, n: &Node, info: &DatasetInfo, shape: &[u64], region: &[(u64, u64)], strides: &[i64], dst: i64,
           item: usize, big: bool, fill: Vec<u8>, out: &mut Plan) -> Result<()> {
    let mut chunks = info.chunk.clone();
    if chunks.len() != shape.len() || chunks.contains(&0) {
        return Err(Error::new(ErrorKind::Malformed, format!("{}: chunks of {} axes for a {}-D dataset",
                                                            where_text(tree, n), chunks.len(), shape.len())));
    }
    let filters: Vec<(u16, Vec<u32>)> = info.filters.iter().map(|f| (f.id, f.values.clone())).collect();
    let missing: Vec<String> = filters.iter().filter(|(id, p)| !decoded(*id, p))
        .map(|(id, _)| format!("{} ({id})", filter_name(*id).unwrap_or("unknown"))).collect();
    if !missing.is_empty() {
        let mut w = where_text(tree, n);
        w.push_str(&format!(", [{}]", region.iter().map(|(a, b)| format!("{a}:{b}")).collect::<Vec<_>>().join(", ")));
        return Err(unsupported(format!("{w}: HDF5 filter {} is not built into micro-reader; h5py applies it with the                                         hdf5plugin package (pip install hdf5plugin)", missing.join(", "))));
    }
    let map = tree.chunk_map(n)?;
    // the chunks' origins the region covers, in C order
    let d = shape.len();
    let firsts: Vec<Vec<u64>> = (0..d).map(|k| {
        let (a, b) = region[k];
        let c = chunks[k];
        (a / c * c..b).step_by(c as usize).collect()
    }).collect();
    let total: usize = firsts.iter().map(|v| v.len()).product();
    let mut present: Vec<(Vec<u64>, (u64, u64, u32))> = Vec::new();
    for v in 0..total {
        let mut rest = v;
        let mut origin = vec![0u64; d];
        for k in (0..d).rev() {
            let m = firsts[k].len();
            origin[k] = firsts[k][rest % m];
            rest /= m;
        }
        match map.get(&origin) {
            Some(w) => present.push((origin, *w)),
            None => {
                // never written: the fill value
                let lo: Vec<u64> = (0..d).map(|k| region[k].0.max(origin[k])).collect();
                let hi: Vec<u64> = (0..d).map(|k| region[k].1.min(origin[k] + chunks[k])).collect();
                let at = dst + (0..d).map(|k| (lo[k] - region[k].0) as i64 * strides[k]).sum::<i64>();
                out.fills.push(Fill { dst: at, shape: (0..d).map(|k| hi[k] - lo[k]).collect(), strides: strides.to_vec(),
                                      value: fill.clone() });
            }
        }
    }
    if present.is_empty() {
        return Ok(());
    }
    // each part (a, b) in its chunk, and where it goes
    let mut parts: Vec<Part> = present.iter().map(|(o, w)| {
        let lo: Vec<u64> = (0..d).map(|k| region[k].0.max(o[k])).collect();
        let hi: Vec<u64> = (0..d).map(|k| region[k].1.min(o[k] + chunks[k])).collect();
        let at = dst + (0..d).map(|k| (lo[k] - region[k].0) as i64 * strides[k]).sum::<i64>();
        ((0..d).map(|k| lo[k] - o[k]).collect(), (0..d).map(|k| hi[k] - o[k]).collect(), at, *w)
    }).collect();
    let mut st = strides.to_vec();
    let mut extent: Vec<u64> = region.iter().map(|(a, b)| b - a).collect();
    // a 1-D dataset: one row of chunks
    if chunks.len() == 1 {
        chunks.insert(0, 1);
        st.insert(0, 0);
        extent.insert(0, 1);
        for p in parts.iter_mut() {
            p.0.insert(0, 0);
            p.1.insert(0, 1);
        }
    }
    // trailing axes read whole, one chunk across, fold into the axis before them
    while chunks.len() > 2 {
        let c = *chunks.last().unwrap();
        let k = chunks.len();
        if *extent.last().unwrap() != c || st[k - 2] != st[k - 1] * c as i64
            || !parts.iter().all(|p| p.0[k - 1] == 0 && p.1[k - 1] == c) {
            break;
        }
        for p in parts.iter_mut() {
            p.0[k - 2] *= c;
            p.1[k - 2] *= c;
            p.0.pop();
            p.1.pop();
        }
        chunks[k - 2] *= c;
        chunks.pop();
        st[k - 2] = st[k - 1];
        st.pop();
        extent[k - 2] *= c;
        extent.pop();
    }
    // a short last axis read in part: the pixels' samples
    let mut samples = 1usize;
    let mut sample_stride = item as i64;
    let mut s_ranges: Vec<(u64, u64)> = vec![(0, 1); parts.len()];
    if chunks.len() >= 3 && *chunks.last().unwrap() <= SAMPLE_AXIS_MAX {
        samples = *chunks.last().unwrap() as usize;
        sample_stride = *st.last().unwrap();
        for (k, p) in parts.iter_mut().enumerate() {
            s_ranges[k] = (p.0.pop().unwrap(), p.1.pop().unwrap());
        }
        chunks.pop();
        st.pop();
    }
    let d = chunks.len();
    let lead = d - 2;
    let seg_rows: u64 = chunks[..d - 1].iter().product();
    let chunk_strides: Vec<u64> = (0..lead).map(|k| chunks[k + 1..d - 2].iter().product()).collect();
    for (k, (a, b, at, (offset, size, mask))) in parts.iter().enumerate() {
        let codec = if filters.is_empty() {
            out.codec(Codec { kind: "raw", itemsize: item, samples, big_endian: big, filters: Vec::new(), mask: 0 })
        } else {
            out.codec(Codec { kind: "hdf5", itemsize: item, samples, big_endian: big, filters: filters.clone(), mask: *mask })
        };
        let raw = filters.is_empty();
        let counts: Vec<u64> = (0..lead).map(|j| b[j] - a[j]).collect();
        let per: u64 = counts.iter().product();
        for v in 0..per {
            let mut rest = v;
            let mut jj = vec![0u64; lead];
            for j in (0..lead).rev() {
                jj[j] = rest % counts[j];
                rest /= counts[j];
            }
            let flat: u64 = (0..lead).map(|j| (a[j] + jj[j]) * chunk_strides[j]).sum();
            let r0 = flat * chunks[d - 2] + a[d - 2];
            let r1 = r0 + (b[d - 2] - a[d - 2]);
            let to = at + (0..lead).map(|j| jj[j] as i64 * st[j]).sum::<i64>();
            out.rows.push([n.file as i64, *offset as i64, if raw { 0 } else { *size as i64 }, codec, -1,
                           seg_rows as i64, chunks[d - 1] as i64, r0 as i64, r1 as i64, a[d - 1] as i64, b[d - 1] as i64,
                           s_ranges[k].0 as i64, s_ranges[k].1 as i64, to, st[d - 2], st[d - 1],
                           if samples > 1 { sample_stride } else { item as i64 }]);
        }
    }
    Ok(())
}
