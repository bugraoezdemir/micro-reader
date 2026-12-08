//! Formats whose model reads a block of an image in the image's own axis order into a
//! buffer (MRC, DeltaVision, NIfTI and the other single-file formats): one file type
//! for all of them. Each image has its stored axes (letters of "tczyxs", any order,
//! "s" the samples of a pixel) and a block read over them; the Rust API lists it over
//! t, c, z, y, x with the samples folded into c, and places each block it reads.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::engine::Engine;
use crate::{fold_read_samples, DType, Error, ErrorKind, FormatFile, ImageInfo, LevelInfo, Metadata, ReadContext, Result};

/// A block read: (start, stop) per stored axis, into a C-ordered buffer of exactly its
/// bytes in native byte order.
pub(crate) type BlockRead = Box<dyn Fn(&[(u64, u64)], &mut [u8]) -> Result<()> + Send + Sync>;
/// Metadata worked out when first asked for (a log file read, ...).
pub(crate) type LazyMetadata = Box<dyn Fn() -> Result<Metadata> + Send + Sync>;

/// One resolution level: its stored shape and its block read.
pub(crate) struct NativeLevel {
    pub shape: Vec<u64>,
    pub tile: (usize, usize),
    pub read: BlockRead,
}

pub(crate) struct NativeImage {
    pub name: String,
    pub index: Vec<(&'static str, i64)>,
    /// stored axes, slowest first
    pub axes: String,
    pub dtype: DType,
    pub levels: Vec<NativeLevel>,
    pub metadata: LazyMetadata,
    /// the format's own name for the image (naming rule 2)
    pub own_name: Option<String>,
    pub label: Option<String>,
    pub attachment: bool,
    /// what the format says of the image beyond the common model (a raster's palette)
    pub facts: crate::ImageFacts,
    /// the full resolution's read unit over `axes` (Python `read_unit`; None: none)
    pub unit: Option<Vec<usize>>,
    /// its block reads write every byte of the block (or fail), so a block read straight
    /// into the output needs no zeroing first (see [`place`])
    pub fills: bool,
}

impl NativeImage {
    /// An image of one level read whole-tile by `read`.
    pub fn one(name: impl Into<String>, axes: impl Into<String>, shape: Vec<u64>, dtype: DType, read: BlockRead,
               metadata: LazyMetadata) -> Self {
        let axes = axes.into();
        let at = |a: char| axes.find(a).map_or(1, |i| shape[i] as usize);
        let tile = (at('y'), at('x'));
        NativeImage { name: name.into(), index: vec![("series", 0)], axes, dtype,
                      levels: vec![NativeLevel { shape, tile, read }], metadata, own_name: None, label: None,
                      attachment: false, facts: Default::default(), unit: None, fills: false }
    }

    fn samples(&self) -> usize {
        self.axes.find('s').map_or(1, |i| self.levels[0].shape[i] as usize)
    }

    /// Level `l`'s shape over t, c, z, y, x, samples folded into c.
    fn canonical(&self, l: usize) -> Vec<usize> {
        let shape = &self.levels[l].shape;
        let at = |a: char| self.axes.find(a).map_or(1, |i| shape[i] as usize);
        vec![at('t'), at('c') * self.samples(), at('z'), at('y'), at('x')]
    }
}

pub struct NativeFile {
    format: &'static str,
    images: Vec<NativeImage>,
    warnings: Vec<crate::Warning>,
    /// the stored order is the images' own axes (MRC, DeltaVision, ICS, OBF, rasters);
    /// otherwise they have none (t, c, z, y, x)
    own_order: bool,
    /// any rectangle is read exactly (uncompressed pixels: `Image.exact_reads`)
    exact: bool,
    /// metadata already worked out
    metadata: Mutex<Vec<Option<Metadata>>>,
    /// the files the images are read from (`FormatFile::member_files`)
    members: Vec<PathBuf>,
    /// the files that belong to it without being read (`FormatFile::side_files`)
    sides: Vec<PathBuf>,
}

impl NativeFile {
    pub(crate) fn new(format: &'static str, images: Vec<NativeImage>, warnings: Vec<crate::Warning>) -> Result<Self> {
        for im in &images {
            if let Some(a) = im.axes.chars().find(|a| !"tczyxs".contains(*a)) {
                return Err(Error::new(ErrorKind::Unsupported, format!(
                    "{}: axis {a:?} ({}): not one the Rust API lists yet", im.name, im.axes)));
            }
        }
        let n = images.len();
        Ok(Self { format, images, warnings, own_order: false, exact: false, metadata: Mutex::new((0..n).map(|_| None).collect()),
                  members: Vec::new(), sides: Vec::new() })
    }

    /// The images' stored order is their own axes (`ImageInfo::native_axes`).
    pub(crate) fn in_own_order(mut self) -> Self {
        self.own_order = true;
        self
    }

    /// Any rectangle is read exactly (`Image.exact_reads`).
    pub(crate) fn exact(mut self, yes: bool) -> Self {
        self.exact = yes;
        self
    }

    /// The files its images are read from and those that belong to it without being
    /// read (a NIfTI header's data file, an ICS file's pixel and side files).
    pub(crate) fn with_files(mut self, members: Vec<PathBuf>, sides: Vec<PathBuf>) -> Self {
        self.members = members;
        self.sides = sides;
        self
    }
}

/// The text of a path for messages and names.
pub(crate) fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

/// Read `block` (per stored axis) with `read` and place it into `out`, whose byte
/// `strides` along the stored axes are given.
///
/// Axes of length 1 are left out (they move nothing), and the trailing axes the output
/// keeps contiguous make one run. When that covers every axis the block is read straight
/// into `out`, zeroed first unless the image `fills` its blocks (`out` may come from
/// `numpy.empty`, and a read may leave bytes it has no data for, which read as 0 as
/// before: the memset costs about a third of a raw read); otherwise it is read into a buffer and
/// copied by runs, or, when the last stored axis is not contiguous in the output (samples
/// or components stored last), item by item with the output offset carried along.
/// (2026-12-07: the earlier copy recomputed every offset and copied one item at a time,
/// which made AmiraMesh, PTU and DCIMG reads 2-70 times slower than the Python route.)
fn place(read: &BlockRead, fills: bool, block: &[(u64, u64)], strides: &[i64], item: usize, out: &mut [u8])
         -> Result<()> {
    let total: usize = block.iter().map(|(a, b)| (b - a) as usize).product();
    if total == 0 {
        return Ok(());
    }
    let mut axes: Vec<(usize, usize)> = block.iter().zip(strides)
        .map(|((a, b), s)| ((b - a) as usize, *s as usize))
        .filter(|(n, _)| *n > 1)
        .collect();
    let mut run = 1usize;                       // items per run: the trailing axes contiguous in `out`
    while let Some(&(n, s)) = axes.last() {
        if s != run * item {
            break;
        }
        run *= n;
        axes.pop();
    }
    if axes.is_empty() {
        let dst = &mut out[..total * item];
        if !fills {
            dst.fill(0);
        }
        return read(block, dst);
    }
    let mut buf = vec![0u8; total * item];
    read(block, &mut buf)?;
    if run > 1 {
        let n = run * item;
        let mut src = 0;
        for_each_offset(&axes, |d| {
            out[d..d + n].copy_from_slice(&buf[src..src + n]);
            src += n;
        });
        return Ok(());
    }
    let (inner, step) = axes.pop().expect("an axis left");
    // samples (or components) stored last before an axis the output keeps contiguous (x):
    // a row at a time, each sample's values picked from the row into the output's row of
    // that sample (an RGB plane into three channel planes: 2026-12-07, 1.35x the Python
    // route's time item by item)
    if let Some(&(nx, _)) = axes.last().filter(|(_, s)| *s == item) {
        axes.pop();
        let row = nx * inner * item;
        let mut src = 0;
        for_each_offset(&axes, |d| {
            let from = &buf[src..src + row];
            for k in 0..inner {
                let (dst, from) = (&mut out[d + k * step..d + k * step + nx * item], &from[k * item..]);
                match item {
                    1 => pick::<1>(dst, from, inner),
                    2 => pick::<2>(dst, from, inner * 2),
                    4 => pick::<4>(dst, from, inner * 4),
                    8 => pick::<8>(dst, from, inner * 8),
                    _ => for (o, v) in dst.chunks_exact_mut(item).zip(from.chunks(inner * item)) {
                        o.copy_from_slice(&v[..item]);
                    },
                }
            }
            src += row;
        });
        return Ok(());
    }
    match item {
        1 => scatter::<1>(&buf, out, &axes, inner, step),
        2 => scatter::<2>(&buf, out, &axes, inner, step),
        4 => scatter::<4>(&buf, out, &axes, inner, step),
        8 => scatter::<8>(&buf, out, &axes, inner, step),
        _ => {
            let mut src = 0;
            for_each_offset(&axes, |d| {
                for k in 0..inner {
                    let o = d + k * step;
                    out[o..o + item].copy_from_slice(&buf[src..src + item]);
                    src += item;
                }
            });
        }
    }
    Ok(())
}

/// The block of `src` over `axes` ((length, byte stride in `src`), slowest first),
/// written in C order into `out`: [`place`]'s counterpart on the source side. Axes of
/// length 1 are left out, trailing axes contiguous in `src` copied as runs, and values
/// that are not (one component of several, stored fastest) picked one by one along the
/// innermost axis, the source offset carried along.
pub(crate) fn gather(src: &[u8], axes: &[(usize, usize)], item: usize, out: &mut [u8]) {
    let mut axes: Vec<(usize, usize)> = axes.iter().copied().filter(|(n, _)| *n > 1).collect();
    let mut run = 1usize;
    while let Some(&(n, s)) = axes.last() {
        if s != run * item {
            break;
        }
        run *= n;
        axes.pop();
    }
    let mut at = 0;
    if run > 1 || axes.is_empty() {
        let len = run * item;
        for_each_offset(&axes, |s| {
            out[at..at + len].copy_from_slice(&src[s..s + len]);
            at += len;
        });
        return;
    }
    let (inner, step) = axes.pop().expect("an axis left");
    let len = inner * item;
    for_each_offset(&axes, |s| {
        let (dst, from) = (&mut out[at..at + len], &src[s..]);
        match item {
            1 => pick::<1>(dst, from, step),
            2 => pick::<2>(dst, from, step),
            4 => pick::<4>(dst, from, step),
            8 => pick::<8>(dst, from, step),
            _ => for (k, o) in dst.chunks_exact_mut(item).enumerate() {
                o.copy_from_slice(&from[k * step..k * step + item]);
            },
        }
        at += len;
    });
}

/// `N` bytes of every pixel of `px` bytes in `src` (from its start), one after another
/// into `dst`: one sample of interleaved pixels.
pub(crate) fn pick<const N: usize>(dst: &mut [u8], src: &[u8], px: usize) {
    for (k, o) in dst.as_chunks_mut::<N>().0.iter_mut().enumerate() {
        let at = k * px;
        o.copy_from_slice(&src[at..at + N]);
    }
}

/// Calls `f` with the output offset of every index over `axes` ((length, byte stride),
/// slowest first) in C order, the offset carried along rather than recomputed. With no
/// axes, `f` is called once, at 0.
fn for_each_offset(axes: &[(usize, usize)], mut f: impl FnMut(usize)) {
    let mut idx = vec![0usize; axes.len()];
    let mut at = 0usize;
    loop {
        f(at);
        let mut k = axes.len();
        loop {
            if k == 0 {
                return;
            }
            k -= 1;
            idx[k] += 1;
            at += axes[k].1;
            if idx[k] < axes[k].0 {
                break;
            }
            at -= axes[k].0 * axes[k].1;
            idx[k] = 0;
        }
    }
}

/// [`place`]'s item-by-item copy for items of `N` bytes: `buf` is taken in order, and
/// each item lands `step` bytes after the one before along the innermost axis.
fn scatter<const N: usize>(buf: &[u8], out: &mut [u8], outer: &[(usize, usize)], inner: usize, step: usize) {
    let mut items = buf.as_chunks::<N>().0.iter();
    for_each_offset(outer, |d| {
        for (k, item) in items.by_ref().take(inner).enumerate() {
            let o = d + k * step;
            out[o..o + N].copy_from_slice(item);
        }
    });
}

impl FormatFile for NativeFile {
    fn exact_reads(&self, _image: usize, _level: usize) -> bool {
        self.exact
    }

    /// Every byte of a read is written: blocks read straight into the output are zeroed
    /// first unless their image fills them, and the others are copied in whole ([`place`]).
    fn fills_reads(&self) -> bool {
        true
    }

    fn member_files(&self) -> Vec<PathBuf> {
        self.members.clone()
    }

    fn side_files(&self) -> Vec<PathBuf> {
        self.sides.clone()
    }

    fn format(&self) -> &str {
        self.format
    }

    fn image_facts(&self, image: usize, _level: usize) -> crate::ImageFacts {
        self.images[image].facts.clone()
    }

    /// The image's own unit (level 0), over its stored axes, or by letter over t, c,
    /// z, y, x (and s) for a format without an order of its own.
    fn read_unit(&self, image: usize, level: usize) -> Option<Vec<usize>> {
        let im = &self.images[image];
        let unit = im.unit.as_ref().filter(|_| level == 0)?;
        if self.own_order {
            return Some(unit.clone());
        }
        let names = if im.samples() > 1 { "tczyxs" } else { "tczyx" };
        Some(names.chars().map(|a| im.axes.find(a).map_or(1, |i| unit[i])).collect())
    }

    fn images(&self) -> Vec<ImageInfo> {
        self.images.iter().map(|im| ImageInfo {
            name: im.name.clone(),
            index: im.index.clone(),
            axes: "tczyx".into(),
            native_axes: if self.own_order { im.axes.clone() } else { String::new() },
            samples: im.samples(),
            dtype: im.dtype,
            levels: (0..im.levels.len()).map(|l| LevelInfo { shape: im.canonical(l), tile: im.levels[l].tile }).collect(),
            own_name: im.own_name.clone(),
            main_scan: false,
            role: None,
            label: im.label.clone(),
            attachment: im.attachment,
            unreadable: None,
        }).collect()
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        self.warnings.clone()
    }

    fn metadata(&self, image: usize) -> Result<Metadata> {
        if let Some(md) = &self.metadata.lock().unwrap()[image] {
            return Ok(md.clone());
        }
        let md = (self.images[image].metadata)()?;
        // its warnings are said once: the cached copy carries none
        self.metadata.lock().unwrap()[image] = Some(Metadata { warnings: Vec::new(), ..md.clone() });
        Ok(md)
    }

    fn read(&self, _cx: &ReadContext<'_>, image: usize, level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        let im = &self.images[image];
        let samples = im.samples();
        let item = im.dtype.itemsize();
        // a region within one stored channel reads only its samples (one channel of an RGB
        // raster: 2026-12-07, a 256 x 256 window read all three and kept one, 3x the
        // Python route's time); `stored` then has a sixth range, the samples
        fold_read_samples(region, samples, item, out, |stored, st, buf| {
            let mut block = Vec::with_capacity(im.axes.len());
            let mut strides = Vec::with_capacity(im.axes.len());
            for a in im.axes.chars() {
                let (range, stride) = match a {
                    't' => (stored[0], st[0]),
                    'c' => (stored[1], st[1]),
                    'z' => (stored[2], st[2]),
                    'y' => (stored[3], st[3]),
                    'x' => (stored[4], st[4]),
                    _ => (stored.get(5).copied().unwrap_or((0, samples)), st[5]),
                };
                block.push((range.0 as u64, range.1 as u64));
                strides.push(stride);
            }
            place(&im.levels[level].read, im.fills, &block, &strides, item, buf)
        })
    }

    fn close(&self, _engine: &Engine) {}
}

#[cfg(test)]
mod place_tests {
    use super::{place, BlockRead};

    /// A stored array whose items count up from 1 (each item `item` bytes, little-endian),
    /// placed into an output with `strides`, against a plain index-by-index reference.
    fn check(shape: &[u64], block: &[(u64, u64)], strides: &[i64], item: usize, out_len: usize) {
        let stored = shape.to_vec();
        let read: BlockRead = Box::new(move |b: &[(u64, u64)], buf: &mut [u8]| {
            let counts: Vec<u64> = b.iter().map(|(a, e)| e - a).collect();
            let total: u64 = counts.iter().product();
            for i in 0..total {
                let (mut rest, mut flat) = (i, 0u64);
                for d in (0..b.len()).rev() {
                    let (k, r) = (rest % counts[d], rest / counts[d]);
                    rest = r;
                    let below: u64 = stored[d + 1..].iter().product();
                    flat += (b[d].0 + k) * below;
                }
                let v = (flat + 1).to_le_bytes();
                buf[i as usize * item..(i as usize + 1) * item].copy_from_slice(&v[..item]);
            }
            Ok(())
        });
        let mut want = vec![0xEEu8; out_len];
        let counts: Vec<usize> = block.iter().map(|(a, b)| (b - a) as usize).collect();
        let total: usize = counts.iter().product();
        let mut all = vec![0u8; total * item];
        read(block, &mut all).unwrap();
        for i in 0..total {
            let (mut rest, mut dst) = (i, 0i64);
            for d in (0..counts.len()).rev() {
                dst += (rest % counts[d]) as i64 * strides[d];
                rest /= counts[d];
            }
            want[dst as usize..dst as usize + item].copy_from_slice(&all[i * item..(i + 1) * item]);
        }
        let mut got = vec![0xEEu8; out_len];
        place(&read, false, block, strides, item, &mut got).unwrap();
        assert_eq!(got, want, "shape {shape:?} block {block:?} strides {strides:?} item {item}");
    }

    #[test]
    fn contiguous_reads_straight_into_the_output() {
        // zyx, all of it, and a y/x window of it in an output of its own size
        check(&[4, 5, 6], &[(0, 4), (0, 5), (0, 6)], &[60, 12, 2], 2, 240);
        check(&[4, 5, 6], &[(1, 3), (2, 4), (1, 5)], &[16, 8, 2], 2, 32);
        // length-1 axes in between do not break the run
        check(&[3, 1, 5, 6], &[(1, 2), (0, 1), (0, 5), (0, 6)], &[999, 999, 24, 4], 4, 120);
    }

    #[test]
    fn runs_where_an_outer_axis_has_a_gap() {
        // t in a wider output (channels between), y/x contiguous
        check(&[3, 4, 5], &[(0, 3), (0, 4), (0, 5)], &[60, 5, 1], 1, 180);
    }

    #[test]
    fn gather_matches_a_plain_copy() {
        use super::gather;
        // a stored array of 4 x 5 x 7 (z, x, components) of items 1..; blocks cut out of it
        for item in [1usize, 2, 4, 8, 3] {
            let shape = [4usize, 5, 7];
            let total: usize = shape.iter().product();
            let src: Vec<u8> = (0..total).flat_map(|v| ((v + 1) as u64).to_le_bytes()[..item].to_vec()).collect();
            let strides = [shape[1] * shape[2] * item, shape[2] * item, item];
            for block in [[(0, 4), (0, 5), (0, 7)], [(1, 3), (0, 5), (2, 3)], [(0, 4), (1, 4), (3, 7)], [(2, 3), (4, 5), (0, 1)]] {
                let mut want = Vec::new();
                for z in block[0].0..block[0].1 {
                    for x in block[1].0..block[1].1 {
                        for c in block[2].0..block[2].1 {
                            let at = z * strides[0] + x * strides[1] + c * strides[2];
                            want.extend_from_slice(&src[at..at + item]);
                        }
                    }
                }
                let base: usize = block.iter().zip(&strides).map(|(r, s)| r.0 * s).sum();
                let axes: Vec<(usize, usize)> = block.iter().zip(&strides).map(|(r, s)| (r.1 - r.0, *s)).collect();
                let mut got = vec![0u8; want.len()];
                gather(&src[base..], &axes, item, &mut got);
                assert_eq!(got, want, "block {block:?} item {item}");
            }
        }
    }

    #[test]
    fn components_stored_last_are_scattered() {
        for item in [1usize, 2, 4, 8, 3] {
            // zyxc stored, czyx output (AmiraMesh)
            let (z, y, x, c) = (3usize, 4, 5, 2);
            let slab = z * y * x * item;
            check(&[z as u64, y as u64, x as u64, c as u64], &[(0, z as u64), (0, y as u64), (0, x as u64), (0, c as u64)],
                  &[(y * x * item) as i64, (x * item) as i64, item as i64, slab as i64], item, c * slab);
            // one component of three asked for
            check(&[2, 3, 4, 3], &[(0, 2), (0, 3), (0, 4), (1, 2)], &[(12 * item) as i64, (4 * item) as i64,
                  item as i64, 999], item, 24 * item);
        }
    }
}
