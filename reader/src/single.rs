//! The single-file formats through the Rust API, each over its Rust model in
//! `micro_reader_formats` as micro-reader's Python backend wraps it (the backend named
//! at each function), as `native::NativeFile`s: an image's stored axes and a block read.

use micro_reader_formats::text::repr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use micro_reader_formats::units::quantity_of;

use crate::native::{file_name, pick, NativeFile, NativeImage};
use crate::{Channel, DType, Error, ErrorKind, Metadata, Quantity, Result};

/// The Rust API's type of a numpy dtype code ("<u2", "uint16", ...), byte order aside.
pub(crate) fn dtype(code: &str) -> Result<DType> {
    crate::dtype_of(code.trim_start_matches(['<', '>', '|', '='])).ok_or_else(|| Error::new(ErrorKind::Unsupported,
        format!("pixel type {code}: not one of the Rust API's types yet")))
}

/// Axis-keyed quantities with string keys as the metadata's.
fn sizes(items: &[(&str, Quantity)]) -> Vec<(char, Quantity)> {
    crate::plates::by_axis(items)
}

/// `n` unnamed channels (`Metadata.unknown`).
fn unknown(n: usize) -> Vec<Channel> {
    vec![Channel::default(); n.max(1)]
}

/// A format's own gap between rows read as one, capped by the process's read gap
/// (`settings::read_gap`).
fn gap(own: u64) -> u64 {
    own.min(crate::settings::read_gap() as u64)
}

/// MRC (`_mrc_rust.open_mrc`): one image in the stored axis order, pixel sizes in Å.
pub(crate) fn mrc(path: &Path, given: Option<(&[u8], u64)>) -> Result<NativeFile> {
    let m = Arc::new(micro_reader_formats::mrc::open_with(path, given)?);
    let warnings = m.skewed.iter().map(|t| crate::Warning::new(crate::Category::SkewedGrid, t.clone())).collect();
    let md = Metadata { pixel_sizes: sizes(&m.sizes), channels: unknown(1), ..Default::default() };
    let r = m.clone();
    let mut image = NativeImage::one(file_name(path), m.axes.clone(), m.shape.to_vec(), dtype(m.dtype.code)?,
        Box::new(move |b, out| r.sections.read_with([b[0], b[1], b[2]], out, micro_reader_formats::mrc::CHUNK_BYTES,
                                                    gap(micro_reader_formats::mrc::SEPARATE_READ_BYTES))
            .map(crate::count_decoded)),
        Box::new(move || Ok(md.clone())));
    image.fills = true;                 // the crate's read writes every byte (the Python route's binding reads into numpy.empty)
    NativeFile::new("mrc", vec![image], warnings).map(|f| f.in_own_order().exact(true))
}

/// DeltaVision (`_mrc_rust.open_dv`): the sections in the file's order, then y, x; the
/// metadata (with the softWoRx logs) worked out when first asked for.
pub(crate) fn dv(path: &Path, given: Option<(&[u8], u64)>) -> Result<NativeFile> {
    let d = Arc::new(micro_reader_formats::dv::open_with(path, given)?);
    let lead = d.lead();
    let shape = vec![lead[0], lead[1], lead[2], d.head.ny as u64, d.head.nx as u64];
    let (r, m) = (d.clone(), d.clone());
    let mut image = NativeImage::one(file_name(path), format!("{}yx", d.order), shape, dtype(d.dtype.code)?,
        Box::new(move |b, out| r.read_with([b[0], b[1], b[2], b[3], b[4]], out, micro_reader_formats::mrc::CHUNK_BYTES,
                                            gap(micro_reader_formats::mrc::SEPARATE_READ_BYTES))
            .map(crate::count_decoded)),
        Box::new(move || {
            let md = m.metadata();
            Ok(Metadata {
                pixel_sizes: sizes(&md.sizes),
                channels: md.channels.iter().map(|(name, em, ex)| Channel {
                    name: name.clone(), emission: *em, excitation: *ex, ..Default::default()
                }).collect(),
                // the softWoRx log that cannot be used (Python warns it on first metadata)
                warnings: md.warnings.iter().map(|t| crate::Warning::new(crate::Category::Composite, t.clone())).collect(),
                ..Default::default()
            })
        }));
    image.fills = true;                 // the crate's read writes every byte (the Python route's binding reads into numpy.empty)
    NativeFile::new("dv", vec![image], Vec::new()).map(|f| f.in_own_order().exact(true))
}

/// NIfTI-1 / -2 and Analyze (`nifti._NiftiImage`): x, y, z, t from `dim`, components as
/// c, RGB voxels as samples; `pixdim` in the header's units.
pub(crate) fn nifti(path: &Path) -> Result<NativeFile> {
    let n = Arc::new(micro_reader_formats::nifti::open(path)?);
    let [nx, ny, nz, nt, nc] = n.sizes;
    let s = n.samples as u64;
    let (axes, shape) = if s == 1 { ("tczyx", vec![nt, nc, nz, ny, nx]) } else { ("tczyxs", vec![nt, nc, nz, ny, nx, s]) };
    let format = match n.version { 0 => "analyze", 1 => "nifti1", _ => "nifti2" };
    let item = n.itemsize;
    let r = n.clone();
    let read = Box::new(move |b: &[(u64, u64)], out: &mut [u8]| -> Result<()> {
        let (zs, ys, xs) = (b[2], b[3], b[4]);
        let ss = if s > 1 { b[5] } else { (0, 1) };          // the samples asked for (RGB voxels)
        let px = item * s as usize;
        let plane = (ny * nx) as usize * px;
        let planes = (zs.1 - zs.0) as usize;
        let mut buf = vec![0u8; planes * plane];
        let mut at = 0;
        for t in b[0].0..b[0].1 {
            for c in b[1].0..b[1].1 {
                r.read(zs.0, zs.1, t, c, &mut buf)?;
                crate::count_decoded((buf.len() / item) as u64);
                at = crop_planes_samples(&buf, planes, (ny, nx), s as usize, item, (ys, xs), ss, out, at);
            }
        }
        Ok(())
    });
    let m = n.clone();
    let mut image = NativeImage::one(file_name(path), axes, shape, dtype(n.dtype)?, read, Box::new(move || {
        let mut sz = Vec::new();
        if let Some(unit) = m.space_unit {
            for (axis, v) in ['x', 'y', 'z'].into_iter().zip(&m.pixdim[..3]) {
                if let Some(q) = quantity_of(v.abs(), Some(unit), true, None) {
                    if axis != 'z' || nz > 1 {
                        sz.push((axis, q));
                    }
                }
            }
        }
        if let (true, Some(unit)) = (nt > 1, m.time_unit) {
            if let Some(q) = quantity_of(m.pixdim[3], Some(unit), true, None) {
                sz.push(('t', q));
            }
        }
        Ok(Metadata { pixel_sizes: sz, channels: unknown(nc as usize), ..Default::default() })
    }));
    image.fills = true;                                             // every row of the block copied
    // its data file (`_NiftiImage._member_paths`: a .hdr's .img)
    let members = vec![path.to_path_buf(), n.data_path.clone()];
    NativeFile::new(format, vec![image], Vec::new()).map(|f| f.with_files(members, Vec::new()))
}

/// The stem of a path's file name (Python's `splitext(basename)[0]`).
fn stem(path: &Path) -> String {
    path.file_stem().map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

/// ICS / IDS (`_ics_rust.open_file`): the dimensions in the file's order, fastest last,
/// rows bottom-up for `cartesian` coordinates (the model turns them).
pub(crate) fn ics(path: &Path) -> Result<NativeFile> {
    let m = Arc::new(micro_reader_formats::ics::open(path)?);
    let md = Metadata {
        pixel_sizes: m.sizes.clone(),
        channels: m.channels.iter().map(|(ex, em)| Channel { excitation: *ex, emission: *em, ..Default::default() })
            .collect(),
        ..Default::default()
    };
    let r = m.clone();
    // the Python reader's SEPARATE_READ_BYTES
    let mut image = NativeImage::one(stem(path), m.layout.axes.clone(), m.layout.shape.clone(), dtype(&m.layout.dtype)?,
        Box::new(move |b, out| r.read(b, out, gap(64 << 10)).map(crate::count_decoded)),
        Box::new(move || Ok(md.clone())));
    image.fills = true;                 // the crate's read writes every byte (the Python route's binding reads into numpy.empty)
    // its side files (`_IcsFile._side_files`): the pixel file, then the instrument's
    // text files named after it
    let mut sides: Vec<PathBuf> = if m.data != path { vec![m.data.clone()] } else { Vec::new() };
    let folder = path.parent().unwrap_or(Path::new(""));
    for suffix in micro_reader_formats::ics::SIDE_SUFFIXES {
        sides.extend(micro_reader_formats::parts::find(folder, &format!("{}{suffix}", stem(path)), &mut Vec::new()));
    }
    // `_IcsImage.exact_reads`: uncompressed pixels (a gzip stream is inflated in order)
    let exact = m.layout.compression == "uncompressed";
    NativeFile::new("ics", vec![image], Vec::new()).map(|f| f.in_own_order().exact(exact).with_files(Vec::new(), sides))
}

/// NRRD (`nrrd._NrrdFile`): one image, or one per position of the axis the file does not
/// name (index "sequence"); the slabs of the slowest axis read and the block cut out.
pub(crate) fn nrrd(path: &Path) -> Result<NativeFile> {
    let n = Arc::new(micro_reader_formats::nrrd::open(path)?);
    let roles: Vec<&'static str> = n.roles.iter().map(|r| r.letter()).collect();
    let seq: Vec<usize> = roles.iter().enumerate().filter(|(_, r)| **r == "sequence").map(|(k, _)| k).collect();
    if seq.len() > 1 {
        return Err(Error::new(ErrorKind::Unsupported, format!(
            "{}: {} NRRD axes that are neither spatial nor marked (kinds {}); micro-reader reads one such axis, \
             as its 'sequence' index", repr(&path.display().to_string()), seq.len(),
            if n.kinds.is_empty() { "none".to_string() } else {
                format!("[{}]", n.kinds.iter().map(|k| repr(k)).collect::<Vec<_>>().join(", ")) })));
    }
    let dims = roles.len();
    // stored axes slowest first, the sequence axis left out
    let kept: Vec<usize> = (0..dims).rev().filter(|k| roles[*k] != "sequence").collect();
    let axes: String = kept.iter().map(|k| roles[*k]).collect();
    let shape: Vec<u64> = kept.iter().map(|k| n.sizes[*k]).collect();
    let positions: Vec<Option<u64>> = match seq.first() {
        None => vec![None],
        Some(&k) => (0..n.sizes[k]).map(Some).collect(),
    };
    let dt = dtype(n.dtype)?;
    let item = n.itemsize;
    let mut images = Vec::new();
    for (k, q) in positions.into_iter().enumerate() {
        let r = n.clone();
        let (rl, kept) = (roles.clone(), kept.clone());
        let read = Box::new(move |b: &[(u64, u64)], out: &mut [u8]| -> Result<()> {
            let roles = &rl;
            let sizes = &r.sizes;
            let slow = dims - 1;
            // the slabs of the slowest axis
            let (k0, k1) = match q {
                Some(s) if roles[slow] == "sequence" => (s, s + 1),
                _ => b[0],
            };
            // the slabs read: C order of the reversed sizes, the slowest cut to k1 - k0
            let mut rshape: Vec<u64> = (0..dims).rev().map(|d| sizes[d]).collect();
            rshape[0] = k1 - k0;
            let bytes = rshape.iter().product::<u64>() as usize * item;
            crate::count_decoded((bytes / item) as u64);
            let mut rstride = vec![item as u64; dims];
            for d in (0..dims - 1).rev() {
                rstride[d] = rstride[d + 1] * rshape[d + 1];
            }
            // per array axis (slowest first): the range read, or the one position
            let ranges: Vec<(u64, u64)> = (0..dims).map(|i| {
                let d = dims - 1 - i;
                if roles[d] == "sequence" {
                    let s = q.unwrap_or(0);
                    if i == 0 { (0, 1) } else { (s, s + 1) }
                } else if i == 0 {
                    let a = b[0];
                    (a.0 - k0, a.1 - k0)
                } else {
                    b[kept.iter().position(|x| *x == d).unwrap()]
                }
            }).collect();
            // the whole slabs asked for: read straight into `out`
            if ranges.iter().zip(&rshape).all(|(r, n)| *r == (0, *n)) {
                return r.read(k0, k1, &mut out[..bytes]);
            }
            // else the block cut out of them: runs where the slabs keep it contiguous, else
            // value by value (one component of several: 2026-12-07, a value at a time with
            // its offset recomputed made a component's slab 2.4x the Python route's time)
            let mut buf = vec![0u8; bytes];
            r.read(k0, k1, &mut buf)?;
            let base: u64 = ranges.iter().zip(&rstride).map(|(r, s)| r.0 * s).sum();
            let axes: Vec<(usize, usize)> = ranges.iter().zip(&rstride).map(|(r, s)| ((r.1 - r.0) as usize, *s as usize))
                .collect();
            crate::native::gather(&buf[base as usize..], &axes, item, out);
            Ok(())
        });
        let m = n.clone();
        let (roles2, nc) = (roles.clone(), roles.iter().position(|r| *r == "c").map_or(1, |k| n.sizes[k] as usize));
        let metadata = Box::new(move || {
            let mut sz = Vec::new();
            for (role, spacing) in roles2.iter().zip(&m.spacing) {
                if let (true, Some((v, unit))) = (matches!(*role, "x" | "y" | "z" | "t"), spacing) {
                    if unit.is_empty() {
                        continue;
                    }
                    if let Some(q) = quantity_of(*v, Some(unit), true, None) {
                        sz.push((role.chars().next().unwrap(), q));
                    }
                }
            }
            Ok(Metadata { pixel_sizes: sz, channels: unknown(nc), ..Default::default() })
        });
        let mut image = NativeImage::one(format!("image{k}"), axes.clone(), shape.clone(), dt, read, metadata);
        if let Some(s) = q {
            image.index.push(("sequence", s as i64));
        }
        image.fills = true;                                         // every run of the block copied
        images.push(image);
    }
    // its data files (`_NrrdImage._member_paths`)
    let members = std::iter::once(path.to_path_buf()).chain(n.files.iter().map(|f| f.path.clone())).collect();
    NativeFile::new("nrrd", images, Vec::new()).map(|f| f.with_files(members, Vec::new()))
}

/// KLB (`_klb_rust.open_file`): t, c, z, y, x read by blocks (`klb::KlbReader`).
pub(crate) fn klb(path: &Path, given: Option<(&[u8], u64)>) -> Result<NativeFile> {
    let r = Arc::new(crate::klb::KlbReader::open(path, given)?);
    let k = &r.k;
    let md = Metadata { pixel_sizes: sizes(&k.sizes), channels: unknown(k.shape[1] as usize), ..Default::default() };
    let tile = (k.block[3] as usize, k.block[4] as usize);
    let (shape, dt) = (k.shape.to_vec(), dtype(k.dtype)?);
    let rr = r.clone();
    let mut image = NativeImage::one(file_name(path), "tczyx", shape, dt,
        Box::new(move |b, out| rr.read([b[0], b[1], b[2], b[3], b[4]], out)
            .map(crate::count_decoded).map_err(|e| Error::new(ErrorKind::Malformed, e))),
        Box::new(move || Ok(md.clone())));
    image.levels[0].tile = tile;
    image.fills = true;                 // the crate's read writes every byte (the Python route's binding reads into numpy.empty)
    image.unit = Some(k.block.iter().map(|&n| n as usize).collect());   // `RustKlbImage`: a block
    NativeFile::new("klb", vec![image], Vec::new())
}

/// Rows `ys`, columns `xs` (in pixels of `px` bytes) of `planes` whole planes of
/// `ny` x `nx` in `buf`, written one after another into `out` from `at`; the new `at`.
fn crop_planes(buf: &[u8], planes: usize, (ny, nx): (u64, u64), px: usize,
               (ys, xs): ((u64, u64), (u64, u64)), out: &mut [u8], mut at: usize) -> usize {
    let plane = (ny * nx) as usize * px;
    let row = (xs.1 - xs.0) as usize * px;
    for p in 0..planes {
        for y in ys.0..ys.1 {
            let from = p * plane + (y * nx + xs.0) as usize * px;
            out[at..at + row].copy_from_slice(&buf[from..from + row]);
            at += row;
        }
    }
    at
}

/// [`crop_planes`] of pixels of `s` samples of `item` bytes, keeping samples `ss` of each
/// (one channel of an RGB picture: the block's samples range, `NativeFile::read`).
#[allow(clippy::too_many_arguments)] // crop_planes' seven and the samples range
fn crop_planes_samples(buf: &[u8], planes: usize, (ny, nx): (u64, u64), s: usize, item: usize,
                       (ys, xs): ((u64, u64), (u64, u64)), ss: (u64, u64), out: &mut [u8], mut at: usize) -> usize {
    if ss == (0, s as u64) {
        return crop_planes(buf, planes, (ny, nx), s * item, (ys, xs), out, at);
    }
    let px = s * item;
    let (k0, kn) = (ss.0 as usize * item, (ss.1 - ss.0) as usize * item);
    let plane = (ny * nx) as usize * px;
    let w = (xs.1 - xs.0) as usize;
    for p in 0..planes {
        for y in ys.0..ys.1 {
            let from = p * plane + (y * nx + xs.0) as usize * px;
            let (dst, src) = (&mut out[at..at + w * kn], &buf[from + k0..from + w * px]);
            match kn {                          // a fixed-size copy per pixel, not a memcpy call
                1 => pick::<1>(dst, src, px),
                2 => pick::<2>(dst, src, px),
                3 => pick::<3>(dst, src, px),
                4 => pick::<4>(dst, src, px),
                8 => pick::<8>(dst, src, px),
                _ => for (o, pixel) in dst.chunks_exact_mut(kn).zip(src.chunks(px)) {
                    o.copy_from_slice(&pixel[..kn]);
                },
            }
            at += w * kn;
        }
    }
    at
}

/// A file's (axis, (value, unit)) pixel sizes made again as Python's `quantity(value, unit)`.
fn requantified<'a>(items: impl IntoIterator<Item = (char, &'a Quantity)>) -> Vec<(char, Quantity)> {
    items.into_iter().filter_map(|(a, q)| quantity_of(q.value, Some(q.unit), true, None).map(|q| (a, q))).collect()
}

/// ECAT 7 (`ecat._EcatFile`): one image, t (frames), z, y, x; read per frame.
pub(crate) fn ecat(path: &Path) -> Result<NativeFile> {
    let e = Arc::new(micro_reader_formats::ecat::open(path)?);
    let [nx, ny, nz] = e.dims();
    let nt = e.matrices.len() as u64;
    let px = crate::dtype_of(e.dtype).map_or(1, |d| d.itemsize());
    let r = e.clone();
    let read = Box::new(move |b: &[(u64, u64)], out: &mut [u8]| -> Result<()> {
        let (zs, ys, xs) = (b[1], b[2], b[3]);
        let planes = (zs.1 - zs.0) as usize;
        let bytes = planes * (ny * nx) as usize * px;
        // whole planes: read straight into `out`, a frame at a time (`ecat._EcatImage`)
        if (ys, xs) == ((0, ny), (0, nx)) {
            for (t, frame) in (b[0].0..b[0].1).zip(out.chunks_exact_mut(bytes)) {
                r.read(t as usize, zs.0, zs.1, frame)?;
                crate::count_decoded((bytes / px) as u64);
            }
            return Ok(());
        }
        let mut buf = vec![0u8; bytes];
        let mut at = 0;
        for t in b[0].0..b[0].1 {
            r.read(t as usize, zs.0, zs.1, &mut buf)?;
            crate::count_decoded((buf.len() / px) as u64);
            at = crop_planes(&buf, planes, (ny, nx), px, (ys, xs), out, at);
        }
        Ok(())
    });
    let m = e.clone();
    let mut image = NativeImage::one("image0", "tzyx", vec![nt, nz, ny, nx], dtype(e.dtype)?, read, Box::new(move || {
        let mut all: Vec<(&str, Quantity)> = m.sizes();
        if let Some(q) = m.time_step() {
            all.push(("t", q));
        }
        let kept = all.iter().filter(|(a, _)| !((*a == "z" && nz < 2) || (*a == "t" && nt < 2)))
            .map(|(a, q)| (a.chars().next().unwrap_or('?'), q));
        Ok(Metadata { pixel_sizes: requantified(kept), channels: unknown(1), ..Default::default() })
    }));
    image.fills = true;                                             // every row of the block copied
    NativeFile::new("ecat7", vec![image], Vec::new())
}

/// AmiraMesh (`amira._AmiraFile`): one image per field, z, y, x with its components as
/// channels (stored fastest).
pub(crate) fn amira(path: &Path) -> Result<NativeFile> {
    let a = Arc::new(micro_reader_formats::amira::open(path)?);
    let [nx, ny, nz] = a.dims;
    let sz = requantified(a.sizes().iter().map(|(ax, q)| (ax.chars().next().unwrap_or('?'), q)));
    let mut images = Vec::new();
    for (k, f) in a.fields.iter().enumerate() {
        let c = f.components as u64;
        let px = crate::dtype_of(f.dtype).map_or(1, |d| d.itemsize()) * c as usize;
        let r = a.clone();
        let read = Box::new(move |b: &[(u64, u64)], out: &mut [u8]| -> Result<()> {
            // stored z, y, x, c: whole planes read, the block's y, x and c cut out
            let (zs, ys, xs, cs) = (b[0], b[1], b[2], b[3]);
            let planes = (zs.1 - zs.0) as usize;
            let item = px / c as usize;
            let bytes = planes * (ny * nx) as usize * px;
            crate::count_decoded((bytes / item) as u64);
            // whole planes with every component: read straight into `out`
            if (ys, xs, cs) == ((0, ny), (0, nx), (0, c)) {
                return r.read(k, zs.0, zs.1, &mut out[..bytes]);
            }
            let mut buf = vec![0u8; bytes];
            r.read(k, zs.0, zs.1, &mut buf)?;
            // every component: the x-span of a row is one run
            if cs == (0, c) {
                crop_planes(&buf, planes, (ny, nx), px, (ys, xs), out, 0);
                return Ok(());
            }
            let (c0, cn) = (cs.0 as usize * item, (cs.1 - cs.0) as usize * item);
            let mut at = 0;
            for p in 0..planes {
                for y in ys.0..ys.1 {
                    for x in xs.0..xs.1 {
                        let from = (p * (ny * nx) as usize + (y * nx + x) as usize) * px + c0;
                        out[at..at + cn].copy_from_slice(&buf[from..from + cn]);
                        at += cn;
                    }
                }
            }
            Ok(())
        });
        let md = Metadata { pixel_sizes: sz.clone(), channels: unknown(c as usize), ..Default::default() };
        let mut image = NativeImage::one(f.name.clone(), "zyxc", vec![nz, ny, nx, c], dtype(f.dtype)?, read,
                                         Box::new(move || Ok(md.clone())));
        image.index = vec![("series", k as i64)];
        image.label = Some(f.name.clone());
        image.fills = true;                                         // whole planes read, or every pixel copied
        images.push(image);
    }
    NativeFile::new("amiramesh", images, Vec::new())
}

/// OBF / MSR (`obf._ObfFile`): one image per stack, its axes as the stack names them
/// (unused dimensions left out), read from the stack's bytes.
pub(crate) fn obf(path: &Path) -> Result<NativeFile> {
    let o = Arc::new(micro_reader_formats::obf::open(path)?);
    let mut warnings: Vec<crate::Warning> = o.skipped.iter()
        .map(|why| crate::Warning::new(crate::Category::MissingImages, format!("a stack is left out: {why}"))).collect();
    let mut images = Vec::new();
    for (k, s) in o.stacks.iter().enumerate() {
        let total: u64 = s.sizes.iter().product();
        if s.samples_written < total {
            warnings.push(crate::Warning::new(crate::Category::MissingImages, format!("{}: stack {} holds {} of its {total} samples (an acquisition stopped early?): \
                the others read as 0", repr(&path.display().to_string()), repr(&s.name), s.samples_written)));
        }
        let dims: Vec<(char, u64)> = s.axes.iter().zip(&s.sizes).filter(|(a, _)| **a != '-').map(|(a, n)| (*a, *n)).collect();
        let axes: String = dims.iter().rev().map(|d| d.0).collect();
        let shape: Vec<u64> = dims.iter().rev().map(|d| d.1).collect();
        let dt = dtype(s.dtype)?;
        let item = dt.itemsize();
        let n = shape.len();
        let (ny, nx) = (shape[n - 2], shape[n - 1]);
        let plane = (ny * nx) as usize * item;
        let r = o.clone();
        let sh = shape.clone();
        let read = Box::new(move |b: &[(u64, u64)], out: &mut [u8]| -> Result<()> {
            let (outer, ys, xs) = (&b[..n - 2], b[n - 2], b[n - 1]);
            let whole = ys == (0, ny) && xs == (0, nx);
            if whole && !outer.is_empty() && outer[1..].iter().zip(&sh[1..n - 2]).all(|(s, m)| s.1 - s.0 == *m) {
                let per: u64 = sh[1..n - 2].iter().product();
                return r.read(k, outer[0].0 * per * plane as u64, out);
            }
            // strides of the outer axes, in planes
            let mut strides = vec![1u64; outer.len()];
            for d in (0..outer.len().saturating_sub(1)).rev() {
                strides[d] = strides[d + 1] * sh[d + 1];
            }
            let mut rows = vec![0u8; (ys.1 - ys.0) as usize * nx as usize * item];
            let counts: Vec<u64> = outer.iter().map(|(a, z)| z - a).collect();
            let mut idx = vec![0u64; outer.len()];
            let mut at = 0;
            loop {
                let p: u64 = idx.iter().zip(outer).zip(&strides).map(|((i, s), st)| (s.0 + i) * st).sum();
                r.read(k, p * plane as u64 + ys.0 * nx * item as u64, &mut rows)?;
                at = crop_planes(&rows, 1, (ys.1 - ys.0, nx), item, ((0, ys.1 - ys.0), xs), out, at);
                let mut d = outer.len();
                loop {
                    if d == 0 {
                        return Ok(());
                    }
                    d -= 1;
                    idx[d] += 1;
                    if idx[d] < counts[d] {
                        break;
                    }
                    idx[d] = 0;
                }
            }
        });
        let ps = s.pixel_sizes();
        let (ax2, sh2) = (axes.clone(), shape.clone());
        let metadata = Box::new(move || {
            let size = |a: char| ax2.find(a).map(|i| sh2[i]);
            let kept = ps.iter().filter(|(a, _)| size(*a).is_some_and(|n| n > 1) || "xy".contains(*a))
                .map(|(a, q)| (*a, q));
            Ok(Metadata { pixel_sizes: requantified(kept), channels: unknown(size('c').unwrap_or(1) as usize),
                          ..Default::default() })
        });
        let mut image = NativeImage::one(s.name.clone(), axes, shape, dt, read, metadata);
        image.index = vec![("series", k as i64)];
        // the stack's name (`obf._ObfImage`, naming rule 2)
        image.own_name = Some(s.name.clone()).filter(|n| !n.is_empty());
        images.push(image);
    }
    NativeFile::new("obf", images, warnings).map(NativeFile::in_own_order)
}

/// The bins of one SDT image set cached at a time (the Python reader's GROUP_BYTES).
const SDT_GROUP_BYTES: usize = 256 << 20;

/// Bins of one image set read together: (set, first bin, bins, counts c x bins x y x).
type SdtGroup = (usize, u64, u64, Arc<Vec<u8>>);

/// Becker & Hickl SDT (`sdt._SdtFile`): one image per histogram bin (index "lifetime")
/// of each image set (index "series"), the set's data blocks as channels; the bins of a
/// set read in groups and kept, as the Python reader does.
pub(crate) fn sdt(path: &Path) -> Result<NativeFile> {
    let s = Arc::new(micro_reader_formats::sdt::open(path)?);
    let warnings = s.skipped.iter()
        .map(|why| crate::Warning::new(crate::Category::MissingImages, format!("a data block is left out: {why}"))).collect();
    let key = |b: &micro_reader_formats::sdt::Block| (b.height, b.width, b.bins, b.dtype);
    let groups: Vec<Vec<usize>> = if s.blocks.iter().all(|b| key(b) == key(&s.blocks[0])) {
        vec![(0..s.blocks.len()).collect()]
    } else {
        (0..s.blocks.len()).map(|k| vec![k]).collect()
    };
    let cached: Arc<Mutex<Option<SdtGroup>>> = Arc::new(Mutex::new(None));
    let mut images = Vec::new();
    for (series, group) in groups.iter().enumerate() {
        let b = &s.blocks[group[0]];
        let (h, w, bins, item) = (b.height, b.width, b.bins, b.item);
        let nc = group.len() as u64;
        let bin_time = s.bin_time(group[0]);
        for k in 0..bins {
            let (r, group, cached) = (s.clone(), group.clone(), cached.clone());
            let read = Box::new(move |blk: &[(u64, u64)], out: &mut [u8]| -> Result<()> {
                let mut c = cached.lock().unwrap();
                let hit = matches!(&*c, Some((ss, k0, n, _)) if *ss == series && *k0 <= k && k < k0 + n);
                if !hit {
                    let per_bin = group.len() * (h * w) as usize * item;
                    let n = (bins - k).min((SDT_GROUP_BYTES / per_bin.max(1)) as u64).max(1);
                    let one = n as usize * (h * w) as usize * item;
                    let mut counts = vec![0u8; group.len() * one];
                    for (j, g) in group.iter().enumerate() {
                        r.read_bins(*g, k, k + n, &mut counts[j * one..(j + 1) * one])?;
                    }
                    crate::count_decoded((counts.len() / item) as u64);
                    *c = Some((series, k, n, Arc::new(counts)));
                } else {
                    // the bins kept from an earlier read: nothing read now
                    crate::count_decoded(0);
                }
                let (_, k0, n, counts) = c.as_ref().unwrap();
                let plane = (h * w) as usize * item;
                let mut at = 0;
                for ch in blk[0].0..blk[0].1 {
                    let from = (ch * n + (k - k0)) as usize * plane;
                    at = crop_planes(&counts[from..from + plane], 1, (h, w), item, (blk[1], blk[2]), out, at);
                }
                Ok(())
            });
            let metadata = Box::new(move || {
                let mut md = Metadata { channels: unknown(nc as usize), ..Default::default() };
                if bin_time > 0.0 {
                    md.index_values.push(("lifetime", Quantity { value: k as f64 * bin_time * 1e9, unit: "nanosecond" }));
                }
                Ok(md)
            });
            let mut image = NativeImage::one(format!("image{}", series as u64 * bins + k), "cyx", vec![nc, h, w],
                                             dtype(b.dtype)?, read, metadata);
            image.index = vec![("series", series as i64), ("lifetime", k as i64)];
            image.unit = Some(vec![nc as usize, h as usize, w as usize]);     // `_SdtImage`: all of it
            images.push(image);
        }
    }
    NativeFile::new("sdt", images, warnings)
}

/// Hamamatsu DCIMG (`dcimg._DcimgFile`): one image per frame (index "sequence"), read by rows.
pub(crate) fn dcimg(path: &Path) -> Result<NativeFile> {
    let d = Arc::new(micro_reader_formats::dcimg::open(path)?);
    let dt = if d.item == 1 { DType::U8 } else { DType::U16 };
    let (ny, nx, item) = (d.height, d.width, d.item);
    let mut images = Vec::new();
    for t in 0..d.frames {
        let r = d.clone();
        let read = Box::new(move |b: &[(u64, u64)], out: &mut [u8]| -> Result<()> {
            let (ys, xs) = (b[0], b[1]);
            let bytes = ((ys.1 - ys.0) * nx) as usize * item;
            // whole rows: read straight into `out`
            if xs == (0, nx) {
                return r.read(t, ys.0, ys.1, &mut out[..bytes]);
            }
            let mut rows = vec![0u8; bytes];
            r.read(t, ys.0, ys.1, &mut rows)?;
            crop_planes(&rows, 1, (ys.1 - ys.0, nx), item, ((0, ys.1 - ys.0), xs), out, 0);
            Ok(())
        });
        let mut image = NativeImage::one(format!("image{t}"), "yx", vec![ny, nx], dt, read,
                                         Box::new(|| Ok(Metadata { channels: unknown(1), ..Default::default() })));
        image.index.push(("sequence", t as i64));
        image.fills = true;                                         // whole rows read (or an error)
        images.push(image);
    }
    NativeFile::new("dcimg", images, d.warnings.iter().map(|t| crate::Warning::new(crate::Category::User, t.clone())).collect())
}

/// The delay-time bins of a PTU file counted at a time (the Python reader's GROUP_BYTES).
const PTU_GROUP_BYTES: usize = 64 << 20;

/// Bins counted together: (first bin, bins, counts t x z x y x x x c x bins).
type PtuGroup = (usize, usize, Arc<Vec<u16>>);

/// PicoQuant PTU (`ptu._PtuFile`): one image per delay-time bin (index "lifetime"), the
/// photons counted into a histogram (t, z, y, x, c, bins) a group of bins at a time.
pub(crate) fn ptu(path: &Path) -> Result<NativeFile> {
    use micro_reader_formats::ptu::Value;
    let p = Arc::new(micro_reader_formats::ptu::open(path)?);
    let [nt, nz, ny, nx, nc, bins] = p.shape;
    // a tag's number: the last value of a tag that is no array (Python's isinstance(v, (int, float)))
    let number = |name: &str| p.tags.iter().rev().find(|t| t.index < 0 && t.name == name).and_then(|t| match t.value {
        Value::Bool(b) => Some(b as i64 as f64),
        Value::Int(i) => Some(i as f64),
        Value::Float(f) | Value::DateTime(f) => Some(f),
        _ => None,
    });
    let mut sizes = Vec::new();
    if let Some(res) = number("ImgHdr_PixResol").filter(|r| *r > 0.0) {
        sizes.push(('x', Quantity { value: res, unit: "micrometer" }));
        sizes.push(('y', Quantity { value: res, unit: "micrometer" }));
    }
    if let (true, Some(res)) = (nz > 1, number("ImgHdr_PixResolZ").filter(|r| *r > 0.0)) {
        sizes.push(('z', Quantity { value: res, unit: "micrometer" }));
    }
    let gres = number("MeasDesc_GlobalResolution").unwrap_or(0.0);
    let frames = p.info.frames;
    if nt > 1 && frames > 0 && gres > 0.0 {
        let frame = (p.info.acquisition_time / frames) as f64 * gres;
        sizes.push(('t', Quantity { value: frame * nz as f64, unit: "second" }));
    }
    let bin_time = number("MeasDesc_Resolution").filter(|b| *b > 0.0);
    let counted: Arc<Mutex<Option<PtuGroup>>> = Arc::new(Mutex::new(None));
    let mut images = Vec::new();
    for k in 0..bins {
        let (r, counted) = (p.clone(), counted.clone());
        let read = Box::new(move |b: &[(u64, u64)], out: &mut [u8]| -> Result<()> {
            let mut c = counted.lock().unwrap();
            if !matches!(&*c, Some((k0, n, _)) if *k0 <= k && k < k0 + n) {
                let per_bin = nt * nz * ny * nx * nc * 2;
                let n = (bins - k).min(PTU_GROUP_BYTES / per_bin.max(1)).max(1);
                let mut counts = vec![0u16; per_bin / 2 * n];
                r.histogram_into(&[(0, nt), (0, nz), (0, ny), (0, nx), (0, nc), (k, k + n)], &mut counts)?;
                *c = Some((k, n, Arc::new(counts)));
            }
            let (k0, n, counts) = c.as_ref().unwrap();
            // the block over t, c, z, y, x, gathered from the counts (t, z, y, x, c, bins: the
            // bin fastest; along x this bin's counts are `nc * n` apart). The image is
            // declared in this order rather than the counts' (2026-12-07): with c last,
            // [`place`] reordered every count once more (PTU reads 1.4x the Python route's).
            // The counts outgrow the caches, so they are walked a row at a time, each
            // channel's row of the output filled from the same row of counts (a pass per
            // channel over a whole plane read the counts nc times over).
            let r = |d: usize| b[d].0 as usize..b[d].1 as usize;
            let (cs, zs, ys, xs) = (r(1), r(2), r(3), r(4));
            let (bw, bh, bz, bc) = (xs.len(), ys.len(), zs.len(), cs.len());
            let step = nc * n;
            for (ti, t) in r(0).enumerate() {
                for (zi, z) in zs.clone().enumerate() {
                    for (yi, y) in ys.clone().enumerate() {
                        let first = (((t * nz + z) * ny + y) * nx + xs.start) * step + (k - k0);
                        for (ci, ch) in cs.clone().enumerate() {
                            let at = ((((ti * bc + ci) * bz + zi) * bh + yi) * bw) * 2;
                            let row = &mut out[at..at + 2 * bw];
                            for (o, i) in row.as_chunks_mut::<2>().0.iter_mut().zip((first + ch * n..).step_by(step)) {
                                o.copy_from_slice(&counts[i].to_ne_bytes());
                            }
                        }
                    }
                }
            }
            Ok(())
        });
        let mut md = Metadata { pixel_sizes: sizes.clone(), channels: unknown(nc), ..Default::default() };
        if let Some(bt) = bin_time {
            md.index_values.push(("lifetime", Quantity { value: k as f64 * bt * 1e9, unit: "nanosecond" }));
        }
        let shape = [nt, nc, nz, ny, nx].iter().map(|n| *n as u64).collect();
        let mut image = NativeImage::one(format!("image{k}"), "tczyx", shape, DType::U16, read,
                                         Box::new(move || Ok(md.clone())));
        image.index.push(("lifetime", k as i64));
        image.unit = Some(vec![nt, nc, nz, ny, nx]);                    // `_PtuImage`: all of it
        image.fills = true;                                             // every count of the block written
        images.push(image);
    }
    NativeFile::new("ptu", images, Vec::new())
}


/// Rows of a streamed PNG decoded at a time (`raster.STREAM_PIECE_BYTES`).
const STREAM_PIECE_BYTES: usize = 8 << 20;
/// Stream decoders of a PNG kept for later reads (`_stream.MAX_IDLE`).
const MAX_IDLE: usize = 32;

/// How a raster picture is read.
struct Raster {
    path: std::path::PathBuf,
    info: micro_reader_formats::raster::Info,
    kind: &'static str,
    item: usize,
    /// the decoded picture, when small enough to keep
    cached: Mutex<Option<Arc<Vec<u8>>>>,
    /// a JPEG's restart index (built once; None: it cannot be cut)
    restarts: std::sync::OnceLock<Option<micro_reader_formats::jpeg_restarts::RestartIndex>>,
    /// a PNG's stream decoders, each at its place
    decoders: Mutex<Vec<micro_reader_codecs::stream::StreamDecoder>>,
}

impl Raster {
    fn text(&self) -> String {
        micro_reader_formats::text::repr(&self.path.display().to_string())
    }

    fn nbytes(&self) -> usize {
        crate::picture::nbytes(&self.info)
    }

    fn row_bytes(&self) -> usize {
        (self.info.width * self.info.samples) as usize * self.item
    }

    /// `_RasterImage._streams`: a picture too large to keep decoded, read by rows -- a
    /// PNG not interlaced, or a JPEG with restart markers it can be cut at.
    fn streams(&self) -> bool {
        if self.nbytes() <= crate::memory::picture_keep_bytes() || self.info.frames() > 1 {
            return false;
        }
        match self.info.kind {
            "jpeg" => self.restart_index().is_some_and(|ix| crate::memory::fits(ix.smallest_band(self.row_bytes() as u64) as usize)),
            "png" => self.info.png_interlace.unwrap_or(0) == 0,
            _ => false,
        }
    }

    fn restart_index(&self) -> Option<&micro_reader_formats::jpeg_restarts::RestartIndex> {
        self.restarts.get_or_init(|| {
            let data = std::fs::read(&self.path).ok()?;
            micro_reader_formats::jpeg_restarts::RestartIndex::build(
                data.get(self.info.outer_offset.unwrap_or(0) as usize..)?)
        }).as_ref()
    }

    /// The whole picture, decoded within the memory budget (`_RasterImage._pixels`).
    fn pixels(&self) -> Result<Arc<Vec<u8>>> {
        let mut c = self.cached.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(p) = &*c {
            // decoded by an earlier read: nothing decoded now
            crate::count_decoded(0);
            return Ok(p.clone());
        }
        let data = std::fs::read(&self.path).map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", self.path.display())))?;
        let shape: Vec<u64> = if self.info.frames() > 1 { vec![self.info.frames(), self.info.height, self.info.width] }
                              else { vec![self.info.height, self.info.width] };
        let _hold = crate::memory::reserve(self.nbytes(), &format!(
            "{}: a {} picture of {} x {} pixels", self.text(), self.info.kind.to_uppercase(), shape[1], shape[0]))?;
        let i = micro_reader_formats::raster::info_of_kind(&data, Some(self.kind))?;
        let mut px = vec![0u8; crate::picture::nbytes(&i)];
        crate::picture::decode_into(&data, &i, &mut px)
            .map_err(|m| Error::new(ErrorKind::Malformed, format!("{}: {m}", self.text())))?;
        crate::count_decoded((px.len() / self.item) as u64);
        let px = Arc::new(px);
        if px.len() <= crate::memory::picture_keep_bytes() {
            *c = Some(px.clone());
        }
        Ok(px)
    }

    /// Rows `ys`, columns `xs` of a JPEG cut at its restart markers, in bands
    /// (`_jpeg_restarts.read_rows`).
    fn jpeg_rows(&self, ys: (u64, u64), xs: (u64, u64), out: &mut [u8], piece: usize) -> Result<()> {
        let ix = self.restart_index().ok_or_else(|| Error::new(ErrorKind::Malformed, "no restart index".to_string()))?;
        let row_bytes = self.row_bytes();
        let groups = (piece / (ix.group_bytes(row_bytes as u64) as usize).max(1)).max(1) as u64;
        let offset = self.info.outer_offset.unwrap_or(0);
        let px = self.info.samples as usize * self.item;
        let wanted = (xs.1 - xs.0) as usize * px;
        let rows_per_group = ix.group * ix.mcu_height;
        for (g0, g1) in ix.bands(ys.0, ys.1, groups) {
            let (a, b) = ix.byte_range(g0, g1);
            let raw = read_at(&self.path, offset + a, (b - a) as usize)?;
            let (data, first, stop) = ix.codestream(&raw, g0, g1);
            let band_bytes = (stop - first) as usize * row_bytes;
            let _hold = crate::memory::reserve(2 * band_bytes, &format!("{}: rows of a JPEG", self.text()))?;
            let mut band = vec![0u8; band_bytes];
            let (gw, gh, _, _) = micro_reader_codecs::decode::jpeg(&data, &mut band, micro_reader_codecs::decode::JpegColour::Auto)
                .map_err(|m| Error::new(ErrorKind::Malformed, format!("{}: {m}", self.text())))?;
            if (gh as u64, gw as u64) != (stop - first, self.info.width) {
                return Err(Error::new(ErrorKind::Malformed, format!(
                    "a cut JPEG decodes to {gh} x {gw}, expected {} x {}", stop - first, self.info.width)));
            }
            crate::count_decoded((band_bytes / self.item) as u64);
            // the band's own rows, not the overlap
            let (ra, rb) = (ys.0.max(g0 * rows_per_group), ys.1.min(g1 * rows_per_group).min(self.info.height));
            for y in ra..rb {
                let from = (y - first) as usize * row_bytes + xs.0 as usize * px;
                let to = (y - ys.0) as usize * wanted;
                out[to..to + wanted].copy_from_slice(&band[from..from + wanted]);
            }
        }
        Ok(())
    }

    /// Rows `ys`, columns `xs` of a PNG decoded as a stream in pieces of rows, unpacked
    /// like a whole decode (`_RasterImage._streamed`).
    fn png_rows(&self, ys: (u64, u64), xs: (u64, u64), out: &mut [u8], piece: usize) -> Result<()> {
        let i = &self.info;
        let (w, s, bits) = (i.width as usize, i.samples as usize, i.bits as usize);
        let packed = bits < 8 || i.png_colour == Some(3);
        let row = if packed { (w * s * bits).div_ceil(8) } else { w * s * self.item };
        let per_piece = (piece / row).max(1) as u64;
        let px = s * self.item;
        let wanted = (xs.1 - xs.0) as usize * px;
        let mut a = ys.0;
        while a < ys.1 {
            let b = ys.1.min(a + per_piece);
            let n = (b - a) as usize;
            let _hold = crate::memory::reserve(n * row * 2, &format!("{}: rows of a PNG", self.text()))?;
            let mut buf = vec![0u8; n * row];
            let start = a * row as u64;
            let decoder = {
                let mut idle = self.decoders.lock().unwrap_or_else(|p| p.into_inner());
                // the decoder closest before the start continues from its place
                let best = (0..idle.len()).filter(|&k| idle[k].position() <= start).max_by_key(|&k| idle[k].position());
                match best {
                    Some(k) => idle.swap_remove(k),
                    None => micro_reader_codecs::stream::StreamDecoder::new(
                        self.path.display().to_string(), i.outer_offset.unwrap_or(0), 0, "png", None)
                        .map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", self.text())))?,
                }
            };
            let got = decoder.read_into(start, &mut buf)
                .map_err(|e| Error::new(ErrorKind::Malformed, format!("{}: png: {e}", self.text())))?;
            {
                let mut idle = self.decoders.lock().unwrap_or_else(|p| p.into_inner());
                if idle.len() < MAX_IDLE {
                    idle.push(decoder);
                }
            }
            if got < buf.len() {
                return Err(Error::new(ErrorKind::Truncated, format!("{}: PNG data ends early", self.text())));
            }
            crate::count_decoded((n * w * s) as u64);
            let mut rows = if !packed || bits == 8 {
                buf
            } else {
                let mut rows = vec![0u8; n * w * s];
                micro_reader_codecs::decode::unpack_bits(&buf, &mut rows, bits as u32, w * s, 1)
                    .map_err(|m| Error::new(ErrorKind::Malformed, format!("{}: {m}", self.text())))?;
                rows
            };
            if let Some(lut) = &i.lut {
                for v in rows.iter_mut() {
                    *v = lut[*v as usize];
                }
            }
            for y in 0..n {
                let from = y * w * px + xs.0 as usize * px;
                let to = ((a - ys.0) as usize + y) * wanted;
                out[to..to + wanted].copy_from_slice(&rows[from..from + wanted]);
            }
            a = b;
        }
        Ok(())
    }
}

/// `n` bytes of `path` at `offset`.
fn read_at(path: &Path, offset: u64, n: usize) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let io = |e: std::io::Error| Error::new(ErrorKind::Io, format!("{}: {e}", path.display()));
    let mut f = std::fs::File::open(path).map_err(io)?;
    f.seek(SeekFrom::Start(offset)).map_err(io)?;
    let mut buf = Vec::with_capacity(n);
    f.take(n as u64).read_to_end(&mut buf).map_err(io)?;
    Ok(buf)
}

/// JPEG, PNG, BMP, GIF, PNM, PCX, TGA (`raster._RasterFile`): one picture (a GIF's frames
/// along t), decoded whole (`picture::decode_into`) and kept when small enough; a picture
/// too large to keep, read by rows where it can be (a PNG not interlaced, a JPEG with
/// restart markers).
pub(crate) fn raster(path: &Path) -> Result<NativeFile> {
    let info = micro_reader_formats::raster::open(path)?;
    let kind = if info.outer_offset.is_some() { "bmp" } else { info.kind };
    let (frames, h, w, s) = (info.frames(), info.height, info.width, info.samples);
    let dt = dtype(info.dtype)?;
    let item = dt.itemsize();
    let mut axes = String::new();
    let mut shape = Vec::new();
    if frames > 1 {
        axes.push('t');
        shape.push(frames);
    }
    axes.push_str("yx");
    shape.extend([h, w]);
    if s > 1 {
        axes.push('s');
        shape.push(s);
    }
    let format = if info.outer_offset.is_some() { "bmp" } else { info.kind };
    let palette = info.palette.clone();
    let r = Arc::new(Raster { path: path.to_path_buf(), info, kind, item, cached: Mutex::new(None),
                              restarts: std::sync::OnceLock::new(), decoders: Mutex::new(Vec::new()) });
    let read = Box::new(move |b: &[(u64, u64)], out: &mut [u8]| -> Result<()> {
        let (ts, ys, xs) = if frames > 1 { (b[0], b[1], b[2]) } else { ((0, 1), b[0], b[1]) };
        let ss = if s > 1 { b[b.len() - 1] } else { (0, 1) };   // the samples asked for (one channel of RGB)
        let cached = r.cached.lock().unwrap_or_else(|p| p.into_inner()).is_some();
        if !cached && r.streams() {
            let piece = STREAM_PIECE_BYTES.min(crate::memory::limit() / 4);
            let rows = |o: &mut [u8]| if r.info.kind == "jpeg" { r.jpeg_rows(ys, xs, o, piece) } else { r.png_rows(ys, xs, o, piece) };
            if ss == (0, s) {
                return rows(out);
            }
            // the rows with all their samples, then the ones asked for
            let (ny, nx) = (ys.1 - ys.0, xs.1 - xs.0);
            let mut all = vec![0u8; (ny * nx * s) as usize * item];
            rows(&mut all)?;
            crop_planes_samples(&all, 1, (ny, nx), s as usize, item, ((0, ny), (0, nx)), ss, out, 0);
            return Ok(());
        }
        let pixels = r.pixels()?;
        let px = s as usize * item;
        let mut at = 0;
        for t in ts.0..ts.1 {
            let from = (t * h * w) as usize * px;
            at = crop_planes_samples(&pixels[from..from + (h * w) as usize * px], 1, (h, w), s as usize, item, (ys, xs),
                                     ss, out, at);
        }
        Ok(())
    });
    let mut image = NativeImage::one(file_name(path), axes, shape, dt, read, Box::new(|| Ok(Metadata::default())));
    image.facts.palette = Some(palette);
    image.unit = Some(image.levels[0].shape.iter().map(|&n| n as usize).collect());   // `_RasterImage`: the picture
    NativeFile::new(format, vec![image], Vec::new()).map(NativeFile::in_own_order)
}

#[cfg(test)]
mod raster_stream_tests {
    use super::*;

    /// Streamed rows equal the whole decode's, for the pictures in the folder that
    /// MICRO_READER_TEST_RASTERS names (skipped without it): PNGs of every packing, JPEGs
    /// with restart markers, in bands of a few rows.
    #[test]
    fn streamed_rows_match_whole() {
        let Ok(dir) = std::env::var("MICRO_READER_TEST_RASTERS") else { return };
        let mut checked = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let info = micro_reader_formats::raster::open(&path).unwrap();
            let kind = info.kind;
            let item = dtype(info.dtype).unwrap().itemsize();
            let r = Raster { path: path.clone(), info, kind, item, cached: Mutex::new(None),
                             restarts: std::sync::OnceLock::new(), decoders: Mutex::new(Vec::new()) };
            if kind == "jpeg" && r.restart_index().is_none() {
                continue;
            }
            let whole = r.pixels().unwrap();
            let (h, w) = (r.info.height, r.info.width);
            let px = r.row_bytes() / w as usize;
            for (ys, xs) in [((0, h), (0, w)), ((13, 200), (5, 300)), ((h - 40, h), (0, 1)), ((77, 78), (w - 9, w))] {
                for piece in [1usize, 3000, 1 << 20] {
                    let n = ((ys.1 - ys.0) * (xs.1 - xs.0)) as usize * px;
                    let mut out = vec![0u8; n];
                    if kind == "jpeg" { r.jpeg_rows(ys, xs, &mut out, piece) } else { r.png_rows(ys, xs, &mut out, piece) }
                        .unwrap_or_else(|e| panic!("{}: {}", path.display(), e.message));
                    let mut want = vec![0u8; n];
                    crop_planes(&whole, 1, (h, w), px, (ys, xs), &mut want, 0);
                    assert!(out == want, "{}: rows {ys:?} columns {xs:?} piece {piece}", path.display());
                }
            }
            eprintln!("streamed rows checked: {}", path.display());
            checked += 1;
        }
        assert!(checked > 0);
    }
}
