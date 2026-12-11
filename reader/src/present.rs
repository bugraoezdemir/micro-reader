//! An image presented with chosen axes (micro-reader's Python `_axes.AxesImage` and
//! `_lambda.LambdaImage`, `open(axes=..., samples=..., squeeze=...)`).
//!
//! Arrays have only `t c z y x`, `s` (RGB samples) and `l` (a lambda scan's bands);
//! every other dimension a file has is an image index. Each image has its own axes
//! ([`ImageInfo::native_axes`]: formats with an order of their own, TIFF or MRC, in that
//! order, the others in `tczyx`). A presentation rearranges them without guessing:
//!
//! - [`Axes::Native`] keeps the image's order; [`Axes::Canonical`] gives `t c z y x`,
//!   then `s`; [`Axes::Exact`] the exact axes wanted;
//! - axes the file lacks are inserted with size 1;
//! - RGB samples `s` stay a trailing `s` ([`Samples::Keep`]) or are folded into the
//!   channels ([`Samples::Channels`]: channel `k` is sample `k % S` of channel `k / S`);
//! - a lambda scan (decision MR-5) has its bands along `c`, a channel's bands next to
//!   each other, except with the image's own axes or axes that name `l`: then `l` is an
//!   axis of its own, before `c`;
//! - [`Squeeze::All`] drops every size-1 axis except `y` and `x`; [`Squeeze::These`]
//!   drops just those (each must have size 1);
//! - an axis the requested ones cannot hold is an error that names it.
//!
//! Reads stay exact: a region is read in the canonical axes (`File::read`) and
//! rearranged ([`arrange`]).

use micro_reader_formats::text::repr;
use crate::{Error, ErrorKind, ImageInfo, Result};

/// The array axes, outermost first; `s` (RGB samples) after them.
pub const STANDARD: &str = "tczyx";
pub const CANONICAL: &str = "tczyxs";
/// Never dropped by [`Squeeze::All`]: a plane stays a plane.
const KEPT_BY_SQUEEZE: &str = "yx";

/// Which axes, in which order.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Axes {
    /// the image's own order (Python `axes=None` / `"native"`)
    Native,
    /// `t c z y x`, then `s` when samples are kept (Python's default, decision MR-4)
    #[default]
    Canonical,
    /// exactly these letters
    Exact(String),
}

/// What becomes of RGB samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Samples {
    /// a trailing `s` axis
    Keep,
    /// folded into the channels (Python `open`'s default)
    #[default]
    Channels,
}

/// Which size-1 axes are dropped.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Squeeze {
    #[default]
    No,
    /// every size-1 axis but `y` and `x`
    All,
    /// these (each must have size 1)
    These(String),
}

/// How an image is presented.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Presentation {
    pub axes: Axes,
    pub samples: Samples,
    pub squeeze: Squeeze,
    /// whether a lambda scan's bands are an axis `l` (true) or lie along c (false).
    /// `None`: as Python's `open` decides it, from these axes (native, or letters with
    /// `l`). Python decides once per opened file and presents every image of it anew
    /// from that, so an image opened with `l` cannot drop it later: give the choice
    /// the file was opened with here.
    pub lambda: Option<bool>,
}

/// An image as presented: its axes and each level's shape over them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct View {
    pub axes: String,
    /// per level, the shape over `axes`
    pub shapes: Vec<Vec<usize>>,
    /// samples per pixel of the image, folded into the channels when `fold`
    pub samples: usize,
    pub fold: bool,
    /// bands of a lambda scan (1 for any other image), along `l` when `lambda_axis`,
    /// else along c
    pub bands: usize,
    pub lambda_axis: bool,
    /// the image as the file has it, nothing rearranged, dropped or folded (Python
    /// `open` does not wrap it): its metadata is left whole
    pub as_stored: bool,
}

fn bad(name: &str, why: String) -> Error {
    Error::new(ErrorKind::Unsupported, format!("{}: {why}", repr(name)))
}

/// An `axes`, `samples` or `squeeze` the image cannot take: Python's `ValueError` text.
fn invalid(text: String) -> Error {
    Error::new(ErrorKind::Argument, text)
}

/// Letters as Python's `repr` of a list of one-letter strings: `['q', 'w']`.
fn letters_repr(letters: &[char]) -> String {
    format!("[{}]", letters.iter().map(|a| format!("'{a}'")).collect::<Vec<_>>().join(", "))
}

/// The image's own axes as `p` sees them: a lambda scan's `l` before `c` (before `z y x`
/// without one) when kept; bands along c of an image without c: the canonical ones.
fn own_axes(info: &ImageInfo, bands: usize, lambda_axis: bool) -> Vec<char> {
    let mut names: Vec<char> = info.native_axes.chars().collect();
    if bands > 1 {
        if lambda_axis {
            let at = names.iter().position(|&a| a == 'c')
                .or_else(|| names.iter().position(|a| "zyx".contains(*a))).unwrap_or(0);
            names.insert(at, 'l');
        } else if !names.contains(&'c') {
            let s = names.contains(&'s');
            names = STANDARD.chars().collect();
            if s {
                names.push('s');
            }
        }
    }
    names
}

/// The sizes of `names` at `level`, from the canonical shape (c holds the stored
/// channels x bands x samples).
fn own_sizes(info: &ImageInfo, names: &[char], bands: usize, level: usize) -> Vec<(char, usize)> {
    let shape = &info.levels[level].shape;
    let s = info.samples.max(1);
    let lambda_axis = names.contains(&'l');
    let stored = shape[1] / s / bands;
    names.iter().map(|&a| (a, match a {
        't' => shape[0],
        'c' => if lambda_axis { stored } else { stored * bands },
        'z' => shape[2],
        'y' => shape[3],
        'x' => shape[4],
        's' => s,
        'l' => bands,
        _ => 1,
    })).collect()
}

/// `AxesImage._resolve`: the axes asked for.
fn resolve(names: &[char], p: &Presentation) -> Result<String> {
    let mut free = names.to_vec();
    let fold = p.samples == Samples::Channels && free.contains(&'s');
    match &p.axes {
        Axes::Native => {
            if fold {
                free.retain(|&a| a != 's');
                if !free.contains(&'c') {
                    // RGB without channels: c where the canonical order has it
                    let at = free.iter().position(|a| "zyx".contains(*a)).unwrap_or(free.len());
                    free.insert(at, 'c');
                }
            }
            Ok(free.into_iter().collect())
        }
        Axes::Canonical => Ok(format!("{STANDARD}{}", if free.contains(&'s') && !fold { "s" } else { "" })),
        Axes::Exact(axes) => {
            let axes = axes.to_lowercase();
            let mut seen = Vec::new();
            for a in axes.chars() {
                if !a.is_alphabetic() || seen.contains(&a) {
                    return Err(invalid(format!("axes {}: one letter per axis, each once", repr(&axes))));
                }
                seen.push(a);
            }
            let mut stray: Vec<char> = axes.chars().filter(|a| !CANONICAL.contains(*a) && !names.contains(a)).collect();
            stray.sort();
            stray.dedup();
            if !stray.is_empty() {
                return Err(invalid(format!(
                    "axes {}: {} are not array axes (arrays have {}; other dimensions are image indices)",
                    repr(&axes), letters_repr(&stray), repr(CANONICAL))));
            }
            Ok(axes)
        }
    }
}

/// Whether a file opened with `axes` has its lambda scans' bands as an axis `l`
/// (Python `_registry.open`: native axes, or letters that name `l`; else along c).
pub fn lambda_axis_at_open(axes: &Axes) -> bool {
    match axes {
        Axes::Native => true,
        Axes::Canonical => false,
        Axes::Exact(a) => a.to_lowercase().contains('l'),
    }
}

/// The image `info` presented as `p` (`AxesImage.__init__`); `bands`: its lambda scan's
/// bands (1 for any other image).
pub fn view(info: &ImageInfo, bands: usize, p: &Presentation) -> Result<View> {
    let bands = bands.max(1);
    let lambda_axis = bands > 1 && p.lambda.unwrap_or_else(|| lambda_axis_at_open(&p.axes));
    if lambda_axis && info.samples > 1 {
        return Err(bad(&info.name, "a lambda scan of RGB samples has no l axis in micro-reader's Rust API yet".into()));
    }
    let names = own_axes(info, bands, lambda_axis);
    let resolved = resolve(&names, p)?;
    let mut axes: Vec<char> = resolved.chars().collect();
    let fold = names.contains(&'s') && !axes.contains(&'s') && p.samples == Samples::Channels;
    let left: String = names.iter().filter(|a| !axes.contains(a) && !(fold && (**a == 's' || **a == 'c'))).collect();
    if !left.is_empty() {
        let mut hint = if left.contains('s') { "; samples='channels' folds RGB samples into the channels" } else { "" }
            .to_string();
        if left.contains('l') {
            hint.push_str("; opened without axes='native', a lambda scan has its bands along c");
        }
        return Err(invalid(format!("{} has axes {} that {} cannot hold{hint}", repr(&info.name), repr(&left),
                                   repr(&resolved))));
    }
    if fold && !axes.contains(&'c') {
        return Err(invalid(format!("samples='channels' needs 'c' in the axes (got {})", repr(&resolved))));
    }
    // `_registry.open`'s as_asked: the image stays the file's own, unwrapped
    let as_stored = p.squeeze == Squeeze::No && !(p.samples == Samples::Channels && names.contains(&'s'))
        && match &p.axes {
            Axes::Native => true,
            Axes::Canonical => names.iter().collect::<String>() == STANDARD,
            Axes::Exact(a) => names.iter().collect::<String>() == a.to_lowercase(),
        };
    let sizes = |level: usize| {
        let mut sizes = own_sizes(info, &names, bands, level);
        if fold {
            let s = sizes.iter().find(|(a, _)| *a == 's').map_or(1, |(_, n)| *n);
            sizes.retain(|(a, _)| *a != 's');
            match sizes.iter_mut().find(|(a, _)| *a == 'c') {
                Some(c) => c.1 *= s,
                None => sizes.push(('c', s)),
            }
        }
        sizes
    };
    let size_of = |sizes: &[(char, usize)], a: char| sizes.iter().find(|(b, _)| *b == a).map_or(1, |(_, n)| *n);
    let sizes0 = sizes(0);
    match &p.squeeze {
        Squeeze::No => {}
        Squeeze::All => axes.retain(|&a| size_of(&sizes0, a) != 1 || KEPT_BY_SQUEEZE.contains(a)),
        Squeeze::These(drop) => {
            let drop = drop.to_lowercase();
            for a in drop.chars() {
                let q = repr(&a.to_string());
                if !axes.contains(&a) {
                    return Err(invalid(format!("squeeze {q}: {} has axes {}", repr(&info.name),
                                               repr(&axes.iter().collect::<String>()))));
                }
                if size_of(&sizes0, a) != 1 {
                    return Err(invalid(format!("squeeze {q}: axis {q} of {} has {}, not 1", repr(&info.name),
                                               size_of(&sizes0, a))));
                }
            }
            axes.retain(|a| !drop.contains(*a));
        }
    }
    let shapes = (0..info.levels.len()).map(|level| {
        let sizes = sizes(level);
        axes.iter().map(|&a| size_of(&sizes, a)).collect()
    }).collect();
    Ok(View { axes: axes.into_iter().collect(), shapes, samples: info.samples.max(1), fold, bands, lambda_axis,
              as_stored })
}

/// The canonical region (t, c, z, y, x of `File::read`: c over stored channels x bands
/// x samples) that `region` over the view's axes needs: whole bands and pixels.
pub fn canonical_region(info: &ImageInfo, v: &View, level: usize, region: &[(usize, usize)])
                        -> Result<[(usize, usize); 5]> {
    if region.len() != v.axes.len() {
        return Err(bad(&info.name, format!("a region needs {} ranges ({}), not {}", v.axes.len(), v.axes, region.len())));
    }
    let shape = &v.shapes[level];
    for ((a, b), (n, axis)) in region.iter().zip(shape.iter().zip(v.axes.chars())) {
        if a > b || b > n {
            return Err(bad(&info.name, format!("{axis} range {a}..{b} outside 0..{n}")));
        }
    }
    let get = |axis: char| v.axes.chars().position(|a| a == axis).map(|i| region[i]);
    let (nb, ns) = (v.bands, v.samples);
    // the canonical channels (cc = (stored channel x bands + band) x samples + sample)
    // that the view's channels [k0, k1) cover: only the bands asked for, whole pixels
    let (k0, k1) = get('c').unwrap_or((0, 1));
    let cc = if k1 <= k0 {
        (k0, k0)
    } else if !v.lambda_axis {
        // a view channel is one (channel, band) pair, or one sample of it when folded;
        // samples kept as an s axis: from the first sample asked of the first channel to
        // the last of the last (Python reads only the samples asked for)
        match get('s').filter(|_| !v.fold) {
            Some((s0, s1)) if s1 > s0 => (k0 * ns + s0, (k1 - 1) * ns + s1),
            Some((s0, _)) => (k0 * ns + s0, k0 * ns + s0),
            None => {
                let w = if v.fold { 1 } else { ns };
                (k0 * w, k1 * w)
            }
        }
    } else {
        let per = if v.fold { ns } else { 1 };
        let (c0, c1) = (k0 / per, (k1 - 1) / per + 1);
        match get('l') {
            // one stored channel: only the bands asked for
            Some((l0, l1)) if c1 - c0 == 1 && l1 > l0 => ((c0 * nb + l0) * ns, (c0 * nb + l1) * ns),
            _ => (c0 * nb * ns, c1 * nb * ns),
        }
    };
    let one = (0, 1);
    Ok([get('t').unwrap_or(one), cc, get('z').unwrap_or(one), get('y').unwrap_or(one), get('x').unwrap_or(one)])
}

/// `data`, read over the canonical region (t, c, z, y, x in C order, `itemsize` bytes
/// each), laid out over the view's axes for `region` into `out`.
pub fn arrange(v: &View, region: &[(usize, usize)], canonical: &[(usize, usize); 5], data: &[u8],
               itemsize: usize, out: &mut [u8]) {
    arrange_on(v, region, canonical, data, itemsize, out, 1);
}

/// [`arrange`] in up to `pieces` pieces at once, on the current rayon pool (the caller
/// installs the read's own pool): the outer positions split between them.
pub(crate) fn arrange_on(v: &View, region: &[(usize, usize)], canonical: &[(usize, usize); 5], data: &[u8],
                         itemsize: usize, out: &mut [u8], pieces: usize) {
    let n = |r: (usize, usize)| r.1 - r.0;
    let (nb, ns) = (v.bands, v.samples);
    // the read is (t, cc, z, y, x), cc = (stored channel x bands + band) x samples + sample,
    // from canonical[1].0 on
    let sx = itemsize;
    let sy = n(canonical[4]) * sx;
    let sz = n(canonical[3]) * sy;
    let scc = n(canonical[2]) * sz;
    let st = n(canonical[1]) * scc;
    let base = canonical[1].0 * scc;
    // per view axis, its part of the byte offset in the read of each of its positions
    // (the channel parts add up to cc x scc; `base` is taken off once)
    let offsets: Vec<Vec<usize>> = v.axes.chars().zip(region).map(|(a, &(r0, r1))| (r0..r1).map(|i| match a {
        't' => (i - r0) * st,
        'z' => (i - r0) * sz,
        'y' => (i - r0) * sy,
        'x' => (i - r0) * sx,
        'l' => i * ns * scc,
        's' => i * scc,
        'c' => scc * match (v.lambda_axis, v.fold) {
            (false, true) => i,
            (false, false) => i * ns,
            (true, true) => (i / ns) * nb * ns + i % ns,
            (true, false) => i * nb * ns,
        },
        _ => 0,
    }).collect()).collect();
    if offsets.iter().any(|o| o.is_empty()) {
        return;
    }
    let last = offsets.len() - 1;
    // The last axis is copied in one run when it is contiguous in the read. Otherwise (the
    // samples kept as a last s axis, say) the last two axes are copied in a tight loop
    // (`strided`): one value at a time through the whole odometer is ~15x slower (#37).
    let run = offsets[last].windows(2).all(|w| w[1] == w[0] + itemsize);
    let inner = if run || last == 0 { 1 } else { 2 };
    let outer = offsets.len() - inner;
    let block = offsets[outer..].iter().map(Vec::len).product::<usize>() * itemsize;
    let positions = offsets[..outer].iter().map(Vec::len).product::<usize>();
    // pieces of at least 256 KiB
    let pieces = pieces.min(positions).min((positions * block) >> 18).max(1);
    let fill = |first: usize, out: &mut [u8]| {
        // the outer index of position `first`
        let mut idx = vec![0usize; outer];
        let mut rest = first;
        for d in (0..outer).rev() {
            idx[d] = rest % offsets[d].len();
            rest /= offsets[d].len();
        }
        fill_from(&offsets, &idx, base, run, inner, block, data, itemsize, out);
    };
    if pieces == 1 {
        fill(0, out);
    } else {
        use rayon::prelude::*;
        let per = positions.div_ceil(pieces);
        out.par_chunks_mut(per * block).enumerate().for_each(|(k, o)| fill(k * per, o));
    }
}

/// `out` (whole blocks) from outer position `idx` on: [`arrange_on`]'s copy loop.
#[allow(clippy::too_many_arguments)]
fn fill_from(offsets: &[Vec<usize>], idx: &[usize], base: usize, run: bool, inner: usize, block: usize,
             data: &[u8], itemsize: usize, out: &mut [u8]) {
    let last = offsets.len() - 1;
    let outer = idx.len();
    let mut idx = idx.to_vec();
    let mut at = 0;
    loop {
        if at == out.len() {
            return;
        }
        // the outer axes' part of the offset; it may be below `base` on its own (the c part
        // of a read that starts past the first sample), hence the wrapping sums
        let start = idx.iter().zip(offsets).map(|(i, o)| o[*i]).sum::<usize>().wrapping_sub(base);
        let to = &mut out[at..at + block];
        if run {
            let off = start.wrapping_add(offsets[last][0]);
            to.copy_from_slice(&data[off..off + block]);
        } else if inner == 1 {
            strided(to, data, start, &[0], &offsets[last], itemsize);
        } else {
            strided(to, data, start, &offsets[last - 1], &offsets[last], itemsize);
        }
        at += block;
        let mut d = outer;
        loop {
            if d == 0 {
                return;
            }
            d -= 1;
            idx[d] += 1;
            if idx[d] < offsets[d].len() {
                break;
            }
            idx[d] = 0;
        }
    }
}

/// `out` as M planes of N-byte values interleaved: value i of plane j at i x M + j.
fn interleave<const N: usize, const M: usize>(out: &mut [u8], planes: [&[u8]; M]) {
    let (pixels, _) = out.as_chunks_mut::<N>().0.as_chunks_mut::<M>();
    let planes = planes.map(|p| &p.as_chunks::<N>().0[..pixels.len()]);
    for (i, t) in pixels.iter_mut().enumerate() {
        for j in 0..M {
            t[j] = planes[j][i];
        }
    }
}

/// `out` filled in C order over (`a`, `b`): the value at `start + a[i] + b[j]` of `data`
/// (offsets in bytes, `itemsize` bytes a value; sums wrap as in [`arrange`]).
fn strided(out: &mut [u8], data: &[u8], start: usize, a: &[usize], b: &[usize], itemsize: usize) {
    fn typed<const N: usize>(out: &mut [u8], data: &[u8], start: usize, a: &[usize], b: &[usize]) {
        // `a` contiguous (x before a kept s axis): each of `b`'s planes is one run of the
        // read, spread over `out` b.len() values apart
        if a.len() > 1 && a.windows(2).all(|w| w[1] == w[0] + N) {
            let from = start.wrapping_add(a[0]);
            let planes: Vec<&[u8]> = b.iter().map(|&ob| {
                let off = from.wrapping_add(ob);
                &data[off..off + a.len() * N]
            }).collect();
            match planes.len() {
                3 => interleave::<N, 3>(out, [planes[0], planes[1], planes[2]]),
                4 => interleave::<N, 4>(out, [planes[0], planes[1], planes[2], planes[3]]),
                m => {
                    for (j, plane) in planes.iter().enumerate() {
                        for (t, v) in out.as_chunks_mut::<N>().0.chunks_exact_mut(m).zip(plane.as_chunks::<N>().0) {
                            t[j] = *v;
                        }
                    }
                }
            }
            return;
        }
        let mut to = out.as_chunks_mut::<N>().0.iter_mut();
        for &oa in a {
            let row = start.wrapping_add(oa);
            for (&ob, t) in b.iter().zip(to.by_ref()) {
                let off = row.wrapping_add(ob);
                t.copy_from_slice(&data[off..off + N]);
            }
        }
    }
    match itemsize {
        1 => typed::<1>(out, data, start, a, b),
        2 => typed::<2>(out, data, start, a, b),
        4 => typed::<4>(out, data, start, a, b),
        8 => typed::<8>(out, data, start, a, b),
        16 => typed::<16>(out, data, start, a, b),
        n => {
            let mut at = 0;
            for &oa in a {
                for &ob in b {
                    let off = start.wrapping_add(oa).wrapping_add(ob);
                    out[at..at + n].copy_from_slice(&data[off..off + n]);
                    at += n;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, LevelInfo};

    fn image(native: &str, samples: usize, shape: [usize; 5]) -> ImageInfo {
        ImageInfo { name: "a".into(), index: vec![], axes: "tczyx".into(), native_axes: native.into(), samples,
                    dtype: DType::U8, levels: vec![LevelInfo { shape: shape.to_vec(), tile: (0, 0) }],
                    own_name: None, main_scan: false, role: None, label: None, attachment: false, unreadable: None }
    }

    fn p(axes: Axes, samples: Samples, squeeze: Squeeze) -> Presentation {
        Presentation { axes, samples, squeeze, lambda: None }
    }

    #[test]
    fn views() {
        let rgb = image("yxs", 3, [1, 3, 1, 4, 5]);
        assert_eq!(view(&rgb, 1, &p(Axes::Native, Samples::Keep, Squeeze::No)).unwrap().axes, "yxs");
        assert_eq!(view(&rgb, 1, &p(Axes::Native, Samples::Channels, Squeeze::No)).unwrap().axes, "cyx");
        let v = view(&rgb, 1, &p(Axes::Canonical, Samples::Keep, Squeeze::No)).unwrap();
        assert_eq!((v.axes.as_str(), v.shapes[0].clone()), ("tczyxs", vec![1, 1, 1, 4, 5, 3]));
        let v = view(&rgb, 1, &p(Axes::Canonical, Samples::Channels, Squeeze::All)).unwrap();
        assert_eq!((v.axes.as_str(), v.shapes[0].clone()), ("cyx", vec![3, 4, 5]));
        assert!(view(&rgb, 1, &p(Axes::Exact("cyx".into()), Samples::Keep, Squeeze::No)).is_err());
        assert!(view(&rgb, 1, &p(Axes::Exact("tyx".into()), Samples::Channels, Squeeze::No)).is_err());
        let mrc = image("yxz", 1, [1, 1, 2, 4, 5]);
        assert_eq!(view(&mrc, 1, &p(Axes::Native, Samples::Channels, Squeeze::No)).unwrap().shapes[0], vec![4, 5, 2]);
        assert!(view(&mrc, 1, &p(Axes::Canonical, Samples::Channels, Squeeze::These("z".into()))).is_err());
        // a lambda scan of 4 bands of 2 channels: l before c with its own axes
        let scan = image("tczyx", 1, [1, 8, 1, 4, 5]);
        let v = view(&scan, 4, &p(Axes::Native, Samples::Channels, Squeeze::No)).unwrap();
        assert_eq!((v.axes.as_str(), v.shapes[0].clone()), ("tlczyx", vec![1, 4, 2, 1, 4, 5]));
        assert_eq!(view(&scan, 4, &p(Axes::Canonical, Samples::Channels, Squeeze::No)).unwrap().shapes[0],
                   vec![1, 8, 1, 4, 5]);
    }

    #[test]
    fn bands_along_c_read_only_the_band_asked_for() {
        // canonical c = channel * 3 + band (2 channels x 3 bands), x2: value = c * 10 + x
        let scan = image("tczyx", 1, [1, 6, 1, 1, 2]);
        let data: Vec<u8> = (0..6u8).flat_map(|c| (0..2u8).map(move |x| c * 10 + x)).collect();
        let v = view(&scan, 3, &p(Axes::Canonical, Samples::Keep, Squeeze::No)).unwrap();
        assert_eq!(v.axes, "tczyx");
        let region = [(0, 1), (4, 5), (0, 1), (0, 1), (0, 2)];
        let canon = canonical_region(&scan, &v, 0, &region).unwrap();
        assert_eq!(canon[1], (4, 5));
        let mut out = vec![0u8; 2];
        arrange(&v, &region, &canon, &data[8..10], 1, &mut out);
        assert_eq!(out, vec![40, 41]);
    }

    #[test]
    fn arranged_reads() {
        // canonical (t1, c=2 channels x 3 samples folded, z1, y1, x2): value = c * 10 + x
        let rgb = image("cyxs", 3, [1, 6, 1, 1, 2]);
        let data: Vec<u8> = (0..6u8).flat_map(|c| (0..2u8).map(move |x| c * 10 + x)).collect();
        let v = view(&rgb, 1, &p(Axes::Native, Samples::Keep, Squeeze::No)).unwrap();
        assert_eq!(v.axes, "cyxs");
        let region = [(0, 2), (0, 1), (0, 2), (0, 3)];
        let canon = canonical_region(&rgb, &v, 0, &region).unwrap();
        assert_eq!(canon[1], (0, 6));
        let mut out = vec![0u8; 12];
        arrange(&v, &region, &canon, &data, 1, &mut out);
        // c0 x0: samples 0,10,20; c0 x1: 1,11,21; c1 x0: 30,40,50 ...
        assert_eq!(out, vec![0, 10, 20, 1, 11, 21, 30, 40, 50, 31, 41, 51]);
        // folded channels 2..5 (sample 2 of channel 0 to sample 1 of channel 1)
        let v = view(&rgb, 1, &p(Axes::Native, Samples::Channels, Squeeze::No)).unwrap();
        assert_eq!(v.axes, "cyx");
        let region = [(2, 5), (0, 1), (1, 2)];
        let canon = canonical_region(&rgb, &v, 0, &region).unwrap();
        assert_eq!(canon[1], (2, 5));                   // only the samples asked for
        let sub: Vec<u8> = data.iter().enumerate().filter(|(i, _)| i % 2 == 1 && (4..10).contains(i))
            .map(|(_, v)| *v).collect();
        let mut out = vec![0u8; 3];
        arrange(&v, &region, &canon, &sub, 1, &mut out);
        assert_eq!(out, vec![21, 31, 41]);
    }

    /// [`arrange`] as it was before #37: one value at a time through all the axes.
    fn arrange_one_by_one(v: &View, region: &[(usize, usize)], canonical: &[(usize, usize); 5], data: &[u8],
                          itemsize: usize, out: &mut [u8]) {
        let n = |r: (usize, usize)| r.1 - r.0;
        let (nb, ns) = (v.bands, v.samples);
        let sx = itemsize;
        let sy = n(canonical[4]) * sx;
        let sz = n(canonical[3]) * sy;
        let scc = n(canonical[2]) * sz;
        let st = n(canonical[1]) * scc;
        let base = canonical[1].0 * scc;
        let offsets: Vec<Vec<usize>> = v.axes.chars().zip(region).map(|(a, &(r0, r1))| (r0..r1).map(|i| match a {
            't' => (i - r0) * st, 'z' => (i - r0) * sz, 'y' => (i - r0) * sy, 'x' => (i - r0) * sx,
            'l' => i * ns * scc, 's' => i * scc,
            'c' => scc * match (v.lambda_axis, v.fold) {
                (false, true) => i, (false, false) => i * ns,
                (true, true) => (i / ns) * nb * ns + i % ns, (true, false) => i * nb * ns,
            },
            _ => 0,
        }).collect()).collect();
        let mut idx = vec![0usize; offsets.len()];
        let mut at = 0;
        loop {
            let off = idx.iter().zip(&offsets).map(|(i, o)| o[*i]).sum::<usize>() - base;
            out[at..at + itemsize].copy_from_slice(&data[off..off + itemsize]);
            at += itemsize;
            let mut d = offsets.len();
            loop {
                if d == 0 {
                    return;
                }
                d -= 1;
                idx[d] += 1;
                if idx[d] < offsets[d].len() {
                    break;
                }
                idx[d] = 0;
            }
        }
    }

    #[test]
    fn kept_samples_arrange_as_one_value_at_a_time() {
        // 2 channels x 3 samples, t2 z2 y3 x4; every view and region below, at item sizes
        // 1, 2, 3 (the generic copy) and 8
        let rgb = image("tczyxs", 3, [2, 6, 2, 3, 4]);
        let cases: Vec<(Presentation, Vec<(usize, usize)>)> = vec![
            (p(Axes::Native, Samples::Keep, Squeeze::No), vec![(0, 2), (0, 2), (0, 2), (0, 3), (0, 4), (0, 3)]),
            (p(Axes::Native, Samples::Keep, Squeeze::No), vec![(1, 2), (1, 2), (0, 2), (1, 3), (1, 4), (1, 3)]),
            (p(Axes::Native, Samples::Keep, Squeeze::No), vec![(0, 1), (0, 2), (1, 2), (0, 3), (2, 3), (2, 3)]),
            (p(Axes::Canonical, Samples::Keep, Squeeze::No), vec![(0, 2), (1, 2), (0, 1), (1, 2), (0, 4), (0, 2)]),
            (p(Axes::Exact("yxs".into()), Samples::Keep, Squeeze::No), vec![(0, 3), (0, 4), (0, 3)]),
            (p(Axes::Exact("syx".into()), Samples::Keep, Squeeze::No), vec![(1, 3), (0, 3), (1, 3)]),
            (p(Axes::Native, Samples::Channels, Squeeze::No), vec![(0, 2), (1, 5), (0, 2), (0, 3), (1, 4)]),
        ];
        for item in [1usize, 2, 3, 8] {
            for (pres, region) in &cases {
                let exact = matches!(&pres.axes, Axes::Exact(_));
                let info = if exact { image("yxs", 3, [1, 3, 1, 3, 4]) } else { rgb.clone() };
                let v = view(&info, 1, pres).unwrap();
                let canon = canonical_region(&info, &v, 0, region).unwrap();
                let bytes: usize = canon.iter().map(|(a, b)| b - a).product::<usize>() * item;
                let data: Vec<u8> = (0..bytes).map(|i| (i * 7 % 251) as u8).collect();
                let size = region.iter().map(|(a, b)| b - a).product::<usize>() * item;
                let (mut fast, mut slow) = (vec![0u8; size], vec![0u8; size]);
                arrange(&v, region, &canon, &data, item, &mut fast);
                arrange_one_by_one(&v, region, &canon, &data, item, &mut slow);
                assert_eq!(fast, slow, "{} {region:?} item {item}", v.axes);
            }
        }
    }

    #[test]
    fn kept_samples_arrange_in_pieces_as_one_value_at_a_time() {
        // 1.5 MB out: split in 4 pieces on a pool of 4
        let rgb = image("tczyxs", 3, [2, 6, 2, 128, 128]);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for region in [vec![(0, 2), (0, 2), (0, 2), (0, 128), (0, 128), (0, 3)],
                       vec![(1, 2), (1, 2), (0, 2), (3, 127), (5, 128), (1, 3)]] {
            let v = view(&rgb, 1, &p(Axes::Native, Samples::Keep, Squeeze::No)).unwrap();
            let canon = canonical_region(&rgb, &v, 0, &region).unwrap();
            let bytes: usize = canon.iter().map(|(a, b)| b - a).product::<usize>() * 4;
            let data: Vec<u8> = (0..bytes).map(|i| (i * 7 % 251) as u8).collect();
            let size = region.iter().map(|(a, b)| b - a).product::<usize>() * 4;
            let (mut fast, mut slow) = (vec![0u8; size], vec![0u8; size]);
            pool.install(|| arrange_on(&v, &region, &canon, &data, 4, &mut fast, 4));
            arrange_one_by_one(&v, &region, &canon, &data, 4, &mut slow);
            assert_eq!(fast, slow, "{region:?}");
        }
    }

    #[test]
    fn lambda_reads() {
        // canonical c = channel * 3 + band (2 channels x 3 bands), x2: value = c * 10 + x
        let scan = image("tczyx", 1, [1, 6, 1, 1, 2]);
        let data: Vec<u8> = (0..6u8).flat_map(|c| (0..2u8).map(move |x| c * 10 + x)).collect();
        let v = view(&scan, 3, &p(Axes::Native, Samples::Channels, Squeeze::No)).unwrap();
        assert_eq!(v.axes, "tlczyx");
        // bands 1..3 of channel 1, x 0..2
        let region = [(0, 1), (1, 3), (1, 2), (0, 1), (0, 1), (0, 2)];
        let canon = canonical_region(&scan, &v, 0, &region).unwrap();
        assert_eq!(canon[1], (4, 6));                   // only the bands asked for
        let mut out = vec![0u8; 4];
        arrange(&v, &region, &canon, &data[8..], 1, &mut out);
        assert_eq!(out, vec![40, 41, 50, 51]);
    }
}
