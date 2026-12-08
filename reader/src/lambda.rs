//! Lambda (spectral) scans: one image per scan in every format, as micro-reader's
//! Python API gathers them (`_lambda.py`, decision MR-5).
//!
//! A format reads each band of a lambda scan as an image of its own (index
//! `emission`, its wavelength in the metadata's `index_values`). The file then shows
//! one image per scan: its bands along c, a channel's bands next to each other in band
//! order (`LambdaStack`), each channel named after its wavelength. Bands that differ in
//! shape, type or samples, or that have lower resolutions, stay apart. An excitation
//! scan stays an index.

use crate::{FormatFile, ImageInfo, Metadata, ReadContext, Result};

pub(crate) const EMISSION: &str = "emission";

/// An image's index values, in index order.
type Index = Vec<(&'static str, i64)>;

/// Where an image of a `File` comes from.
pub(crate) enum Source {
    /// the format's image
    One(usize),
    /// the format's images of one lambda scan (its bands, in band order), along c
    Bands(Vec<usize>),
}

fn one_layout(bands: &[&ImageInfo]) -> bool {
    let f = bands[0];
    bands.iter().all(|b| b.levels.len() == 1 && b.levels[0].shape == f.levels[0].shape && b.dtype == f.dtype
                         && b.samples == f.samples && b.axes == f.axes)
}

/// The images of a file with each lambda scan's bands made one image (at its first
/// band's place), and where each comes from.
pub(crate) fn gather(images: Vec<ImageInfo>) -> (Vec<ImageInfo>, Vec<Source>) {
    // scans by their index without "emission", in the order first met
    let mut scans: Vec<(Index, Vec<usize>)> = Vec::new();
    for (k, im) in images.iter().enumerate() {
        if !im.index.iter().any(|(n, _)| *n == EMISSION) {
            continue;
        }
        let key: Vec<_> = im.index.iter().filter(|(n, _)| *n != EMISSION).copied().collect();
        match scans.iter_mut().find(|(kk, _)| *kk == key) {
            Some((_, bands)) => bands.push(k),
            None => scans.push((key, vec![k])),
        }
    }
    let emission = |im: &ImageInfo| im.index.iter().find(|(n, _)| *n == EMISSION).map_or(0, |(_, v)| *v);
    // first band -> (whole, its bands); every band of a whole is gone
    let mut wholes: Vec<(usize, ImageInfo, Vec<usize>)> = Vec::new();
    let mut gone = vec![false; images.len()];
    for (key, mut bands) in scans {
        let infos: Vec<&ImageInfo> = bands.iter().map(|&k| &images[k]).collect();
        if bands.len() < 2 || !one_layout(&infos) {
            continue;
        }
        bands.sort_by_key(|&k| emission(&images[k]));
        let first = &images[bands[0]];
        let mut whole = first.clone();
        whole.index = key;
        // channel k of the whole: sample k % S of stored channel k / S, stored channel
        // q is band q % n of the band's stored channel q / n
        whole.levels[0].shape[1] *= bands.len();
        whole.unreadable = bands.iter().find_map(|&k| images[k].unreadable.clone());
        for &k in &bands {
            gone[k] = true;
        }
        wholes.push((bands[0], whole, bands));
    }
    if wholes.is_empty() {
        let n = images.len();
        return (images, (0..n).map(Source::One).collect());
    }
    let mut out = Vec::new();
    let mut sources = Vec::new();
    for (k, im) in images.into_iter().enumerate() {
        if let Some(at) = wholes.iter().position(|w| w.0 == k) {
            let (_, whole, bands) = wholes.swap_remove(at);
            out.push(whole);
            sources.push(Source::Bands(bands));
        } else if !gone[k] {
            out.push(im);
            sources.push(Source::One(k));
        }
    }
    (out, sources)
}

/// Python's `format(value, "g")`: six significant digits, no trailing zeros.
fn fmt_g(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return format!("{v}");
    }
    let e = v.abs().log10().floor() as i32;
    if (-4..6).contains(&e) {
        let s = format!("{:.*}", (5 - e).max(0) as usize, v);
        if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
    } else {
        let s = format!("{:.5e}", v);
        let (m, x) = s.split_once('e').unwrap_or((&s, "0"));
        let m = if m.contains('.') { m.trim_end_matches('0').trim_end_matches('.') } else { m };
        let x: i32 = x.parse().unwrap_or(0);
        format!("{m}e{}{:02}", if x < 0 { '-' } else { '+' }, x.abs())
    }
}

/// The metadata of a lambda scan: the first band's, its channels one per band and
/// channel, named after the band's wavelength (`LambdaStack.metadata`).
pub(crate) fn metadata(inner: &dyn FormatFile, infos: &[ImageInfo], bands: &[usize]) -> Result<Metadata> {
    let first = &infos[bands[0]];
    let n = first.levels[0].shape[1] / first.samples.max(1);
    // a band that says nothing of its channels has n unknown ones (`Metadata.unknown`)
    let mds: Vec<Metadata> = bands.iter().map(|&b| inner.metadata(b).map(|mut md| {
        if md.channels.is_empty() {
            md.channels = vec![Default::default(); n];
        }
        md
    })).collect::<Result<_>>()?;
    let mut channels = Vec::new();
    for j in 0..n {
        for (b, md) in bands.iter().zip(&mds) {
            let mut channel = md.channels.get(j).cloned().unwrap_or_default();
            let value = md.index_values.iter().find(|(a, _)| *a == EMISSION).map(|(_, q)| *q);
            let label = match value {
                Some(q) => format!("{} nm", fmt_g(q.value)),
                None => format!("{EMISSION} {}",
                                infos[*b].index.iter().find(|(a, _)| *a == EMISSION).map_or(0, |(_, v)| *v)),
            };
            let detector = channel.name.clone().or_else(|| (md.channels.len() > 1).then(|| format!("Channel {j}")));
            channel.name = Some(match detector { Some(d) => format!("{d} {label}"), None => label });
            channel.emission = value;
            channels.push(channel);
        }
    }
    let mut md = mds.into_iter().next().unwrap_or_default();
    md.channels = channels;
    md.index_values.retain(|(a, _)| *a != EMISSION);
    Ok(md)
}

/// `region` (over t, c, z, y, x of the whole) of a lambda scan into `out`: each band's
/// channels read into a buffer of their own, then placed.
pub(crate) fn read(inner: &dyn FormatFile, cx: &ReadContext<'_>, infos: &[ImageInfo], bands: &[usize],
                   region: &[(usize, usize)], out: &mut [u8]) -> Result<()> {
    let first = &infos[bands[0]];
    let (s, nb) = (first.samples.max(1), bands.len());
    let item = first.dtype.itemsize();
    let (c0, c1) = region[1];
    let nt = region[0].1 - region[0].0;
    let slab = region[2..].iter().map(|(a, b)| b - a).product::<usize>() * item;
    let nc = c1 - c0;
    // whole channel p -> (band, the band's channel)
    let place = |p: usize| ((p / s) % nb, (p / s) / nb * s + p % s);
    for (b, &band) in bands.iter().enumerate() {
        let wanted: Vec<(usize, usize)> = (c0..c1).filter_map(|p| {
            let (bb, q) = place(p);
            (bb == b).then_some((p, q))
        }).collect();
        let (Some(lo), Some(hi)) = (wanted.iter().map(|w| w.1).min(), wanted.iter().map(|w| w.1).max()) else {
            continue;
        };
        let ncb = hi + 1 - lo;
        let mut sub = region.to_vec();
        sub[1] = (lo, hi + 1);
        let mut buf = vec![0u8; nt * ncb * slab];
        inner.read(cx, band, 0, &sub, &mut buf)?;
        for &(p, q) in &wanted {
            for t in 0..nt {
                let to = (t * nc + (p - c0)) * slab;
                let from = (t * ncb + (q - lo)) * slab;
                out[to..to + slab].copy_from_slice(&buf[from..from + slab]);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, LevelInfo};

    fn info(index: Vec<(&'static str, i64)>, c: usize) -> ImageInfo {
        ImageInfo { name: "a".into(), index, axes: "tczyx".into(), native_axes: String::new(), samples: 1, dtype: DType::U8,
                    levels: vec![LevelInfo { shape: vec![1, c, 1, 2, 2], tile: (0, 0) }], own_name: None, main_scan: false, role: None, label: None,
                    attachment: false, unreadable: None }
    }

    #[test]
    fn bands_become_channels() {
        let images = vec![info(vec![("series", 0), ("emission", 1)], 2), info(vec![("series", 0), ("emission", 0)], 2),
                          info(vec![("series", 1)], 1)];
        let (out, sources) = gather(images);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].index, vec![("series", 0)]);
        assert_eq!(out[0].levels[0].shape, vec![1, 4, 1, 2, 2]);
        assert!(matches!(&sources[0], Source::Bands(b) if b == &vec![1, 0]));
        assert!(matches!(sources[1], Source::One(2)));
    }

    #[test]
    fn g_format() {
        assert_eq!(fmt_g(470.0), "470");
        assert_eq!(fmt_g(472.5), "472.5");
        assert_eq!(fmt_g(512.123456), "512.123");
        assert_eq!(fmt_g(0.0001), "0.0001");
        assert_eq!(fmt_g(1234567.0), "1.23457e+06");
    }
}
