//! A TIFF file's series (Workplan MR25, stage 2b), as tifffile's `TiffFile.series`
//! finds them: the kind of file (its dispatch order: shaped, lsm, mmstack, ome,
//! imagej, ... uniform, generic), then that kind's series.
//!
//! Ported so far: the `uniform` and `generic` series (with tifffile's pyramid
//! grouping and its squeezing of length-1 axes). Every other kind is recognised and
//! named, and its files stay with the Python reader until it is ported.

use super::page::{page, Page};
use super::structure::{Ifd, Reader, TiffStructure};

/// tifffile's dispatch order of series kinds.
pub const KINDS: [&str; 28] = ["shaped", "lsm", "mmstack", "ome", "imagej", "ndtiff", "fluoview", "stk", "sis",
                               "svs", "mikroscan", "motic", "trestle", "huron", "scn", "qpi", "ndpi", "bif",
                               "avs", "eer", "philips", "scanimage", "indica", "nih", "mdgel", "geotiff",
                               "flimage", "uniform"];

#[derive(Debug, Clone, PartialEq)]
pub struct Series {
    /// tifffile's series name ("Baseline", an OME Image's Name, ...; often empty)
    pub name: String,
    /// tifffile's `truncated`: one page stands for all (an ImageJ hyperstack over
    /// 4 GB, a shaped file written so, STK planes): the series' length is 1
    pub truncated: bool,
    /// tifffile stores only the first page (an ImageJ virtual stack, a shaped series
    /// of one IFD) and serves the chain's pages after it: `pages` lists them all
    pub first_only: bool,
    pub kind: &'static str,
    pub shape: Vec<u64>,
    pub axes: String,
    pub dtype: Option<&'static str>,
    /// the IFD offsets of its pages (None: missing; 0: a frame without an IFD)
    pub pages: Vec<Option<u64>>,
    /// NDTiff: each page's file name and first data offset
    pub frames: Vec<Option<(String, u64)>>,
    /// lower resolution levels (series of their own pages)
    pub levels: Vec<Series>,
    /// the keyframe is a SubIFD (cannot be a pyramid's top level)
    pub subifd: bool,
    /// the keyframe is a reduced image (NewSubfileType bit 0)
    pub reduced: bool,
}

struct Pg {
    page: Page,
    ifd: Ifd,
    subifd: bool,
}

pub(super) fn has(ifd: &Ifd, code: u16) -> bool {
    ifd.tags.iter().any(|t| t.code == code)
}

/// The second ImageDescription of an IFD (tifffile's `description1`).
pub(super) fn description1(r: &Reader, ifd: &Ifd) -> String {
    ifd.tags.iter().filter(|t| t.code == 270).nth(1)
        .and_then(|t| r.bytes(t, t.count as usize))
        .map(|b| {
            let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
            String::from_utf8_lossy(&b[..end]).into_owned()
        }).unwrap_or_default()
}

/// The kinds the file's first page fits, in tifffile's dispatch order.
pub fn kinds(r: &Reader, s: &TiffStructure, path: &std::path::Path, pages: &[Page]) -> Vec<&'static str> {
    let mm = s.ifds.first().filter(|i| has(i, 51123)).map(|_| super::kinds::mm_header(r));
    kinds_with(r, s, path, pages, mm.as_ref())
}

/// `kinds` with the Micro-Manager header already read (None: the first page has no
/// MicroManagerMetadata tag).
pub fn kinds_with(r: &Reader, s: &TiffStructure, path: &std::path::Path, pages: &[Page],
                  mm: Option<&super::kinds::MmHeader>) -> Vec<&'static str> {
    let (Some(ifd), Some(p)) = (s.ifds.first(), pages.first()) else { return Vec::new() };
    let d = p.description.as_str();
    let d1 = description1(r, ifd);
    let sw = p.software.as_str();
    let tiled = p.tilewidth > 0;
    let descs = [d, d1.as_str()];
    let shaped = descs.iter().any(|x| !x.is_empty() && !x.contains("\"mibi.")
        && ((x.starts_with('{') && x.contains("\"shape\":")) || x.starts_with("shape=")));
    let imagej = descs.iter().any(|x| x.starts_with("ImageJ=") || x.starts_with("SCIFIO="));
    let mm = mm.filter(|_| has(ifd, 51123));
    let tail = |x: &str| -> String { x.chars().rev().take(10).collect::<Vec<_>>().into_iter().rev().collect::<String>().trim().to_string() };
    let checks: [(&str, bool); 27] = [
        ("shaped", shaped),
        ("lsm", has(ifd, 34412)),
        ("mmstack", mm.is_some_and(|m| m.is_mmstack())),
        ("ome", !d.is_empty() && tail(d).ends_with("OME>")),
        ("imagej", imagej),
        ("ndtiff", mm.is_some_and(|m| m.is_ndtiff())
            && path.parent().is_some_and(|f| f.join("NDTiff.index").exists())),
        ("fluoview", has(ifd, 34362)),
        ("stk", has(ifd, 33628)),
        ("sis", (has(ifd, 33471) || has(ifd, 33560))
            && !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("vsi"))),
        ("svs", tiled && d.starts_with("Aperio ")),
        ("mikroscan", tiled && d.starts_with("Mikroscan Image Structure")),
        ("motic", tiled && d.starts_with("Motic ")),
        ("trestle", tiled && sw.starts_with("MedScan")),
        ("huron", tiled && super::rare::is_huron(r, s)),
        ("scn", !d.is_empty() && tail(d).ends_with("</scn>")),
        ("qpi", sw.starts_with("PerkinElmer-QPI")),
        ("ndpi", has(ifd, 65420) && has(ifd, 271)),
        ("bif", has(ifd, 700) && (sw.contains("Ventana") || sw.starts_with("ScanOutputManager")
            || matches!(d, "Label Image" | "Label_Image" | "Probability_Image"))),
        ("avs", super::meta::ascii_tag(r, ifd, 65000).is_some_and(|v| v.starts_with("<Argos"))),
        ("eer", is_eer(r, ifd)),
        ("philips", sw.starts_with("Philips DP") && d.trim_end().ends_with("</DataObject>")),
        ("scanimage", sw.starts_with("SI.") || d.starts_with("state.")
            || d.chars().rev().take(256).collect::<String>().chars().rev().collect::<String>().contains("scanimage.SI")),
        ("indica", sw.starts_with("IndicaLabsImageWriter")),
        ("nih", has(ifd, 43314)),
        // the first page, else the second (tifffile reads it for the MDFileTag)
        ("mdgel", (!has(ifd, 37701) && has(ifd, 33445))
            || s.ifds.get(1).is_some_and(|i| !has(i, 37701) && has(i, 33445))),
        ("geotiff", has(ifd, 34735)),
        ("flimage", d.starts_with("FLIMimage parameters")),
    ];
    let mut out: Vec<&'static str> = checks.iter().filter(|(_, on)| *on).map(|(k, _)| *k).collect();
    if uniform(&s.ifds, pages, r) {
        out.push("uniform");
    }
    out
}

/// The kind tifffile tries first (generic when none fits).
pub fn kind(r: &Reader, s: &TiffStructure, path: &std::path::Path, pages: &[Page]) -> &'static str {
    kinds(r, s, path, pages).first().copied().unwrap_or("generic")
}

/// tifffile's `TiffPage.is_eer`: a BigTIFF page whose tag 65001 (UNDEFINED) holds EER
/// acquisition metadata.
pub fn is_eer(r: &Reader, ifd: &Ifd) -> bool {
    r.header.big && ifd.tags.iter().any(|t| t.code == 65001 && t.dtype == 7
        && r.bytes(t, 10).is_some_and(|b| b.as_ref() == b"<metadata>"))
}

/// tifffile's `is_uniform`: no SubIFDs on page 0, and pages 1, 7 and the last have
/// page 0's key; a single page is uniform, 2 to 7 pages are not.
fn uniform(ifds: &[Ifd], pages: &[Page], r: &Reader) -> bool {
    let Some(first) = ifds.first() else { return false };
    if has(first, 330) {
        return false;
    }
    let key = pages[0].key(&r.header);
    let n = pages.len();
    for i in [1usize, 7] {
        if i >= n {
            return i == 1;
        }
        if pages[i].key(&r.header) != key {
            return false;
        }
    }
    pages[n - 1].key(&r.header) == key
}

/// `squeeze_axes`: length-1 dimensions removed, except Y and X.
pub(super) fn squeeze(shape: &[u64], axes: &str) -> (Vec<u64>, String) {
    let mut s = Vec::new();
    let mut a = String::new();
    for (n, c) in shape.iter().zip(axes.chars()) {
        if *n > 1 || c == 'X' || c == 'Y' {
            s.push(*n);
            a.push(c);
        }
    }
    if s.is_empty() && !shape.is_empty() {
        return (vec![shape[0]], axes[..1].to_string());
    }
    (s, a)
}

/// `subresolution(a, b, p)`: b's level below a (0: the same size), or None.
fn subresolution(a: &Series, b: &Series, p: u64) -> Option<u32> {
    if a.axes != b.axes || a.dtype != b.dtype || a.shape.len() != b.shape.len() {
        return None;
    }
    let mut level: Option<u32> = None;
    for ((ax, &i), &j) in a.axes.chars().zip(&a.shape).zip(&b.shape) {
        if matches!(ax.to_ascii_lowercase(), 'x' | 'y' | 'z') {
            match level {
                None => {
                    let mut found = None;
                    for r in 0..16u32 {
                        let d = p.pow(r);
                        if d > i {
                            return None;
                        }
                        if i / d == j || i.div_ceil(d) == j {
                            found = Some(r);
                            break;
                        }
                    }
                    level = Some(found?);
                }
                Some(l) => {
                    let d = p.pow(l);
                    if d > i || (i / d != j && i.div_ceil(d) != j) {
                        return None;
                    }
                }
            }
        } else if i != j {
            return None;
        }
    }
    level
}

/// `pyramidize_series`: a series one step below the last level of an earlier one
/// becomes its next level (`reduced`: only series of reduced images).
pub(super) fn pyramidize(series: &mut Vec<Series>, reduced: bool) {
    let mut i = 0;
    while i < series.len() {
        if series[i].subifd {
            i += 1;
            continue;
        }
        let mut p: Option<u64> = None;
        let mut j = i + 1;
        while j < series.len() {
            if reduced && !series[j].reduced {
                j += 1;
                continue;
            }
            let last = series[i].levels.last().cloned().unwrap_or_else(|| series[i].clone());
            let ok = match p {
                None => {
                    let f = [2u64, 3, 4].into_iter().find(|&f| subresolution(&last, &series[j], f) == Some(1));
                    if let Some(f) = f {
                        p = Some(f);
                        true
                    } else {
                        false
                    }
                }
                Some(f) => subresolution(&last, &series[j], f) == Some(1),
            };
            if ok {
                let b = series.remove(j);
                series[i].levels.push(b);
            } else {
                j += 1;
            }
        }
        i += 1;
    }
}

/// The series of the file: (kind, series). Kinds not ported yet give no series.
/// The fixes tifffile applies to every page of a file by its first page: (LSM,
/// ISS Vista, Philips).
pub fn file_flags(r: &Reader, s: &TiffStructure) -> (bool, bool, bool) {
    let Some(i) = s.ifds.first() else { return (false, false, false) };
    // the first ASCII value of a tag, up to a NUL: its first n bytes
    let head = |code: u16, n: usize| -> String {
        i.tags.iter().find(|t| t.code == code).and_then(|t| r.bytes(t, (t.count as usize).min(n)))
            .map(|b| {
                let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
                String::from_utf8_lossy(&b[..end]).into_owned()
            }).unwrap_or_default()
    };
    let lsm = has(i, 34412);
    // the Software tag's first 64 bytes tell ("ISS Vista" is shorter); the
    // description (megabytes in a Micro-Manager stack) only for a Philips file
    let software = head(305, 64);
    let vista = software == "ISS Vista";
    let philips = software.starts_with("Philips DP")
        && head(270, usize::MAX).trim_end().ends_with("</DataObject>");
    (lsm, vista, philips)
}

pub fn series(r: &Reader, s: &TiffStructure, path: &std::path::Path) -> (&'static str, Option<Vec<Series>>) {
    let flags = file_flags(r, s);
    let (lsm, vista, philips) = flags;
    let pages: Vec<Page> = s.ifds.iter().enumerate().map(|(k, i)| page(r, i, k, lsm, vista, philips)).collect();
    let mm = s.ifds.first().filter(|i| has(i, 51123)).map(|_| super::kinds::mm_header(r));
    series_with(r, s, path, &pages, mm.as_ref(), flags, &[])
}

/// `series` with the chain's pages (`file_flags` applied), the Micro-Manager
/// header and the file flags already computed. `skip`: kinds not tried (tifffile's
/// `TiffFile(is_ome=False, ...)`: the file's pages read plainly).
#[allow(clippy::too_many_arguments)]
pub fn series_with(r: &Reader, s: &TiffStructure, path: &std::path::Path, pages: &[Page],
                   mm: Option<&super::kinds::MmHeader>, flags: (bool, bool, bool), skip: &[&str])
                   -> (&'static str, Option<Vec<Series>>) {
    let (lsm, vista, philips) = flags;
    let mut ks = kinds_with(r, s, path, pages, mm);
    ks.retain(|k| !skip.contains(k));
    let is_imagej = ks.contains(&"imagej");
    // tifffile tries the kinds in order: one that finds nothing ends the search
    // (generic follows), except OME in an ImageJ file and Micro-Manager stacks
    for k in ks {
        let found = match k {
            "shaped" => super::kinds::shaped(r, s, pages, lsm, vista, philips),
            "ndtiff" => match super::kinds::ndtiff(path, pages) {
                Ok(x) => x,
                // tifffile raises: the index does not match the file
                Err(_) => return (k, None),
            },
            "ome" => match super::ome::ome(path, &pages[0].description) {
                Ok(x) => x,
                Err(_) => return (k, None),
            },
            "imagej" => imagej(r, s, pages, &description1(r, &s.ifds[0])).map(|x| vec![x]),
            "scanimage" => super::vendors::scanimage(r, s, pages),
            "stk" => super::vendors::stk(r, s, pages),
            "lsm" => super::vendors::lsm(r, s, pages),
            "mmstack" => match mm {
                Some(h) => super::vendors::mmstack(r, path, h, pages),
                None => None,
            },
            "ndpi" => super::vendors::ndpi(r, s, generic(r, s, pages, lsm, vista, philips)),
            "svs" | "mikroscan" | "motic" | "huron" => super::vendors::svs_like(pages, k),
            "qpi" => super::vendors::qpi(pages),
            "bif" => super::vendors::bif(r, s, pages),
            "philips" => match super::vendors::philips(r, s, pages) {
                Ok(x) => x.map(|(found, _)| found),
                Err(_) => return (k, None),
            },
            "scn" => match super::vendors::scn(pages) {
                Ok(x) => x,
                Err(_) => return (k, None),
            },
            "uniform" => {
                let p = &pages[0];
                let (shape, axes) = if pages.len() == 1 {
                    (p.shape.clone(), p.axes.to_string())
                } else {
                    (std::iter::once(pages.len() as u64).chain(p.shape.iter().copied()).collect(), format!("I{}", p.axes))
                };
                let (shape, axes) = squeeze(&shape, &axes);
                Some(vec![Series { first_only: false, truncated: false, name: String::new(), kind: "uniform", shape, axes, dtype: p.dtype,
                                   pages: pages.iter().map(|p| Some(p.offset)).collect(), frames: Vec::new(),
                                   levels: Vec::new(), subifd: false, reduced: p.subfiletype & 1 == 1 }])
            }
            // the rarer kinds (MR56 stage 5): Err where tifffile raises
            "fluoview" | "sis" | "nih" | "mdgel" | "eer" | "avs" | "trestle" | "indica" | "geotiff" | "flimage" => {
                let found = match k {
                    "fluoview" => super::rare::fluoview(r, s, pages),
                    "sis" => super::rare::sis(r, s, pages),
                    "nih" => super::rare::nih(pages),
                    "mdgel" => super::rare::mdgel(r, s, pages),
                    "eer" => super::rare::eer(pages),
                    "avs" => super::rare::avs(r, s, pages, flags),
                    "trestle" => super::rare::trestle(pages),
                    "indica" => super::rare::indica(pages),
                    "geotiff" => super::rare::geotiff(r, s, pages, flags),
                    _ => super::rare::flimage(pages),
                };
                match found {
                    Ok(x) => x,
                    Err(_) => return (k, None),
                }
            }
            _ => return (k, None),
        };
        if let Some(list) = found.filter(|l| !l.is_empty()) {
            return (k, Some(list));
        }
        if !((k == "ome" && is_imagej) || k == "mmstack") {
            break;
        }
    }
    ("generic", generic(r, s, pages, lsm, vista, philips))
}

/// Every series and its levels squeezed (`TiffFile.series`' default).
pub(super) fn squeeze_all(series: &mut [Series]) {
    for s in series.iter_mut() {
        (s.shape, s.axes) = squeeze(&s.shape, &s.axes);
        for l in s.levels.iter_mut() {
            (l.shape, l.axes) = squeeze(&l.shape, &l.axes);
        }
    }
}

/// `series_generic`: pages grouped by their key, the groups as series, pyramid
/// levels found among them, then squeezed.
fn generic(r: &Reader, s: &TiffStructure, pages: &[Page], lsm: bool, vista: bool, philips: bool) -> Option<Vec<Series>> {
    let mut out = generic_groups(r, s, pages, (lsm, vista, philips), false);
    // levels are found on the series as they are, then everything is squeezed
    pyramidize(&mut out, false);
    squeeze_all(&mut out);
    if out.is_empty() { None } else { Some(out) }
}

/// The groups of `series_generic` (and `series_geotiff`), as series before levels are
/// found and before squeezing: every page and SubIFD by its key, skipped when it has
/// no data (`geo`: when it has no shape).
pub(super) fn generic_groups(r: &Reader, s: &TiffStructure, pages: &[Page], flags: (bool, bool, bool), geo: bool)
    -> Vec<Series> {
    let (lsm, vista, philips) = flags;
    {
        {
            let mut all: Vec<Pg> = Vec::new();
            for (k, ifd) in s.ifds.iter().enumerate() {
                all.push(Pg { page: pages[k].clone(), ifd: ifd.clone(), subifd: false });
                for sub in &ifd.subifds {
                    if sub.offset < 8 {
                        continue;
                    }
                    all.push(Pg { page: page(r, sub, k, lsm, vista, philips), ifd: sub.clone(), subifd: true });
                }
            }
            let mut groups: Vec<(Vec<u64>, Vec<usize>)> = Vec::new();
            for (n, g) in all.iter().enumerate() {
                if (geo && g.page.shape.is_empty()) || (!geo && g.page.size() == 0) {
                    continue;
                }
                let key = g.page.key(&r.header);
                match groups.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, list)) => {
                        if !list.iter().any(|&m| all[m].ifd.offset == g.ifd.offset) {
                            list.push(n);
                        }
                    }
                    None => groups.push((key, vec![n])),
                }
            }
            groups.into_iter().map(|(_, list)| {
                let p = &all[list[0]].page;
                let mut shape: Vec<u64> = std::iter::once(list.len() as u64).chain(p.shape.iter().copied()).collect();
                let mut axes = format!("I{}", p.axes);
                if !axes.contains('S') {
                    shape.push(1);
                    axes.push('S');
                }
                Series { first_only: false, truncated: false, name: String::new(), kind: "generic", shape, axes, dtype: p.dtype,
                         pages: list.iter().map(|&m| Some(all[m].ifd.offset)).collect(), frames: Vec::new(),
                         levels: Vec::new(), subifd: all[list[0]].subifd, reduced: p.subfiletype & 1 == 1 }
            }).collect()
        }
    }
}

/// An ImageJ description's keys: integers, floats, booleans, else text (tifffile's
/// `imagej_description_metadata`, the keys the series needs).
fn imagej_meta(description: &str) -> std::collections::HashMap<String, String> {
    let mut out = std::collections::HashMap::new();
    for line in description.lines() {
        if let Some((k, v)) = line.split_once('=') {
            out.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    out
}

/// `series_imagej`: ImageJ's order is TZCYXS; a virtual hyperstack keeps every
/// image's pixels contiguous after the first page's.
fn imagej(r: &Reader, s: &TiffStructure, pages: &[Page], d1: &str) -> Option<Series> {
    let page = &pages[0];
    let desc = [page.description.as_str(), d1].into_iter()
        .find(|x| x.starts_with("ImageJ=") || x.starts_with("SCIFIO="))?;
    let meta = imagej_meta(desc);
    let int = |k: &str| -> i64 {
        meta.get(k).and_then(|v| {
            let t = v.trim_start_matches(['+']);
            t.parse::<i64>().ok()
        }).unwrap_or(1)
    };
    let order = meta.get("order").map(|s| s.to_lowercase()).unwrap_or_else(|| "czt".into());
    let (frames, slices, mut channels, mut images) = (int("frames"), int("slices"), int("channels"), int("images"));
    if images < 1 || frames < 1 || slices < 1 || channels < 1 {
        return None;
    }
    let separate = page.shaped[0] > 1;
    if channels == 1 || (separate && page.shaped[0] as i64 == channels) {
        images = frames * slices;
    } else if images == frames * slices && page.shaped[4] as i64 == channels {
        channels = 1;
    } else {
        images = frames * slices * channels;
    }
    let multipage = s.ifds.len() > 1;
    if images == 1 && multipage {
        images = s.ifds.len() as i64;
    }
    let nbytes = images as u64 * page.nbytes();
    let first_data = *page.dataoffsets.first()?;
    // not virtual when the pixels are not stored as read, or the next page comes first
    let virtual_ = if !page.is_final() || (images > 1 && multipage && first_data + nbytes > s.ifds[1].offset) {
        false
    } else if first_data + nbytes > r.len {
        return None;
    } else {
        true
    };
    // a virtual series' page k is the chain's page k where there is one (tifffile's
    // TiffPageSeries serves them so), its pixels contiguous after the first page's
    let mut list: Vec<Option<u64>> = if virtual_ {
        s.ifds.iter().take(images.max(1) as usize).map(|i| Some(i.offset)).collect()
    } else {
        s.ifds.iter().map(|i| Some(i.offset)).collect()
    };
    let missing = if virtual_ { 0 } else { images - list.len() as i64 };
    let (mut axes, mut shape): (String, Vec<u64>) = match order.as_str() {
        "czt" | "default" => ("TZC".into(), vec![frames as u64, slices as u64, channels as u64]),
        "ctz" => ("ZTC".into(), vec![slices as u64, frames as u64, channels as u64]),
        "zct" => ("TCZ".into(), vec![frames as u64, channels as u64, slices as u64]),
        "ztc" => ("CTZ".into(), vec![channels as u64, frames as u64, slices as u64]),
        "tcz" => ("ZCT".into(), vec![slices as u64, channels as u64, frames as u64]),
        "tzc" => ("CZT".into(), vec![channels as u64, slices as u64, frames as u64]),
        _ => ("TZC".into(), vec![frames as u64, slices as u64, channels as u64]),
    };
    let remain = images as u64 / shape.iter().product::<u64>().max(1);
    if remain > 1 {
        shape.insert(0, remain);
        axes.insert(0, 'I');
    }
    if separate {
        shape.pop();
        shape.extend(page.shape.iter().copied());
        axes.push_str(&page.axes[1..]);
    } else {
        shape.extend(page.shape.iter().copied());
        axes.push_str(page.axes);
    }
    if missing > 0 {
        let outer = shape[..shape.len() - page.shape.len()].iter().copied().find(|&i| i > 1).unwrap_or(1);
        if missing as u64 >= images as u64 / outer {
            return None;
        }
        list.extend(std::iter::repeat_n(None, missing as usize));
    }
    if !axes.contains('S') {
        shape.push(1);
        axes.push('S');
    }
    let (shape, axes) = squeeze(&shape, &axes);
    let truncated = virtual_ && !multipage && page.nbytes() != nbytes;
    Some(Series { first_only: virtual_, truncated, name: String::new(), kind: "imagej", shape, axes, dtype: page.dtype, pages: list, frames: Vec::new(), levels: Vec::new(),
                  subifd: false, reduced: page.subfiletype & 1 == 1 })
}
