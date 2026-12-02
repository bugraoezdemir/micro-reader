//! OME-TIFF series (Workplan MR25, stage 2b), as tifffile's `series_ome` finds
//! them: per Image's Pixels the shape in DimensionOrder, the pages its TiffData
//! elements place (in this file or in the files their UUIDs name), samples per
//! pixel, modulo axes, and pyramid levels from SubIFDs.
//!
//! Only the series' structure (shape, axes, dtype, pages, levels) is ported here;
//! the coordinates and attributes tifffile adds come from the OME-XML parser the
//! reader shares with the plates (RP5).

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use roxmltree::{Document, Node};

use super::page::{page, Page};
use super::series::{has, squeeze, Series};
use super::structure::{self, Reader, TiffStructure};

/// tifffile's TIFF.AXES_CODES for a modulo Type.
fn axis_code(name: &str) -> char {
    match name.to_lowercase().as_str() {
        "width" => 'X',
        "height" => 'Y',
        "depth" | "z" => 'Z',
        "sample" => 'S',
        "sequence" => 'I',
        "time" => 'T',
        "channel" => 'C',
        "angle" => 'A',
        "phase" => 'P',
        "tile" | "position" => 'R',
        "lifetime" => 'H',
        "lambda" => 'E',
        "exposure" => 'L',
        "event" => 'V',
        "mosaic" => 'M',
        "column" => 'J',
        "row" => 'K',
        _ => 'Q',
    }
}

/// The local name ends with `s` (tifffile's `tag.endswith(s)` on "{ns}name").
fn ends(n: &Node, s: &str) -> bool {
    n.is_element() && n.tag_name().name().ends_with(s)
}

fn uuid_key(text: Option<&str>) -> Option<String> {
    text.map(|t| t.trim().to_lowercase())
}

/// Python's int() of an attribute: surrounding spaces allowed, a sign, digits.
fn int(s: &str) -> Option<i64> {
    let t = s.trim().replace('_', "");
    t.parse::<i64>().ok()
}

/// A TIFF file of the series: the opened file (0 is the file itself).
struct OmeFile {
    name: String,
    file: File,
    len: u64,
    st: TiffStructure,
    lsm: bool,
    vista: bool,
    philips: bool,
}

impl OmeFile {
    fn open(path: &Path) -> crate::error::Result<OmeFile> {
        let st = structure::open(path)?;
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut f = OmeFile {
            name: path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            file, len, st, lsm: false, vista: false, philips: false,
        };
        if let Some(i0) = f.st.ifds.first() {
            let r = Reader::new(&f.file, f.len, f.st.header);
            let p0 = page(&r, i0, 0, false, false, false);
            f.lsm = has(i0, 34412);
            f.vista = p0.software == "ISS Vista";
            f.philips = p0.software.starts_with("Philips DP") && p0.description.trim_end().ends_with("</DataObject>");
        }
        Ok(f)
    }

    fn reader(&self) -> Reader<'_> {
        Reader::new(&self.file, self.len, self.st.header)
    }

    fn page(&self, k: usize) -> Page {
        page(&self.reader(), &self.st.ifds[k], k, self.lsm, self.vista, self.philips)
    }

    fn subifds(&self, k: usize) -> Option<Vec<u64>> {
        let r = self.reader();
        self.st.ifds[k].tags.iter().find(|t| t.code == 330).map(|t| r.uints(t).unwrap_or_default())
    }
}

/// A page of a series: (file, index in that file's IFD chain).
type PageRef = (usize, usize);

/// A series found, with its pages, keyframe and the keyframe's SubIFD offsets.
type Found = (Series, Vec<Option<PageRef>>, PageRef, Vec<u64>);

/// `series_ome`. Ok(None): tifffile finds no OME series (it falls back); Err:
/// tifffile raises.
pub fn ome(path: &Path, omexml: &str) -> Result<Option<Vec<Series>>, String> {
    let Ok(doc) = Document::parse_with_options(omexml, roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() })
    else { return Ok(None) };
    let root = doc.root_element();
    let main = OmeFile::open(path).map_err(|e| e.to_string())?;
    let dirname: PathBuf = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let realdir = std::fs::canonicalize(&dirname).unwrap_or(dirname.clone());
    let own = main.name.to_lowercase();
    let mut files: Vec<OmeFile> = vec![main];
    let mut root_uuid = uuid_key(root.attribute("UUID"));
    let mut by_uuid: HashMap<Option<String>, usize> = HashMap::from([(root_uuid.clone(), 0)]);
    let mut size: i64 = -1;
    let mut is_pyramidal = false;
    let mut series: Vec<Found> = Vec::new();

    // modulo axes from StructuredAnnotations: annotation ID -> [(axis, new axis, size)]
    let mut modulo: HashMap<String, Vec<(char, char, u64)>> = HashMap::new();
    for el in root.children().filter(|n| ends(n, "StructuredAnnotations")) {
        for annot in el.children().filter(|n| n.is_element()) {
            if !annot.attribute("Namespace").unwrap_or("").ends_with("modulo") {
                continue;
            }
            let Some(id) = annot.attribute("ID") else { continue };
            let mut m: Vec<(char, char, u64)> = Vec::new();
            for along in annot.descendants().filter(|n| n.is_element()) {
                let tag = along.tag_name().name();
                let Some(axis) = tag.chars().last() else { continue };
                if !tag[..tag.len() - axis.len_utf8()].ends_with("Along") {
                    continue;
                }
                let newaxis = axis_code(along.attribute("Type").unwrap_or("other"));
                let labels: Option<i64> = if along.attribute("Start").is_some() {
                    let f = |k: &str, d: Option<f64>| -> Option<f64> {
                        along.attribute(k).map(|v| v.trim().parse::<f64>().ok()).unwrap_or(d)
                    };
                    match (f("Step", Some(1.0)), f("Start", None), f("End", None)) {
                        (Some(step), Some(start), Some(end)) if step != 0.0 => {
                            Some(((end - start) / step).round_ties_even() as i64 + 1)
                        }
                        _ => None,
                    }
                } else {
                    Some(along.children().filter(|n| ends(n, "Label")).count() as i64)
                };
                if let Some(n) = labels.filter(|&n| n > 0) {
                    m.retain(|(a, _, _)| *a != axis);
                    m.push((axis, newaxis, n as u64));
                }
            }
            modulo.insert(id.to_string(), m);
        }
    }

    for element in root.children().filter(|n| n.is_element()) {
        if ends(&element, "BinaryOnly") {
            break;
        }
        if !ends(&element, "Image") {
            continue;
        }
        let annotationref = element.children()
            .find(|a| ends(a, "AnnotationRef") && a.attribute("ID").is_some_and(|i| modulo.contains_key(i)))
            .and_then(|a| a.attribute("ID")).map(str::to_string);
        let name = element.attribute("Name").unwrap_or("").to_string();
        for pixels in element.children().filter(|n| ends(n, "Pixels")) {
            let Some(order) = pixels.attribute("DimensionOrder") else { continue };
            let mut axes: String = order.chars().rev().collect();
            let Some(mut shape) = axes.chars()
                .map(|a| pixels.attribute(format!("Size{a}").as_str()).and_then(int).map(|v| v as u64))
                .collect::<Option<Vec<u64>>>() else { continue };
            let mut ifds: Vec<Option<PageRef>> = Vec::new();
            let mut spp: u64 = 1;
            let mut first = true;
            for data in pixels.children().filter(|n| n.is_element()) {
                if ends(&data, "Channel") {
                    let s = data.attribute("SamplesPerPixel");
                    if first {
                        first = false;
                        if let Some(v) = s {
                            spp = int(v).ok_or("invalid SamplesPerPixel")? as u64;
                        }
                        if spp > 1 {
                            for (i, a) in axes.chars().enumerate() {
                                if a == 'C' {
                                    shape[i] /= spp;
                                }
                            }
                        }
                    } else if s.map(|v| int(v).ok_or("invalid SamplesPerPixel")).transpose()?.unwrap_or(1) as u64 != spp {
                        return Err("OME series cannot handle differing SamplesPerPixel".into());
                    }
                    continue;
                }
                if !ends(&data, "TiffData") {
                    continue;
                }
                let attr = |k: &str| data.attribute(k);
                let parsed = (|| -> Option<(usize, i64, usize)> {
                    let ifd_index = attr("IFD").map(int).unwrap_or(Some(0))?;
                    let mut num = attr("NumPlanes").map(int).unwrap_or(Some(if attr("IFD").is_some() { 1 } else { 0 }))?;
                    if let Some(v) = attr("PlaneCount") {
                        num = int(v)?;
                    }
                    let outer = &shape[..shape.len() - 2];
                    let mut idx: i64 = 0;
                    for (a, &n) in axes.chars().take(axes.len() - 2).zip(outer) {
                        let i = attr(format!("First{a}").as_str()).map(int).unwrap_or(Some(0))?;
                        if i < 0 || i as u64 >= n {
                            return None;
                        }
                        idx = idx * n as i64 + i;
                    }
                    if ifd_index < 0 {
                        return None;
                    }
                    Some((ifd_index as usize, num, idx as usize))
                })();
                let Some((ifd_index, num, idx)) = parsed else { continue };
                let place = |ifds: &mut Vec<Option<PageRef>>, fi: usize, chain: usize, size: &mut i64| {
                    *size = if num != 0 { num } else { chain as i64 };
                    let want = (*size + idx as i64).max(0) as usize;
                    if want > ifds.len() {
                        ifds.resize(want, None);
                    }
                    for i in 0..(*size).max(0) as usize {
                        if ifd_index + i >= chain {
                            break;
                        }
                        ifds[idx + i] = Some((fi, ifd_index + i));
                    }
                };
                let uuid = data.children().find(|u| ends(u, "UUID"));
                match uuid {
                    None => {
                        let chain = files[0].st.ifds.len();
                        place(&mut ifds, 0, chain, &mut size);
                    }
                    Some(u) => {
                        let text = uuid_key(u.text());
                        let filename = u.attribute("FileName").unwrap_or("");
                        if root_uuid.is_none() && text.is_some() && filename.to_lowercase() == own {
                            root_uuid = text.clone();
                            by_uuid.remove(&None);
                            by_uuid.insert(text.clone(), 0);
                        } else if !by_uuid.contains_key(&text) {
                            let opened = (|| -> Result<OmeFile, String> {
                                if filename.is_empty() {
                                    return Err("missing FileName".into());
                                }
                                let p = dirname.join(filename);
                                if !p.is_file() {
                                    return Err("not a regular file".into());
                                }
                                let mut f = OmeFile::open(&p).map_err(|e| e.to_string())?;
                                // the name as the UUID gives it: a path from this file's folder
                                f.name = filename.to_string();
                                let inside = std::fs::canonicalize(&p).is_ok_and(|c| c.starts_with(&realdir));
                                if !inside {
                                    let theirs = f.st.ifds.first().map(|_| f.page(0).description)
                                        .and_then(|d| Document::parse(&d).ok()
                                            .and_then(|x| uuid_key(x.root_element().attribute("UUID"))));
                                    if text.is_none() || theirs != text {
                                        return Err("UUID of file outside directory does not match".into());
                                    }
                                }
                                Ok(f)
                            })();
                            match opened {
                                Ok(f) => {
                                    files.push(f);
                                    by_uuid.insert(text.clone(), files.len() - 1);
                                }
                                Err(_) => {
                                    // the size of the previous file when NumPlanes and PlaneCount are not given
                                    if num != 0 {
                                        size = num;
                                    } else if size == -1 {
                                        continue;
                                    }
                                    let want = (size + idx as i64).max(0) as usize;
                                    if want > ifds.len() {
                                        ifds.resize(want, None);
                                    }
                                    continue;
                                }
                            }
                        }
                        let fi = by_uuid[&text];
                        let chain = files[fi].st.ifds.len();
                        place(&mut ifds, fi, chain, &mut size);
                    }
                }
            }
            if ifds.iter().all(Option::is_none) {
                continue;
            }
            // the keyframe: a file's first page among them, else the first page
            let key: PageRef = ifds.iter().flatten().copied().find(|&(_, k)| k == 0)
                .or_else(|| ifds.iter().flatten().copied().next()).unwrap();
            let kp = files[key.0].page(key.1);
            let key_subifds = files[key.0].subifds(key.1);
            if key_subifds.as_ref().is_some_and(|s| !s.is_empty()) {
                is_pyramidal = true;
            }
            if spp > 1 {
                if kp.planarconfig == 1 {
                    shape.push(spp);
                    axes.push('S');
                } else {
                    let n = shape.len();
                    shape.insert(n - 2, spp);
                    axes.insert(n - 2, 'S');
                }
            }
            if !axes.contains('S') {
                shape.push(1);
                axes.push('S');
            }
            let ks = kp.size();
            let want = shape.iter().product::<u64>().checked_div(ks).unwrap_or(1).max(1) as usize;
            ifds.resize(want, None);
            let (sq, _) = squeeze(&shape, &axes);
            let n = kp.shape.len();
            if sq.len() < n || kp.shape[..] != sq[sq.len() - n..] {
                continue;
            }
            if let Some(m) = annotationref.as_ref().and_then(|a| modulo.get(a)) {
                for &(axis, newaxis, size) in m {
                    let Some(i) = axes.find(axis) else { continue };
                    if shape[i] == size {
                        axes = axes.replacen(axis, &newaxis.to_string(), 1);
                    } else if shape[i] % size == 0 {
                        shape[i] /= size;
                        shape.insert(i + 1, size);
                        axes = axes.replacen(axis, &format!("{axis}{newaxis}"), 1);
                    }
                }
            }
            let multifile = ifds.iter().flatten().any(|&(f, _)| f != key.0);
            let s = Series {
                first_only: false, truncated: false, name: name.clone(), kind: "ome", shape, axes, dtype: kp.dtype,
                pages: ifds.iter().map(|p| p.map(|(f, k)| files[f].st.ifds[k].offset)).collect(),
                frames: if multifile || key.0 != 0 {
                    ifds.iter().map(|p| p.map(|(f, _)| (files[f].name.clone(), 0))).collect()
                } else {
                    Vec::new()
                },
                levels: Vec::new(), subifd: false, reduced: kp.subfiletype & 1 == 1,
            };
            series.push((s, ifds, key, key_subifds.unwrap_or_default()));
        }
    }
    if is_pyramidal {
        for (s, ifds, _, key_subs) in series.iter_mut() {
            if key_subs.is_empty() {
                continue;
            }
            let levels = key_subs.len();
            let mut level_pages: Vec<Vec<Option<u64>>> = vec![Vec::new(); levels];
            let mut level_keys: Vec<Option<(usize, u64)>> = vec![None; levels];
            for p in ifds.iter() {
                let subs = p.and_then(|(f, k)| files[f].subifds(k));
                let Some(subs) = subs else {
                    for l in level_pages.iter_mut() {
                        l.push(None);
                    }
                    continue;
                };
                let (f, _) = p.unwrap();
                for level in 0..levels {
                    match subs.get(level) {
                        Some(&o) if o >= 8 => {
                            if level_keys[level].is_none() {
                                level_keys[level] = Some((f, o));
                            }
                            level_pages[level].push(Some(o));
                        }
                        _ => level_pages[level].push(None),
                    }
                }
            }
            for (level, pages) in level_pages.into_iter().enumerate() {
                if pages.iter().all(Option::is_none) {
                    break;
                }
                let Some((f, o)) = level_keys[level] else { return Err("no keyframe found".into()) };
                let r = files[f].reader();
                let ifd = r.ifd(o).map_err(|e| e.to_string())?;
                let lk = page(&r, &ifd, 0, files[f].lsm, files[f].vista, files[f].philips);
                let mut shape = s.shape.clone();
                for (i, a) in s.axes.chars().enumerate() {
                    if a == 'X' {
                        shape[i] = lk.imagewidth;
                    } else if a == 'Y' {
                        shape[i] = lk.imagelength;
                    }
                }
                let (shape, axes) = squeeze(&shape, &s.axes);
                s.levels.push(Series { first_only: false, truncated: false, name: format!("Level {}", level + 1), kind: "ome", shape, axes, dtype: lk.dtype, pages, frames: Vec::new(),
                                       levels: Vec::new(), subifd: true, reduced: lk.subfiletype & 1 == 1 });
            }
            if s.name.is_empty() {
                s.name = "Baseline".into();
            }
        }
    }
    let out: Vec<Series> = series.into_iter().map(|(mut s, _, _, _)| {
        (s.shape, s.axes) = squeeze(&s.shape, &s.axes);
        s
    }).collect();
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_int() {
        assert_eq!(int(" 3 "), Some(3));
        assert_eq!(int("1_000"), Some(1000));
        assert_eq!(int("1.0"), None);
    }

    #[test]
    fn modulo_axis_codes() {
        assert_eq!(axis_code("lifetime"), 'H');
        assert_eq!(axis_code("other"), 'Q');
    }
}
