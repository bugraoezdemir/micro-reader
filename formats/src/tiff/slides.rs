//! The whole-slide TIFF variants' rules (Workplan MR25, MR56): which series are images,
//! what they are called, and how the tiles of a Ventana BIF scan are placed. Ported
//! from micro-reader's `_tiff_variants.py`, whose docstring explains the choices:
//!
//! - Series kept follow Bio-Formats per format (Aperio SVS: no thumbnail; Ventana BIF:
//!   the overview and IFD 1; QPTIFF: all; Leica SCN and Philips: all), associated
//!   images named in lower case (`thumbnail`, `label`, `macro`, `probability`); a
//!   Leica SCN image that spans the whole slide is its `macro`.
//! - Ventana DP 200 BIF (Roche's BIF paper, v1.0): level 0 is a grid of tiles that
//!   overlap horizontally; each pair of neighbours' `TileJointInfo` gives the overlap,
//!   the right tile wins it. Lower levels are the stored grid downsampled, cut to the
//!   level-0 width halved per level. Unscanned tiles are `ScanWhitePoint`.
//! - iScan BIF (Coreo, HT): placed as OpenSlide 4.0.1 shows them: each area of interest
//!   a regular grid, tiles `tile size - mean overlap` apart (the mean weighted by the
//!   joints' confidence), areas on one canvas by their `Pos-X` / `Pos-Y`.
//!
//! What the paper does not cover is refused (`Unsupported`): a wrong placement must
//! not pass silently.

use crate::error::{Error, ErrorKind, Result};

/// One area of interest of a composed level (iScan BIF): its cells along y and x,
/// each (composed start, composed end, stored start).
#[derive(Debug, Clone, PartialEq)]
pub struct Area {
    pub rows: Vec<(i64, i64, i64)>,
    pub cols: Vec<(i64, i64, i64)>,
}

/// How one level is composed from the stored image (BIF): `width` of the composed
/// level; `band` rows at a time, each band made of `pieces` (composed x, stored x) --
/// a piece runs to the next one's composed x (the last to `width`); no pieces: the
/// stored image, cut to `width`. `fill`: the value of unscanned tiles. iScan BIF:
/// `height` and `areas` instead of pieces; pixels outside them are `fill` (the
/// TIFF's no-data value when None).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TileLayout {
    pub width: i64,
    pub band: i64,
    pub pieces: Vec<Vec<(i64, i64)>>,
    pub fill: Option<i64>,
    pub height: Option<i64>,
    pub areas: Vec<Area>,
}

fn unsupported(text: String) -> Error {
    Error::new(ErrorKind::Unsupported, text)
}

/// Python's `round` (halves to even), as `int(round(v))`.
fn round_even(v: f64) -> i64 {
    let r = v.round();
    if (v - v.trunc()).abs() == 0.5 && (r as i64) % 2 != 0 {
        (r - v.signum()) as i64
    } else {
        r as i64
    }
}

/// `v` rounded to the nearest integer, halves up.
fn nearest(v: f64) -> i64 {
    (v + 0.5).floor() as i64
}

fn ceil_div(a: i64, b: i64) -> i64 {
    -((-a).div_euclid(b))
}

/// Python's `int(text)` for an attribute (None: not an integer).
fn int_attr(e: roxmltree::Node, name: &str, default: i64) -> Result<i64> {
    match e.attribute(name) {
        None => Ok(default),
        Some(v) => crate::value::py_int(v).ok_or_else(|| unsupported(format!("an attribute that is not a number ({name}={v:?})"))),
    }
}

// -- Leica SCN -----------------------------------------------------------------------

/// SCN image name -> micro-reader's name for the images whose `view` spans the whole
/// `collection` (the slide): the first brightfield one is `macro` (OpenSlide's rule),
/// others `macro <illumination>`.
pub fn scn_macros(description: &str) -> Vec<(String, String)> {
    let Ok(doc) = roxmltree::Document::parse(description) else { return Vec::new() };
    let mut out: Vec<(String, String)> = Vec::new();
    for collection in doc.descendants().filter(|e| e.is_element() && e.tag_name().name() == "collection") {
        let size = (collection.attribute("sizeX"), collection.attribute("sizeY"));
        for image in collection.children().filter(|e| e.is_element() && e.tag_name().name() == "image") {
            let Some(view) = image.children().find(|e| e.is_element() && e.tag_name().name() == "view") else { continue };
            if (view.attribute("sizeX"), view.attribute("sizeY")) != size {
                continue;
            }
            let light = image.descendants().find(|e| e.is_element() && e.tag_name().name() == "illuminationSource")
                .and_then(|e| e.text()).unwrap_or("").trim().to_lowercase();
            let name = if (light.is_empty() || light == "brightfield") && !out.iter().any(|(_, v)| v == "macro") {
                "macro".to_string()
            } else {
                format!("macro {}", if light.is_empty() { "other" } else { &light })
            };
            // a dict: a later image of the same name replaces the earlier
            let key = image.attribute("name").unwrap_or("None").to_string();
            out.retain(|(k, _)| *k != key);
            out.push((key, name));
        }
    }
    out
}

// -- Ventana BIF -----------------------------------------------------------------------

const BIF_SCANNER: &str = "VENTANA DP 200";
const BIF_DIRECTIONS: [&str; 4] = ["LEFT", "RIGHT", "UP", "DOWN"];
const ISCAN_ENCODE_VERSION: &str = "2";
const ISCAN_DIRECTIONS: [&str; 2] = ["RIGHT", "UP"];

/// The XMP tag's text as micro-reader reads it: trailing NULs and spaces dropped.
pub fn xmp_text(raw: &[u8]) -> String {
    let text = String::from_utf8_lossy(raw).into_owned();
    text.trim_end_matches('\0').trim().to_string()
}

/// The pyramid levels' layouts of a BIF scan from its XMP (`xmp`, the base level's
/// tag text), the base keyframe's tile and image sizes and each level's description.
/// None: nothing to compose (the stored grid as it is). `where_`: the file, for messages.
pub fn bif_layouts(xmp: Option<&str>, tile: (i64, i64), image: (i64, i64), level_widths: &[i64],
                   level_descriptions: &[String], where_: &str) -> Result<Option<Vec<TileLayout>>> {
    let where_ = format!("{where_} (Ventana BIF)");
    let doc = xmp.and_then(|t| roxmltree::Document::parse(t).ok());
    let Some(doc) = doc.as_ref() else {
        return Err(unsupported(format!("{where_}: no EncodeInfo in the scan's XMP: tile placement unknown")));
    };
    let root = doc.root_element();
    if root.tag_name().name() != "EncodeInfo" || root.tag_name().namespace().is_some() {
        return Err(unsupported(format!("{where_}: no EncodeInfo in the scan's XMP: tile placement unknown")));
    }
    let iscan = child_path(root, &["SlideInfo", "iScan"]);
    if let Some(i) = iscan {
        if i.attribute("ScannerModel").is_none() {
            return iscan_layouts(root, i, tile, image, level_descriptions, &where_).map(Some);
        }
    }
    let (shifts, width, fill) = bif_shifts(root, iscan, tile, image, &where_)?;
    match shifts {
        None => Ok(fill.map(|f| level_widths.iter().map(|&w| TileLayout { width: w, fill: Some(f), ..Default::default() }).collect())),
        Some(shifts) => Ok(Some((0..level_widths.len()).map(|k| level_layout(&shifts, width, k as u32, tile.1, tile.0, fill)).collect())),
    }
}

/// `root.find("./a/b")`: the first child path of element names.
fn child_path<'a, 'i>(root: roxmltree::Node<'a, 'i>, names: &[&str]) -> Option<roxmltree::Node<'a, 'i>> {
    let mut at = root;
    for n in names {
        at = at.children().find(|e| e.is_element() && e.tag_name().name() == *n && e.tag_name().namespace().is_none())?;
    }
    Some(at)
}

fn elements<'a, 'i>(root: roxmltree::Node<'a, 'i>, name: &'static str) -> impl Iterator<Item = roxmltree::Node<'a, 'i>> {
    root.descendants().filter(move |e| e.is_element() && e.tag_name().name() == name && e.tag_name().namespace().is_none())
}

/// The `TileLayout` of pyramid level `k` (factor 2**k) from level 0's `shifts` (per
/// tile row, the pixels each tile column moves left).
pub fn level_layout(shifts: &[Vec<i64>], width: i64, k: u32, tw: i64, th: i64, fill: Option<i64>) -> TileLayout {
    let f = 1i64 << k;
    let band = (th / f).max(1);
    let mut rows = Vec::new();
    for b in 0..(shifts.len() as i64 * th / band) {
        let r = ((shifts.len() as i64) - 1).min((b * band * f) / th) as usize;
        let mut pieces: Vec<(i64, i64)> = Vec::new();
        for (c, &shift) in shifts[r].iter().enumerate() {
            let composed = round_even((c as i64 * tw - shift) as f64 / f as f64);
            let stored = round_even((c as i64 * tw) as f64 / f as f64);
            if pieces.last().is_some_and(|p| composed <= p.0) {
                pieces.pop();
            }
            pieces.push((composed, stored));
        }
        rows.push(pieces);
    }
    TileLayout { width: width >> k, band, pieces: rows, fill, ..Default::default() }
}

#[allow(clippy::type_complexity)]
fn bif_shifts(root: roxmltree::Node, iscan: Option<roxmltree::Node>, tile: (i64, i64), image: (i64, i64), where_: &str)
              -> Result<(Option<Vec<Vec<i64>>>, i64, Option<i64>)> {
    let ver = root.attribute("Ver").unwrap_or("0");
    if crate::value::py_int(ver).unwrap_or(0) < 2 {
        let shown = root.attribute("Ver").map(crate::text::repr).unwrap_or_else(|| "None".into());
        return Err(unsupported(format!(
            "{where_}: EncodeInfo version {shown}: tile placement is defined from version 2 (Roche BIF paper)")));
    }
    let model = iscan.and_then(|i| i.attribute("ScannerModel")).unwrap_or("");
    if model != BIF_SCANNER {
        return Err(unsupported(format!(
            "{where_}: scanner {}: the BIF paper defines tile placement for {BIF_SCANNER} files only", crate::text::repr(model))));
    }
    let fill = iscan.and_then(|i| i.attribute("ScanWhitePoint")).filter(|v| !v.is_empty())
        .and_then(crate::value::py_float).map(|v| v.trunc() as i64);
    let (th, tw) = tile;
    let (length, width) = image;
    let across = ceil_div(width, tw);
    let down = ceil_div(length, th);
    let mut origins = std::collections::HashMap::new();
    if let Some(node) = child_path(root, &["AoiOrigin"]) {
        for aoi in node.children().filter(|e| e.is_element() && e.tag_name().name().starts_with("AOI")) {
            let index = crate::value::py_int(&aoi.tag_name().name()[3..]).unwrap_or(0);
            origins.insert(index, (int_attr(aoi, "OriginX", 0)? / tw, int_attr(aoi, "OriginY", 0)? / th));
        }
    }
    let infos: Vec<_> = elements(root, "ImageInfo").filter(|e| e.attribute("AOIScanned").unwrap_or("1") == "1").collect();
    let mut shifts = vec![vec![0i64; across.max(0) as usize]; down.max(0) as usize];
    let mut any_overlap = false;
    for info in &infos {
        let rows = int_attr(*info, "NumRows", 0)?;
        let cols = int_attr(*info, "NumCols", 0)?;
        let (ox, oy) = origins.get(&int_attr(*info, "AOIIndex", 0)?).copied().unwrap_or((0, 0));
        if (int_attr(*info, "Width", tw)?, int_attr(*info, "Height", th)?) != (tw, th) {
            return Err(unsupported(format!("{where_}: AOI tiles of another size than the TIFF tiles")));
        }
        if ox + cols > across || oy + rows > down {
            return Err(unsupported(format!("{where_}: an AOI outside the tile grid")));
        }
        let place = |n: i64| -> (i64, i64) {
            let (from_bottom, k) = ((n - 1).div_euclid(cols), (n - 1).rem_euclid(cols));
            (rows - 1 - from_bottom, if from_bottom % 2 == 0 { k } else { cols - 1 - k })
        };
        let mut overlaps = vec![vec![0i64; cols.max(0) as usize]; rows.max(0) as usize];
        for joint in elements(*info, "TileJointInfo") {
            let direction = joint.attribute("Direction").unwrap_or("");
            if joint.attribute("FlagJoined") != Some("1") || joint.attribute("Confidence") != Some("100")
                || !BIF_DIRECTIONS.contains(&direction) {
                let attrs: Vec<String> = joint.attributes().map(|a| format!("{}: {}", crate::text::repr(a.name()), crate::text::repr(a.value()))).collect();
                return Err(unsupported(format!("{where_}: a tile joint the BIF paper does not define ({{{}}})", attrs.join(", "))));
            }
            let (r1, c1) = place(int_attr(joint, "Tile1", 0)?);
            let (r2, c2) = place(int_attr(joint, "Tile2", 0)?);
            if direction == "UP" || direction == "DOWN" {
                if int_attr(joint, "OverlapY", 0)? != 0 {
                    return Err(unsupported(format!("{where_}: vertical tile overlap")));
                }
                continue;
            }
            if r1 != r2 || (c1 - c2).abs() != 1 || int_attr(joint, "OverlapY", 0)? != 0 {
                return Err(unsupported(format!("{where_}: a horizontal joint of tiles that are not neighbours")));
            }
            if c2 < c1 {
                if int_attr(joint, "OverlapX", 0)? != 0 {
                    return Err(unsupported(format!("{where_}: an overlap won by the left tile")));
                }
                continue;
            }
            if let Some(row) = overlaps.get_mut(r1 as usize) {
                if let Some(v) = row.get_mut(c2 as usize) {
                    *v = int_attr(joint, "OverlapX", 0)?;
                }
            }
        }
        for r in 0..rows.max(0) as usize {
            let mut total = 0;
            for c in 0..cols.max(0) as usize {
                total += overlaps[r][c];
                shifts[oy as usize + r][ox as usize + c] = total;
            }
            any_overlap |= total != 0;
        }
    }
    if any_overlap && infos.len() > 1 {
        return Err(unsupported(format!("{where_}: several areas of interest with overlapping tiles")));
    }
    if !any_overlap {
        return Ok((None, width, fill));
    }
    let info = infos[0];
    let (ox, oy) = origins.get(&int_attr(info, "AOIIndex", 0)?).copied().unwrap_or((0, 0));
    let last = ox + int_attr(info, "NumCols", 0)? - 1;
    let rows = int_attr(info, "NumRows", 0)?;
    let mut ends: Vec<i64> = (oy..oy + rows).map(|r| (last * tw - shifts[r as usize][last as usize]) + tw).collect();
    ends.sort_unstable();
    ends.dedup();
    if ends.len() != 1 {
        return Err(unsupported(format!("{where_}: tile rows of different widths after the overlaps")));
    }
    let cut: Vec<Vec<i64>> = shifts.iter().map(|row| row[..(last + 1) as usize].to_vec()).collect();
    Ok((Some(cut), ends[0], fill))
}

fn iscan_layouts(root: roxmltree::Node, iscan: roxmltree::Node, tile: (i64, i64), image: (i64, i64),
                 levels: &[String], where_: &str) -> Result<Vec<TileLayout>> {
    if root.attribute("Ver") != Some(ISCAN_ENCODE_VERSION) {
        let shown = root.attribute("Ver").map(crate::text::repr).unwrap_or_else(|| "None".into());
        return Err(unsupported(format!(
            "{where_}: iScan EncodeInfo version {shown}: tile placement is checked on version {ISCAN_ENCODE_VERSION} only")));
    }
    let z = iscan.attribute("Z-layers").unwrap_or("1");
    if z != "1" && z != "1.0" {
        return Err(unsupported(format!("{where_}: iScan scan of {z} focal planes: checked on single-plane scans only")));
    }
    let fill = iscan.attribute("ScanWhitePoint").filter(|v| !v.is_empty()).and_then(crate::value::py_float).map(|v| v.trunc() as i64);
    let (th, tw) = tile;
    let (length, width) = image;
    let (across, down) = (ceil_div(width, tw), ceil_div(length, th));
    let mut origins = std::collections::HashMap::new();
    if let Some(node) = child_path(root, &["AoiOrigin"]) {
        for aoi in node.children().filter(|e| e.is_element()) {
            let tag = aoi.tag_name().name();
            if !(tag.starts_with("AOI") && !tag[3..].is_empty() && tag[3..].bytes().all(|b| b.is_ascii_digit())) {
                continue;
            }
            let (ox, oy) = (int_attr(aoi, "OriginX", 0)?, int_attr(aoi, "OriginY", 0)?);
            if ox % tw != 0 || oy % th != 0 {
                return Err(unsupported(format!("{where_}: an area of interest starts inside a tile ({tag} at {ox}, {oy})")));
            }
            origins.insert(crate::value::py_int(&tag[3..]).unwrap_or(0), (ox / tw, oy / th));
        }
    }
    let mut weight = [0.0f64; 2];
    let mut overlap = [0.0f64; 2];
    let mut areas = Vec::new();
    for (n, info) in elements(root, "ImageInfo").enumerate() {
        for joint in elements(info, "TileJointInfo") {
            let direction = joint.attribute("Direction").unwrap_or("");
            let Some(d) = ISCAN_DIRECTIONS.iter().position(|x| *x == direction) else {
                let shown = joint.attribute("Direction").map(crate::text::repr).unwrap_or_else(|| "None".into());
                return Err(unsupported(format!(
                    "{where_}: an iScan tile joint of direction {shown}: tile placement is checked on {} joints only",
                    ISCAN_DIRECTIONS.join(" / "))));
            };
            let w = crate::value::py_float(joint.attribute("Confidence").unwrap_or("0"));
            let o = crate::value::py_float(joint.attribute(if direction == "RIGHT" { "OverlapX" } else { "OverlapY" }).unwrap_or("0"));
            let (Some(w), Some(o)) = (w, o) else {
                let attrs: Vec<String> = joint.attributes().map(|a| format!("{}: {}", crate::text::repr(a.name()), crate::text::repr(a.value()))).collect();
                return Err(unsupported(format!("{where_}: a tile joint that does not parse ({{{}}})", attrs.join(", "))));
            };
            weight[d] += w;
            overlap[d] += w * o;
        }
        if info.attribute("AOIScanned").unwrap_or("1") == "1" {
            areas.push((int_attr(info, "AOIIndex", n as i64)?, info));
        }
    }
    if areas.is_empty() {
        return Err(unsupported(format!("{where_}: no scanned area of interest")));
    }
    let mut placed = Vec::new();
    for (index, info) in &areas {
        let (rows, cols) = (int_attr(*info, "NumRows", 0)?, int_attr(*info, "NumCols", 0)?);
        if rows < 1 || cols < 1 {
            return Err(unsupported(format!("{where_}: an area of interest of {rows} x {cols} tiles")));
        }
        if (int_attr(*info, "Width", tw)?, int_attr(*info, "Height", th)?) != (tw, th) {
            return Err(unsupported(format!("{where_}: AOI tiles of another size than the TIFF tiles")));
        }
        let Some(&(oc, orow)) = origins.get(index) else {
            return Err(unsupported(format!("{where_}: no AoiOrigin for area of interest {index}")));
        };
        if oc + cols > across || orow + rows > down {
            return Err(unsupported(format!("{where_}: an AOI outside the tile grid")));
        }
        let (Some(px), Some(py)) = (info.attribute("Pos-X"), info.attribute("Pos-Y")) else {
            return Err(unsupported(format!("{where_}: an area of interest without Pos-X / Pos-Y")));
        };
        let px = crate::value::py_int(px).ok_or_else(|| unsupported(format!("{where_}: Pos-X {px:?}")))?;
        let py = crate::value::py_int(py).ok_or_else(|| unsupported(format!("{where_}: Pos-Y {py:?}")))?;
        placed.push((px, py, rows, cols, oc, orow));
    }
    let mut mean = [0.0f64; 2];
    for (d, (name, size, many)) in [("RIGHT", tw, placed.iter().any(|p| p.3 > 1)),
                                     ("UP", th, placed.iter().any(|p| p.2 > 1))].into_iter().enumerate() {
        if weight[d] == 0.0 {
            if many {
                return Err(unsupported(format!("{where_}: no {name} tile joint with a confidence: the tile overlap is unknown")));
            }
            continue;
        }
        mean[d] = overlap[d] / weight[d];
        if !(0.0 <= mean[d] && mean[d] < size as f64) {
            return Err(unsupported(format!("{where_}: mean {name} tile overlap {:.3} px: not within a tile", mean[d])));
        }
    }
    let (mx, my) = (mean[0], mean[1]);
    let sized: Vec<(i64, i64, i64, i64)> = placed.iter().map(|&(px, py, rows, cols, _, _)| {
        (px, py, (cols as f64 * tw as f64 - (cols - 1) as f64 * mx).ceil() as i64,
         (rows as f64 * th as f64 - (rows - 1) as f64 * my).ceil() as i64)
    }).collect();
    let left = sized.iter().map(|s| s.0).min().unwrap_or(0);
    let top = sized.iter().map(|s| s.1 + s.3).max().unwrap_or(0);
    let width = sized.iter().map(|s| s.0 + s.2).max().unwrap_or(0) - left;
    let height = top - sized.iter().map(|s| s.1).min().unwrap_or(0);
    let boxes: Vec<(i64, i64, i64, i64)> = sized.iter().map(|&(px, py, w, h)| (px - left, top - py - h, w, h)).collect();
    for a in 0..boxes.len() {
        for b in 0..a {
            let ((xa, ya, wa, ha), (xb, yb, wb, hb)) = (boxes[a], boxes[b]);
            if xa < xb + wb && xb < xa + wa && ya < yb + hb && yb < ya + ha {
                return Err(unsupported(format!("{where_}: areas of interest that overlap: which one shows is unknown")));
            }
        }
    }
    let mut out = Vec::new();
    for (k, description) in levels.iter().enumerate() {
        if let Some(rest) = description.strip_prefix("level=") {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty() && digits.parse::<usize>().ok() != Some(k) {
                return Err(unsupported(format!("{where_}: pyramid level {k} described as {}", crate::text::repr(description))));
            }
        }
        let f = 1i64 << k;
        let level_areas = boxes.iter().zip(&placed).map(|(&(x, y, _, _), &(_, _, rows, cols, oc, orow))| Area {
            rows: cells(y, rows, th, my, orow, f),
            cols: cells(x, cols, tw, mx, oc, f),
        }).collect();
        out.push(TileLayout { width: ceil_div(width, f), height: Some(ceil_div(height, f)), fill, areas: level_areas, ..Default::default() });
    }
    Ok(out)
}

/// Along one axis of an area of `n` tiles of `size` whose first tile is at `offset` of
/// the canvas (level 0) and is stored tile `first`: each tile's (composed start,
/// composed end, stored start) at the level of factor `f`.
fn cells(offset: i64, n: i64, size: i64, overlap: f64, first: i64, f: i64) -> Vec<(i64, i64, i64)> {
    let starts: Vec<i64> = (0..n).map(|i| nearest((offset as f64 + i as f64 * (size as f64 - overlap)) / f as f64)).collect();
    let stored: Vec<i64> = (0..=n).map(|i| nearest(((first + i) * size) as f64 / f as f64)).collect();
    let mut out = Vec::new();
    for i in 0..n as usize {
        let end = if i + 1 < n as usize { starts[i + 1] } else { starts[i] + stored[i + 1] - stored[i] };
        if end > starts[i] {
            out.push((starts[i], end, stored[i]));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_rounding() {
        assert_eq!(round_even(2.5), 2);
        assert_eq!(round_even(3.5), 4);
        assert_eq!(round_even(-2.5), -2);
        assert_eq!(round_even(1.4), 1);
        assert_eq!(nearest(2.5), 3);
    }

    #[test]
    fn a_level_drops_the_overlaps_scaled() {
        // two tile rows of 3 columns of 10 x 8, the second column moved 2 left
        let shifts = vec![vec![0, 2, 2], vec![0, 2, 2]];
        let l0 = level_layout(&shifts, 26, 0, 10, 8, None);
        assert_eq!(l0.band, 8);
        assert_eq!(l0.pieces[0], vec![(0, 0), (8, 10), (18, 20)]);
        let l1 = level_layout(&shifts, 26, 1, 10, 8, Some(255));
        assert_eq!((l1.width, l1.band, l1.fill), (13, 4, Some(255)));
        assert_eq!(l1.pieces[0], vec![(0, 0), (4, 5), (9, 10)]);
    }

    #[test]
    fn scn_macro_names() {
        let xml = r#"<scn><collection sizeX="10" sizeY="20"><image name="a"><view sizeX="10" sizeY="20"/></image>
            <image name="b"><view sizeX="5" sizeY="5"/></image>
            <image name="c"><view sizeX="10" sizeY="20"/><illuminationSource>fluorescence</illuminationSource></image></collection></scn>"#;
        assert_eq!(scn_macros(xml), vec![("a".to_string(), "macro".to_string()), ("c".to_string(), "macro fluorescence".to_string())]);
    }
}
