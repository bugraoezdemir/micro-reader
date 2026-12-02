//! FluoView multi-area tiling sets: the `.omp2info` index (XML root `matl:properties`),
//! as micro-reader's Python reader (backends/omp2info.py) reads it with ElementTree: the
//! overview map's file, per `matl:group` its areas (file, xIndex, yIndex) and its
//! `matl:areaInfo`, and the stage overlap. Values are the texts as written; the backend
//! turns them into numbers (and names what is missing).

use crate::error::{Error, ErrorKind, Result};

pub const MATL: &str = "http://www.olympus.co.jp/hpf/protocol/matl/model/matl";

#[derive(Debug, Clone, Default)]
pub struct Group {
    /// per area: its image file (stripped; "" without one), xIndex and yIndex texts
    pub areas: Vec<(String, Option<String>, Option<String>)>,
    /// areaLeft, areaTop, areaWidth, areaHeight texts (None without the element)
    pub info: Option<[Option<String>; 4]>,
}

#[derive(Debug, Clone, Default)]
pub struct Index {
    pub map: Option<String>,
    pub groups: Vec<Group>,
    pub overlap: Option<String>,
}

fn is(n: &roxmltree::Node, name: &str) -> bool {
    n.is_element() && n.tag_name().name() == name && n.tag_name().namespace() == Some(MATL)
}

fn child<'a, 'i>(n: roxmltree::Node<'a, 'i>, name: &str) -> Option<roxmltree::Node<'a, 'i>> {
    n.children().find(|c| is(c, name))
}

/// ElementTree's findtext: the first direct child's text ("" when it has none), or None.
fn findtext(n: roxmltree::Node, name: &str) -> Option<String> {
    child(n, name).map(|c| c.text().unwrap_or("").to_string())
}

pub fn read(data: &[u8]) -> Result<Index> {
    let text = if data.starts_with(&[0xFF, 0xFE]) {
        let units: Vec<u16> = data[2..].as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        String::from_utf16_lossy(&units)
    } else {
        String::from_utf8_lossy(data.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(data)).into_owned()
    };
    let opt = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
    let doc = roxmltree::Document::parse_with_options(&text, opt)
        .map_err(|e| Error::new(ErrorKind::Malformed, format!("not readable XML ({e})")))?;
    let root = doc.root_element();
    let mut out = Index {
        map: child(root, "map").and_then(|m| findtext(m, "image")).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
        overlap: child(root, "stage").and_then(|s| findtext(s, "overlap")),
        ..Default::default()
    };
    for g in root.descendants().filter(|n| is(n, "group")) {
        let info = child(g, "areaInfo").map(|i| ["areaLeft", "areaTop", "areaWidth", "areaHeight"].map(|k| findtext(i, k)));
        let areas = g.children().filter(|c| is(c, "area"))
            .map(|a| (findtext(a, "image").unwrap_or_default().trim().to_string(), findtext(a, "xIndex"), findtext(a, "yIndex")))
            .collect();
        out.groups.push(Group { areas, info });
    }
    Ok(out)
}

/// One tile of the set: its file name, its place on the grid, the nominal position of its
/// first pixel's corner (x, y, nm), and the file found in the folder (any letter case).
#[derive(Debug, Clone)]
pub struct Tile {
    pub name: String,
    pub x_index: i64,
    pub y_index: i64,
    pub corner: (f64, f64),
    pub found: Option<std::path::PathBuf>,
}

/// The tiling set (decision MR-17): per group its tiles and grid steps (areaWidth and
/// areaHeight times the share of an area a step covers, `1 - overlap / 200`).
#[derive(Debug, Clone)]
pub struct Set {
    pub map: Option<String>,
    /// per group: tiles, (step x, step y) in nm
    pub groups: Vec<(Vec<Tile>, (f64, f64))>,
    pub missing: Vec<String>,
}

fn number_of(text: &Option<String>, tag: &str, at: &str) -> Result<f64> {
    let t = text.as_deref();
    t.and_then(|s| s.trim().parse::<f64>().ok()).ok_or_else(|| {
        let shown = t.map(|s| format!("'{s}'")).unwrap_or_else(|| "None".into());
        Error::new(ErrorKind::Malformed, format!("{at}: no number in matl:{tag} ({shown})"))
    })
}

/// `_parts.find`: `name` in `folder` -- the exact name, else the one entry that differs
/// only in letter case (spelled as the folder spells it); None for none or several.
pub fn find_in(folder: &std::path::Path, name: &str) -> Option<std::path::PathBuf> {
    let Ok(rd) = std::fs::read_dir(folder) else {
        let exact = folder.join(name);
        return exact.exists().then_some(exact);
    };
    let entries: Vec<String> = rd.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    if entries.iter().any(|e| e == name) {
        return Some(folder.join(name));
    }
    let lower = name.to_lowercase();
    let matches: Vec<&String> = entries.iter().filter(|e| e.to_lowercase() == lower).collect();
    (matches.len() == 1).then(|| folder.join(matches[0]))
}

/// A group's areas: (file, xIndex, yIndex).
type Areas = Vec<(String, i64, i64)>;

/// `_TilingFile._build`'s set from the `.omp2info` at `path`.
pub fn set(path: &std::path::Path) -> Result<Set> {
    let quoted = format!("'{}'", path.to_string_lossy().replace('\\', "\\\\"));
    let data = std::fs::read(path)?;
    let ix = read(&data).map_err(|e| Error::new(ErrorKind::Malformed, format!("{quoted}: {}", e.message)))?;
    let at = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut groups: Vec<(Areas, [f64; 4])> = Vec::new();
    for g in &ix.groups {
        let areas: Vec<(String, i64, i64)> = g.areas.iter().map(|(n, x, y)| {
            Ok((n.clone(), number_of(x, "xIndex", &at)? as i64, number_of(y, "yIndex", &at)? as i64))
        }).collect::<Result<_>>()?;
        if let Some(info) = &g.info {
            if !areas.is_empty() {
                let keys = ["areaLeft", "areaTop", "areaWidth", "areaHeight"];
                let mut v = [0f64; 4];
                for k in 0..4 {
                    v[k] = number_of(&info[k], keys[k], &at)?;
                }
                groups.push((areas, v));
            }
        }
    }
    if groups.is_empty() {
        return Err(Error::new(ErrorKind::Malformed, format!("{quoted}: the protocol lists no tiled area")));
    }
    let share = match ix.overlap.as_deref().filter(|s| !s.is_empty()) {
        None => 1.0,
        Some(s) => 1.0 - s.trim().parse::<f64>().map_err(|_| Error::new(ErrorKind::Malformed, format!("{quoted}: no number in matl:overlap ('{s}')")))? / 200.0,
    };
    let folder = std::path::absolute(path).ok().and_then(|p| p.parent().map(|f| f.to_path_buf())).unwrap_or_default();
    let mut missing = Vec::new();
    let mut out = Vec::new();
    for (areas, [left, top, width, height]) in groups {
        let tiles = areas.into_iter().map(|(name, xi, yi)| {
            let found = if name.is_empty() { None } else { find_in(&folder, &name) };
            if found.is_none() {
                missing.push(name.clone());
            }
            Tile { corner: (left + xi as f64 * width * share, top + yi as f64 * height * share), name, x_index: xi, y_index: yi, found }
        }).collect();
        out.push((tiles, (width * share, height * share)));
    }
    Ok(Set { map: ix.map, groups: out, missing })
}
