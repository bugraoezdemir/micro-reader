//! The rules of PerkinElmer / Revvity Columbus exports (the Python backend `columbus` is
//! the reference and its docstring the rules; Workplan MR56 / MR19): which files belong
//! to an image index (`owner`: the measurement index, whose `Native XML` reference names
//! the image index; the index as CSV; the plane TIFFs; a folder holding either), the
//! cheap name tests and the sniff. The plate itself is read as a Harmony index.

use std::path::{Path, PathBuf};

use crate::parts::{normpath, Owned, Part};

pub const IMAGE_INDEX: &str = "imageindex.columbusidx.xml";
pub const MEASUREMENT_INDEX: &str = "measurementindex.columbusidx.xml";
pub const SUFFIXES: [&str; 2] = [".columbusidx.xml", ".columbusidx.csv"];
const NAMESPACE: &[u8] = b"http://www.perkinelmer.com/Columbus";

/// `may_index`: the image index's name.
pub fn may_index(name: &str) -> bool {
    name.to_lowercase() == IMAGE_INDEX
}

/// `may_own`: Columbus's other index files may be parts.
pub fn may_own(name: &str) -> bool {
    let l = name.to_lowercase();
    SUFFIXES.iter().any(|s| l.ends_with(s))
}

/// `sniff`: Harmony's `EvaluationInputData` in Columbus's namespace.
pub fn sniff(head: &[u8]) -> bool {
    let has = |w: &[u8]| head.windows(w.len()).any(|x| x == w);
    has(b"EvaluationInputData") && has(NAMESPACE)
}

/// `_named`: the file in `folder` whose name is `lower` in any letter case.
fn named(folder: &Path, lower: &str) -> Option<PathBuf> {
    std::fs::read_dir(folder).ok()?.flatten()
        .find(|e| e.file_type().is_ok_and(|t| t.is_file() || (t.is_symlink() && e.path().is_file()))
              && e.file_name().to_string_lossy().to_lowercase() == lower)
        .map(|e| e.path())
}

/// The file's text as ElementTree decodes it (a UTF-16 byte order mark, else UTF-8).
fn decode(data: &[u8]) -> String {
    if data.starts_with(&[0xFF, 0xFE]) {
        let units: Vec<u16> = data[2..].as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        return String::from_utf16_lossy(&units);
    }
    String::from_utf8_lossy(data.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(data)).into_owned()
}

/// `_referenced`: (the image index `measurement` names, as found; as expected): its
/// `Native XML` reference, relative to it, else the image index beside it.
fn referenced(measurement: &Path) -> (Option<PathBuf>, PathBuf) {
    let folder = crate::parts::abs_dirname(measurement);
    let mut expected: Option<PathBuf> = None;
    if let Ok(raw) = std::fs::read(measurement) {
        let text = decode(&raw);
        let opt = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
        if let Ok(doc) = roxmltree::Document::parse_with_options(&text, opt) {
            // `root.iter()`: every element in document order; a namespaced `Reference`
            let found = doc.descendants().find(|n| {
                n.is_element() && n.tag_name().namespace().is_some() && n.tag_name().name() == "Reference"
                    && n.attribute("Format") == Some("Native XML") && n.text().is_some_and(|t| !t.is_empty())
            });
            if let Some(r) = found {
                let rel = r.text().unwrap_or("").trim();
                let e = normpath(&folder.join(rel));
                if e.is_file() {
                    return (Some(e.clone()), e);
                }
                expected = Some(e);
            }
        }
    }
    let beside = named(&folder, IMAGE_INDEX);
    let shown = beside.clone().or(expected).unwrap_or_else(|| folder.join("ImageIndex.ColumbusIDX.xml"));
    (beside, shown)
}

/// `PLANE_NAME`: `\d+-\d+(?:-\d+)?\.tiff?` (the name in lower case).
fn plane_name(lower: &str) -> bool {
    let stem = lower.strip_suffix(".tiff").or_else(|| lower.strip_suffix(".tif"));
    let Some(stem) = stem else { return false };
    let parts: Vec<&str> = stem.split('-').collect();
    (2..=3).contains(&parts.len()) && parts.iter().all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

fn part(main: Option<PathBuf>, expected: PathBuf) -> Part {
    Part { main, expected, standalone: false, member: false, hint: String::new() }
}

/// `owner`: `MeasurementIndex.ColumbusIDX.xml`, `ImageIndex.ColumbusIDX.csv`, the plane
/// TIFFs and a folder holding an index are parts of the image index.
pub fn owner(path: &Path) -> Owned {
    let none = Vec::new();
    if path.is_dir() {
        if let Some(index) = named(path, IMAGE_INDEX) {
            return (Some(Part::of(index)), none);
        }
        let Some(measurement) = named(path, MEASUREMENT_INDEX) else { return (None, none) };
        let (main, expected) = referenced(&measurement);
        return (Some(part(main, expected)), none);
    }
    let name = crate::parts::basename(path).to_lowercase();
    if name == MEASUREMENT_INDEX {
        let (main, expected) = referenced(path);
        return (Some(part(main, expected)), none);
    }
    if name.ends_with(".columbusidx.csv") {
        let index = named(&crate::parts::abs_dirname(path), IMAGE_INDEX);
        let text = path.to_string_lossy();
        let shown = index.clone().unwrap_or_else(|| PathBuf::from(format!("{}.xml", &text[..text.len() - 4])));
        return (Some(part(index, shown)), none);
    }
    if plane_name(&name) {
        let index = crate::parts::abs_dirname(path).join("ImageIndex.ColumbusIDX.xml");
        return (index.is_file().then(|| Part { member: true, ..Part::of(index) }), none);
    }
    (None, none)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert!(plane_name("12345-678.tif") && plane_name("1-2-3.tiff"));
        assert!(!plane_name("1-2-3-4.tif") && !plane_name("a-2.tif") && !plane_name("-2.tif") && !plane_name("12.tif"));
        assert!(may_own("x.ColumbusIDX.csv") && may_index("ImageIndex.ColumbusIDX.xml"));
    }
}
