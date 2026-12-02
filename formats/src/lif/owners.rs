//! The Leica backend's owner rules and name tests (backends/lif.py `owner`, `may_own`,
//! `may_index`, `sniff`; Workplan MR19 / MR56): which files belong to which experiment.
//!
//! - A file of settings LAS X writes beside an image's data (`FrameProperties.xlif`,
//!   `IOManagerConfiguation.lof`) is a part of its experiment (the `.xlef` there or up to
//!   8 folders above; else the `.lof` the folder holds the frame properties of).
//! - An element of an experiment (an `.xlif` in a `Metadata` folder, or an `.xlif` /
//!   `.lof` beside such a folder holding its `.xlif`) is a member of the experiment.
//! - A `.lifext` and an `.xml` of a `.lif` are parts of the `.lif` (the `.lifext` a
//!   member, read alone with `multifile=False`).

use std::path::{Path, PathBuf};

use super::model::settings_file;
use crate::parts::{abs_dirname, basename, find, join, Owned, Part};

/// How many folders up from a file of settings its experiment's `.xlef` is looked for.
const EXPERIMENT_DEPTH: usize = 8;
/// The first bytes of a Leica XML text file -> its encoding (`XML_CODECS`).
const LIF_MAGIC: i32 = 0x70;
const STAR: u8 = 0x2A;

/// `os.path.splitext`: (stem, suffix), leading dots part of the stem.
fn splitext(name: &str) -> (&str, &str) {
    match name.rfind('.') {
        Some(k) if k > 0 && !name[..k].chars().all(|c| c == '.') => (&name[..k], &name[k..]),
        _ => (name, ""),
    }
}

/// `may_index`: XLEF, XLCF and XLIF files name the files their images come from.
pub fn may_index(name: &str) -> bool {
    let low = name.to_lowercase();
    (low.ends_with(".xlef") || low.ends_with(".xlcf") || low.ends_with(".xlif")) && !settings_file(name)
}

/// `may_own` without the folder listing: whether the name is a file of settings, and the
/// `.lif` (lower case) whose being in the folder makes it a part.
pub fn may_own(name: &str) -> (bool, Option<String>) {
    let low = name.to_lowercase();
    let (stem, suffix) = splitext(&low);
    let lif = (suffix == ".lifext" || suffix == ".xml").then(|| format!("{stem}.lif"));
    (settings_file(name), lif)
}

/// `_xml_codec` and the text it gives (decoding errors ignored).
fn xml_text(head: &[u8]) -> Option<String> {
    let utf16 = |b: &[u8], le: bool| -> String {
        let u: Vec<u16> = b.as_chunks::<2>().0.iter().map(|p| if le { u16::from_le_bytes(*p) } else { u16::from_be_bytes(*p) }).collect();
        char::decode_utf16(u).filter_map(|c| c.ok()).collect()
    };
    if let Some(rest) = head.strip_prefix(b"\xef\xbb\xbf") {
        return Some(String::from_utf8_lossy(rest).replace('\u{fffd}', ""));
    }
    if let Some(rest) = head.strip_prefix(b"\xff\xfe") {
        return Some(utf16(rest, true));
    }
    if let Some(rest) = head.strip_prefix(b"\xfe\xff") {
        return Some(utf16(rest, false));
    }
    if head.starts_with(b"<\x00") {
        return Some(utf16(head, true));
    }
    if head.starts_with(b"\x00<") {
        return Some(utf16(head, false));
    }
    if head.starts_with(b"<") {
        return Some(String::from_utf8_lossy(head).replace('\u{fffd}', ""));
    }
    None
}

/// `sniff`: a LIF / LOF / LIFEXT container, or Leica's XML (XLIF, XLEF, XLCF).
pub fn sniff(head: &[u8]) -> bool {
    if head.len() >= 13 && i32::from_le_bytes(head[0..4].try_into().unwrap()) == LIF_MAGIC && head[8] == STAR {
        return true;
    }
    xml_text(head).is_some_and(|t| t.contains("LMSDataContainerHeader"))
}

/// `_parts.only_file`: the one file of `folder` whose name ends in `suffix` (lower case).
fn only_file(folder: &Path, suffix: &str) -> Option<PathBuf> {
    let rd = std::fs::read_dir(if folder.as_os_str().is_empty() { Path::new(".") } else { folder }).ok()?;
    let found: Vec<String> = rd.flatten().map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.to_lowercase().ends_with(suffix)).collect();
    (found.len() == 1).then(|| join(folder, &found[0]))
}

/// `_experiment`: the `.xlef` of a file in `folder`, there or in a folder above; else the
/// `.lof` the folder holds the frame properties of, beside the folder.
fn experiment(folder: &Path) -> Option<PathBuf> {
    let mut above = folder.to_path_buf();
    for _ in 0..EXPERIMENT_DEPTH {
        if let Some(x) = only_file(&above, ".xlef") {
            return Some(x);
        }
        above = above.parent().map(Path::to_path_buf).unwrap_or(above);
    }
    let lof = PathBuf::from(format!("{}.lof", folder.to_string_lossy()));
    lof.is_file().then_some(lof)
}

/// `owner`: the part `path` is (`head`: its first bytes; None for a folder).
pub fn owner(path: &Path, head: Option<&[u8]>) -> Owned {
    let mut warnings = Vec::new();
    if path.is_dir() {
        return (None, warnings);
    }
    let name = basename(path);
    let folder = abs_dirname(path);
    if settings_file(&name) {
        return (experiment(&folder).map(Part::of), warnings);
    }
    let (stem, suffix) = splitext(&name);
    let suffix = suffix.to_lowercase();
    if suffix == ".xlif" || suffix == ".lof" {
        let element = suffix == ".xlif" && basename(&folder).to_lowercase() == "metadata";
        let xlif = format!("{stem}.xlif");
        if !element && !["Metadata", "metadata"].iter().any(|m| folder.join(m).join(&xlif).is_file()) {
            return (None, warnings);
        }
        let part = experiment(&folder).map(|m| Part { member: true, ..Part::of(m) });
        return (part, warnings);
    }
    if suffix != ".lifext" && suffix != ".xml" {
        return (None, warnings);
    }
    let main = find(&folder, &format!("{stem}.lif"), &mut warnings);
    let Some(main) = main else { return (None, warnings) };
    if suffix == ".xml" && !sniff(head.unwrap_or(&[])) {
        return (None, warnings);
    }
    (Some(Part { member: suffix == ".lifext", ..Part::of(main) }), warnings)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert!(may_index("a.XLEF") && may_index("b.xlif") && !may_index("FrameProperties.xlif"));
        assert_eq!(may_own("x.LIFEXT"), (false, Some("x.lif".into())));
        assert_eq!(may_own("IOManagerConfiguation.lof"), (true, None));
        assert!(sniff(b"<?xml version=\"1.0\"?><LMSDataContainerHeader Version=\"2\">"));
        let utf16: Vec<u8> = "\u{feff}<LMSDataContainerHeader>".encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
        assert!(sniff(&utf16));
        assert!(!sniff(b"<?xml version=\"1.0\"?><OME xmlns=\"...\">"));
    }
}
