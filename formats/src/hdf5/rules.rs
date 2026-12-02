//! The rules the HDF5 backends answer without opening a file as an image (Workplan MR5 /
//! MR19 / MR56: in Rust, Python only binds): which layout an HDF5 file has (`_hdf5.kind`,
//! cached per file), the sniffs of the `bdv`, `ilastik`, `hdf5` and `ims` backends, and the
//! owner rules and name tests of Imaris (`ims.owner`, `ims.may_own`) and Luxendo
//! (`luxendo.owner`, `luxendo.may_own`, `luxendo.sniff_folder`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::luxendo::{experiment_folder, is_ims_folder, LINK_SUFFIXES, RAW, SUFFIX};
use super::models::classify;
use super::tree::Tree;
use crate::parts::{self, Owned, Part};

/// The HDF5 signature (`_hdf5.HDF5_MAGIC`).
const MAGIC: &[u8; 8] = b"\x89HDF\r\n\x1a\n";
/// Layouts remembered at once (`_hdf5._kinds`): past this the cache starts over.
const KINDS_KEPT: usize = 256;

/// `_hdf5.is_hdf5`: the signature at byte 0, or after a user block of 512 bytes.
pub fn is_hdf5(head: &[u8]) -> bool {
    head.get(..8) == Some(MAGIC.as_slice()) || head.get(512..520) == Some(MAGIC.as_slice())
}

type KindKey = (String, u64, i128);

static KINDS: Mutex<Option<HashMap<KindKey, Option<&'static str>>>> = Mutex::new(None);

/// `os.path.normcase(os.path.abspath(path))`.
fn normcase(path: &Path) -> String {
    let a = std::path::absolute(path).map(|a| a.to_string_lossy().into_owned()).unwrap_or_default();
    if cfg!(windows) { a.to_lowercase().replace('/', "\\") } else { a }
}

/// `_hdf5.kind`: "ims", "bdv", "ilastik-project", "ilastik", "luxendo", "fiji-hdf5", or None
/// (an HDF5 file of another layout, or the file unreadable). Cached per file (path, size,
/// modification time).
pub fn kind(path: &Path) -> Option<&'static str> {
    let st = std::fs::metadata(path).ok()?;
    let mtime = st.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as i128);
    let key = (normcase(path), st.len(), mtime);
    if let Some(found) = KINDS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&key)) {
        return *found;
    }
    // not readable here: the `ims` backend, which takes every HDF5 file the others do
    // not, opens it and raises the typed error
    let found = Tree::open(path).ok().and_then(|tree| classify(&tree).ok().flatten());
    let mut kinds = KINDS.lock().unwrap_or_else(|e| e.into_inner());
    let map = kinds.get_or_insert_with(HashMap::new);
    if map.len() > KINDS_KEPT {
        map.clear();
    }
    map.insert(key, found);
    found
}

/// The sniff of HDF5 backend `backend` ("bdv", "ilastik", "hdf5", "ims", "luxendo").
pub fn sniff(backend: &str, head: &[u8], path: &Path) -> bool {
    let low = path.to_string_lossy().to_lowercase();
    match backend {
        "bdv" if low.ends_with(".xml") => head.windows(9).any(|w| w == b"<SpimData"),
        "bdv" => is_hdf5(head) && kind(path) == Some("bdv"),
        "ilastik" => is_hdf5(head) && kind(path) == Some("ilastik"),
        "hdf5" => is_hdf5(head) && matches!(kind(path), Some("luxendo" | "fiji-hdf5")),
        // every HDF5 file the other HDF5 backends (tried before this one) did not take
        "ims" => is_hdf5(head),
        _ => false,                                 // a Luxendo experiment is a folder
    }
}

// ---------------------------------------------------------------- Imaris

/// `ims.PART_NAME` (`^(?P<stem>.+)--C\d+--T\d+\.h5$`, any case): the stem of a part file of
/// a multi-file Imaris set (FileConverter's `<name>--C<cc>--T<ttttt>.h5`).
fn part_stem(name: &str) -> Option<&str> {
    let low = name.to_ascii_lowercase();
    if !low.ends_with(".h5") {
        return None;
    }
    let rest = &low[..low.len() - 3];
    let digits = |s: &str| s.len() - s.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    let t = digits(rest);
    if t == 0 || !rest[..rest.len() - t].ends_with("--t") {
        return None;
    }
    let rest = &rest[..rest.len() - t - 3];
    let c = digits(rest);
    if c == 0 || !rest[..rest.len() - c].ends_with("--c") {
        return None;
    }
    let stem = rest.len() - c - 3;
    (stem > 0).then(|| &name[..stem])
}

/// `ims.may_own` without the folder listing: the names (lower case) of which one in the
/// folder makes `name` a part (a part file of a multi-file set: its `.ims` or the `.h5`
/// copy; a `.h5`: the `.ims` of its name).
pub fn ims_may_own(name: &str) -> Vec<String> {
    if let Some(stem) = part_stem(name) {
        let stem = stem.to_lowercase();
        return vec![format!("{stem}.ims"), format!("{stem}.h5")];
    }
    let p = Path::new(name);
    let suffix = p.extension().map(|e| e.to_string_lossy().to_lowercase());
    if suffix.as_deref() == Some("h5") {
        let stem = &name[..name.len() - 3];
        return vec![format!("{}.ims", stem.to_lowercase())];
    }
    Vec::new()
}

/// `ims.owner`: a part file `<name>--Cxx--Txxxxx.h5` belongs to `<name>.ims` (or the `.h5`
/// copy FileConverter also writes); that copy links the same parts as the `.ims` beside
/// it: one set, not two.
pub fn ims_owner(path: &Path, head: Option<&[u8]>) -> Owned {
    let mut warnings = Vec::new();
    if head.is_none() {
        return (None, warnings);
    }
    let name = parts::basename(path);
    let folder = parts::dirname(path);
    let Some(stem) = part_stem(&name) else {
        let p = Path::new(&name);
        let is_h5 = p.extension().is_some_and(|e| e.to_string_lossy().eq_ignore_ascii_case("h5"));
        let main = if is_h5 { parts::find(&folder, &format!("{}.ims", &name[..name.len() - 3]), &mut warnings) } else { None };
        return (main.map(Part::of), warnings);
    };
    for suffix in [".ims", ".h5"] {
        if let Some(main) = parts::find(&folder, &format!("{stem}{suffix}"), &mut warnings) {
            return (Some(Part::of(main)), warnings);
        }
    }
    (Some(Part::missing(parts::join(&folder, &format!("{stem}.ims")), String::new())), warnings)
}

// ---------------------------------------------------------------- Luxendo

/// `_Folders.base(folder, up)`: the name of `folder` (up = 0), of its parent (1).
fn base(folder: &Path, up: usize) -> String {
    let mut p = folder;
    for _ in 0..up {
        p = p.parent().unwrap_or(p);
    }
    parts::basename(p)
}

/// `luxendo.may_own` without the folder listing: (a part already, the name (lower case)
/// whose being in `folder` makes the file a part).
pub fn luxendo_may_own(folder: &Path, name: &str) -> (bool, Option<String>) {
    let low = name.to_lowercase();
    if low.ends_with(SUFFIX) || low.ends_with(".json") {
        return (base(folder, 1).to_lowercase() == RAW, None);
    }
    if LINK_SUFFIXES.iter().any(|s| low.ends_with(s)) {
        let stacks = base(folder, 0).to_lowercase() == "stacks" && is_ims_folder(&base(folder, 1));
        return (stacks, Some(RAW.to_string()));
    }
    (false, None)
}

/// `luxendo.owner`: any part of an experiment -> the experiment folder; a `.lux.h5` or
/// link file is a member (`multifile=False` reads it alone).
pub fn luxendo_owner(path: &Path) -> Owned {
    let Some(root) = experiment_folder(path) else { return (None, Vec::new()) };
    let member = path.is_file() && !path.to_string_lossy().to_lowercase().ends_with(".json");
    (Some(Part { member, ..Part::of(root) }), Vec::new())
}

/// `luxendo.sniff_folder`: `path` is an experiment folder.
pub fn luxendo_sniff_folder(path: &Path) -> bool {
    let abs: Option<PathBuf> = std::path::absolute(path).ok();
    abs.is_some() && experiment_folder(path) == abs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn part_names() {
        assert_eq!(part_stem("Cells--C00--T00003.h5"), Some("Cells"));
        assert_eq!(part_stem("a--C1--C2--T3.H5"), Some("a--C1"));
        assert_eq!(part_stem("--C1--T3.h5"), None);
        assert_eq!(part_stem("a--C--T3.h5"), None);
        assert_eq!(part_stem("a--C1--T3.ims"), None);
        assert_eq!(ims_may_own("Cells--C00--T00003.h5"), vec!["cells.ims", "cells.h5"]);
        assert_eq!(ims_may_own("Cells.H5"), vec!["cells.ims"]);
        assert!(ims_may_own("Cells.ims").is_empty());
    }

    #[test]
    fn signatures() {
        let mut head = vec![0u8; 600];
        assert!(!is_hdf5(&head));
        head[512..520].copy_from_slice(MAGIC);
        assert!(is_hdf5(&head));
        assert!(is_hdf5(MAGIC));
    }
}
