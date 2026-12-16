//! Which of many files make one image (micro-reader's Python `group_files`,
//! `_groups.py`; docs/COMPOSITE.md, "Grouping files").
//!
//! [`Reader::group_files`] takes files (or folders, walked down) and returns:
//!
//! - a [`FileGroup`] for each *composite* image of which some part was given: the main
//!   file and its parts, by the format's own rules (OIF storage folders, VSI `_<name>_`
//!   folders, DeltaVision logs, OIR continuations, Micro-Manager and NDTiff stack files);
//! - a [`FileGroup`] for each *index* file (a plate index, an OME companion, a Leica XLEF /
//!   XLCF / XLIF) with the files its images are read from as `members`. Members are
//!   images on their own as well; a given file that an index names is listed in that
//!   index's group only;
//! - every other file as a plain path (`singles`), untouched.
//!
//! Cost (a folder walk may hold millions of files): index files are recognised by name
//! first and only those are read and opened; every other file is checked against the
//! composite formats' name rules (`may_own`: no reading; folder listings cached), and only
//! a file a rule may apply to has its first bytes read for the full owner rule. A plain
//! file is never read. Whether a member's content fits its index is checked when it is
//! read.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf, MAIN_SEPARATOR};

use micro_reader_formats::parts::Part;

use crate::{folders, read_head, sniff, Error, ErrorKind, OpenOptions, Reader, Result, BACKENDS};

/// What a [`FileGroup`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupKind {
    /// a main file and its parts, found by the format's rules
    Composite,
    /// an index file and the files its images are read from
    Index,
}

impl GroupKind {
    /// Python's name of the kind ("composite", "index").
    pub fn name(self) -> &'static str {
        match self {
            GroupKind::Composite => "composite",
            GroupKind::Index => "index",
        }
    }
}

/// Files that make one image (Python `FileGroup`).
#[derive(Debug, Clone, PartialEq)]
pub struct FileGroup {
    pub kind: GroupKind,
    /// the file to open; None when a composite's main file is missing (opening a part
    /// that is an image on its own still reads that part alone, with a warning)
    pub main: Option<PathBuf>,
    /// where the main file is, or should be
    pub expected: PathBuf,
    /// the backend that reads the group
    pub format: &'static str,
    /// the given files that belong to `main` (not `main` itself), sorted; for an index,
    /// other index files of the same images (CellVoyager `.wpi` / `.mrf` / `.mlf`) and
    /// its side files (CellVoyager correction images; they still open alone)
    pub parts: Vec<PathBuf>,
    /// (index) every file its images are read from, sorted
    pub members: Vec<PathBuf>,
    /// (index) what opening it said: missing files, or why it could not be read; (a
    /// composite) the owner rule's hint
    pub notes: Vec<String>,
}

/// [`Reader::group_files`]' result (Python `Grouping`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Grouping {
    /// sorted by where their main file is
    pub groups: Vec<FileGroup>,
    /// every other file, as given, sorted
    pub singles: Vec<PathBuf>,
    /// what the owner rules warned about (a part whose main file is there twice in
    /// another letter case, ...), as Python warns them while grouping
    pub warnings: Vec<String>,
}

/// The backends with an index test (`may_index`), in the registry's order.
const INDEXERS: [&str; 18] = ["flex", "tiff", "bdv", "nd2", "omp2info", "lif", "harmony", "columbus", "scanr",
                              "cellomics", "jdce", "metaxpress", "metamorph", "micromanager", "incell", "cv7000",
                              "companion", "ndpis"];
/// An index only with `plates` (a NIS-Elements well-plate run: Python `INDEX_NEEDS_PLATES`).
const NEEDS_PLATES: &str = "nd2";
/// An index only when it has members: one OME-TIFF alone stays a plain path (Python
/// `INDEX_ONLY_WITH_MEMBERS`).
const ONLY_WITH_MEMBERS: &str = "tiff";
/// The backends with a part test (`may_own`), in the registry's order.
const OWNERS: [&str; 21] = ["vsi", "dicom", "mrxs", "tiff", "luxendo", "bdv", "ims", "oir", "oif", "lif", "harmony",
                            "columbus", "scanr", "cellomics", "jdce", "metaxpress", "metamorph", "micromanager",
                            "cv7000", "ics", "dv"];

/// Backend `backend`'s cheap test (reads nothing): a file of this name may be an index.
pub fn may_index(backend: &str, name: &str) -> bool {
    match backend {
        "lif" => micro_reader_formats::lif::owners::may_index(name),
        "nd2" => micro_reader_formats::nd2::model::run_file(name).is_some(),
        "tiff" => micro_reader_formats::tiff::owners::may_index(name),
        _ => micro_reader_formats::rules::may_index(backend, name) == Some(true),
    }
}

/// What the part tests ask about a folder (absolute), worked out once per folder: the
/// lower-case names in it (Python `_groups._Folders`).
#[derive(Default)]
pub struct Folders {
    names: HashMap<PathBuf, HashSet<String>>,
}

impl Folders {
    /// The lower-case names in `folder` (none when it cannot be listed).
    pub fn names(&mut self, folder: &Path) -> &HashSet<String> {
        self.names.entry(folder.to_path_buf()).or_insert_with(|| {
            micro_reader_formats::text::listing(folder)
                .map(|l| l.iter().map(|(name, _)| name.to_lowercase()).collect()).unwrap_or_default()
        })
    }

    fn holds_any(&mut self, folder: &Path, names: &[String]) -> bool {
        !names.is_empty() && {
            let here = self.names(folder);
            names.iter().any(|n| here.contains(n))
        }
    }
}

/// Backend `backend`'s cheap test (names and cached listings only): the file `name` in
/// `folder` (absolute) may be a part of a composite.
pub fn may_own(backend: &str, folder: &Path, name: &str, folders: &mut Folders) -> bool {
    match backend {
        "ims" => folders.holds_any(folder, &micro_reader_formats::hdf5::rules::ims_may_own(name)),
        "luxendo" => {
            let (now, named) = micro_reader_formats::hdf5::rules::luxendo_may_own(folder, name);
            now || named.is_some_and(|n| folders.names(folder).contains(&n))
        }
        "lif" => {
            let (settings, lif) = micro_reader_formats::lif::owners::may_own(name);
            settings || lif.is_some_and(|n| folders.names(folder).contains(&n))
        }
        "tiff" => {
            let index = micro_reader_formats::tiff::owners::NDTIFF_INDEX.to_lowercase();
            let here = folders.names(folder).contains(&index);
            micro_reader_formats::tiff::owners::may_own(name, here)
        }
        _ => match micro_reader_formats::rules::may_own(backend, folder, name) {
            Some((now, names)) => now || folders.holds_any(folder, &names),
            None => false,
        },
    }
}

/// Backend `backend`'s owner rule for `path` (`head`: its first bytes): the part it is,
/// or None; the rule's warnings go to `warnings`.
fn owner(backend: &str, path: &Path, head: Option<&[u8]>, warnings: &mut Vec<String>) -> Result<Option<Part>> {
    match crate::owner_rule(backend, path, head) {
        None => Ok(None),
        Some(found) => {
            let (part, w) = found?;
            warnings.extend(w.into_iter().map(|(_, text)| text));
            Ok(part)
        }
    }
}

/// One file to group: as given, its folder (absolute), its name.
struct Given {
    path: PathBuf,
    folder: PathBuf,
    name: String,
}

/// `os.path.join(a, b)` for a folder name `b`.
fn join(a: &str, b: &str) -> String {
    if a.is_empty() || a.ends_with(['/', '\\']) { format!("{a}{b}") } else { format!("{a}{MAIN_SEPARATOR}{b}") }
}

/// Every file of a folder `root` (as given) and its sub-folders, top-down, names sorted
/// (`os.walk`): (key, file). Each folder's listing is the one the opens of its index
/// files use (`text::listing` in `group_files`' `ListingScope`); an entry's type comes
/// from it, and only a link is followed to what it points to (a `stat` per entry asked
/// the server for each of a Harmony export's 776 161 planes).
fn walk(root: &str, out: &mut Vec<(String, Given)>) {
    let Some(dir) = micro_reader_formats::text::listing(Path::new(root)) else { return };
    let (mut files, mut dirs) = (Vec::new(), Vec::new());
    for (name, e) in dir.iter() {
        let name = name.clone();
        let kind = e.file_type().ok();
        let link = kind.is_some_and(|t| t.is_symlink());
        let is_dir = match kind {
            Some(t) if !link => t.is_dir(),
            _ => std::fs::metadata(e.path()).is_ok_and(|m| m.is_dir()),
        };
        if is_dir {
            // a link to a folder is listed but not walked into (followlinks=False)
            if !link {
                dirs.push(name);
            }
        } else {
            files.push(name);
        }
    }
    files.sort();
    dirs.sort();
    let folder = folders::absolute(Path::new(root));
    let key_folder = format!("{}{MAIN_SEPARATOR}", folders::normcase(&folder));
    for name in files {
        let key = format!("{key_folder}{}", folders::normcase(Path::new(&name)));
        out.push((key, Given { path: PathBuf::from(format!("{root}{MAIN_SEPARATOR}{name}")), folder: folder.clone(), name }));
    }
    for d in dirs {
        walk(&join(root, &d), out);
    }
}

/// Every file of `paths` (folders walked down) by its key, the first spelling kept, in
/// the order found (`_groups._expand`).
fn expand<P: AsRef<Path>>(paths: &[P]) -> Result<Vec<(String, Given)>> {
    let mut all = Vec::new();
    for given in paths {
        let given = given.as_ref();
        if given.is_dir() {
            walk(&given.to_string_lossy(), &mut all);
        } else if given.exists() {
            let abs = folders::absolute(given);
            let folder = micro_reader_formats::parts::dirname(&abs);
            let name = abs.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
            all.push((folders::key(given), Given { path: given.to_path_buf(), folder, name }));
        } else {
            return Err(Error::new(ErrorKind::NotFound, given.to_string_lossy().into_owned()));
        }
    }
    let mut seen = HashSet::new();
    Ok(all.into_iter().filter(|(k, _)| seen.insert(k.clone())).collect())
}

/// Paths sorted as Python sorts their strings.
fn sorted(mut paths: Vec<PathBuf>) -> Vec<PathBuf> {
    paths.sort_by(|a, b| a.to_string_lossy().cmp(&b.to_string_lossy()));
    paths
}

/// An index file found: its rank in the registry, its path and key, its backend, its
/// members' keys, its members, its notes, its side files.
struct Found {
    rank: usize,
    path: PathBuf,
    key: String,
    backend: &'static str,
    keys: Vec<String>,
    members: Vec<PathBuf>,
    notes: Vec<String>,
    sides: Vec<PathBuf>,
}

impl Reader {
    /// Group `paths` (files, or folders, walked down with all their files) into the
    /// images they make: see the module docs. `plates`: as [`OpenOptions::plates`] reads
    /// them, so that a set that is a plate only then (a NIS-Elements well-plate run: a
    /// folder of ND2 files) is one group (micro-reader's Python `group_files`).
    pub fn group_files<P: AsRef<Path>>(&self, paths: &[P], plates: bool) -> Result<Grouping> {
        // each folder listed once: the walk, the owner rules' name checks and the opens of
        // the index files (whose own scopes share this one) ask about the same folders
        let _listings = micro_reader_formats::text::ListingScope::enter(self.threads());
        let files = expand(paths)?;
        let at: HashMap<&str, usize> = files.iter().enumerate().map(|(k, (key, _))| (key.as_str(), k)).collect();
        let rank = |b: &str| BACKENDS.iter().position(|x| *x == b).unwrap_or(usize::MAX);
        let mut folders = Folders::default();
        let mut warnings = Vec::new();

        // 1. index files, recognised by name, then by content, then opened -- unless a
        //    composite rule makes one a part (a CellVoyager folder's Harmony export); the
        //    index files that are one only with members (OME-TIFFs) come last: a file
        //    another index names is then not opened at all
        let indexers: Vec<&str> = INDEXERS.iter().copied().filter(|b| plates || *b != NEEDS_PLATES).collect();
        let passes: [Vec<&str>; 2] = [indexers.iter().copied().filter(|b| *b != ONLY_WITH_MEMBERS).collect(),
                                      indexers.iter().copied().filter(|b| *b == ONLY_WITH_MEMBERS).collect()];
        let mut found: Vec<Found> = Vec::new();
        let mut named: HashSet<String> = HashSet::new();
        for pass in &passes {
            for (key, f) in &files {
                let modules: Vec<&str> = pass.iter().copied().filter(|b| may_index(b, &f.name)).collect();
                if modules.is_empty() || named.contains(key) {
                    // a member of an index opened already is not opened again: every
                    // .flex file of a plate opens the whole plate
                    continue;
                }
                let Ok(head) = read_head(&f.path) else { continue };
                let mut part = false;
                for b in OWNERS {
                    if may_own(b, &f.folder, &f.name, &mut folders) && owner(b, &f.path, Some(&head), &mut warnings)?.is_some() {
                        part = true;
                        break;
                    }
                }
                if part {
                    continue;                   // a part: pass 2 places it
                }
                let Some(backend) = modules.iter().copied().find(|b| sniff(b, &head, &f.path)) else { continue };
                if backend == "tiff" && !micro_reader_formats::tiff::owners::worth_opening(&f.path) {
                    continue;                   // cheaply seen to name no other file
                }
                let backend = BACKENDS.iter().copied().find(|b| *b == backend).unwrap_or("tiff");
                let (members, sides, notes) = match self.open_with(&f.path, OpenOptions {
                    backend: Some(backend.to_string()), plates, ..Default::default()
                }) {
                    Ok(file) => (file.member_files(), file.side_files(), file.warnings().iter().map(|w| w.text.clone()).collect()),
                    Err(e) => {
                        let mut notes: Vec<String> = e.warnings.iter().map(|(_, t)| t.clone()).collect();
                        notes.push(format!("cannot be read: {}: {}", e.kind.python_name(), e.message));
                        (Vec::new(), Vec::new(), notes)
                    }
                };
                if members.is_empty() && backend == ONLY_WITH_MEMBERS {
                    continue;                   // one OME-TIFF alone: as before (pass 2)
                }
                let keys: Vec<String> = {
                    let mut k: Vec<String> = members.iter().map(|p| folders::key(p)).collect();
                    k.sort();
                    k.dedup();
                    k
                };
                named.extend(keys.iter().cloned());
                found.push(Found { rank: rank(backend), path: f.path.clone(), key: key.clone(), backend, keys,
                                   members: sorted(members), notes, sides });
            }
        }
        let member_keys: HashSet<String> = found.iter().flat_map(|f| f.keys.iter().cloned()).collect();
        let mut consumed = member_keys.clone();
        let mut by_members: HashMap<Vec<String>, usize> = HashMap::new();
        let mut groups: Vec<FileGroup> = Vec::new();
        found.sort_by(|a, b| (a.rank, &a.key).cmp(&(b.rank, &b.key)));
        for f in found {
            consumed.insert(f.key.clone());
            if member_keys.contains(&f.key) {
                continue;                       // named by another index: one of its members
            }
            // side files (correction images) given here are the set's parts, not singles
            let side_parts: Vec<PathBuf> = f.sides.iter().map(|p| folders::key(p))
                .filter(|k| !member_keys.contains(k))
                .filter_map(|k| at.get(k.as_str()).map(|&i| files[i].1.path.clone()))
                .collect();
            consumed.extend(side_parts.iter().map(|p| folders::key(p)));
            if let Some(&twin) = (!f.keys.is_empty()).then(|| by_members.get(&f.keys)).flatten() {
                let g = &mut groups[twin];
                g.parts.push(f.path.clone());
                for p in side_parts {
                    if !g.parts.contains(&p) {
                        g.parts.push(p);
                    }
                }
                continue;
            }
            if !f.keys.is_empty() {
                by_members.insert(f.keys.clone(), groups.len());
            }
            groups.push(FileGroup { kind: GroupKind::Index, main: Some(f.path.clone()), expected: f.path, format: f.backend,
                                    parts: side_parts, members: f.members, notes: f.notes });
        }

        // 2. composite parts: name rules first, the full rule only where one may apply
        let mut composites: Vec<(String, FileGroup)> = Vec::new();
        let mut singles: Vec<(String, PathBuf)> = Vec::new();
        for (key, f) in &files {
            if consumed.contains(key) {
                continue;
            }
            let modules: Vec<&str> = OWNERS.iter().copied().filter(|b| may_own(b, &f.folder, &f.name, &mut folders)).collect();
            let mut hit = None;
            if !modules.is_empty() {
                let head = read_head(&f.path).ok();
                for b in modules {
                    if let Some(part) = owner(b, &f.path, head.as_deref(), &mut warnings)? {
                        hit = Some((b, part));
                        break;
                    }
                }
            }
            let Some((backend, part)) = hit else {
                singles.push((key.clone(), f.path.clone()));
                continue;
            };
            let expected = folders::key(&part.expected);
            let at = match composites.iter().position(|(k, _)| *k == expected) {
                Some(i) => i,
                None => {
                    composites.push((expected, FileGroup {
                        kind: GroupKind::Composite, main: part.main.clone(), expected: part.expected.clone(),
                        format: backend, parts: Vec::new(), members: Vec::new(),
                        notes: if part.hint.is_empty() { Vec::new() } else { vec![part.hint.clone()] },
                    }));
                    composites.len() - 1
                }
            };
            composites[at].1.parts.push(f.path.clone());
        }
        let composite_keys: HashSet<&str> = composites.iter().map(|(k, _)| k.as_str()).collect();
        // main files with parts are no singles
        let singles: Vec<PathBuf> = singles.into_iter().filter(|(k, _)| !composite_keys.contains(k.as_str()))
            .map(|(_, p)| p).collect();
        let indexes: HashMap<String, usize> = groups.iter().enumerate()
            .filter_map(|(k, g)| g.main.as_ref().map(|m| (folders::key(m), k))).collect();
        for (key, composite) in composites {
            match indexes.get(&key) {
                // an index file with parts of its own
                Some(&i) => groups[i].parts.extend(composite.parts),
                None => groups.push(composite),
            }
        }
        groups.sort_by_cached_key(|g| folders::key(&g.expected));
        for g in &mut groups {
            g.parts = sorted(std::mem::take(&mut g.parts));
        }
        Ok(Grouping { groups, singles: sorted(singles), warnings })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `walk` lists a folder as `group_files`' `ListingScope` listed it first, as the opens
    /// of its index files see it; outside one, as it is now. Files of sub-folders follow
    /// their folder's, names sorted; a link to a folder is not walked into.
    #[test]
    fn the_walk_shares_the_listings_of_its_scope() {
        let dir = std::env::temp_dir().join(format!("micro-reader-walk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("b.tif"), b"x").unwrap();
        std::fs::write(dir.join("a.tif"), b"x").unwrap();
        std::fs::write(dir.join("sub").join("c.tif"), b"x").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.join("sub"), dir.join("link")).unwrap();
        let root = dir.to_string_lossy().into_owned();
        let names = || {
            let mut out = Vec::new();
            walk(&root, &mut out);
            out.into_iter().map(|(_, g)| g.name).collect::<Vec<_>>()
        };
        assert_eq!(names(), ["a.tif", "b.tif", "c.tif"]);
        {
            let _scope = micro_reader_formats::text::ListingScope::enter(1);
            assert_eq!(names(), ["a.tif", "b.tif", "c.tif"]);
            std::fs::write(dir.join("sub").join("d.tif"), b"x").unwrap();
            assert_eq!(names(), ["a.tif", "b.tif", "c.tif"], "within the scope: listed once");
        }
        assert_eq!(names(), ["a.tif", "b.tif", "c.tif", "d.tif"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
