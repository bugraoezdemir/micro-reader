//! Which file `open(path)` reads (micro-reader's Python `_parts.py`, docs/COMPOSITE.md):
//! `path` itself, the main file of the composite it is a part of, or, for a folder, the
//! dataset the folder is (decision MR-6).
//!
//! - A *part* of a composite format (an OIR continuation, a DeltaVision log, NDTiff's
//!   index, OIF's storage folder, VSI's `_<name>_` folder, a plate's plane) opens its
//!   main file, by the formats' owner rules, asked in the registry's order before any
//!   content check: a part may be a valid file of another format (an OIF plane is a
//!   plain TIFF). A part whose main file is missing is read as itself when it is an
//!   image of its own (a "composite" warning), else refused.
//! - A *folder* opens the image it is a part of (a format's root); else the one image
//!   its own files hold (a plate or companion index first); else, when it holds none of
//!   its own, the one dataset found in its sub-folders (down to [`FOLDER_DEPTH`] levels,
//!   each sub-folder taken as `open` would take it). Several is an error listing them;
//!   nothing is merged. An OME-Zarr store is refused, naming ome_zarr_pyramid.
//! - `multifile` false reads a part that is a *member* (a Luxendo stack, a plate's
//!   plane) as itself.

use std::path::{Path, PathBuf};

use micro_reader_formats::parts::Part;
use micro_reader_formats::text::repr;

use crate::{Error, ErrorKind, Result};

/// Warnings as (kind, text), in the order given: "composite" for micro-reader's
/// `CompositeWarning`.
pub type Said = Vec<(&'static str, String)>;

/// Names shown in an error about a folder's candidates.
pub const LISTED: usize = 10;
/// How deep a folder without an image of its own is searched (decision MR-6): enough
/// for a sample folder over its export (plate > measurement > Images).
pub const FOLDER_DEPTH: usize = 6;
/// At most this many datasets are gathered for the error naming them.
pub const FOLDER_CANDIDATES: usize = 25;
/// What makes a folder an OME-Zarr store (ome_zarr_pyramid's ground, not micro-reader's).
pub const ZARR_MARKERS: [&str; 3] = ["zarr.json", ".zattrs", ".zgroup"];
/// Formats micro-reader knows of and does not read: named in the error, and in a
/// warning when a folder opens the images beside them.
pub const NOT_READ: [(&str, &str); 3] = [
    (".ptu", "PicoQuant time-tagged (TTTR) photon data"),
    (".phu", "a PicoQuant histogram file"),
    (".sptw", "a PicoQuant SymPhoTime workspace"),
];
/// The formats whose files are *index files* over images of other files (plates,
/// companions, image sets: Python's `SET_INDEX`): chosen over the images in a folder.
pub const SET_INDEX: [&str; 13] = ["bdv", "columbus", "companion", "cv7000", "harmony", "incell", "jdce",
                                   "metamorph", "metaxpress", "micromanager", "ndpis", "omp2info", "scanr"];

fn text(p: &Path) -> String {
    repr(&p.display().to_string())
}

fn name_of(p: &Path) -> String {
    p.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

/// A path as Windows compares paths (`os.path.normcase`): lower case, backslashes;
/// unchanged elsewhere.
pub fn normcase(p: &Path) -> String {
    let s = p.to_string_lossy();
    if cfg!(windows) { s.to_lowercase().replace('/', "\\") } else { s.into_owned() }
}

pub(crate) fn absolute(p: &Path) -> PathBuf {
    crate::normpath(&std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()))
}

/// A path's key: absolute, normalised, case as the platform compares (Python
/// `os.path.normcase(os.path.abspath(path))`, `_groups._key`).
pub fn key(p: &Path) -> String {
    normcase(&absolute(p))
}

/// Whether `a` and `b` name the same path (absolute, case as the platform compares).
pub fn same_path(a: &Path, b: &Path) -> bool {
    key(a) == key(b)
}

/// `path` relative to `start` (Python `os.path.relpath`).
fn relpath(path: &Path, start: &Path) -> String {
    let (p, s) = (absolute(path), absolute(start));
    let key = |c: &std::path::Component| {
        let t = c.as_os_str().to_string_lossy().into_owned();
        if cfg!(windows) { t.to_lowercase() } else { t }
    };
    let (pc, sc): (Vec<_>, Vec<_>) = (p.components().collect(), s.components().collect());
    let common = pc.iter().zip(&sc).take_while(|(a, b)| key(a) == key(b)).count();
    let mut out: Vec<String> = vec!["..".into(); sc.len() - common];
    out.extend(pc[common..].iter().map(|c| c.as_os_str().to_string_lossy().into_owned()));
    if out.is_empty() { ".".into() } else { out.join(std::path::MAIN_SEPARATOR_STR) }
}

/// The part `path` is (`head`: its first bytes, None for a folder), by the first owner
/// rule in the registry's order that owns it; the rules' warnings go to `said`.
pub fn part_of(path: &Path, head: Option<&[u8]>, said: &mut Said) -> Result<Option<Part>> {
    for kind in crate::BACKENDS {
        let Some(found) = crate::owner_rule(kind, path, head) else { continue };
        let (part, w) = found?;
        said.extend(w);
        if part.is_some() {
            return Ok(part);
        }
    }
    Ok(None)
}

/// The file `open(path)` reads: `path` itself, the main file of the composite it is a
/// part of, or, for a folder, the dataset it is (module docs). `multifile` false: a part
/// that is a member is read itself. `plates`: a folder of one NIS-Elements well-plate
/// run is one dataset.
pub fn main_file(path: &Path, multifile: bool, plates: bool, said: &mut Said) -> Result<PathBuf> {
    if path.is_dir() {
        return folder_image(path, plates, said);
    }
    let head = crate::read_head(path)?;
    let Some(part) = part_of(path, Some(&head), said)? else { return Ok(path.to_path_buf()) };
    if part.member && !multifile {
        return Ok(path.to_path_buf());
    }
    if let Some(main) = part.main {
        return Ok(main);
    }
    if part.standalone {
        said.push(("composite", format!("{} is a part of {}, which is missing: reading this part on its own",
                                        text(path), text(&part.expected))));
        return Ok(path.to_path_buf());
    }
    let hint = if part.hint.is_empty() { String::new() } else { format!("; {}", part.hint) };
    Err(Error::new(ErrorKind::Malformed, format!("{} is a part of {}, which is missing{hint}",
                                                 text(path), text(&part.expected))))
}

/// The file `open(path, independent_files=True)` reads (decision MR-20): `path` itself,
/// never the main file of a set. A part that is an image of its own (a member, or a part
/// read alone when its main file is missing: a MetaMorph or Micro-Manager plane, a
/// plate's plane) is read as itself, with a "composite" warning naming its set; a part
/// that is no image of its own (a side file, a continuation, a storage folder's file) is
/// refused, naming its main file. A folder is refused.
pub fn independent_file(path: &Path, said: &mut Said) -> Result<PathBuf> {
    if path.is_dir() {
        return Err(Error::new(ErrorKind::Unsupported, format!(
            "{}: independent_files=True reads one file as an image of its own, not a folder", text(path))));
    }
    let head = crate::read_head(path)?;
    let Some(part) = part_of(path, Some(&head), said)? else { return Ok(path.to_path_buf()) };
    if part.member || part.standalone {
        said.push(("composite", independent_warning(path, &format!("the set of {}", text(&part.expected)), false)));
        return Ok(path.to_path_buf());
    }
    Err(Error::new(ErrorKind::Unsupported, format!(
        "{} is a part of {} and no image of its own: independent_files=True cannot read it alone. \
         Open {} without independent_files", text(path), text(&part.expected), text(&part.expected))))
}

/// The warning of a file read as an independent file that belongs to `set` (words: "the
/// set of 'Dish1.nd'"); `cut`: the set's metadata is used, cut to the file's own planes
/// (an OME-TIFF member).
pub fn independent_warning(path: &Path, set: &str, cut: bool) -> String {
    let what = if cut {
        "its own planes, with the metadata the set gives for them; metadata about the rest of the set is not used"
    } else {
        "its own pixels and metadata; the set's metadata is not used, so some of it (channel names, pixel sizes, \
         time steps) may be missing"
    };
    format!("{} belongs to {set} and is read as an independent file (independent_files=True): {what}", text(path))
}

/// Whether a format reads the folder `path` as one dataset (a DICOM whole-slide series,
/// a Luxendo experiment): the backends' `sniff_folder`, in the registry's order.
pub fn folder_backend(path: &Path) -> Option<&'static str> {
    if micro_reader_formats::dicom::slide::holds_slides(path) {
        Some("dicom")
    } else if micro_reader_formats::hdf5::rules::luxendo_sniff_folder(path) {
        Some("luxendo")
    } else {
        None
    }
}

/// Whether `folder` is a Zarr store (an OME-Zarr image, plate or collection).
pub fn is_zarr_store(folder: &Path) -> bool {
    let t = folder.to_string_lossy();
    t.trim_end_matches(['/', '\\']).to_lowercase().ends_with(".zarr")
        || ZARR_MARKERS.iter().any(|m| folder.join(m).is_file())
}

/// The refusal of an OME-Zarr store.
pub fn zarr_refusal(folder: &Path) -> Error {
    Error::new(ErrorKind::Unsupported, format!(
        "{} is an OME-Zarr store: micro-reader reads microscopes' own formats; read OME-Zarr with \
         ome_zarr_pyramid (ome_zarr_pyramid.io.read)", text(folder)))
}

/// The refusal of a file no format recognises: an OME-Zarr store's, a format micro-reader
/// knows of and does not read ([`NOT_READ`]), or the plain one.
pub fn unrecognised(path: &Path) -> Error {
    let name = name_of(path).to_lowercase();
    let folder = micro_reader_formats::parts::dirname(&absolute(path));
    if ZARR_MARKERS.contains(&name.as_str()) || is_zarr_store(&folder) {
        return zarr_refusal(&folder);
    }
    if let Some((_, what)) = NOT_READ.iter().find(|(suffix, _)| name.ends_with(suffix)) {
        return Error::new(ErrorKind::Unsupported, format!(
            "{} is {what}, which micro-reader does not read yet", text(path)));
    }
    Error::new(ErrorKind::Unsupported, format!("no micro-reader backend recognises {}", text(path)))
}

/// A folder's files and sub-folders (hidden ones left out), sorted by name. Listed once
/// within a `ListingScope` (`text::listing`): opening a folder lists it here, and the
/// owner rules and the format's checks list it again (a Harmony `Images` folder).
fn listing(folder: &Path) -> Result<(Vec<PathBuf>, Vec<PathBuf>)> {
    let io = |e: std::io::Error| Error::new(ErrorKind::Io, format!("{}: {e}", folder.display()));
    let Some(listed) = micro_reader_formats::text::listing(folder) else {
        // the system's reason, asked again
        return Err(match std::fs::read_dir(folder) {
            Err(e) => io(e),
            Ok(_) => Error::new(ErrorKind::Io, format!("{}: cannot be listed", folder.display())),
        });
    };
    let mut entries: Vec<(String, PathBuf, bool, bool)> = Vec::new();
    for (name, e) in listed.iter() {
        let name = name.clone();
        let p = folder.join(e.file_name());
        // as Python's DirEntry.is_file / is_dir: a link counts as what it points to
        let (file, dir) = match e.file_type() {
            Ok(t) if !t.is_symlink() => (t.is_file(), t.is_dir()),
            _ => (p.is_file(), p.is_dir()),
        };
        entries.push((name, p, file, dir));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let files = entries.iter().filter(|e| e.2).map(|e| e.1.clone()).collect();
    let folders = entries.iter().filter(|e| e.3 && !e.0.starts_with('.')).map(|e| e.1.clone()).collect();
    Ok((files, folders))
}

/// (index files, images) among `paths`: each file's head read, parts left out (their
/// main file is listed itself), unreadable files and files of no format skipped.
pub fn sniffed(paths: &[PathBuf], said: &mut Said) -> Result<(Vec<PathBuf>, Vec<PathBuf>)> {
    let (mut indices, mut images) = (Vec::new(), Vec::new());
    for p in paths {
        let Ok(head) = crate::read_head(p) else { continue };
        if part_of(p, Some(&head), said)?.is_some() {
            continue;
        }
        let Some(backend) = crate::detect(&head, p) else { continue };
        if SET_INDEX.contains(&backend) { indices.push(p.clone()) } else { images.push(p.clone()) }
    }
    Ok((indices, images))
}

/// An OME companion's own UUID (its root `OME` element's) and whether it lists a file of
/// its own under that same UUID; None for a file not named as a companion or without one.
fn companion_uuid(path: &Path) -> Option<(String, bool)> {
    if micro_reader_formats::rules::may_index("companion", &name_of(path)) != Some(true) {
        return None;
    }
    let raw = std::fs::read(path).ok()?;
    let text = String::from_utf8_lossy(&raw);
    let at = text.find("<OME")?;
    let end = at + text[at..].find('>')?;
    let tag = &text[at..end];
    let k = tag.find(" UUID=\"")? + " UUID=\"".len();
    let uuid = tag[k..].split('"').next()?.trim().to_string();
    if uuid.is_empty() {
        return None;
    }
    let lists = text[end..].contains(&format!(">{uuid}</UUID>"));
    Some((uuid, lists))
}

/// `found` (a folder's index files) with the main data first (Bugra, 2026-12-11): OME
/// companions that share one UUID describe one acquisition, and the one that lists a
/// file of its own under that UUID is its main data; the others, derived from it, are
/// set aside (Yokogawa CQ1's `MeasurementResult.ome.xml` over its `MeasurementResultMIP`
/// and `MeasurementResultSum` projections, which list their TIFFs under UUIDs of their
/// own). -> (kept, set aside), each in `found`'s order.
pub fn main_data(found: Vec<PathBuf>) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let ids: Vec<Option<(String, bool)>> = found.iter().map(|p| companion_uuid(p)).collect();
    let derived = |k: usize| match &ids[k] {
        Some((uuid, false)) => {
            let same: Vec<bool> = ids.iter().flatten().filter(|(u, _)| u == uuid).map(|(_, l)| *l).collect();
            same.iter().filter(|l| **l).count() == 1
        }
        _ => false,
    };
    let (mut kept, mut aside) = (Vec::new(), Vec::new());
    for (k, p) in found.into_iter().enumerate() {
        if derived(k) { aside.push(p) } else { kept.push(p) }
    }
    (kept, aside)
}

/// The datasets derived from `main` that its folder holds (see [`main_data`]): the other
/// OME companions there that share its UUID, when `main` is their main data. They open
/// on their own; a viewer lists them with `main`.
pub fn derived_sets(main: &Path) -> Vec<PathBuf> {
    let Some((uuid, true)) = companion_uuid(main) else { return Vec::new() };
    let Ok((files, _)) = listing(&micro_reader_formats::parts::abs_dirname(main)) else { return Vec::new() };
    let others: Vec<PathBuf> = files.into_iter().filter(|p| !same_path(p, main)).collect();
    let (_, aside) = main_data(std::iter::once(main.to_path_buf()).chain(others).collect());
    aside.into_iter().filter(|p| companion_uuid(p).is_some_and(|(u, _)| u == uuid)).collect()
}

/// (index files, images) of `folder` itself, not its sub-folders, and its sub-folders.
/// A plate folder holds every plane: index files are looked for by name first and only
/// those are read; every file is sniffed only when there is none.
fn own_images(folder: &Path, said: &mut Said) -> Result<(Vec<PathBuf>, Vec<PathBuf>, Vec<PathBuf>)> {
    let (files, folders) = listing(folder)?;
    let named: Vec<PathBuf> = files.iter().filter(|p| {
        let n = name_of(p);
        SET_INDEX.iter().any(|b| micro_reader_formats::rules::may_index(b, &n) == Some(true))
    }).cloned().collect();
    let (mut indices, mut images) = sniffed(&named, said)?;
    if indices.is_empty() {
        (indices, images) = sniffed(&files, said)?;
    }
    let skipped: Vec<PathBuf> = files.iter().filter(|p| {
        let n = name_of(p).to_lowercase();
        NOT_READ.iter().any(|(s, _)| n.ends_with(s))
    }).map(|p| PathBuf::from(name_of(p))).collect();
    if !skipped.is_empty() && (!indices.is_empty() || !images.is_empty()) {
        said.push(("composite", format!("{}: micro-reader does not read {} beside the images it opens here",
                                        text(folder), listed(&skipped, Path::new(".")))));
    }
    Ok((indices, images, folders))
}

/// `found` (a folder's images) as one dataset when, with `plates`, they are the files of
/// one NIS-Elements well-plate run: its first file, which opens the run as a plate.
fn one_run(folder: &Path, found: Vec<PathBuf>, plates: bool) -> Result<Vec<PathBuf>> {
    let nd2 = |p: &PathBuf| p.to_string_lossy().to_lowercase().ends_with(".nd2");
    if !plates || found.len() < 2 || !found.iter().all(nd2) {
        return Ok(found);
    }
    let run: Vec<String> = micro_reader_formats::nd2::model::run_files(folder)
        .map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", folder.display())))?
        .iter().map(|p| normcase(p)).collect();
    if found.iter().all(|p| run.contains(&normcase(p))) {
        Ok(found[..1].to_vec())
    } else {
        Ok(found)
    }
}

/// The datasets in `folder`'s sub-folders, each sub-folder as `open` would take it: the
/// one a format defines as its root (a part's main file), else its own index files or
/// images; only a folder with neither is searched further. At most
/// [`FOLDER_CANDIDATES`]; Zarr stores apart.
fn datasets_below(folder: &Path, depth: usize, out: &mut Vec<PathBuf>, stores: &mut Vec<PathBuf>, plates: bool,
                  said: &mut Said) -> Result<()> {
    for sub in listing(folder)?.1 {
        if out.len() > FOLDER_CANDIDATES {
            return Ok(());
        }
        if is_zarr_store(&sub) {
            stores.push(sub);
            continue;
        }
        if let Some(part) = part_of(&sub, None, said)? {
            out.push(part.main.unwrap_or(sub));
            continue;
        }
        if folder_backend(&sub).is_some() {
            out.push(sub);
            continue;
        }
        let (indices, images, _) = own_images(&sub, said)?;
        if !indices.is_empty() {
            out.extend(main_data(indices).0);
        } else if !images.is_empty() {
            out.extend(one_run(&sub, images, plates)?);
        } else if depth > 1 {
            datasets_below(&sub, depth - 1, out, stores, plates, said)?;
        }
    }
    Ok(())
}

/// Up to [`LISTED`] of `paths`, relative to `folder`, and how many there are in all.
fn listed(paths: &[PathBuf], folder: &Path) -> String {
    let names: Vec<String> = paths.iter()
        .map(|p| if p.is_absolute() { relpath(p, folder) } else { p.display().to_string() }).collect();
    let mut shown = names.iter().take(LISTED).cloned().collect::<Vec<_>>().join(", ");
    if names.len() > LISTED {
        let plus = if names.len() > FOLDER_CANDIDATES { "+" } else { "" };
        shown.push_str(&format!(", ... ({}{plus} in all)", names.len()));
    }
    shown
}

/// The way out for ND2 files that may be one NIS-Elements well-plate run.
fn nd2_hint(found: &[PathBuf], plates: bool) -> &'static str {
    if plates || !found.iter().all(|p| p.to_string_lossy().to_lowercase().ends_with(".nd2")) {
        ""
    } else {
        "; the files of one NIS-Elements well-plate run open as one plate with plates=True"
    }
}

/// The dataset `open(folder)` reads (decision MR-6): the one the folder is a part of (a
/// format's root), else the folder's own index file or image, else, for a folder with
/// none of its own, the one dataset found in its sub-folders. Several: the error lists
/// them.
pub fn folder_image(folder: &Path, plates: bool, said: &mut Said) -> Result<PathBuf> {
    if let Some(part) = part_of(folder, None, said)? {
        return part.main.ok_or_else(|| Error::new(ErrorKind::Malformed, format!(
            "{} is a part of {}, which is missing", text(folder), text(&part.expected))));
    }
    if is_zarr_store(folder) {
        return Err(zarr_refusal(folder));
    }
    let (indices, images, _) = own_images(folder, said)?;
    let kind = if indices.is_empty() { "images" } else { "index files (plates, companions, image sets)" };
    let (found, aside) = if indices.is_empty() { (one_run(folder, images, plates)?, Vec::new()) } else { main_data(indices) };
    if found.len() == 1 {
        let main = found.into_iter().next().unwrap();
        if !aside.is_empty() {
            said.push(("composite", format!(
                "{} opens its main data {}; {} derived from it open on their own", text(folder),
                repr(&name_of(&main)), listed(&aside, folder))));
        }
        return Ok(main);
    }
    if !found.is_empty() {
        return Err(Error::new(ErrorKind::Ambiguous, format!(
            "{} holds {} {kind}: {}; open one of them{}", text(folder), found.len(), listed(&found, folder),
            nd2_hint(&found, plates))));
    }
    let (mut below, mut stores) = (Vec::new(), Vec::new());
    datasets_below(folder, FOLDER_DEPTH, &mut below, &mut stores, plates, said)?;
    if below.len() == 1 {
        return Ok(below.into_iter().next().unwrap());
    }
    if !below.is_empty() {
        let plus = if below.len() > FOLDER_CANDIDATES { "+" } else { "" };
        return Err(Error::new(ErrorKind::Ambiguous, format!(
            "{} holds no image itself, and {}{plus} datasets in its sub-folders: {}; open one of them{}",
            text(folder), below.len(), listed(&below, folder), nd2_hint(&below, plates))));
    }
    if !stores.is_empty() {
        return Err(Error::new(ErrorKind::Unsupported, format!(
            "{}: no image micro-reader reads; it holds OME-Zarr stores ({}), which ome_zarr_pyramid reads",
            text(folder), listed(&stores, folder))));
    }
    Err(Error::new(ErrorKind::Unsupported, format!(
        "{}: no file in this folder or its sub-folders is an image micro-reader reads", text(folder))))
}

/// The names of the images in `folder` other than `chosen`, the one a folder opened (an
/// index file is chosen over images): named when `chosen` fails, so the error shows the
/// way out.
pub fn other_images(folder: &Path, chosen: &Path) -> Vec<String> {
    let Ok((files, _)) = listing(folder) else { return Vec::new() };
    let mut said = Said::new();
    let Ok((indices, images)) = sniffed(&files, &mut said) else { return Vec::new() };
    indices.iter().chain(&images).filter(|p| !same_path(p, chosen)).map(|p| name_of(p)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths() {
        let here = std::env::current_dir().unwrap();
        assert_eq!(relpath(&here.join("a").join("b.tif"), &here), format!("a{}b.tif", std::path::MAIN_SEPARATOR));
        assert_eq!(relpath(&here, &here.join("a")), "..");
        assert!(is_zarr_store(Path::new("x/image.ZARR/")));
        let names: Vec<PathBuf> = (0..12).map(|k| PathBuf::from(format!("f{k}.tif"))).collect();
        assert!(listed(&names, Path::new(".")).ends_with(", ... (12 in all)"));
        let e = unrecognised(Path::new("x.ptu"));
        assert_eq!(e.message, "'x.ptu' is PicoQuant time-tagged (TTTR) photon data, which micro-reader does not read yet");
    }

    /// Yokogawa CQ1: the measurement's companion lists its TIFF under its own UUID; the
    /// MIP and Sum projections' companions carry the same UUID and list their TIFFs under
    /// others. The measurement is the main data; another acquisition stays beside it.
    #[test]
    fn main_data_before_what_is_derived_from_it() {
        let dir = std::env::temp_dir().join(format!("micro-reader-main-data-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, own: &str, file: &str, listed: &str| {
            let p = dir.join(name);
            std::fs::write(&p, format!("<?xml version=\"1.0\"?>\n<OME xmlns=\"http://www.openmicroscopy.org/Schemas/OME/2016-06\" \
                UUID=\"urn:uuid:{own}\"><Image ID=\"Image:0\"><Pixels><TiffData><UUID FileName=\"{file}\">urn:uuid:{listed}</UUID>\
                </TiffData></Pixels></Image></OME>")).unwrap();
            p
        };
        let main = write("MeasurementResult.ome.xml", "a", "MeasurementResult.ome.tif", "a");
        let mip = write("MeasurementResultMIP.ome.xml", "a", "MeasurementResultMIP.ome.tif", "b");
        let sum = write("MeasurementResultSum.ome.xml", "a", "MeasurementResultSum.ome.tif", "c");
        let other = write("Other.ome.xml", "d", "Other.ome.tif", "d");
        let (kept, aside) = main_data(vec![main.clone(), mip.clone(), sum.clone(), other.clone()]);
        assert_eq!((kept, aside), (vec![main.clone(), other.clone()], vec![mip.clone(), sum.clone()]));
        assert_eq!(derived_sets(&main), vec![mip.clone(), sum.clone()]);
        assert!(derived_sets(&mip).is_empty() && derived_sets(&other).is_empty());
        // two companions of one UUID that both list a file under it: neither is set aside
        let twin = write("Twin.ome.xml", "d", "Twin.ome.tif", "d");
        assert_eq!(main_data(vec![other.clone(), twin.clone()]).1, Vec::<PathBuf>::new());
        std::fs::remove_file(&other).unwrap();
        std::fs::remove_file(&twin).unwrap();
        // the folder opens its main data, saying what it set aside
        let mut said = Said::new();
        assert!(same_path(&folder_image(&dir, false, &mut said).unwrap(), &main));
        assert!(said.iter().any(|(k, t)| *k == "composite" && t.contains("MeasurementResultMIP.ome.xml")), "{said:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Within a `ListingScope` a folder's files and sub-folders are the ones listed first,
    /// as the owner rules and the format's checks see them; outside one, the ones there
    /// now. A folder that cannot be listed still says why.
    #[test]
    fn a_folder_is_listed_once_within_a_scope() {
        let dir = std::env::temp_dir().join(format!("micro-reader-folder-listing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::create_dir_all(dir.join(".hidden")).unwrap();
        std::fs::write(dir.join("b.tif"), b"x").unwrap();
        let names = |(files, folders): (Vec<PathBuf>, Vec<PathBuf>)| {
            (files.iter().map(|p| name_of(p)).collect::<Vec<_>>(), folders.iter().map(|p| name_of(p)).collect::<Vec<_>>())
        };
        let before = (vec!["b.tif".to_string()], vec!["sub".to_string()]);
        {
            let _scope = micro_reader_formats::text::ListingScope::enter(1);
            assert_eq!(names(listing(&dir).unwrap()), before);
            std::fs::write(dir.join("a.tif"), b"x").unwrap();
            assert_eq!(names(listing(&dir).unwrap()), before, "within the scope: listed once");
        }
        assert_eq!(names(listing(&dir).unwrap()), (vec!["a.tif".to_string(), "b.tif".to_string()], vec!["sub".to_string()]));
        let e = listing(&dir.join("missing")).unwrap_err();
        assert!(e.kind == ErrorKind::Io && e.message.contains("missing"), "{e:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
