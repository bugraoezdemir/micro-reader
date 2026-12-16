//! Every backend's own rules in Rust (Workplan MR19 / MR56: no backend keeps rules of its
//! own in Python): the sniff (`sniff(head, path)`: the file is this backend's), the cheap
//! name tests of `group_files` (`may_index`: a file of this name may be a set's index;
//! `may_own`: it may be a set's part) and the owner rules (which file opens the set a part
//! belongs to). The Python backends are the reference and their docstrings the rules;
//! the rules ported earlier with their formats (TIFF, Leica, ND2, the HDF5 family,
//! DICOM, DV, ICS, MetaMorph, Micro-Manager, BigDataViewer, Columbus) are called from
//! here too, so this is the one table of them.
//!
//! `may_own` answers without the folder's listing: (a part already, the names (lower
//! case) of which one in the folder makes the file a part) -- the binding asks the
//! listing `group_files` caches.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::parts::{self, abs_dirname, basename, Owned, Part};

const TIFF_MAGIC: [&[u8]; 4] = [b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"];

fn has(head: &[u8], w: &[u8]) -> bool {
    head.windows(w.len()).any(|x| x == w)
}

fn lower(path: &Path) -> String {
    path.to_string_lossy().to_lowercase()
}

fn ends(s: &str, suffixes: &[&str]) -> bool {
    suffixes.iter().any(|x| s.ends_with(x))
}

fn digits(s: &str) -> usize {
    s.bytes().take_while(u8::is_ascii_digit).count()
}

/// `os.path.basename` of `folder` after `up` `os.path.dirname`s (`_Folders.base`).
fn base(folder: &Path, up: usize) -> String {
    let mut p = folder;
    for _ in 0..up {
        p = p.parent().unwrap_or(p);
    }
    basename(p)
}

/// `os.path.normcase`.
fn normcase(p: &Path) -> String {
    let s = p.to_string_lossy();
    if cfg!(windows) { s.to_lowercase().replace('/', "\\") } else { s.into_owned() }
}

fn absolute(p: &Path) -> PathBuf {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
}

fn part(main: Option<PathBuf>, expected: PathBuf) -> Part {
    Part { main, expected, standalone: false, member: false, hint: String::new() }
}

/// The files of `folder` (paths), sorted, whose names pass `keep` (`os.scandir`, files only).
fn files_sorted(folder: &Path, keep: impl Fn(&str) -> bool) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(folder) else { return Vec::new() };
    let mut out: Vec<PathBuf> = rd.flatten()
        .filter(|e| e.path().is_file() && keep(&e.file_name().to_string_lossy()))
        .map(|e| folder.join(e.file_name())).collect();
    out.sort();
    out
}

/// The file of `folder` whose name is `lower` in any letter case (`_named`).
fn named(folder: &Path, lower: &str) -> Option<PathBuf> {
    std::fs::read_dir(folder).ok()?.flatten()
        .find(|e| e.path().is_file() && e.file_name().to_string_lossy().to_lowercase() == lower)
        .map(|e| folder.join(e.file_name()))
}

type Listing = Option<((PathBuf, u128), Vec<String>)>;
static LAST_LISTING: Mutex<Listing> = Mutex::new(None);

/// `_parts.only_file`: the one entry of `folder` ending in `suffix` (lower case); the last
/// folder's listing is kept (every plane of a plate asks about the same folder).
fn only_file(folder: &Path, suffix: &str) -> Option<PathBuf> {
    let stamp = std::fs::metadata(folder).ok()?.modified().ok()?
        .duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
    let key = (folder.to_path_buf(), stamp);
    let mut last = LAST_LISTING.lock().unwrap_or_else(|e| e.into_inner());
    if last.as_ref().is_none_or(|(k, _)| *k != key) {
        let names = std::fs::read_dir(folder).ok()?.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        *last = Some((key, names));
    }
    let names = &last.as_ref().unwrap().1;
    let found: Vec<&String> = names.iter().filter(|n| n.to_lowercase().ends_with(suffix)).collect();
    (found.len() == 1).then(|| folder.join(found[0]))
}

// ---------------------------------------------------------------- the sniffs

/// The sniff of `backend`; None: no rule here (the backend's own module answers).
pub fn sniff(backend: &str, head: &[u8], path: &Path) -> Option<bool> {
    let low = lower(path);
    let name = basename(path).to_lowercase();
    Some(match backend {
        "vsi" => (head.get(..4) == Some(b"II*\x00") && head.get(8..12) == Some(b"\x18\x00IS"))
            || (head.get(..4) == Some(b"SIS\x00") && head.get(4..8) == Some(b"\x40\x00\x00\x00")),
        "flex" => low.ends_with(".flex") && TIFF_MAGIC.iter().any(|m| head.get(..4) == Some(*m)),
        "dicom" => head.get(128..132) == Some(b"DICM"),
        "mrxs" => low.ends_with(".mrxs"),
        "vms" => low.ends_with(".vms") && has(head, b"Virtual Microscope Specimen"),
        "ptu" => head.get(..8) == Some(b"PQTTTR\x00\x00"),
        "nrrd" => head.get(..7) == Some(b"NRRD000") && head.get(7).is_some_and(u8::is_ascii_digit),
        "tiff" => TIFF_MAGIC.iter().any(|m| head.get(..4) == Some(*m)),
        "czi" => head.get(..10) == Some(b"ZISRAWFILE"),
        "luxendo" => false,
        "oir" => head.get(..16) == Some(b"OLYMPUSRAWFORMAT"),
        "omp2info" => has(head, b"<matl:properties"),
        "oif" => oif_sniff(head, path, &low),
        "harmony" => has(head, b"EvaluationInputData") && harmony_namespace(head),
        "columbus" => crate::plates::columbus::sniff(head),
        "scanr" => name == "experiment_descriptor.xml" && has(head, b"LVData"),
        "cellomics" => low.ends_with(".c01") && head.get(4) == Some(&b'x'),
        "jdce" => low.ends_with(".jdce") && has(head, b"\"ImageStack\""),
        "metaxpress" => has(&head[..head.len().min(64)], b"\"HTSInfoFile\""),
        "metamorph" => crate::metamorph::sniff(head),
        "micromanager" => crate::micromanager::sniff(head, path),
        "incell" => low.ends_with(".xdce") && has(head, b"<ImageStack"),
        "cv7000" => has(head, b"yokogawa.co.jp/BTS") && cv7000_root(head),
        "companion" => ends(&low, &[".companion.ome", ".ome", ".ome.xml"]) && has(head, b"<OME"),
        "ndpis" => crate::ndpis::sniff(head),
        "ics" => crate::ics::sniff(head, path),
        "raster" => crate::raster::kind_at(&head[..head.len().min(1024)], path).is_some(),
        "klb" => low.ends_with(".klb"),
        "dv" => crate::dv::sniff(head),
        "mrc" => crate::mrc::sniff(head, &path.to_string_lossy()),
        _ => return None,
    })
}

/// `oif.sniff`: an OIB (a compound file named `.oib`, or holding `OibInfo.txt`), or an
/// `.oif` whose text starts with a section.
fn oif_sniff(head: &[u8], path: &Path, low: &str) -> bool {
    if crate::cfb::is_cfb(head) {
        if low.ends_with(".oib") {
            return true;
        }
        return crate::cfb::open(path).is_ok_and(|c| c.streams.contains_key("OibInfo.txt"));
    }
    if low.ends_with(".oif") {
        let text = head.strip_prefix(b"\xff\xfe").unwrap_or(head);
        return text.first() == Some(&b'[') || text.starts_with(b"[\x00");
    }
    false
}

/// `harmony.NAMESPACE`: `xmlns="[^"]*/HarmonyV\d+"`.
fn harmony_namespace(head: &[u8]) -> bool {
    let key = b"xmlns=\"";
    let mut k = 0;
    while let Some(i) = head[k..].windows(key.len()).position(|w| w == key) {
        let start = k + i + key.len();
        let end = head[start..].iter().position(|&b| b == b'"').map(|j| start + j);
        if let Some(end) = end {
            let value = &head[start..end];
            // the value's own end: "/HarmonyV" and digits (`[^"]*` is greedy)
            if let Some(at) = value.windows(9).rposition(|w| w == b"/HarmonyV") {
                let rest = &value[at + 9..];
                if !rest.is_empty() && rest.iter().all(u8::is_ascii_digit) {
                    return true;
                }
            }
        }
        k = start;
    }
    false
}

/// `cv7000.ENTRY_ROOT`: `<(?:[A-Za-z_][\w.-]*:)?(?:WellPlate|MeasurementDetail|MeasurementData)[\s/>]`.
fn cv7000_root(head: &[u8]) -> bool {
    let named = |at: usize| -> bool {
        ["WellPlate", "MeasurementDetail", "MeasurementData"].iter().any(|n| {
            head[at..].starts_with(n.as_bytes())
                && head.get(at + n.len()).is_some_and(|c| matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c | b'/' | b'>'))
        })
    };
    for (i, _) in head.iter().enumerate().filter(|(_, &b)| b == b'<') {
        if named(i + 1) {
            return true;
        }
        if head.get(i + 1).is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_') {
            let mut j = i + 2;
            while head.get(j).is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-')) {
                j += 1;
            }
            if head.get(j) == Some(&b':') && named(j + 1) {
                return true;
            }
        }
    }
    false
}

// ---------------------------------------------------------------- the name tests

/// `may_index` of `backend`; None: no rule here.
pub fn may_index(backend: &str, name: &str) -> Option<bool> {
    let l = name.to_lowercase();
    Some(match backend {
        "flex" => l.ends_with(".flex"),
        "bdv" | "harmony" => l.ends_with(".xml"),
        "omp2info" => l.ends_with(".omp2info"),
        "columbus" => crate::plates::columbus::may_index(name),
        "scanr" => l == "experiment_descriptor.xml",
        "cellomics" => l.ends_with(".c01"),
        "jdce" => l.ends_with(".jdce"),
        "metaxpress" => l.ends_with(".htd"),
        "metamorph" => l.ends_with(".nd"),
        "micromanager" => l == crate::micromanager::METADATA,
        "incell" => l.ends_with(".xdce"),
        "cv7000" => ends(&l, &[".wpi", ".mrf", ".mlf"]),
        "companion" => ends(&l, &[".ome", ".ome.xml"]),
        "ndpis" => l.ends_with(".ndpis"),
        _ => return None,
    })
}

/// `metaxpress.ZSTEP_FOLDER` / `TIMEPOINT_FOLDER` (any case): `<prefix>\d+`.
fn numbered_folder(name: &str, prefix: &str) -> Option<u64> {
    let l = name.to_lowercase();
    let rest = l.strip_prefix(prefix)?;
    (!rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())).then(|| rest.parse().unwrap_or(u64::MAX))
}

fn harmony_side_folder(name: &str) -> bool {
    let l = name.to_lowercase();
    ["assaylayout", "ffc_profile", "flatfieldcorrection", "index"].contains(&l.as_str())
        || l.strip_prefix("evaluation").is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
}

/// `bdv._stems`: an HDF5 name's own stem, and a partition file's master's.
fn bdv_stems(lower: &str) -> Vec<String> {
    let mut out = vec![crate::text::stem(lower).to_string()];
    if let Some(body) = lower.strip_suffix(".h5") {
        // `^(?P<stem>.+)-\d{2,}-\d{2,}\.h5$`
        let b = body.as_bytes();
        let d2 = b.len() - b.iter().rev().take_while(|c| c.is_ascii_digit()).count();
        if b.len() - d2 >= 2 && d2 > 0 && b[d2 - 1] == b'-' {
            let r1 = &b[..d2 - 1];
            let d1 = r1.len() - r1.iter().rev().take_while(|c| c.is_ascii_digit()).count();
            if r1.len() - d1 >= 2 && d1 > 1 && r1[d1 - 1] == b'-' {
                out.push(body[..d1 - 1].to_string());
            }
        }
    }
    out
}

/// `oir.CONTINUATION`: `^(?P<stem>.+)_(?P<n>\d{5})$`.
fn oir_continuation(name: &str) -> Option<&str> {
    let b = name.as_bytes();
    let n = b.len();
    (n >= 7 && b[n - 6] == b'_' && b[n - 5..].iter().all(u8::is_ascii_digit) && !b[n - 6..].is_empty())
        .then(|| &name[..n - 6])
}

/// `may_own` of `backend` in `folder` (absolute): (a part already, the names (lower case)
/// of which one in the folder's listing makes the file a part); None: no rule here.
pub fn may_own(backend: &str, folder: &Path, name: &str) -> Option<(bool, Vec<String>)> {
    let l = name.to_lowercase();
    let no = (false, Vec::new());
    let yes = |b: bool| (b, Vec::new());
    Some(match backend {
        "vsi" => {
            let b = base(folder, 1);
            yes(b.chars().count() > 2 && b.starts_with('_') && b.ends_with('_'))
        }
        "dicom" => yes(l.ends_with(".dcm") || !l.contains('.')),
        "mrxs" => yes(l == "slidedat.ini" || l == "index.dat"
            || l.strip_prefix("data").and_then(|r| r.strip_suffix(".dat")).is_some_and(|d| !d.is_empty() && d.bytes().all(|c| c.is_ascii_digit()))),
        "bdv" => {
            if let Some(stem) = l.strip_suffix(".settings.xml") {
                (false, vec![format!("{stem}.xml")])
            } else if ends(&l, &[".h5", ".hdf5"]) {
                (false, bdv_stems(&l).into_iter().map(|s| format!("{s}.xml")).collect())
            } else {
                no
            }
        }
        "oir" => {
            if oir_continuation(name).is_some() {
                yes(true)
            } else {
                let ext = crate::text::extension(name).to_lowercase();
                if ext == ".hdf5" {
                    (false, vec![format!("{}.oir", crate::text::stem(name)).to_lowercase()])
                } else {
                    no
                }
            }
        }
        "oif" => yes(base(folder, 0).to_lowercase().ends_with(".oif.files")),
        "harmony" => {
            let b = base(folder, 0).to_lowercase();
            let now = harmony_side_folder(&b) || (b == "images" && !ends(&l, &[".tif", ".tiff"]));
            (now, vec!["images".into()])
        }
        "columbus" => yes(crate::plates::columbus::may_own(name)),
        "scanr" => yes(["experiment_descriptor.dat", "acquisitionlog.dat", "metadata.ome.xml"].contains(&l.as_str())),
        "cellomics" => yes(ends(&l, &[".mdb", ".spooled", ".log"])),
        "jdce" => yes((l.starts_with("image_metadata") && l.ends_with(".csv")) || l.ends_with(".statistics.json")),
        "metaxpress" => {
            let b = base(folder, 0);
            if l.ends_with(".htd") {
                yes(numbered_folder(&b, "zstep_").is_some() || numbered_folder(&b, "timepoint_").is_some())
            } else {
                yes(ends(&l, &[".tif", ".tiff"]) && (l.contains("thumb") || numbered_folder(&b, "zstep_") == Some(0)))
            }
        }
        "metamorph" => {
            if !ends(&l, &[".tif", ".stk"]) || l.contains(crate::metamorph::THUMB) {
                no
            } else {
                (false, crate::metamorph::bases(crate::text::stem(&l)).into_iter().map(|b| format!("{b}.nd")).collect())
            }
        }
        "micromanager" => {
            if l == crate::micromanager::METADATA || l == crate::micromanager::DISPLAY {
                yes(true)
            } else if crate::micromanager::is_plane_name(name) {
                (false, vec![crate::micromanager::METADATA.into()])
            } else {
                no
            }
        }
        "cv7000" => {
            if ends(&l, &CV_SIDE) { (false, vec!["measurementdata.mlf".into()]) } else { no }
        }
        "ics" => {
            let suffixes: Vec<&str> = crate::ics::PIXEL_SUFFIXES.iter().chain(crate::ics::SIDE_SUFFIXES.iter()).copied().collect();
            match crate::ics::stem_of(name, &suffixes) {
                Some(stem) => (false, vec![format!("{}.ics", stem.to_lowercase())]),
                None => no,
            }
        }
        "dv" => yes(ends(&l, &[".log", "_log.txt"])),
        _ => return None,
    })
}

const CV_SIDE: [&str; 9] = [".wpi", ".mrf", ".mlf", ".wpp", ".mes", ".ppp", ".ppf", ".icr", ".xml"];

// ---------------------------------------------------------------- the owner rules

/// The owner rule of `backend` for `path` (`head`: None for a folder); None: no rule here.
pub fn owner(backend: &str, path: &Path, head: Option<&[u8]>) -> Option<Owned> {
    let mut w = Vec::new();
    let found = match backend {
        "vsi" => vsi_owner(path, &mut w),
        "flex" => {
            if head.is_some() || !path.is_dir() {
                None
            } else {
                files_sorted(path, |n| n.to_lowercase().ends_with(".flex")).first().cloned().map(Part::of)
            }
        }
        "mrxs" => mrxs_owner(path, &mut w),
        "oir" => head.and_then(|h| oir_owner(path, h, &mut w)),
        "oif" => oif_owner(path, &mut w),
        "harmony" => harmony_owner(path),
        "scanr" => scanr_owner(path),
        "cellomics" => cellomics_owner(path),
        "jdce" => jdce_owner(path),
        "metaxpress" => metaxpress_owner(path),
        "incell" => {
            if path.is_dir() || !incell_plane(&basename(path)) {
                None
            } else {
                only_file(&abs_dirname(path), ".xdce").map(|i| Part { member: true, ..Part::of(i) })
            }
        }
        "cv7000" => cv7000_owner(path),
        "columbus" => return Some(crate::plates::columbus::owner(path)),
        _ => return None,
    };
    Some((found, w))
}

fn vsi_owner(path: &Path, w: &mut Vec<(&'static str, String)>) -> Option<Part> {
    let path = absolute(path);
    let (folders, standalone) = if path.is_dir() {
        (vec![path.clone(), parts::dirname(&path)], false)
    } else {
        let name = basename(&path).to_lowercase();
        (vec![parts::dirname(&parts::dirname(&path))], name.starts_with("frame_t") && name.ends_with(".ets"))
    };
    let stack = |name: &str| name.to_lowercase().strip_prefix("stack").is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()));
    for (k, folder) in folders.iter().enumerate() {
        let b = basename(folder);
        if b.chars().count() > 2 && b.starts_with('_') && b.ends_with('_') {
            let stem = &b[1..b.len() - 1];
            if k > 0 && !stack(&basename(&folders[0])) {
                continue;
            }
            let parent = parts::dirname(folder);
            let name = format!("{stem}.vsi");
            return Some(Part { standalone, ..part(parts::find(&parent, &name, w), parent.join(&name)) });
        }
    }
    None
}

fn mrxs_owner(path: &Path, w: &mut Vec<(&'static str, String)>) -> Option<Part> {
    let path = absolute(path);
    let folder = if path.is_dir() { path.clone() } else { parts::dirname(&path) };
    if !folder.join("Slidedat.ini").is_file() {
        return None;
    }
    let text = folder.to_string_lossy();
    let expected = PathBuf::from(format!("{}.mrxs", text.trim_end_matches(['\\', '/'])));
    let (parent, stem) = (parts::dirname(&expected), basename(&expected));
    Some(part(parts::find(&parent, &stem, w), expected))
}

fn oir_owner(path: &Path, head: &[u8], w: &mut Vec<(&'static str, String)>) -> Option<Part> {
    let (folder, name) = (parts::dirname(path), basename(path));
    let (stem, ext) = (crate::text::stem(&name), crate::text::extension(&name));
    if head.get(..8) == Some(b"\x89HDF\r\n\x1a\n") && ext.eq_ignore_ascii_case(".hdf5") {
        return parts::find(&folder, &format!("{stem}.oir"), w).map(Part::of);
    }
    if head.get(..16) != Some(b"OLYMPUSRAWFORMAT") {
        return None;
    }
    let main = format!("{}.oir", oir_continuation(&name)?);
    Some(part(parts::find(&folder, &main, w), parts::join(&folder, &main)))
}

fn oif_owner(path: &Path, w: &mut Vec<(&'static str, String)>) -> Option<Part> {
    let abs = absolute(path);
    let (folder, storage, standalone) = if path.is_dir() {
        (parts::dirname(&abs), basename(&abs), false)
    } else {
        let s = parts::dirname(&abs);
        (parts::dirname(&s), basename(&s), ends(&basename(path).to_lowercase(), &[".tif", ".tiff"]))
    };
    if !storage.to_lowercase().ends_with(".oif.files") {
        return None;
    }
    let main = &storage[..storage.len() - ".files".len()];
    Some(Part { standalone, ..part(parts::find(&folder, main, w), folder.join(main)) })
}

// -- Harmony

const INDEX_FILES: [&str; 4] = ["Index.idx.xml", "Index.xml", "index.xml", "index.idx.xml"];

/// `harmony.PLANE_NAME` (any case): `r\d+c\d+f\d+p\d+-ch\d+(?:sk\d+fk\d+fl\d+|t\d+)\.tiff?`.
fn harmony_plane(name: &str) -> bool {
    let l = name.to_lowercase();
    let Some(stem) = l.strip_suffix(".tiff").or_else(|| l.strip_suffix(".tif")) else { return false };
    let mut s = stem;
    let mut take = |prefix: &str| -> bool {
        let Some(r) = s.strip_prefix(prefix) else { return false };
        let n = digits(r);
        s = &r[n..];
        n > 0
    };
    if !(take("r") && take("c") && take("f") && take("p") && take("-ch")) {
        return false;
    }
    let rest = s;
    let mut s2 = rest;
    let mut take2 = |prefix: &str| -> bool {
        let Some(r) = s2.strip_prefix(prefix) else { return false };
        let n = digits(r);
        s2 = &r[n..];
        n > 0
    };
    if take2("sk") && take2("fk") && take2("fl") && s2.is_empty() {
        return true;
    }
    rest.strip_prefix('t').is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
}

/// `harmony._spelled`: the folder's and file's names as stored.
fn harmony_spelled(path: &Path) -> PathBuf {
    let (folder, name) = (parts::dirname(path), basename(path));
    let (measurement, images) = (parts::dirname(&folder), basename(&folder));
    // `dir`'s entry named `name` apart from letter case, as stored (`name` when there is
    // none); None when `dir` cannot be listed. Listed once per open (`text::listing`):
    // `Images` also holds every plane
    let stored = |dir: &Path, name: String| -> Option<String> {
        if dir.as_os_str().is_empty() {
            return None; // `os.listdir("")` fails
        }
        let lower = name.to_lowercase();
        let entries = crate::text::listing(dir)?;
        Some(entries.iter().find(|(e, _)| e.to_lowercase() == lower).map_or(name, |(e, _)| e.clone()))
    };
    let Some(images) = stored(&measurement, images) else { return folder.join(name) };
    let folder = measurement.join(images);
    let Some(name) = stored(&folder, name.clone()) else { return folder.join(name) };
    folder.join(name)
}

/// `harmony._measurement_index`.
fn harmony_index(measurement: &Path) -> Option<PathBuf> {
    for folder in ["Images", "images"] {
        let images = measurement.join(folder);
        if images.is_dir() {
            for name in INDEX_FILES {
                let p = images.join(name);
                if p.is_file() {
                    return Some(harmony_spelled(&p));
                }
            }
        }
    }
    None
}

fn harmony_owner(path: &Path) -> Option<Part> {
    let mut path = absolute(path);
    let parent = parts::dirname(&path);
    let index;
    if path.is_dir() {
        if harmony_side_folder(&basename(&path)) {
            path = parts::dirname(&path);
        }
        index = harmony_index(&path);
    } else if harmony_side_folder(&basename(&parent)) {
        index = harmony_index(&parts::dirname(&parent));
    } else if harmony_plane(&basename(&path)) {
        let beside = [parent.clone(), parts::dirname(&parent)].iter()
            .flat_map(|f| INDEX_FILES.iter().map(move |n| f.join(n))).find(|p| p.is_file());
        let index = match beside {
            Some(b) => Some(harmony_spelled(&b)),
            None => harmony_index(&parts::dirname(&parent)),
        };
        return index.map(|i| Part { member: true, ..Part::of(i) });
    } else if basename(&parent).to_lowercase() == "images" {
        if ends(&lower(&path), &[".tif", ".tiff"]) {
            return None;
        }
        index = harmony_index(&parts::dirname(&parent));
        if index.as_ref().is_some_and(|i| normcase(i) == normcase(&path)) {
            return None;
        }
    } else {
        index = harmony_index(&parent);
    }
    index.map(Part::of)
}

// -- the other plates

fn scanr_owner(path: &Path) -> Option<Part> {
    let path = absolute(path);
    let name = basename(&path).to_lowercase();
    let folder = if path.is_dir() {
        if name == "data" { parts::dirname(&path) } else { path.clone() }
    } else if name == "experiment_descriptor.dat" || name == "acquisitionlog.dat" {
        parts::dirname(&path)
    } else if name == "metadata.ome.xml" && basename(&parts::dirname(&path)).to_lowercase() == "data" {
        parts::dirname(&parts::dirname(&path))
    } else {
        return None;
    };
    named(&folder, "experiment_descriptor.xml").map(Part::of)
}

/// `cellomics.FILE_NAME` (any case): `^(.+)_([A-Za-z]{1,2}\d{2})f(\d{2,3})d(\d)\.c01$` -> group 1.
fn cellomics_name(name: &str) -> Option<&str> {
    let b = name.as_bytes();
    let n = b.len();
    if n < 4 || !name[n - 4..].eq_ignore_ascii_case(".c01") {
        return None;
    }
    let mut k = n - 4;
    if k < 2 || !b[k - 1].is_ascii_digit() || !b[k - 2].eq_ignore_ascii_case(&b'd') {
        return None;
    }
    k -= 2;
    let run = b[..k].iter().rev().take_while(|c| c.is_ascii_digit()).count();
    if !(2..=3).contains(&run) || k < run + 1 || !b[k - run - 1].eq_ignore_ascii_case(&b'f') {
        return None;
    }
    k -= run + 1;
    if k < 2 || !b[k - 1].is_ascii_digit() || !b[k - 2].is_ascii_digit() {
        return None;
    }
    k -= 2;
    // one letter (the longest group 1) else two, then "_" and a group 1 of at least one character
    for letters in [1usize, 2] {
        if k >= letters + 2 && b[k - letters..k].iter().all(u8::is_ascii_alphabetic) && b[k - letters - 1] == b'_' {
            return Some(&name[..k - letters - 1]);
        }
    }
    None
}

fn cellomics_owner(path: &Path) -> Option<Part> {
    let path = absolute(path);
    let c01 = |folder: &Path| files_sorted(folder, |n| cellomics_name(n).is_some());
    if path.is_dir() {
        return c01(&path).first().cloned().map(Part::of);
    }
    let name = basename(&path);
    if !ends(&name.to_lowercase(), &[".mdb", ".spooled", ".log"]) {
        return None;
    }
    let stem = name.split('.').next().unwrap_or("").to_lowercase();
    c01(&parts::dirname(&path)).into_iter()
        .find(|f| cellomics_name(&basename(f)).is_some_and(|g| stem.starts_with(&g.to_lowercase())))
        .map(Part::of)
}

/// `jdce._index_in`: the one `*.jdce` of `folder` (glob: any case on Windows, no dot files).
fn jdce_index_in(folder: &Path) -> Option<PathBuf> {
    let mut found: Vec<String> = std::fs::read_dir(folder).ok()?.flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| !n.starts_with('.') && if cfg!(windows) { n.to_lowercase().ends_with(".jdce") } else { n.ends_with(".jdce") })
        .collect();
    found.sort();
    (found.len() == 1).then(|| folder.join(&found[0]))
}

fn jdce_owner(path: &Path) -> Option<Part> {
    let path = absolute(path);
    let name = basename(&path).to_lowercase();
    let folder = parts::dirname(&path);
    let index = if (path.is_dir() && name.starts_with("timepoint"))
        || (name.starts_with("image_metadata") && name.ends_with(".csv")) {
        jdce_index_in(&folder)
    } else if name.ends_with(".statistics.json") {
        jdce_index_in(&parts::dirname(&folder))
    } else if ends(&name, &[".tif", ".tiff"]) && basename(&folder).to_lowercase().starts_with("timepoint") {
        return only_file(&parts::dirname(&folder), ".jdce").map(|i| Part { member: true, ..Part::of(i) });
    } else {
        return None;
    };
    index.map(Part::of)
}

/// `metaxpress.NAME_RE` (any case) -> (base, rest).
fn metaxpress_name(name: &str) -> Option<(&str, &str)> {
    let l = name.to_lowercase();
    let ext = if l.ends_with(".tiff") { 5 } else if l.ends_with(".tif") { 4 } else { return None };
    let body = &name[..name.len() - ext];
    let b = body.as_bytes();
    // the shortest base (lazy): the first "_" after which the rest fits
    for (i, _) in body.match_indices('_').filter(|(i, _)| *i > 0) {
        let r = &b[i + 1..];
        if r.contains(&b'.') {
            continue;
        }
        let letters = r.iter().take(2).take_while(|c| c.is_ascii_alphabetic()).count();
        let letters = if letters == 2 && !r.get(2).is_some_and(u8::is_ascii_digit) { 1 } else { letters };
        if letters == 0 || !r.get(letters).is_some_and(u8::is_ascii_digit) {
            continue;
        }
        let mut k = letters + r[letters..].iter().take(3).take_while(|c| c.is_ascii_digit()).count();
        for tag in *b"sw" {
            if r.get(k) == Some(&b'_') && r.get(k + 1).is_some_and(|c| c.eq_ignore_ascii_case(&tag)) {
                let d = r[k + 2..].iter().take_while(|c| c.is_ascii_digit()).count();
                if d > 0 {
                    k += 2 + d;
                }
            }
        }
        return Some((&body[..i], &body[i + 1 + k..]));
    }
    None
}

/// `metaxpress._plate_htd`.
fn metaxpress_htd(folder: &Path, base: &str) -> Option<PathBuf> {
    let mut places = vec![folder.to_path_buf()];
    let mut f = folder.to_path_buf();
    if numbered_folder(&basename(&f), "zstep_").is_some() {
        f = parts::dirname(&f);
        places.push(f.clone());
    }
    if numbered_folder(&basename(&f), "timepoint_").is_some() {
        places.push(parts::dirname(&f));
    }
    for place in places.iter().rev() {
        for ext in [".HTD", ".htd"] {
            let htd = place.join(format!("{base}{ext}"));
            if htd.is_file() {
                return Some(htd);
            }
        }
    }
    None
}

fn metaxpress_owner(path: &Path) -> Option<Part> {
    if path.is_dir() {
        return None;
    }
    let name = basename(path);
    let folder = abs_dirname(path);
    let fb = basename(&folder);
    if name.to_lowercase().ends_with(".htd") {
        if numbered_folder(&fb, "zstep_").is_none() && numbered_folder(&fb, "timepoint_").is_none() {
            return None;
        }
        let htd = metaxpress_htd(&folder, crate::text::stem(&name))?;
        if normcase(&htd) == normcase(&absolute(path)) {
            return None;
        }
        return Some(Part::standalone(htd));
    }
    let (base, rest) = metaxpress_name(&name)?;
    let htd = metaxpress_htd(&folder, base)?;
    if !(rest.to_lowercase().contains("thumb") || numbered_folder(&fb, "zstep_") == Some(0)) {
        return Some(Part { member: true, ..Part::of(htd) });
    }
    Some(Part::standalone(htd))
}

/// `incell.PLANE_NAME` (case as written): `(?:[A-Za-z]+ - \d+\(fld \d+.*\)|t\d+_[A-Za-z]+\d+_s\d+_w\d+(?:_z\d+)?)\.tiff?`.
fn incell_plane(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".tiff").or_else(|| name.strip_suffix(".tif")) else { return false };
    let letters = |s: &str| s.bytes().take_while(u8::is_ascii_alphabetic).count();
    // "A - 1(fld 1 ...)"
    let first = (|| -> Option<()> {
        let n = letters(stem);
        let r = stem[n..].strip_prefix(" - ").filter(|_| n > 0)?;
        let d = digits(r);
        let r = r[d..].strip_prefix("(fld ").filter(|_| d > 0)?;
        let d = digits(r);
        let r = &r[d..];
        (d > 0 && r.ends_with(')') && !r.contains('\n')).then_some(())
    })();
    if first.is_some() {
        return true;
    }
    // "t1_A01_s1_w1[_z1]"
    (|| -> Option<()> {
        let r = stem.strip_prefix('t')?;
        let d = digits(r);
        let r = r[d..].strip_prefix('_').filter(|_| d > 0)?;
        let n = letters(r);
        let d = digits(&r[n..]);
        let r = r[n + d..].strip_prefix("_s").filter(|_| n > 0 && d > 0)?;
        let d = digits(r);
        let r = r[d..].strip_prefix("_w").filter(|_| d > 0)?;
        let d = digits(r);
        let r = &r[d..];
        if d == 0 {
            return None;
        }
        if r.is_empty() {
            return Some(());
        }
        let z = r.strip_prefix("_z")?;
        (!z.is_empty() && z.bytes().all(|b| b.is_ascii_digit())).then_some(())
    })().is_some()
}

/// `cv7000.PLANE_NAME` (any case, searched): `_[A-Za-z]+\d+_T\d+F\d+L\d+A\d+Z\d+C\d+\.tiff?$`.
fn cv7000_plane(name: &str) -> bool {
    let l = name.to_lowercase();
    let Some(stem) = l.strip_suffix(".tiff").or_else(|| l.strip_suffix(".tif")) else { return false };
    stem.match_indices('_').any(|(i, _)| {
        let mut s = &stem[i + 1..];
        let n = s.bytes().take_while(u8::is_ascii_alphabetic).count();
        let d = digits(&s[n..]);
        if n == 0 || d == 0 {
            return false;
        }
        s = &s[n + d..];
        let Some(r) = s.strip_prefix("_t") else { return false };
        s = r;
        for tag in ["", "f", "l", "a", "z", "c"] {
            let Some(r) = s.strip_prefix(tag) else { return false };
            let d = digits(r);
            if d == 0 {
                return false;
            }
            s = &r[d..];
        }
        s.is_empty()
    })
}

type Entries = HashMap<PathBuf, (u128, Option<PathBuf>)>;
static CV_ENTRIES: Mutex<Option<Entries>> = Mutex::new(None);

/// `cv7000._main_entry`: `<plate>.wpi`, else `.mrf`, else `.mlf` (cached per folder time).
fn cv7000_main(folder: &Path) -> Option<PathBuf> {
    let at = if folder.as_os_str().is_empty() { Path::new(".") } else { folder };
    let stamp = std::fs::metadata(at).ok()?.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
    let mut cache = CV_ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
    let map = cache.get_or_insert_with(HashMap::new);
    if let Some((s, main)) = map.get(folder) {
        if *s == stamp {
            return main.clone();
        }
    }
    let names: Vec<String> = std::fs::read_dir(at).ok()?.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    let mut wpi: Vec<&String> = names.iter().filter(|n| n.to_lowercase().ends_with(".wpi")).collect();
    wpi.sort();
    let by_lower: HashMap<String, &String> = names.iter().map(|n| (n.to_lowercase(), n)).collect();
    let main = if wpi.len() == 1 {
        Some(folder.join(wpi[0]))
    } else {
        ["measurementdetail.mrf", "measurementdata.mlf"].iter().find_map(|n| by_lower.get(*n).map(|e| folder.join(e)))
    };
    if map.len() > 256 {
        map.clear();
    }
    map.insert(folder.to_path_buf(), (stamp, main.clone()));
    main
}

fn cv7000_owner(path: &Path) -> Option<Part> {
    if path.is_dir() {
        return None;
    }
    let member = cv7000_plane(&basename(path));
    if !member && !ends(&lower(path), &CV_SIDE) {
        return None;
    }
    let folder = parts::dirname(path);
    if !folder.join("MeasurementData.mlf").is_file() {
        return None;
    }
    let main = cv7000_main(&folder)?;
    if normcase(&absolute(&main)) == normcase(&absolute(path)) {
        return None;
    }
    Some(Part { member, ..Part::of(main) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(cellomics_name("AS_09125_050118000001_A01f00d0.C01"), Some("AS_09125_050118000001"));
        assert_eq!(cellomics_name("x_AB12f123d4.c01"), Some("x"));
        assert_eq!(cellomics_name("x_A123f12d4.c01"), None);
        assert!(harmony_plane("r03c03f01p01-ch1sk1fk1fl1.tiff") && harmony_plane("r1c1f1p1-ch2t5.tif"));
        assert!(!harmony_plane("r1c1f1p1-ch2.tif"));
        assert_eq!(metaxpress_name("plate_A01_s1_w2thumb.TIF"), Some(("plate", "thumb")));
        assert_eq!(metaxpress_name("my_plate_B12_w1.tif"), Some(("my_plate", "")));
        assert!(incell_plane("A - 01(fld 1 wv DAPI - DAPI).tif") && incell_plane("t1_A01_s1_w1_z3.tif"));
        assert!(!incell_plane("t1_A01_s1.tif"));
        assert!(cv7000_plane("AssayPlate_Greiner_#655090_B02_T0001F001L01A01Z01C01.tif"));
        assert!(!cv7000_plane("x_B02_T0001F001L01A01Z01.tif"));
        assert_eq!(oir_continuation("scan_00001"), Some("scan"));
        assert_eq!(bdv_stems("data-00-01.h5"), vec!["data-00-01".to_string(), "data".to_string()]);
        assert!(harmony_namespace(br#"<EvaluationInputData xmlns="http://www.perkinelmer.com/PEHH/HarmonyV5">"#));
        assert!(cv7000_root(b"<bts:MeasurementData xmlns:bts=\"http://www.yokogawa.co.jp/BTS/BTSSchema/1.0\">"));
    }
}
