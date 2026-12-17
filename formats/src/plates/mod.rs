//! Plates (high-content screening) in Rust (Workplan RP5; decision MR-17: the whole model
//! in Rust): the helpers every plate format shares, as micro-reader's Python reader has
//! them (`_plate.py`, `_fileset.py`), and one module per format.
//!
//! - `row_label`, `layout` (a layout grown to hold every well, with its warning).
//! - `keep_fields`: which planes of each field have a file, which fields are left out, and
//!   the one warning naming what is missing.

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};

pub mod cellomics;
pub mod columbus;
pub mod cv7000;
pub mod flex;
pub mod harmony;
pub mod incell;
pub mod jdce;
pub mod metaxpress;
pub mod scanr;

pub use crate::text::{quoted, repr};

/// `row_label`: A, B, ..., Z, AA, AB, ... of a 0-based row.
pub fn row_label(row: u64) -> String {
    let mut label = Vec::new();
    let mut n = row + 1;
    while n > 0 {
        let r = (n - 1) % 26;
        n = (n - 1) / 26;
        label.push((b'A' + r as u8) as char);
    }
    label.iter().rev().collect()
}

/// `layout`: (rows, columns) of a plate described as `rows` x `columns`, grown to hold
/// every well; the warning when it had to grow.
pub fn layout(rows: u64, columns: u64, wells: &[(u64, u64)], at: &str) -> ((u64, u64), Option<String>) {
    let need_rows = wells.iter().map(|w| w.0 + 1).max().unwrap_or(0);
    let need_cols = wells.iter().map(|w| w.1 + 1).max().unwrap_or(0);
    if need_rows > rows || need_cols > columns {
        let mut outside: Vec<String> = wells.iter().filter(|(r, c)| *r >= rows || *c >= columns)
            .map(|(r, c)| format!("{}{}", row_label(*r), c + 1)).collect();
        outside.sort();
        let shown = outside.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
        let more = if outside.len() > 5 { " ..." } else { "" };
        let (r2, c2) = (rows.max(need_rows), columns.max(need_cols));
        let text = format!("{at}: the file describes a {rows} x {columns} layout, but wells {shown}{more} hold images outside it; the layout is given as {r2} x {c2} to hold them");
        return ((r2, c2), Some(text));
    }
    ((rows, columns), None)
}

/// A plane's file: the path and, for a multi-page TIFF, the page.
#[derive(Debug, Clone, PartialEq)]
pub struct Member {
    pub path: PathBuf,
    pub page: Option<u64>,
}

/// Whether files are there, each folder listed once: on Windows `Path::is_file` opens
/// a handle per file (about 100 us; Python's `os.path.isfile` 4 us), and a plate checks
/// thousands -- a CV8000 plate of 6912 planes spent 0.8 s here (2026-11-30). Names are
/// compared as the file system compares them (any case on Windows); a folder that cannot
/// be listed, or an entry that is a link, is checked by `is_file`.
#[derive(Default)]
pub struct Files {
    folders: std::collections::HashMap<PathBuf, Option<std::collections::HashMap<String, bool>>>,
}

impl Files {
    fn key(name: &str) -> String {
        if cfg!(windows) { name.to_lowercase() } else { name.to_string() }
    }

    /// Each entry's key and whether `is_file` must look at it (a link, a folder: true);
    /// an entry whose file type cannot be read is left out. Where the listing gives no
    /// file type (NFSv3), each entry asks the server (60 us): a Harmony `Images` folder
    /// of 776 161 planes took 47 s (2026-12-16), so a large folder is typed on several
    /// threads: as many as the open's `ListingScope` allows (the reader's), at most 32.
    fn kinds(entries: &[(String, std::fs::DirEntry)]) -> std::collections::HashMap<String, bool> {
        Files::kinds_on(entries, crate::text::listing_threads().min(32), 8192)
    }

    /// `kinds` on up to `threads` threads for a folder of more than `serial` entries.
    fn kinds_on(entries: &[(String, std::fs::DirEntry)], threads: usize, serial: usize)
                -> std::collections::HashMap<String, bool> {
        let kind = |(name, e): &(String, std::fs::DirEntry)| {
            let t = e.file_type().ok()?;
            // a link is followed by is_file below (false: a plain file)
            Some((Files::key(name), t.is_symlink() || !t.is_file()))
        };
        if entries.len() <= serial || threads <= 1 {
            return entries.iter().filter_map(kind).collect();
        }
        std::thread::scope(|s| {
            let parts: Vec<_> = entries.chunks(entries.len().div_ceil(threads))
                .map(|part| s.spawn(move || part.iter().filter_map(kind).collect::<Vec<_>>()))
                .collect();
            parts.into_iter().flat_map(|p| p.join().expect("a thread typing a folder's entries panicked")).collect()
        })
    }

    /// `os.path.isfile(path)`.
    pub fn is_file(&mut self, path: &Path) -> bool {
        let (Some(folder), Some(name)) = (path.parent(), path.file_name()) else { return path.is_file() };
        let listing = self.folders.entry(folder.to_path_buf()).or_insert_with(|| {
            // listed once per open (`text::listing`): the owner rules list it too
            crate::text::listing(folder).map(|entries| Files::kinds(&entries))
        });
        match listing {
            None => path.is_file(),
            Some(names) => match names.get(&Files::key(&name.to_string_lossy())) {
                None => false,
                Some(false) => true,                  // a plain file
                Some(true) => path.is_file(),         // a link, a folder: as is_file says
            },
        }
    }
}

/// `keep_fields`: for each field (in the order given) its planes in `wanted` order whose
/// file exists; fields without any file are left out. Also the warning, when files are
/// missing. Err when no field has a file.
#[allow(clippy::type_complexity)]
pub fn keep_fields<K: Clone + std::fmt::Debug, P: Clone + Eq + std::hash::Hash>(
    fields: &[(K, Vec<(P, Option<Member>)>)], wanted: &[P], at: &str, key_text: impl Fn(&K) -> String)
    -> Result<(Vec<(K, Vec<(P, Member)>)>, Option<String>)> {
    let mut kept = Vec::new();
    let (mut partial, mut empty) = (0u64, 0u64);
    // hashed: plates and acquisitions list thousands of planes, and thousands missing
    let mut missing: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut there = Files::default();
    let mut example: Option<String> = None;
    for (key, listed) in fields {
        let mut by_plane: std::collections::HashMap<&P, &Option<Member>> = std::collections::HashMap::with_capacity(listed.len());
        for (p, m) in listed {
            by_plane.entry(p).or_insert(m);          // the first entry of a plane, as before
        }
        let mut files = Vec::new();
        for (pi, plane) in wanted.iter().enumerate() {
            let member = by_plane.get(plane).and_then(|m| (*m).clone());
            match member {
                Some(m) if there.is_file(&m.path) => files.push((plane.clone(), m)),
                other => {
                    let id = match &other {
                        Some(m) => m.path.to_string_lossy().into_owned(),
                        None => format!("\u{0}{}\u{0}{pi}", key_text(key)), // a field's plane without a file
                    };
                    missing.insert(id);
                    if example.is_none() {
                        example = Some(match &other {
                            Some(m) => m.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                            None => format!("{}: no file listed", key_text(key)),
                        });
                    }
                }
            }
        }
        if files.is_empty() {
            empty += 1;
            continue;
        }
        partial += (files.len() < wanted.len()) as u64;
        kept.push((key.clone(), files));
    }
    let warning = if missing.is_empty() {
        None
    } else {
        let mut told = Vec::new();
        if partial > 0 {
            told.push(format!("{partial} fields miss some planes, which read as zeros"));
        }
        if empty > 0 {
            told.push(format!("{empty} fields have no files and are left out"));
        }
        Some(format!("{at}: {} image files are missing (e.g. {}): {} (of {} fields)", missing.len(),
                     repr(example.as_deref().unwrap_or("")), told.join("; "), fields.len()))
    };
    if kept.is_empty() {
        // the warning is still due, before the error (as the Python reader warns, then raises)
        let due: Vec<(&'static str, String)> = warning.into_iter().map(|w| ("missing", w)).collect();
        return Err(Error::new(ErrorKind::Malformed, format!("{at}: none of the fields it lists has any of its files")).before(&due));
    }
    Ok((kept, warning))
}

/// (rows, columns) of a plane TIFF's first page (`Members.plane_info`'s size).
pub fn plane_size(path: &Path) -> Result<(i64, i64)> {
    let (header, ifd, m) = crate::tiff::structure::open_first(path)?;
    let ifd = ifd.ok_or_else(|| Error::new(ErrorKind::Malformed, format!("{}: a TIFF without pages", quoted(path))))?;
    let r = m.reader(header);
    let p = crate::tiff::page::page(&r, &ifd, 0, false, false, false);
    Ok((p.imagelength as i64, p.imagewidth as i64))
}

/// `well_of`: (row, column), 0-based, of a label naming a well -- `WELL_LABEL`:
/// `^(?:well[\s_-]*)?([A-Za-z]{1,2})0*(\d{1,2})(?:[\s_.#-]+\d+)?$` on the stripped
/// label, tried in the regex's order (greedy parts longest first) -- else None.
pub fn well_label(label: &str) -> Option<(i64, i64)> {
    let s: Vec<char> = label.trim().chars().collect();
    let is_sep = |c: char| c.is_whitespace() || matches!(c, '_' | '.' | '#' | '-');
    let tail_ok = |rest: &[char]| -> bool {
        if rest.is_empty() {
            return true;
        }
        let n = rest.iter().take_while(|c| is_sep(**c)).count();
        n > 0 && n < rest.len() && rest[n..].iter().all(|c| c.is_ascii_digit())
    };
    let mut starts = Vec::new();
    if s.len() >= 4 && s[..4].iter().collect::<String>() == "well" {
        let mut p = 4;
        while p < s.len() && (s[p].is_whitespace() || s[p] == '_' || s[p] == '-') {
            p += 1;
        }
        // [\s_-]* is greedy: the longest run first, then shorter ones
        for q in (4..=p).rev() {
            starts.push(q);
        }
    }
    starts.push(0);
    for start in starts {
        let r = &s[start..];
        for letters in [2usize, 1] {
            if r.len() < letters || !r[..letters].iter().all(|c| c.is_ascii_alphabetic()) {
                continue;
            }
            let after = &r[letters..];
            let max_zeros = after.iter().take_while(|c| **c == '0').count();
            for zeros in (0..=max_zeros).rev() {
                let d = &after[zeros..];
                for digits in [2usize, 1] {
                    if d.len() < digits || !d[..digits].iter().all(|c| c.is_ascii_digit()) {
                        continue;
                    }
                    if tail_ok(&d[digits..]) {
                        let col: i64 = d[..digits].iter().collect::<String>().parse().ok()?;
                        if col < 1 {
                            return None;
                        }
                        let row = r[..letters].iter().fold(0i64, |n, c| n * 26 + (c.to_ascii_uppercase() as i64 - 'A' as i64 + 1));
                        return Some((row - 1, col - 1));
                    }
                }
            }
        }
    }
    None
}


/// A plane's place in a plate's order: (time, channel, z) as the file numbers them; the
/// channel is a number (`i64`) or a key such as CellVoyager's (action, camera, timeline).
pub type Tcz = (i64, i64, i64);

/// What a channel key needs: order, equality, copies.
pub trait ChannelKey: Clone + Ord + std::fmt::Debug {}
impl<T: Clone + Ord + std::fmt::Debug> ChannelKey for T {}

/// `check_times`: refuse channels imaged at different timepoints (ragged t).
pub fn check_times<C: ChannelKey>(wanted: &[(i64, C, i64)], at: &str) -> Result<()> {
    let mut channels: Vec<C> = wanted.iter().map(|p| p.1.clone()).collect();
    channels.sort();
    channels.dedup();
    let mut times: Vec<i64> = wanted.iter().map(|p| p.0).collect();
    times.sort_unstable();
    times.dedup();
    for t in times {
        let mut here: Vec<C> = wanted.iter().filter(|p| p.0 == t).map(|p| p.1.clone()).collect();
        here.sort();
        here.dedup();
        if here != channels {
            return Err(Error::new(ErrorKind::Unsupported, format!("{at}: channels imaged at different timepoints are not read yet")));
        }
    }
    Ok(())
}

/// `z_parts`: the channels that share their z indices, [(z indices, channels)], by first channel.
pub fn z_parts<C: ChannelKey>(wanted: &[(i64, C, i64)]) -> Vec<(Vec<i64>, Vec<C>)> {
    let mut z_of: std::collections::BTreeMap<C, std::collections::BTreeSet<i64>> = Default::default();
    for (_, c, z) in wanted {
        z_of.entry(c.clone()).or_default().insert(*z);
    }
    let mut groups: Vec<(Vec<i64>, Vec<C>)> = Vec::new();
    for (c, zs) in z_of {
        let zs: Vec<i64> = zs.into_iter().collect();
        match groups.iter_mut().find(|(g, _)| *g == zs) {
            Some(g) => g.1.push(c),
            None => groups.push((zs, vec![c])),
        }
    }
    groups.sort_by(|a, b| a.1[0].cmp(&b.1[0]));
    groups
}

/// `GRID_TOLERANCE`: how far (in z steps) a channel of several planes may sit off the grid.
pub const GRID_TOLERANCE: f64 = 0.1;

/// (t, channel, z) -> focus position.
pub type FocusMap<C> = Vec<((i64, C, i64), Option<f64>)>;

fn focus<C: ChannelKey>(z_at: &FocusMap<C>, t: i64, c: &C, z: i64) -> Option<f64> {
    z_at.iter().find(|((tt, cc, zz), _)| *tt == t && cc == c && *zz == z).and_then(|(_, v)| *v)
}

/// `z_step`: the z step of a channel's planes `zs` at time `t` from their focus positions.
pub fn z_step<C: ChannelKey>(z_at: &FocusMap<C>, t: i64, ch: &C, zs: &[i64]) -> Option<f64> {
    if zs.len() < 2 {
        return None;
    }
    let (a, b) = (focus(z_at, t, ch, zs[0])?, focus(z_at, t, ch, zs[1])?);
    (b != a).then(|| (b - a).abs())
}

/// One image of a field: its planes ((t, c, z) indices -> file), sizes (t, c, z), the
/// channels it holds, its z step in the focus positions' unit, its part index (None: the
/// whole), and whether it can be read (a part off the whole's grid).
#[derive(Debug, Clone)]
pub struct FieldImage<C = i64> {
    pub planes: Vec<((usize, usize, usize), Member)>,
    pub shape: (usize, usize, usize),
    pub channels: Vec<C>,
    pub dz: Option<f64>,
    pub part: Option<usize>,
    pub readable: bool,
}

#[allow(clippy::too_many_arguments)]
fn slots<C: ChannelKey>(z_at: &FocusMap<C>, t0: i64, ch: &C, zs: &[i64], grid: &[Option<f64>], step: Option<f64>, on_grid: bool)
                        -> Option<Vec<(i64, usize)>> {
    if on_grid || grid.len() == 1 {
        return Some(zs.iter().enumerate().map(|(n, z)| (*z, n)).collect());
    }
    let step = step.filter(|s| *s != 0.0)?;
    let grid: Vec<f64> = grid.iter().copied().collect::<Option<Vec<f64>>>()?;
    let mut slot: Vec<(i64, usize)> = Vec::new();
    for z in zs {
        let here = focus(z_at, t0, ch, *z)?;
        let mut n = 0;
        for i in 1..grid.len() {
            if (grid[i] - here).abs() < (grid[n] - here).abs() {
                n = i;
            }
        }
        let limit = if zs.len() == 1 { 0.5 } else { GRID_TOLERANCE };
        if (grid[n] - here).abs() / step > limit || slot.iter().any(|(_, m)| *m == n) {
            return None;
        }
        slot.push((*z, n));
    }
    Some(slot)
}

fn put(planes: &mut Vec<((usize, usize, usize), Member)>, key: (usize, usize, usize), p: &Member) {
    match planes.iter_mut().find(|(k, _)| *k == key) {
        Some(e) => e.1 = p.clone(),
        None => planes.push((key, p.clone())),
    }
}

/// `ragged_field`: one field as its whole image and, when its channels have different z
/// (`parts` from `z_parts`), its parts. `files`: (t, c, z) -> file, in the index's order.
pub fn ragged_field<C: ChannelKey>(files: &[((i64, C, i64), Member)], z_at: &FocusMap<C>, times: &[i64],
                                   parts: &[(Vec<i64>, Vec<C>)]) -> (FieldImage<C>, Vec<FieldImage<C>>) {
    let mut channels: Vec<C> = parts.iter().flat_map(|(_, m)| m.iter().cloned()).collect();
    channels.sort();
    let deepest = (0..parts.len()).fold(0, |best, i| if parts[i].0.len() > parts[best].0.len() { i } else { best });
    let t0 = times[0];
    let (grid_c, grid_zs) = (&parts[deepest].1[0], &parts[deepest].0);
    let grid: Vec<Option<f64>> = grid_zs.iter().map(|z| focus(z_at, t0, grid_c, *z)).collect();
    let step = z_step(z_at, t0, grid_c, grid_zs);
    let ti = |t: i64| times.iter().position(|x| *x == t).unwrap();
    let mut planes: Vec<((usize, usize, usize), Member)> = Vec::new();
    let mut readable = true;
    for (k, (zs, members)) in parts.iter().enumerate() {
        for ch in members {
            let Some(slot) = slots(z_at, t0, ch, zs, &grid, step, k == deepest) else {
                readable = false;
                continue;
            };
            for ((t, c, z), p) in files {
                if c == ch {
                    if let Some((_, n)) = slot.iter().find(|(zz, _)| zz == z) {
                        put(&mut planes, (ti(*t), channels.iter().position(|x| x == ch).unwrap(), *n), p);
                    }
                }
            }
        }
    }
    let whole = FieldImage { planes, shape: (times.len(), channels.len(), grid_zs.len()), channels, dz: step, part: None, readable };
    let mut out = Vec::new();
    if parts.len() > 1 {
        for (k, (zs, members)) in parts.iter().enumerate() {
            let mut planes: Vec<((usize, usize, usize), Member)> = Vec::new();
            for ((t, c, z), p) in files {
                if let Some(ci) = members.iter().position(|x| x == c) {
                    put(&mut planes, (ti(*t), ci, zs.iter().position(|x| x == z).unwrap()), p);
                }
            }
            out.push(FieldImage { planes, shape: (times.len(), members.len(), zs.len()), channels: members.clone(),
                                  dz: z_step(z_at, t0, &members[0], zs), part: Some(k), readable: true });
        }
    }
    (whole, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_and_layout() {
        assert_eq!(row_label(0), "A");
        assert_eq!(row_label(25), "Z");
        assert_eq!(row_label(26), "AA");
        assert_eq!(row_label(31), "AF");
        assert_eq!(layout(8, 12, &[(1, 1)], "x").0, (8, 12));
        let ((r, c), w) = layout(1, 4, &[(2, 5)], "x");
        assert_eq!((r, c), (3, 6));
        assert!(w.unwrap().contains("wells C6 hold images"));
    }

    /// A folder's file types read on several threads are the ones read on one: every
    /// file, and a folder marked for `is_file` to look at.
    #[test]
    fn a_folder_is_typed_the_same_on_several_threads() {
        let dir = std::env::temp_dir().join(format!("mr-files-kinds-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        for k in 0..37 {
            std::fs::write(dir.join(format!("plane {k}.tiff")), b"x").unwrap();
        }
        let entries = crate::text::listing(&dir).unwrap();
        let one = Files::kinds_on(&entries, 1, 0);
        assert_eq!(one.len(), 38);
        assert!(one[&Files::key("sub")]);
        assert!(!one[&Files::key("plane 0.tiff")]);
        for threads in [2, 3, 8, 64] {
            assert_eq!(Files::kinds_on(&entries, threads, 0), one, "{threads} threads");
        }
        // a folder no larger than `serial` stays on one thread, with the same result
        assert_eq!(Files::kinds_on(&entries, 8, 8192), one);
        // outside a ListingScope a listing is checked on one thread
        assert_eq!(crate::text::listing_threads(), 1);
        let mut files = Files::default();
        assert!(files.is_file(&dir.join("plane 36.tiff")));
        assert!(!files.is_file(&dir.join("sub")));
        assert!(!files.is_file(&dir.join("plane 37.tiff")));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
