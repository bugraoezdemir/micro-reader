//! A CZI file's structure (Workplan WP20, task RP1, stage 1): the file header, the
//! subblock directory, the attachment directory, and the check that every
//! directory entry points at its subblock, with recovery when the directory and
//! the data disagree (a damaged file).
//!
//! The same as micro-reader's Python parser (backends/czi.py: `_directory`,
//! `_parse_entry`, `_recover`, `_attachments`), which stays the reference in
//! tests until the port replaces it (decision V-3 = a).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::Path;

use crate::error::{Error, ErrorKind, Result};

pub const MAGIC: &[u8] = b"ZISRAWFILE";
pub const SUBBLOCK_MAGIC: &[u8; 16] = b"ZISRAWSUBBLOCK\0\0";

/// One dimension of a directory entry: start, size, stored size (pyramid levels
/// store fewer pixels than they cover).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Dim {
    pub start: i32,
    pub size: i32,
    pub stored: i32,
}

/// Everything an entry says about its subblock except where it is: two entries
/// (the directory's and the one inside the subblock) describe the same subblock
/// when their keys are equal.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key {
    pub pixel_type: i32,
    pub compression: i32,
    pub pyramid_type: u8,
    /// sorted by name
    pub dims: Vec<(String, Dim)>,
}

/// One subblock directory entry.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    /// dimension -> start, other than X, Y, S (scene) and M (mosaic tile)
    pub plane: BTreeMap<String, i32>,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub stored_width: i32,
    pub stored_height: i32,
    /// S, the scene (0 when the entry has none)
    pub series: i32,
    /// M, the mosaic tile (-1 when the entry has none)
    pub mosaic: i32,
    /// place in the directory
    pub order: usize,
    /// where the subblock segment starts; -1 when a damaged file's subblock was not found
    pub position: i64,
    pub compression: i32,
    pub pixel_type: i32,
    pub pyramid_type: u8,
    /// full resolution, not a pyramid level
    pub level0: bool,
    pub key: Key,
}

/// The directory entry at `data[pos..]` and its size in bytes.
pub fn parse_entry(data: &[u8], pos: usize) -> Result<(Entry, usize)> {
    let need = |n: usize| -> Result<()> {
        if data.len() < pos + n {
            Err(Error::new(ErrorKind::Truncated, "a directory entry ends early"))
        } else {
            Ok(())
        }
    };
    need(32)?;
    let d = &data[pos..];
    if &d[0..2] != b"DV" {
        return Err(Error::new(ErrorKind::Unsupported, format!(
            "CZI directory entry schema {:?}", String::from_utf8_lossy(&d[0..2]))));
    }
    let i32_at = |b: &[u8], o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let pixel_type = i32_at(d, 2);
    let position = i64::from_le_bytes(d[6..14].try_into().unwrap());
    let part = i32_at(d, 14);
    let compression = i32_at(d, 18);
    let pyramid_type = d[22];
    let ndims = i32_at(d, 28);
    if !(0 < ndims && ndims < 64) {
        return Err(Error::new(ErrorKind::Malformed, format!("CZI directory entry with {ndims} dimensions")));
    }
    let ndims = ndims as usize;
    need(32 + 20 * ndims)?;
    let mut dims: Vec<(String, Dim)> = Vec::with_capacity(ndims);
    for j in 0..ndims {
        let e = &d[32 + 20 * j..52 + 20 * j];
        // cp1252: names are ASCII letters in practice
        let name: String = e[0..4].iter().take_while(|&&c| c != 0).map(|&c| c as char).collect();
        let start = i32_at(e, 4);
        let size = i32_at(e, 8);
        let stored = i32_at(e, 16);
        let dim = Dim { start, size, stored: if stored != 0 { stored } else { size } };
        // a repeated name: the last wins, as a Python dict does
        match dims.iter_mut().find(|(n, _)| *n == name) {
            Some(slot) => slot.1 = dim,
            None => dims.push((name, dim)),
        }
    }
    if part != 0 {
        return Err(Error::new(ErrorKind::Unsupported, "multi-part CZI (file parts)"));
    }
    let mut sorted = dims.clone();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let key = Key { pixel_type, compression, pyramid_type, dims: sorted };
    let take = |name: &str| dims.iter().find(|(n, _)| n == name).map(|(_, d)| *d);
    let x = take("X").ok_or_else(|| Error::new(ErrorKind::Malformed, "a directory entry without X"))?;
    let y = take("Y").ok_or_else(|| Error::new(ErrorKind::Malformed, "a directory entry without Y"))?;
    let plane = dims.iter().filter(|(n, _)| !matches!(n.as_str(), "X" | "Y" | "S" | "M"))
        .map(|(n, d)| (n.clone(), d.start)).collect();
    Ok((Entry {
        plane, x: x.start, y: y.start, width: x.size, height: y.size,
        stored_width: x.stored, stored_height: y.stored,
        series: take("S").map_or(0, |d| d.start),
        mosaic: take("M").map_or(-1, |d| d.start),
        order: 0, position, compression, pixel_type, pyramid_type,
        level0: pyramid_type == 0 && (x.stored, y.stored) == (x.size, y.size),
        key,
    }, 32 + 20 * ndims))
}

/// A CZI file, or a CZI embedded in another file (a label or slide preview
/// attachment): `base` is where it starts, `len` its size.
#[derive(Clone, Copy)]
pub struct View<'a> {
    pub f: &'a File,
    pub base: u64,
    pub len: u64,
}

impl<'a> View<'a> {
    pub fn whole(f: &'a File) -> std::io::Result<Self> {
        Ok(Self { f, base: 0, len: f.metadata()?.len() })
    }
}

/// Up to `n` bytes at `offset` of the view (fewer at its end).
fn read_at(v: &View, offset: u64, n: usize) -> std::io::Result<Vec<u8>> {
    let n = n.min(v.len.saturating_sub(offset) as usize);
    let (f, offset) = (v.f, v.base + offset);
    let mut buf = vec![0u8; n];
    let mut done = 0;
    while done < n {
        #[cfg(windows)]
        let k = std::os::windows::fs::FileExt::seek_read(f, &mut buf[done..], offset + done as u64)?;
        #[cfg(unix)]
        let k = std::os::unix::fs::FileExt::read_at(f, &mut buf[done..], offset + done as u64)?;
        if k == 0 {
            break;
        }
        done += k;
    }
    buf.truncate(done);
    Ok(buf)
}

fn i64_at(b: &[u8], o: usize) -> i64 {
    i64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

fn i32_at(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

/// The file header's fields micro-reader uses.
#[derive(Debug, Clone, Copy)]
pub struct Header {
    pub major: i32,
    pub minor: i32,
    pub directory_position: i64,
    pub metadata_position: i64,
    pub attachment_directory_position: i64,
}

pub fn header(f: &View) -> Result<Header> {
    let head = read_at(f, 0, 32 + 80)?;
    if !head.starts_with(MAGIC) {
        return Err(Error::new(ErrorKind::NOT_CZI, "not a CZI file"));
    }
    if head.len() < 112 {
        return Err(Error::new(ErrorKind::Truncated, "the file header ends early (truncated file?)"));
    }
    let b = &head[32..];
    Ok(Header {
        major: i32_at(b, 0), minor: i32_at(b, 4),
        // major, minor, 2 reserved, 2 GUIDs, file part, then these (Python: "<iiii16s16siqqiq")
        directory_position: i64_at(b, 52),
        metadata_position: i64_at(b, 60),
        attachment_directory_position: i64_at(b, 72),
    })
}

/// All subblock directory entries (full resolution and pyramid levels), in order.
pub fn directory(f: &View) -> Result<Vec<Entry>> {
    let h = header(f)?;
    let position = h.directory_position;
    if position == 0 {
        return Err(Error::new(ErrorKind::Malformed, "CZI without a subblock directory"));
    }
    let size = f.len as i64;
    if position + 32 > size {
        return Err(Error::new(ErrorKind::Truncated, format!(
            "the file ends at byte {size}, before its subblock directory at byte {position}: it is \
             truncated (a copy or download that stopped early?). Copy the file again from its source.")));
    }
    let seg = read_at(f, position as u64, 32)?;
    let id: Vec<u8> = seg[..16.min(seg.len())].iter().copied().take_while(|&c| c != 0).collect();
    if seg.len() < 32 || id != b"ZISRAWDIRECTORY" {
        return Err(Error::new(ErrorKind::Malformed, format!(
            "no subblock directory (ZISRAWDIRECTORY) at byte {position}, where the file header says it \
             is: the file is damaged. Copy it again from its source, or save it again in ZEN.")));
    }
    let allocated = i64_at(&seg, 16);
    let used = i64_at(&seg, 24);
    let n = if used != 0 { used } else { allocated }.max(0) as usize;
    let data = read_at(f, position as u64 + 32, n)?;
    if data.len() != n {
        return Err(Error::new(ErrorKind::Truncated, format!(
            "the subblock directory at byte {position} ends early (truncated file?)")));
    }
    if data.len() < 4 {
        return Err(Error::new(ErrorKind::Truncated, format!(
            "the subblock directory at byte {position} ends early (truncated file?)")));
    }
    let count = i32_at(&data, 0).max(0) as usize;
    let mut entries = Vec::with_capacity(count);
    let mut pos = 128;
    for k in 0..count {
        let (mut e, size) = parse_entry(&data, pos).map_err(|e| {
            if e.kind == ErrorKind::Truncated {
                Error::new(ErrorKind::Malformed, format!(
                    "the subblock directory at byte {position} ends inside entry {k} of {count}"))
            } else {
                e
            }
        })?;
        e.order = k;
        entries.push(e);
        pos += size;
    }
    Ok(entries)
}

/// The key of the subblock segment at `position` (the entry stored inside it), or
/// None when no subblock segment starts there.
pub fn inline_key(f: &View, position: i64) -> Option<Key> {
    if position < 0 {
        return None;
    }
    let head = read_at(f, position as u64, 32 + 16 + 32 + 20 * 16).ok()?;
    if head.len() < 16 || &head[..16] != SUBBLOCK_MAGIC {
        return None;
    }
    parse_entry(&head, 32 + 16).ok().map(|(e, _)| e.key)
}

/// What recovery found in a damaged file (`recover`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Damage {
    pub first_bad_offset: i64,
    pub misplaced: usize,
    pub recovered: usize,
    pub unrecoverable: usize,
    pub shifts: Vec<i64>,
    pub series_affected: Vec<i32>,
    pub series_unreadable: Vec<i32>,
    /// the entries (by `order`) that could not be found; their position is -1
    pub unresolved: Vec<usize>,
}

/// Bytes scanned at once for subblock headers.
const SCAN_CHUNK: i64 = 64 << 20;

fn scan(f: &View, start: i64, stop: i64, mut on_hit: impl FnMut(i64) -> bool) {
    let mut pos = start;
    while pos < stop {
        let n = (SCAN_CHUNK.min(stop - pos) + SUBBLOCK_MAGIC.len() as i64) as usize;
        let Ok(buf) = read_at(f, pos as u64, n) else { return };
        let mut from = 0;
        while let Some(i) = find(&buf[from..], SUBBLOCK_MAGIC) {
            if on_hit(pos + (from + i) as i64) {
                return;
            }
            from += i + 1;
        }
        pos += SCAN_CHUNK;
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Checks that every entry of `entries` (the full-resolution ones) points at its
/// subblock, and moves those that do not to where their subblock really is.
///
/// A subblock is accepted only where a subblock segment starts and the entry
/// stored inside it equals the directory's. Fast path: the damage is usually one
/// insertion or removal, so the shift between the first misplaced entries and
/// their subblocks applies to later ones; what is left is matched by scanning the
/// whole file. Entries that stay unfound get position -1. None for a sound file.
pub fn recover(f: &View, entries: &mut [Entry]) -> Result<Option<Damage>> {
    let mut by_position: Vec<usize> = (0..entries.len()).collect();
    by_position.sort_by_key(|&k| entries[k].position);
    let bad: Vec<usize> = by_position.into_iter()
        .filter(|&k| inline_key(f, entries[k].position).as_ref() != Some(&entries[k].key)).collect();
    if bad.is_empty() {
        return Ok(None);
    }
    let first = entries[bad[0]].position;
    let mut unresolved: HashMap<Key, usize> = HashMap::new();
    for &k in &bad {
        unresolved.insert(entries[k].key.clone(), k);
    }
    if unresolved.len() != bad.len() {
        return Err(Error::new(ErrorKind::Malformed,
                              "damaged, and its directory lists the same subblock twice; cannot recover"));
    }
    let series_affected = sorted_unique(bad.iter().map(|&k| entries[k].series));
    let mut shifts: Vec<i64> = Vec::new();
    let size = f.len as i64;

    let settle = |shift: i64, unresolved: &mut HashMap<Key, usize>, entries: &mut [Entry]| {
        let keys: Vec<Key> = unresolved.keys().cloned().collect();
        for key in keys {
            let k = unresolved[&key];
            if inline_key(f, entries[k].position + shift).as_ref() == Some(&key) {
                entries[k].position += shift;
                unresolved.remove(&key);
            }
        }
    };
    // fast path: shifts found near the first misplaced entry
    {
        let lo = (first - (64 << 20)).max(0);
        let hi = size.min(first + (256 << 20));
        let mut hits = Vec::new();
        scan(f, lo, hi, |hit| {
            hits.push(hit);
            false
        });
        for hit in hits {
            if let Some(key) = inline_key(f, hit) {
                if let Some(&k) = unresolved.get(&key) {
                    let shift = hit - entries[k].position;
                    shifts.push(shift);
                    settle(shift, &mut unresolved, entries);
                }
            }
            if unresolved.is_empty() || shifts.len() >= 8 {
                break;
            }
        }
    }
    // fallback: every subblock header in the file
    if !unresolved.is_empty() {
        let mut found: HashMap<Key, Vec<i64>> = HashMap::new();
        scan(f, 0, size, |hit| {
            if let Some(key) = inline_key(f, hit) {
                if unresolved.contains_key(&key) {
                    found.entry(key).or_default().push(hit);
                }
            }
            false
        });
        for (key, hits) in found {
            if hits.len() == 1 {
                if let Some(k) = unresolved.remove(&key) {
                    entries[k].position = hits[0];
                }
            }
        }
    }
    let mut left: Vec<usize> = unresolved.into_values().collect();
    left.sort();
    for &k in &left {
        entries[k].position = -1;
    }
    shifts.sort();
    shifts.dedup();
    Ok(Some(Damage {
        first_bad_offset: first,
        misplaced: bad.len(),
        recovered: bad.len() - left.len(),
        unrecoverable: left.len(),
        shifts,
        series_affected,
        series_unreadable: sorted_unique(left.iter().map(|&k| entries[k].series)),
        unresolved: left.iter().map(|&k| entries[k].order).collect(),
    }))
}

fn sorted_unique(v: impl Iterator<Item = i32>) -> Vec<i32> {
    let mut v: Vec<i32> = v.collect();
    v.sort();
    v.dedup();
    v
}

/// An attachment: name, content type, and where its data lies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attachment {
    pub name: String,
    pub content_type: String,
    pub data_offset: u64,
    pub data_size: u64,
}

fn text(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

/// The attachment directory (empty when there is none).
pub fn attachments(f: &View) -> Result<Vec<Attachment>> {
    let h = match header(f) {
        Ok(h) => h,
        Err(_) => return Ok(Vec::new()),
    };
    let position = h.attachment_directory_position;
    if position <= 0 {
        return Ok(Vec::new());
    }
    let seg = read_at(f, position as u64, 32 + 256)?;
    if !seg.starts_with(b"ZISRAWATTDIR") || seg.len() < 36 {
        return Ok(Vec::new());
    }
    let count = i32_at(&seg, 32).max(0) as usize;
    let table = read_at(f, position as u64 + 32 + 256, 128 * count)?;
    let mut out = Vec::new();
    for e in table.as_chunks::<128>().0 {
        let segment = i64_at(e, 12);
        let name = text(&e[48..128]);
        let content_type = text(&e[40..48]);
        let Ok(head) = read_at(f, segment.max(0) as u64, 40) else { continue };
        if head.len() < 40 || !head.starts_with(b"ZISRAWATTACH") {
            continue;
        }
        let used = i64_at(&head, 24);
        let size = i64_at(&head, 32);
        if 0 < size && size <= used - 256 {
            out.push(Attachment { name, content_type, data_offset: segment as u64 + 32 + 256,
                                  data_size: size as u64 });
        }
    }
    Ok(out)
}

/// Files with at most this many full-resolution subblocks are checked whole at open;
/// larger ones only on a sample (`SAMPLE` entries), and each subblock when it is read.
pub const CHECK_ALL: usize = 1024;
/// Entries a large file is checked on at open: the first and last by position, and
/// the others spread evenly between them.
pub const SAMPLE: usize = 64;

/// What `open_view` runs: `recover` over every entry of a small file; on a large one,
/// `recover` only when an entry of the sample does not point at its subblock (each
/// subblock is checked again when it is read: `Czi::data`). Reading every subblock
/// header took 81 minutes for a 586 GB tile scan of 1.2 million subblocks on NFS.
pub fn check(f: &View, entries: &mut [Entry]) -> Result<Option<Damage>> {
    if entries.len() > CHECK_ALL {
        let mut by_position: Vec<usize> = (0..entries.len()).collect();
        by_position.sort_by_key(|&k| entries[k].position);
        let n = by_position.len();
        let sound = (0..SAMPLE).map(|i| by_position[i * (n - 1) / (SAMPLE - 1)])
            .all(|k| inline_key(f, entries[k].position).as_ref() == Some(&entries[k].key));
        if sound {
            return Ok(None);
        }
    }
    recover(f, entries)
}

/// The pixel data (offset, size) of the subblock at `position`, when the entry stored
/// in its segment header is `key`; None when no subblock starts there or it is
/// another one (the directory is damaged). One read, as `data_range`'s.
pub fn checked_data_range(f: &View, position: i64, key: &Key) -> Result<Option<(u64, u64)>> {
    if position < 0 {
        return Ok(None);
    }
    let head = read_at(f, position as u64, 32 + 16 + 32 + 20 * 16)?;
    if head.len() < 80 || &head[..16] != SUBBLOCK_MAGIC {
        return Ok(None);
    }
    if parse_entry(&head, 32 + 16).ok().map(|(e, _)| e.key).as_ref() != Some(key) {
        return Ok(None);
    }
    data_range_of(&head, position).map(Some)
}

/// A subblock's pixel data: (offset, size), from its segment header.
pub fn data_range(f: &View, position: i64) -> Result<(u64, u64)> {
    if position < 0 {
        return Err(Error::new(ErrorKind::Malformed, "the subblock could not be found in the damaged file"));
    }
    let head = read_at(f, position as u64, 32 + 48)?;
    if head.len() < 80 || text(&head[..16]) != "ZISRAWSUBBLOCK" {
        return Err(Error::new(ErrorKind::Malformed, format!("no subblock at byte {position}")).at(position as u64));
    }
    data_range_of(&head, position)
}

/// `data_range` from the first 80 bytes of the segment at `position`.
fn data_range_of(head: &[u8], position: i64) -> Result<(u64, u64)> {
    let metadata_size = i32_at(head, 32) as i64;
    let data_size = i64_at(head, 40);
    let ndims = i32_at(head, 32 + 44) as i64;
    let offset = position + 32 + 16 + 240.max(32 + 20 * ndims) + metadata_size;
    Ok((offset as u64, data_size as u64))
}

/// A CZI file's structure, opened once.
pub struct CziStructure {
    pub header: Header,
    pub entries: Vec<Entry>,
    pub damage: Option<Damage>,
    pub attachments: Vec<Attachment>,
}

/// The structure of the CZI file at `path`: as micro-reader's Python parser, the
/// check and recovery run over the full-resolution entries (all, when there are none).
pub fn open(path: &Path) -> Result<CziStructure> {
    let f = File::open(path)?;
    open_view(&View::whole(&f)?)
}

/// `open` for a CZI that starts at `base` in its file and is `len` bytes long.
pub fn open_view(f: &View) -> Result<CziStructure> {
    let header = header(f)?;
    let mut entries = directory(f)?;
    let any_level0 = entries.iter().any(|e| e.level0);
    let mut idx: Vec<usize> = (0..entries.len()).filter(|&k| !any_level0 || entries[k].level0).collect();
    // recover works on a slice: gather the checked entries, then put them back
    let mut checked: Vec<Entry> = idx.iter().map(|&k| entries[k].clone()).collect();
    let damage = check(f, &mut checked)?;
    for (k, e) in idx.drain(..).zip(checked) {
        entries[k] = e;
    }
    let attachments = attachments(f)?;
    Ok(CziStructure { header, entries, damage, attachments })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A DV entry: pixel type 1, compression 0, pyramid type `pyramid`, dims X, Y, C, S, M.
    fn entry(pyramid: u8, stored_x: i32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"DV");
        b.extend_from_slice(&1i32.to_le_bytes());
        b.extend_from_slice(&4096i64.to_le_bytes());
        b.extend_from_slice(&0i32.to_le_bytes());
        b.extend_from_slice(&0i32.to_le_bytes());
        b.push(pyramid);
        b.push(0);
        b.extend_from_slice(&[0; 4]);
        let dims: [(&[u8], i32, i32, i32); 5] =
            [(b"X", 10, 64, stored_x), (b"Y", 20, 32, 0), (b"C", 1, 1, 0), (b"S", 2, 1, 0), (b"M", 7, 1, 0)];
        b.extend_from_slice(&(dims.len() as i32).to_le_bytes());
        for (name, start, size, stored) in dims {
            let mut n = [0u8; 4];
            n[..name.len()].copy_from_slice(name);
            b.extend_from_slice(&n);
            b.extend_from_slice(&start.to_le_bytes());
            b.extend_from_slice(&size.to_le_bytes());
            b.extend_from_slice(&0f32.to_le_bytes());
            b.extend_from_slice(&stored.to_le_bytes());
        }
        b
    }

    #[test]
    fn an_entry_gives_its_place_and_key() {
        let (e, size) = parse_entry(&entry(0, 0), 0).unwrap();
        assert_eq!(size, 32 + 20 * 5);
        assert_eq!((e.x, e.y, e.width, e.height, e.stored_width), (10, 20, 64, 32, 64));
        assert_eq!((e.series, e.mosaic, e.position, e.pixel_type), (2, 7, 4096, 1));
        assert_eq!(e.plane.get("C"), Some(&1));
        assert!(e.level0 && !e.plane.contains_key("S"));
        let names: Vec<&str> = e.key.dims.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["C", "M", "S", "X", "Y"]);
    }

    #[test]
    fn a_pyramid_entry_is_not_full_resolution() {
        assert!(!parse_entry(&entry(1, 0), 0).unwrap().0.level0);
        assert!(!parse_entry(&entry(0, 32), 0).unwrap().0.level0);        // stores fewer pixels
    }

    #[test]
    fn a_short_entry_is_an_error() {
        let b = entry(0, 0);
        assert!(parse_entry(&b[..40], 0).is_err());
        assert!(parse_entry(b"DX", 0).is_err());
    }
}
