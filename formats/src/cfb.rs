//! Compound File Binary (OLE2) containers, as micro-reader's Python reader (`_cfb.py`,
//! written from Microsoft's [MS-CFB]) reads them: Olympus OIB now, Zeiss ZVI later.
//!
//! A container is a small file system: fixed-size sectors chained by a FAT, a directory
//! of storages and streams, and the streams smaller than the cutoff in 64-byte mini
//! sectors inside the root entry's stream. Every stream here is a list of *runs* --
//! (offset in the stream, offset in the file, length) of each stretch of consecutive
//! bytes in the file -- so a mini stream's bytes are found in the file too, and any
//! range of any stream is read with positioned reads.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};

pub const MAGIC: &[u8; 8] = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1";
const MAXREGSECT: u32 = 0xFFFF_FFFA;
const NOSTREAM: u32 = 0xFFFF_FFFF;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn quoted(p: &Path) -> String {
    format!("'{}'", p.to_string_lossy().replace('\\', "\\\\"))
}

/// A stream: its size and runs (stream offset, file offset, length).
#[derive(Debug, Clone)]
pub struct Stream {
    pub size: u64,
    pub runs: Vec<(u64, u64, u64)>,
}

impl Stream {
    /// (file offset, length) pieces holding bytes `offset..offset + size`.
    pub fn pieces(&self, offset: u64, size: u64) -> Option<Vec<(u64, u64)>> {
        if offset + size > self.size {
            return None;
        }
        let mut out = Vec::new();
        let mut k = self.runs.partition_point(|r| r.0 <= offset).saturating_sub(1);
        let (mut pos, end) = (offset, offset + size);
        while pos < end {
            let (start, at, len) = *self.runs.get(k)?;
            let take = (start + len).min(end) - pos;
            if take == 0 {
                return None;
            }
            out.push((at + pos - start, take));
            pos += take;
            k += 1;
        }
        Some(out)
    }
}

#[derive(Debug, Clone)]
pub struct CompoundFile {
    pub path: PathBuf,
    /// stream path (`Storage00001/s_C001Z001.tif`) -> stream
    pub streams: BTreeMap<String, Stream>,
}

fn u16at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn u32at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

fn u64at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

pub fn is_cfb(head: &[u8]) -> bool {
    head.len() >= 8 && &head[..8] == MAGIC
}

pub fn open(path: &Path) -> Result<CompoundFile> {
    let file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    // a memory map: an OIB may be gigabytes, and only its sector tables are read here
    let map = if len > 0 { Some(unsafe { memmap2::Mmap::map(&file) }?) } else { None };
    let b: &[u8] = map.as_deref().unwrap_or(&[]);
    if !is_cfb(b) || b.len() < 512 {
        return Err(corrupt(format!("{} is no compound (OLE) file", quoted(path))));
    }
    let major = u16at(b, 26);
    let byte_order = u16at(b, 28);
    let sector = 1usize << u16at(b, 30);
    let mini = 1usize << u16at(b, 32);
    let n_fat = u32at(b, 44) as usize;
    let first_dir = u32at(b, 48);
    let cutoff = u32at(b, 56) as u64;
    let (first_minifat, n_minifat) = (u32at(b, 60), u32at(b, 64));
    let (first_difat, n_difat) = (u32at(b, 68), u32at(b, 72));
    let size_mask: u64 = if major == 3 { 0xFFFF_FFFF } else { u64::MAX };
    if byte_order != 0xFFFE {
        return Err(corrupt(format!("{}: compound file byte order {byte_order:#x}", quoted(path))));
    }
    let sector_at = |s: u32| -> Result<&[u8]> {
        let at = (s as usize + 1) * sector;
        b.get(at..at + sector).ok_or_else(|| corrupt(format!("{}: sector {s} beyond the end of the file", quoted(path))))
    };
    let mut difat: Vec<u32> = (0..109).map(|k| u32at(b, 76 + 4 * k)).collect();
    let mut sect = first_difat;
    for _ in 0..n_difat {
        if sect >= MAXREGSECT {
            break;
        }
        let d = sector_at(sect)?;
        let vals: Vec<u32> = (0..sector / 4).map(|k| u32at(d, 4 * k)).collect();
        difat.extend_from_slice(&vals[..vals.len() - 1]);
        sect = *vals.last().unwrap();
    }
    let mut fat: Vec<u32> = Vec::new();
    for &s in difat.iter().take(n_fat).filter(|&&s| s < MAXREGSECT) {
        let d = sector_at(s)?;
        fat.extend((0..sector / 4).map(|k| u32at(d, 4 * k)));
    }
    let chain = |start: u32| -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut s = start;
        while s < MAXREGSECT {
            if !seen.insert(s) || s as usize >= fat.len() {
                return Err(corrupt(format!("{}: broken sector chain at {s}", quoted(path))));
            }
            out.push(s);
            s = fat[s as usize];
        }
        Ok(out)
    };
    // the directory
    let mut entries: Vec<&[u8]> = Vec::new();
    for s in chain(first_dir)? {
        let d = sector_at(s)?;
        for k in (0..d.len()).step_by(128) {
            entries.push(&d[k..k + 128]);
        }
    }
    let mut minifat: Vec<u32> = Vec::new();
    if n_minifat > 0 && first_minifat < MAXREGSECT {
        for s in chain(first_minifat)? {
            let d = sector_at(s)?;
            minifat.extend((0..d.len() / 4).map(|k| u32at(d, 4 * k)));
        }
    }
    let runs_of = |start: u32, size: u64| -> Result<Vec<(u64, u64, u64)>> {
        let mut runs: Vec<(u64, u64, u64)> = Vec::new();
        let mut offset = 0u64;
        for s in chain(start)? {
            let at = (s as u64 + 1) * sector as u64;
            if offset >= size {
                break;
            }
            let len = (sector as u64).min(size - offset);
            match runs.last_mut() {
                Some(r) if r.1 + r.2 == at => r.2 += len,
                _ => runs.push((offset, at, len)),
            }
            offset += len;
        }
        if offset < size {
            return Err(corrupt(format!("{}: a stream's sectors end before its size", quoted(path))));
        }
        Ok(runs)
    };
    let root = *entries.first().ok_or_else(|| corrupt(format!("{}: no directory", quoted(path))))?;
    let root_size = u64at(root, 120) & size_mask;
    let root_stream = Stream { size: root_size, runs: if root_size > 0 { runs_of(u32at(root, 116), root_size)? } else { Vec::new() } };
    let mini_runs = |start: u32, size: u64| -> Result<Vec<(u64, u64, u64)>> {
        let mut runs: Vec<(u64, u64, u64)> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let (mut s, mut offset) = (start, 0u64);
        while s < MAXREGSECT && offset < size {
            if !seen.insert(s) || s as usize >= minifat.len() {
                return Err(corrupt(format!("{}: broken mini sector chain at {s}", quoted(path))));
            }
            let len = (mini as u64).min(size - offset);
            let pieces = root_stream.pieces(s as u64 * mini as u64, len)
                .ok_or_else(|| corrupt(format!("{}: a mini sector beyond the mini stream", quoted(path))))?;
            for (at, n) in pieces {
                match runs.last_mut() {
                    Some(r) if r.1 + r.2 == at => r.2 += n,
                    _ => runs.push((offset, at, n)),
                }
                offset += n;
            }
            s = minifat[s as usize];
        }
        if offset < size {
            return Err(corrupt(format!("{}: a stream's mini sectors end before its size", quoted(path))));
        }
        Ok(runs)
    };
    let mut streams = BTreeMap::new();
    // walk the red-black trees: (entry, path prefix)
    let mut seen = std::collections::HashSet::new();
    let mut stack: Vec<(u32, String)> = vec![(u32at(root, 76), String::new())];
    while let Some((sid, prefix)) = stack.pop() {
        if sid == NOSTREAM || !seen.insert(sid) || sid as usize >= entries.len() {
            continue;
        }
        let e = entries[sid as usize];
        let name_len = u16at(e, 64) as usize;
        let kind = e[66];
        let (left, right, child) = (u32at(e, 68), u32at(e, 72), u32at(e, 76));
        let (start, size) = (u32at(e, 116), u64at(e, 120) & size_mask);
        stack.push((left, prefix.clone()));
        stack.push((right, prefix.clone()));
        let n = name_len.saturating_sub(2).min(64);
        let units: Vec<u16> = e[..n].as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        let name = format!("{prefix}{}", String::from_utf16_lossy(&units));
        match kind {
            1 => stack.push((child, format!("{name}/"))),
            2 => {
                let runs = if size < cutoff { mini_runs(start, size)? } else { runs_of(start, size)? };
                streams.insert(name, Stream { size, runs });
            }
            _ => {}
        }
    }
    Ok(CompoundFile { path: path.to_path_buf(), streams })
}
