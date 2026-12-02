//! An OIR file's blocks (ported from micro-reader's backends/oir.py, whose
//! block-index parsing is reduced from oirfile, BSD-3-Clause, Copyright (c)
//! 2025-2026 Christoph Gohlke).

use std::fs::File;
use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};

pub const MAGIC: &[u8; 16] = b"OLYMPUSRAWFORMAT";
const BLOCK_METADATA: u32 = 0;
const BLOCK_FRAMEPROPERTIES: u32 = 1;
const BLOCK_UID: u32 = 3;
const BLOCK_PIXEL: u32 = 4;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

/// Python's `repr` of a path string, as the reader's messages quote it.
fn quoted(p: &Path) -> String {
    format!("'{}'", p.to_string_lossy().replace('\\', "\\\\"))
}

/// What one OIR file holds (`_scan`).
#[derive(Debug, Clone, Default)]
pub struct Scan {
    /// (UID, file index, offset of the pixel bytes, their length)
    pub pairs: Vec<(String, usize, u64, u64)>,
    /// the frame-properties XML of each FRAMEPROPERTIES block
    pub frames: Vec<String>,
    /// the lsmimage XML of the METADATA blocks
    pub lsm: Vec<String>,
    /// channel GUID -> its lookup table's (red, green, blue) contrast, in [0, 1]
    pub luts: Vec<(String, (f64, f64, f64))>,
}

fn read_at(f: &File, offset: u64, n: usize) -> std::io::Result<Vec<u8>> {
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

fn u32le(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if from > hay.len() || needle.len() > hay.len() {
        return None;
    }
    hay[from..].windows(needle.len()).position(|w| w == needle).map(|k| k + from)
}

fn rfind(hay: &[u8], needle: u8) -> Option<usize> {
    hay.iter().rposition(|&c| c == needle)
}

/// A lowercase GUID (8-4-4-4-12 hex digits) at `i`.
fn guid_at(b: &[u8], i: usize) -> bool {
    if i + 36 > b.len() {
        return false;
    }
    (0..36).all(|k| {
        let c = b[i + k];
        if matches!(k, 8 | 13 | 18 | 23) { c == b'-' } else { c.is_ascii_digit() || (b'a'..=b'f').contains(&c) }
    })
}

fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// `LUT_PATTERN.finditer`: (GUID, the `<lut:LUT ...</lut:LUT>` body) after a GUID, up
/// to 64 bytes without '<', an XML declaration and whitespace.
fn lut_matches(b: &[u8]) -> Vec<(String, std::ops::Range<usize>)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if !guid_at(b, i) {
            i += 1;
            continue;
        }
        let j = i + 36;
        let found = (|| {
            let lt = (j..b.len().min(j + 65)).find(|&k| b[k] == b'<')?;
            if !b[lt..].starts_with(b"<?xml") {
                return None;
            }
            let gt = (lt + 5..b.len()).find(|&k| b[k] == b'>')?;
            let mut k = gt + 1;
            while k < b.len() && is_space(b[k]) {
                k += 1;
            }
            if !b[k..].starts_with(b"<lut:LUT") {
                return None;
            }
            let end = find(b, b"</lut:LUT>", k + 8)? + 10;
            Some((k, end))
        })();
        match found {
            Some((s, e)) => {
                out.push((String::from_utf8_lossy(&b[i..j]).into_owned(), s..e));
                i = e;
            }
            None => i += 1,
        }
    }
    out
}

/// `LUT_CONTRAST.search(body, pos)`: the first `<lut:contrast>value</lut:contrast>` from `pos`.
fn contrast(body: &[u8], pos: Option<usize>) -> Option<f64> {
    let mut k = pos.unwrap_or(0);
    loop {
        let s = find(body, b"<lut:contrast>", k)?;
        let v0 = s + 14;
        let v1 = (v0..body.len()).find(|&x| body[x] == b'<')?;
        if body[v1..].starts_with(b"</lut:contrast>") {
            let t = std::str::from_utf8(&body[v0..v1]).ok()?;
            return crate::value::py_float(t);
        }
        k = s + 1;
    }
}

/// `_scan(path, file_index)`: the blocks of one OIR file.
pub fn scan(path: &Path, file_index: usize) -> Result<Scan> {
    let f = File::open(path)?;
    let actual = f.metadata()?.len();
    let head = read_at(&f, 0, 48)?;
    if head.len() < 48 || &head[..16] != MAGIC {
        return Err(corrupt(format!("{} is not an OIR file", quoted(path))));
    }
    let file_size = u64::from_le_bytes(head[32..40].try_into().unwrap());
    let index_pos = u64::from_le_bytes(head[40..48].try_into().unwrap());
    if actual < file_size {
        return Err(corrupt(format!("{} is truncated: its header gives {file_size} bytes, the file has {actual}",
                                   quoted(path))));
    }
    let index = read_at(&f, index_pos, file_size.saturating_sub(index_pos) as usize)?;
    let mut offsets = Vec::new();
    let usable = if index.len() >= 4 { (index.len() - 4) / 8 * 8 } else { 0 };
    for k in 0..usable / 8 {
        let o = u64::from_le_bytes(index[4 + 8 * k..12 + 8 * k].try_into().unwrap());
        if o == 0 || o > file_size {
            break;
        }
        offsets.push(o);
    }
    let mut out = Scan::default();
    let mut i = 0;
    while i < offsets.len() {
        let header = read_at(&f, offsets[i], 20)?;
        if header.len() < 8 {
            break;
        }
        let (length, kind) = (u32le(&header, 0), u32le(&header, 4));
        if kind == BLOCK_UID && header.len() == 20 && i + 1 < offsets.len() {
            let uid_len = u32le(&header, 16) as usize;
            let raw = read_at(&f, offsets[i] + 20, uid_len)?;
            if !raw.is_ascii() {
                return Err(corrupt(format!("{}: a block UID that is not ASCII", quoted(path))));
            }
            let uid = String::from_utf8(raw).unwrap();
            let p = read_at(&f, offsets[i + 1], 8)?;
            if p.len() < 8 {
                return Err(corrupt(format!("{}: a pixel block header cut short", quoted(path))));
            }
            let (plen, ptype) = (u32le(&p, 0), u32le(&p, 4));
            if ptype == BLOCK_PIXEL {
                out.pairs.push((uid, file_index, offsets[i + 1] + 8, plen as u64));
                i += 2;
                continue;
            }
        } else if kind == BLOCK_FRAMEPROPERTIES {
            let content = read_at(&f, offsets[i] + 8, length as usize)?;
            if let Some(start) = find(&content, b"<?xml", 0) {
                let text = std::str::from_utf8(&content[start..])
                    .map_err(|_| corrupt(format!("{}: frame properties that are not UTF-8", quoted(path))))?;
                out.frames.push(text.to_string());
            }
        } else if kind == BLOCK_METADATA {
            let content = read_at(&f, offsets[i] + 8, length as usize)?;
            let mut starts = Vec::new();
            let mut k = 0;
            while let Some(s) = find(&content, b"<?xml", k) {
                starts.push(s);
                k = s + 5;
            }
            for (n, &s) in starts.iter().enumerate() {
                let piece = &content[s + 5..*starts.get(n + 1).unwrap_or(&content.len())];
                let end = rfind(piece, b'>').map_or(0, |e| e + 1);
                let mut xml = b"<?xml".to_vec();
                xml.extend_from_slice(&piece[..end]);
                if find(&xml[..xml.len().min(200)], b"lsmimage:", 0).is_some() {
                    out.lsm.push(String::from_utf8_lossy(&xml).into_owned());
                }
            }
            for (guid, range) in lut_matches(&content) {
                let body = &content[range];
                let rgb: Vec<Option<f64>> = [&b"red"[..], b"green", b"blue"].iter().map(|c| {
                    let mut tag = b"<lut:".to_vec();
                    tag.extend_from_slice(c);
                    tag.push(b'>');
                    contrast(body, find(body, &tag, 0))
                }).collect();
                if rgb.iter().all(Option::is_some) && !out.luts.iter().any(|(g, _)| *g == guid) {
                    let v: Vec<f64> = rgb.into_iter().map(|x| x.unwrap().clamp(0.0, 1.0)).collect();
                    out.luts.push((guid, (v[0], v[1], v[2])));
                }
            }
        }
        i += 1;
    }
    Ok(out)
}

/// `_continuations(path)`: the continuation files (`<stem>_00001`, ... in any letter
/// case) in number order, and the numbers missing before the last.
pub fn continuations(path: &Path) -> (Vec<PathBuf>, Vec<u32>) {
    let folder = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let stem = path.file_stem().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
    let Ok(rd) = std::fs::read_dir(if folder.as_os_str().is_empty() { Path::new(".") } else { &folder }) else {
        return (Vec::new(), Vec::new());
    };
    let mut names: Vec<String> = rd.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    let mut numbered: std::collections::BTreeMap<u32, PathBuf> = std::collections::BTreeMap::new();
    for name in names {
        let c: Vec<char> = name.chars().collect();
        if c.len() < 7 || c[c.len() - 6] != '_' || !c[c.len() - 5..].iter().all(|x| x.is_ascii_digit()) {
            continue;
        }
        let s: String = c[..c.len() - 6].iter().collect();
        let n: u32 = c[c.len() - 5..].iter().collect::<String>().parse().unwrap();
        if s.to_lowercase() == stem && n > 0 {
            numbered.entry(n).or_insert_with(|| folder.join(&name));
        }
    }
    let last = numbered.keys().max().copied().unwrap_or(0);
    let missing = (1..=last).filter(|n| !numbered.contains_key(n)).collect();
    (numbered.into_values().collect(), missing)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lut_pattern() {
        let b = b"xx0123abcd-0000-1111-2222-333344445555 <?xml version=\"1.0\"?>\n<lut:LUT><lut:red><lut:contrast>0.5</lut:contrast></lut:red></lut:LUT>";
        let m = lut_matches(b);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].0, "0123abcd-0000-1111-2222-333344445555");
        let body = &b[m[0].1.clone()];
        assert_eq!(contrast(body, find(body, b"<lut:red>", 0)), Some(0.5));
    }
}
