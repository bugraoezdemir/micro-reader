//! Olympus FluoView OIF and OIB (Workplan WP20, task RP4), as micro-reader's Python
//! reader (backends/oif.py, after oiffile, BSD-3) reads them:
//!
//! - OIF: the settings file `<name>.oif` (INI, UTF-16 with BOM or UTF-8) and its storage
//!   folder `<name>.oif.files/` with one TIFF per plane (`s_C001Z002T003.tif`), LUTs, ...
//! - OIB: the same files as streams of one compound file (`crate::cfb`); `OibInfo.txt`
//!   names each stream and the main settings stream.
//!
//! Here: the settings, the file set (names, bytes, where each byte range lies in which
//! file), a plane TIFF's layout (classic TIFF, one sample, strips), LUT colours, and
//! read plans for the engine's raw codec. Which plane is which, the sizes and the
//! metadata stay one logic in the Python backend on both routes.

pub mod model;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::cfb::{self, CompoundFile};
use crate::error::{Error, ErrorKind, Result};
use crate::model::PLAN_COLUMNS;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn quoted(p: &str) -> String {
    format!("'{}'", p.replace('\\', "\\\\"))
}

const LUT_MARKER: &str = "[ColorLUTData]";
const OIB_INFO: &str = "OibInfo.txt";

/// Python's str.splitlines boundaries.
fn is_line_break(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn rfind(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).rposition(|w| w == needle)
}

fn utf16(s: &str) -> Vec<u8> {
    s.encode_utf16().flat_map(|u| u.to_le_bytes()).collect()
}

/// Settings sections in file order, keys in first-seen order, the last value of a key.
pub type Settings = Vec<(String, Vec<(String, String)>)>;

/// `settings(data)`: an Olympus settings file as sections of (key, value); quotes
/// removed; a `[ColorLUTData]` section (binary) ends the text.
pub fn settings(data: &[u8]) -> Settings {
    let text = if data.len() >= 2 && data[..2] == [0xFF, 0xFE] {
        let body = &data[2..];
        let cut = find(data, &utf16(LUT_MARKER)).map(|c| c.saturating_sub(2)).unwrap_or(body.len());
        let body = &body[..cut.min(body.len())];
        let units: Vec<u16> = body.chunks(2).map(|c| if c.len() == 2 { u16::from_le_bytes([c[0], c[1]]) } else { 0xFFFD }).collect();
        String::from_utf16_lossy(&units)
    } else {
        let cut = find(data, LUT_MARKER.as_bytes()).unwrap_or(data.len());
        String::from_utf8_lossy(&data[..cut]).into_owned()
    };
    let mut out: Settings = Vec::new();
    let mut section: Option<usize> = None;
    let mut rest = text.as_str();
    loop {
        let (line, next) = match rest.find(is_line_break) {
            Some(k) => {
                let c = rest[k..].chars().next().unwrap();
                let mut n = k + c.len_utf8();
                if c == '\r' && rest[n..].starts_with('\n') {
                    n += 1;
                }
                (&rest[..k], Some(&rest[n..]))
            }
            None => (rest, None),
        };
        let line = line.trim();
        if line.starts_with('[') && line.ends_with(']') {
            let name = if line.len() >= 2 { &line[1..line.len() - 1] } else { "" };
            section = Some(match out.iter().position(|(n, _)| n == name) {
                Some(k) => k,
                None => {
                    out.push((name.to_string(), Vec::new()));
                    out.len() - 1
                }
            });
        } else if let (Some(k), Some(eq)) = (section, line.find('=')) {
            let (key, value) = (line[..eq].trim().to_string(), line[eq + 1..].trim().trim_matches('"').to_string());
            let sec = &mut out[k].1;
            match sec.iter_mut().find(|(n, _)| *n == key) {
                Some(slot) => slot.1 = value,
                None => sec.push((key, value)),
            }
        }
        match next {
            Some(n) if !n.is_empty() => rest = n,
            _ => break,
        }
    }
    out
}

/// `lut_color`: (r, g, b) of a LUT file's last entry (stored B G R A).
pub fn lut_color(data: &[u8]) -> Option<(u8, u8, u8)> {
    let mut m16 = utf16(LUT_MARKER);
    m16.extend(utf16("\r\n"));
    let m8 = format!("{LUT_MARKER}\r\n").into_bytes();
    for marker in [m16, m8] {
        if let Some(at) = rfind(data, &marker) {
            let table = &data[at + marker.len()..];
            if table.len() >= 4 && table.len().is_multiple_of(4) {
                let e = &table[table.len() - 4..];
                return Some((e[2], e[1], e[0]));
            }
        }
    }
    None
}

#[derive(Debug, Clone)]
enum Store {
    /// the storage folder: name -> path
    Folder(BTreeMap<String, PathBuf>),
    /// the compound file and its streams by OIF name (in OibInfo order)
    Oib { cfb: CompoundFile, names: Vec<(String, String)> },
}

/// A plane TIFF's layout.
#[derive(Debug, Clone)]
pub struct Layout {
    pub rows: u64,
    pub cols: u64,
    /// numpy dtype with byte order ("<u2", ">u2", "|u1", ...)
    pub dtype: String,
    pub itemsize: u64,
    pub big_endian: bool,
    pub raw: bool,
    pub offsets: Vec<u64>,
    pub counts: Vec<u64>,
    pub rows_per_strip: u64,
    /// Compression, Predictor and FillOrder tags; tiles (a plane not raw is decoded
    /// from these, Workplan MR56 stage 6)
    pub compression: u64,
    pub predictor: u64,
    pub fillorder: u64,
    pub tiled: bool,
    pub bits: u64,
}

#[derive(Debug, Clone)]
pub struct Oif {
    pub path: PathBuf,
    pub format: &'static str,
    store: Store,
    pub main_name: Option<String>,
    handles: Handles,
}

/// Files kept open for `read` (at most `HANDLES_KEPT`, the least recently used closed first):
/// a plane's layout alone is three reads, and on a network file system every open is a
/// round trip to the server (an OIB of 100 planes opened 308 times took 90 ms more on NFS
/// than on a local disk, 2026-12-01). Reads are positional, so threads share a handle.
/// `forget` closes them (the file closed: Windows would keep them from being deleted).
#[derive(Clone, Default)]
struct Handles(std::sync::Arc<std::sync::Mutex<Vec<OpenFile>>>);

/// A file of the store (its number in `files`) and its open handle.
type OpenFile = (usize, std::sync::Arc<std::fs::File>);

const HANDLES_KEPT: usize = 64;

impl std::fmt::Debug for Handles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Handles")
    }
}

impl Handles {
    fn get(&self, k: usize, path: &Path) -> std::io::Result<std::sync::Arc<std::fs::File>> {
        let mut open = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = open.iter().position(|(j, _)| *j == k) {
            let entry = open.remove(i);
            let f = entry.1.clone();
            open.push(entry);
            return Ok(f);
        }
        let f = std::sync::Arc::new(std::fs::File::open(path)?);
        open.push((k, f.clone()));
        if open.len() > HANDLES_KEPT {
            open.remove(0);
        }
        Ok(f)
    }

    fn clear(&self) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

pub fn is_oib(head: &[u8]) -> bool {
    cfb::is_cfb(head)
}

/// The OIB at `path` (a compound file with `OibInfo.txt`), or the OIF whose storage
/// folder is `folder`.
pub fn open(path: &Path, folder: Option<&Path>) -> Result<Oif> {
    let p = path.to_string_lossy().into_owned();
    let head = {
        use std::io::Read;
        let mut h = [0u8; 8];
        let mut f = std::fs::File::open(path)?;
        let n = f.read(&mut h)?;
        h[..n].to_vec()
    };
    let lower = p.to_lowercase();
    if lower.ends_with(".oib") || is_oib(&head) {
        let c = cfb::open(path)?;
        let info = c.streams.get(OIB_INFO)
            .ok_or_else(|| unsupported(format!("{}: a compound file without {OIB_INFO} (no OIB)", quoted(&p))))?;
        let bytes = read_runs(path, info, 0, info.size)?;
        let s = settings(&bytes);
        let info = s.iter().find(|(n, _)| n == "OibSaveInfo").map(|(_, v)| v.clone()).unwrap_or_default();
        let main = info.iter().find(|(k, _)| k == "MainFileName").map(|(_, v)| v.clone());
        let mut names: Vec<(String, String)> = Vec::new();
        let mut main_name = None;
        for (key, value) in &info {
            if !key.starts_with("Stream") {
                continue;
            }
            let (storage, name) = match value.rfind('/') {
                Some(k) => (&value[..k], &value[k + 1..]),
                None => ("", value.as_str()),
            };
            let stream = if storage.is_empty() { key.clone() } else { format!("{storage}/{key}") };
            if c.streams.contains_key(&stream) {
                let oif_name = if storage.is_empty() { value.clone() } else { name.to_string() };
                match names.iter_mut().find(|(n, _)| *n == oif_name) {
                    Some(slot) => slot.1 = stream,
                    None => names.push((oif_name, stream)),
                }
                if Some(key) == main.as_ref() {
                    main_name = Some(value.clone());
                }
            }
        }
        if main.is_none() || main_name.is_none() {
            return Err(corrupt(format!("{}: {OIB_INFO} names no main settings stream", quoted(&p))));
        }
        return Ok(Oif { path: path.to_path_buf(), format: "oib", store: Store::Oib { cfb: c, names }, main_name,
                        handles: Handles::default() });
    }
    let folder = folder.ok_or_else(|| corrupt(format!("{}: its storage folder is missing", quoted(&p))))?;
    let mut files = BTreeMap::new();
    for e in std::fs::read_dir(folder)?.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        files.insert(name.clone(), folder.join(&name));
    }
    Ok(Oif { path: path.to_path_buf(), format: "oif", store: Store::Folder(files), main_name: None, handles: Handles::default() })
}

fn read_runs(path: &Path, s: &cfb::Stream, offset: u64, size: u64) -> Result<Vec<u8>> {
    let pieces = s.pieces(offset, size).ok_or_else(|| corrupt(format!("{}: bytes {offset}:{} of a {}-byte stream", quoted(&path.to_string_lossy()), offset + size, s.size)))?;
    let f = std::fs::File::open(path)?;
    let mut out = Vec::with_capacity(size as usize);
    for (at, n) in pieces {
        let start = out.len();
        out.resize(start + n as usize, 0);
        read_exact_at(&f, &mut out[start..], at)?;
    }
    Ok(out)
}

fn read_exact_at(f: &std::fs::File, buf: &mut [u8], offset: u64) -> Result<()> {
    let mut done = 0;
    while done < buf.len() {
        #[cfg(windows)]
        let k = std::os::windows::fs::FileExt::seek_read(f, &mut buf[done..], offset + done as u64)?;
        #[cfg(unix)]
        let k = std::os::unix::fs::FileExt::read_at(f, &mut buf[done..], offset + done as u64)?;
        if k == 0 {
            return Err(corrupt(format!("bytes {}:{} beyond the end of the file", offset, offset + buf.len() as u64)));
        }
        done += k;
    }
    Ok(())
}

impl Oif {
    /// The file set's names (sorted for a folder, OibInfo order for an OIB).
    pub fn names(&self) -> Vec<String> {
        match &self.store {
            Store::Folder(f) => f.keys().cloned().collect(),
            Store::Oib { names, .. } => names.iter().map(|(n, _)| n.clone()).collect(),
        }
    }

    /// The files plan rows number: the OIB, or the folder's files in `names` order.
    pub fn files(&self) -> Vec<PathBuf> {
        match &self.store {
            Store::Folder(f) => f.values().cloned().collect(),
            Store::Oib { .. } => vec![self.path.clone()],
        }
    }

    pub fn size(&self, name: &str) -> Option<u64> {
        match &self.store {
            Store::Folder(f) => f.get(name).and_then(|p| std::fs::metadata(p).ok()).map(|m| m.len()),
            Store::Oib { cfb, names } => names.iter().find(|(n, _)| n == name).and_then(|(_, s)| cfb.streams.get(s)).map(|s| s.size),
        }
    }

    /// (file number, file offset, length) pieces holding bytes `offset..offset + size` of `name`.
    pub fn pieces(&self, name: &str, offset: u64, size: u64) -> Result<Vec<(usize, u64, u64)>> {
        match &self.store {
            Store::Folder(f) => {
                let k = f.keys().position(|n| n == name).ok_or_else(|| corrupt(format!("no file {name:?}")))?;
                Ok(vec![(k, offset, size)])
            }
            Store::Oib { cfb, names } => {
                let s = names.iter().find(|(n, _)| n == name).and_then(|(_, s)| cfb.streams.get(s))
                    .ok_or_else(|| corrupt(format!("no stream {name:?}")))?;
                let p = s.pieces(offset, size).ok_or_else(|| corrupt(format!("bytes {offset}:{} of a {}-byte stream", offset + size, s.size)))?;
                Ok(p.into_iter().map(|(a, n)| (0, a, n)).collect())
            }
        }
    }

    /// Bytes `offset..offset + size` of `name`.
    pub fn read(&self, name: &str, offset: u64, size: u64) -> Result<Vec<u8>> {
        let files = self.files();
        let mut out = vec![0u8; size as usize];
        let mut done = 0usize;
        for (k, at, n) in self.pieces(name, offset, size)? {
            let f = self.handles.get(k, &files[k])?;
            read_exact_at(&f, &mut out[done..done + n as usize], at)?;
            done += n as usize;
        }
        Ok(out)
    }

    /// Close the files `read` keeps open (the next read opens them again).
    pub fn forget(&self) {
        self.handles.clear();
    }

    /// The whole of `name`.
    pub fn read_all(&self, name: &str) -> Result<Vec<u8>> {
        let n = self.size(name).ok_or_else(|| corrupt(format!("no file {name:?}")))?;
        self.read(name, 0, n)
    }

    /// The main settings file's bytes.
    pub fn main(&self) -> Result<Vec<u8>> {
        match &self.main_name {
            Some(m) => self.read_all(m),
            None => Ok(std::fs::read(&self.path)?),
        }
    }

    /// `_Layout`: the plane TIFF's layout (classic TIFF; one sample, no depth).
    pub fn layout(&self, name: &str) -> Result<Layout> {
        let size = self.size(name).ok_or_else(|| corrupt(format!("no file {name:?}")))?;
        let head = self.read(name, 0, 8.min(size))?;
        if head.len() < 8 {
            return Err(corrupt(format!("{}: not a TIFF", quoted(name))));
        }
        let big = match &head[..2] {
            b"II" => false,
            b"MM" => true,
            _ => return Err(corrupt(format!("{}: not a TIFF", quoted(name)))),
        };
        let u16v = |b: &[u8]| if big { u16::from_be_bytes([b[0], b[1]]) } else { u16::from_le_bytes([b[0], b[1]]) };
        let u32v = |b: &[u8]| if big { u32::from_be_bytes(b[..4].try_into().unwrap()) } else { u32::from_le_bytes(b[..4].try_into().unwrap()) };
        if u16v(&head[2..4]) != 42 {
            return Err(unsupported(format!("{}: not a classic TIFF", quoted(name))));
        }
        let ifd = u32v(&head[4..8]) as u64;
        let count_b = self.read(name, ifd, 2)?;
        let n = u16v(&count_b) as u64;
        let entries = self.read(name, ifd + 2, n * 12)?;
        let mut tags: BTreeMap<u16, Vec<u64>> = BTreeMap::new();
        for k in 0..n as usize {
            let e = &entries[12 * k..12 * k + 12];
            let (tag, typ, count) = (u16v(&e[0..2]), u16v(&e[2..4]), u32v(&e[4..8]) as u64);
            let width = match typ { 1 | 2 | 6 | 7 => 1, 3 | 8 => 2, 4 | 9 | 11 => 4, 5 | 10 | 12 => 8, _ => 0 };
            if width == 0 || !matches!(tag, 256 | 257 | 258 | 259 | 266 | 273 | 277 | 278 | 279 | 284 | 317 | 322 | 323 | 339 | 32997) {
                continue;
            }
            let total = width * count;
            let data = if total <= 4 { e[8..8 + total as usize].to_vec() } else { self.read(name, u32v(&e[8..12]) as u64, total)? };
            let vals: Vec<u64> = (0..count as usize).map(|i| {
                let b = &data[i * width as usize..];
                match width { 1 => b[0] as u64, 2 => u16v(b) as u64, 4 => u32v(b) as u64, _ => 0 }
            }).collect();
            tags.insert(tag, vals);
        }
        let one = |t: u16, d: u64| tags.get(&t).and_then(|v| v.first().copied()).unwrap_or(d);
        let (cols, rows) = (one(256, 0), one(257, 0));
        let samples = one(277, 1);
        let depth = one(32997, 1);
        if samples != 1 || depth != 1 {
            return Err(unsupported(format!("{}: plane TIFF with samples or depth (1, {depth}, {rows}, {cols}, {samples})", quoted(name))));
        }
        let bits = one(258, 1);
        let format = one(339, 1);
        let (kind, itemsize) = match (format, bits) {
            (1, b) if b <= 8 => ("u", 1),
            (1, b) if b <= 16 => ("u", 2),
            (1, b) if b <= 32 => ("u", 4),
            (1, _) => ("u", 8),
            (2, b) if b <= 8 => ("i", 1),
            (2, b) if b <= 16 => ("i", 2),
            (2, b) if b <= 32 => ("i", 4),
            (2, _) => ("i", 8),
            (3, 16) => ("f", 2),
            (3, 32) => ("f", 4),
            (3, 64) => ("f", 8),
            _ => return Err(unsupported(format!("{}: sample format {format}, {bits} bits", quoted(name)))),
        };
        let order = if itemsize == 1 { "|" } else if big { ">" } else { "<" };
        let tiled = tags.contains_key(&322);
        let raw = one(259, 1) == 1 && one(266, 1) == 1 && bits == 8 * itemsize && !tiled;
        let rps = one(278, rows).min(rows.max(1));
        Ok(Layout {
            rows, cols, dtype: format!("{order}{kind}{itemsize}"), itemsize, big_endian: big, raw,
            offsets: tags.get(&273).cloned().unwrap_or_default(), counts: tags.get(&279).cloned().unwrap_or_default(),
            rows_per_strip: if rps == 0 { rows } else { rps },
            compression: one(259, 1), predictor: one(317, 1), fillorder: one(266, 1), tiled, bits,
        })
    }

    /// The engine's rows for rows `y`, columns `x` of plane `name` (raw layout `l`): `dst`
    /// the plane's byte offset in the output, `strides` its y and x strides. CODEC 0: raw.
    #[allow(clippy::too_many_arguments)]
    pub fn plan(&self, name: &str, l: &Layout, y: (u64, u64), x: (u64, u64), dst: i64, strides: [i64; 2],
                rows: &mut Vec<[i64; PLAN_COLUMNS]>) -> Result<()> {
        if y.0 >= y.1 || x.0 >= x.1 {
            return Ok(());
        }
        let (item, w, rps) = (l.itemsize, l.cols, l.rows_per_strip);
        let row = w * item;
        for strip in y.0 / rps..=(y.1 - 1) / rps {
            let (r0, r1) = (y.0.max(strip * rps), y.1.min((strip + 1) * rps));
            let (&start, &count) = (l.offsets.get(strip as usize).ok_or_else(|| corrupt(format!("{}: plane {}: no strip {strip}", quoted(&self.path.to_string_lossy()), quoted(name))))?,
                                    l.counts.get(strip as usize).unwrap_or(&0));
            let offset = start + (r0 - strip * rps) * row;
            let size = (r1 - r0) * row;
            if offset + size > start + count {
                return Err(corrupt(format!("{}: plane {} strip {strip} is short", quoted(&self.path.to_string_lossy()), quoted(name))));
            }
            // the strip's rows r0..r1 as runs in the files; each run is whole rows or parts
            let mut p = r0 * row; // position in the plane's bytes
            for (file, at, len) in self.pieces(name, offset, size)? {
                let end = p + len;
                let mut q = p;
                while q < end {
                    let r = q / row;
                    let col = (q % row) / item;
                    let fo = at + (q - p);
                    if col == 0 && end - q >= row {
                        let n = (end - q) / row;
                        push(rows, file, fo, r, r + n, 0, w, y, x, dst, strides, item);
                        q += n * row;
                    } else {
                        let stop = ((end - r * row).min(row)) / item;
                        push(rows, file, fo, r, r + 1, col, stop, y, x, dst, strides, item);
                        q = r * row + stop * item;
                        if stop * item < (end - r * row).min(row) {
                            return Err(unsupported("OIF strips that do not end on whole samples"));
                        }
                    }
                }
                p = end;
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn push(rows: &mut Vec<[i64; PLAN_COLUMNS]>, file: usize, offset: u64, r0: u64, r1: u64, a: u64, b: u64,
        y: (u64, u64), x: (u64, u64), dst: i64, strides: [i64; 2], item: u64) {
    let (ya, yb) = (y.0.max(r0), y.1.min(r1));
    let (xa, xb) = (x.0.max(a), x.1.min(b));
    if ya >= yb || xa >= xb {
        return;
    }
    rows.push([file as i64, offset as i64, 0, 0, -1, (r1 - r0) as i64, (b - a) as i64,
               (ya - r0) as i64, (yb - r0) as i64, (xa - a) as i64, (xb - a) as i64, 0, 1,
               dst + (ya - y.0) as i64 * strides[0] + (xa - x.0) as i64 * strides[1], strides[0], strides[1], item as i64]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_utf8_and_utf16() {
        let s = settings(b"[A]\r\nk = \"v\"\nk=w\n[B]\nx=1\n[A]\nj=2");
        assert_eq!(s, vec![("A".into(), vec![("k".into(), "w".into()), ("j".into(), "2".into())]), ("B".into(), vec![("x".into(), "1".into())])]);
        let mut b = vec![0xFF, 0xFE];
        b.extend(utf16("[S]\r\nq=1\r\n[ColorLUTData]\r\n"));
        b.extend([1, 2, 3, 4]);
        assert_eq!(settings(&b), vec![("S".into(), vec![("q".into(), "1".into())])]);
        assert_eq!(lut_color(&b), Some((3, 2, 1)));
    }
}
