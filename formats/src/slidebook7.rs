//! 3i SlideBook 7 (`.sldy`) in Rust (new format: Rust only). The layout follows 3i's own reader
//! SBReadFile22-Python (Intelligent Imaging Innovations, BSD-3-Clause):
//!
//! - `name.sldy` is a YAML record (`CSlideRecord70`); its data sit in the folder `name.dir`,
//!   one `*.imgdir` folder per image group (capture).
//! - An image group's records are YAML files of `StartClass: / ClassName: / key: value /
//!   EndClass:` blocks: `ImageRecord.yaml` (`CImageRecord70`: width, height, planes,
//!   channels, time points, name; `CLensDef70`: micrometres per pixel; `COptovarDef70`:
//!   magnification), `ChannelRecord.yaml` (per channel a `CChannelRecord70`, its
//!   `CExposureRecord70`: interplane spacing, x factor, exposure; its `CChannelDef70`: name),
//!   `StagePositionData.yaml` (x, y, z per position).
//! - Pixels: `ImageData_Ch{c}_TP{t:07}.npy`, a NumPy file of uint16 (planes, rows, columns).
//!   With one plane, a file under TP0000000 may hold every time point (shape (t, rows,
//!   columns)).
//! - Compressed slides (`.sldyz`): `.npyz` files, a NumPy header whose minor version is the
//!   compression (1 zstd, 2 zlib, 3 lz4, 4 JetRaw, 5 run-length), then per plane a (position,
//!   length) pair of u64, then the planes' compressed blocks. zstd (uncompressed by the
//!   caller) and run-length (3i's: a u16 with the top bit set counts the value after it) are
//!   read; zlib, lz4 and JetRaw are refused (3i's own reader leaves them out too).
//! - A slide copy with fewer time-point files than its record lists (a trimmed test copy)
//!   reads the time points present; `listed_timepoints` keeps the record's number.
//! - Montages of several stage positions are refused (not read yet: no sample).
//!
//! An image is one image group: t, c, z, y, x.

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

/// Whether `head` is a SlideBook 7 slide record.
pub fn is_sldy(head: &[u8]) -> bool {
    head.windows(30).any(|w| w.starts_with(b"ClassName: CSlideRecord70"))
}

/// One class block of a record file: its name and its fields in order (an array's values
/// joined by commas).
#[derive(Debug, Clone)]
pub struct Class {
    pub name: String,
    pub fields: Vec<(String, String)>,
}

impl Class {
    pub fn get(&self, key: &str) -> Option<&str> {
        self.fields.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    fn num<T: std::str::FromStr>(&self, key: &str) -> Option<T> {
        self.get(key)?.trim().parse().ok()
    }
}

/// The class blocks of a 3i record file, in order (nested blocks are listed after their
/// parent, as the files write them one after the other).
pub fn records(text: &str) -> Vec<Class> {
    let mut out: Vec<Class> = Vec::new();
    let mut open: Option<Class> = None;
    let mut array: Option<(String, String)> = None;
    for line in text.lines() {
        if let Some((key, mut values)) = array.take() {
            let t = line.trim();
            let done = t.ends_with(']');
            values.push_str(t.trim_end_matches(']').trim());
            if done {
                if let Some(c) = open.as_mut() {
                    c.fields.push((key, values.trim_matches(',').to_string()));
                }
            } else {
                array = Some((key, values));
            }
            continue;
        }
        let t = line.trim();
        if t == "StartClass:" {
            open = Some(Class { name: String::new(), fields: Vec::new() });
        } else if let Some(rest) = t.strip_prefix("EndClass:") {
            if let Some(mut c) = open.take() {
                if c.name.is_empty() {
                    c.name = rest.trim().to_string();
                }
                out.push(c);
            }
        } else if let Some((k, v)) = t.split_once(':') {
            let (k, v) = (k.trim(), v.trim());
            if let Some(c) = open.as_mut() {
                if k == "ClassName" {
                    c.name = v.to_string();
                } else if v == "[" {
                    array = Some((k.to_string(), String::new()));
                } else {
                    c.fields.push((k.to_string(), v.to_string()));
                }
            }
        }
    }
    out
}

/// Text with 3i's escapes (`_#32;` for a space: a character by its code) decoded.
pub fn unescape(v: &str) -> String {
    let mut out = String::with_capacity(v.len());
    let mut rest = v;
    while let Some(i) = rest.find("_#") {
        out.push_str(&rest[..i]);
        let tail = &rest[i + 2..];
        match tail.find(';').and_then(|j| tail[..j].parse::<u32>().ok().and_then(char::from_u32).map(|c| (j, c))) {
            Some((j, c)) => {
                out.push(c);
                rest = &tail[j + 1..];
            }
            None => {
                out.push_str("_#");
                rest = tail;
            }
        }
    }
    out.push_str(rest);
    if out == "__empty" { String::new() } else { out }
}

/// A NumPy file's header: (data offset, minor version, dtype text, Fortran order, shape).
pub fn npy_header(b: &[u8]) -> Result<(u64, u8, String, bool, Vec<u64>)> {
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(corrupt("not a NumPy file"));
    }
    let (major, minor) = (b[6], b[7]);
    let (len, start) = match major {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
        2 | 3 if b.len() >= 12 => (u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize, 12),
        _ => return Err(unsupported(format!("NumPy format version {major}"))),
    };
    let text = std::str::from_utf8(b.get(start..start + len).ok_or_else(|| corrupt("a NumPy header past the bytes read"))?)
        .map_err(|_| corrupt("a NumPy header that is not text"))?;
    let field = |key: &str| -> Option<&str> {
        let i = text.find(&format!("'{key}'"))? + key.len() + 2;
        Some(text[i..].trim_start().trim_start_matches(':').trim_start())
    };
    let descr = field("descr").and_then(|v| v.strip_prefix('\'')).and_then(|v| v.split('\'').next()).unwrap_or("").to_string();
    let fortran = field("fortran_order").is_some_and(|v| v.starts_with("True"));
    let shape_text = field("shape").and_then(|v| v.strip_prefix('(')).and_then(|v| v.split(')').next()).unwrap_or("");
    let shape: Option<Vec<u64>> = shape_text.split(',').map(str::trim).filter(|s| !s.is_empty()).map(|s| s.parse().ok()).collect();
    Ok(((start + len) as u64, minor, descr, fortran, shape.ok_or_else(|| corrupt(format!("NumPy shape ({shape_text})")))?))
}

/// One image group (capture).
#[derive(Debug, Clone)]
pub struct Group {
    pub folder: PathBuf,
    pub name: String,
    pub unique_id: String,
    pub info: String,
    pub index: i64,
    pub width: u64,
    pub height: u64,
    pub planes: u64,
    pub channels: u64,
    pub timepoints: u64,
    /// Micrometres per pixel in x and y (lens / optovar x the exposure's x factor).
    pub pixel_size: Option<f64>,
    /// Micrometres between planes (the first channel's exposure).
    pub plane_spacing: Option<f64>,
    pub channel_names: Vec<String>,
    /// Milliseconds, per channel.
    pub exposure_times: Vec<f64>,
    pub lens: String,
    pub magnification: Option<f64>,
    /// (x, y, z) per stage position, micrometres.
    pub stage_positions: Vec<[f64; 3]>,
    /// Every time point in the file under TP0000000 (one plane per time point).
    pub one_file_per_channel: bool,
    /// Data offset per channel file (time point -> offset); the files' paths are built.
    offsets: Vec<u64>,
    /// 0 plain `.npy`; else the `.npyz` compression (1 zstd, 5 run-length)
    pub compression: u8,
    /// per file (as `offsets`): each plane's compressed block (position, length)
    blocks: Vec<Vec<(u64, u64)>>,
    /// the record's time points when fewer files are present
    pub listed_timepoints: Option<u64>,
}

/// What uncompresses a zstd block: (compressed bytes, uncompressed length) -> bytes (the
/// codecs live in micro-reader-codecs).
pub type Inflate<'a> = &'a dyn Fn(&[u8], usize) -> std::result::Result<Vec<u8>, String>;

/// 3i's run-length coding of uint16 values (little endian): a value with the top bit set is a
/// count (its low 15 bits) of the value after it; others stand for themselves.
pub fn unrle(input: &[u8], values: usize) -> Vec<u8> {
    let v: Vec<u16> = input.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
    let mut out: Vec<u16> = Vec::with_capacity(values);
    let mut j = 0;
    while j < v.len() && out.len() < values {
        let (count, value) = if v[j] & 0x8000 != 0 {
            let r = ((v[j] & 0x7fff) as usize, v.get(j + 1).copied().unwrap_or(0));
            j += 2;
            r
        } else {
            j += 1;
            (1, v[j - 1])
        };
        let n = count.min(values - out.len());
        out.extend(std::iter::repeat_n(value, n));
    }
    out.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// An opened SlideBook 7 slide.
#[derive(Debug, Clone)]
pub struct Slide {
    pub path: PathBuf,
    pub groups: Vec<Group>,
}

fn read_text(p: &Path) -> Result<String> {
    std::fs::read(p).map(|b| String::from_utf8_lossy(&b).into_owned()).map_err(|e| io(p, e))
}

fn data_file(folder: &Path, c: u64, t: u64, suffix: &str) -> PathBuf {
    folder.join(format!("ImageData_Ch{c}_TP{t:07}.{suffix}"))
}

fn head(p: &Path, n: usize) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut f = std::fs::File::open(p).map_err(|e| io(p, e))?;
    let mut b = Vec::new();
    f.by_ref().take(n as u64).read_to_end(&mut b).map_err(|e| io(p, e))?;
    Ok(b)
}

fn group(folder: &Path) -> Result<Group> {
    let image = records(&read_text(&folder.join("ImageRecord.yaml"))?);
    let rec = image.iter().find(|c| c.name == "CImageRecord70")
        .ok_or_else(|| corrupt(format!("{}: no CImageRecord70", folder.display())))?;
    let need = |k: &str| -> Result<u64> { rec.num(k).ok_or_else(|| corrupt(format!("{}: no {k}", folder.display()))) };
    let (width, height, planes, channels, mut timepoints) =
        (need("mWidth")?, need("mHeight")?, need("mNumPlanes")?, need("mNumChannels")?, need("mNumTimepoints")?);
    if width == 0 || height == 0 || planes == 0 || channels == 0 {
        return Err(corrupt(format!("{}: {channels} channels of {width} x {height} x {planes}", folder.display())));
    }
    let lens = image.iter().find(|c| c.name == "CLensDef70");
    let optovar = image.iter().find(|c| c.name == "COptovarDef70").and_then(|c| c.num::<f64>("mMagnification"));
    let chan = records(&read_text(&folder.join("ChannelRecord.yaml")).unwrap_or_default());
    // channels: each CChannelRecord70 starts one; its exposure and definition follow it
    let mut names = Vec::new();
    let mut exposures: Vec<&Class> = Vec::new();
    for c in &chan {
        match c.name.as_str() {
            "CChannelDef70" => names.push(unescape(c.get("mName").unwrap_or(""))),
            "CExposureRecord70" => exposures.push(c),
            _ => {}
        }
    }
    let xfactor = exposures.first().and_then(|e| e.num::<f64>("mXFactor")).filter(|v| *v > 0.0).unwrap_or(1.0);
    let pixel_size = lens.and_then(|l| l.num::<f64>("mMicronPerPixel")).filter(|v| *v > 0.0)
        .map(|v| v / optovar.filter(|m| *m > 0.0).unwrap_or(1.0) * xfactor);
    let plane_spacing = exposures.first().and_then(|e| e.num::<f64>("mInterplaneSpacing")).filter(|v| *v > 0.0);
    // stage positions: x, y, z per position; a montage (several x, y) is refused
    let mut stage_positions = Vec::new();
    if let Ok(t) = read_text(&folder.join("StagePositionData.yaml")) {
        if let Some(i) = t.find("StructArrayValues:") {
            let v: Vec<f64> = t[i..].split(['[', ']']).nth(1).unwrap_or("")
                .split(',').filter_map(|s| s.trim().parse().ok()).collect();
            stage_positions = v.as_chunks::<3>().0.to_vec();
        }
    }
    if let Some(first) = stage_positions.first() {
        let distinct = stage_positions.iter().skip(1).take_while(|p| p[0] != first[0] || p[1] != first[1]).count() + 1;
        if distinct > 1 {
            return Err(unsupported(format!("{}: a montage of {distinct} stage positions (not read yet)", folder.display())));
        }
    }
    // the data files: one per channel and time point, or (one plane) one per channel; plain
    // (.npy) or compressed (.npyz)
    let ext = if data_file(folder, 0, 0, "npyz").exists() { "npyz" } else { "npy" };
    let mut one_file = false;
    let mut offsets = Vec::new();
    let mut blocks = Vec::new();
    let mut compression = 0u8;
    let first = head(&data_file(folder, 0, 0, ext), 4096)?;
    let (_, _, _, _, shape0) = npy_header(&first)?;
    if planes == 1 && shape0.len() == 3 && shape0[0] > 1 && !data_file(folder, 0, 1, ext).exists() {
        one_file = true;
        timepoints = shape0[0];
    }
    // a copy with fewer time-point files than the record lists reads those present
    let mut listed_timepoints = None;
    if !one_file {
        let present = (0..timepoints).take_while(|&t| data_file(folder, 0, t, ext).exists()).count() as u64;
        if present > 0 && present < timepoints {
            listed_timepoints = Some(timepoints);
            timepoints = present;
        }
    }
    let files = if one_file { 1 } else { timepoints };
    for c in 0..channels {
        for t in 0..files {
            let p = data_file(folder, c, t, ext);
            let h = head(&p, 4096)?;
            let (offset, minor, descr, fortran, shape) = npy_header(&h)
                .map_err(|e| corrupt(format!("{}: {}", p.display(), e.message)))?;
            if ext == "npy" && minor > 0 {
                return Err(unsupported(format!("{}: compressed image data in a .npy (NumPy minor version {minor})", p.display())));
            }
            if ext == "npyz" {
                compression = match minor {
                    1 | 5 => minor,
                    0 => return Err(corrupt(format!("{}: a .npyz file without compression (minor version 0)", p.display()))),
                    2 => return Err(unsupported(format!("{}: zlib-compressed image data (not read yet: no sample)", p.display()))),
                    3 => return Err(unsupported(format!("{}: lz4-compressed image data (not read yet: no sample)", p.display()))),
                    4 => return Err(unsupported(format!("{}: JetRaw-compressed image data (not read yet)", p.display()))),
                    m => return Err(corrupt(format!("{}: compression {m}", p.display()))),
                };
            }
            if descr != "<u2" || fortran {
                return Err(unsupported(format!("{}: data type {descr:?}{} (uint16 is read)", p.display(), if fortran { ", Fortran order" } else { "" })));
            }
            let want = if one_file { vec![timepoints, height, width] } else { vec![planes, height, width] };
            let shape3 = if shape.len() == 2 { vec![1, shape[0], shape[1]] } else { shape.clone() };
            if shape3 != want {
                return Err(corrupt(format!("{}: shape {shape:?}, the record says {want:?}", p.display())));
            }
            let size = std::fs::metadata(&p).map_err(|e| io(&p, e))?.len();
            if ext == "npyz" {
                // one (position, length) pair per plane after the header
                use std::io::{Read, Seek, SeekFrom};
                let n = want[0] as usize;
                let mut f = std::fs::File::open(&p).map_err(|e| io(&p, e))?;
                let mut d = vec![0u8; 16 * n];
                f.seek(SeekFrom::Start(offset)).and_then(|_| f.read_exact(&mut d))
                    .map_err(|_| Error::new(ErrorKind::Truncated, format!("{}: its block table ends early", p.display())))?;
                let table: Vec<(u64, u64)> = d.as_chunks::<16>().0.iter()
                    .map(|e| (u64::from_le_bytes(e[..8].try_into().unwrap()), u64::from_le_bytes(e[8..].try_into().unwrap())))
                    .collect();
                let data_start = offset + 16 * n as u64;
                if let Some((k, (pos, len))) = table.iter().enumerate().find(|(_, (pos, len))| pos + len > size || *pos < data_start) {
                    return Err(corrupt(format!("{}: block {k} at {pos} + {len} lies outside the file's data", p.display())));
                }
                blocks.push(table);
            } else if offset + want.iter().product::<u64>() * 2 > size {
                return Err(Error::new(ErrorKind::Truncated, format!("{}: {size} bytes hold fewer values than its shape", p.display())));
            }
            offsets.push(offset);
        }
    }
    Ok(Group {
        folder: folder.to_path_buf(),
        name: unescape(rec.get("mName").unwrap_or("")),
        unique_id: unescape(rec.get("mUniqueId").unwrap_or("")),
        info: unescape(rec.get("mInfo").unwrap_or("")),
        index: rec.num("mImageGroupIndex").unwrap_or(0),
        width, height, planes, channels, timepoints, pixel_size, plane_spacing,
        channel_names: names.into_iter().take(channels as usize).collect(),
        exposure_times: exposures.iter().take(channels as usize).map(|e| e.num("mExposureTime").unwrap_or(f64::NAN)).collect(),
        lens: unescape(lens.and_then(|l| l.get("mName")).unwrap_or("")),
        magnification: lens.and_then(|l| l.num::<f64>("mActualMagnification")).map(|m| m * optovar.unwrap_or(1.0)),
        stage_positions,
        one_file_per_channel: one_file,
        offsets,
        compression,
        blocks,
        listed_timepoints,
    })
}

/// Opens a slide: `name.sldy` and the image groups in `name.dir`, ordered by their index.
pub fn open(path: &Path) -> Result<Slide> {
    let text = read_text(path)?;
    if !is_sldy(text.as_bytes()) {
        return Err(Error::new(ErrorKind::NotFormat("not a SlideBook 7 slide"), "no CSlideRecord70"));
    }
    let dir = path.with_extension("dir");
    let entries = std::fs::read_dir(&dir).map_err(|e| io(&dir, e))?;
    let mut folders: Vec<PathBuf> = entries.filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.is_dir() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("imgdir")))
        .collect();
    folders.sort();
    let mut groups = folders.iter().map(|f| group(f)).collect::<Result<Vec<_>>>()?;
    if groups.is_empty() {
        return Err(corrupt(format!("{}: no image group (*.imgdir)", dir.display())));
    }
    groups.sort_by_key(|g| g.index);
    Ok(Slide { path: path.to_path_buf(), groups })
}

impl Group {
    /// Planes `z0..z1` of channel `c` at time point `t` into `out` (uint16, native order);
    /// `inflate` uncompresses the zstd blocks of a compressed slide.
    pub fn read(&self, c: u64, t: u64, z0: u64, z1: u64, out: &mut [u8], inflate: Inflate) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        if c >= self.channels || t >= self.timepoints || z0 >= z1 || z1 > self.planes {
            return Err(corrupt(format!("channel {c}, time point {t}, planes {z0}..{z1}")));
        }
        let plane = 2 * self.width * self.height;
        if out.len() as u64 != (z1 - z0) * plane {
            return Err(corrupt("read: the output does not hold the planes asked for"));
        }
        let (file_t, index) = if self.one_file_per_channel { (0, c as usize) } else { (t, (c * self.timepoints + t) as usize) };
        let first = if self.one_file_per_channel { t } else { z0 };
        if self.compression != 0 {
            let p = data_file(&self.folder, c, file_t, "npyz");
            let mut f = std::fs::File::open(&p).map_err(|e| io(&p, e))?;
            for (k, dst) in out.chunks_exact_mut(plane as usize).enumerate() {
                let block = first + k as u64;
                let (pos, len) = self.blocks[index][block as usize];
                let mut raw = vec![0u8; len as usize];
                f.seek(SeekFrom::Start(pos)).and_then(|_| f.read_exact(&mut raw)).map_err(|e| io(&p, e))?;
                let data = match self.compression {
                    1 => inflate(&raw, plane as usize).map_err(|e| corrupt(format!("{}: block {block}: {e}", p.display())))?,
                    _ => unrle(&raw, (plane / 2) as usize),
                };
                if data.len() != plane as usize {
                    return Err(corrupt(format!("{}: block {block} holds {} bytes, a plane {plane}", p.display(), data.len())));
                }
                dst.copy_from_slice(&data);
            }
            if cfg!(target_endian = "big") {
                crate::swap::swap_units(out, 2);
            }
            return Ok(());
        }
        let p = data_file(&self.folder, c, file_t, "npy");
        let mut f = std::fs::File::open(&p).map_err(|e| io(&p, e))?;
        f.seek(SeekFrom::Start(self.offsets[index] + first * plane)).map_err(|e| io(&p, e))?;
        f.read_exact(out).map_err(|e| io(&p, e))?;
        if cfg!(target_endian = "big") {
            crate::swap::swap_units(out, 2);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_with_arrays_and_classes() {
        let t = "---\nStartClass:\n  ClassName: CImageRecord70\n  mHeight: 4\n  mThumbNail: [\n1,2,\n3\n ]\n  mName: A\nEndClass: CImageRecord70\nStartClass:\n  ClassName: CLensDef70\n  mMicronPerPixel: 0.5\nEndClass: CLensDef70\n...\n";
        let r = records(t);
        assert_eq!(r.len(), 2);
        assert_eq!((r[0].name.as_str(), r[0].get("mHeight"), r[0].get("mName")), ("CImageRecord70", Some("4"), Some("A")));
        assert_eq!(r[0].get("mThumbNail"), Some("1,2,3"));
        assert_eq!(r[1].get("mMicronPerPixel"), Some("0.5"));
        assert_eq!(unescape("40x_#32;Nikon_#40;oil_#41;"), "40x Nikon(oil)");
        assert_eq!(unescape("__empty"), "");
        assert_eq!(unescape("a_#b"), "a_#b");
    }

    #[test]
    fn npy_headers() {
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        let h = "{'descr': '<u2', 'fortran_order': False, 'shape': (4, 1024, 1024), }";
        let mut text = h.to_string();
        while !(10 + text.len() + 1).is_multiple_of(64) { text.push(' '); }
        text.push('\n');
        b.extend_from_slice(&(text.len() as u16).to_le_bytes());
        b.extend_from_slice(text.as_bytes());
        let (offset, minor, descr, fortran, shape) = npy_header(&b).unwrap();
        assert_eq!((offset, minor, descr.as_str(), fortran, shape), (128, 0, "<u2", false, vec![4, 1024, 1024]));
    }
}
