//! DeltaVision / Priism (IVE) files (`.dv`, `.r3d`, `.r3d_d3d`) in Rust (Workplan RP6;
//! the Python backend `dv` is the reference and its docstring the rules):
//!
//! - The 1024-byte header with the DeltaVision ID -16224 at bytes 96-97 (it gives the
//!   byte order), the extended header, then the sections, rows bottom-up as in MRC (read
//!   by `mrc::Sections`).
//! - Sections interleaved by imgSequence: 0 = ZTW, 1 = WZT, 2 = ZWT; the image keeps that
//!   order (axes ctz / tzc / tcz, then y x).
//! - Metadata: pixel sizes, the time step from the extended header's stamps, each wave's
//!   emission (header) and excitation (extended header) wavelength, and the channel names
//!   from the softWoRx acquisition log (`acquisition_log`, `log_channel_names`).

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::mrc::{self, f32_at, i16_at, i32_at, Dtype, Sections, HEADER_BYTES};
use crate::text::{self, quoted, repr, Found};
use crate::units;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

/// The byte order (little endian: true) the DeltaVision ID at bytes 96-97 gives.
pub fn dvid(head: &[u8]) -> Option<bool> {
    match head.get(96..98)? {
        [0xa0, 0xc0] => Some(true),
        [0xc0, 0xa0] => Some(false),
        _ => None,
    }
}

/// DeltaVision mode -> type (mode 0 is unsigned in DeltaVision files).
pub fn mode_dtype(mode: i32) -> Option<Dtype> {
    let d = |code, item, swap| Dtype { code, item, swap };
    Some(match mode {
        0 => d("u1", 1, 1),
        1 | 5 => d("i2", 2, 2),
        2 => d("f4", 4, 4),
        4 => d("c8", 8, 4),
        6 => d("u2", 2, 2),
        7 => d("i4", 4, 4),
        _ => return None,
    })
}

pub fn unsupported_mode(mode: i32) -> Option<&'static str> {
    (mode == 3).then_some("complex int16")
}

/// imgSequence -> the section order, slowest first.
pub fn sequence_order(sequence: i16) -> Option<&'static str> {
    match sequence {
        0 => Some("ctz"),
        1 => Some("tzc"),
        2 => Some("tcz"),
        _ => None,
    }
}

/// Extended header floats per section (after its integers), as softWoRx writes them.
pub const EXT_TIME: i64 = 1;
pub const EXT_EXCITATION: i64 = 10;
pub const EXT_EMISSION: i64 = 11;

/// `sniff`: the DeltaVision ID, positive sizes and a known mode.
pub fn sniff(head: &[u8]) -> bool {
    let Some(little) = (head.len() >= 224).then(|| dvid(head)).flatten() else { return false };
    let (nx, ny, sections, mode) = (i32_at(head, 0, little), i32_at(head, 4, little), i32_at(head, 8, little), i32_at(head, 12, little));
    nx.min(ny).min(sections) > 0 && (mode_dtype(mode).is_some() || unsupported_mode(mode).is_some())
}

/// The header fields read here.
#[derive(Debug, Clone)]
pub struct Header {
    pub nx: i32,
    pub ny: i32,
    pub sections: i32,
    pub mode: i32,
    pub d: [f32; 3],
    pub next: i32,
    pub n_ints: i16,
    pub n_floats: i16,
    pub n_times: i16,
    pub sequence: i16,
    pub n_waves: i16,
    /// The emission wavelengths of up to five waves (bytes 198..208).
    pub waves: [i16; 5],
}

/// A DeltaVision file: all sections as one image.
#[derive(Debug, Clone)]
pub struct Dv {
    pub path: PathBuf,
    pub head: Header,
    pub little: bool,
    pub dtype: Dtype,
    /// The section order, slowest first ("ctz", "tzc" or "tcz").
    pub order: &'static str,
    /// Sizes of c, t and z.
    pub c: u64,
    pub t: u64,
    pub z: u64,
    pub ext: Vec<u8>,
    pub sections: Sections,
}

pub fn open(path: &Path) -> Result<Dv> {
    open_with(path, None)
}

/// `open`, the header (and the extended header) from `given` (the file's first bytes and
/// its size, read by the caller) when it holds them: no stat, open or close (`prefix`).
pub fn open_with(path: &Path, given: Option<(&[u8], u64)>) -> Result<Dv> {
    let at = quoted(path);
    let mut src = crate::prefix::Prefix::new(path, given).map_err(|e| io(path, e))?;
    let size = src.size();
    if size < HEADER_BYTES {
        return Err(corrupt(format!("{at} is smaller than a DeltaVision header")));
    }
    let raw = src.read(0, HEADER_BYTES as usize).map_err(|e| io(path, e))?;
    if raw.len() < HEADER_BYTES as usize {
        return Err(corrupt(format!("{at} is smaller than a DeltaVision header")));
    }
    let Some(little) = dvid(&raw) else {
        return Err(corrupt(format!("{at}: no DeltaVision ID at bytes 96-97")));
    };
    let l = little;
    let head = Header {
        nx: i32_at(&raw, 0, l), ny: i32_at(&raw, 4, l), sections: i32_at(&raw, 8, l), mode: i32_at(&raw, 12, l),
        d: [f32_at(&raw, 40, l), f32_at(&raw, 44, l), f32_at(&raw, 48, l)],
        next: i32_at(&raw, 92, l), n_ints: i16_at(&raw, 128, l), n_floats: i16_at(&raw, 130, l),
        n_times: i16_at(&raw, 180, l), sequence: i16_at(&raw, 182, l), n_waves: i16_at(&raw, 196, l),
        waves: [i16_at(&raw, 198, l), i16_at(&raw, 200, l), i16_at(&raw, 202, l), i16_at(&raw, 204, l), i16_at(&raw, 206, l)],
    };
    if head.next < 0 {
        return Err(corrupt(format!("{at}: negative extended header size {}", head.next)));
    }
    // up to `next` bytes after the header (fewer where the file ends, as before)
    let ext = src.read(HEADER_BYTES, head.next as usize).map_err(|e| io(path, e))?;
    let mode = head.mode;
    if let Some(name) = unsupported_mode(mode) {
        return Err(unsupported(format!("{at}: DeltaVision mode {mode} ({name}) is not supported yet")));
    }
    let Some(dtype) = mode_dtype(mode) else {
        return Err(corrupt(format!("{at}: unknown DeltaVision mode {mode}")));
    };
    let Some(order) = sequence_order(head.sequence) else {
        return Err(unsupported(format!("{at}: DeltaVision interleave (imgSequence) {} is not one of [0, 1, 2]", head.sequence)));
    };
    let (nx, ny, sections) = (head.nx, head.ny, head.sections);
    if nx.min(ny).min(sections) <= 0 {
        return Err(corrupt(format!("{at}: invalid dimensions ({nx}, {ny}, {sections})")));
    }
    let (waves, times) = (head.n_waves.max(1) as i64, head.n_times.max(1) as i64);
    if sections as i64 % (waves * times) != 0 {
        return Err(corrupt(format!("{at}: {sections} sections are not {waves} waves x {times} time points x z")));
    }
    let z = sections as i64 / (waves * times);
    let needed = HEADER_BYTES + head.next as u64 + nx as u64 * ny as u64 * sections as u64 * dtype.item as u64;
    if size < needed {
        return Err(corrupt(format!("{at} is truncated: the header describes {needed} bytes, the file has {size}")));
    }
    let sections = Sections {
        path: path.to_path_buf(), offset: HEADER_BYTES + head.next as u64,
        shape: [head.sections as u64, ny as u64, nx as u64], dtype,
        swap: little != cfg!(target_endian = "little"), flip: 1,
    };
    Ok(Dv { path: path.to_path_buf(), head, little, dtype, order, c: waves as u64, t: times as u64, z: z as u64, ext, sections })
}

/// A DeltaVision file's metadata.
#[derive(Debug, Clone, Default)]
pub struct DvMetadata {
    /// Pixel sizes (x, y, z in um; t in s).
    pub sizes: Vec<(&'static str, Quantity)>,
    /// Per channel: name, emission, excitation.
    pub channels: Vec<(Option<String>, Option<Quantity>, Option<Quantity>)>,
    /// CompositeWarnings, in the order the Python reader warns them.
    pub warnings: Vec<String>,
}

impl Dv {
    /// The sizes of the section axes in the file's order.
    pub fn lead(&self) -> [u64; 3] {
        let size = |a: char| match a { 'c' => self.c, 't' => self.t, _ => self.z };
        let mut out = [0; 3];
        for (k, a) in self.order.chars().enumerate() {
            out[k] = size(a);
        }
        out
    }

    /// The file's section number of plane (t, c, z).
    pub fn section(&self, t: u64, c: u64, z: u64) -> u64 {
        let index = |a: char| match a { 'c' => c, 't' => t, _ => z };
        let o: Vec<u64> = self.order.chars().map(index).collect();
        let lead = self.lead();
        (o[0] * lead[1] + o[1]) * lead[2] + o[2]
    }

    /// Float `k` of `section`'s extended header, None if there is none (or not finite).
    pub fn ext_float(&self, section: u64, k: i64) -> Option<f64> {
        let (n_ints, n_floats) = (self.head.n_ints as i64, self.head.n_floats as i64);
        if k >= n_floats || n_ints < 0 {
            return None;
        }
        let at = (section as i64 * (n_ints + n_floats) + n_ints + k) * 4;
        if at < 0 || at as usize + 4 > self.ext.len() {
            return None;
        }
        let v = f32_at(&self.ext, at as usize, self.little) as f64;
        v.is_finite().then_some(v)
    }

    /// The pixels of a block (in the image's axes: the three section axes in file order,
    /// then y, x) into `out` (native byte order). Returns the values read.
    pub fn read(&self, block: [(u64, u64); 5], out: &mut [u8]) -> Result<u64> {
        self.read_with(block, out, mrc::CHUNK_BYTES, mrc::SEPARATE_READ_BYTES)
    }

    /// `read` with the section reader's chunk size and skipped bytes given.
    pub fn read_with(&self, block: [(u64, u64); 5], out: &mut [u8], chunk_bytes: u64, separate_bytes: u64) -> Result<u64> {
        let lead = self.lead();
        let [a, b, c, ys, xs] = block;
        let plane = ((c.1 - c.0) * (ys.1 - ys.0) * (xs.1 - xs.0)) as usize * self.dtype.item;
        let mut read = 0;
        let mut k = 0;
        for i in a.0..a.1 {
            for j in b.0..b.1 {
                let first = (i * lead[1] + j) * lead[2];
                let dst = out.get_mut(k * plane..(k + 1) * plane)
                    .ok_or_else(|| corrupt(format!("{}: an output of the wrong size for block {block:?}", quoted(&self.path))))?;
                read += self.sections.read_with([(first + c.0, first + c.1), ys, xs], dst, chunk_bytes, separate_bytes)?;
                k += 1;
            }
        }
        Ok(read)
    }

    pub fn metadata(&self) -> DvMetadata {
        let mut m = DvMetadata::default();
        for (axis, v) in ["x", "y", "z"].into_iter().zip(self.head.d) {
            if let Some(q) = units::quantity_of(v as f64, Some("micrometer"), true, None) {
                m.sizes.push((axis, q));
            }
        }
        if self.t > 1 {
            let t0 = self.ext_float(self.section(0, 0, 0), EXT_TIME);
            let t1 = self.ext_float(self.section(1, 0, 0), EXT_TIME);
            if let (Some(t0), Some(t1)) = (t0, t1) {
                if t0 >= 0.0 && t1 > t0 {
                    if let Some(q) = units::quantity_of(t1 - t0, Some("second"), true, None) {
                        m.sizes.push(("t", q));
                    }
                }
            }
        }
        let names = self.log_names(&mut m.warnings);
        for c in 0..self.c {
            let wave = if c < 5 { self.head.waves[c as usize] } else { 0 };
            let emission = if wave > 0 { units::quantity_of(wave as f64, Some("nanometer"), true, None) } else { None };
            let ex = self.ext_float(self.section(0, c, 0), EXT_EXCITATION);
            let excitation = match ex {
                Some(v) if v > 0.0 => units::quantity_of(v, Some("nanometer"), true, None),
                _ => None,
            };
            m.channels.push((names.as_ref().map(|n| n[c as usize].clone()), emission, excitation));
        }
        m
    }

    /// The channel names of the acquisition log, or None: no log, or one that lists
    /// another number of channels (a warning).
    fn log_names(&self, warnings: &mut Vec<String>) -> Option<Vec<String>> {
        let (log, text, own) = acquisition_log(&self.path, warnings)?;
        let n = self.c;
        let sections: Option<Vec<u64>> = own.then(|| (0..n).map(|c| self.section(0, c, 0)).collect());
        let names = log_channel_names(&text, sections.as_deref());
        if names.len() as u64 != n {
            let listed: Vec<String> = names.iter().map(|s| repr(s)).collect();
            warnings.push(format!("{}: the softWoRx log {} lists {} channel(s) ([{}]), the image has {n}: its channel names are not used",
                                  quoted(&self.path), quoted(&log), names.len(), listed.join(", ")));
            return None;
        }
        Some(names)
    }
}

// -- the softWoRx logs ---------------------------------------------------------------

pub const MAX_LOG_BYTES: u64 = 16 << 20;
pub const MAX_LOG_STEPS: usize = 3;
pub const RAW_MARK: &str = "R3D";

fn find(folder: &Path, name: &str, warnings: &mut Vec<String>) -> Option<PathBuf> {
    match text::find(folder, name) {
        Found::File(p) => Some(p),
        Found::None => None,
        Found::Several(m) => {
            warnings.push(text::several_message(folder, name, &m));
            None
        }
    }
}

/// `_read_log`: a log's text (latin-1, at most MAX_LOG_BYTES; "\r+\n?" made "\n").
pub fn read_log(path: &Path) -> Option<String> {
    use std::io::Read;
    let f = std::fs::File::open(path).ok()?;
    let mut raw = Vec::new();
    f.take(MAX_LOG_BYTES).read_to_end(&mut raw).ok()?;
    let mut out = String::with_capacity(raw.len());
    let mut k = 0;
    while k < raw.len() {
        if raw[k] == b'\r' {
            while k < raw.len() && raw[k] == b'\r' {
                k += 1;
            }
            if k < raw.len() && raw[k] == b'\n' {
                k += 1;
            }
            out.push('\n');
        } else {
            out.push(raw[k] as char);
            k += 1;
        }
    }
    Some(out)
}

/// `_name`: the file name of a path a log wrote (Unix or Windows separators).
fn file_name(written: &str) -> String {
    let w = written.replace('\\', "/");
    let w = w.trim_end_matches('/');
    w.rsplit('/').next().unwrap_or("").to_string()
}

fn is_blank(c: char) -> bool {
    c == ' ' || c == '\t'
}

/// `(\S[^\r\n]*?)[ \t]*$` after `[ \t]*`: the rest of a line, trimmed, when it starts
/// with a non-space.
fn value_after(rest: &str) -> Option<&str> {
    let v = rest.trim_start_matches(is_blank).trim_end_matches(is_blank);
    v.chars().next().filter(|c| !c.is_whitespace()).map(|_| v)
}

/// `LOG_IMAGE_FILE`: the image an acquisition log names.
fn log_image_file(text: &str) -> Option<&str> {
    const KEY: &str = "Resolve3D Image File:";
    text.split('\n').find_map(|line| line.match_indices(KEY).find_map(|(k, _)| value_after(&line[k + KEY.len()..])))
}

/// `LOG_INPUT`: the input image a processing log names.
fn log_input(text: &str) -> Option<&str> {
    text.split('\n').find_map(|line| {
        let l = line.trim_start_matches(is_blank);
        let rest = if let Some(r) = l.strip_prefix("Input Image:") {
            r
        } else {
            let r = l.strip_prefix("Image Name")?;
            let after = r.trim_start_matches('.');
            if after.len() == r.len() {
                return None;
            }
            after
        };
        value_after(rest)
    })
}

/// `LOG_EM` in `text`: the value of each line's first "EM filter:" (trimmed).
fn em_value(line: &str) -> Option<&str> {
    const KEY: &str = "EM filter:";
    let k = line.find(KEY)?;
    Some(line[k + KEY.len()..].trim_start_matches(is_blank).trim_end_matches(is_blank))
}

/// `_acquisition_log_of`: (path, text) of `<image>.log` when it is `image`'s
/// acquisition log.
fn acquisition_log_of(folder: &Path, image: &str, warnings: &mut Vec<String>) -> Option<(PathBuf, String)> {
    let path = find(folder, &format!("{image}.log"), warnings)?;
    let text = read_log(&path)?;
    let named = log_image_file(&text)?;
    (file_name(named).to_lowercase() == image.to_lowercase()).then_some((path, text))
}

/// `PROCESSING_MARK`: the mark at the end of a stem (`_` and 3-4 capitals or digits,
/// the first a capital): (where it starts, the mark).
fn processing_mark(stem: &str) -> Option<(usize, &str)> {
    for (k, _) in stem.match_indices('_') {
        let m = &stem[k + 1..];
        let ok = (3..=4).contains(&m.len()) && m.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            && m.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
        if ok {
            return Some((k, m));
        }
    }
    None
}

/// `acquisition_log`: (log path, text, own) of a DeltaVision file's acquisition log by
/// the rules of the Python module; `own`: the log is the file's own.
pub fn acquisition_log(path: &Path, warnings: &mut Vec<String>) -> Option<(PathBuf, String, bool)> {
    let folder = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut target = name.clone();
    let mut seen = vec![name.to_lowercase()];
    for _ in 0..=MAX_LOG_STEPS {
        if let Some((p, t)) = acquisition_log_of(&folder, &target, warnings) {
            return Some((p, t, target == name));
        }
        let mut following = None;
        for processing in [format!("{target}.log"), format!("{}_log.txt", text::stem(&target))] {
            let Some(log) = find(&folder, &processing, warnings) else { continue };
            let Some(t) = read_log(&log) else { continue };
            if t.is_empty() || log_image_file(&t).is_some() {
                continue;
            }
            if let Some(input) = log_input(&t) {
                following = Some(file_name(input));
                break;
            }
        }
        let Some(next) = following else { break };
        if seen.contains(&next.to_lowercase()) {
            break;
        }
        seen.push(next.to_lowercase());
        target = next;
    }
    let mut stem = text::stem(&name).to_string();
    for _ in 0..=MAX_LOG_STEPS {
        let Some((k, mark)) = processing_mark(&stem) else { break };
        if mark.to_uppercase() == RAW_MARK {
            break;
        }
        stem.truncate(k);
        for raw in [stem.clone(), format!("{stem}.dv"), format!("{stem}.r3d")] {
            if let Some((p, t)) = acquisition_log_of(&folder, &raw, warnings) {
                return Some((p, t, false));
            }
        }
    }
    None
}

/// `log_channel_names`: the channel names an acquisition log gives (see the Python
/// module): by the file's own sections, else the `#KEY CHANNEL` lines, else the EM
/// filters in order of first appearance.
pub fn log_channel_names(text: &str, own_sections: Option<&[u64]>) -> Vec<String> {
    let lines: Vec<&str> = text.split('\n').collect();
    if let Some(sections) = own_sections {
        // "Image N." lines and the first EM filter after each, before the next
        let starts: Vec<(usize, u64)> = lines.iter().enumerate().filter_map(|(k, line)| {
            let n = line.strip_prefix("Image ")?;
            let digits: String = n.chars().take_while(|c| c.is_ascii_digit()).collect();
            let rest = &n[digits.len()..];
            (!digits.is_empty() && rest.strip_prefix('.').is_some_and(|r| r.chars().all(is_blank)))
                .then(|| (k, digits.parse().unwrap_or(u64::MAX)))
        }).collect();
        let mut em: Vec<(u64, &str)> = Vec::new();
        for (j, (k, number)) in starts.iter().enumerate() {
            let end = starts.get(j + 1).map(|s| s.0).unwrap_or(lines.len());
            if let Some(v) = lines[k + 1..end].iter().find_map(|l| em_value(l)) {
                match em.iter_mut().find(|(n, _)| n == number) {
                    Some(slot) => slot.1 = v,
                    None => em.push((*number, v)),
                }
            }
        }
        let names: Vec<Option<&str>> = sections.iter().map(|s| em.iter().find(|(n, _)| *n == s + 1).map(|(_, v)| *v)).collect();
        if !names.is_empty() && names.iter().all(|n| n.is_some_and(|v| !v.is_empty())) {
            return names.into_iter().map(|n| n.unwrap().to_string()).collect();
        }
    }
    let keys: Vec<Vec<&str>> = lines.iter().filter_map(|line| {
        let rest = line.strip_prefix("#KEY CHANNEL")?;
        let value = rest.trim_start_matches(is_blank);
        (value.len() < rest.len()).then(|| value.split(',').collect())
    }).collect();
    if !keys.is_empty() {
        return keys.iter().map(|k| (if k.len() > 2 { k[2] } else { k[k.len() - 1] }).trim().to_string()).collect();
    }
    let mut names: Vec<String> = Vec::new();
    for v in lines.iter().filter_map(|l| em_value(l)) {
        if !v.is_empty() && !names.iter().any(|n| n == v) {
            names.push(v.to_string());
        }
    }
    names
}

// -- the owner rule (docs/COMPOSITE.md) --------------------------------------------

/// What softWoRx writes at the start of its logs (`LOG_SIGNATURES`).
pub const LOG_SIGNATURES: [&[u8]; 4] = [b"#Tag 0x00FF0408", b"Resolve3D", b"DECON3D", b"FRAP Results"];

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

/// `owner`: softWoRx's logs are parts of their image -- `<file>.log` (the acquisition
/// log) and `<name>_log.txt` (the deconvolution log of `<name>.dv`); a log whose image
/// is missing is a part only if it is a softWoRx log.
pub fn owner(path: &Path, head: Option<&[u8]>) -> crate::parts::Owned {
    use crate::parts::{basename, cut, dirname, find, join, read_head, Part};
    let mut w = Vec::new();
    let Some(head) = head else { return (None, w) };
    let (name, folder) = (basename(path), dirname(path));
    let lower = name.to_lowercase();
    let image = if lower.ends_with("_log.txt") {
        format!("{}.dv", cut(&name, 8))
    } else if lower.ends_with(".log") {
        cut(&name, 4)
    } else {
        return (None, w);
    };
    if let Some(main) = find(&folder, &image, &mut w) {
        if read_head(&main).is_some_and(|h| sniff(&h)) {
            return (Some(Part::of(main)), w);
        }
    }
    if LOG_SIGNATURES.iter().any(|s| contains(head, s)) {
        let processed = find(&folder, &format!("{}_D3D.dv", text::stem(&image)), &mut w);
        let hint = processed.map(|p| format!("{} beside it opens", basename(&p))).unwrap_or_default();
        return (Some(Part::missing(join(&folder, &image), hint)), w);
    }
    (None, w)
}
