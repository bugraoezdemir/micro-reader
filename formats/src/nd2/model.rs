//! The images of ND2 files (versions 2 and 3), as micro-reader's Python backend builds
//! them (backends/nd2.py and backends/_nd2_run.py; Workplan RP2, MR56: the whole model in
//! Rust, Python only binds).
//!
//! - One file: its XY positions are the images, axes `tczyx` (+ `s` for RGB samples, read
//!   in R, G, B(, A) order from the order the camera block states); with `plates`, a file
//!   whose every XY point is named after a well as NIS-Elements names them reads as a
//!   plate.
//! - A NIS-Elements well-plate run (`Well<well>[_Point<name>_<n>]_Channel<name>_Seq<n>.nd2`,
//!   with `plates` and `multifile`): the run folder's files, one field per well point,
//!   its files' channels stacked along `c`.
//!
//! Every check, warning and refusal has the Python reader's text. Reads are planned here
//! for the read engine (rows of `PLAN_COLUMNS` integers; column 0 the file's number in
//! `Nd2Files::files`).

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::{meta, structure};
use crate::error::{Error, ErrorKind, Result};
use crate::plates::cellomics::standard_layout;
use crate::plates::{layout as plate_layout, row_label};
use crate::text::repr;
use crate::value::MV;

/// The first bytes of an ND2 file of version 2 or 3 (its first chunk's magic).
pub const CHUNK_MAGIC: [u8; 4] = 0x0ABE_CEDAu32.to_le_bytes();
/// Each frame chunk starts with a float64 timestamp.
pub const TIMESTAMP_BYTES: u64 = 8;
/// The chunk of the NIS-Elements job that acquired a file.
pub const JOB_CHUNK: &[u8] = b"CustomData|JobDefinitionV1_0!";
/// The read order of RGB samples, by their count.
const READ_ORDER_3: [char; 3] = ['R', 'G', 'B'];
const READ_ORDER_4: [char; 4] = ['R', 'G', 'B', 'A'];
/// Columns of one row of a read plan (the engine's `NCOL`).
pub const PLAN_COLUMNS: usize = 17;

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn text(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

/// `os.path.basename`.
fn basename(p: &str) -> String {
    Path::new(p).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

// ---------------------------------------------------------------- one file

/// One ND2 file: its structure, its frames' data ranges (read from their chunk headers
/// when first needed) and what its images share (`Nd2Parser`).
pub struct Nd2File {
    pub path: String,
    pub s: structure::Nd2Structure,
    headers: HashMap<u64, u64>,
    ranges: Mutex<HashMap<u64, Option<(u64, u64)>>>,
    /// RGB samples per channel
    pub samples: i64,
    /// the order the file stores its RGB samples in; None: not stated (or one sample)
    pub sample_order: Option<Vec<char>>,
    /// read sample -> stored position, when not the read order
    pub stored: Option<Vec<i64>>,
    pub dtype: &'static str,
    pub itemsize: i64,
}

impl Nd2File {
    /// The file at `path` with the checks of opening (`Nd2Parser._check`); its warnings
    /// go to `warnings`.
    pub fn open(path: &str, warnings: &mut Vec<(&'static str, String)>) -> Result<Self> {
        let s = structure::open(Path::new(path)).map_err(|e| match e.kind {
            ErrorKind::Unsupported => unsupported(format!("{}: {}", repr(path), e.message)),
            ErrorKind::Io => e,
            _ => corrupt(format!("{}: {e}", repr(path))),
        })?;
        let a = s.attributes.clone();
        let p = repr(path);
        if a.compression == Some("lossy") {
            return Err(unsupported(format!("{p}: lossy ND2 compression")));
        }
        if a.channels <= 0 || a.components % a.channels != 0 {
            return Err(unsupported(format!("{p}: {} components for {} channels", a.components, a.channels)));
        }
        let samples = a.components / a.channels;
        let (mut sample_order, mut stored) = (None, None);
        if samples > 1 {
            sample_order = meta::stored_sample_order(&s.picture, samples as usize);
            match &sample_order {
                None => warnings.push(("user", format!(
                    "{p}: the file does not state the order of its {samples} colour samples; they \
                     are read as stored and named R, G, B"))),
                Some(order) => {
                    let read: &[char] = if samples == 3 { &READ_ORDER_3 } else { &READ_ORDER_4 };
                    let at: Vec<i64> = read.iter()
                        .map(|c| order.iter().position(|o| o == c).unwrap_or(0) as i64).collect();
                    if at != (0..samples).collect::<Vec<_>>() {
                        stored = Some(at);
                    }
                }
            }
        }
        let (dtype, itemsize) = match a.bits_in_memory {
            8 => ("<u1", 1),
            16 => ("<u2", 2),
            32 => ("<f4", 4),
            64 => ("<u8", 8),
            b => return Err(unsupported(format!("{p}: {b} bits in memory"))),
        };
        let pixel = a.components * itemsize;
        if a.width_bytes < a.width * pixel {
            return Err(corrupt(format!("{p}: rows of {} bytes cannot hold {} pixels of {pixel} bytes",
                                       a.width_bytes, a.width)));
        }
        let kinds: Vec<&str> = s.loops.iter().map(|l| l.kind).collect();
        let mut seen = kinds.clone();
        seen.sort();
        seen.dedup();
        if seen.len() != kinds.len() {
            let listed: Vec<String> = kinds.iter().map(|k| repr(k)).collect();
            return Err(unsupported(format!("{p}: repeated experiment loops [{}]", listed.join(", "))));
        }
        let headers = s.frames.iter().copied().collect();
        Ok(Nd2File { path: path.to_string(), s, headers, ranges: Mutex::new(HashMap::new()), samples,
                     sample_order, stored, dtype, itemsize })
    }

    pub fn size(&self, kind: &str) -> i64 {
        self.s.loops.iter().find(|l| l.kind == kind).map(|l| l.count).unwrap_or(1)
    }

    pub fn frame_number(&self, t: i64, p: i64, z: i64) -> i64 {
        let mut n = 0;
        for l in &self.s.loops {
            let i = match l.kind { "T" => t, "P" => p, _ => z };
            n = n * l.count + i;
        }
        n
    }

    pub fn lossless(&self) -> bool {
        self.s.attributes.compression == Some("lossless")
    }

    /// The image shape of one position: (t, c, z, y, x) (+ samples).
    pub fn shape(&self) -> Vec<i64> {
        let a = &self.s.attributes;
        let mut shape = vec![self.size("T"), a.channels, self.size("Z"), a.height, a.width];
        if self.samples > 1 {
            shape.push(self.samples);
        }
        shape
    }

    /// The chunk data ranges (start, length) of frames `ns`, reading the headers not read
    /// yet (one handle for all, `file` when given); frames never written or whose header
    /// cannot be read are left out.
    pub fn ranges(&self, ns: &[u64], file: Option<&File>) -> HashMap<u64, (u64, u64)> {
        let mut cache = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
        let missing: Vec<(u64, u64)> = ns.iter().filter(|n| !cache.contains_key(n))
            .filter_map(|n| self.headers.get(n).map(|&at| (*n, at))).collect();
        if !missing.is_empty() {
            let opened;
            let f = match file {
                Some(f) => Ok(f),
                None => {
                    opened = File::open(&self.path);
                    opened.as_ref().map_err(|e| std::io::Error::new(e.kind(), e.to_string()))
                }
            };
            match f.and_then(|f| f.metadata().map(|m| (m.len(), f))) {
                Ok((len, f)) => {
                    let r = structure::Reader::new(f, len);
                    for (n, at) in missing {
                        cache.insert(n, structure::data_offset(&r, at).ok());
                    }
                }
                Err(_) => {
                    for (n, _) in missing {
                        cache.insert(n, None);
                    }
                }
            }
        }
        ns.iter().filter_map(|n| cache.get(n).copied().flatten().map(|v| (*n, v))).collect()
    }

    /// The mean interval (ms) between the frames of position `p`, from the stamps of its
    /// first and last frame written (`Nd2Parser.time_step`); None for one frame, stamps
    /// that do not grow, or a frame whose stamp cannot be found.
    pub fn time_step(&self, p: i64) -> std::io::Result<Option<f64>> {
        let written: Vec<i64> = (0..self.size("T"))
            .filter(|&t| self.headers.contains_key(&(self.frame_number(t, p, 0) as u64))).collect();
        if written.len() < 2 {
            return Ok(None);
        }
        let (first, last) = (written[0], *written.last().unwrap());
        let (nf, nl) = (self.frame_number(first, p, 0) as u64, self.frame_number(last, p, 0) as u64);
        let f = File::open(&self.path)?;
        let found = self.ranges(&[nf, nl], Some(&f));
        let (Some(a), Some(b)) = (found.get(&nf), found.get(&nl)) else { return Ok(None) };
        let len = f.metadata()?.len();
        let r = structure::Reader::new(&f, len);
        let stamp = |at: u64| -> std::io::Result<f64> {
            let b = r.read_at(at, 8)?;
            let b: [u8; 8] = b.try_into().map_err(|_| std::io::Error::from(std::io::ErrorKind::UnexpectedEof))?;
            Ok(f64::from_le_bytes(b))
        };
        let step = (stamp(b.0)? - stamp(a.0)?) / (last - first) as f64;
        Ok(if step > 0.0 { Some(step) } else { None })
    }

    /// The metadata of position `p` (`nd2_metadata`), for an image of `c` channels.
    pub fn metadata(&self, p: usize) -> Result<meta::Metadata> {
        let a = &self.s.attributes;
        let step = self.time_step(p as i64)?;
        meta::metadata(&self.s.picture, &self.s.experiment, p, a.channels, a.height, a.width, step)
            .map_err(|why| corrupt(format!("{}: its metadata cannot be read ({why})", repr(&self.path))))
    }

    /// Whether the images can have a position (`_nd2_metadata.placed`).
    pub fn placed(&self) -> Result<bool> {
        meta::placed(&self.s.picture)
            .map_err(|why| corrupt(format!("{}: its metadata cannot be read ({why})", repr(&self.path))))
    }

    /// The XY points' names (`dPosName`); None for a point without one.
    pub fn point_names(&self) -> Result<Vec<Option<String>>> {
        let points = meta::xy_points(&self.s.experiment)
            .map_err(|why| corrupt(format!("{}: its XY points cannot be read ({why})", repr(&self.path))))?;
        points.iter().map(|pt| match &pt.name {
            MV::None => Ok(None),
            MV::Str(s) => Ok(Some(s.clone())),
            _ => Err(corrupt(format!("{}: an XY point's name is not text", repr(&self.path)))),
        }).collect()
    }

    /// The well plate of the NIS-Elements job that acquired the file (`jobs_wellplate`).
    pub fn job_wellplate(&self) -> Option<(u64, u64)> {
        job_wellplate(&self.path, Some(&self.s.chunks))
    }

    /// The engine's codec of the frames: (kind, itemsize, samples, stored row bytes; 0 when
    /// the rows are whole pixels back to back).
    pub fn codec(&self) -> (&'static str, i64, i64, i64) {
        let a = &self.s.attributes;
        let row = a.width * a.components * self.itemsize;
        (if self.lossless() { "zlib" } else { "raw" }, self.itemsize, a.components,
         if a.width_bytes == row { 0 } else { a.width_bytes })
    }
}

/// The well plate of the NIS-Elements job that acquired the file at `path`
/// (`jobs_wellplate`): (rows, columns), or None: no job, or a plate the definition does
/// not hold, or a file whose job cannot be read. `chunks`: its chunk map, when read.
pub fn job_wellplate(path: &str, chunks: Option<&[(Vec<u8>, u64, u64)]>) -> Option<(u64, u64)> {
    let f = File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    let r = structure::Reader::new(&f, len);
    let read;
    let chunks = match chunks {
        Some(c) => c,
        None => {
            read = structure::chunkmap(&r).ok()?;
            &read[..]
        }
    };
    let (_, at, _) = chunks.iter().find(|(n, _, _)| n == JOB_CHUNK)?;
    let raw = structure::read_chunk(&r, *at, None).ok()?;
    let data = if raw.starts_with(b"LV0Z") {
        miniz_oxide::inflate::decompress_to_vec_zlib(raw.get(12..)?).ok()?
    } else {
        raw
    };
    let job = structure::decode_clx_lite(&data, 1).ok()?;
    let plate = find_wellplate(&job)?;
    Some((count(plate.get("uiYCount")?)?, count(plate.get("uiXCount")?)?))
}

/// Python's truthiness of a value `find` asks about.
fn truthy(v: &MV) -> bool {
    match v {
        MV::None => false,
        MV::Bool(b) => *b,
        MV::Int(i) => *i != 0,
        MV::UInt(u) => *u != 0,
        MV::Float(f) => *f != 0.0,
        MV::Str(s) => !s.is_empty(),
        MV::Bytes(b) => !b.is_empty(),
        MV::List(l) | MV::Tuple(l) => !l.is_empty(),
        MV::Dict(d) => !d.is_empty(),
        _ => true,
    }
}

/// Python's `int()` of a plate count.
fn count(v: &MV) -> Option<u64> {
    match v {
        MV::Int(i) if *i >= 0 => Some(*i as u64),
        MV::UInt(u) => Some(*u),
        MV::Bool(b) => Some(*b as u64),
        MV::Float(f) if f.is_finite() && *f >= 0.0 => Some(f.trunc() as u64),
        MV::Str(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// The first `CLxWellplate` with both counts, depth first in file order.
fn find_wellplate(node: &MV) -> Option<&MV> {
    match node {
        MV::Dict(d) => {
            if let Some(plate @ MV::Dict(_)) = node.get("CLxWellplate") {
                if plate.get("uiXCount").is_some_and(truthy) && plate.get("uiYCount").is_some_and(truthy) {
                    return Some(plate);
                }
            }
            d.iter().find_map(|(_, v)| find_wellplate(v))
        }
        MV::List(l) | MV::Tuple(l) => l.iter().find_map(find_wellplate),
        _ => None,
    }
}

// ---------------------------------------------------------------- names

/// `_plate.well_of`: (row, column), 0-based, of a label naming a well (``WELL_LABEL``:
/// ``^(?:well[\s_-]*)?([A-Za-z]{1,2})0*(\d{1,2})(?:[\s_.#-]+\d+)?$``, any case).
pub fn well_of(label: &str) -> Option<(u64, u64)> {
    let s: Vec<char> = label.trim().chars().collect();
    let mut starts = Vec::new();
    if s.len() >= 4 && s[..4].iter().collect::<String>().eq_ignore_ascii_case("well") {
        let mut k = 4;
        let mut seps = vec![4];
        while k < s.len() && (s[k].is_whitespace() || s[k] == '_' || s[k] == '-') {
            k += 1;
            seps.push(k);
        }
        seps.reverse();                          // greedy: the longest separator first
        starts.extend(seps);
    }
    starts.push(0);
    for start in starts {
        for nl in [2usize, 1] {
            let letters_end = start + nl;
            if letters_end > s.len() || !s[start..letters_end].iter().all(|c| c.is_ascii_alphabetic()) {
                continue;
            }
            let mut zeros = 0;
            while letters_end + zeros < s.len() && s[letters_end + zeros] == '0' {
                zeros += 1;
            }
            for z in (0..=zeros).rev() {
                let d0 = letters_end + z;
                for nd in [2usize, 1] {
                    let d1 = d0 + nd;
                    if d1 > s.len() || !s[d0..d1].iter().all(|c| c.is_ascii_digit()) {
                        continue;
                    }
                    if !(d1 == s.len() || counter_suffix(&s[d1..])) {
                        continue;
                    }
                    let column: u64 = s[d0..d1].iter().collect::<String>().parse().ok()?;
                    if column < 1 {
                        return None;
                    }
                    let mut row = 0u64;
                    for c in &s[start..letters_end] {
                        row = row * 26 + (c.to_ascii_uppercase() as u64 - 'A' as u64 + 1);
                    }
                    return Some((row - 1, column - 1));
                }
            }
        }
    }
    None
}

/// ``[\s_.#-]+\d+`` matching the whole of `rest`.
fn counter_suffix(rest: &[char]) -> bool {
    let sep = rest.iter().take_while(|c| c.is_whitespace() || matches!(c, '_' | '.' | '#' | '-')).count();
    sep > 0 && rest.len() > sep && rest[sep..].iter().all(|c| c.is_ascii_digit())
}

/// ``NIS_WELL_POINT``: a point NIS-Elements names after its well, a counter following
/// (``A10_0000``, ``E8.1``) or the column zero-padded (``B02``):
/// ``^(?:well[\s_-]*)?[A-Za-z]{1,2}(?:\d{1,2}[\s_.#-]+\d+|0\d)$``, any case.
pub fn nis_well_point(name: &str) -> bool {
    let s: Vec<char> = name.chars().collect();
    let mut starts = Vec::new();
    if s.len() >= 4 && s[..4].iter().collect::<String>().eq_ignore_ascii_case("well") {
        let mut k = 4;
        starts.push(4);
        while k < s.len() && (s[k].is_whitespace() || s[k] == '_' || s[k] == '-') {
            k += 1;
            starts.push(k);
        }
    }
    starts.push(0);
    starts.into_iter().any(|start| {
        [1usize, 2].iter().any(|&nl| {
            let e = start + nl;
            if e > s.len() || !s[start..e].iter().all(|c| c.is_ascii_alphabetic()) {
                return false;
            }
            let rest = &s[e..];
            let padded = rest.len() == 2 && rest[0] == '0' && rest[1].is_ascii_digit();
            let counted = [1usize, 2].iter().any(|&nd| rest.len() > nd
                && rest[..nd].iter().all(|c| c.is_ascii_digit()) && counter_suffix(&rest[nd..]));
            padded || counted
        })
    })
}

/// A run file's name (``RUN_FILE``,
/// ``^Well([A-Za-z]{1,2}\d{1,3})(?:_Point([^_]+)_(\d+))?_Channel(.+)_Seq(\d+)\.nd2$``,
/// any case): (well, point counter, channel, seq).
pub fn run_file(name: &str) -> Option<(String, Option<u64>, String, u64)> {
    let s: Vec<char> = name.chars().collect();
    let low: Vec<char> = s.iter().map(|c| c.to_ascii_lowercase()).collect();
    let starts = |at: usize, word: &str| -> bool {
        let w: Vec<char> = word.chars().collect();
        at + w.len() <= low.len() && low[at..at + w.len()] == w[..]
    };
    if !starts(0, "well") {
        return None;
    }
    for nl in [2usize, 1] {
        let le = 4 + nl;
        if le > s.len() || !s[4..le].iter().all(|c| c.is_ascii_alphabetic()) {
            continue;
        }
        for nd in [3usize, 2, 1] {
            let de = le + nd;
            if de > s.len() || !s[le..de].iter().all(|c| c.is_ascii_digit()) {
                continue;
            }
            let well: String = s[4..de].iter().collect();
            // the point, when there: _Point<not _>_<digits>
            let mut tries: Vec<(usize, Option<u64>)> = Vec::new();
            if starts(de, "_point") {
                let p0 = de + 6;
                let p1 = p0 + s[p0..].iter().take_while(|c| **c != '_').count();
                if p1 > p0 && p1 < s.len() && s[p1] == '_' {
                    let n1 = p1 + 1 + s[p1 + 1..].iter().take_while(|c| c.is_ascii_digit()).count();
                    if n1 > p1 + 1 {
                        let counter: Option<u64> = s[p1 + 1..n1].iter().collect::<String>().parse().ok();
                        if let Some(c) = counter {
                            tries.push((n1, Some(c)));
                        }
                    }
                }
            }
            tries.push((de, None));
            for (at, counter) in tries {
                if !starts(at, "_channel") {
                    continue;
                }
                let c0 = at + 8;
                // (.+) greedy: the last _Seq<digits>.nd2 that ends the name
                let mut k = s.len();
                while k > c0 {
                    k -= 1;
                    if k > c0 && starts(k, "_seq") {
                        let rest = &low[k + 4..];
                        let digits = rest.iter().take_while(|c| c.is_ascii_digit()).count();
                        if digits > 0 && rest[digits..].iter().collect::<String>() == ".nd2" {
                            let seq: u64 = rest[..digits].iter().collect::<String>().parse().ok()?;
                            return Some((well, counter, s[c0..k].iter().collect(), seq));
                        }
                    }
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------- the files' images

/// A run field's key: (well (row, column), point counter).
type FieldKey = ((u64, u64), Option<u64>);
/// An image's index (plate, acquisition, well, field).
type Index = Vec<(&'static str, i64)>;

/// One part of an image: a position of a file, its channels stacked along `c`.
#[derive(Debug, Clone)]
pub struct Part {
    pub file: usize,
    pub position: i64,
    pub channels: i64,
}

#[derive(Debug, Clone)]
pub struct Image {
    pub axes: String,
    pub shape: Vec<i64>,
    pub dtype: &'static str,
    pub name: String,
    /// the XY point's name (`_naming`), when the file names its points
    pub label: Option<String>,
    pub index: Vec<(&'static str, i64)>,
    pub read_unit: Option<Vec<i64>>,
    pub parts: Vec<Part>,
    /// run fields: each part's channel name (from its file name)
    pub part_names: Vec<String>,
    /// the order the first file stores RGB samples in (None: not stated, or one sample)
    pub sample_order: Option<Vec<char>>,
    /// a part's frames are compressed (decoded whole by the engine)
    pub lossless: bool,
    /// bytes of one decoded frame (the engine's share of the memory budget)
    pub segment_bytes: i64,
}

fn frame_facts(f: &Nd2File) -> (Option<Vec<char>>, bool, i64) {
    let a = &f.s.attributes;
    (f.sample_order.clone(), f.lossless(), a.height * a.width_bytes)
}

#[derive(Debug, Clone)]
pub struct Plate {
    pub name: String,
    pub row_names: Vec<String>,
    pub column_names: Vec<String>,
    pub wells: Vec<(u64, u64)>,
}

/// The images of an ND2 file, or of the well-plate run it belongs to.
pub struct Nd2Files {
    /// "nd2", "nd2-run" or "nd2-legacy"
    pub format: &'static str,
    pub files: Vec<Nd2File>,
    /// a legacy (JPEG 2000) file: its one file, `files` empty
    pub legacy: Option<super::legacy::LegacyFile>,
    pub images: Vec<Image>,
    pub plates: Vec<Plate>,
    /// (kind, text), in the order the Python reader warns: "user", "layout"
    pub warnings: Vec<(&'static str, String)>,
}

/// (row names, column names) of a `rows` x `columns` layout grown to hold `wells`
/// (`_plate.layout`), its warning added.
fn names_of(rows: u64, columns: u64, wells: &[(u64, u64)], at: &str,
            warnings: &mut Vec<(&'static str, String)>) -> (Vec<String>, Vec<String>) {
    let ((r, c), warn) = plate_layout(rows, columns, wells, at);
    if let Some(w) = warn {
        warnings.push(("layout", w));
    }
    ((0..r).map(row_label).collect(), (0..c).map(|k| (k + 1).to_string()).collect())
}

/// `plate_size`: the job's well plate, else the smallest standard plate holding
/// `wells`, with its warning.
fn plate_size(job: Option<(u64, u64)>, wells: &[(u64, u64)], at: &str, warnings: &mut Vec<(&'static str, String)>) -> (u64, u64) {
    if let Some(size) = job {
        return size;
    }
    let size = standard_layout(wells, 0).unwrap_or_else(|| {
        (wells.iter().map(|w| w.0).max().unwrap_or(0) + 1, wells.iter().map(|w| w.1).max().unwrap_or(0) + 1)
    });
    warnings.push(("layout", format!(
        "{}: the file names no well plate (no NIS-Elements job definition): laid out as the smallest \
         standard plate holding its wells, {} x {}", repr(at), size.0, size.1)));
    size
}

fn axes_of(f: &Nd2File) -> String {
    if f.samples > 1 { "tczyxs".into() } else { "tczyx".into() }
}

fn read_unit(f: &Nd2File) -> Option<Vec<i64>> {
    if !f.lossless() {
        return None;
    }
    let a = &f.s.attributes;
    let mut u = vec![1, a.channels, 1, a.height, a.width];
    if f.samples > 1 {
        u.push(f.samples);
    }
    Some(u)
}

impl Nd2Files {
    /// The images of the ND2 file at `path` (`nd2.open` for versions 2 and 3).
    pub fn open(path: &str, plates: bool, multifile: bool) -> Result<Self> {
        if super::legacy::is_legacy_file(Path::new(path)) {
            return Self::legacy(path);
        }
        if plates && multifile && run_file(&basename(path)).is_some() {
            return Self::run(path);
        }
        let mut warnings = Vec::new();
        let f = Nd2File::open(path, &mut warnings)?;
        let n = f.size("P");
        let plate = if plates { point_plate(&f, &mut warnings).map_err(|e| e.before(&warnings))? } else { None };
        let (index, found) = match plate {
            Some((index, plate)) => (index, vec![plate]),
            None => (vec![Vec::new(); n as usize], Vec::new()),
        };
        let (sample_order, lossless, segment_bytes) = frame_facts(&f);
        let mut images: Vec<Image> = (0..n).map(|p| Image {
            axes: axes_of(&f), shape: f.shape(), dtype: f.dtype,
            name: format!("{} position {p}", basename(path)), label: None,
            index: index[p as usize].clone(), read_unit: read_unit(&f),
            parts: vec![Part { file: 0, position: p, channels: f.s.attributes.channels }],
            part_names: Vec::new(), sample_order: sample_order.clone(), lossless, segment_bytes,
        }).collect();
        if images.len() > 1 {
            // _naming: the XY points' names tell them apart
            let names = f.point_names().map_err(|e| e.before(&warnings))?;
            if names.len() == images.len() {
                for (image, name) in images.iter_mut().zip(names) {
                    image.label = name.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
                }
            }
        }
        Ok(Nd2Files { format: "nd2", files: vec![f], legacy: None, images, plates: found, warnings })
    }

    /// A legacy (JPEG 2000) file: its XY positions (`_LegacyNd2File`).
    fn legacy(path: &str) -> Result<Self> {
        let f = super::legacy::LegacyFile::open(path)?;
        let mut unit = vec![1, 1, 1, f.height, f.width];
        if f.samples > 1 {
            unit.push(f.samples);
        }
        let images = (0..f.size("P")).map(|p| Image {
            axes: if f.samples > 1 { "tczyxs".into() } else { "tczyx".into() }, shape: f.shape(), dtype: f.dtype,
            name: format!("{} position {p}", basename(path)), label: None, index: Vec::new(),
            read_unit: Some(unit.clone()), parts: vec![Part { file: 0, position: p, channels: f.c }],
            part_names: Vec::new(), sample_order: None, lossless: true,
            segment_bytes: f.height * f.width * f.per_channel * f.itemsize,
        }).collect();
        let warnings = f.warnings.clone();
        Ok(Nd2Files { format: "nd2-legacy", files: Vec::new(), legacy: Some(f), images, plates: Vec::new(), warnings })
    }

    /// The files read, by the numbers plans give them.
    pub fn paths(&self) -> Vec<String> {
        match &self.legacy {
            Some(f) => vec![f.path.clone()],
            None => self.files.iter().map(|f| f.path.clone()).collect(),
        }
    }

    /// A NIS-Elements well-plate run (`_Nd2RunFile`): every run file of `path`'s folder.
    fn run(path: &str) -> Result<Self> {
        let given = repr(path);
        let abs = std::path::absolute(path)?;
        let folder = abs.parent().map(Path::to_path_buf).unwrap_or_default();
        let folder_text = text(&folder);
        let folder_name = basename(&folder_text);
        let mut paths: Vec<String> = std::fs::read_dir(&folder)?
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().map(|t| t.is_file() || (t.is_symlink() && e.path().is_file())).unwrap_or(false))
            .filter(|e| run_file(&e.file_name().to_string_lossy()).is_some())
            .map(|e| text(&folder.join(e.file_name())))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(std::io::Error::new(std::io::ErrorKind::NotFound, format!("{given}: no such run file")).into());
        }
        // (well, point counter) -> [(seq, channel, path)], in order of first appearance
        let mut keys: Vec<FieldKey> = Vec::new();
        let mut fields: HashMap<FieldKey, Vec<(u64, String, String)>> = HashMap::new();
        for p in &paths {
            let (well, counter, channel, seq) = run_file(&basename(p)).expect("listed as a run file");
            let rc = well_of(&well).ok_or_else(|| unsupported(format!("{}: {} is not a well name", repr(p), repr(&well))))?;
            let key = (rc, counter);
            if !fields.contains_key(&key) {
                keys.push(key);
            }
            fields.entry(key).or_default().push((seq, channel, p.clone()));
        }
        let mut wells: Vec<(u64, u64)> = keys.iter().map(|k| k.0).collect();
        wells.sort();
        wells.dedup();
        let number: HashMap<(u64, u64), usize> = wells.iter().enumerate().map(|(w, rc)| (*rc, w)).collect();
        let mut warnings = Vec::new();
        let size = plate_size(job_wellplate(&paths[0], None), &wells, &folder_text, &mut warnings);
        let mut order = keys.clone();
        order.sort_by_key(|k| (number[&k.0], k.1.unwrap_or(0)));   // stable, as Python's sorted
        let mut files: Vec<Nd2File> = Vec::new();
        let mut images: Vec<Image> = Vec::new();
        let mut field_of: HashMap<(u64, u64), i64> = HashMap::new();
        for key in order {
            let (rc, counter) = key;
            let mut members = fields[&key].clone();
            members.sort();
            let names: Vec<String> = members.iter().map(|m| m.1.clone()).collect();
            let mut lower: Vec<String> = names.iter().map(|n| n.to_lowercase()).collect();
            lower.sort();
            lower.dedup();
            let label = format!("{}{}", row_label(rc.0), rc.1 + 1);
            if lower.len() != names.len() {
                let shown: Vec<String> = members.iter().take(3).map(|m| repr(&basename(&m.2))).collect();
                let at = counter.map(|c| format!(" at point {c}")).unwrap_or_default();
                return Err(unsupported(format!(
                    "{given}: well {label} has several files of one channel{at} ([{}]): not a run \
                     micro-reader reads as a plate; open one file with multifile=False or plates=False",
                    shown.join(", "))).before(&warnings));
            }
            let mut parts = Vec::new();
            for (_, _, p) in &members {
                let f = Nd2File::open(p, &mut warnings).map_err(|e| e.before(&warnings))?;
                if f.size("P") != 1 {
                    return Err(unsupported(format!(
                        "{} holds {} XY positions; a run file micro-reader reads as a plate holds one. Open it \
                         with multifile=False or plates=False", repr(p), f.size("P"))).before(&warnings));
                }
                parts.push(files.len());
                files.push(f);
            }
            let f = *field_of.entry(rc).and_modify(|v| *v += 1).or_insert(0);
            let name = format!("{folder_name} well {label} field {f}");
            let first = &files[parts[0]];
            if parts.iter().any(|&k| files[k].samples > 1) {
                return Err(unsupported(format!(
                    "{name}: its files hold RGB samples, which a well-plate run does not stack yet; open one \
                     file with multifile=False")).before(&warnings));
            }
            let s0 = first.shape();
            for &k in &parts[1..] {
                let s = files[k].shape();
                if (s[0], &s[2..]) != (s0[0], &s0[2..]) || files[k].dtype != first.dtype {
                    return Err(unsupported(format!(
                        "{name}: its channel files differ in shape or type ({} {}, {} {}); open one file with \
                         multifile=False", py_tuple(&s0), numpy_name(first.dtype), py_tuple(&s), numpy_name(files[k].dtype)))
                        .before(&warnings));
                }
            }
            let channels: i64 = parts.iter().map(|&k| files[k].s.attributes.channels).sum();
            let (_, _, segment_bytes) = frame_facts(first);
            let lossless = parts.iter().any(|&k| files[k].lossless());
            images.push(Image {
                axes: "tczyx".into(), shape: vec![s0[0], channels, s0[2], s0[3], s0[4]], dtype: first.dtype,
                name, label: None,
                index: vec![("plate", 0), ("acquisition", 0), ("well", number[&rc] as i64), ("field", f)],
                read_unit: if parts.len() == 1 { read_unit(first) } else { None },
                parts: parts.iter().map(|&k| Part { file: k, position: 0, channels: files[k].s.attributes.channels }).collect(),
                part_names: names, sample_order: None, lossless, segment_bytes,
            });
        }
        let (row_names, column_names) = names_of(size.0, size.1, &wells, &folder_text, &mut warnings);
        let plate = Plate { name: folder_name, row_names, column_names, wells };
        Ok(Nd2Files { format: "nd2-run", files, legacy: None, images, plates: vec![plate], warnings })
    }

    /// Whether the images can have a position: any file placed.
    pub fn placed(&self) -> Result<bool> {
        for f in &self.files {
            if f.placed()? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The metadata of image `k`: its first part's; a run field's channels are its parts'
    /// (a channel without a name takes its file name's).
    pub fn metadata(&self, k: usize) -> Result<meta::Metadata> {
        let image = &self.images[k];
        let first = &image.parts[0];
        if let Some(f) = &self.legacy {
            return f.metadata(first.position);
        }
        let mut m = self.files[first.file].metadata(first.position as usize)?;
        if image.part_names.is_empty() {
            return Ok(m);
        }
        let mut channels = Vec::new();
        for (part, name) in image.parts.iter().zip(&image.part_names) {
            let own = if part.file == first.file {
                m.channels.clone()
            } else {
                let other = self.files[part.file].metadata(part.position as usize)?;
                m.periods_warnings += other.periods_warnings;
                other.channels
            };
            let own = if own.is_empty() {
                vec![meta::Channel { name: None, color: None, emission: None, excitation: None }; part.channels as usize]
            } else {
                own
            };
            for mut ch in own {
                let named = match &ch.name {
                    None => false,
                    Some(v) => truthy(v),
                };
                if !named {
                    ch.name = Some(MV::Str(name.clone()));
                }
                channels.push(ch);
            }
        }
        m.channels = channels;
        Ok(m)
    }

    /// The read plan of image `k`'s block: `ranges` (start, stop) per axis (t, c, z, y, x,
    /// and s for RGB), the output's byte `strides` per axis. Returns the rows (column 0:
    /// the file number, column 3: the codec number in `codecs`, column 13: the byte offset
    /// in the output), the codecs, and the samples read as the Python reader counts them
    /// for uncompressed frames (`separate`: bytes skipped rather than read again).
    pub fn plan(&self, k: usize, ranges: &[(i64, i64)], strides: &[i64], separate: i64)
                -> Result<Plan> {
        let image = &self.images[k];
        let rgb = image.axes.len() == 6;
        if ranges.len() != image.axes.len() || strides.len() != image.axes.len() {
            return Err(corrupt(format!("an ND2 read of {} axes for an image of {}", ranges.len(), image.axes.len())));
        }
        let (t, c, z, y, x) = (ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
        let s = if rgb { ranges[5] } else { (0, 1) };
        let mut st = [0i64; 6];
        st[..strides.len()].copy_from_slice(strides);
        if !rgb {
            st[5] = 0;
        }
        let mut plan = Plan::default();
        if let Some(f) = &self.legacy {
            plan.rows = f.plan(image.parts[0].position, ranges, strides)?;
            plan.codecs.push(("jpeg2k", f.itemsize, f.per_channel, 0));
            plan.lossless = true;
            return Ok(plan);
        }
        let mut codec_at: HashMap<(&'static str, i64, i64, i64), usize> = HashMap::new();
        let mut c0 = 0;                                   // the part's first channel in the image
        for part in &image.parts {
            let (lo, hi) = (c.0.max(c0), c.1.min(c0 + part.channels));
            if lo < hi {
                let f = &self.files[part.file];
                let spec = f.codec();
                let n = codec_at.len();
                let codec = *codec_at.entry(spec).or_insert_with(|| {
                    plan.codecs.push(spec);
                    n
                });
                let dst = (lo - c.0) * st[1];
                let local = (lo - c0, hi - c0);
                let frames = plan_part(f, part.position, part.file as i64, codec as i64, t, local, z, y, x, s,
                                       &st, dst, &mut plan.rows);
                if f.lossless() {
                    plan.lossless = true;
                } else {
                    let a = &f.s.attributes;
                    let width = x.1 - x.0;
                    let skipped = a.width_bytes - width * a.components * f.itemsize;
                    let whole = width * 2 >= a.width || skipped <= separate;
                    plan.counted += frames * (y.1 - y.0) * (if whole { a.width } else { width }) * a.components;
                }
            }
            c0 += part.channels;
        }
        Ok(plan)
    }
}

/// A read plan (`Nd2Files::plan`).
#[derive(Default, Debug)]
pub struct Plan {
    pub rows: Vec<[i64; PLAN_COLUMNS]>,
    /// (kind, itemsize, samples, row bytes) per codec number
    pub codecs: Vec<(&'static str, i64, i64, i64)>,
    /// samples read of uncompressed frames, as the Python reader counts them
    pub counted: i64,
    /// a part is "lossless" (zlib): the engine counts what it decodes
    pub lossless: bool,
}

/// The rows of position `p` of file `f` (number `file`), channels `c` of it, written at
/// `dst` plus the strides; returns the number of frames written in the file.
#[allow(clippy::too_many_arguments)]
fn plan_part(f: &Nd2File, p: i64, file: i64, codec: i64, t: (i64, i64), c: (i64, i64), z: (i64, i64),
             y: (i64, i64), x: (i64, i64), s: (i64, i64), st: &[i64; 6], dst: i64,
             rows: &mut Vec<[i64; PLAN_COLUMNS]>) -> i64 {
    let a = &f.s.attributes;
    let samples = f.samples;
    let lossless = f.lossless();
    let wanted: Vec<u64> = (t.0..t.1).flat_map(|ti| (z.0..z.1).map(move |zi| (ti, zi)))
        .map(|(ti, zi)| f.frame_number(ti, p, zi) as u64).collect();
    let found = f.ranges(&wanted, None);
    let mut frames = 0;
    for ti in t.0..t.1 {
        for zi in z.0..z.1 {
            let n = f.frame_number(ti, p, zi) as u64;
            let Some(&(start, length)) = found.get(&n) else { continue };
            frames += 1;
            let (off, len) = (start + TIMESTAMP_BYTES, length.saturating_sub(TIMESTAMP_BYTES));
            let count = if lossless { len as i64 } else { 0 };
            if samples == 1 && f.stored.is_none() {
                // one sample per channel: the frame's channels are its samples, written a
                // channel stride apart, so one row reads the frame once for all of them
                let base = dst + (ti - t.0) * st[0] + (zi - z.0) * st[2];
                rows.push([file, off as i64, count, codec, -1, a.height, a.width, y.0, y.1, x.0, x.1,
                           c.0, c.1, base, st[3], st[4], st[1]]);
                continue;
            }
            for ci in c.0..c.1 {
                let base = dst + (ti - t.0) * st[0] + (ci - c.0) * st[1] + (zi - z.0) * st[2];
                let mut row = |s0: i64, s1: i64, at: i64| {
                    rows.push([file, off as i64, count, codec, -1, a.height, a.width, y.0, y.1, x.0, x.1,
                               ci * samples + s0, ci * samples + s1, at, st[3], st[4], st[5]]);
                };
                match &f.stored {
                    None => row(s.0, s.1, base),
                    Some(order) => {
                        for si in s.0..s.1 {
                            let o = order[si as usize];
                            row(o, o + 1, base + (si - s.0) * st[5]);
                        }
                    }
                }
            }
        }
    }
    frames
}

/// `_point_plate`: (per position its index, the plate) when every XY point is named after
/// a well, else None.
fn point_plate(f: &Nd2File, warnings: &mut Vec<(&'static str, String)>)
               -> Result<Option<(Vec<Index>, Plate)>> {
    let names = f.point_names()?;
    if names.is_empty() || names.len() as i64 != f.size("P") {
        return Ok(None);
    }
    if !names.iter().all(|n| nis_well_point(n.as_deref().unwrap_or(""))) {
        return Ok(None);
    }
    let at: Vec<Option<(u64, u64)>> = names.iter().map(|n| well_of(n.as_deref().unwrap_or(""))).collect();
    if at.iter().any(Option::is_none) {
        return Ok(None);
    }
    let at: Vec<(u64, u64)> = at.into_iter().flatten().collect();
    if standard_layout(&at, 0).is_none() {
        return Ok(None);
    }
    let mut wells = at.clone();
    wells.sort();
    wells.dedup();
    let size = plate_size(f.job_wellplate(), &wells, &f.path, warnings);
    let number: HashMap<(u64, u64), i64> = wells.iter().enumerate().map(|(w, rc)| (*rc, w as i64)).collect();
    let mut seen: HashMap<(u64, u64), i64> = HashMap::new();
    let mut index = Vec::new();
    for rc in &at {
        let field = *seen.get(rc).unwrap_or(&0);
        index.push(vec![("plate", 0), ("acquisition", 0), ("well", number[rc]), ("field", field)]);
        seen.insert(*rc, field + 1);
    }
    let (row_names, column_names) = names_of(size.0, size.1, &wells, &f.path, warnings);
    let base = basename(&f.path);
    let name = match base.rfind('.') {
        Some(k) if k > 0 && !base[..k].chars().all(|c| c == '.') => base[..k].to_string(),
        _ => base,
    };
    Ok(Some((index, Plate { name, row_names, column_names, wells })))
}

/// A shape as Python prints a tuple.
fn py_tuple(v: &[i64]) -> String {
    let parts: Vec<String> = v.iter().map(|n| n.to_string()).collect();
    if parts.len() == 1 { format!("({},)", parts[0]) } else { format!("({})", parts.join(", ")) }
}

/// numpy's name of a dtype string.
fn numpy_name(d: &str) -> &'static str {
    match d {
        "<u1" => "uint8",
        "<u2" => "uint16",
        "<f4" => "float32",
        "<u8" => "uint64",
        _ => "unknown",
    }
}

/// The folder and its run files (`run_files`), for the owner rules.
pub fn run_files(folder: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(folder)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file() && run_file(&e.file_name().to_string_lossy()).is_some())
        .map(|e| folder.join(e.file_name()))
        .collect();
    out.sort_by_key(|p| text(p));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wells_as_python_names_them() {
        assert_eq!(well_of("A10_0000"), Some((0, 9)));
        assert_eq!(well_of("B02_0003"), Some((1, 1)));
        assert_eq!(well_of("E8.1"), Some((4, 7)));
        assert_eq!(well_of("Well C5"), Some((2, 4)));
        assert_eq!(well_of("AB12"), Some((27, 11)));
        assert_eq!(well_of("A0"), None);
        assert_eq!(well_of("A100"), None);
        assert_eq!(well_of("A001"), Some((0, 0)));
        assert_eq!(well_of("P1"), Some((15, 0)));
    }

    #[test]
    fn nis_points() {
        for yes in ["A10_0000", "B02_0003", "E8.1", "B02", "well A1_2", "WellA01"] {
            assert!(nis_well_point(yes), "{yes}");
        }
        for no in ["P1", "S2", "A1", "Point 1", ""] {
            assert!(!nis_well_point(no), "{no}");
        }
    }

    #[test]
    fn run_names() {
        assert_eq!(run_file("WellB05_ChannelDIA_Seq0000.nd2"),
                   Some(("B05".into(), None, "DIA".into(), 0)));
        assert_eq!(run_file("WellA01_PointA01_0003_ChannelFITC BP_Seq0003.nd2"),
                   Some(("A01".into(), Some(3), "FITC BP".into(), 3)));
        assert_eq!(run_file("wella01_channelx_seq1.ND2"), Some(("a01".into(), None, "x".into(), 1)));
        assert_eq!(run_file("WellA01_ChannelA_Seq1_Seq2.nd2"), Some(("A01".into(), None, "A_Seq1".into(), 2)));
        assert_eq!(run_file("WellA01_Seq0000.nd2"), None);
        assert_eq!(run_file("image.nd2"), None);
    }
}
