//! NRRD (Nearly Raw Raster Data: `.nrrd`, `.nhdr` + its data files), read in Rust
//! (Workplan WP20), checked against pynrrd:
//!
//! - The header: "NRRD000N", `field: value` lines and `key:=value` pairs, up to a blank
//!   line (the data follows in an attached `.nrrd`) or the end (a detached `.nhdr`, whose
//!   `data file` is one file, a `LIST` of files or a `%d` pattern, each a slab of the
//!   slowest axis).
//! - Encodings: raw, gzip, text (ascii) and hex; bzip2 is refused. `line skip` and
//!   `byte skip` (-1: the data is the file's last bytes) as the spec defines them.
//! - Axes, fastest first: an axis is spatial when its kind says so (`domain`, `space`,
//!   `time` is time), else when its space direction is not `none`, its spacing or axis
//!   minimum not NaN. Spatial axes are x, y, z in order; the first other axis is `s` when
//!   its kind is a colour and it is the fastest axis, else `c`. A file that marks no axis
//!   either way has x, y, z first. Any further axis is an index ("sequence"): nothing
//!   says what it is.
//!
//! Like the PTU module, this one returns the pixels, in native byte order: the slabs of
//! the slowest axis (`Nrrd::read`).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    Raw,
    Gzip,
    Text,
    Hex,
}

/// What an axis is in micro-reader's model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    X,
    Y,
    Z,
    T,
    C,
    S,
    Sequence,
}

impl Role {
    pub fn letter(self) -> &'static str {
        match self {
            Role::X => "x",
            Role::Y => "y",
            Role::Z => "z",
            Role::T => "t",
            Role::C => "c",
            Role::S => "s",
            Role::Sequence => "sequence",
        }
    }
}

/// A data file: path, and where its data starts (lines, then bytes; -1: the last bytes).
#[derive(Debug, Clone)]
pub struct DataFile {
    pub path: PathBuf,
    pub offset: u64,
}

#[derive(Debug)]
pub struct Nrrd {
    pub path: PathBuf,
    pub version: u32,
    /// numpy dtype name (int8 ... float64)
    pub dtype: &'static str,
    pub itemsize: usize,
    pub big_endian: bool,
    pub encoding: Encoding,
    /// sizes, fastest axis first
    pub sizes: Vec<u64>,
    pub roles: Vec<Role>,
    /// per axis the pixel size and its unit as written, where the file gives one
    pub spacing: Vec<Option<(f64, String)>>,
    pub origin: Option<Vec<f64>>,
    pub labels: Vec<String>,
    pub kinds: Vec<String>,
    /// every field and key-value pair, as written
    pub fields: Vec<(String, String)>,
    pub files: Vec<DataFile>,
    /// the slowest axis' slabs per data file
    pub slab: u64,
    line_skip: u64,
    byte_skip: i64,
    decoded: Mutex<Vec<Option<Arc<Vec<u8>>>>>,
}

fn dtype_of(t: &str) -> Option<(&'static str, usize)> {
    Some(match t {
        "signed char" | "int8" | "int8_t" => ("int8", 1),
        "uchar" | "unsigned char" | "uint8" | "uint8_t" => ("uint8", 1),
        "short" | "short int" | "signed short" | "signed short int" | "int16" | "int16_t" => ("int16", 2),
        "ushort" | "unsigned short" | "unsigned short int" | "uint16" | "uint16_t" => ("uint16", 2),
        "int" | "signed int" | "int32" | "int32_t" => ("int32", 4),
        "uint" | "unsigned int" | "uint32" | "uint32_t" => ("uint32", 4),
        "longlong" | "long long" | "long long int" | "signed long long" | "signed long long int" | "int64" | "int64_t" => ("int64", 8),
        "ulonglong" | "unsigned long long" | "unsigned long long int" | "uint64" | "uint64_t" => ("uint64", 8),
        "float" => ("float32", 4),
        "double" => ("float64", 8),
        _ => return None,
    })
}

/// Splits `(a,b,c) none (d,e,f)` into its vectors (None for `none`).
fn vectors(v: &str) -> Vec<Option<Vec<f64>>> {
    let mut out = Vec::new();
    let mut rest = v.trim();
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix('(') {
            let end = r.find(')').unwrap_or(r.len());
            out.push(Some(r[..end].split(',').map(|x| x.trim().parse::<f64>().unwrap_or(f64::NAN)).collect()));
            rest = r.get(end + 1..).unwrap_or("").trim_start();
        } else {
            let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
            out.push(None);
            rest = rest[end..].trim_start();
        }
    }
    out
}

/// Splits `"a b" "c"` or `a b c` into its items.
fn quoted(v: &str) -> Vec<String> {
    let v = v.trim();
    if v.starts_with('"') {
        v.split('"').enumerate().filter(|(i, _)| i % 2 == 1).map(|(_, s)| s.to_string()).collect()
    } else {
        v.split_whitespace().map(str::to_string).collect()
    }
}

fn number(s: &str) -> f64 {
    match s.to_ascii_lowercase().as_str() {
        "nan" => f64::NAN,
        "inf" | "+inf" => f64::INFINITY,
        "-inf" => f64::NEG_INFINITY,
        t => t.parse().unwrap_or(f64::NAN),
    }
}

const COLOR_KINDS: [&str; 6] = ["rgb-color", "hsv-color", "xyz-color", "rgba-color", "2-vector", "3-color"];

fn roles(n: usize, kinds: &[String], spatial_hint: &[Option<bool>]) -> Vec<Role> {
    let spatial: Vec<Option<bool>> = (0..n).map(|k| {
        match kinds.get(k).map(|s| s.to_ascii_lowercase()) {
            Some(s) if s == "domain" || s == "space" => Some(true),
            Some(s) if s == "time" => Some(false),
            Some(s) if s != "???" && s != "none" && !s.is_empty() => Some(false),
            _ => spatial_hint.get(k).copied().flatten(),
        }
    }).collect();
    if spatial.iter().all(Option::is_none) {
        // nothing marks any axis: x, y, z first, the rest unnamed
        return (0..n).map(|k| [Role::X, Role::Y, Role::Z].get(k).copied().unwrap_or(Role::Sequence)).collect();
    }
    let mut out = Vec::with_capacity(n);
    let mut next_space = [Role::X, Role::Y, Role::Z].into_iter();
    let (mut have_c, mut have_t) = (false, false);
    for (k, &is_space) in spatial.iter().enumerate() {
        let kind = kinds.get(k).map(|s| s.to_ascii_lowercase()).unwrap_or_default();
        let role = if kind == "time" && !have_t {
            have_t = true;
            Role::T
        } else if is_space != Some(false) {
            next_space.next().unwrap_or(Role::Sequence)
        } else if !have_c {
            have_c = true;
            if k == 0 && COLOR_KINDS.contains(&kind.as_str()) { Role::S } else { Role::C }
        } else {
            Role::Sequence
        };
        out.push(role);
    }
    out
}

fn unit_name(u: &str) -> String {
    match u.trim() {
        "mm" | "millimeter" | "millimeters" | "millimetre" => "millimeter".into(),
        "um" | "µm" | "μm" | "micron" | "microns" | "micrometer" | "micrometers" | "micrometre" => "micrometer".into(),
        "nm" | "nanometer" | "nanometers" => "nanometer".into(),
        "cm" => "centimeter".into(),
        "m" | "meter" | "meters" => "meter".into(),
        "s" | "sec" | "second" | "seconds" => "second".into(),
        "ms" => "millisecond".into(),
        other => other.into(),
    }
}

pub fn is_nrrd(head: &[u8]) -> bool {
    head.len() >= 8 && &head[..7] == b"NRRD000" && head[7].is_ascii_digit()
}

pub fn open(path: &Path) -> Result<Nrrd> {
    let bytes = {
        use std::io::Read;
        let mut f = std::fs::File::open(path).map_err(|e| io(path, e))?;
        let mut head = vec![0u8; 1 << 16];
        let mut n = 0;
        loop {
            let k = f.read(&mut head[n..]).map_err(|e| io(path, e))?;
            n += k;
            if k == 0 || n == head.len() {
                break;
            }
        }
        head.truncate(n);
        // a header longer than 64 kB: read on until its blank line
        if n == 1 << 16 && !head.windows(2).any(|w| w == b"\n\n") {
            f.read_to_end(&mut head).map_err(|e| io(path, e))?;
        }
        head
    };
    if !is_nrrd(&bytes) {
        return Err(Error::new(ErrorKind::NotFormat("NRRD"), "not an NRRD file"));
    }
    let version = (bytes[7] - b'0') as u32;
    let mut fields: Vec<(String, String)> = Vec::new();
    let mut p = 0usize;
    let mut first = true;
    let mut data_offset: Option<u64> = None;
    let mut list_files: Option<Vec<String>> = None;
    while p < bytes.len() {
        let end = bytes[p..].iter().position(|&c| c == b'\n').map_or(bytes.len(), |k| p + k);
        let line = String::from_utf8_lossy(&bytes[p..end]).trim_end_matches('\r').to_string();
        p = end + 1;
        if first {
            first = false;
            continue;
        }
        if let Some(files) = list_files.as_mut() {
            if !line.is_empty() {
                files.push(line.trim().to_string());
            }
            continue;
        }
        if line.is_empty() {
            data_offset = Some(p as u64);
            break;
        }
        if line.starts_with('#') {
            continue;
        }
        if let Some(k) = line.find(":=") {
            fields.push((line[..k].to_string(), line[k + 2..].to_string()));
        } else if let Some(k) = line.find(": ") {
            let (name, value) = (line[..k].trim().to_ascii_lowercase(), line[k + 2..].trim().to_string());
            let is_list = (name == "data file" || name == "datafile") && value.starts_with("LIST");
            fields.push((name, value));
            if is_list {
                list_files = Some(Vec::new());
            }
        } else {
            return Err(corrupt(format!("NRRD: a header line {line:?} with neither ': ' nor ':='")));
        }
    }
    let get = |n: &str| fields.iter().rev().find(|(k, _)| k == n).map(|(_, v)| v.as_str());
    let get2 = |a: &str, b: &str| get(a).or_else(|| get(b));
    let t = get("type").ok_or_else(|| corrupt("NRRD: no type"))?;
    let (dtype, itemsize) = dtype_of(t).ok_or_else(|| unsupported(format!("NRRD: type {t:?}")))?;
    let dimension: usize = get("dimension").and_then(|v| v.trim().parse().ok()).ok_or_else(|| corrupt("NRRD: no dimension"))?;
    let sizes: Vec<u64> = get("sizes").ok_or_else(|| corrupt("NRRD: no sizes"))?
        .split_whitespace().map(|v| v.parse::<u64>()).collect::<std::result::Result<_, _>>()
        .map_err(|_| corrupt("NRRD: sizes that are not whole numbers"))?;
    if sizes.len() != dimension || dimension == 0 || sizes.contains(&0) {
        return Err(corrupt(format!("NRRD: sizes {sizes:?} for dimension {dimension}")));
    }
    let encoding = match get("encoding").map(|v| v.trim().to_ascii_lowercase()) {
        Some(e) if e == "raw" => Encoding::Raw,
        Some(e) if e == "gz" || e == "gzip" => Encoding::Gzip,
        Some(e) if e == "txt" || e == "text" || e == "ascii" => Encoding::Text,
        Some(e) if e == "hex" => Encoding::Hex,
        Some(e) => return Err(unsupported(format!("NRRD: encoding {e:?}"))),
        None => return Err(corrupt("NRRD: no encoding")),
    };
    let big_endian = match get("endian").map(|v| v.trim().to_ascii_lowercase()) {
        Some(e) if e == "big" => true,
        Some(e) if e == "little" => false,
        Some(e) => return Err(corrupt(format!("NRRD: endian {e:?}"))),
        None if itemsize > 1 && matches!(encoding, Encoding::Raw | Encoding::Gzip) => return Err(corrupt("NRRD: no endian")),
        None => false,
    };
    let line_skip: u64 = get2("line skip", "lineskip").and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    let byte_skip: i64 = get2("byte skip", "byteskip").and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    let dir = path.parent().unwrap_or(Path::new("."));
    let (files, slab) = match get2("data file", "datafile") {
        None => {
            let offset = data_offset.ok_or_else(|| corrupt("NRRD: no data file and no data after the header"))?;
            (vec![DataFile { path: path.to_path_buf(), offset }], sizes[dimension - 1])
        }
        Some(v) if v.starts_with("LIST") => {
            let names = list_files.unwrap_or_default();
            let sub: usize = v[4..].trim().parse().unwrap_or(dimension - 1);
            let files: Vec<DataFile> = names.iter().map(|n| DataFile { path: dir.join(n), offset: 0 }).collect();
            (files, slab_of(&sizes, sub)?)
        }
        Some(v) if v.contains('%') => {
            let parts: Vec<&str> = v.split_whitespace().collect();
            if parts.len() < 4 {
                return Err(corrupt(format!("NRRD: data file pattern {v:?}")));
            }
            let (min, max, step): (i64, i64, i64) = (parts[1].parse().unwrap_or(0), parts[2].parse().unwrap_or(0), parts[3].parse().unwrap_or(1));
            let sub: usize = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(dimension - 1);
            if step == 0 {
                return Err(corrupt("NRRD: data file pattern of step 0"));
            }
            let mut files = Vec::new();
            let mut i = min;
            while (step > 0 && i <= max) || (step < 0 && i >= max) {
                files.push(DataFile { path: dir.join(printf_int(parts[0], i)), offset: 0 });
                i += step;
            }
            (files, slab_of(&sizes, sub)?)
        }
        Some(v) => (vec![DataFile { path: dir.join(v.trim()), offset: 0 }], sizes[dimension - 1]),
    };
    let slowest = sizes[dimension - 1];
    if files.is_empty() || slab * files.len() as u64 != slowest {
        return Err(corrupt(format!("NRRD: {} data files of {slab} slabs for an axis of {slowest}", files.len())));
    }
    let kinds: Vec<String> = get("kinds").map(|v| v.split_whitespace().map(str::to_string).collect()).unwrap_or_default();
    let labels = get("labels").map(quoted).unwrap_or_default();
    let directions = get("space directions").map(vectors);
    let spacings: Option<Vec<f64>> = get("spacings").map(|v| v.split_whitespace().map(number).collect());
    let mins: Option<Vec<f64>> = get2("axis mins", "axismins").map(|v| v.split_whitespace().map(number).collect());
    let hint: Vec<Option<bool>> = (0..dimension).map(|k| {
        if let Some(d) = &directions {
            if d.len() == dimension {
                return Some(d[k].is_some());
            }
        }
        if let Some(s) = &spacings {
            if let Some(v) = s.get(k) {
                return Some(!v.is_nan());
            }
        }
        if let Some(m) = &mins {
            if let Some(v) = m.get(k) {
                return Some(!v.is_nan());
            }
        }
        None
    }).collect();
    let roles = roles(dimension, &kinds, &hint);
    let space_units = get("space units").map(quoted).unwrap_or_default();
    let units = get("units").map(quoted).unwrap_or_default();
    let mut spacing: Vec<Option<(f64, String)>> = vec![None; dimension];
    // directions per axis; a header that lists them for the spatial axes only (one
    // per spatial axis) gives them to those axes in order
    let spatial_axes: Vec<usize> = (0..dimension).filter(|&k| matches!(roles[k], Role::X | Role::Y | Role::Z)).collect();
    let per_axis: Option<Vec<Option<Vec<f64>>>> = directions.as_ref().and_then(|d| {
        if d.len() == dimension {
            Some(d.clone())
        } else if d.len() == spatial_axes.len() && d.iter().all(Option::is_some) {
            let mut v = vec![None; dimension];
            for (&k, x) in spatial_axes.iter().zip(d) {
                v[k] = x.clone();
            }
            Some(v)
        } else {
            None
        }
    });
    if let Some(d) = per_axis.as_ref() {
        let mut s = 0;
        for (k, v) in d.iter().enumerate() {
            if let Some(v) = v {
                let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                if norm.is_finite() && norm > 0.0 {
                    spacing[k] = Some((norm, space_units.get(s).map(|u| unit_name(u)).unwrap_or_default()));
                }
                s += 1;
            }
        }
    } else if let Some(sp) = &spacings {
        for (k, v) in sp.iter().enumerate().take(dimension) {
            if v.is_finite() && *v > 0.0 {
                spacing[k] = Some((*v, units.get(k).map(|u| unit_name(u)).unwrap_or_default()));
            }
        }
    }
    let origin = get("space origin").and_then(|v| vectors(v).into_iter().next().flatten());
    let n_files = files.len();
    Ok(Nrrd {
        path: path.to_path_buf(), version, dtype, itemsize, big_endian, encoding, sizes, roles, spacing, origin, labels,
        kinds, fields, files, slab, line_skip, byte_skip, decoded: Mutex::new(vec![None; n_files]),
    })
}

fn slab_of(sizes: &[u64], sub: usize) -> Result<u64> {
    // each file holds axes 0..sub; a subdim of dimension - 1 means one slab per file
    if sub == 0 || sub > sizes.len() {
        return Err(corrupt(format!("NRRD: data file sub-dimension {sub}")));
    }
    Ok(if sub == sizes.len() { sizes[sizes.len() - 1] } else { 1 })
}

/// `name%03d.raw` with `i` (the integer conversions of printf).
fn printf_int(pattern: &str, i: i64) -> String {
    let Some(k) = pattern.find('%') else { return pattern.to_string() };
    let rest = &pattern[k + 1..];
    let end = rest.find(|c: char| c.is_ascii_alphabetic()).unwrap_or(rest.len());
    let spec = &rest[..end];
    let tail = rest.get(end + 1..).unwrap_or("");
    let width: usize = spec.trim_start_matches('0').parse().unwrap_or(0);
    let body = if spec.starts_with('0') { format!("{i:0width$}") } else { format!("{i:width$}") };
    format!("{}{body}{tail}", &pattern[..k])
}

impl Nrrd {
    /// The bytes of one slab of the slowest axis (all faster axes).
    fn slab_bytes(&self) -> u64 {
        self.sizes[..self.sizes.len() - 1].iter().product::<u64>() * self.itemsize as u64
    }

    /// Data file `k`, decoded (native byte order), kept for the next reads.
    fn decoded(&self, k: usize) -> Result<Arc<Vec<u8>>> {
        if let Some(d) = self.decoded.lock().unwrap()[k].clone() {
            return Ok(d);
        }
        let f = &self.files[k];
        let raw = std::fs::read(&f.path).map_err(|e| io(&f.path, e))?;
        let mut start = f.offset as usize;
        for _ in 0..self.line_skip {
            start += raw.get(start..).and_then(|s| s.iter().position(|&c| c == b'\n')).ok_or_else(|| corrupt("NRRD: line skip past the data"))? + 1;
        }
        let want = (self.slab_bytes() * self.slab) as usize;
        let n = want / self.itemsize;
        let mut bytes: Vec<u8> = match self.encoding {
            Encoding::Raw | Encoding::Gzip => {
                let body = if self.encoding == Encoding::Gzip {
                    crate::gzip::gunzip(&raw[start.min(raw.len())..]).map_err(|e| corrupt(format!("NRRD: {e}")))?
                } else {
                    raw[start.min(raw.len())..].to_vec()
                };
                let (a, b) = if self.byte_skip == -1 {
                    if body.len() < want {
                        return Err(corrupt(format!("NRRD: {} of {want} bytes of data", body.len())));
                    }
                    (body.len() - want, body.len())
                } else {
                    let a = self.byte_skip.max(0) as usize;
                    (a, a + want)
                };
                if body.len() < b {
                    return Err(corrupt(format!("NRRD: {}: {} bytes of data, {want} expected", f.path.display(), body.len().saturating_sub(a))));
                }
                let mut v = body[a..b].to_vec();
                if self.big_endian != cfg!(target_endian = "big") && self.itemsize > 1 {
                    crate::swap::swap_units(&mut v, self.itemsize);
                }
                v
            }
            Encoding::Text => {
                let text = String::from_utf8_lossy(&raw[start.min(raw.len())..]);
                let values: Vec<&str> = text.split(|c: char| c.is_whitespace() || c == ',').filter(|s| !s.is_empty()).take(n).collect();
                if values.len() < n {
                    return Err(corrupt(format!("NRRD: {} of {n} values in the text data", values.len())));
                }
                let mut v = Vec::with_capacity(want);
                for s in values {
                    self.push_text(&mut v, s)?;
                }
                v
            }
            Encoding::Hex => {
                let digits: Vec<u8> = raw[start.min(raw.len())..].iter().filter(|c| c.is_ascii_hexdigit()).copied().collect();
                if digits.len() < 2 * want {
                    return Err(corrupt("NRRD: hex data shorter than the image"));
                }
                let hex = |c: u8| (c as char).to_digit(16).unwrap() as u8;
                let mut v: Vec<u8> = digits[..2 * want].as_chunks::<2>().0.iter().map(|d| hex(d[0]) << 4 | hex(d[1])).collect();
                if self.big_endian != cfg!(target_endian = "big") && self.itemsize > 1 {
                    crate::swap::swap_units(&mut v, self.itemsize);
                }
                v
            }
        };
        bytes.truncate(want);
        let arc = Arc::new(bytes);
        // keep decoded files only where decoding cost something (raw is read again)
        if self.encoding != Encoding::Raw {
            self.decoded.lock().unwrap()[k] = Some(arc.clone());
        }
        Ok(arc)
    }

    fn push_text(&self, v: &mut Vec<u8>, s: &str) -> Result<()> {
        let bad = || corrupt(format!("NRRD: text value {s:?} for type {}", self.dtype));
        let f = || number(s);
        let i = || -> Result<i128> {
            s.parse::<i128>().or_else(|_| s.parse::<f64>().map(|x| x as i128)).map_err(|_| bad())
        };
        match self.dtype {
            "int8" => v.extend((i()? as i8).to_ne_bytes()),
            "uint8" => v.extend((i()? as u8).to_ne_bytes()),
            "int16" => v.extend((i()? as i16).to_ne_bytes()),
            "uint16" => v.extend((i()? as u16).to_ne_bytes()),
            "int32" => v.extend((i()? as i32).to_ne_bytes()),
            "uint32" => v.extend((i()? as u32).to_ne_bytes()),
            "int64" => v.extend((i()? as i64).to_ne_bytes()),
            "uint64" => v.extend((i()? as u64).to_ne_bytes()),
            "float32" => v.extend((f() as f32).to_ne_bytes()),
            _ => v.extend(f().to_ne_bytes()),
        }
        Ok(())
    }

    /// Slabs `k0..k1` of the slowest axis into `out` (native byte order, C order of the
    /// reversed sizes with the slowest axis cut to `k1 - k0`).
    pub fn read(&self, k0: u64, k1: u64, out: &mut [u8]) -> Result<()> {
        let slowest = self.sizes[self.sizes.len() - 1];
        if k0 >= k1 || k1 > slowest {
            return Err(corrupt(format!("NRRD: slabs {k0}..{k1} of {slowest}")));
        }
        let per = self.slab_bytes() as usize;
        if out.len() != per * (k1 - k0) as usize {
            return Err(corrupt(format!("NRRD: an output of {} bytes for {} slabs of {per}", out.len(), k1 - k0)));
        }
        let mut k = k0;
        while k < k1 {
            let file = (k / self.slab) as usize;
            let within = k % self.slab;
            let n = (self.slab - within).min(k1 - k);
            let dst = &mut out[(k - k0) as usize * per..(k - k0 + n) as usize * per];
            if self.encoding == Encoding::Raw && self.line_skip == 0 && self.byte_skip >= 0 {
                use std::io::{Read, Seek, SeekFrom};
                let f = &self.files[file];
                let mut h = std::fs::File::open(&f.path).map_err(|e| io(&f.path, e))?;
                h.seek(SeekFrom::Start(f.offset + self.byte_skip as u64 + within * per as u64)).map_err(|e| io(&f.path, e))?;
                h.read_exact(dst).map_err(|e| io(&f.path, e))?;
                if self.big_endian != cfg!(target_endian = "big") && self.itemsize > 1 {
                    crate::swap::swap_units(dst, self.itemsize);
                }
            } else {
                let d = self.decoded(file)?;
                dst.copy_from_slice(&d[within as usize * per..(within + n) as usize * per]);
            }
            k += n;
        }
        Ok(())
    }
}
