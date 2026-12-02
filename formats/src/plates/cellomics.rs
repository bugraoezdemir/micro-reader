//! Thermo Fisher Cellomics / CellInsight plates (`.C01`), as micro-reader's Python reader
//! (backends/cellomics.py) reads them: a folder of `.C01` files, one plane each, named
//! `<plate>_<well>f<field>d<channel>.C01`.
//!
//! - A `.C01` file: 4 bytes, then one zlib stream: a 52-byte header (width, height, planes,
//!   bits per pixel, compression, pixels per metre in x and y) and the pixels (`plane`).
//! - The set: every `.C01` file of the folder (one plate per `<plate>` prefix), or the one
//!   file; one image per field, its channels in `d` order (a missing one reads as zeros).
//! - The layout: the smallest standard plate of at least 96 wells holding the wells.

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};

use super::{layout, quoted, repr, row_label};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

/// The smallest plate a Cellomics layout is guessed as.
pub const MINIMUM_WELLS: u64 = 96;
/// `STANDARD_LAYOUTS`: (rows, columns) of the standard plates.
pub const STANDARD_LAYOUTS: [(u64, u64); 7] = [(2, 3), (3, 4), (4, 6), (6, 8), (8, 12), (16, 24), (32, 48)];

/// `standard_layout`: the smallest standard plate of at least `minimum` wells holding them.
pub fn standard_layout(wells: &[(u64, u64)], minimum: u64) -> Option<(u64, u64)> {
    let rows = wells.iter().map(|w| w.0).max()? + 1;
    let cols = wells.iter().map(|w| w.1).max()? + 1;
    STANDARD_LAYOUTS.iter().copied().find(|(r, c)| rows <= *r && cols <= *c && r * c >= minimum)
}

/// `FILE_NAME.match`: (plate, (row, column), field, channel) of `<plate>_<well>f<field>d<channel>.C01`.
pub fn parse_name(name: &str) -> Option<(String, (u64, u64), u64, u64)> {
    let lower = name.to_ascii_lowercase();
    if !lower.ends_with(".c01") || name.len() < 4 {
        return None;
    }
    let stem: Vec<char> = name[..name.len() - 4].chars().collect();
    // the longest plate prefix whose rest matches _<L{1,2}><D{2}>f<D{2,3}>d<D>
    for split in (1..stem.len()).rev() {
        if stem[split] != '_' {
            continue;
        }
        let rest = &stem[split + 1..];
        if let Some(found) = match_rest(rest) {
            let plate: String = stem[..split].iter().collect();
            return Some((plate, found.0, found.1, found.2));
        }
    }
    None
}

fn match_rest(r: &[char]) -> Option<((u64, u64), u64, u64)> {
    for letters in 1..=2 {
        for fdigits in 2..=3 {
            if r.len() != letters + 2 + 1 + fdigits + 1 + 1 {
                continue;
            }
            let l = &r[..letters];
            let w = &r[letters..letters + 2];
            let f = &r[letters + 3..letters + 3 + fdigits];
            let d = r[r.len() - 1];
            if !l.iter().all(|c| c.is_ascii_alphabetic()) || !w.iter().all(|c| c.is_ascii_digit())
                || !r[letters + 2].eq_ignore_ascii_case(&'f') || !f.iter().all(|c| c.is_ascii_digit())
                || !r[r.len() - 2].eq_ignore_ascii_case(&'d') || !d.is_ascii_digit() {
                continue;
            }
            let mut row = 0u64;
            for ch in l {
                row = row * 26 + (ch.to_ascii_uppercase() as u64 - 'A' as u64 + 1);
            }
            let col: u64 = w.iter().collect::<String>().parse().ok()?;
            if col < 1 {
                return None; // well_of refuses column 0
            }
            let field: u64 = f.iter().collect::<String>().parse().ok()?;
            return Some(((row - 1, col - 1), field, d.to_digit(10)? as u64));
        }
    }
    None
}

/// A `.C01` file's header values and its inflated stream.
pub fn decoded(path: &Path) -> Result<([i64; 14], Vec<u8>)> {
    let raw = std::fs::read(path)?;
    let data = miniz_oxide::inflate::decompress_to_vec_zlib(raw.get(4..).unwrap_or(&[]))
        .map_err(|e| corrupt(format!("{}: not a Cellomics .C01 zlib stream ({e:?})", quoted(path))))?;
    if data.len() < 52 {
        return Err(corrupt(format!("{}: {} bytes, shorter than the header", quoted(path), data.len())));
    }
    let i32_at = |o: usize| i32::from_le_bytes(data[o..o + 4].try_into().unwrap()) as i64;
    let i16_at = |o: usize| i16::from_le_bytes(data[o..o + 2].try_into().unwrap()) as i64;
    // <iiihhiiiiiiiii: i i i h h i i i i i i i i i
    let mut h = [0i64; 14];
    let mut o = 0;
    for (k, size) in [4, 4, 4, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4].iter().enumerate() {
        h[k] = if *size == 4 { i32_at(o) } else { i16_at(o) };
        o += size;
    }
    Ok((h, data))
}

/// (16-bit?, (height, width), pixel sizes x / y in um).
pub type Layout = (bool, (i64, i64), Vec<(&'static str, f64)>);
/// A field's channels and their files.
type Channels = Vec<(u64, PathBuf)>;
/// A field (row, column, field) and its channels' files.
type FieldFiles = ((u64, u64, u64), Channels);

/// `_layout_of`: (16-bit?, (height, width), pixel size x / y in um) from a file's header.
pub fn layout_of(path: &Path) -> Result<Layout> {
    let (h, _) = decoded(path)?;
    let (width, height, planes, bits, compression, ppm_x, ppm_y) = (h[1], h[2], h[3], h[4], h[5], h[7], h[8]);
    if planes != 1 || compression != 0 || (bits != 8 && bits != 16) {
        return Err(unsupported(format!("{}: {planes} planes of {bits} bits, compression {compression}: micro-reader reads one plane of 8 or 16 bits, uncompressed in the stream", quoted(path))));
    }
    if width < 1 || height < 1 {
        return Err(corrupt(format!("{}: {width} x {height} pixels", quoted(path))));
    }
    let sizes = [("x", ppm_x), ("y", ppm_y)].into_iter().filter(|(_, p)| *p > 0).map(|(a, p)| (a, 1e6 / p as f64)).collect();
    Ok((bits == 16, (height, width), sizes))
}

#[derive(Debug, Clone)]
pub struct Field {
    pub name: String,
    pub plate: usize,
    pub well: usize,
    pub field: u64,
    /// per channel its file (None: missing)
    pub files: Vec<Option<PathBuf>>,
}

#[derive(Debug, Clone)]
pub struct Plate {
    pub name: String,
    pub rows: u64,
    pub columns: u64,
    pub wells: Vec<(u64, u64)>,
}

#[derive(Debug, Clone)]
pub struct Cellomics {
    pub sixteen: bool,
    pub shape_yx: (i64, i64),
    pub sizes: Vec<(&'static str, f64)>,
    pub plates: Vec<Plate>,
    pub fields: Vec<Field>,
    /// (kind, text)
    pub warnings: Vec<(&'static str, String)>,
}

fn c01_files(folder: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(folder).into_iter().flatten().flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()) && parse_name(&e.file_name().to_string_lossy()).is_some())
        .map(|e| e.path()).collect();
    v.sort();
    v
}

pub fn open(path: &Path, multifile: bool) -> Result<Cellomics> {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if parse_name(&name).is_none() {
        return Err(unsupported(format!("{}: a .C01 file not named <plate>_<well>f<field>d<channel>.C01; micro-reader finds its well, field and channel in that name", quoted(path))));
    }
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let folder = abs.parent().map(Path::to_path_buf).unwrap_or_default();
    let paths = if multifile { c01_files(&folder) } else { vec![abs.clone()] };
    // plate -> [(row, column, field), {channel: path}]
    let mut by_plate: std::collections::BTreeMap<String, Vec<FieldFiles>> = Default::default();
    for p in &paths {
        let (plate, (r, c), f, ch) = parse_name(&p.file_name().unwrap().to_string_lossy()).unwrap();
        let fields = by_plate.entry(plate).or_default();
        let k = match fields.iter().position(|(k, _)| *k == (r, c, f)) {
            Some(k) => k,
            None => {
                fields.push(((r, c, f), Vec::new()));
                fields.len() - 1
            }
        };
        match fields[k].1.iter_mut().find(|(x, _)| *x == ch) {
            Some(slot) => slot.1 = p.clone(),
            None => fields[k].1.push((ch, p.clone())),
        }
    }
    let (sixteen, shape_yx, sizes) = layout_of(path)?;
    let mut plates = Vec::new();
    let mut out = Vec::new();
    let mut warnings = Vec::new();
    let (mut missing, mut example): (u64, Option<String>) = (0, None);
    for (p, (pname, fields)) in by_plate.iter().enumerate() {
        let mut wells: Vec<(u64, u64)> = fields.iter().map(|((r, c, _), _)| (*r, *c)).collect();
        wells.sort_unstable();
        wells.dedup();
        let mut channels: Vec<u64> = fields.iter().flat_map(|(_, ch)| ch.iter().map(|(c, _)| *c)).collect();
        channels.sort_unstable();
        channels.dedup();
        let size = standard_layout(&wells, MINIMUM_WELLS).unwrap_or_else(|| (wells.iter().map(|w| w.0).max().unwrap() + 1, wells.iter().map(|w| w.1).max().unwrap() + 1));
        let ((rows, cols), warning) = layout(size.0, size.1, &wells, &format!("{} plate {pname}", folder.to_string_lossy()));
        warnings.extend(warning.map(|w| ("layout", w)));
        plates.push(Plate { name: pname.clone(), rows, columns: cols, wells: wells.clone() });
        let well_of = |r: u64, c: u64| wells.binary_search(&(r, c)).unwrap();
        let mut order: Vec<&FieldFiles> = fields.iter().collect();
        order.sort_by_key(|((r, c, f), _)| (well_of(*r, *c), *f));
        for ((r, c, f), chans) in order {
            let files: Vec<Option<PathBuf>> = channels.iter().map(|ch| chans.iter().find(|(x, _)| x == ch).map(|(_, p)| p.clone())).collect();
            if let Some(k) = files.iter().position(Option::is_none) {
                missing += files.iter().filter(|f| f.is_none()).count() as u64;
                example.get_or_insert_with(|| format!("{pname}_{}{:02}f{f:02}d{}.C01", row_label(*r), c + 1, channels[k]));
            }
            out.push(Field { name: format!("{pname} well {}{} field {f}", row_label(*r), c + 1), plate: p, well: well_of(*r, *c), field: *f, files });
        }
    }
    if missing > 0 {
        warnings.push(("missing", format!("{}: {missing} channel files are missing (e.g. {}): those channels read as zeros",
                                         quoted(path), repr(example.as_deref().unwrap_or("")))));
    }
    Ok(Cellomics { sixteen, shape_yx, sizes, plates, fields: out, warnings })
}

/// A plane's pixels (little-endian, rows top-down) of the `.C01` at `path`, checked against
/// the field's size and depth.
pub fn plane(path: &Path, shape_yx: (i64, i64), sixteen: bool, field: &str) -> Result<Vec<u8>> {
    let (h, data) = decoded(path)?;
    let (y, x) = shape_yx;
    if (h[2], h[1]) != (y, x) || (h[4] == 16) != sixteen {
        return Err(corrupt(format!("{}: {} x {}, {} bits; the field {} is {y} x {x} {}", quoted(path), h[2], h[1], h[4],
                                   repr(field), if sixteen { "uint16" } else { "uint8" })));
    }
    let n = (y * x) as usize * if sixteen { 2 } else { 1 };
    if data.len() < 52 + n {
        return Err(corrupt(format!("{}: the pixels end early", quoted(path))));
    }
    Ok(data[52..52 + n].to_vec())
}
