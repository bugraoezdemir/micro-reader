//! AmiraMesh / Avizo lattices (`.am`): the text header, its uniform lattice and the data
//! sections of its `Lattice` fields, read in Rust only (new format).
//!
//! - **Header:** `# AmiraMesh` or `# Avizo`, then `BINARY-LITTLE-ENDIAN`, `BINARY` (big
//!   endian) or `ASCII`; `define Lattice nx ny nz` (x fastest); the `Parameters` block;
//!   each field `Lattice { type[n] name } @k` with its encoding `(HxZip,size)`,
//!   `(HxByteRLE,size)` or none (raw); the data sections `@k`.
//! - **Fields:** each `Lattice` field is an image: byte, short, ushort, int, float,
//!   double, n components as samples. Other fields (surfaces, materials) are left out.
//! - **Pixel size:** from the top-level `BoundingBox` (the first and last voxels'
//!   centres: (max - min) / (n - 1)) of a `uniform` lattice, in the unit of
//!   `Units { Coordinates }`; none when the header gives no unit (none is assumed).

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::text::quoted;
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

/// Whether `head` starts an AmiraMesh / Avizo file.
pub fn is_amira(head: &[u8]) -> bool {
    head.starts_with(b"# AmiraMesh") || head.starts_with(b"# Avizo")
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Encoding {
    Raw,
    Ascii,
    Zip,
    ByteRle,
}

/// One `Lattice` field.
#[derive(Debug)]
pub struct Field {
    pub name: String,
    /// the AmiraMesh type: byte, short, ushort, int, float, double
    pub kind: String,
    /// numpy's code (native order)
    pub dtype: &'static str,
    pub item: usize,
    pub components: usize,
    pub encoding: Encoding,
    /// the section number (`@k`)
    pub section: u32,
    /// where the section's data starts
    pub offset: u64,
    /// the stored bytes (compressed: the size given; raw: the voxels' bytes)
    pub stored: u64,
    /// a compressed (or ASCII) field, decoded once
    decoded: OnceLock<Vec<u8>>,
}

#[derive(Debug)]
pub struct Amira {
    pub path: PathBuf,
    /// x, y, z
    pub dims: [u64; 3],
    pub big_endian: bool,
    pub version: String,
    pub coord_type: Option<String>,
    pub bounding_box: Option<[f64; 6]>,
    pub unit: Option<String>,
    pub content: Option<String>,
    pub fields: Vec<Field>,
}

fn type_of(kind: &str) -> Option<(&'static str, usize)> {
    Some(match kind {
        "byte" => ("u1", 1),
        "short" => ("i2", 2),
        "ushort" => ("u2", 2),
        "int" => ("i4", 4),
        "float" => ("f4", 4),
        "double" => ("f8", 8),
        _ => return None,
    })
}

/// A field definition: (type, components, name, section, encoding name and size).
type FieldLine = (String, usize, String, u32, Option<(String, u64)>);

/// `Lattice { byte[3] Data } @1(HxZip,1234)` -> its `FieldLine`.
fn field_line(line: &str) -> Option<FieldLine> {
    let rest = line.strip_prefix("Lattice")?.trim_start().strip_prefix('{')?;
    let (inside, after) = rest.split_once('}')?;
    let mut words = inside.split_whitespace();
    let (ty, name) = (words.next()?, words.next()?);
    let (kind, components) = match ty.split_once('[') {
        Some((k, n)) => (k.to_string(), n.trim_end_matches(']').parse().ok()?),
        None => (ty.to_string(), 1),
    };
    let after = after.trim().strip_prefix('@')?;
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    let section = digits.parse().ok()?;
    let enc = after[digits.len()..].trim().strip_prefix('(').and_then(|e| e.strip_suffix(')')).and_then(|e| {
        let (n, s) = e.split_once(',')?;
        Some((n.trim().to_string(), s.trim().parse().ok()?))
    });
    Some((kind, components, name.to_string(), section, enc))
}

fn unquote(v: &str) -> String {
    v.trim().trim_end_matches(',').trim().trim_matches('"').to_string()
}

/// Where the line `@k` starts its data in `raw` (searched from `from`): after the line.
fn section_start(raw: &[u8], k: u32, from: usize) -> Option<usize> {
    let marker = format!("@{k}");
    let m = marker.as_bytes();
    let mut pos = from;
    while let Some(i) = raw.get(pos..)?.windows(m.len()).position(|w| w == m) {
        let at = pos + i;
        let line_start = at == 0 || raw[at - 1] == b'\n';
        let end = at + m.len();
        let tail = raw.get(end..end + 2).unwrap_or(&[]);
        if line_start && (tail.first() == Some(&b'\n') || tail == b"\r\n") {
            return Some(end + if tail.first() == Some(&b'\n') { 1 } else { 2 });
        }
        pos = at + 1;
    }
    None
}

pub fn open(path: &Path) -> Result<Amira> {
    use std::io::Read;
    let at = quoted(path);
    let f = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let len = f.metadata().map_err(|e| io(path, e))?.len();
    // the header: up to its first data section; 4 MB is plenty (headers keep histories)
    let mut raw = Vec::new();
    f.take(4 << 20).read_to_end(&mut raw).map_err(|e| io(path, e))?;
    if !is_amira(&raw) {
        return Err(corrupt(format!("{at}: not an AmiraMesh file (no '# AmiraMesh' or '# Avizo' line)")));
    }
    let first = raw.split(|&b| b == b'\n').next().unwrap_or(&[]);
    let first = String::from_utf8_lossy(first).to_string();
    let (big_endian, ascii) = if first.contains("BINARY-LITTLE-ENDIAN") {
        (false, false)
    } else if first.contains("BINARY") {
        (true, false)
    } else if first.contains("ASCII") {
        (false, true)
    } else {
        return Err(unsupported(format!("{at}: AmiraMesh header {:?}: neither BINARY nor ASCII", first.trim())));
    };
    let version = first.split_whitespace().last().unwrap_or("").to_string();
    // the header text (latin-1) until the first data section
    let data1 = section_start(&raw, 1, 0);
    let head_end = data1.map(|d| d.saturating_sub(4)).unwrap_or(raw.len());
    let text: String = raw[..head_end].iter().map(|&c| c as char).collect();
    let mut dims = None;
    let mut defs = Vec::new();
    let (mut coord_type, mut bounding_box, mut unit, mut content) = (None, None, None, None);
    let mut stack: Vec<String> = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if stack.is_empty() {
            if let Some(rest) = t.strip_prefix("define Lattice") {
                let v: Vec<u64> = rest.split_whitespace().filter_map(|w| w.parse().ok()).collect();
                if v.len() != 3 {
                    return Err(unsupported(format!("{at}: a lattice of {} dimensions ({t:?})", v.len())));
                }
                dims = Some([v[0], v[1], v[2]]);
                continue;
            }
            if t.starts_with("Lattice") {
                if let Some(d) = field_line(t) {
                    defs.push(d);
                }
                continue;
            }
        }
        let (opens, closes) = (t.matches('{').count(), t.matches('}').count());
        if opens > closes {
            stack.push(t.split(|c: char| c.is_whitespace() || c == '{').next().unwrap_or("").to_string());
            continue;
        }
        if closes > opens {
            for _ in 0..closes - opens {
                stack.pop();
            }
            continue;
        }
        let (key, value) = t.split_once(char::is_whitespace).unwrap_or((t, ""));
        match (stack.iter().map(String::as_str).collect::<Vec<_>>().as_slice(), key) {
            (["Parameters"], "CoordType") => coord_type = Some(unquote(value)),
            (["Parameters"], "Content") => content = Some(unquote(value)),
            (["Parameters"], "BoundingBox") => {
                let v: Vec<f64> = value.trim_end_matches(',').split_whitespace().filter_map(|w| w.parse().ok()).collect();
                if v.len() == 6 {
                    bounding_box = Some([v[0], v[1], v[2], v[3], v[4], v[5]]);
                }
            }
            (["Parameters", "Units"], "Coordinates") => unit = Some(unquote(value)),
            _ => {}
        }
    }
    let dims = dims.ok_or_else(|| unsupported(format!("{at}: no 'define Lattice' line (not a lattice: a surface or another AmiraMesh object)")))?;
    if dims.contains(&0) {
        return Err(corrupt(format!("{at}: a lattice of {} x {} x {}", dims[0], dims[1], dims[2])));
    }
    if defs.is_empty() {
        return Err(unsupported(format!("{at}: no Lattice field")));
    }
    let voxels = dims.iter().product::<u64>();
    let mut fields = Vec::new();
    let mut from = 0usize;
    // data sections in file order
    defs.sort_by_key(|d| d.3);
    for (kind, components, name, section, enc) in defs {
        let (dtype, item) = type_of(&kind).ok_or_else(|| unsupported(format!("{at}: field {name:?} of type {kind}")))?;
        let encoding = match (&enc, ascii) {
            (_, true) => Encoding::Ascii,
            (None, false) => Encoding::Raw,
            (Some((e, _)), false) if e == "HxZip" => Encoding::Zip,
            (Some((e, _)), false) if e == "HxByteRLE" => Encoding::ByteRle,
            (Some((e, _)), false) => return Err(unsupported(format!("{at}: field {name:?} encoded as {e}"))),
        };
        if encoding == Encoding::ByteRle && item != 1 {
            return Err(unsupported(format!("{at}: HxByteRLE on {kind} values")));
        }
        // searched from the end of the previous field's data (never inside binary data)
        let start = match section_start(&raw, section, from.min(raw.len())) {
            Some(s) => s,
            None => {
                // past the bytes read: look on from `from`
                use std::io::{Seek, SeekFrom};
                let mut f = std::fs::File::open(path).map_err(|e| io(path, e))?;
                f.seek(SeekFrom::Start(from as u64)).map_err(|e| io(path, e))?;
                let mut piece = vec![0u8; 1 << 16];
                let n = f.read(&mut piece).map_err(|e| io(path, e))?;
                section_start(&piece[..n], section, 0).map(|s| from + s)
                    .ok_or_else(|| corrupt(format!("{at}: no data section @{section} for field {name:?}")))?
            }
        };
        let raw_bytes = voxels * (components * item) as u64;
        let stored = match (&enc, encoding) {
            // a size of 0 (Avizo writes it): not given; the stream runs to the file's end
            (Some((_, size)), Encoding::Zip | Encoding::ByteRle) if *size > 0 => *size,
            (Some(_), Encoding::Zip | Encoding::ByteRle) => len - start as u64,
            (_, Encoding::Ascii) => len - start as u64,
            _ => raw_bytes,
        };
        if start as u64 + stored > len {
            return Err(corrupt(format!("{at}: field {name:?} needs {stored} bytes from byte {start}, the file has {len}")));
        }
        from = if encoding == Encoding::Ascii { start } else { start + stored as usize };
        fields.push(Field { name, kind, dtype, item, components, encoding, section, offset: start as u64, stored,
                            decoded: OnceLock::new() });
    }
    Ok(Amira { path: path.to_path_buf(), dims, big_endian, version, coord_type, bounding_box, unit, content, fields })
}

impl Amira {
    /// The voxel size per axis (x, y, z) of a uniform lattice whose unit the header gives.
    pub fn sizes(&self) -> Vec<(&'static str, Quantity)> {
        let (Some(b), Some(u)) = (self.bounding_box, self.unit.as_deref()) else { return Vec::new() };
        if self.coord_type.as_deref().is_some_and(|c| c != "uniform") {
            return Vec::new();
        }
        ["x", "y", "z"].into_iter().enumerate().filter_map(|(k, a)| {
            let n = self.dims[k];
            (n > 1).then(|| (b[2 * k + 1] - b[2 * k]) / (n - 1) as f64)
                .and_then(|v| units::quantity_of(v, Some(u), true, None)).map(|q| (a, q))
        }).collect()
    }

    fn plane_bytes(&self, f: &Field) -> u64 {
        self.dims[0] * self.dims[1] * (f.components * f.item) as u64
    }

    /// A compressed or ASCII field, decoded (native order), once.
    fn decoded<'a>(&self, f: &'a Field) -> Result<&'a [u8]> {
        if let Some(d) = f.decoded.get() {
            return Ok(d);
        }
        use std::io::{Read, Seek, SeekFrom};
        let at = quoted(&self.path);
        let mut file = std::fs::File::open(&self.path).map_err(|e| io(&self.path, e))?;
        file.seek(SeekFrom::Start(f.offset)).map_err(|e| io(&self.path, e))?;
        let mut stored = vec![0u8; f.stored as usize];
        file.read_exact(&mut stored).map_err(|e| io(&self.path, e))?;
        let n = (self.dims.iter().product::<u64>() * (f.components * f.item) as u64) as usize;
        let mut out = match f.encoding {
            Encoding::Zip => miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&stored, n)
                .map_err(|e| corrupt(format!("{at}: field {:?}: zlib: {e:?}", f.name)))?,
            Encoding::ByteRle => {
                let mut out = Vec::with_capacity(n);
                let mut i = 0;
                while out.len() < n && i < stored.len() {
                    let c = stored[i];
                    i += 1;
                    if c & 0x80 != 0 {
                        let k = (c & 0x7F) as usize;
                        out.extend_from_slice(stored.get(i..i + k).ok_or_else(|| corrupt(format!("{at}: field {:?}: HxByteRLE data ends early", f.name)))?);
                        i += k;
                    } else {
                        let v = *stored.get(i).ok_or_else(|| corrupt(format!("{at}: field {:?}: HxByteRLE data ends early", f.name)))?;
                        i += 1;
                        out.extend(std::iter::repeat_n(v, c as usize));
                    }
                }
                out
            }
            Encoding::Ascii => {
                let text = String::from_utf8_lossy(&stored);
                let mut out = Vec::with_capacity(n);
                for w in text.split_whitespace() {
                    if out.len() >= n {
                        break;
                    }
                    let v: f64 = w.parse().map_err(|_| corrupt(format!("{at}: field {:?}: value {w:?}", f.name)))?;
                    match f.dtype {
                        "u1" => out.push(v as u8),
                        "i2" => out.extend_from_slice(&(v as i16).to_ne_bytes()),
                        "u2" => out.extend_from_slice(&(v as u16).to_ne_bytes()),
                        "i4" => out.extend_from_slice(&(v as i32).to_ne_bytes()),
                        "f4" => out.extend_from_slice(&(v as f32).to_ne_bytes()),
                        _ => out.extend_from_slice(&v.to_ne_bytes()),
                    }
                }
                out
            }
            Encoding::Raw => stored,
        };
        if out.len() != n {
            return Err(corrupt(format!("{at}: field {:?} decodes to {} bytes, its lattice holds {n}", f.name, out.len())));
        }
        if f.encoding != Encoding::Ascii {
            self.swap(f, &mut out);
        }
        Ok(f.decoded.get_or_init(|| out))
    }

    fn swap(&self, f: &Field, out: &mut [u8]) {
        if f.item > 1 && self.big_endian != cfg!(target_endian = "big") {
            crate::swap::swap_units(out, f.item);
        }
    }

    /// Planes `z0..z1` of field `k` into `out` (z, y, x[, components], native order).
    pub fn read(&self, k: usize, z0: u64, z1: u64, out: &mut [u8]) -> Result<()> {
        let f = self.fields.get(k).ok_or_else(|| corrupt(format!("AmiraMesh: no field {k}")))?;
        if z0 >= z1 || z1 > self.dims[2] {
            return Err(corrupt(format!("AmiraMesh: planes {z0}..{z1} of {}", self.dims[2])));
        }
        let plane = self.plane_bytes(f);
        let n = ((z1 - z0) * plane) as usize;
        if out.len() != n {
            return Err(corrupt(format!("AmiraMesh: an output of {} bytes for {n}", out.len())));
        }
        if f.encoding == Encoding::Raw {
            use std::io::{Read, Seek, SeekFrom};
            let mut file = std::fs::File::open(&self.path).map_err(|e| io(&self.path, e))?;
            file.seek(SeekFrom::Start(f.offset + z0 * plane)).map_err(|e| io(&self.path, e))?;
            file.read_exact(out).map_err(|e| io(&self.path, e))?;
            self.swap(f, out);
            return Ok(());
        }
        let d = self.decoded(f)?;
        out.copy_from_slice(&d[(z0 * plane) as usize..(z1 * plane) as usize]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_lines() {
        assert_eq!(field_line("Lattice { byte Data } @1(HxZip,1234)"),
                   Some(("byte".into(), 1, "Data".into(), 1, Some(("HxZip".into(), 1234)))));
        assert_eq!(field_line("Lattice { float[3] Vectors } @2"), Some(("float".into(), 3, "Vectors".into(), 2, None)));
        assert_eq!(field_line("Lattice { byte Data } @1"), Some(("byte".into(), 1, "Data".into(), 1, None)));
        assert_eq!(field_line("Vertices { float[3] Coordinates } @1"), None);
    }

    #[test]
    fn sections() {
        let raw = b"head\n# Data section follows\n@1\nABC\n@2\nDE";
        let a = section_start(raw, 1, 0).unwrap();
        assert_eq!(&raw[a..a + 3], b"ABC");
        let b = section_start(raw, 2, a).unwrap();
        assert_eq!(&raw[b..], b"DE");
    }
}
