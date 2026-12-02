//! ICS / IDS (Image Cytometry Standard) in Rust (Workplan RP6; the Python backend `ics`
//! is the reference and its docstring the rules):
//!
//! - The text header: its first two characters are the field and line separators (a
//!   header without them, starting with a keyword and a tab, is read with tab / newline),
//!   one keyword line each, up to `end`.
//! - The layout (`bits` first, then the dimensions fastest first), the representation
//!   (integer / real, sign, byte order, uncompressed / gzip), `cartesian` rows bottom-up.
//! - The pixels: ICS 1.0 in `<name>.ids` (or `.ids.gz`) beside the header; ICS 2.0 after
//!   the `end` line or where `source file` says. A gzip member's deflate stream is found
//!   here and read through `inflate::Inflated` (decoders keep their place, checkpoints let
//!   a jump resume near its target), with the uncompressed pixels' read pattern.
//! - Metadata: pixel sizes and the time step from `parameter scale` / `units`; channel
//!   wavelengths from Huygens' `LambdaEx` / `LambdaEm` when `s_states` trusts them.

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::model::Quantity;
use crate::text::{self, quoted, repr, Found};
use crate::mrc::{Dtype, Sections};
use crate::units;

pub const MAGIC: &[u8] = b"ics_version";
pub const MAX_HEADER_BYTES: u64 = 4 << 20;
pub const KEYWORDS: [&[u8]; 8] = [b"ics_version", b"filename", b"layout", b"representation", b"parameter", b"sensor",
                                  b"history", b"source"];
pub const TRUSTED_STATES: [&str; 2] = ["verified", "reported"];

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::new(ErrorKind::Io, format!("{}: {e}", path.display()))
}

/// Python's `str.isspace` for one character.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn strip(s: &str) -> &str {
    s.trim_matches(py_space)
}

fn list_repr(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|s| repr(s)).collect();
    format!("[{}]", parts.join(", "))
}

/// `_bare`: a header without its separator line (a keyword and a tab first).
pub fn bare(head: &[u8]) -> bool {
    KEYWORDS.iter().any(|k| head.len() > k.len() && head.starts_with(k) && head[k.len()] == b'\t')
}

/// The header's entries: (key, values) in file order; keys are (category, keyword) --
/// (sensor, keyword, name) for `s_params` / `s_states` lines, (category,) for
/// `ics_version` and `filename`.
#[derive(Debug, Clone, Default)]
pub struct Entries(pub Vec<(Vec<String>, Vec<String>)>);

impl Entries {
    pub fn get(&self, key: &[&str]) -> Option<&Vec<String>> {
        self.0.iter().find(|(k, _)| k.iter().map(String::as_str).eq(key.iter().copied())).map(|(_, v)| v)
    }

    /// `_one`: the first value, lower case, or `default`.
    fn one(&self, key: &[&str], default: &str) -> String {
        match self.get(key) {
            Some(v) if !v.is_empty() => v[0].to_lowercase(),
            _ => default.to_string(),
        }
    }
}

/// `read_header`: the entries and the byte after the `end` line.
pub fn read_header(path: &Path) -> Result<(Entries, Option<u64>)> {
    use std::io::Read;
    let at = quoted(path);
    let f = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let mut raw = Vec::new();
    f.take(MAX_HEADER_BYTES).read_to_end(&mut raw).map_err(|e| io(path, e))?;
    let (field, line, mut pos) = if bare(&raw) {
        (b'\t', b'\n', 0usize)
    } else if raw.len() >= 3 && raw[..raw.len().min(256)].windows(MAGIC.len()).any(|w| w == MAGIC) {
        (raw[0], raw[1], 2usize)
    } else {
        return Err(corrupt(format!("{at}: not an ICS header (no 'ics_version' line)")));
    };
    let field = (field as char).to_string();
    let mut entries = Entries::default();
    let mut end = None;
    while pos < raw.len() {
        let stop = raw[pos..].iter().position(|&b| b == line).map_or(raw.len(), |k| pos + k);
        let text: String = raw[pos..stop].iter().map(|&b| b as char).collect();
        let text = text.trim_matches('\r');
        pos = stop + 1;
        let mut tokens: Vec<String> = text.split(field.as_str()).map(|t| strip(t).to_string()).collect();
        while tokens.last().is_some_and(|t| t.is_empty()) {
            tokens.pop();
        }
        if tokens.is_empty() || tokens[0].is_empty() {
            continue;
        }
        let category = tokens[0].to_lowercase();
        if category == "end" {
            end = Some(pos as u64);
            break;
        }
        if category == "history" {
            continue;                  // not read here (processing history: later)
        }
        let (key, values) = if category == "sensor" && tokens.len() > 2 && ["s_params", "s_states"].contains(&tokens[1].to_lowercase().as_str()) {
            (vec![category, tokens[1].to_lowercase(), tokens[2].clone()], tokens[3..].to_vec())
        } else if tokens.len() > 1 && (category == "ics_version" || category == "filename") {
            (vec![category], tokens[1..].to_vec())
        } else if tokens.len() > 1 {
            (vec![category, tokens[1].to_lowercase()], tokens[2..].to_vec())
        } else {
            continue;
        };
        match entries.0.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => {
                if slot.1 != values {
                    return Err(corrupt(format!("{at}: {} given twice, differently ({} and {})",
                                               repr(&key.join(" ")), list_repr(&slot.1), list_repr(&values))));
                }
            }
            None => entries.0.push((key, values)),
        }
    }
    Ok((entries, end))
}

/// What the header says about the pixels.
#[derive(Debug, Clone)]
pub struct Layout {
    pub bits: u64,
    /// numpy's type string, e.g. "<u2", "|u1"
    pub dtype: String,
    pub item: u64,
    pub compression: String,
    pub coordinates: String,
    /// (axis letter, size, index in the order), fastest first
    pub dims: Vec<(char, u64, usize)>,
    pub axes: String,
    pub shape: Vec<u64>,
    pub nbytes: u64,
}

fn axis_of(name: &str) -> Option<char> {
    match name {
        "x" => Some('x'),
        "y" => Some('y'),
        "z" => Some('z'),
        "t" => Some('t'),
        "c" | "ch" | "channel" | "channels" => Some('c'),
        _ => None,
    }
}

pub fn layout(entries: &Entries, path: &Path) -> Result<Layout> {
    let at = quoted(path);
    let order: Vec<String> = entries.get(&["layout", "order"]).map(|v| v.iter().map(|s| s.to_lowercase()).collect()).unwrap_or_default();
    let mut sizes: Vec<i64> = Vec::new();
    for v in entries.get(&["layout", "sizes"]).cloned().unwrap_or_default() {
        sizes.push(v.parse().map_err(|_| corrupt(format!("{at}: layout sizes are not whole numbers")))?);
    }
    if order.is_empty() || order[0] != "bits" || order.len() != sizes.len() || sizes.iter().copied().min().unwrap_or(0) < 1 {
        let s: Vec<String> = sizes.iter().map(|n| n.to_string()).collect();
        return Err(corrupt(format!("{at}: layout order {} / sizes [{}] do not describe the pixels ('bits' first, one size each)",
                                   list_repr(&order), s.join(", "))));
    }
    let bits = sizes[0] as u64;
    let kind = entries.one(&["representation", "format"], "integer");
    let sign = entries.one(&["representation", "sign"], if kind == "real" { "signed" } else { "unsigned" });
    if kind == "complex" {
        return Err(unsupported(format!("{at}: complex ICS pixels are not supported yet")));
    }
    let code = match (kind.as_str(), sign.as_str()) {
        ("integer", "unsigned") => Some('u'),
        ("integer", "signed") => Some('i'),
        ("real", "signed") | ("real", "unsigned") => Some('f'),
        _ => None,
    };
    let fits = |c: char| if c == 'f' { [32, 64].contains(&bits) } else { [8, 16, 32, 64].contains(&bits) };
    let Some(code) = code.filter(|c| fits(*c)) else {
        return Err(unsupported(format!("{at}: {sign} {kind} pixels of {bits} bits are not supported")));
    };
    let item = bits / 8;
    let order_bytes: Vec<u64> = entries.get(&["representation", "byte_order"]).map(|v| {
        v.iter().filter(|s| { let t = strip(s); !t.is_empty() && t.chars().all(|c| c.is_ascii_digit()) })
            .filter_map(|s| strip(s).parse().ok()).collect()
    }).unwrap_or_default();
    let endian = if item == 1 {
        '|'
    } else if order_bytes == (1..=item).collect::<Vec<_>>() {
        '<'
    } else if order_bytes == (1..=item).rev().collect::<Vec<_>>() {
        '>'
    } else {
        let shown = if order_bytes.is_empty() {
            "missing".to_string()
        } else {
            format!("[{}]", order_bytes.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", "))
        };
        return Err(corrupt(format!("{at}: byte order {shown} does not fit {item}-byte pixels")));
    };
    let compression = entries.one(&["representation", "compression"], "uncompressed");
    if compression != "uncompressed" && compression != "gzip" {
        return Err(unsupported(format!("{at}: ICS compression {} is not supported (uncompressed and gzip are)", repr(&compression))));
    }
    let coordinates = entries.one(&["layout", "coordinates"], "video");
    let mut dims: Vec<(char, u64, usize)> = Vec::new();
    for (k, (name, n)) in order.iter().zip(&sizes).enumerate().skip(1) {
        let Some(axis) = axis_of(name) else {
            if *n == 1 {
                continue;
            }
            return Err(unsupported(format!("{at}: dimension {} of size {n} is not supported (x, y, z, t and channels are)", repr(name))));
        };
        if dims.iter().any(|(a, _, _)| *a == axis) {
            return Err(corrupt(format!("{at}: two dimensions are {} ({})", repr(&axis.to_string()), list_repr(&order))));
        }
        dims.push((axis, *n as u64, k));
    }
    let first: Vec<char> = dims.iter().take(2).map(|d| d.0).collect();
    if first != ['x', 'y'] {
        return Err(unsupported(format!("{at}: dimensions {}: x and y must vary fastest", list_repr(&order[1..]))));
    }
    let axes: String = dims.iter().rev().map(|d| d.0).collect();
    let shape: Vec<u64> = dims.iter().rev().map(|d| d.1).collect();
    let nbytes = shape.iter().product::<u64>() * item;
    Ok(Layout { bits, dtype: format!("{endian}{code}{item}"), item, compression, coordinates, dims, axes, shape, nbytes })
}

/// An ICS image: the layout, where the pixels are, the gzip deflate stream, metadata.
#[derive(Debug, Clone)]
pub struct Ics {
    pub layout: Layout,
    pub data: PathBuf,
    pub offset: u64,
    /// gzip: the deflate stream (offset, length) inside the member
    pub deflate: Option<(u64, u64)>,
    /// gzip: the stream, read at any decoded offset
    pub stream: Option<std::sync::Arc<crate::inflate::Inflated>>,
    /// pixel sizes (x, y, z, t as the dimensions run)
    pub sizes: Vec<(char, Quantity)>,
    /// per channel: (excitation, emission)
    pub channels: Vec<(Option<Quantity>, Option<Quantity>)>,
}

/// `_pixel_source`: (file, byte offset) of the pixels.
fn pixel_source(path: &Path, entries: &Entries, end: Option<u64>) -> Result<(PathBuf, u64)> {
    let at = quoted(path);
    let version = entries.one(&["ics_version"], "1.0");
    let folder = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let stem = text::stem(&name).to_string();
    if version.starts_with('2') {
        if let Some(source) = entries.get(&["source", "file"]).filter(|s| !s.is_empty()) {
            let data = text::resolve(&folder, &source[0], &path.to_string_lossy()).map_err(corrupt)?;
            let offset = source.get(1).filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()))
                .and_then(|s| s.parse().ok()).unwrap_or(0);
            return Ok((data, offset));
        }
        let end = end.ok_or_else(|| corrupt(format!("{at}: an ICS 2.0 header without its 'end' line")))?;
        return Ok((path.to_path_buf(), end));
    }
    for suffix in [".ids", ".ids.gz"] {
        if let Found::File(p) = text::find(&folder, &format!("{stem}{suffix}")) {
            return Ok((p, 0));
        }
    }
    if matches!(text::find(&folder, &format!("{stem}.ids.Z")), Found::File(_)) {
        return Err(unsupported(format!("{at}: its pixels are in {}, Unix compress, which micro-reader does not read yet",
                                       repr(&format!("{stem}.ids.Z")))));
    }
    Err(corrupt(format!("{at}: its pixel file {} is missing", repr(&format!("{stem}.ids")))))
}

/// `_deflate_span`: (offset, length) of the deflate stream of the gzip member at
/// `offset`; its trailer's size must be the pixels'.
fn deflate_span(data: &Path, offset: u64, nbytes: u64) -> Result<(u64, u64)> {
    use std::io::{Read, Seek, SeekFrom};
    let at = quoted(data);
    let size = std::fs::metadata(data).map_err(|e| io(data, e))?.len();
    let mut f = std::fs::File::open(data).map_err(|e| io(data, e))?;
    f.seek(SeekFrom::Start(offset)).map_err(|e| io(data, e))?;
    let mut head = Vec::new();
    (&mut f).take(size.saturating_sub(offset).min(64 << 10)).read_to_end(&mut head).map_err(|e| io(data, e))?;
    let mut tail = [0u8; 4];
    if size >= 4 {
        f.seek(SeekFrom::Start(size - 4)).map_err(|e| io(data, e))?;
        f.read_exact(&mut tail).map_err(|e| io(data, e))?;
    }
    let isize = u32::from_le_bytes(tail) as u64;
    if head.len() < 18 || head[..2] != [0x1f, 0x8b] || head[2] != 8 {
        return Err(corrupt(format!("{at}: the pixels are not a gzip (deflate) stream")));
    }
    let damaged = || corrupt(format!("{at}: a damaged gzip header"));
    let flags = head[3];
    let mut k = 10usize;
    if flags & 4 != 0 {
        let b = head.get(k..(k + 2).min(head.len())).unwrap_or(&[]);
        let n = b.iter().rev().fold(0usize, |acc, &x| (acc << 8) | x as usize);
        k += 2 + n;
    }
    for bit in [8u8, 16] {
        if flags & bit != 0 {
            let zero = head.get(k..).and_then(|rest| rest.iter().position(|&b| b == 0)).ok_or_else(damaged)?;
            k += zero + 1;
        }
    }
    if flags & 2 != 0 {
        k += 2;
    }
    if isize != nbytes % (1u64 << 32) {
        return Err(unsupported(format!("{at}: the gzip stream decodes to {isize} bytes (mod 2**32), the pixels are {nbytes}: several gzip members or a cut stream are not read")));
    }
    let start = offset + k as u64;
    Ok((start, (size as i64 - 8 - start as i64).max(0) as u64))
}

pub fn open(path: &Path) -> Result<Ics> {
    let (entries, end) = read_header(path)?;
    let layout = layout(&entries, path)?;
    let (data, offset) = pixel_source(path, &entries, end)?;
    if layout.compression == "uncompressed" {
        let size = std::fs::metadata(&data).map_err(|e| io(&data, e))?.len() as i64;
        let have = size - offset as i64;
        if have < layout.nbytes as i64 {
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            return Err(corrupt(format!("{} is truncated: the header {} describes {} bytes of pixels, the file holds {have}",
                                       quoted(&data), repr(&name), layout.nbytes)));
        }
    }
    let deflate = if layout.compression == "gzip" { Some(deflate_span(&data, offset, layout.nbytes)?) } else { None };
    // metadata
    let scale = entries.get(&["parameter", "scale"]).cloned().unwrap_or_default();
    let unit_list = entries.get(&["parameter", "units"]).cloned().unwrap_or_default();
    let size_of = |a: char| layout.axes.find(a).map(|k| layout.shape[k]);
    let mut sizes = Vec::new();
    for (axis, _, k) in &layout.dims {
        if !"xyzt".contains(*axis) || *k >= scale.len() || *k >= unit_list.len() {
            continue;
        }
        let unit = strip(&unit_list[*k]);
        let q = units::quantity(Some(&scale[*k]), (!unit.is_empty()).then_some(unit), true, None);
        if let Some(q) = q {
            if *axis != 't' || size_of('t').unwrap_or(1) > 1 {
                sizes.push((*axis, q));
            }
        }
    }
    let n_c = size_of('c').unwrap_or(1) as usize;
    let mut channels = Vec::new();
    for c in 0..n_c {
        let mut values = [None, None];
        for (slot, key) in ["LambdaEx", "LambdaEm"].iter().enumerate() {
            let params = entries.get(&["sensor", "s_params", key]).cloned().unwrap_or_default();
            let states: Vec<String> = entries.get(&["sensor", "s_states", key]).map(|v| v.iter().map(|s| s.to_lowercase()).collect()).unwrap_or_default();
            if params.len() == n_c && states.len() == n_c && TRUSTED_STATES.contains(&states[c].as_str()) {
                values[slot] = units::quantity(Some(&params[c]), Some("nanometer"), true, None);
            }
        }
        channels.push((values[0], values[1]));
    }
    let stream = deflate.map(|(at, n)| std::sync::Arc::new(crate::inflate::Inflated::new(&data, at, n, layout.nbytes)));
    Ok(Ics { layout, data, offset, deflate, stream, sizes, channels })
}

impl Ics {
    /// The planes as raw sections (uncompressed pixels only): every plane of the lead
    /// axes in file order, rows bottom-up for `cartesian` coordinates.
    fn sections(&self) -> Option<Sections> {
        if self.layout.compression != "uncompressed" && self.stream.is_none() {
            return None;
        }
        let n = self.layout.shape.len();
        let (ny, nx) = (self.layout.shape[n - 2], self.layout.shape[n - 1]);
        let planes: u64 = self.layout.shape[..n - 2].iter().product();
        let item = self.layout.item as usize;
        let little = !self.layout.dtype.starts_with('>');
        Some(Sections {
            // gzip: offsets into the decoded stream
            path: self.data.clone(), offset: if self.stream.is_some() { 0 } else { self.offset }, shape: [planes, ny, nx],
            dtype: Dtype { code: "", item, swap: item },
            swap: item > 1 && little != cfg!(target_endian = "little"),
            flip: if self.layout.coordinates == "cartesian" { 1 } else { 3 },
        })
    }

    /// The pixels of `block` ((start, stop) per axis, in the image's axes) into `out`
    /// (C-ordered, native byte order), as the Python reader reads them: runs of planes
    /// along the last lead axis, a span per plane when the columns skipped are fewer than
    /// `separate_bytes`, else one read per row. Returns the values read. Gzip pixels are
    /// read from the inflated stream (`_IcsImage._fill`'s message where it ends early).
    pub fn read(&self, block: &[(u64, u64)], out: &mut [u8], separate_bytes: u64) -> Result<u64> {
        let s = self.sections().ok_or_else(|| unsupported("ICS: no pixel reader"))?;
        let n = self.layout.shape.len();
        if block.len() != n {
            return Err(corrupt(format!("ICS: a block of {} axes for an image of {n}", block.len())));
        }
        let lead = &self.layout.shape[..n - 2];
        let (ys, xs) = (block[n - 2], block[n - 1]);
        let plane_bytes = ((ys.1 - ys.0) * (xs.1 - xs.0)) as usize * self.layout.item as usize;
        // the lead indices but the last, in C order; the last lead axis is a run of planes
        let (outer, last) = if lead.is_empty() { (&block[..0], (0, 1)) } else { (&block[..lead.len() - 1], block[lead.len() - 1]) };
        let mut strides = vec![1u64; lead.len()];
        for k in (0..lead.len().saturating_sub(1)).rev() {
            strides[k] = strides[k + 1] * lead[k + 1];
        }
        let count: usize = outer.iter().map(|(a, b)| (b - a) as usize).product();
        let run = (last.1 - last.0) as usize;
        let mut read = 0u64;
        let mut index = vec![0u64; outer.len()];
        for k in 0..count {
            // the k-th outer index
            let mut rest = k;
            for j in (0..outer.len()).rev() {
                let size = (outer[j].1 - outer[j].0) as usize;
                index[j] = outer[j].0 + (rest % size) as u64;
                rest /= size;
            }
            let first: u64 = index.iter().zip(&strides).map(|(i, st)| i * st).sum();
            let dst = &mut out[k * run * plane_bytes..(k + 1) * run * plane_bytes];
            let region = [(first + last.0, first + last.1), ys, xs];
            read += match &self.stream {
                None => s.read_with(region, dst, u64::MAX, separate_bytes)?,
                Some(st) => s.read_via(region, dst, u64::MAX, separate_bytes, &|buf: &mut [u8], at: u64| {
                    let got = st.read_at(buf, at).map_err(|e| match e.kind() {
                        std::io::ErrorKind::InvalidData => corrupt(format!("{}: corrupt deflate data: deflate: {e}", quoted(&self.data))),
                        _ => io(&self.data, e),
                    })?;
                    if got < buf.len() {
                        return Err(corrupt(format!("{}: the pixels end early, at byte {} (truncated file?)", quoted(&self.data), at + got as u64)));
                    }
                    Ok(got)
                })?,
            };
        }
        Ok(read)
    }
}

// -- the owner rule (docs/COMPOSITE.md) --------------------------------------------

pub const PIXEL_SUFFIXES: [&str; 3] = [".ids", ".ids.gz", ".ids.z"];
pub const SIDE_SUFFIXES: [&str; 3] = [".parameters.txt", ".log.txt", ".hgsb"];

/// `sniff`: the magic in the first 256 bytes, or an `.ics` header without its separator line.
pub fn sniff(head: &[u8], path: &Path) -> bool {
    head[..head.len().min(256)].windows(MAGIC.len()).any(|w| w == MAGIC)
        || (path.to_string_lossy().to_lowercase().ends_with(".ics") && bare(head))
}

pub(crate) fn stem_of(name: &str, suffixes: &[&str]) -> Option<String> {
    let lower = name.to_lowercase();
    suffixes.iter().find(|s| lower.ends_with(*s)).map(|s| crate::parts::cut(name, s.chars().count()))
}

/// `owner`: `<name>.ids` (ICS 1.0 pixels) and Huygens Remote Manager's
/// `<name>.parameters.txt` / `.log.txt` / `.hgsb` are parts of `<name>.ics`; a pixel file
/// whose header is missing cannot be read.
pub fn owner(path: &Path) -> crate::parts::Owned {
    use crate::parts::{basename, dirname, find, join, read_head, Part};
    let mut w = Vec::new();
    let (name, folder) = (basename(path), dirname(path));
    let pixels = stem_of(&name, &PIXEL_SUFFIXES);
    let Some(stem) = pixels.clone().or_else(|| stem_of(&name, &SIDE_SUFFIXES)) else { return (None, w) };
    let header = format!("{stem}.ics");
    if let Some(main) = find(&folder, &header, &mut w) {
        if read_head(&main).is_some_and(|h| sniff(&h, &main)) {
            return (Some(Part::of(main)), w);
        }
    }
    if pixels.is_some() {
        return (Some(Part::missing(join(&folder, &header), String::new())), w);
    }
    (None, w)
}
