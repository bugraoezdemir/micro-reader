//! TIFF series kinds beyond uniform, generic and ImageJ (Workplan MR25, stage 2b):
//! tifffile's `shaped` (its own JSON description) and `ndtiff` (Micro-Manager's
//! NDTiff v2/v3 with the NDTiff.index file), and the Micro-Manager file header that
//! tells NDTiff and Micro-Manager stacks apart.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

use super::page::{page, Page};
use super::series::{description1, has, pyramidize, squeeze, Series};
use super::structure::{self, Ifd, Reader, TiffStructure};

// ---------------------------------------------------------------- Micro-Manager

/// What tifffile's `read_micromanager_metadata` finds in the file header (the
/// keys the series kinds need): the major version, whether the Summary JSON and
/// the IndexMap are there.
#[derive(Debug, Default, Clone)]
pub struct MmHeader {
    pub major: Option<u64>,
    /// NDTiff: the header's MinorVersion, when it has one
    pub minor: Option<u64>,
    /// the Summary JSON, read as Python's json reads it
    pub summary: Option<super::meta::MV>,
    pub index_map: bool,
    /// the IndexMap: (channel, slice, frame, position, IFD offset) per page
    pub index: Vec<[u64; 5]>,
    pub display: Option<super::meta::MV>,
    pub comments: Option<super::meta::MV>,
}

impl MmHeader {
    /// tifffile's `is_mmstack`: Summary, IndexMap and major version 0.
    pub fn is_mmstack(&self) -> bool {
        self.summary.is_some() && self.index_map && self.major.unwrap_or(1) == 0
    }

    /// tifffile's `is_ndtiff` without the index file: major version 2 or later.
    pub fn is_ndtiff(&self) -> bool {
        self.major.unwrap_or(0) >= 2
    }
}

/// `json.loads(bytes2str(data))` of the `n` bytes at `offset`.
fn json_at(r: &Reader, offset: u64, n: u64) -> Option<super::meta::MV> {
    let b = r.read_at(offset, n as usize).ok()?;
    if b.len() as u64 != n {
        return None;
    }
    super::pyjson::loads(&super::meta::bytes2str(&b)).ok()
}

/// A block behind `offset` whose header is `magic` (at `offset`, else 4 GB later:
/// the offset may be wrapped), its JSON.
fn json_block(r: &Reader, offset: u64, magic: u64, u32s: &dyn Fn(&[u8], usize) -> u64) -> Option<super::meta::MV> {
    for at in [offset, offset + (1u64 << 32)] {
        let h = r.read_at(at, 8).ok()?;
        if h.len() < 8 {
            return None;
        }
        if u32s(&h, 0) == magic {
            return json_at(r, at + 8, u32s(&h, 1));
        }
    }
    None
}

/// The Micro-Manager header of a file whose first page has the MicroManagerMetadata tag.
pub fn mm_header(r: &Reader) -> MmHeader {
    mm_header_with(r, false)
}

/// `mm_header`; `index_only`: the IndexMap without the Summary, display settings and
/// comments (the other files of a multi-file stack: only their pages are needed).
pub fn mm_header_with(r: &Reader, index_only: bool) -> MmHeader {
    let little = r.header.little;
    let u32s = |b: &[u8], i: usize| -> u64 {
        let w = [b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]];
        (if little { u32::from_le_bytes(w) } else { u32::from_be_bytes(w) }) as u64
    };
    let mut out = MmHeader::default();
    let Ok(b) = r.read_at(8, 8) else { return out };
    if b.len() < 8 {
        return out;
    }
    let (index_header, index_offset) = (u32s(&b, 0), u32s(&b, 1));
    if index_header == 483729 {
        // NDTiff v2 and later
        out.major = Some(index_offset);
        if let Ok(h) = r.read_at(16, 12) {
            if h.len() >= 8 {
                let (sh, sl) = (u32s(&h, 0), u32s(&h, 1));
                if sh == 2355492 {
                    out.summary = json_at(r, 24, sl);
                } else {
                    out.minor = Some(sh);
                    if sl == 2355492 && h.len() >= 12 {
                        out.summary = json_at(r, 28, u32s(&h, 2));
                    }
                }
            }
        }
        return out;
    }
    let Ok(h) = r.read_at(16, 24) else { return out };
    if h.len() < 24 {
        return out;
    }
    let (display_header, display_offset) = (u32s(&h, 0), u32s(&h, 1));
    let (comments_header, comments_offset) = (u32s(&h, 2), u32s(&h, 3));
    let (summary_header, summary_length) = (u32s(&h, 4), u32s(&h, 5));
    if summary_header == 2355492 && !index_only {
        out.summary = json_at(r, 40, summary_length);
    }
    if index_header == 54773648 {
        if let Ok(m) = r.read_at(index_offset, 8) {
            if m.len() == 8 && u32s(&m, 0) == 3453623 {
                let count = u32s(&m, 1);
                let need = count * 20;
                if let Ok(d) = r.read_at(index_offset + 8, need as usize) {
                    if d.len() as u64 == need {
                        out.index_map = true;
                        out.index = d.as_chunks::<20>().0.iter().map(|e| {
                            let mut v = [0u64; 5];
                            for (k, x) in v.iter_mut().enumerate() {
                                *x = u32s(&e[4 * k..4 * k + 4], 0);
                            }
                            v
                        }).collect();
                    }
                }
            }
        }
    }
    if display_header == 483765892 && !index_only {
        out.display = json_block(r, display_offset, 347834724, &u32s);
    }
    if comments_header == 99384722 && !index_only {
        out.comments = json_block(r, comments_offset, 84720485, &u32s);
    }
    out.major = Some(if comments_header == 483729 { comments_offset } else { 0 });
    out
}

/// `TiffFile.micromanager_metadata` (the first page has the MicroManagerMetadata
/// tag): the header's settings in tifffile's key order; the IndexMap as an array.
pub fn micromanager_metadata(r: &Reader) -> super::meta::MV {
    micromanager_metadata_of(r, mm_header(r))
}

/// `micromanager_metadata` from a header already read.
pub fn micromanager_metadata_of(r: &Reader, h: MmHeader) -> super::meta::MV {
    use super::meta::{set, MV};
    let mut d: Vec<(String, MV)> = Vec::new();
    let ndtiff_header = r.read_at(8, 4).ok().filter(|b| b.len() == 4).is_some_and(|b| {
        let w = [b[0], b[1], b[2], b[3]];
        (if r.header.little { u32::from_le_bytes(w) } else { u32::from_be_bytes(w) }) == 483729
    });
    if ndtiff_header {
        if let Some(m) = h.major {
            set(&mut d, "MajorVersion", MV::Int(m as i64));
        }
        if let Some(m) = h.minor {
            set(&mut d, "MinorVersion", MV::Int(m as i64));
        }
        if let Some(s) = h.summary {
            set(&mut d, "Summary", s);
        }
        return MV::Dict(d);
    }
    if let Some(s) = h.summary {
        set(&mut d, "Summary", s);
    }
    if h.index_map {
        set(&mut d, "IndexMap", MV::Array(vec![h.index.len(), 5], 'u',
                                         h.index.iter().flatten().map(|&x| MV::Int(x as i64)).collect()));
    }
    if let Some(v) = h.display {
        set(&mut d, "DisplaySettings", v);
    }
    if let Some(m) = h.major {
        set(&mut d, "MajorVersion", MV::Int(m as i64));
    }
    if let Some(v) = h.comments {
        set(&mut d, "Comments", v);
    }
    MV::Dict(d)
}

// ---------------------------------------------------------------- NDTiff

/// tifffile's TIFF.AXES_CODES: a dimension name's axis letter.
fn axis_code(name: &str) -> char {
    match name.to_lowercase().as_str() {
        "width" => 'X',
        "height" => 'Y',
        "depth" | "z" => 'Z',
        "sample" => 'S',
        "sequence" => 'I',
        "time" => 'T',
        "channel" => 'C',
        "angle" => 'A',
        "phase" => 'P',
        "tile" | "position" => 'R',
        "lifetime" => 'H',
        "lambda" => 'E',
        "exposure" => 'L',
        "event" => 'V',
        "mosaic" => 'M',
        "column" => 'J',
        "row" => 'K',
        _ => 'Q',
    }
}

/// One NDTiff.index entry (tifffile's `read_ndtiff_index`).
struct IndexEntry {
    axes: serde_json::Map<String, Value>,
    filename: String,
    dataoffset: u64,
    width: i64,
    height: i64,
    pixeltype: i64,
    compression: i64,
    /// the frame's own metadata (JSON): offset, length and compression
    meta_at: u64,
    meta_bytes: i64,
    meta_compression: i64,
}

fn read_ndtiff_index(path: &Path) -> Vec<IndexEntry> {
    let Ok(b) = std::fs::read(path) else { return Vec::new() };
    let u32le = |i: usize| -> Option<u32> { b.get(i..i + 4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])) };
    let i32le = |i: usize| -> Option<i64> { u32le(i).map(|v| v as i32 as i64) };
    let mut out = Vec::new();
    let mut at = 0usize;
    while let Some(k) = u32le(at) {
        let k = k as usize;
        let Some(raw) = b.get(at + 4..at + 4 + k) else { break };
        let Ok(Value::Object(axes)) = serde_json::from_slice::<Value>(raw) else { break };
        at += 4 + k;
        let Some(n) = u32le(at) else { break };
        let n = n as usize;
        let Some(name) = b.get(at + 4..at + 4 + n) else { break };
        let filename = String::from_utf8_lossy(name).into_owned();
        at += 4 + n;
        if b.len() < at + 32 {
            break;
        }
        out.push(IndexEntry {
            axes,
            filename,
            dataoffset: u32le(at).unwrap_or(0) as u64,
            width: i32le(at + 4).unwrap_or(0),
            height: i32le(at + 8).unwrap_or(0),
            pixeltype: i32le(at + 12).unwrap_or(0),
            compression: i32le(at + 16).unwrap_or(0),
            meta_at: u32le(at + 20).unwrap_or(0) as u64,
            meta_bytes: i32le(at + 24).unwrap_or(0),
            meta_compression: i32le(at + 28).unwrap_or(0),
        });
        at += 32;
    }
    out
}

/// The NDTiff dataset in `dir` as micro-reader's metadata reads it
/// (`_tiff_metadata._ndtiff_record`): the string values of the index's `channel`
/// axis in order of first appearance, and the first frame's own `PixelSizeUm`
/// (its uncompressed JSON metadata), when positive.
pub fn ndtiff_record(dir: &Path) -> (Vec<String>, Option<f64>) {
    let entries = read_ndtiff_index(&dir.join("NDTiff.index"));
    let mut names: Vec<String> = Vec::new();
    let mut first: Option<(String, u64, usize)> = None;
    for e in &entries {
        if let Some(Value::String(v)) = e.axes.get("channel") {
            if !names.contains(v) {
                names.push(v.clone());
            }
        }
        if first.is_none() && e.meta_bytes > 0 && e.meta_compression == 0 {
            first = Some((e.filename.clone(), e.meta_at, e.meta_bytes as usize));
        }
    }
    let size = first.and_then(|(name, at, n)| {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(dir.join(name)).ok()?;
        f.seek(SeekFrom::Start(at)).ok()?;
        let mut buf = vec![0u8; n];
        let got = f.read(&mut buf).ok()?;
        buf.truncate(got);
        while buf.last() == Some(&0) {
            buf.pop();
        }
        let text = std::str::from_utf8(&buf).ok()?;
        let frame: Value = serde_json::from_str(text).ok()?;
        match frame.get("PixelSizeUm") {
            Some(Value::Number(n)) => n.as_f64().filter(|v| *v > 0.0),
            Some(Value::Bool(true)) => Some(1.0),
            _ => None,
        }
    });
    (names, size)
}

/// A page of an NDTiff series: the first page of a file (a real IFD) or a frame
/// the index places (no IFD of its own; tifffile's virtual TiffFrame, offset 0).
#[derive(Clone)]
struct Frame {
    offset: u64,
    file: String,
    data: u64,
}

/// `series_ndtiff`: the frames the NDTiff.index lists, in the order of their
/// indices, the axis varying least first. Err: tifffile raises (the index does
/// not match the TIFF).
pub fn ndtiff(path: &Path, pages: &[Page]) -> Result<Option<Vec<Series>>, String> {
    let dir = path.parent().unwrap_or(Path::new("."));
    let index = dir.join("NDTiff.index");
    if !index.exists() {
        return Ok(None);
    }
    let own = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut keyframes: Vec<(String, Page)> = Vec::new();
    let mut categories: Vec<(String, Vec<String>)> = Vec::new();
    let mut dims: Vec<String> = Vec::new();
    let mut first = true;
    let mut indices: Vec<(Vec<i64>, Frame)> = Vec::new();
    let mut at: HashMap<Vec<i64>, usize> = HashMap::new();
    for e in read_ndtiff_index(&index) {
        let mut axes = e.axes;
        let name = &e.filename;
        if *name != own && (matches!(name.as_str(), "" | "." | "..") || name.chars().any(|c| "/\\:\0".contains(c))) {
            continue;
        }
        let frame = if let Some((_, key)) = keyframes.iter().find(|(f, _)| f == name) {
            let h = key.shape.first().copied().unwrap_or(0) as i64;
            let w = key.shape.get(1).copied().unwrap_or(0) as i64;
            if (h, w) != (e.height, e.width) {
                return Err("NDTiff.index does not match TIFF shape".into());
            }
            if e.compression != 0 || key.compression != 1 {
                return Err("NDTiff.index compression not supported".into());
            }
            let dtype = match e.pixeltype {
                0 | 2 => "uint8",
                1 | 3..=6 => "uint16",
                _ => return Err(format!("NDTiff.index unknown pixel type {}", e.pixeltype)),
            };
            if key.dtype != Some(dtype) {
                return Err("NDTiff.index pixeltype does not match TIFF dtype".into());
            }
            Frame { offset: 0, file: name.clone(), data: e.dataoffset }
        } else {
            let key = if *name == own {
                pages.first().cloned().ok_or("no pages")?
            } else {
                first_page(&dir.join(name)).map_err(|x| x.to_string())?
            };
            let f = Frame { offset: key.offset, file: name.clone(), data: key.dataoffsets.first().copied().unwrap_or(0) };
            keyframes.push((name.clone(), key));
            f
        };
        // string indices become integers, in the order they first appear
        if first {
            for (axis, v) in axes.iter_mut() {
                if let Value::String(s) = v {
                    categories.push((axis.clone(), vec![s.clone()]));
                    *v = Value::from(0);
                }
            }
            first = false;
            dims = axes.keys().cloned().collect();
        } else {
            for (axis, values) in categories.iter_mut() {
                let Some(Value::String(s)) = axes.get(axis.as_str()).cloned() else {
                    return Err(format!("NDTiff.index axis {axis} is not a label"));
                };
                let k = match values.iter().position(|x| *x == s) {
                    Some(k) => k,
                    None => {
                        values.push(s);
                        values.len() - 1
                    }
                };
                axes.insert(axis.clone(), Value::from(k as i64));
            }
        }
        let keys: Vec<&String> = axes.keys().collect();
        if keys.len() != dims.len() || keys.iter().zip(&dims).any(|(a, b)| *a != b) {
            let same = keys.len() == dims.len() && dims.iter().all(|d| axes.contains_key(d.as_str()));
            if !same {
                continue;
            }
        }
        let mut idx = Vec::with_capacity(dims.len());
        for d in &dims {
            let v = &axes[d.as_str()];
            idx.push(v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)).ok_or("NDTiff.index index is not a number")?);
        }
        match at.get(&idx) {
            Some(&k) => indices[k].1 = frame,
            None => {
                at.insert(idx.clone(), indices.len());
                indices.push((idx, frame));
            }
        }
    }
    let Some((_, key)) = keyframes.first() else { return Ok(None) };
    let nd = dims.len();
    let min: Vec<i64> = (0..nd).map(|d| indices.iter().map(|(i, _)| i[d]).min().unwrap_or(0)).collect();
    let max: Vec<i64> = (0..nd).map(|d| indices.iter().map(|(i, _)| i[d]).max().unwrap_or(0)).collect();
    let shape: Vec<i64> = (0..nd).map(|d| max[d] - min[d] + 1).collect();
    // order_axes: the axis varying least first (a stable argsort of the summed steps)
    let diff: Vec<i64> = (0..nd).map(|d| indices.windows(2).map(|w| (w[1].0[d] - w[0].0[d]).abs()).sum()).collect();
    let mut order: Vec<usize> = (0..nd).collect();
    order.sort_by_key(|&d| diff[d]);
    let shape: Vec<u64> = order.iter().map(|&d| shape[d] as u64).collect();
    let dims: Vec<&String> = order.iter().map(|&d| &dims[d]).collect();
    let placed: HashMap<Vec<i64>, &Frame> = indices.iter()
        .map(|(i, f)| (order.iter().map(|&d| i[d] - min[d]).collect(), f)).collect();
    let mut frames: Vec<Option<Frame>> = Vec::new();
    let total: u64 = shape.iter().product();
    let mut idx = vec![0i64; nd];
    for _ in 0..total {
        frames.push(placed.get(&idx).map(|f| (*f).clone()));
        for d in (0..nd).rev() {
            idx[d] += 1;
            if (idx[d] as u64) < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    let mut full = shape.clone();
    full.extend(key.shape.iter().copied());
    let mut axes: String = dims.iter().map(|d| axis_code(d)).collect();
    axes.push_str(key.axes);
    let (full, axes) = squeeze(&full, &axes);
    Ok(Some(vec![Series {
        first_only: false, truncated: false, name: String::new(), kind: "ndtiff", shape: full, axes, dtype: key.dtype,
        pages: frames.iter().map(|f| f.as_ref().map(|f| f.offset)).collect(),
        frames: frames.into_iter().map(|f| f.map(|f| (f.file, f.data))).collect(),
        levels: Vec::new(), subifd: false, reduced: key.subfiletype & 1 == 1,
    }]))
}

fn first_page(path: &Path) -> crate::error::Result<Page> {
    let s = structure::open(path)?;
    let f = std::fs::File::open(path)?;
    let len = f.metadata()?.len();
    let r = Reader::new(&f, len, s.header);
    let ifd = s.ifds.first()
        .ok_or_else(|| crate::error::Error::new(crate::error::ErrorKind::Malformed, "TIFF file without pages"))?;
    Ok(page(&r, ifd, 0, has(ifd, 34412), false, false))
}

// ---------------------------------------------------------------- shaped

/// tifffile's `check_shape`: the page tiles the series' shape exactly.
fn check_shape(page: &[u64], series: &[u64]) -> bool {
    let (ps, ss): (u64, u64) = (page.iter().product(), series.iter().product());
    if ps == 0 && ss == 0 {
        return true;
    }
    if ps == 0 || ss == 0 || ss % ps != 0 {
        return false;
    }
    let rev: Vec<u64> = series.iter().rev().copied().collect();
    let mut a = 0usize;
    let (mut pi, mut pj) = (1u64, 1u64);
    for &i in page.iter().rev() {
        pi *= i;
        while a < rev.len() {
            let j = rev[a];
            a += 1;
            pj *= j;
            if i == j || pi == pj {
                break;
            }
            if j == 1 {
                continue;
            }
            if pj != pi {
                return false;
            }
        }
    }
    true
}

/// tifffile's `reshape_axes`: the axes of `newshape` (new axes 'Q').
pub(super) fn reshape_axes(axes: &str, shape: &[u64], newshape: &[u64]) -> Result<String, ()> {
    let ax: Vec<char> = axes.chars().collect();
    if ax.len() != shape.len() || shape.iter().product::<u64>() != newshape.iter().product::<u64>() {
        return Err(());
    }
    if ax.is_empty() && newshape.is_empty() {
        return Ok(String::new());
    }
    let lendiff = shape.len().saturating_sub(newshape.len());
    let mut ns_all = newshape.to_vec();
    ns_all.extend(std::iter::repeat_n(1, lendiff));
    let n = shape.len() as i64;
    let at = |i: i64| -> usize { if i < 0 { (n + i).rem_euclid(n.max(1)) as usize } else { i as usize } };
    let mut i: i64 = n - 1;
    let (mut prodns, mut prods) = (1u64, 1u64);
    let mut result: Vec<char> = Vec::new();
    for &ns in ns_all.iter().rev() {
        prodns *= ns;
        while i > 0 && shape[at(i)] == 1 && ns != 1 {
            i -= 1;
        }
        if ns == shape[at(i)] && prodns == prods * shape[at(i)] {
            prods *= shape[at(i)];
            result.push(ax[at(i)]);
            i -= 1;
        } else {
            result.push('Q');
        }
    }
    Ok(result[lendiff..].iter().rev().collect())
}

/// A page of the list `detect` walks: the chain's pages, or one SubIFD of each page
/// of a series.
struct Item {
    page: Page,
    ifd: Ifd,
    /// its index in the IFD chain (None: a SubIFD)
    chain: Option<usize>,
}

fn shaped_description(r: &Reader, it: &Item) -> Option<String> {
    for d in [super::meta::ascii_tag(r, &it.ifd, 270).unwrap_or_default(), description1(r, &it.ifd)] {
        if d.is_empty() || d.contains("\"mibi.") {
            continue;
        }
        if (d.starts_with('{') && d.contains("\"shape\":")) || d.starts_with("shape=") {
            return Some(d);
        }
    }
    None
}

struct Meta {
    /// the series name
    name: String,
    shape: Vec<u64>,
    axes: Option<String>,
    truncated: Option<Option<bool>>,
}

/// `shaped_description_metadata`: `shape=(...)` or a JSON object with a shape.
fn shaped_meta(d: &str) -> Option<Meta> {
    if let Some(rest) = d.strip_prefix("shape=") {
        let inner = rest.get(1..rest.len().saturating_sub(1))?;
        let shape = inner.split(',').map(|x| x.trim().parse::<u64>().ok()).collect::<Option<Vec<_>>>()?;
        return Some(Meta { name: String::new(), shape, axes: None, truncated: None });
    }
    let Value::Object(m) = serde_json::from_str::<Value>(d).ok()? else { return None };
    let shape = m.get("shape")?.as_array()?.iter().map(|v| v.as_u64()).collect::<Option<Vec<_>>>()?;
    Some(Meta {
        name: m.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        shape,
        axes: m.get("axes").and_then(|v| v.as_str()).map(str::to_string),
        truncated: m.get("truncated").map(|v| v.as_bool()),
    })
}

struct Ctx<'a> {
    r: &'a Reader<'a>,
    chain: &'a [u64],
    lsm: bool,
    vista: bool,
    philips: bool,
}

fn subifd_offsets(r: &Reader, ifd: &Ifd) -> Option<Vec<u64>> {
    ifd.tags.iter().find(|t| t.code == 330).map(|t| r.uints(t).unwrap_or_default())
}

#[allow(clippy::too_many_arguments)]
fn append(c: &Ctx, out: &mut Vec<Series>, spages: &[&Item], axes: Option<String>, shape: Option<Vec<u64>>,
          reshape: Vec<u64>, truncated: Option<bool>, name: &str) {
    let page = &spages[0].page;
    let mut reshape = reshape;
    let failed = !check_shape(&page.shape, &reshape);
    let (mut shape, mut axes) = match (axes, shape) {
        (Some(a), Some(s)) if !failed => (s, a),
        _ => {
            let mut s = page.shape.clone();
            let mut a = page.axes.to_string();
            if spages.len() > 1 {
                s.insert(0, spages.len() as u64);
                a.insert(0, 'Q');
            }
            if failed {
                reshape = s.clone();
            }
            (s, a)
        }
    };
    let mut truncated = truncated;
    let size: u64 = shape.iter().product();
    let resize: u64 = reshape.iter().product();
    if page.is_contiguous() && size > 0 && resize > size && resize.is_multiple_of(size) {
        if truncated.is_none() {
            truncated = Some(true);
        }
        axes.insert(0, 'Q');
        shape.insert(0, resize / size);
    }
    if let Ok(a) = reshape_axes(&axes, &shape, &reshape) {
        axes = a;
        shape = reshape;
    }
    let truncated = truncated.unwrap_or(false);
    let mut pages: Vec<Option<u64>> = spages.iter().map(|i| Some(i.page.offset)).collect();
    // one stored page of several: tifffile serves the chain's pages after it
    if !truncated && pages.len() == 1 {
        let ps: u64 = page.shape.iter().product();
        let n = shape.iter().product::<u64>().checked_div(ps).unwrap_or(1);
        if let (true, Some(k)) = (n > 1, spages[0].chain) {
            pages = (k..k + n as usize).map(|j| c.chain.get(j).copied()).collect();
        }
    }
    out.push(Series { first_only: spages.len() == 1, truncated, name: name.to_string(), kind: "shaped", shape, axes, dtype: page.dtype, pages, frames: Vec::new(),
                      levels: Vec::new(), subifd: spages[0].chain.is_none(), reduced: page.subfiletype & 1 == 1 });
}

/// `detect_series` of `series_shaped`. None: tifffile gives up on the kind.
fn detect(c: &Ctx, items: &[Item], top: bool, out: &mut Vec<Series>) -> Option<()> {
    let n = items.len();
    let mut index = 0usize;
    while index < n {
        let key = if top { &items[index] } else { &items[0] };
        let meta = shaped_meta(&shaped_description(c.r, key)?)?;
        let subifds = subifd_offsets(c.r, &key.ifd);
        let reshape = meta.shape.clone();
        let mut truncated: Option<bool> = if subifds.is_none() { None } else { Some(false) };
        if let Some(t) = meta.truncated {
            truncated = t;
        }
        let (mut axes, mut shape) = (None, None);
        if let Some(a) = meta.axes.clone() {
            if a.chars().count() == reshape.len() {
                shape = Some(reshape.clone());
                axes = Some(a);
            } else {
                axes = Some(String::new());
            }
        }
        let mut spages: Vec<&Item> = vec![key];
        let size: u64 = reshape.iter().product();
        let ps: u64 = key.page.shape.iter().product();
        let mut npages = if size > 0 {
            if ps == 0 {
                return None;
            }
            if !size.is_multiple_of(ps) {
                return None;
            }
            (size / ps) as usize
        } else {
            1
        };
        if 1 < npages && npages <= n - index {
            let bytes = size * key.page.itemsize();
            if truncated == Some(true) {
                npages = 1;
            } else {
                let next = &items[index + 1];
                if key.page.is_final() && key.page.offset + bytes < next.page.offset && subifds.is_none() {
                    truncated = Some(false);
                } else {
                    truncated = Some(false);
                    spages.extend(items[index + 1..index + npages].iter());
                }
            }
        }
        append(c, out, &spages, axes, shape, reshape, truncated, &meta.name);
        index += npages;
        if let Some(offs) = subifds.filter(|s| !s.is_empty()) {
            let count = offs.len();
            for (i, &o) in offs.iter().enumerate() {
                if o < 8 {
                    continue;
                }
                let mut list = Vec::new();
                for it in &spages {
                    let theirs = subifd_offsets(c.r, &it.ifd)?;
                    if theirs.len() < count {
                        return None;
                    }
                    let ifd = c.r.ifd(theirs[i]).ok()?;
                    let pg = page(c.r, &ifd, it.chain.unwrap_or(0), c.lsm, c.vista, c.philips);
                    list.push(Item { page: pg, ifd, chain: None });
                }
                if !list.is_empty() {
                    detect(c, &list, false, out)?;
                }
            }
        }
    }
    Some(())
}

/// `series_shaped`: tifffile's own files, a JSON description with each series'
/// shape (and axes, name); not squeezed.
pub fn shaped(r: &Reader, s: &TiffStructure, pages: &[Page], lsm: bool, vista: bool, philips: bool) -> Option<Vec<Series>> {
    let chain: Vec<u64> = s.ifds.iter().map(|i| i.offset).collect();
    let c = Ctx { r, chain: &chain, lsm, vista, philips };
    let items: Vec<Item> = s.ifds.iter().zip(pages).enumerate()
        .map(|(k, (ifd, p))| Item { page: p.clone(), ifd: ifd.clone(), chain: Some(k) }).collect();
    let mut out = Vec::new();
    detect(&c, &items, true, &mut out)?;
    pyramidize(&mut out, true);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reshape_axes_examples() {
        assert_eq!(reshape_axes("YXS", &[219, 301, 1], &[219, 301]).unwrap(), "YX");
        assert_eq!(reshape_axes("IYX", &[12, 219, 301], &[3, 4, 219, 1, 301, 1]).unwrap(), "QQYQXQ");
        assert!(reshape_axes("YX", &[2, 3], &[7]).is_err());
    }

    #[test]
    fn check_shape_examples() {
        assert!(check_shape(&[256, 256, 3], &[10, 256, 256, 3]));
        assert!(check_shape(&[256, 256], &[4, 1, 256, 256]));
        assert!(!check_shape(&[256, 256], &[10, 128, 512]));
        assert!(check_shape(&[0], &[0]));
    }

    #[test]
    fn shaped_meta_forms() {
        let m = shaped_meta("shape=(5, 256, 256)").unwrap();
        assert_eq!(m.shape, vec![5, 256, 256]);
        assert!(shaped_meta("shape=(5,)").is_none());
        let m = shaped_meta(r#"{"shape": [2, 3], "axes": "YX", "name": "a"}"#).unwrap();
        assert_eq!((m.shape, m.axes.as_deref(), m.name.as_str()), (vec![2, 3], Some("YX"), "a"));
    }

    #[test]
    fn axis_codes() {
        assert_eq!(axis_code("Position"), 'R');
        assert_eq!(axis_code("row"), 'K');
        assert_eq!(axis_code("whatever"), 'Q');
    }
}
