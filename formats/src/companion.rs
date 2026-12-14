//! OME companion files (`*.companion.ome`, and OME-TIFFs whose OME-XML names other files),
//! as micro-reader's Python reader (backends/companion.py, `Core`) parses them (Workplan
//! RP5, decision MR-17): the OME-XML -- a companion's own, or the first page description
//! of an OME-TIFF -- its images with their sizes, samples per pixel, plane order and the
//! member file and IFD of every plane (`TiffData`), the UUID listed for each member, the
//! plates (`Plate` / `Well` / `WellSample`), and the planes' attributes the metadata reads.
//!
//! - A companion whose bytes are not in the encoding it declares is read as cp1252, else
//!   latin-1 (`fallback`: the encoding used, for the backend's warning).
//! - Member paths: as written, relative to the companion; an absolute path that does not
//!   exist falls back to its name in the companion's folder (`moved`).

// the tuples follow the Python reader's dicts; naming each would not make them clearer
#![allow(clippy::type_complexity)]

use crate::text::cp1252;
use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};
use crate::tiff::meta::py_int;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

use crate::plates::repr;

fn quoted(p: &Path) -> String {
    repr(&p.to_string_lossy())
}

fn local<'a>(n: &roxmltree::Node<'a, '_>) -> &'a str {
    n.tag_name().name()
}

fn children<'a, 'i>(n: roxmltree::Node<'a, 'i>, name: &'static str) -> impl Iterator<Item = roxmltree::Node<'a, 'i>> {
    n.children().filter(move |c| c.is_element() && c.tag_name().name() == name)
}

/// The attributes the plane steps and positions read.
const PLANE_ATTRS: [&str; 11] = ["TheT", "TheC", "TheZ", "PositionX", "PositionXUnit", "PositionY", "PositionYUnit",
                                 "PositionZ", "PositionZUnit", "DeltaT", "DeltaTUnit"];

#[derive(Debug, Clone)]
pub struct Series {
    pub number: usize,
    pub id: Option<String>,
    /// Name, else image<n>
    pub name: String,
    /// the Name attribute as written (None without one)
    pub name_attr: Option<String>,
    /// t, c (planes: SizeC / samples), z, y, x
    pub sizes: [i64; 5],
    pub samples: i64,
    /// the plane axes, fastest first ("zct")
    pub order: String,
    /// numpy dtype name, None for a type micro-reader does not know
    pub dtype: Option<&'static str>,
    /// (t, c, z) -> (member index, IFD), in TiffData order
    pub planes: Vec<((i64, i64, i64), (usize, i64))>,
    /// every Plane's attributes (those in PLANE_ATTRS it has), in document order
    pub plane_attrs: Vec<Vec<(&'static str, String)>>,
}

impl Series {
    fn size(&self, axis: char) -> i64 {
        match axis {
            't' => self.sizes[0],
            'c' => self.sizes[1],
            'z' => self.sizes[2],
            _ => 1,
        }
    }

    pub fn n_planes(&self) -> i64 {
        self.sizes[0] * self.sizes[1] * self.sizes[2]
    }

    pub fn flat(&self, t: i64, c: i64, z: i64) -> i64 {
        let (mut i, mut step) = (0, 1);
        for axis in self.order.chars() {
            i += match axis { 't' => t, 'c' => c, _ => z } * step;
            step *= self.size(axis);
        }
        i
    }

    pub fn place(&self, mut i: i64) -> (i64, i64, i64) {
        let (mut t, mut c, mut z) = (0, 0, 0);
        for axis in self.order.chars() {
            let n = self.size(axis);
            let v = i.rem_euclid(n);
            i = i.div_euclid(n);
            match axis { 't' => t = v, 'c' => c = v, _ => z = v }
        }
        (t, c, z)
    }
}

/// A plate: name, rows, columns, wells, acquisition names, {series: (row, column,
/// acquisition, field)}.
#[derive(Debug, Clone)]
pub struct Plate {
    pub name: String,
    pub rows: i64,
    pub columns: i64,
    pub wells: Vec<(i64, i64)>,
    pub acquisitions: Vec<String>,
    pub places: Vec<(usize, (i64, i64, i64, i64))>,
}

#[derive(Debug)]
pub struct Core {
    pub path: PathBuf,
    pub own_planes: bool,
    /// the OME-XML is an OME-TIFF's own (its first page description), not a companion
    /// file's: the root's UUID is then that TIFF's, which holds pixels (`own_member`)
    pub from_tiff: bool,
    /// the root's UUID
    pub uuid: Option<String>,
    pub folder: PathBuf,
    /// the OME-XML as decoded
    pub xml: String,
    /// the encoding used when the declared one does not fit the bytes: (declared, where, used)
    pub fallback: Option<(String, String, String)>,
    /// whether `fallback` has been warned of: once per parse, as micro-reader's Python
    /// warns when it parses (the parse is kept per process)
    pub fallback_told: std::sync::atomic::AtomicBool,
    pub members: Vec<PathBuf>,
    pub member_uuid: Vec<Option<String>>,
    /// member -> [(series, (t, c, z), IFD)]
    pub member_pages: Vec<Vec<(usize, (i64, i64, i64), i64)>>,
    pub moved: Vec<(String, PathBuf)>,
    /// member path -> its number in `members` (found by hash: a plate lists thousands)
    pub member_at: std::collections::HashMap<PathBuf, usize>,
    pub series: Vec<Series>,
    /// the plates, or the error `Core.plates()` raises
    pub plates: std::result::Result<Vec<Plate>, String>,
    /// the OME-XML's summary (`tiff::omexml::summary`), worked out the first time a
    /// `companion_files::Companion` asks and shared by all of them: each member of a set
    /// opened alone makes its own `Companion` on this parse, and before (2026-12-07) each
    /// summarised the whole XML again (eubi's join of 4,000 stubs: 27 ms and 0.4 MB
    /// per open member, 1,024 members open)
    pub summary: std::sync::OnceLock<Option<std::sync::Arc<crate::tiff::omexml::OmeSummary>>>,
    /// member path -> whether it was a file, while parsing (`is_file_cached`)
    pub is_file: std::collections::HashMap<PathBuf, bool>,
}

use crate::parts::normpath;

fn is_abs(name: &str) -> bool {
    let p = Path::new(name);
    p.is_absolute() || (cfg!(windows) && (name.starts_with('\\') || name.starts_with('/')))
}

fn declared(raw: &[u8]) -> String {
    let head = String::from_utf8_lossy(&raw[..raw.len().min(512)]);
    let t = head.trim_start();
    if let Some(rest) = t.strip_prefix("<?xml") {
        let decl = &rest[..rest.find('>').unwrap_or(rest.len())];
        if let Some(k) = decl.find("encoding") {
            let after = decl[k + 8..].trim_start().strip_prefix('=').map(str::trim_start).unwrap_or("");
            let q = after.chars().next().unwrap_or('"');
            if q == '"' || q == '\'' {
                if let Some(end) = after[1..].find(q) {
                    return after[1..1 + end].to_lowercase();
                }
            }
        }
    }
    "utf-8".into()
}

/// The XML's text without its declaration (roxmltree reads UTF-8 text only).
fn strip_declaration(text: &str) -> &str {
    let t = text.trim_start_matches('\u{FEFF}');
    let s = t.trim_start();
    if s.starts_with("<?xml") {
        if let Some(k) = s.find("?>") {
            return &s[k + 2..];
        }
    }
    t
}

/// `_xml_file_root`'s text: (text, fallback used).
fn decode_xml(raw: &[u8]) -> (String, Option<(String, String, String)>) {
    if raw.starts_with(&[0xFF, 0xFE]) || raw.starts_with(&[0xFE, 0xFF]) {
        let le = raw[0] == 0xFF;
        let units: Vec<u16> = raw[2..].as_chunks::<2>().0.iter().map(|c| if le { u16::from_le_bytes(*c) } else { u16::from_be_bytes(*c) }).collect();
        return (String::from_utf16_lossy(&units), None);
    }
    let raw = raw.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(raw);
    let enc = declared(raw);
    let fits = match enc.as_str() {
        "utf-8" | "utf8" => std::str::from_utf8(raw).map(str::to_string).map_err(|e| format!("byte {}", e.valid_up_to())),
        "iso-8859-1" | "latin-1" | "latin1" => Ok(raw.iter().map(|&b| b as char).collect()),
        "windows-1252" | "cp1252" => cp1252(raw).ok_or_else(|| "byte".into()),
        "us-ascii" | "ascii" => if raw.is_ascii() { Ok(String::from_utf8_lossy(raw).into_owned()) } else { Err(format!("byte {}", raw.iter().position(|b| !b.is_ascii()).unwrap())) },
        _ => Err("unknown".into()),
    };
    match fits {
        Ok(t) => (t, None),
        Err(where_) => match cp1252(raw) {
            Some(t) => (t, Some((enc, where_, "cp1252".into()))),
            None => (raw.iter().map(|&b| b as char).collect(), Some((enc, where_, "latin-1".into()))),
        },
    }
}

/// The OME-XML of `path`: the file's own, or an OME-TIFF's first page description ->
/// (text, fallback encoding used, whether it came from a TIFF). A TIFF is told by its
/// first 4 bytes and only its first page is read: before (0.6.0 to 0.7.1) the whole file
/// was read to look at those 4 bytes, 8.2 GB for a Harmony stitched image (issue #40).
fn ome_text(path: &Path) -> Result<(String, Option<(String, String, String)>, bool)> {
    let fail = |e: std::io::Error| corrupt(format!("{}: {e}", quoted(path)));
    let mut magic = [0u8; 4];
    let n = {
        use std::io::Read;
        let f = std::fs::File::open(path).map_err(fail)?;
        f.take(4).read(&mut magic).map_err(fail)?
    };
    if n == 4 && matches!(&magic, b"II*\0" | b"MM\0*" | b"II+\0" | b"MM\0+") {
        let (header, ifd, m) = crate::tiff::structure::open_first(path).map_err(|e| corrupt(format!("{}: {}", quoted(path), e.message)))?;
        let r = m.reader(header);
        let text = ifd.map(|i| crate::tiff::page::page(&r, &i, 0, false, false, false).description).unwrap_or_default();
        if !text.contains("<OME") {
            return Err(corrupt(format!("{}: a TIFF without OME-XML in its first page", quoted(path))));
        }
        return Ok((text, None, true));
    }
    let raw = std::fs::read(path).map_err(fail)?;
    let (text, fallback) = decode_xml(&raw);
    Ok((text, fallback, false))
}

/// `_page_count`: the pages of a member (1 when it is missing).
fn page_count(path: &Path) -> i64 {
    if !path.is_file() {
        return 1;
    }
    crate::tiff::structure::open(path).map(|s| s.ifds.len() as i64).unwrap_or(1)
}

fn int_attr(n: roxmltree::Node, name: &str, default: i64) -> std::result::Result<i64, ()> {
    match n.attribute(name) {
        None => Ok(default),
        Some(v) => py_int(v).ok_or(()),
    }
}

fn dtype_of(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "int8" => "int8", "int16" => "int16", "int32" => "int32", "uint8" => "uint8", "uint16" => "uint16",
        "uint32" => "uint32", "float" => "float32", "double" => "float64", "complex" => "complex64",
        "double-complex" => "complex128", "bit" => "bool",
        _ => return None,
    })
}

pub fn open(path: &Path, own_planes: bool) -> Result<Core> {
    let at = quoted(path);
    let (text, fallback, from_tiff) = ome_text(path)?;
    let body = strip_declaration(&text).to_string();
    let opt = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
    let doc = roxmltree::Document::parse_with_options(&body, opt).map_err(|e| corrupt(format!("{at}: not readable XML ({e})")))?;
    let root = doc.root_element();
    if local(&root) != "OME" {
        return Err(corrupt(format!("{at}: not OME-XML (root {})", repr(local(&root)))));
    }
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let folder = abs.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut core = Core {
        path: path.to_path_buf(), own_planes, from_tiff, uuid: root.attribute("UUID").map(str::to_string), folder: folder.clone(),
        xml: body.clone(), fallback, fallback_told: Default::default(), members: Vec::new(), member_uuid: Vec::new(), member_pages: Vec::new(),
        moved: Vec::new(), member_at: std::collections::HashMap::new(), series: Vec::new(), plates: Ok(Vec::new()),
        summary: Default::default(), is_file: Default::default(),
    };
    for (number, element) in root.children().filter(|n| n.is_element() && local(n) == "Image").enumerate() {
        let s = series(&mut core, number, element, &at)?;
        core.series.push(s);
    }
    if core.series.is_empty() {
        return Err(corrupt(format!("{at}: the companion lists no images")));
    }
    core.plates = plates(&core, root, &at);
    Ok(core)
}

fn member_index(core: &mut Core, member: PathBuf) -> usize {
    match core.member_at.get(&member) {
        Some(&k) => k,
        None => {
            core.member_at.insert(member.clone(), core.members.len());
            core.members.push(member);
            core.member_uuid.push(None);
            core.member_pages.push(Vec::new());
            core.members.len() - 1
        }
    }
}

fn resolve(core: &mut Core, name: &str) -> PathBuf {
    let path = normpath(&if is_abs(name) { PathBuf::from(name) } else { core.folder.join(name) });
    if is_abs(name) && !path.is_file() {
        let base = name.replace('\\', "/");
        let here = core.folder.join(base.rsplit('/').next().unwrap_or(""));
        core.moved.push((name.to_string(), here.clone()));
        return here;
    }
    path
}

/// Whether `path` is a file, asked once per path in a parse (a plate's XML names one file
/// thousands of times).
fn is_file_cached(core: &mut Core, path: &Path) -> bool {
    *core.is_file.entry(path.to_path_buf()).or_insert_with(|| path.is_file())
}

fn series(core: &mut Core, number: usize, element: roxmltree::Node, at: &str) -> Result<Series> {
    let place = format!("{at} image {number}");
    let p = children(element, "Pixels").next().ok_or_else(|| corrupt(format!("{place}: no Pixels")))?;
    if children(p, "BinData").next().is_some() {
        return Err(unsupported(format!("{place}: pixels inside the XML (BinData) are not read")));
    }
    let mut sizes = [0i64; 5];
    for (k, a) in ["T", "C", "Z", "Y", "X"].iter().enumerate() {
        sizes[k] = int_attr(p, &format!("Size{a}"), 1).map_err(|_| corrupt(format!("{place}: a Pixels size is not a whole number")))?;
    }
    if sizes.iter().any(|v| *v < 1) {
        return Err(corrupt(format!("{place}: a Pixels size below 1 ({{'t': {}, 'c': {}, 'z': {}, 'y': {}, 'x': {}}})",
                                   sizes[0], sizes[1], sizes[2], sizes[3], sizes[4])));
    }
    let mut counts: Vec<i64> = Vec::new();
    for c in children(p, "Channel") {
        let v = match c.attribute("SamplesPerPixel") {
            None | Some("") => 1,
            Some(v) => py_int(v).ok_or_else(|| corrupt(format!("{place}: a SamplesPerPixel is not a whole number")))?,
        };
        if !counts.contains(&v) {
            counts.push(v);
        }
    }
    counts.sort_unstable();
    if counts.len() > 1 {
        let shown: Vec<String> = counts.iter().map(|c| c.to_string()).collect();
        return Err(unsupported(format!("{place}: channels of [{}] samples per pixel in one image are not read", shown.join(", "))));
    }
    let samples = counts.first().copied().unwrap_or(1);
    if samples < 1 || sizes[1] % samples != 0 {
        return Err(corrupt(format!("{place}: SizeC {} is no multiple of its SamplesPerPixel {samples}", sizes[1])));
    }
    sizes[1] /= samples;
    let order = p.attribute("DimensionOrder").filter(|s| !s.is_empty()).unwrap_or("XYZCT").to_uppercase();
    let mut rest: Vec<char> = order.chars().skip(2).collect();
    rest.sort_unstable();
    if !order.starts_with("XY") || rest != ['C', 'T', 'Z'] {
        return Err(corrupt(format!("{place}: DimensionOrder {}", repr(&order))));
    }
    let kind = p.attribute("Type").unwrap_or("").to_lowercase();
    let name_attr = element.attribute("Name").map(str::to_string);
    let mut s = Series {
        number, id: element.attribute("ID").map(str::to_string),
        name: name_attr.clone().filter(|n| !n.is_empty()).unwrap_or_else(|| format!("image{number}")),
        name_attr, sizes, samples, order: order[2..].to_lowercase(), dtype: dtype_of(&kind), planes: Vec::new(),
        plane_attrs: children(p, "Plane").map(|pl| PLANE_ATTRS.iter().filter_map(|k| pl.attribute(*k).map(|v| (*k, v.to_string()))).collect()).collect(),
    };
    for data in children(p, "TiffData") {
        tiffdata(core, &mut s, data, &place)?;
    }
    Ok(s)
}

fn tiffdata(core: &mut Core, s: &mut Series, data: roxmltree::Node, place: &str) -> Result<()> {
    let uuid = children(data, "UUID").next();
    let file_name = uuid.and_then(|u| u.attribute("FileName")).filter(|n| !n.is_empty()).map(str::to_string);
    let uuid_text = uuid.and_then(|u| u.text()).map(|t| t.trim().to_string()).unwrap_or_default();
    let (name, listed, member) = match file_name {
        None if core.own_planes => {
            let name = core.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let listed = if uuid_text.is_empty() { core.uuid.clone() } else { Some(uuid_text) };
            let member = normpath(&std::path::absolute(&core.path).unwrap_or_else(|_| core.path.clone()));
            (name, listed, member)
        }
        None => return Err(corrupt(format!("{place}: a TiffData names no file (a companion holds no pixels of its own)"))),
        Some(name) => {
            let listed = (!uuid_text.is_empty()).then_some(uuid_text);
            let mut member = resolve(core, &name);
            if core.from_tiff && listed.is_some() && listed == core.uuid && !is_file_cached(core, &member) {
                // the OME-TIFF's own UUID under a file name that is not there: the file was
                // renamed after writing, and the UUID says the planes are its own (issue #40;
                // as Bio-Formats matches by UUID). A file of that name that is there wins
                // (CQ1's projections carry the main data's XML, UUID and all)
                member = normpath(&std::path::absolute(&core.path).unwrap_or_else(|_| core.path.clone()));
            }
            (name, listed, member)
        }
    };
    let bad = |_| corrupt(format!("{place}: a TiffData attribute is not a whole number"));
    let first = s.flat(int_attr(data, "FirstT", 0).map_err(bad)?, int_attr(data, "FirstC", 0).map_err(bad)?, int_attr(data, "FirstZ", 0).map_err(bad)?);
    let ifd = int_attr(data, "IFD", 0).map_err(bad)?;
    let count = if data.attribute("PlaneCount").is_some() {
        int_attr(data, "PlaneCount", 0).map_err(bad)?
    } else if data.attribute("IFD").is_some() {
        1
    } else {
        page_count(&member)
    };
    if first + count > s.n_planes() {
        return Err(corrupt(format!("{place}: TiffData for {} runs past the image's {} planes", repr(&name), s.n_planes())));
    }
    let k = member_index(core, member);
    match (&core.member_uuid[k], &listed) {
        (None, _) => core.member_uuid[k] = listed.clone(),
        (Some(known), Some(l)) if known != l => return Err(corrupt(format!("{place}: {} is listed with two UUIDs", repr(&name)))),
        _ => {}
    }
    for j in 0..count.max(0) {
        let plane = s.place(first + j);
        if s.planes.iter().any(|(p, _)| *p == plane) {
            return Err(corrupt(format!("{place}: plane (t, c, z) ({}, {}, {}) is listed twice", plane.0, plane.1, plane.2)));
        }
        s.planes.push((plane, (k, ifd + j)));
        core.member_pages[k].push((s.number, plane, ifd + j));
    }
    Ok(())
}

/// `Core.plates`: the plates in document order (Err: the text `plates()` raises).
fn plates(core: &Core, root: roxmltree::Node, at: &str) -> std::result::Result<Vec<Plate>, String> {
    // the last image of an id (as the Python dict keeps it), found by hash
    let mut number: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for s in &core.series {
        if let Some(i) = s.id.as_deref() {
            number.insert(i, s.number);
        }
    }
    let find = |id: &str| number.get(id).copied();
    let mut out = Vec::new();
    let mut placed: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (p, plate) in root.children().filter(|n| n.is_element() && local(n) == "Plate").enumerate() {
        let place = format!("{at} plate {p}");
        let runs: Vec<roxmltree::Node> = children(plate, "PlateAcquisition").collect();
        let mut run_of: std::collections::HashMap<Option<&str>, usize> = std::collections::HashMap::new();
        for (a, run) in runs.iter().enumerate() {
            for r in children(*run, "WellSampleRef") {
                run_of.insert(r.attribute("ID"), a);
            }
        }
        let mut fields: Vec<(((i64, i64), usize), Vec<(i64, usize, usize)>)> = Vec::new();
        let mut field_at: std::collections::HashMap<((i64, i64), usize), usize> = std::collections::HashMap::new();
        let mut wells: Vec<(i64, i64)> = Vec::new();
        let mut seen_wells: std::collections::HashSet<(i64, i64)> = std::collections::HashSet::new();
        for well in children(plate, "Well") {
            let rc = match (well.attribute("Row").and_then(py_int), well.attribute("Column").and_then(py_int)) {
                (Some(r), Some(c)) => (r, c),
                _ => return Err(format!("{place}: a Well without a whole-number Row and Column")),
            };
            if rc.0.min(rc.1) < 0 || seen_wells.contains(&rc) {
                let why = if seen_wells.contains(&rc) { "listed twice" } else { "below 0" };
                return Err(format!("{place}: well (row, column) ({}, {}) is {why}", rc.0, rc.1));
            }
            wells.push(rc);
            seen_wells.insert(rc);
            for (k, ws) in children(well, "WellSample").enumerate() {
                let Some(image_ref) = children(ws, "ImageRef").next() else { continue };
                let image = image_ref.attribute("ID");
                let shown = image.map(repr).unwrap_or_else(|| "None".into());
                let Some(series) = image.and_then(find) else {
                    return Err(format!("{place}: a WellSample refers to {shown}, which the companion does not list"));
                };
                let image = image.unwrap().to_string();
                if placed.contains(&image) {
                    return Err(format!("{place}: {shown} is in two WellSamples"));
                }
                let ws_id = ws.attribute("ID");
                let run = run_of.get(&ws_id).copied();
                if runs.len() > 1 && run.is_none() {
                    return Err(format!("{place}: WellSample {} is in none of the plate's {} acquisitions",
                                       ws_id.map(repr).unwrap_or_else(|| "None".into()), runs.len()));
                }
                let order = match ws.attribute("Index") {
                    None => k as i64,
                    Some(v) => py_int(v).ok_or_else(|| format!("{place}: a WellSample Index is not a whole number"))?,
                };
                let acquisition = run.unwrap_or(0);
                match field_at.get(&(rc, acquisition)) {
                    Some(&slot) => fields[slot].1.push((order, k, series)),
                    None => {
                        field_at.insert((rc, acquisition), fields.len());
                        fields.push(((rc, acquisition), vec![(order, k, series)]));
                    }
                }
                placed.insert(image);
            }
        }
        let mut places = Vec::new();
        for ((rc, acquisition), listed) in &fields {
            let mut listed = listed.clone();
            listed.sort();
            for (field, (_, _, series)) in listed.iter().enumerate() {
                places.push((*series, (rc.0, rc.1, *acquisition as i64, field as i64)));
            }
        }
        let mut size = [0i64; 2];
        for (axis, attr) in [(0usize, "Rows"), (1, "Columns")] {
            size[axis] = match plate.attribute(attr).filter(|v| !v.is_empty()) {
                None => 0,
                Some(v) => py_int(v).ok_or_else(|| format!("{place}: Plate {attr} is not a whole number"))?,
            };
            if size[axis] == 0 {
                size[axis] = wells.iter().map(|rc| if axis == 0 { rc.0 } else { rc.1 } + 1).max().unwrap_or(1).max(1);
            }
        }
        out.push(Plate { name: plate.attribute("Name").unwrap_or("").to_string(), rows: size[0], columns: size[1], wells,
                         acquisitions: runs.iter().map(|r| r.attribute("Name").unwrap_or("").to_string()).collect(), places });
    }
    Ok(out)
}
