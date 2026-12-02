//! BigDataViewer / BigStitcher XML (SpimData) in Rust (Workplan RP6; the Python backend
//! `bdv` is the reference and its docstring the rules): the base path, the image loader
//! and its HDF5 file (and partition files), the view setups (id, name, size, voxel size,
//! attributes), the attribute names, the time points (range, pattern, list), the views
//! listed as missing, and each view's transforms as listed. Elements are found as
//! ElementTree finds them (a direct child by its exact, namespace-qualified tag). The
//! HDF5 side -- levels, datasets, pixels -- is read elsewhere; each part's refusal is kept
//! for when the caller asks for that part, so the first fault is the same one.

#![allow(clippy::type_complexity)]

use std::path::{Path, PathBuf};

use roxmltree::{Document, Node};

use crate::error::{Error, ErrorKind, Result};
use crate::text::{self, quoted, repr};
use crate::tiff::meta::py_int;

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

/// ElementTree's tag: `{uri}name`, or `name` without a namespace.
fn tag(n: Node) -> String {
    match n.tag_name().namespace() {
        Some(ns) => format!("{{{ns}}}{}", n.tag_name().name()),
        None => n.tag_name().name().to_string(),
    }
}

/// `node.find(tag)`: the first child element with that tag.
fn find<'a, 'i>(n: Node<'a, 'i>, t: &str) -> Option<Node<'a, 'i>> {
    n.children().find(|c| c.is_element() && tag(*c) == t)
}

fn find_all<'a, 'i>(n: Node<'a, 'i>, t: &'a str) -> impl Iterator<Item = Node<'a, 'i>> + 'a {
    n.children().filter(move |c| c.is_element() && tag(*c) == t)
}

fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// ElementTree's `.text`: the text before the first child.
fn own_text<'a>(n: Node<'a, '_>) -> Option<&'a str> {
    n.first_child().filter(|c| c.is_text()).and_then(|c| c.text())
}

/// `_text(node, tag, default)`: the child's text, stripped (an element without text: the
/// default).
fn child_text(n: Option<Node>, t: &str) -> Option<String> {
    let found = find(n?, t)?;
    let text = own_text(found)?;
    if text.is_empty() {
        return None;
    }
    Some(text.trim_matches(py_space).to_string())
}

/// `_numbers`: whitespace-separated floats.
fn numbers(text: Option<&str>, at: &str) -> Result<Vec<f64>> {
    text.unwrap_or("").split_whitespace()
        .map(|v| crate::units::parse_number(v).ok_or_else(|| corrupt(format!("{at}: could not convert string to float: {}", repr(v)))))
        .collect()
}

/// `integer_pattern`: BigDataViewer's integer patterns, "0-9", "1,3,5", "0-20:5".
pub fn integer_pattern(text: &str) -> Result<Vec<i64>> {
    let mut out = Vec::new();
    for part in text.replace(' ', "").split(',') {
        if part.is_empty() {
            continue;
        }
        let bad = || corrupt(format!("timepoint pattern {}: cannot read {}", repr(text), repr(part)));
        // (-?\d+)(?:-(-?\d+)(?::(\d+))?)?
        let num_end = |s: &str| -> usize {
            let neg = s.starts_with('-') as usize;
            neg + s[neg..].bytes().take_while(u8::is_ascii_digit).count()
        };
        let k = num_end(part);
        if k == 0 || part[..k] == *"-" {
            return Err(bad());
        }
        let first: i64 = part[..k].parse().map_err(|_| bad())?;
        let rest = &part[k..];
        let (last, step) = if rest.is_empty() {
            (first, 1)
        } else {
            let r = rest.strip_prefix('-').ok_or_else(bad)?;
            let j = num_end(r);
            if j == 0 || r[..j] == *"-" {
                return Err(bad());
            }
            let last: i64 = r[..j].parse().map_err(|_| bad())?;
            let tail = &r[j..];
            let step = if tail.is_empty() {
                1
            } else {
                let s = tail.strip_prefix(':').ok_or_else(bad)?;
                if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(bad());
                }
                s.parse().map_err(|_| bad())?
            };
            (last, step)
        };
        if step == 0 {
            return Err(corrupt(format!("timepoint pattern {}: a step of 0 in {}", repr(text), repr(part))));
        }
        let mut v = first;
        while v <= last {
            out.push(v);
            v += step;
        }
    }
    Ok(out)
}

/// A view setup (`_Setup`).
#[derive(Debug, Clone)]
pub struct Setup {
    pub id: i64,
    pub name: Option<String>,
    /// z, y, x (None unless the XML gives three sizes)
    pub size: Option<[i64; 3]>,
    pub unit: Option<String>,
    /// x, y, z as listed
    pub voxel: Vec<f64>,
    /// the attributes with whole-number values, in file order
    pub attributes: Vec<(String, i64)>,
}

/// A view's listed transforms: (name, the 12 affine values); None: one is malformed.
pub type Transforms = Option<Vec<(Option<String>, [f64; 12])>>;

/// What micro-reader needs from a SpimData XML (`_Xml`).
#[derive(Debug, Clone)]
pub struct Xml {
    pub format: String,
    pub base: PathBuf,
    /// the HDF5 file, then the partition files that are there
    pub pixel_files: std::result::Result<Vec<PathBuf>, Error>,
    /// partition files the XML lists that are not there
    pub missing_files: Vec<String>,
    pub setups: std::result::Result<Vec<Setup>, Error>,
    /// {attribute: {id: name}}, in file order
    pub attribute_names: Vec<(Option<String>, Vec<(i64, Option<String>)>)>,
    pub timepoints: std::result::Result<Vec<i64>, Error>,
    pub missing: std::result::Result<Vec<(i64, i64)>, Error>,
    /// ((timepoint, setup), transforms), the first ViewRegistration of a view
    pub registrations: std::result::Result<Vec<((i64, i64), Transforms)>, Error>,
}

fn int_text(v: Option<String>, what: &str, at: &str) -> Result<i64> {
    let t = v.ok_or_else(|| corrupt(format!("{at}: {what} is missing")))?;
    py_int(&t).ok_or_else(|| corrupt(format!("{at}: {what} {} is not a whole number", repr(&t))))
}

fn setup(n: Node, at: &str) -> Result<Setup> {
    let id = int_text(child_text(Some(n), "id"), "a view setup's id", at)?;
    let name = child_text(Some(n), "name");
    let size: Vec<i64> = numbers(child_text(Some(n), "size").as_deref(), at)?.into_iter().map(|v| v.trunc() as i64).collect();
    let size = (size.len() == 3).then(|| [size[2], size[1], size[0]]);
    let voxel_node = find(n, "voxelSize");
    let unit = child_text(voxel_node, "unit");
    let voxel = if voxel_node.is_some() { numbers(child_text(voxel_node, "size").as_deref(), at)? } else { Vec::new() };
    let mut attributes: Vec<(String, i64)> = Vec::new();
    if let Some(attrs) = find(n, "attributes") {
        for child in attrs.children().filter(|c| c.is_element()) {
            let Some(text) = own_text(child).filter(|t| !t.is_empty()) else { continue };
            let s = text.trim_matches(py_space);
            let body = s.trim_start_matches('-');
            if body.is_empty() || !body.chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            let Some(v) = py_int(text) else { continue };
            let t = tag(child);
            match attributes.iter_mut().find(|(k, _)| *k == t) {
                Some(slot) => slot.1 = v,
                None => attributes.push((t, v)),
            }
        }
    }
    Ok(Setup { id, name, size, unit, voxel, attributes })
}

fn resolve(node: Option<Node>, base: &Path, path: &Path, at: &str) -> Result<PathBuf> {
    let reference = node.and_then(own_text).map(|t| t.trim_matches(py_space).to_string()).unwrap_or_default();
    if reference.is_empty() {
        return Err(corrupt(format!("{at}: an ImageLoader path is empty")));
    }
    let absolute = node.and_then(|n| n.attribute("type")) == Some("absolute");
    if absolute && Path::new(&reference).exists() {
        return Ok(PathBuf::from(reference));
    }
    if absolute {
        return Err(corrupt(format!("{at}: the HDF5 file {} is not found", repr(&reference))));
    }
    text::resolve(base, &reference, &path.to_string_lossy()).map_err(corrupt)
}

pub fn open(path: &Path) -> Result<Xml> {
    let at = quoted(path);
    let raw = std::fs::read(path).map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", path.display())))?;
    let source = String::from_utf8(raw).map_err(|e| corrupt(format!("{at}: not a readable XML file ({e})")))?;
    let options = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
    let doc = Document::parse_with_options(&source, options).map_err(|e| corrupt(format!("{at}: not a readable XML file ({e})")))?;
    let root = doc.root_element();
    if tag(root) != "SpimData" {
        return Err(unsupported(format!("{at}: not a BigDataViewer XML (root {})", repr(&tag(root)))));
    }
    let sequence = find(root, "SequenceDescription").ok_or_else(|| corrupt(format!("{at}: SpimData without a SequenceDescription")))?;
    let loader = find(sequence, "ImageLoader").ok_or_else(|| corrupt(format!("{at}: SpimData without an ImageLoader")))?;
    let format = loader.attribute("format").unwrap_or("").to_string();
    let here = std::path::absolute(path).ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default();
    let base = match find(root, "BasePath") {
        Some(b) => match own_text(b).map(|t| t.trim_matches(py_space)).filter(|t| !t.is_empty()) {
            Some(t) if b.attribute("type") == Some("absolute") => PathBuf::from(t),
            Some(t) => PathBuf::from(text::normpath(&here.join(t).to_string_lossy().replace('\\', "/"))),
            None => here.clone(),
        },
        None => here.clone(),
    };
    // the pixel files (`pixel_files`)
    let mut missing_files = Vec::new();
    let pixel_files = if format != "bdv.hdf5" {
        Err(unsupported(format!("{at}: BigDataViewer image loader {}; micro-reader reads 'bdv.hdf5' (an N5, OME-Zarr or file-list dataset: open its own files)", repr(&format))))
    } else {
        resolve(find(loader, "hdf5"), &base, path, &at).map(|first| {
            let mut files = vec![first];
            for partition in find_all(loader, "partition") {
                match resolve(find(partition, "path"), &base, path, &at) {
                    Ok(p) => files.push(p),
                    Err(_) => missing_files.push(child_text(Some(partition), "path").filter(|t| !t.is_empty()).unwrap_or_else(|| "?".to_string())),
                }
            }
            files
        })
    };
    // setups and attribute names
    let setups_node = find(sequence, "ViewSetups");
    let setups = match setups_node {
        None => Err(corrupt(format!("{at}: SpimData without ViewSetups"))),
        Some(n) => find_all(n, "ViewSetup").map(|s| setup(s, &at)).collect::<Result<Vec<_>>>().map(|mut v| {
            v.sort_by_key(|s| s.id);
            v
        }),
    };
    let mut attribute_names: Vec<(Option<String>, Vec<(i64, Option<String>)>)> = Vec::new();
    if let Some(n) = setups_node {
        for block in find_all(n, "Attributes") {
            let mut names: Vec<(i64, Option<String>)> = Vec::new();
            for entry in block.children().filter(|c| c.is_element()) {
                let Some(ident) = child_text(Some(entry), "id") else { continue };
                let body = ident.strip_prefix('-').unwrap_or(&ident);
                let body = body.trim_start_matches('-');
                if body.is_empty() || !body.chars().all(|c| c.is_ascii_digit()) {
                    continue;
                }
                let Some(k) = py_int(&ident) else { continue };
                let name = child_text(Some(entry), "name");
                match names.iter_mut().find(|(i, _)| *i == k) {
                    Some(slot) => slot.1 = name,
                    None => names.push((k, name)),
                }
            }
            let key = block.attribute("name").map(str::to_string);
            match attribute_names.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = names,
                None => attribute_names.push((key, names)),
            }
        }
    }
    // time points
    let timepoints = (|| -> Result<Vec<i64>> {
        let Some(node) = find(sequence, "Timepoints") else { return Ok(vec![0]) };
        let kind = node.attribute("type").unwrap_or("range");
        match kind {
            "range" => {
                let first = int_text(Some(child_text(Some(node), "first").unwrap_or_else(|| "0".to_string())), "Timepoints first", &at)?;
                let last = int_text(Some(child_text(Some(node), "last").unwrap_or_else(|| "0".to_string())), "Timepoints last", &at)?;
                Ok((first..=last).collect())
            }
            "pattern" => integer_pattern(&child_text(Some(node), "integerpattern").unwrap_or_default()),
            "list" => {
                let mut ids = Vec::new();
                for t in find_all(node, "Timepoint").chain(find_all(node, "TimePoint")) {
                    if let Some(id) = child_text(Some(t), "id").filter(|s| !s.is_empty()) {
                        ids.push(int_text(Some(id), "a Timepoint id", &at)?);
                    }
                }
                ids.sort_unstable();
                if ids.is_empty() {
                    integer_pattern(&child_text(Some(node), "integerpattern").unwrap_or_default())
                } else {
                    Ok(ids)
                }
            }
            other => Err(unsupported(format!("{at}: Timepoints of type {}", repr(other)))),
        }
    })();
    // missing views
    let missing = (|| -> Result<Vec<(i64, i64)>> {
        let mut out = Vec::new();
        if let Some(node) = find(sequence, "MissingViews") {
            for m in find_all(node, "MissingView") {
                let get = |a: &str| int_text(m.attribute(a).map(str::to_string), &format!("a MissingView's {a}"), &at);
                let key = (get("timepoint")?, get("setup")?);
                if !out.contains(&key) {
                    out.push(key);
                }
            }
        }
        Ok(out)
    })();
    // registrations: the first ViewRegistration of each view
    let registrations = (|| -> Result<Vec<((i64, i64), Transforms)>> {
        let mut out: Vec<((i64, i64), Transforms)> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let Some(regs) = find(root, "ViewRegistrations") else { return Ok(out) };
        for reg in find_all(regs, "ViewRegistration") {
            let get = |a: &str| match reg.attribute(a) {
                None => Ok(-1),
                Some(v) => py_int(v).ok_or_else(|| corrupt(format!("{at}: a ViewRegistration's {a} {} is not a whole number", repr(v)))),
            };
            let key = (get("timepoint")?, get("setup")?);
            if !seen.insert(key) {
                continue;
            }
            let mut listed = Vec::new();
            let mut malformed = false;
            for vt in find_all(reg, "ViewTransform") {
                let values = numbers(child_text(Some(vt), "affine").as_deref(), &at)?;
                if values.len() != 12 {
                    malformed = true;
                    break;
                }
                listed.push((child_text(Some(vt), "Name"), values.try_into().unwrap()));
            }
            out.push((key, (!malformed).then_some(listed)));
        }
        Ok(out)
    })();
    Ok(Xml { format, base, pixel_files, missing_files, setups, attribute_names, timepoints, missing, registrations })
}

// -- the owner rule (docs/COMPOSITE.md) --------------------------------------------

pub const HDF5_SUFFIXES: [&str; 2] = [".h5", ".hdf5"];
/// BigDataViewer's viewer settings beside a dataset XML.
pub const SETTINGS: &str = ".settings.xml";
/// An XML read whole to find the HDF5 file it names: BigStitcher projects are a few MB.
pub const MAX_XML_BYTES: u64 = 256 << 20;

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

/// The HDF5 signature at the start (or after a user block of 512, 1024, ... bytes, in
/// the first 1024 here as `_hdf5.is_hdf5` checks the head).
fn is_hdf5(head: &[u8]) -> bool {
    const SIG: &[u8] = b"\x89HDF\r\n\x1a\n";
    head.starts_with(SIG) || (head.len() >= 520 && &head[512..520] == SIG)
}

/// `_stems`: the XML names (lower case, without `.xml`) an HDF5 file may belong to: its
/// own stem, and for a partition file `<name>-<tt>-<ss>.h5` the master's.
fn stems(name: &str) -> Vec<String> {
    let lower = name.to_lowercase();
    let mut out = vec![text::stem(&lower).to_string()];
    if let Some(body) = lower.strip_suffix(".h5") {
        // ^(.+)-\d{2,}-\d{2,}\.h5$
        let parts: Vec<&str> = body.rsplitn(3, '-').collect();
        if parts.len() == 3 && !parts[2].is_empty()
            && [parts[0], parts[1]].iter().all(|p| p.len() >= 2 && p.bytes().all(|b| b.is_ascii_digit())) {
            out.push(parts[2].to_string());
        }
    }
    out
}

/// `_listing`: whether the BigDataViewer XML names the HDF5 file `path` (as its file or
/// one of its partition files).
pub fn listing(xml: &Path, path: &Path) -> bool {
    if std::fs::metadata(xml).map_or(true, |m| m.len() > MAX_XML_BYTES) {
        return false;
    }
    if !crate::parts::read_head(xml).is_some_and(|h| contains(&h, b"<SpimData")) {
        return false;
    }
    let Ok(x) = open(xml) else { return false };
    let Ok(files) = x.pixel_files else { return false };
    let norm = |p: &Path| {
        let a = std::path::absolute(p).map(|a| a.to_string_lossy().into_owned()).unwrap_or_default();
        if cfg!(windows) { a.to_lowercase() } else { a }    // os.path.normcase
    };
    let mine = norm(path);
    files.iter().any(|f| norm(f) == mine)
}

/// `owner`: an HDF5 file is a part of the BigDataViewer XML of its name that names it (a
/// partition file of its master's); `<name>.settings.xml` of the dataset XML `<name>.xml`.
pub fn owner(path: &Path, head: Option<&[u8]>) -> crate::parts::Owned {
    use crate::parts::{basename, cut, dirname, find, read_head, Part};
    let mut w = Vec::new();
    let name = basename(path);
    let lower = name.to_lowercase();
    if lower.ends_with(SETTINGS) {
        let xml_name = format!("{}.xml", cut(&name, SETTINGS.len()));
        let Some(xml) = find(&dirname(path), &xml_name, &mut w) else { return (None, w) };
        let spim = read_head(&xml).is_some_and(|h| contains(&h, b"<SpimData"));
        return (spim.then(|| Part::of(xml)), w);
    }
    let Some(head) = head else { return (None, w) };
    if !HDF5_SUFFIXES.iter().any(|s| lower.ends_with(s)) || !is_hdf5(head) {
        return (None, w);
    }
    let folder = dirname(path);
    for stem in stems(&name) {
        if let Some(xml) = find(&folder, &format!("{stem}.xml"), &mut w) {
            if listing(&xml, path) {
                return (Some(Part::standalone(xml)), w);
            }
        }
    }
    (None, w)
}
