//! micro-reader's images of a TIFF file and the read engine's plans for them
//! (Workplan MR25, MR56: the TIFF model in Rust; the Python backend only binds it).
//!
//! From the series `series::series_with` finds (tifffile's series, ported), this
//! module makes what micro-reader's `tiff` backend made in Python:
//!
//! - which series are images: an ImageJ acquisition stopped early rebuilt, LSM
//!   previews left out, the whole-slide variants' rules (`slides`);
//! - the images: the series axes `T C Z Y X S` kept as array axes, every other axis an
//!   index (`A` view, `R` / `M` / `J K` tile, LSM `P` and Micro-Manager / NDTiff `R`
//!   positions series, `P` phase, `H` lifetime, `E` emission, the rest sequence);
//!   `rename` makes an index an axis; each image with its pyramid levels;
//! - the checks and warnings of opening (truncated files, missing pages and files of a
//!   Micro-Manager acquisition, planes an acquisition never wrote);
//! - per read, the engine's rows (`plan`): strips and tiles, uncompressed strip runs,
//!   separate sample planes, contiguous pages, pages in other files, and the composed
//!   levels of Ventana BIF scans.
//!
//! Files whose segments the engine cannot decode yet (LZMA, packed or bit-reversed
//! samples, tifffile's own codecs) are `served = Some(why)`: the binding reads them on
//! the older route until the engine does (MR56).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use super::kinds::MmHeader;
use super::page::{page, Page};
use super::series::Series;
use super::slides::{self, TileLayout};
use super::structure::{self, Header, Ifd, Mapped, Reader, TiffStructure};
use crate::error::{Error, ErrorKind, Result};
use crate::model::PLAN_COLUMNS;
use crate::text::repr;
use crate::value::MV;

/// micro-reader's indices besides series and resolution, in index order.
pub const OTHER_INDICES: [&str; 15] = ["plate", "acquisition", "well", "field", "tile", "rotation", "view",
                                       "illumination", "phase", "block", "emission", "excitation", "lifetime",
                                       "sequence", "part"];
/// Uncompressed strip runs are cut into rows of about this many bytes (one piece each).
pub const RAW_TASK_BYTES: u64 = 8 << 20;
/// Bytes worth skipping rather than issuing one more read (the engine's raw gap).
pub const SEPARATE_READ_BYTES: usize = 32 << 10;

#[derive(Debug, Clone)]
pub struct Options {
    /// tiles="mosaic"
    pub mosaic: bool,
    /// resolutions="all": the levels are images of their own
    pub all_levels: bool,
    /// rename: index name -> axis letters, in the caller's order
    pub rename: Vec<(String, String)>,
    /// micro-reader-codecs links libjpeg-turbo (NDPI's JPEG stripes)
    pub turbo: bool,
    /// the path as the caller gave it (messages quote it so)
    pub path_text: String,
}

/// A warning for the user: `kind` "missing" (MissingImagesWarning) or "user".
#[derive(Debug, Clone, PartialEq)]
pub struct Warning {
    pub kind: &'static str,
    pub text: String,
}

/// The value missing pages and segments read as.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Nodata {
    Int(i64),
    Float(f64),
}

/// The read engine's codec spec (core's `Codec`).
#[derive(Debug, Clone, PartialEq)]
pub struct Codec {
    pub kind: &'static str,
    pub itemsize: usize,
    pub samples: usize,
    pub predictor: u8,
    pub big_endian: bool,
    pub colour: &'static str,
    pub jpeg_header: bool,
    pub gap: usize,
    /// byte codecs: samples packed at this many bits (0: whole samples)
    pub bits: u32,
    /// byte codecs: the bits of every stored byte reversed (FillOrder 2)
    pub reverse_bits: bool,
    /// EER: (skip, horizontal, vertical) bits of the stream (`tiff.eer_parameters`)
    pub eer: (u32, u32, u32),
    /// MD Gel's scaled values (MR-18): (stored itemsize, signed, square, scale); the
    /// codec's itemsize is then the float32 output's
    pub scaled: Option<(usize, bool, bool, f64)>,
}

/// Where one page of a stored series is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum PageRef {
    Missing,
    /// the IFD at this offset of file `0`
    Ifd(u32, u64),
    /// an NDTiff frame: its data offset; byte counts of its file's first page
    NdFrame(u32, u64),
    /// a Micro-Manager frame at this IFD offset: data 162 bytes on
    MmFrame(u32, u64),
    /// a Micro-Manager frame without data (reads as no-data)
    MmZero(u32),
    /// the file's first page
    First(u32),
}

/// What a read needs of one page.
#[derive(Debug, Clone)]
struct PageData {
    offsets: Vec<u64>,
    counts: Vec<u64>,
    jpegtables: Option<Arc<Vec<u8>>>,
    /// the storage layout, to check against the key page's (pages of other files)
    layout: String,
    data_end: u64,
}

/// A file a series reads from: opened when first needed.
pub(super) struct Source {
    pub(super) path: PathBuf,
    pub(super) name: String,
    opened: OnceLock<std::result::Result<Arc<Opened>, String>>,
}

pub(super) struct Opened {
    pub(super) m: Mapped,
    pub(super) header: Header,
    flags: (bool, bool, bool),
    pub(super) first: Option<(Ifd, Page)>,
    len: u64,
}

impl Source {
    fn new(path: PathBuf) -> Self {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        Source { path, name, opened: OnceLock::new() }
    }

    pub(super) fn get(&self) -> Result<Arc<Opened>> {
        self.opened.get_or_init(|| {
            let (header, first, mut m) = structure::open_first(&self.path).map_err(|e| e.to_string())?;
            let len = m.len;
            let (flags, first) = {
                let r = m.reader(header);
                let st = TiffStructure { header, ifds: first.iter().cloned().collect(), warnings: Vec::new() };
                let flags = super::series::file_flags(&r, &st);
                let first = first.map(|i| {
                    let p = page(&r, &i, 0, flags.0, flags.1, flags.2);
                    (i, p)
                });
                (flags, first)
            };
            m.unmap();
            Ok(Arc::new(Opened { m, header, flags, first, len }))
        }).clone().map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", repr(&self.path.to_string_lossy()))))
    }
}

/// One stored level of one series: what its images read, shared by them.
pub struct Stored {
    /// the series' place in the series the file lists, and the level (0: full size)
    pub raw_series: usize,
    pub level: usize,
    pub(super) pages: Vec<PageRef>,
    pub(super) key: Page,
    pub key_file: u32,
    lead_shape: Vec<u64>,
    /// the page axes' positions in (separate sample, depth, length, width, contig sample)
    page_pos: Vec<usize>,
    sep: u64,
    length: u64,
    /// as stored, and as composed (a BIF layout)
    stored_width: u64,
    width: u64,
    contig: u64,
    seg_rows: u64,
    seg_cols: u64,
    segs_down: u64,
    segs_across: u64,
    tiled: bool,
    pub raw: bool,
    itemsize: u64,
    /// all pages one block from here (series listing only their first IFD)
    contiguous: Option<u64>,
    page_bytes: u64,
    stored_count: usize,
    pub codec: Option<Codec>,
    pub nodata: Nodata,
    layout: Option<TileLayout>,
    /// the full series shape (composed), and its axes' letters
    full_shape: Vec<u64>,
    pub multifile: bool,
    pub kind: &'static str,
    /// files of an OME set's pages (File._member_files)
    pub member_files: Vec<u32>,
    /// the series' own axes and shape (tifffile's), and its sample type
    series_axes: String,
    series_shape: Vec<u64>,
    pub dtype: &'static str,
    /// the key page's JPEGTables (pages without their own use them)
    key_tables: Option<Arc<Vec<u8>>>,
}

impl Stored {
    /// (rows, cols, samples) of segment `i`: tiles whole, the last strip of a plane short.
    fn segment_shape(&self, i: u64) -> (u64, u64, u64) {
        let mut rows = self.seg_rows;
        if !self.tiled {
            let strip = i % self.segs_down.max(1);
            rows = rows.min(self.length.saturating_sub(strip * self.seg_rows));
        }
        (rows, self.seg_cols, self.contig)
    }

    /// The number of the page's axes among the image's (the last ones).
    pub fn page_axes(&self) -> usize {
        self.page_pos.len()
    }

    /// The largest segment's bytes as decoded.
    pub fn segment_bytes(&self) -> u64 {
        self.seg_rows.min(self.length.max(1)) * self.seg_cols * self.contig * self.itemsize
    }
}

/// One image: one view / tile / position of a stored level.
pub struct TImage {
    pub stored: usize,
    /// series axis -> its fixed index (the axes that make images)
    pub fixed: Vec<(usize, u64)>,
    pub axes: String,
    pub shape: Vec<u64>,
    pub dtype: &'static str,
    pub index: Vec<(&'static str, i64)>,
    pub name: String,
    pub own_name: Option<String>,
    pub main_scan: bool,
    /// a Micro-Manager position's label (naming rule 3)
    pub label: Option<String>,
    pub read_unit: Option<Vec<u64>>,
    /// the series' place among the series listed
    pub series_index: usize,
    /// the images of its pyramid (ids into `images`), full size first; empty: none
    pub pyramid: Vec<usize>,
    /// listed among the file's images (resolutions="all" lists every level)
    pub listed: bool,
}

pub struct ImageModel {
    pub format: &'static str,
    /// the slide variant whose rules applied ("svs", "scn", "bif", "qpi", "philips", "")
    pub variant: &'static str,
    pub images: Vec<TImage>,
    pub stores: Vec<Stored>,
    pub warnings: Vec<Warning>,
    /// None: the engine reads every image; Some(why): the older route must
    pub served: Option<String>,
    /// per selected series: its name and Leica SCN name as the rules left them
    pub series_names: Vec<(usize, String, Option<String>)>,
    pub(super) sources: Vec<Source>,
    pub(super) chain: Vec<u64>,
    pub(super) at: HashMap<u64, usize>,
    cache: Mutex<HashMap<(u32, u64), Arc<PageData>>>,
    /// the series kinds of the file (its flags: is_ome, is_imagej, ...)
    pub kinds: Vec<&'static str>,
    /// per selected series (`series_names` order): the series' name after the rules
    pub(super) names: Vec<String>,
    /// per file: the chain's IFD offsets (other files read when first asked)
    chains: Mutex<HashMap<u32, Vec<u64>>>,
}

fn malformed(text: String) -> Error {
    Error::new(ErrorKind::Malformed, text)
}

fn unsupported(text: String) -> Error {
    Error::new(ErrorKind::Unsupported, text)
}

/// Python's repr of a tuple of integers.
fn py_tuple(v: &[u64]) -> String {
    match v.len() {
        1 => format!("({},)", v[0]),
        _ => format!("({})", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")),
    }
}

fn product(v: &[u64]) -> u64 {
    v.iter().product()
}

fn dtype_kind(name: &str) -> char {
    match name {
        "bool" => 'b',
        n if n.starts_with("uint") => 'u',
        n if n.starts_with("int") => 'i',
        n if n.starts_with("float") => 'f',
        n if n.starts_with("complex") => 'c',
        _ => '?',
    }
}

fn itemsize(name: &str) -> u64 {
    match name {
        "bool" | "uint8" | "int8" => 1,
        "uint16" | "int16" | "float16" => 2,
        "uint32" | "int32" | "float32" => 4,
        "uint64" | "int64" | "float64" | "complex64" => 8,
        "complex128" => 16,
        _ => 0,
    }
}

/// The StoredValuesWarning of an MD Gel image of scaled values (`tiff._mdgel_warning`).
pub fn mdgel_warning(where_: &str, square: bool, n: u64, d: u64) -> String {
    if square {
        format!("{where_}: an MD Gel file storing the square roots of its values (MDFileTag 2): read as the \
                 measured values, the stored values squared times ScalePixel {n}/{d}, as float32")
    } else {
        format!("{where_}: an MD Gel file storing its values divided by a scale (MDFileTag 128): read as the \
                 measured values, the stored values times ScalePixel {n}/{d}, as float32")
    }
}

/// The first ImageDescription of an IFD as tifffile decodes it ('' if none).
pub(super) fn description(r: &Reader, ifd: &Ifd) -> String {
    ifd.tags.iter().find(|t| t.code == 270).and_then(|t| r.bytes(t, t.count as usize))
        .and_then(|b| match super::tags::ascii(&b) {
            super::tags::Value::Str(s) => Some(s),
            _ => None,
        }).unwrap_or_default()
}

/// tiff.translate_axes: tifffile series axes -> (array axis letter or None, image index or None) per axis.
#[allow(clippy::type_complexity)]
pub fn translate_axes(axes: &str, lsm: bool, eer: bool, where_: &str, rename: &[(String, String)],
                      positions: bool, shape: &[u64]) -> Result<(Vec<Option<char>>, Vec<Option<&'static str>>)> {
    let mut letters = Vec::new();
    let mut levels: Vec<Option<&'static str>> = Vec::new();
    let mut renamed: Vec<char> = Vec::new();
    for a in axes.to_uppercase().chars() {
        let (level, letter) = match a {
            'X' => (None, Some('x')),
            'Y' => (None, Some('y')),
            'Z' => (None, Some('z')),
            'T' => (None, Some('t')),
            'C' => (None, Some('c')),
            'S' => (None, Some('s')),
            'I' if eer => (None, Some('t')),
            _ => {
                let position = (a == 'P' && lsm) || (a == 'R' && positions);
                let level = if position { "series" } else {
                    match a {
                        'A' => "view",
                        'R' | 'M' | 'J' | 'K' => "tile",
                        'P' => "phase",
                        'H' => "lifetime",
                        'E' => "emission",
                        _ => "sequence",
                    }
                };
                (Some(level), None)
            }
        };
        levels.push(level);
        letters.push(letter);
    }
    for (name, wanted) in rename {
        let found: Vec<usize> = levels.iter().enumerate().filter(|(_, l)| **l == Some(name.as_str())).map(|(p, _)| p).collect();
        let varying: Vec<usize> = found.into_iter().filter(|&p| shape.get(p).copied().unwrap_or(1) > 1).collect();
        if varying.is_empty() {
            continue;
        }
        let w: Vec<char> = wanted.chars().collect();
        if w.len() != varying.len() {
            let n = varying.len();
            let sizes = format!(" (sizes {})", varying.iter().map(|&p| shape[p].to_string()).collect::<Vec<_>>().join(", "));
            let how = if n <= 3 {
                format!("give one letter (t, c or z) per axis, outer first, as in rename={{{}: {}}}, or open",
                        repr(name), repr(&"tcz"[..n]))
            } else {
                "only t, c and z can be given, so open".to_string()
            };
            return Err(unsupported(format!(
                "rename: {where_}: series axes {} have {n} {name} axes{sizes}, and rename={{{}: {}}} gives {} letter{}. \
                 The file does not say what these axes are: {how} the file without rename to keep {} as an index",
                repr(axes), repr(name), repr(wanted), w.len(), if w.len() != 1 { "s" } else { "" }, repr(name))));
        }
        for (p, letter) in varying.into_iter().zip(w) {
            levels[p] = None;
            letters[p] = Some(letter);
            renamed.push(letter);
        }
    }
    let used: Vec<char> = letters.iter().flatten().copied().collect();
    let mut doubled: Vec<char> = used.iter().copied().filter(|x| used.iter().filter(|y| *y == x).count() > 1).collect();
    doubled.sort_unstable();
    doubled.dedup();
    if let Some(&d) = doubled.first() {
        let prefix = if renamed.contains(&d) { "rename: " } else { "" };
        let with = if rename.is_empty() { String::new() } else {
            format!(" (with rename={{{}}})", rename.iter().map(|(k, v)| format!("{}: {}", repr(k), repr(v))).collect::<Vec<_>>().join(", "))
        };
        return Err(unsupported(format!("{prefix}{where_}: series axes {} give axis {} twice{with}", repr(axes), repr(&d.to_string()))));
    }
    Ok((letters, levels))
}

/// What `build` takes from the parsed file.
pub struct Input<'a> {
    pub path: &'a Path,
    pub r: &'a Reader<'a>,
    pub st: &'a TiffStructure,
    /// the chain's pages
    pub pages: &'a [Page],
    pub kinds: &'a [&'static str],
    pub series: &'a [Series],
    pub mm: Option<&'a MmHeader>,
    pub flags: (bool, bool, bool),
    /// read as plain pages (OME, ImageJ and shaped descriptions ignored)
    pub plain: bool,
}

/// The series selected as images, with the index they had among the file's series.
struct Selected {
    raw: usize,
    s: Series,
    scn_name: Option<String>,
    /// per level (0 = the series), its BIF layout
    layouts: Vec<Option<TileLayout>>,
}

impl ImageModel {
    fn source_index(&mut self, name: &str) -> u32 {
        if let Some(k) = self.sources.iter().position(|s| s.name == name) {
            return k as u32;
        }
        let dir = self.sources[0].path.parent().map(Path::to_path_buf).unwrap_or_default();
        self.sources.push(Source::new(dir.join(name)));
        (self.sources.len() - 1) as u32
    }

    /// The model of the TIFF file at `path`, parsed here (a file set's member, opened
    /// without Python): as plain pages (`plain`) or with its own metadata's series.
    /// Unsupported with `fileset::OLDER_ROUTE` when the older route must read it (a
    /// parse that warns, series tifffile raises on or that are not ours yet).
    pub fn open(path: &Path, plain: bool, opts: &Options) -> Result<ImageModel> {
        let older = |why: &str| Error::new(ErrorKind::Unsupported,
                                           format!("{} {}: {why}", super::fileset::OLDER_ROUTE, repr(&opts.path_text)));
        let (st, m) = structure::open_mapped(path)?;
        let r = m.reader(st.header);
        if !st.warnings.is_empty() || st.ifds.is_empty() {
            return Err(older("its structure warns"));
        }
        let flags = super::series::file_flags(&r, &st);
        let pages: Vec<Page> = st.ifds.iter().enumerate().map(|(k, i)| page(&r, i, k, flags.0, flags.1, flags.2)).collect();
        let mm = st.ifds.first().filter(|i| i.tags.iter().any(|t| t.code == 51123)).map(|_| super::kinds::mm_header(&r));
        let skip: Vec<&str> = if plain { vec!["ome", "imagej", "shaped"] } else { Vec::new() };
        let kinds: Vec<&'static str> = super::series::kinds_with(&r, &st, path, &pages, mm.as_ref())
            .into_iter().filter(|k| !skip.contains(k)).collect();
        let (_, found) = super::series::series_with(&r, &st, path, &pages, mm.as_ref(), flags, &skip);
        let Some(found) = found else { return Err(older("its series are not read in Rust")) };
        let inp = Input { path, r: &r, st: &st, pages: &pages, kinds: &kinds, series: &found, mm: mm.as_ref(),
                          flags, plain };
        ImageModel::build(&inp, opts)
    }

    /// (the UUID of the file's own OME-XML, the companion UUID its `BinaryOnly` stub
    /// points to), each None when absent (`companion._own_uuids`).
    pub fn own_uuids(&self) -> (Option<String>, Option<String>) {
        let Ok(o) = self.sources[0].get() else { return (None, None) };
        let Some((ifd, _)) = o.first.as_ref() else { return (None, None) };
        let r = o.m.reader(o.header);
        let text = description(&r, ifd);
        if !text.contains("<OME") {
            return (None, None);
        }
        let Ok(doc) = roxmltree::Document::parse(&text) else { return (None, None) };
        let root = doc.root_element();
        let stub = root.children().find(|e| e.is_element() && e.tag_name().name() == "BinaryOnly");
        (root.attribute("UUID").map(str::to_string), stub.and_then(|s| s.attribute("UUID")).map(str::to_string))
    }

    /// The chain index of each page image `k` reads, in its order (None: not a page of
    /// the opened file's chain), for `File.pages` of plain pages.
    pub fn page_ifds(&self, k: usize) -> Vec<Option<usize>> {
        let im = &self.images[k];
        let st = &self.stores[im.stored];
        let lead = &st.lead_shape;
        st.pages.iter().enumerate().filter(|(p, _)| {
            // the pages of this image: its fixed axes at their values
            let mut rest = *p as u64;
            let mut ok = true;
            for d in (0..lead.len()).rev() {
                let v = rest % lead[d].max(1);
                rest /= lead[d].max(1);
                if let Some((_, f)) = im.fixed.iter().find(|(q, _)| *q == d) {
                    ok &= v == *f;
                }
            }
            ok
        }).map(|(_, rf)| match rf {
            PageRef::Ifd(0, off) => self.at.get(off).copied(),
            _ => None,
        }).collect()
    }

    /// The files the images read from: the opened file first.
    pub fn files(&self) -> Vec<PathBuf> {
        self.sources.iter().map(|s| s.path.clone()).collect()
    }

    /// The page and IFD at `offset` of file `file` (parsed again: the keyframes).
    pub(super) fn page_full(&self, file: u32, offset: u64) -> Result<(Ifd, Page, Arc<Opened>)> {
        let o = self.sources[file as usize].get()?;
        let r = o.m.reader(o.header);
        let ifd = r.ifd(offset)?;
        let index = if file == 0 {
            self.at.get(&offset).copied().unwrap_or(0)
        } else {
            usize::from(o.first.as_ref().is_none_or(|(i, _)| i.offset != offset))
        };
        let p = page(&r, &ifd, index, o.flags.0, o.flags.1, o.flags.2);
        Ok((ifd, p, o.clone()))
    }

    /// The place of the IFD at `offset` in the chain of file `file` (None: not in the
    /// chain, a SubIFD).
    pub(super) fn chain_index(&self, file: u32, offset: u64) -> Option<usize> {
        if file == 0 {
            return self.at.get(&offset).copied();
        }
        let mut chains = self.chains.lock().unwrap();
        let chain = chains.entry(file).or_insert_with(|| {
            structure::open(&self.sources[file as usize].path).map(|st| st.ifds.iter().map(|i| i.offset).collect())
                .unwrap_or_default()
        });
        chain.iter().position(|&o| o == offset)
    }

    /// The keyframe of a page reference: its page, IFD and file.
    fn keyframe(&self, rf: PageRef) -> Result<(Ifd, Page, Arc<Opened>, u32)> {
        match rf {
            PageRef::Ifd(f, off) => {
                let (i, p, o) = self.page_full(f, off)?;
                Ok((i, p, o, f))
            }
            PageRef::NdFrame(f, _) | PageRef::MmFrame(f, _) | PageRef::MmZero(f) | PageRef::First(f) => {
                let o = self.sources[f as usize].get()?;
                let (i, p) = o.first.clone().ok_or_else(|| malformed(format!(
                    "{}: no page", repr(&self.sources[f as usize].path.to_string_lossy()))))?;
                Ok((i, p, o, f))
            }
            PageRef::Missing => Err(malformed("no valid keyframe found in pages".into())),
        }
    }

    fn page_data(&self, rf: PageRef) -> Result<Option<(Arc<PageData>, u32)>> {
        let layout_of = |p: &Page| layout_key(p);
        match rf {
            PageRef::Missing => Ok(None),
            PageRef::Ifd(f, off) => {
                if let Some(d) = self.cache.lock().unwrap().get(&(f, off)) {
                    return Ok(Some((d.clone(), f)));
                }
                let (ifd, p, o) = self.page_full(f, off)?;
                let r = o.m.reader(o.header);
                let d = Arc::new(PageData {
                    jpegtables: super::meta::raw_tag(&r, &ifd, 347).map(Arc::new),
                    layout: layout_of(&p),
                    data_end: data_end(&p.dataoffsets, &p.databytecounts),
                    offsets: p.dataoffsets, counts: p.databytecounts,
                });
                self.cache.lock().unwrap().insert((f, off), d.clone());
                Ok(Some((d, f)))
            }
            PageRef::First(f) => {
                let o = self.sources[f as usize].get()?;
                let Some((ifd, p)) = &o.first else { return Ok(None) };
                self.page_data(PageRef::Ifd(f, ifd.offset)).map(|d| d.or(Some((Arc::new(PageData {
                    offsets: p.dataoffsets.clone(), counts: p.databytecounts.clone(), jpegtables: None,
                    layout: layout_of(p), data_end: data_end(&p.dataoffsets, &p.databytecounts) }), f))))
            }
            PageRef::NdFrame(f, _) | PageRef::MmFrame(f, _) | PageRef::MmZero(f) => {
                let o = self.sources[f as usize].get()?;
                let Some((_, key)) = &o.first else { return Ok(None) };
                let (offsets, counts) = match rf {
                    PageRef::NdFrame(_, at) => (vec![at], key.databytecounts.clone()),
                    PageRef::MmFrame(_, at) => (vec![at + 162], key.databytecounts.clone()),
                    _ => (vec![0], vec![0]),
                };
                Ok(Some((Arc::new(PageData { data_end: data_end(&offsets, &counts), offsets, counts, jpegtables: None,
                                             layout: layout_of(key) }), f)))
            }
        }
    }
}

fn data_end(offsets: &[u64], counts: &[u64]) -> u64 {
    offsets.iter().zip(counts).filter(|(_, &c)| c > 0).map(|(&o, &c)| o.saturating_add(c)).max().unwrap_or(0)
}

/// tiff.predictor: uncompressed data has none, whatever the tag says.
fn predictor(p: &Page) -> u64 {
    if p.compression == 1 { 1 } else { p.predictor }
}

/// tiff._layout: how a page stores its pixels, as text (for the check and the message).
fn layout_key(p: &Page) -> String {
    let tiled = p.tilewidth > 0;
    let seg = if tiled { format!("({}, {})", p.tilelength, p.tilewidth) } else { p.rowsperstrip.to_string() };
    let bits = if p.bitspersample.iter().all(|&b| b == p.bitspersample[0]) { p.bitspersample[0].to_string() } else { py_tuple(&p.bitspersample) };
    format!("({}, {}, {}, {}, {}, {}, {}, {}, {})", p.compression, predictor(p), if tiled { "True" } else { "False" }, seg,
            repr(p.dtype.unwrap_or("None")), p.samplesperpixel, p.planarconfig, bits, p.fillorder)
}

/// tiff.own_codec: micro-reader's decoder of the page's segments, or None (tifffile's).
fn own_codec(p: &Page, eer: bool, turbo: bool) -> Option<&'static str> {
    let dtype = p.dtype?;
    let kind = dtype_kind(dtype);
    let item = itemsize(dtype);
    if kind == 'c' || !p.bitspersample.iter().all(|&b| b == p.bitspersample[0]) {
        return None;
    }
    let bits = p.bitspersample[0];
    let (c, pred) = (p.compression, predictor(p));
    let byte = match c {
        1 => Some("none"),
        5 => Some("lzw"),
        8 | 32946 => Some("zlib"),
        32773 => Some("packbits"),
        34925 => Some("lzma"),
        34926 | 50000 => Some("zstd"),
        _ => None,
    };
    if let Some(b) = byte {
        if p.is_subsampled() || !matches!(pred, 1..=3) {
            return None;
        }
        if bits != 8 * item && (!matches!(kind, 'u' | 'b') || pred != 1 || bits > 32) {
            return None;
        }
        if (pred == 2 && !matches!(kind, 'i' | 'u')) || (pred == 3 && kind != 'f') {
            return None;
        }
        return Some(b);
    }
    if p.fillorder != 1 {
        return None;
    }
    if matches!(c, 65000..=65002) {
        return (eer && p.planarconfig == 1 && p.samplesperpixel == 1 && matches!(kind, 'b' | 'u') && matches!(item, 1 | 2 | 4))
            .then_some("eer");
    }
    let image = match c {
        7 | 33007 | 34892 => Some("jpeg"),
        33003..=33005 | 34712 => Some("jpeg2k"),
        34927 | 50001 => Some("webp"),
        50002 | 52546 => Some("jxl"),
        34933 => Some("png"),
        _ => None,
    };
    let codec = image?;
    if pred != 1 || p.planarconfig != 1 {
        return None;
    }
    if kind != 'u' || item > 2 {
        return None;
    }
    if codec == "jpeg" && p.jpegheader.as_ref().is_some_and(|h| !h.is_empty()) {
        return turbo.then_some("jpeg");
    }
    if codec != "jpeg" && p.is_subsampled() {
        return None;
    }
    Some(codec)
}

/// tiff.jpeg_colour: how the page's JPEG segments store colour.
fn jpeg_colour(p: &Page, jfif: bool) -> &'static str {
    if !p.extrasamples.is_empty() {
        "auto"
    } else if p.photometric == 6 {
        "ycbcr"
    } else if p.photometric == 2 && !jfif {
        "rgb"
    } else {
        "auto"
    }
}

/// tifffile's TiffPage.is_jfif: the first JPEG segment carries a JFIF marker.
fn is_jfif(o: &Opened, p: &Page) -> bool {
    if !matches!(p.compression, 6 | 7 | 34892 | 33007) || p.dataoffsets.first().is_none_or(|&x| x == 0)
        || p.databytecounts.first().is_none_or(|&n| n < 11) {
        return false;
    }
    let r = o.m.reader(o.header);
    r.read_at(p.dataoffsets[0] + 6, 4).is_ok_and(|b| b == b"JFIF")
}

/// tifffile's GDAL_NODATA value, castable to the page's type (0 otherwise).
fn nodata(r: &Reader, ifd: &Ifd, dtype: &str) -> Nodata {
    let Some(text) = super::meta::ascii_tag(r, ifd, 42113) else { return Nodata::Int(0) };
    let text = text.replace(',', ".");
    match dtype_kind(dtype) {
        'f' => crate::value::py_float(&text).map(Nodata::Float).unwrap_or(Nodata::Int(0)),
        'u' | 'i' | 'b' => {
            let Some(v) = crate::value::py_int(&text) else { return Nodata::Int(0) };
            let bits = 8 * itemsize(dtype) as u32;
            let ok = match dtype_kind(dtype) {
                'u' => v >= 0 && (bits >= 64 || v < (1i64 << bits)),
                'i' => bits >= 64 || (v >= -(1i64 << (bits - 1)) && v < (1i64 << (bits - 1))),
                _ => v == 0 || v == 1,
            };
            if ok { Nodata::Int(v) } else { Nodata::Int(0) }
        }
        _ => Nodata::Int(0),
    }
}

fn mv_int(v: Option<&MV>, default: i64) -> Option<i64> {
    match v {
        None => Some(default),
        Some(MV::Int(i)) => Some(*i),
        Some(MV::UInt(u)) => i64::try_from(*u).ok(),
        Some(MV::Float(f)) if f.is_finite() => Some(f.trunc() as i64),
        Some(MV::Bool(b)) => Some(*b as i64),
        Some(MV::Str(s)) => crate::value::py_int(s),
        _ => None,
    }
}

/// The Micro-Manager Summary's position labels (micromanager._labels): the position
/// list's labels when it lists them all, else `Pos<k>`.
fn mm_labels(summary: Option<&MV>) -> Vec<String> {
    let n = match summary.and_then(|s| s.get("Positions")) {
        Some(MV::Int(i)) if *i > 0 => *i as usize,
        _ => 0,
    }.max(1);
    let truthy = |v: &MV| !matches!(v, MV::None | MV::Bool(false) | MV::Int(0))
        && !matches!(v, MV::Str(s) if s.is_empty()) && !matches!(v, MV::List(l) if l.is_empty())
        && !matches!(v, MV::Dict(d) if d.is_empty()) && !matches!(v, MV::Float(f) if *f == 0.0);
    for key in ["InitialPositionList", "StagePositions"] {
        if let Some(MV::List(listed)) = summary.and_then(|s| s.get(key)) {
            if listed.len() == n {
                let labels: Vec<Option<String>> = listed.iter().map(|p| {
                    let v = match p.get("Label") {
                        Some(v) if truthy(v) => Some(v),
                        _ => p.get("label"),
                    };
                    match v {
                        Some(MV::Str(s)) if !s.is_empty() => Some(s.clone()),
                        _ => None,
                    }
                }).collect();
                if labels.iter().all(Option::is_some) {
                    return labels.into_iter().flatten().collect();
                }
            }
        }
    }
    (0..n).map(|k| format!("Pos{k}")).collect()
}

/// A Python dict of an image index as repr shows it.
fn index_repr(index: &[(&'static str, i64)]) -> String {
    format!("{{{}}}", index.iter().map(|(k, v)| format!("{}: {v}", repr(k))).collect::<Vec<_>>().join(", "))
}

impl ImageModel {
    /// The images of the file (`series`, from `series_with`).
    pub fn build(inp: &Input, opts: &Options) -> Result<ImageModel> {
        let name = inp.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let base = repr(&name);
        let mut model = ImageModel {
            format: "tiff", variant: "", images: Vec::new(), stores: Vec::new(), warnings: Vec::new(), served: None,
            series_names: Vec::new(), sources: vec![Source::new(inp.path.to_path_buf())],
            chain: inp.st.ifds.iter().map(|i| i.offset).collect(),
            at: inp.st.ifds.iter().enumerate().map(|(k, i)| (i.offset, k)).collect(),
            cache: Mutex::new(HashMap::new()),
            kinds: inp.kinds.to_vec(), names: Vec::new(), chains: Mutex::new(HashMap::new()),
        };
        let path_text = repr(&opts.path_text);
        // -- tiff._check_complete
        let size = inp.r.len;
        let Some(last) = inp.st.ifds.last() else {
            return Err(malformed(format!("{path_text}: no page can be read (truncated file?)")));
        };
        if last.next >= size {
            return Err(malformed(format!("{path_text}: page {} is past the end of the file (byte {} of {size}): truncated file?",
                                         inp.st.ifds.len(), last.next)));
        }
        let has = |k: &str| inp.kinds.contains(&k);
        let first = &inp.pages[0];
        let first_ifd = &inp.st.ifds[0];
        // -- refusals by content (tiff._open)
        let first_desc = description(inp.r, first_ifd);
        // plain pages (tiff.pages_file: a file set's member, whose index file says what each
        // page is) take none of the rules below: no refusal by content, no series selection
        if !inp.plain && first_desc.starts_with("[ImarisDataSet]") && first.subfiletype & 1 == 1 {
            return Err(unsupported(format!(
                "{path_text}: Imaris 3 file (a TIFF with an '[ImarisDataSet]' description) is not supported yet; Imaris 5 files (HDF5) are")));
        }
        let flex = name.to_lowercase().ends_with(".flex");
        if !inp.plain && first_ifd.tags.iter().any(|t| t.code == 65200) && (flex || inp.pages.len() > 1) {
            return Err(unsupported(format!(
                "{path_text}: PerkinElmer Opera Flex file (a TIFF with a FlexXML tag): the flex backend reads it as a plate \
                 when it is named .flex (micro_reader.open(path, backend='flex'))")));
        }
        // -- File.format and the slide variant
        let sem = first_ifd.tags.iter().any(|t| t.code == 34118);
        model.format = [("ome", "ome-tiff"), ("imagej", "imagej"), ("lsm", "lsm"), ("stk", "stk"), ("eer", "eer"),
                        ("svs", "svs"), ("ndpi", "ndpi"), ("scn", "scn"), ("bif", "bif"), ("qpi", "qptiff"),
                        ("philips", "philips"), ("ndtiff", "ndtiff"), ("mmstack", "micromanager"),
                        ("scanimage", "scanimage")].iter().find(|(k, _)| has(k)).map(|(_, f)| *f)
            .unwrap_or(if sem { "zeiss-sem" } else if inp.st.header.big { "bigtiff" } else { "tiff" });
        model.variant = ["svs", "scn", "bif", "qpi", "philips"].into_iter().find(|k| has(k)).unwrap_or("");
        // the Philips page sizes the series correct (levels padded to whole tiles)
        let fixes: HashMap<u64, super::vendors::PageFix> = if has("philips") {
            super::vendors::philips(inp.r, inp.st, inp.pages).ok().flatten().map(|(_, f)| f.into_iter().map(|x| (x.offset, x)).collect())
                .unwrap_or_default()
        } else {
            HashMap::new()
        };
        // -- the series selected (tiff._imagej_stopped_early, LSM previews, _tiff_variants.select)
        let mut series: Vec<(usize, Series)> = inp.series.iter().cloned().enumerate().collect();
        if has("imagej") && !inp.plain {
            if let Some(rebuilt) = imagej_stopped_early(inp, &series) {
                series = vec![(0, rebuilt)];
            }
        }
        if has("lsm") && !inp.plain {
            series.retain(|(_, s)| !s.reduced);
        }
        let mut selected = if inp.plain {
            series.into_iter().map(|(raw, s)| {
                let n = 1 + s.levels.len();
                Selected { raw, s, scn_name: None, layouts: vec![None; n] }
            }).collect()
        } else {
            model.select(inp, series, &base)?
        };
        if selected.is_empty() {
            return Err(malformed(format!("{path_text} contains no image series")));
        }
        model.series_names = selected.iter().map(|x| (x.raw, x.s.name.clone(), x.scn_name.clone())).collect();
        model.names = selected.iter().map(|x| x.s.name.clone()).collect();
        for sel in &selected {
            model.check_extent(inp, &sel.s)?;
        }
        // -- the file metadata the images need
        let mm_summary = if first_ifd.tags.iter().any(|t| t.code == 51123) {
            let m = match inp.mm {
                Some(h) => super::kinds::micromanager_metadata_of(inp.r, h.clone()),
                None => super::kinds::micromanager_metadata(inp.r),
            };
            m.get("Summary").cloned()
        } else {
            None
        };
        let frame_rate = if has("scanimage") { scanimage_frame_rate(inp) } else { None };
        // -- the stored levels and their images (tiff._images)
        let mut plans = Vec::new();
        let mut index_levels: Vec<&'static str> = Vec::new();
        for (i, sel) in selected.iter().enumerate() {
            let s = &sel.s;
            let where_ = format!("{base} series {i}");
            // tiff._images: I is time in an EER keyframe's series
            let eer = model.series_keyframe(inp, s).is_ok_and(|(ifd, _, o, _)| super::series::is_eer(&o.m.reader(o.header), &ifd));
            let (mut letters, frame) = translate_axes(&s.axes, has("lsm"), eer, &where_, &opts.rename,
                                                      matches!(s.kind, "mmstack" | "ndtiff"), &s.shape)?;
            let mut by_level: Vec<(&'static str, Vec<usize>)> = Vec::new();
            for (pos, level) in frame.iter().enumerate() {
                if let Some(level) = level {
                    if s.shape[pos] > 1 {
                        match by_level.iter_mut().find(|(l, _)| l == level) {
                            Some((_, v)) => v.push(pos),
                            None => by_level.push((level, vec![pos])),
                        }
                    }
                }
            }
            for (level, _) in &by_level {
                if *level != "series" && !index_levels.contains(level) {
                    index_levels.push(level);
                }
            }
            if frame_rate.is_some() && !letters.contains(&Some('t')) {
                letters = letters.into_iter().map(|l| if l == Some('z') { Some('t') } else { l }).collect();
            }
            let filled = product(&s.shape[..s.shape.len().saturating_sub(2)]);
            if has("scanimage") && (filled as usize) < inp.pages.len() {
                model.warnings.push(Warning { kind: "missing", text: format!(
                    "{path_text}: the file holds {} pages, of which {filled} fill its shape (an acquisition stopped early?): \
                     the last ones are not read", inp.pages.len()) });
            }
            plans.push((letters, frame, by_level));
        }
        let levels: Vec<&'static str> = OTHER_INDICES.into_iter().filter(|l| index_levels.contains(l)).collect();
        if opts.mosaic && levels.contains(&"tile") {
            return Err(unsupported(format!(
                "{path_text}: tiles='mosaic': micro-reader does not compose TIFF tiles (each tile is its own image)")));
        }
        let mut first_series = 0i64;
        let mut images: Vec<TImage> = Vec::new();
        for (n, (sel, (letters, frame, by_level))) in selected.iter_mut().zip(plans).enumerate() {
            let s = &sel.s;
            let positions: Vec<usize> = (0..frame.len()).filter(|&p| frame[p].is_some()).collect();
            let varying: Vec<usize> = positions.iter().copied().filter(|&p| s.shape[p] > 1).collect();
            let series_pos: Vec<usize> = by_level.iter().find(|(l, _)| *l == "series").map(|(_, v)| v.clone()).unwrap_or_default();
            let series_here: i64 = series_pos.iter().map(|&p| s.shape[p] as i64).product();
            let labels = if s.kind == "mmstack" && series_here > 1 { Some(mm_labels(mm_summary.as_ref())) } else { None };
            let ravel = |fixed: &[(usize, u64)], at: &[usize]| -> i64 {
                let mut flat = 0i64;
                for &p in at {
                    let v = fixed.iter().find(|(q, _)| *q == p).map(|(_, v)| *v).unwrap_or(0);
                    flat = flat * s.shape[p] as i64 + v as i64;
                }
                flat
            };
            // the stored levels of this series: the series, then lower levels of the same axes
            let mut lower: Vec<usize> = Vec::new();
            for (k, lv) in s.levels.iter().enumerate() {
                if lv.shape.len() == s.shape.len() && lv.axes == s.axes {
                    lower.push(k + 1);
                }
            }
            let mut stored_ids: Vec<Option<usize>> = vec![None; 1 + lower.len()];
            let total: u64 = varying.iter().map(|&p| s.shape[p]).product();
            for v in 0..total {
                let mut rest = v;
                let mut fixed: Vec<(usize, u64)> = positions.iter().map(|&p| (p, 0)).collect();
                for &p in varying.iter().rev() {
                    let val = rest % s.shape[p];
                    rest /= s.shape[p];
                    fixed.iter_mut().find(|(q, _)| *q == p).unwrap().1 = val;
                }
                let mut key: Vec<(&'static str, i64)> = vec![("series", first_series + ravel(&fixed, &series_pos))];
                for level in &levels {
                    let at = by_level.iter().find(|(l, _)| l == level).map(|(_, v)| v.clone()).unwrap_or_default();
                    key.push((level, ravel(&fixed, &at)));
                }
                if opts.all_levels {
                    key.push(("resolution", 0));
                }
                let position = ravel(&fixed, &series_pos);
                let mut pyramid = Vec::new();
                for (k, lv) in std::iter::once(0usize).chain(lower.iter().copied()).enumerate() {
                    let stored = match stored_ids[k] {
                        Some(id) => id,
                        None => {
                            let level_series = if lv == 0 { s.clone() } else { s.levels[lv - 1].clone() };
                            let id = model.stored(inp, opts, sel.raw, lv, &level_series, sel.layouts.get(lv).cloned().flatten(),
                                                  images.len(), &base, &fixes)?;
                            stored_ids[k] = Some(id);
                            id
                        }
                    };
                    let mut index = key.clone();
                    if k > 0 {
                        if let Some(r) = index.iter_mut().find(|(n, _)| *n == "resolution") {
                            r.1 = k as i64;
                        } else {
                            index.push(("resolution", k as i64));
                        }
                    }
                    let level_series = if lv == 0 { s } else { &s.levels[lv - 1] };
                    let image = model.image(stored, &level_series.name, level_series.kind, &letters, &fixed, index, images.len(), &base)?;
                    let mut image = image;
                    image.series_index = n;
                    image.listed = k == 0 || opts.all_levels;
                    if k == 0 {
                        if let Some(l) = labels.as_ref().and_then(|l| l.get(position as usize)) {
                            image.label = Some(l.clone());
                        }
                    }
                    pyramid.push(images.len());
                    images.push(image);
                }
                if pyramid.len() > 1 {
                    for &id in &pyramid {
                        images[id].pyramid = pyramid.clone();
                    }
                }
            }
            first_series += series_here;
        }
        // -- Micro-Manager / NDTiff positions without planes (tiff._without_missing)
        let images = model.without_missing(images, mm_summary.as_ref(), &path_text);
        // -- the listed images in index order (stable), then the levels not listed
        let mut order: Vec<usize> = (0..images.len()).filter(|&i| images[i].listed).collect();
        order.sort_by_key(|&i| images[i].index.iter().map(|(_, v)| *v).collect::<Vec<i64>>());
        order.extend((0..images.len()).filter(|&i| !images[i].listed));
        let mut new_id = vec![0usize; images.len()];
        for (k, &old) in order.iter().enumerate() {
            new_id[old] = k;
        }
        let mut slots: Vec<Option<TImage>> = images.into_iter().map(Some).collect();
        let mut out = Vec::with_capacity(slots.len());
        for &old in &order {
            let mut im = slots[old].take().unwrap();
            im.pyramid = im.pyramid.iter().map(|&p| new_id[p]).collect();
            out.push(im);
        }
        model.images = out;
        // -- what the engine cannot read yet: the older route reads the file
        for st in &model.stores {
            if st.codec.is_none() {
                model.served = Some(format!("segments the read engine does not decode ({})", layout_key(&st.key)));
                break;
            }
        }
        Ok(model)
    }

    /// _tiff_variants.select: the series as micro-reader lists them, the BIF layouts.
    fn select(&mut self, inp: &Input, series: Vec<(usize, Series)>, base: &str) -> Result<Vec<Selected>> {
        let variant = self.variant;
        let scn = if variant == "scn" { slides::scn_macros(&description(inp.r, &inp.st.ifds[0])) } else { Vec::new() };
        let mut kept = Vec::new();
        for (raw, mut s) in series {
            let name = s.name.clone();
            let mut scn_name = None;
            match variant {
                "" => {}
                "scn" => {
                    scn_name = Some(name.clone());
                    if let Some((_, m)) = scn.iter().find(|(k, _)| *k == name) {
                        s.name = m.clone();
                    }
                }
                "bif" => {
                    let key = self.series_keyframe(inp, &s)?;
                    let desc = description(&key.2.m.reader(key.2.header), &key.0);
                    if desc.trim() == "Thumbnail" {
                        s.name = "thumbnail".into();
                    } else if name == "Label" || name == "Overview" {
                        s.name = "macro".into();
                    } else if name == "Thumbnail" || name == "Probability" {
                        s.name = "probability".into();
                    }
                }
                _ => match name.as_str() {
                    "Thumbnail" if variant == "svs" => continue,
                    "Thumbnail" => s.name = "thumbnail".into(),
                    "Label" => s.name = "label".into(),
                    "Macro" => s.name = "macro".into(),
                    _ => {}
                },
            }
            let n = 1 + s.levels.len();
            kept.push(Selected { raw, s, scn_name, layouts: vec![None; n] });
        }
        if variant == "bif" {
            if let Some(sel) = kept.iter_mut().find(|x| x.s.name == "Baseline") {
                let (ifd, key, o, _) = self.series_keyframe(inp, &sel.s)?;
                let r = o.m.reader(o.header);
                let xmp = super::meta::raw_tag(&r, &ifd, 700).map(|b| slides::xmp_text(&b));
                let mut widths = vec![key.imagewidth as i64];
                let mut descs = vec![description(&r, &ifd)];
                for lv in &sel.s.levels {
                    let (li, lk, lo, _) = self.series_keyframe(inp, lv)?;
                    widths.push(lk.imagewidth as i64);
                    descs.push(description(&lo.m.reader(lo.header), &li));
                }
                let where_ = repr(&self.sources[0].name);
                let _ = base;
                if let Some(layouts) = slides::bif_layouts(xmp.as_deref(), (key.tilelength as i64, key.tilewidth as i64),
                                                           (key.imagelength as i64, key.imagewidth as i64), &widths, &descs, &where_)? {
                    sel.layouts = layouts.into_iter().map(Some).collect();
                }
            }
        }
        Ok(kept)
    }

    /// The page references of a series and the place of its keyframe.
    fn page_refs(&mut self, inp: &Input, s: &Series) -> (Vec<PageRef>, Vec<bool>, usize) {
        let offsets: Vec<Option<u64>> = if s.first_only { s.pages[..s.pages.len().min(1)].to_vec() } else { s.pages.clone() };
        let main = self.sources[0].name.clone();
        let mut refs = Vec::with_capacity(offsets.len());
        let mut present = Vec::with_capacity(offsets.len());
        let frames = &s.frames;
        for (k, off) in offsets.iter().enumerate() {
            let fr = frames.get(k).cloned().flatten();
            let rf = if s.kind == "ndtiff" {
                match fr {
                    None => PageRef::Missing,
                    Some((name, data)) => {
                        let f = self.source_index(&name);
                        match off {
                            Some(o) if *o != 0 => PageRef::Ifd(f, *o),
                            _ => PageRef::NdFrame(f, data),
                        }
                    }
                }
            } else if s.kind == "mmstack" {
                let f = match &fr {
                    Some((name, _)) if !frames.is_empty() => self.source_index(name),
                    _ => 0,
                };
                match off {
                    None => PageRef::Missing,
                    Some(o) => {
                        let first_off = if f == 0 { inp.st.ifds.first().map(|i| i.offset) } else {
                            self.sources[f as usize].get().ok().and_then(|x| x.first.as_ref().map(|(i, _)| i.offset))
                        };
                        if Some(*o) == first_off {
                            PageRef::First(f)
                        } else if *o > 0 {
                            PageRef::MmFrame(f, *o)
                        } else {
                            PageRef::MmZero(f)
                        }
                    }
                }
            } else if !frames.is_empty() {
                match (off, fr) {
                    (Some(o), Some((name, _))) => {
                        let f = self.source_index(&name);
                        PageRef::Ifd(f, *o)
                    }
                    _ => PageRef::Missing,
                }
            } else {
                match off {
                    None => PageRef::Missing,
                    Some(o) => PageRef::Ifd(0, *o),
                }
            };
            present.push(!matches!(rf, PageRef::Missing));
            refs.push(rf);
        }
        // the keyframe: the first page there in this file, else the first page there
        let mut key = None;
        for (k, &here) in present.iter().enumerate() {
            if !here {
                continue;
            }
            let name = match frames.get(k).cloned().flatten() {
                None => main.clone(),
                Some((n, _)) => n,
            };
            if name == main {
                key = Some(k);
                break;
            }
            if key.is_none() {
                key = Some(k);
            }
        }
        (refs, present, key.unwrap_or(usize::MAX))
    }

    fn series_keyframe(&mut self, inp: &Input, s: &Series) -> Result<(Ifd, Page, Arc<Opened>, u32)> {
        let (refs, _, key) = self.page_refs(inp, s);
        let rf = refs.get(key).copied().unwrap_or(PageRef::Missing);
        self.keyframe(rf)
    }

    /// One stored level (tiff._TiffImage's checks and page index).
    #[allow(clippy::too_many_arguments)]
    fn stored(&mut self, inp: &Input, opts: &Options, raw_series: usize, level: usize, s: &Series, layout: Option<TileLayout>,
              image_number: usize, base: &str, fixes: &HashMap<u64, super::vendors::PageFix>) -> Result<usize> {
        let where_ = format!("{base} series {image_number}");
        let (refs, _present, key_at) = self.page_refs(inp, s);
        let (key_ifd, mut key, key_o, key_file) = self.keyframe(refs.get(key_at).copied().unwrap_or(PageRef::Missing))?;
        if let Some(f) = fixes.get(&key.offset).filter(|_| key_file == 0) {
            key.imagewidth = f.imagewidth;
            key.imagelength = f.imagelength;
            key.shape = f.shape.clone();
            key.shaped = f.shaped;
        }
        let names: Vec<&String> = {
            let mut v: Vec<&String> = s.frames.iter().flatten().map(|(n, _)| n).collect();
            v.sort();
            v.dedup();
            v
        };
        let multifile = names.len() > 1 || (names.len() == 1 && *names[0] != self.sources[0].name);
        if multifile && (key.compression != 1 || key.tilewidth > 0) {
            return Err(unsupported(format!("{where_}: compressed or tiled series spread over several files")));
        }
        let Some(kdtype) = key.dtype else {
            let bits = if key.bitspersample.iter().all(|&b| b == key.bitspersample[0]) { key.bitspersample[0].to_string() } else { py_tuple(&key.bitspersample) };
            return Err(unsupported(format!("{where_}: data type not supported (SampleFormat {}, {bits}-bit)", key.sampleformat)));
        };
        if key.samplesperpixel > 1 && !matches!(key.planarconfig, 1 | 2) {
            return Err(unsupported(format!("{where_}: PlanarConfiguration {} not supported", key.planarconfig)));
        }
        if key.shaped[1] != 1 {
            return Err(unsupported(format!("{where_}: volumetric pages (ImageDepth)")));
        }
        let mut page_axes = key.axes;
        let mut page_shape = key.shape.clone();
        if !matches!(page_axes, "YX" | "YXS" | "SYX") {
            return Err(unsupported(format!("{where_}: page axes {}", repr(page_axes))));
        }
        let mut shape = s.shape.clone();
        if page_axes == "YXS" && page_shape.last() == Some(&1) && shape.len() >= 2
            && shape[shape.len() - 2..] == page_shape[..2] && !s.axes.ends_with('S') {
            page_axes = "YX";
            page_shape.truncate(2);
        }
        let k = page_shape.len();
        if shape.len() < k || shape[shape.len() - k..] != page_shape[..] {
            return Err(unsupported(format!("{where_}: pages ({} {}) do not map onto the trailing axes of the series ({} {})",
                                           key.axes, py_tuple(&key.shape), s.axes, py_tuple(&s.shape))));
        }
        if let Some(l) = &layout {
            let x = shape.len() - k + page_axes.find('X').unwrap();
            shape[x] = l.width as u64;
            if let Some(h) = l.height {
                let y = shape.len() - k + page_axes.find('Y').unwrap();
                shape[y] = h as u64;
            }
        }
        let lead_shape = shape[..shape.len() - k].to_vec();
        let page_pos: Vec<usize> = match page_axes { "YX" => vec![2, 3], "YXS" => vec![2, 3, 4], _ => vec![0, 2, 3] };
        let [sep, _, length, width, contig] = key.shaped;
        let item = itemsize(kdtype);
        let bits = key.bitspersample[0];
        // MD Gel's scaled values (MR-18): decoded, then given as the measured values
        let mdgel = if s.kind == "mdgel" && s.dtype == Some("float32") && kdtype != "float32" {
            super::rare::mdgel_values(inp.r, inp.st).ok().flatten()
        } else {
            None
        };
        if let Some((square, n, d)) = mdgel {
            self.warnings.push(Warning { kind: "stored", text: mdgel_warning(&where_, square, n, d) });
        }
        let raw = key.compression == 1 && key.fillorder == 1 && !key.is_subsampled() && key.sampleformat != 5
            && key.bitspersample.iter().all(|&b| b == bits) && bits == 8 * item && mdgel.is_none();
        let tiled = key.tilewidth > 0;
        let (seg_rows, seg_cols) = if tiled { (key.tilelength, key.tilewidth) } else {
            (if key.rowsperstrip > 0 { key.rowsperstrip } else { length }, width)
        };
        let segs_down = length.div_ceil(seg_rows.max(1));
        let segs_across = width.div_ceil(seg_cols.max(1));
        let r = key_o.m.reader(key_o.header);
        let mut nd = nodata(&r, &key_ifd, kdtype);
        let composed_width = match &layout {
            Some(l) => {
                if let Some(f) = l.fill {
                    nd = Nodata::Int(f);
                }
                l.width as u64
            }
            None => width,
        };
        // the pages: their count as tifffile's series counts them
        let n = refs.len();
        let stored_count = if !s.truncated && n == 1 {
            let ps = product(&key.shape);
            product(&s.shape).checked_div(ps).map_or(n, |x| x as usize)
        } else {
            n
        };
        let mut pages = refs.clone();
        if n == 1 && stored_count > 1 {
            // the chain's pages after the one stored (tifffile serves them)
            if let PageRef::Ifd(0, off) = refs[0] {
                if let Some(&k0) = self.at.get(&off) {
                    pages = (0..stored_count).map(|j| self.chain.get(k0 + j).map(|&o| PageRef::Ifd(0, o)).unwrap_or(PageRef::Missing)).collect();
                }
            }
        }
        let npages = product(&lead_shape);
        let page_bytes = product(&key.shaped) * item;
        let mut contiguous = None;
        let mut stored_count = stored_count;
        if npages > stored_count as u64 {
            match (raw, self.dataoffset(inp, s, &refs, &key, item)) {
                (true, Some(off)) => {
                    let file_size = self.sources[0].get()?.len;
                    if file_size < off + npages * page_bytes {
                        return Err(malformed(format!("{where_}: truncated file")));
                    }
                    contiguous = Some(off);
                    stored_count = npages as usize;
                }
                _ => {
                    if self.stores.iter().all(|st| st.raw_series != raw_series || st.level != level) {
                        self.warnings.push(Warning { kind: "missing", text: format!(
                            "{where_}: the file holds {stored_count} of the {npages} planes its metadata names (an acquisition stopped early?): \
                             the other {} read as zeros", npages - stored_count as u64) });
                    }
                }
            }
        }
        // the engine's codec
        let big = !key_o.header.little && item > 1;
        let eer = super::series::is_eer(&r, &key_ifd);
        let codec = if raw {
            Some(Codec { kind: "raw", itemsize: item as usize, samples: contig as usize, predictor: 1, big_endian: big,
                         colour: "auto", jpeg_header: false, gap: SEPARATE_READ_BYTES, bits: 0, reverse_bits: false,
                         eer: (7, 2, 2), scaled: None })
        } else {
            let own = own_codec(&key, eer, opts.turbo);
            let byte = matches!(own, Some("none" | "lzw" | "zlib" | "packbits" | "lzma" | "zstd"));
            match own {
                // own_codec allows packed samples and FillOrder 2 for byte codecs only;
                // the engine unpacks and reverses them (MR56 stage 3)
                Some(c) if c != "eer" && mdgel.is_some() && byte && bits == 8 * item => {
                    let (square, n, d) = mdgel.unwrap();
                    Some(Codec { kind: c, itemsize: 4, samples: contig as usize, predictor: predictor(&key) as u8,
                                 big_endian: big, colour: "auto", jpeg_header: false, gap: SEPARATE_READ_BYTES, bits: 0,
                                 reverse_bits: key.fillorder == 2, eer: (7, 2, 2),
                                 scaled: Some((item as usize, kdtype.starts_with("int"), square, n as f64 / d as f64)) })
                }
                Some(c) if c != "eer" && mdgel.is_none() => {
                    let jpeg = c == "jpeg";
                    Some(Codec { kind: c, itemsize: item as usize, samples: contig as usize,
                                 predictor: if byte { predictor(&key) as u8 } else { 1 }, big_endian: big,
                                 colour: if jpeg { jpeg_colour(&key, is_jfif(&key_o, &key)) } else { "auto" },
                                 jpeg_header: jpeg && key.jpegheader.as_ref().is_some_and(|h| !h.is_empty()), gap: SEPARATE_READ_BYTES,
                                 bits: if byte && bits != 8 * item { bits as u32 } else { 0 },
                                 reverse_bits: byte && key.fillorder == 2, eer: (7, 2, 2), scaled: None })
                }
                // EER (MR56 stage 5): the bits as `tiff.eer_parameters` reads them
                Some("eer") => {
                    let tag = |code: u16, default: u32| key_ifd.tags.iter().find(|t| t.code == code)
                        .and_then(|t| r.uints(t).ok()).and_then(|v| v.first().copied()).map_or(default, |v| v as u32);
                    let bits = match key.compression {
                        65002 => (tag(65007, 7), tag(65008, 2), tag(65009, 2)),
                        65000 => (8, 2, 2),
                        _ => (7, 2, 2),
                    };
                    Some(Codec { kind: "eer", itemsize: item as usize, samples: 1, predictor: 1, big_endian: false,
                                 colour: "auto", jpeg_header: false, gap: SEPARATE_READ_BYTES, bits: 0,
                                 reverse_bits: false, eer: bits, scaled: None })
                }
                _ => None,
            }
        };
        // an OME set's files (its pages in other files)
        let member_files: Vec<u32> = if multifile && s.kind != "mmstack" {
            let mut v: Vec<u32> = pages.iter().filter_map(|p| match p {
                PageRef::Ifd(f, _) | PageRef::NdFrame(f, _) | PageRef::MmFrame(f, _) | PageRef::MmZero(f) | PageRef::First(f) => Some(*f),
                PageRef::Missing => None,
            }).collect();
            v.sort_unstable();
            v.dedup();
            v
        } else {
            Vec::new()
        };
        let key_tables = super::meta::raw_tag(&r, &key_ifd, 347).map(Arc::new);
        let stored = Stored {
            raw_series, level, pages, key, key_file, lead_shape, page_pos, sep, length, stored_width: width,
            width: composed_width, contig, seg_rows, seg_cols, segs_down, segs_across, tiled, raw, itemsize: item,
            contiguous, page_bytes, stored_count, codec, nodata: nd, layout, full_shape: shape, multifile,
            kind: s.kind, member_files, series_axes: s.axes.clone(), series_shape: s.shape.clone(),
            dtype: s.dtype.unwrap_or(kdtype), key_tables,
        };
        self.stores.push(stored);
        Ok(self.stores.len() - 1)
    }

    /// tiff._check_extent for a series and its levels.
    fn check_extent(&mut self, inp: &Input, s: &Series) -> Result<()> {
        for lv in std::iter::once(s).chain(s.levels.iter()) {
            let (refs, _, _) = self.page_refs(inp, lv);
            // the chain's pages after a series' only page count too
            let mut all = refs.clone();
            if refs.len() == 1 && !lv.truncated {
                if let PageRef::Ifd(0, off) = refs[0] {
                    if let (Some(&k0), Ok((_, key, _, _))) = (self.at.get(&off), self.keyframe(refs[0])) {
                        let ps = product(&key.shape);
                        let n = product(&lv.shape).checked_div(ps).map_or(1, |x| x as usize);
                        all = (0..n).map(|j| self.chain.get(k0 + j).map(|&o| PageRef::Ifd(0, o)).unwrap_or(PageRef::Missing)).collect();
                    }
                }
            }
            let Some(last) = all.iter().rev().find(|p| !matches!(p, PageRef::Missing)).copied() else { continue };
            let Some((d, f)) = self.page_data(last)? else { continue };
            let src = &self.sources[f as usize];
            let size = src.get()?.len;
            if d.data_end > size {
                return Err(malformed(format!("{}: pixel data ends early, at byte {size} of {} (truncated file?)",
                                             repr(&src.path.to_string_lossy()), d.data_end)));
            }
        }
        Ok(())
    }

    /// tifffile's series.dataoffset: where the pixels start when they are contiguous.
    fn dataoffset(&self, inp: &Input, s: &Series, refs: &[PageRef], key: &Page, item: u64) -> Option<u64> {
        let mut pos = 0u64;
        let mut first: Option<(u64, Page, Ifd, Arc<Opened>)> = None;
        for rf in refs {
            let PageRef::Ifd(f, off) = *rf else { return None };
            let (ifd, p, o) = self.page_full(f, off).ok()?;
            if p.dataoffsets.is_empty() || !p.is_final() {
                return None;
            }
            if first.is_none() {
                pos = p.dataoffsets[0] + p.nbytes();
                first = Some((p.dataoffsets[0], p, ifd, o));
                continue;
            }
            if pos != p.dataoffsets[0] {
                return None;
            }
            pos += p.nbytes();
        }
        let (offset, p, ifd, o) = first?;
        let _ = (key, inp);
        let r = o.m.reader(o.header);
        let r = &r;
        let d0 = description(r, &ifd);
        let d1 = super::series::description1(r, &ifd);
        let imagej = [&d0, &d1].iter().any(|d| d.starts_with("ImageJ=") || d.starts_with("SCIFIO="));
        let shaped = [&d0, &d1].iter().any(|d| !d.is_empty() && !d.contains("\"mibi.")
            && ((d.starts_with('{') && d.contains("\"shape\":")) || d.starts_with("shape=")));
        if refs.len() == 1 && (imagej || shaped || ifd.tags.iter().any(|t| t.code == 33628)) {
            return Some(offset);
        }
        let _ = p;
        if pos == offset + product(&s.shape) * item {
            return Some(offset);
        }
        None
    }

    /// One image of a stored level (tiff._TiffImage).
    #[allow(clippy::too_many_arguments)]
    fn image(&self, stored: usize, series_name: &str, kind: &str, letters: &[Option<char>], fixed: &[(usize, u64)],
             index: Vec<(&'static str, i64)>, number: usize, base: &str) -> Result<TImage> {
        let st = &self.stores[stored];
        let shape = &st.full_shape;
        if fixed.iter().any(|(p, _)| *p >= st.lead_shape.len()) {
            return Err(unsupported(format!("{base} series {number}: a view / tile axis inside the pages ({})", st.series_axes)));
        }
        let keep: Vec<usize> = (0..shape.len()).filter(|i| !fixed.iter().any(|(p, _)| p == i)).collect();
        let read_unit = if st.raw { None } else {
            let mut unit: Vec<u64> = vec![1; st.lead_shape.len()];
            for &p in &st.page_pos {
                unit.push(match p { 0 => 1, 2 => st.seg_rows, 3 => st.seg_cols, _ => st.contig });
            }
            Some(keep.iter().map(|&i| unit[i]).collect())
        };
        let axes: String = keep.iter().map(|&i| letters[i].unwrap_or('?')).collect();
        Ok(TImage {
            stored, fixed: fixed.to_vec(), axes, shape: keep.iter().map(|&i| shape[i]).collect(),
            dtype: st.dtype,
            index, name: if series_name.is_empty() { format!("series{number}") } else { series_name.to_string() },
            own_name: if series_name.is_empty() { None } else if kind != "ome" { Some(series_name.to_lowercase()) } else { Some(series_name.to_string()) },
            main_scan: series_name == "Baseline" && kind != "ome", label: None, read_unit, series_index: 0,
            pyramid: Vec::new(), listed: true,
        })
    }

    /// tiff._without_missing: of the listed images, Micro-Manager / NDTiff positions
    /// without any plane are left out (their levels with them), holes read as no-data.
    fn without_missing(&mut self, images: Vec<TImage>, summary: Option<&MV>, path_text: &str) -> Vec<TImage> {
        let mut gone: Vec<Vec<(&'static str, i64)>> = Vec::new();
        let mut holes = 0u64;
        let mut short: Vec<String> = Vec::new();
        let mut masks: HashMap<usize, Option<Vec<bool>>> = HashMap::new();
        let mut drop: Vec<bool> = vec![false; images.len()];
        for (id, image) in images.iter().enumerate() {
            let st = &self.stores[image.stored];
            if !image.listed || !matches!(st.kind, "mmstack" | "ndtiff") {
                continue;
            }
            if let std::collections::hash_map::Entry::Vacant(slot) = masks.entry(image.stored) {
                if st.kind == "mmstack" {
                    short.extend(short_of_summary(summary, st));
                }
                let mask: Vec<bool> = st.pages.iter().map(|p| !matches!(p, PageRef::Missing)).collect();
                let whole = product(&st.lead_shape) as usize;
                slot.insert((mask.len() == whole).then_some(mask));
            }
            let Some(Some(mask)) = masks.get(&image.stored) else { continue };
            if mask.iter().all(|&b| b) {
                continue;
            }
            // this image's planes: the fixed axes at their values, the others all
            let lead = &st.lead_shape;
            let mut mine = 0u64;
            let mut there = 0u64;
            for (p, &present) in mask.iter().enumerate() {
                let mut rest = p as u64;
                let mut ok = true;
                for d in (0..lead.len()).rev() {
                    let v = rest % lead[d];
                    rest /= lead[d];
                    if let Some((_, f)) = image.fixed.iter().find(|(q, _)| *q == d) {
                        ok &= v == *f;
                    }
                }
                if ok {
                    mine += 1;
                    there += present as u64;
                }
            }
            if there == 0 {
                gone.push(image.index.clone());
                drop[id] = true;
                for &lv in &image.pyramid {
                    if !images[lv].listed {
                        drop[lv] = true;
                    }
                }
                continue;
            }
            holes += mine - there;
        }
        if !(gone.is_empty() && holes == 0 && short.is_empty()) {
            self.missing_warning(&gone, holes, &short, path_text);
        }
        if !drop.iter().any(|&d| d) {
            return images;
        }
        // renumber the pyramids without the images left out
        let mut new_id = vec![usize::MAX; images.len()];
        let mut k = 0;
        for (i, d) in drop.iter().enumerate() {
            if !d {
                new_id[i] = k;
                k += 1;
            }
        }
        let mut out = Vec::new();
        for (i, mut im) in images.into_iter().enumerate() {
            if drop[i] {
                continue;
            }
            im.pyramid = im.pyramid.iter().filter_map(|&p| (new_id[p] != usize::MAX).then_some(new_id[p])).collect();
            out.push(im);
        }
        out
    }

    fn missing_warning(&mut self, gone: &[Vec<(&'static str, i64)>], holes: u64, short: &[String], path_text: &str) {
        let mut parts: Vec<String> = short.to_vec();
        if !gone.is_empty() {
            parts.push(format!("{} position(s) without any plane left out ([{}])", gone.len(),
                               gone.iter().map(|g| index_repr(g)).collect::<Vec<_>>().join(", ")));
        }
        if holes > 0 {
            parts.push(format!("{holes} missing plane(s) read as zeros"));
        }
        self.warnings.push(Warning { kind: "missing", text: format!(
            "{path_text}: files of this Micro-Manager acquisition are missing: {}", parts.join("; ")) });
    }
}

/// tiff._short_of_summary: what an MMStack series lacks against its acquisition's
/// Summary (tifffile reads the subset it finds when files are missing).
fn short_of_summary(summary: Option<&MV>, st: &Stored) -> Vec<String> {
    let mut out = Vec::new();
    let size = |axis: char| st.series_axes.chars().position(|a| a == axis).map(|p| st.series_shape[p]).unwrap_or(1);
    for (key, axis) in [("Positions", 'R'), ("Frames", 'T'), ("Slices", 'Z'), ("Channels", 'C')] {
        let listed = match summary.and_then(|s| s.get(key)) {
            None => 0,
            Some(v) => match mv_int(Some(v), 0) {
                Some(n) => n,
                None => continue,
            },
        };
        if listed > size(axis) as i64 {
            out.push(format!("{}: {} of {listed} found", key.to_lowercase(), size(axis)));
        }
    }
    out
}

/// tiff._imagej_stopped_early: the ImageJ series of a file holding fewer planes than its
/// metadata names, rebuilt to that shape (None: as listed).
fn imagej_stopped_early(inp: &Input, series: &[(usize, Series)]) -> Option<Series> {
    if series.len() != 1 || series[0].1.kind != "generic" {
        return None;
    }
    let meta = super::meta::imagej_metadata(inp.r, &inp.st.ifds[0])?;
    let order = match meta.get("order") {
        None => "czt".to_string(),
        Some(MV::Str(s)) => s.to_lowercase(),
        Some(_) => return None,
    };
    if order != "czt" && order != "default" {
        return None;
    }
    let frames = mv_int(meta.get("frames"), 1)?;
    let slices = mv_int(meta.get("slices"), 1)?;
    let mut channels = mv_int(meta.get("channels"), 1)?;
    let images = mv_int(meta.get("images"), 1)?;
    let s = &series[0].1;
    let first_off = s.pages.first().copied().flatten()?;
    let k = inp.st.ifds.iter().position(|i| i.offset == first_off)?;
    let page = &inp.pages[k];
    if frames.min(slices).min(channels) < 1 || page.shaped[0] > 1 {
        return None;
    }
    if channels > 1 && images == frames * slices && page.shaped[4] == channels as u64 {
        channels = 1;
    }
    let lead = [frames as u64, slices as u64, channels as u64];
    if product(&lead) <= s.pages.len() as u64 {
        return None;
    }
    let mut shape = Vec::new();
    let mut axes = String::new();
    for (n, a) in lead.iter().copied().chain(page.shape.iter().copied()).zip("TZC".chars().chain(page.axes.chars())) {
        if n > 1 || a == 'Y' || a == 'X' {
            shape.push(n);
            axes.push(a);
        }
    }
    Some(Series { name: s.name.clone(), truncated: false, first_only: false, kind: "imagej", shape, axes, dtype: page.dtype,
                  pages: s.pages.clone(), frames: Vec::new(), levels: Vec::new(), subifd: false, reduced: s.reduced })
}

/// _tiff_metadata.scanimage_frame_rate: Some for a recording of one slice (its frames
/// are time), else None.
fn scanimage_frame_rate(inp: &Input) -> Option<f64> {
    let p = &inp.pages[0];
    let d: Vec<char> = p.description.chars().collect();
    let tail: String = d[d.len().saturating_sub(256)..].iter().collect();
    if !(p.software.starts_with("SI.") || p.description.starts_with("state.") || tail.contains("scanimage.SI")) {
        return None;
    }
    let meta = super::vendors::scanimage_metadata(inp.r);
    let frame = meta.get("FrameData");
    let slices = frame.and_then(|f| f.get("SI.hStackManager.actualNumSlices").or_else(|| f.get("SI.hStackManager.numSlices")));
    let one = match slices {
        Some(MV::Int(1)) => true,
        Some(MV::Float(f)) => *f == 1.0,
        Some(MV::Bool(true)) => true,
        _ => false,
    };
    if !one {
        return None;
    }
    match frame.and_then(|f| f.get("SI.hRoiManager.scanFrameRate")) {
        Some(MV::Int(i)) if *i > 0 => Some(*i as f64),
        Some(MV::Float(f)) if *f > 0.0 => Some(*f),
        _ => Some(0.0),
    }
}

// -- read plans ------------------------------------------------------------------------

/// A planned read: the engine's rows, the byte tables they point to, and whether the
/// output must be filled with the no-data value first (missing pages or segments).
pub struct Plan {
    pub rows: Vec<[i64; PLAN_COLUMNS]>,
    pub tables: Vec<Arc<Vec<u8>>>,
    pub fill: bool,
}

impl ImageModel {
    /// The plan of image `k` for `region` ((start, stop) along its axes) into an output
    /// with byte `strides` along its axes; DST columns are byte offsets into it.
    pub fn plan(&self, k: usize, region: &[(u64, u64)], strides: &[i64], raw_task_bytes: u64) -> Result<Plan> {
        let im = &self.images[k];
        let st = &self.stores[im.stored];
        let nd = st.full_shape.len();
        // the region and strides over every axis of the series (fixed axes: size 1, stride 0)
        let mut full = Vec::with_capacity(nd);
        let mut fstrides = Vec::with_capacity(nd);
        let mut it = region.iter().zip(strides);
        for i in 0..nd {
            match im.fixed.iter().find(|(p, _)| *p == i) {
                Some((_, v)) => {
                    full.push((*v, *v + 1));
                    fstrides.push(0i64);
                }
                None => {
                    let (r, s) = it.next().ok_or_else(|| malformed("read: the region has too few axes".into()))?;
                    full.push(*r);
                    fstrides.push(*s);
                }
            }
        }
        let mut plan = Plan { rows: Vec::new(), tables: Vec::new(), fill: false };
        if full.iter().any(|(a, b)| a >= b) {
            return Ok(plan);
        }
        let nlead = st.lead_shape.len();
        let (lead, inner) = full.split_at(nlead);
        let (lstrides, istrides) = fstrides.split_at(nlead);
        // the page part as (separate sample, y, x, contig sample) with their strides
        let mut norm = [(0u64, st.sep), (0, 1), (0, 1), (0, 1), (0, st.contig)];
        let mut nstr = [0i64; 5];
        for (j, &p) in st.page_pos.iter().enumerate() {
            norm[p] = inner[j];
            nstr[p] = istrides[j];
        }
        let total: u64 = lead.iter().map(|(a, b)| b - a).product();
        for v in 0..total {
            let mut rest = v;
            let mut p = 0u64;
            let mut base = 0i64;
            let mut idx = vec![0u64; nlead];
            for d in (0..nlead).rev() {
                let len = lead[d].1 - lead[d].0;
                idx[d] = lead[d].0 + rest % len;
                rest /= len;
            }
            for d in 0..nlead {
                p = p * st.lead_shape[d] + idx[d];
                base += (idx[d] - lead[d].0) as i64 * lstrides[d];
            }
            self.plan_page(st, p as usize, norm, nstr, base, raw_task_bytes, &mut plan)?;
        }
        Ok(plan)
    }

    fn entry(&self, st: &Stored, p: usize) -> Result<Option<(Arc<PageData>, u32, i64)>> {
        if let Some(c) = st.contiguous {
            let key = st.key.dataoffsets.first().copied().unwrap_or(0);
            let shift = c as i64 + p as i64 * st.page_bytes as i64 - key as i64;
            let d = Arc::new(PageData { offsets: st.key.dataoffsets.clone(), counts: st.key.databytecounts.clone(),
                                        jpegtables: None, layout: String::new(), data_end: 0 });
            return Ok(Some((d, 0, shift)));
        }
        if p >= st.stored_count {
            return Ok(None);
        }
        let rf = st.pages.get(p).copied().unwrap_or(PageRef::Missing);
        let Some((d, f)) = self.page_data(rf)? else { return Ok(None) };
        if f != 0 {
            let mine = layout_key(&st.key);
            if d.layout != mine {
                return Err(unsupported(format!(
                    "{}: page {p} of this series, in {}, is stored differently ({}) from the series' first page ({mine}): \
                     a series spread over files stored differently is not supported yet",
                    repr(&self.sources[0].name), repr(&self.sources[f as usize].name), d.layout)));
            }
        }
        Ok(Some((d, f, 0)))
    }

    fn table(&self, plan: &mut Plan, data: &Arc<Vec<u8>>) -> i64 {
        if let Some(k) = plan.tables.iter().position(|t| Arc::ptr_eq(t, data) || **t == **data) {
            return k as i64;
        }
        plan.tables.push(data.clone());
        (plan.tables.len() - 1) as i64
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_page(&self, st: &Stored, p: usize, norm: [(u64, u64); 5], nstr: [i64; 5], base: i64, task: u64,
                 plan: &mut Plan) -> Result<()> {
        let Some((d, file, shift)) = self.entry(st, p)? else {
            plan.fill = true;
            return Ok(());
        };
        let (ys, xs) = (norm[2], norm[3]);
        let Some(layout) = &st.layout else {
            return self.plan_stored(st, &d, file, shift, norm, nstr, base, task, plan);
        };
        if !layout.areas.is_empty() {
            plan.fill = true;
            for area in &layout.areas {
                for &(r0, r1, sr) in area.rows.iter().filter(|c| c.0 < ys.1 as i64 && c.1 > ys.0 as i64) {
                    let y0 = (ys.0 as i64).max(r0);
                    let y1 = (ys.1 as i64).min(r1).min(r0 + st.length as i64 - sr);
                    if y0 >= y1 {
                        continue;
                    }
                    for &(c0, c1, sc) in area.cols.iter().filter(|c| c.0 < xs.1 as i64 && c.1 > xs.0 as i64) {
                        let x0 = (xs.0 as i64).max(c0);
                        let x1 = (xs.1 as i64).min(c1).min(c0 + st.stored_width as i64 - sc);
                        if x0 >= x1 {
                            continue;
                        }
                        let mut part = norm;
                        part[2] = ((sr + y0 - r0) as u64, (sr + y1 - r0) as u64);
                        part[3] = ((sc + x0 - c0) as u64, (sc + x1 - c0) as u64);
                        let at = base + (y0 - ys.0 as i64) * nstr[2] + (x0 - xs.0 as i64) * nstr[3];
                        self.plan_stored(st, &d, file, shift, part, nstr, at, task, plan)?;
                    }
                }
            }
            return Ok(());
        }
        if layout.pieces.is_empty() {
            return self.plan_stored(st, &d, file, shift, norm, nstr, base, task, plan);
        }
        let band = layout.band as u64;
        for b in ys.0 / band..=(ys.1 - 1) / band {
            let (y0, y1) = (ys.0.max(b * band), ys.1.min((b + 1) * band));
            let Some(pieces) = layout.pieces.get(b as usize) else { continue };
            for (n, &(composed, stored)) in pieces.iter().enumerate() {
                let end = pieces.get(n + 1).map(|x| x.0).unwrap_or(st.width as i64);
                let x0 = (xs.0 as i64).max(composed);
                let x1 = (xs.1 as i64).min(end);
                if x0 >= x1 {
                    continue;
                }
                let mut part = norm;
                part[2] = (y0, y1);
                part[3] = ((stored + x0 - composed) as u64, (stored + x1 - composed) as u64);
                let at = base + (y0 - ys.0) as i64 * nstr[2] + (x0 - xs.0 as i64) * nstr[3];
                self.plan_stored(st, &d, file, shift, part, nstr, at, task, plan)?;
            }
        }
        Ok(())
    }

    /// tiff._plan_stored: rows `ys` and columns `xs` of a page as stored.
    #[allow(clippy::too_many_arguments)]
    fn plan_stored(&self, st: &Stored, d: &PageData, file: u32, shift: i64, norm: [(u64, u64); 5], nstr: [i64; 5],
                   base: i64, task: u64, plan: &mut Plan) -> Result<()> {
        let (ss, ys, xs, cs) = (norm[0], norm[2], norm[3], norm[4]);
        let (rows, cols) = (st.seg_rows, st.seg_cols);
        let (r0, r1) = (ys.0 / rows, (ys.1 - 1) / rows + 1);
        let (c0, c1) = (xs.0 / cols, (xs.1 - 1) / cols + 1);
        let per_sample = st.segs_down * st.segs_across;
        let offset_of = |i: u64| -> Option<(u64, u64)> {
            let o = *d.offsets.get(i as usize)?;
            let c = *d.counts.get(i as usize)?;
            if o == 0 || c == 0 { None } else { Some(((o as i64 + shift) as u64, c)) }
        };
        let table = if st.codec.as_ref().is_some_and(|c| c.kind == "jpeg") {
            match &st.key.jpegheader {
                Some(h) if !h.is_empty() => Some(Arc::new(h.clone())),
                _ => d.jpegtables.clone().or_else(|| st.key_tables.clone()),
            }
        } else {
            None
        };
        let table = table.map(|t| self.table(plan, &t)).unwrap_or(-1);
        for s in ss.0..ss.1 {
            let dbase = base + (s - ss.0) as i64 * nstr[0];
            if st.raw && !st.tiled {
                self.plan_raw_strips(st, &offset_of, d, s * per_sample, r0, r1, ys, xs, cs, nstr, dbase, file, task, plan);
                continue;
            }
            for tr in r0..r1 {
                for tc in c0..c1 {
                    let i = s * per_sample + tr * st.segs_across + tc;
                    let (sy, sx) = (tr * rows, tc * cols);
                    let (y0, y1) = (ys.0.max(sy), ys.1.min(sy + rows));
                    let (x0, x1) = (xs.0.max(sx), xs.1.min(sx + cols));
                    let Some((offset, count)) = offset_of(i) else {
                        plan.fill = true;
                        continue;
                    };
                    let dst = dbase + (y0 - ys.0) as i64 * nstr[2] + (x0 - xs.0) as i64 * nstr[3];
                    let (srows, scols, _) = st.segment_shape(i);
                    let (seg_rows, count) = if st.raw { ((y1 - sy) as i64, 0) } else { (srows as i64, count as i64) };
                    plan.rows.push([file as i64, offset as i64, count, 0, if st.raw { -1 } else { table },
                                    seg_rows, scols as i64, (y0 - sy) as i64, (y1 - sy) as i64, (x0 - sx) as i64, (x1 - sx) as i64,
                                    cs.0 as i64, cs.1 as i64, dst, nstr[2], nstr[3], nstr[4]]);
                }
            }
        }
        Ok(())
    }

    /// tiff._plan_raw_strips: strips that follow each other in the file are one run,
    /// cut into pieces of about RAW_TASK_BYTES.
    #[allow(clippy::too_many_arguments)]
    fn plan_raw_strips(&self, st: &Stored, offset_of: &dyn Fn(u64) -> Option<(u64, u64)>, d: &PageData, base: u64, r0: u64, r1: u64,
                       ys: (u64, u64), xs: (u64, u64), cs: (u64, u64), nstr: [i64; 5], dbase: i64, file: u32, task: u64,
                       plan: &mut Plan) {
        let rows = st.seg_rows;
        let width = st.stored_width;
        let row_bytes = width * st.contig * st.itemsize;
        let strip_bytes = rows * row_bytes;
        let per_task = (task / row_bytes.max(1)).max(1);
        let raw_offset = |i: u64| d.offsets.get(i as usize).copied().unwrap_or(0);
        let raw_count = |i: u64| d.counts.get(i as usize).copied().unwrap_or(0);
        let mut tr = r0;
        while tr < r1 {
            let i = base + tr;
            let mut end = tr + 1;
            while end < r1 && raw_offset(base + end) == raw_offset(base + end - 1) + strip_bytes
                && raw_count(base + end - 1) >= strip_bytes {
                end += 1;
            }
            let sy = tr * rows;
            let (y0, y1) = (ys.0.max(sy), ys.1.min(end * rows));
            match offset_of(i) {
                None => plan.fill = true,
                Some((offset, _)) => {
                    let mut a = y0;
                    while a < y1 {
                        let b = y1.min(a + per_task);
                        let dst = dbase + (a - ys.0) as i64 * nstr[2];
                        plan.rows.push([file as i64, offset as i64, 0, 0, -1, (b - sy) as i64, width as i64,
                                        (a - sy) as i64, (b - sy) as i64, xs.0 as i64, xs.1 as i64, cs.0 as i64, cs.1 as i64,
                                        dst, nstr[2], nstr[3], nstr[4]]);
                        a = b;
                    }
                }
            }
            tr = end;
        }
    }
}
