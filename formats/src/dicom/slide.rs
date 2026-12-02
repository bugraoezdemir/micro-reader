//! DICOM whole-slide images (VL Whole Slide Microscopy Image) as micro-reader's
//! model (Workplan WP18, task DCM4; the design note is micro-reader's
//! docs_private/DICOM.md, sections 1 to 8).
//!
//! - What opens (DCM-7 = a): a folder opens every whole-slide series in it and in
//!   its sub-folders one level down; a DICOMDIR the series it lists; one instance
//!   the series it belongs to (the instances beside it with its SeriesInstanceUID).
//! - Images: per series, the pyramids its VOLUME instances form (main pyramid,
//!   then an extended-focus pyramid, DCM-5 = a), then the associated images
//!   (label, overview, macro, thumbnail, map), each an image of its own.
//! - A pyramid's levels join instances: channels (optical paths) and focal planes
//!   stored in separate instances, and the parts of a concatenation.
//! - Frames: TILED_FULL in the standard's order (column, row, focal plane, optical
//!   path), TILED_SPARSE by each frame's position; a tile not stored reads as 0.
//! - Coordinates (DCM-6 = a): one slide system per Frame of Reference; an image
//!   turned or mirrored on the slide gets an affine edge into it.
//! - Metadata (DCM-8 = a): nothing the de-identification profile lists, except UIDs.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::error::{DicomError, ErrorKind, Result};
use super::parse::{parse_file, DicomFile, Element, Options, Value as DValue};
use super::value::{convert, Converted};
use super::{deid, FrameIndex};
use crate::model::{Channel, CodecSpec, DType, Edge, FileModel, Image, Level, Metadata, Naming,
                   Quantity, Segment, Storage, TileGrid, Value};

/// VL Whole Slide Microscopy Image Storage
pub const WSI: &str = "1.2.840.10008.5.1.4.1.1.77.1.6";
/// Media Storage Directory Storage (a DICOMDIR)
pub const DICOMDIR_CLASS: &str = "1.2.840.10008.1.3.10";

pub mod tags {
    pub const SOP_CLASS: u32 = 0x0008_0016;
    pub const SOP_INSTANCE: u32 = 0x0008_0018;
    pub const IMAGE_TYPE: u32 = 0x0008_0008;
    pub const MANUFACTURER: u32 = 0x0008_0070;
    pub const MODEL: u32 = 0x0008_1090;
    pub const SOFTWARE: u32 = 0x0018_1020;
    pub const STUDY_UID: u32 = 0x0020_000D;
    pub const SERIES_UID: u32 = 0x0020_000E;
    pub const SERIES_NUMBER: u32 = 0x0020_0011;
    pub const INSTANCE_NUMBER: u32 = 0x0020_0013;
    pub const FOR_UID: u32 = 0x0020_0052;
    pub const DIM_ORG: u32 = 0x0020_9311;
    pub const CONCAT_UID: u32 = 0x0020_9161;
    pub const CONCAT_OFFSET: u32 = 0x0020_9228;
    pub const SAMPLES: u32 = 0x0028_0002;
    pub const PHOTOMETRIC: u32 = 0x0028_0004;
    pub const PLANAR: u32 = 0x0028_0006;
    pub const ROWS: u32 = 0x0028_0010;
    pub const COLUMNS: u32 = 0x0028_0011;
    pub const PIXEL_SPACING: u32 = 0x0028_0030;
    pub const BITS_ALLOCATED: u32 = 0x0028_0100;
    pub const PIXEL_REPRESENTATION: u32 = 0x0028_0103;
    pub const BURNED_IN: u32 = 0x0028_0301;
    pub const TPM_COLUMNS: u32 = 0x0048_0006;
    pub const TPM_ROWS: u32 = 0x0048_0007;
    pub const TPM_ORIGIN: u32 = 0x0048_0008;
    pub const LABEL_IN_IMAGE: u32 = 0x0048_0010;
    pub const EDF: u32 = 0x0048_0012;
    pub const ORIENTATION: u32 = 0x0048_0102;
    pub const OPTICAL_PATHS: u32 = 0x0048_0105;
    pub const OPTICAL_PATH_ID: u32 = 0x0048_0106;
    pub const OPTICAL_PATH_DESCRIPTION: u32 = 0x0048_0107;
    pub const OBJECTIVE_POWER: u32 = 0x0048_0112;
    pub const OBJECTIVE_NA: u32 = 0x0048_0113;
    pub const OPTICAL_PATH_ID_SEQ: u32 = 0x0048_0207;
    pub const PLANE_POSITION_SLIDE: u32 = 0x0048_021A;
    pub const COLUMN_POSITION: u32 = 0x0048_021E;
    pub const ROW_POSITION: u32 = 0x0048_021F;
    pub const FOCAL_PLANES: u32 = 0x0048_0303;
    pub const ILLUMINATION_WAVELENGTH: u32 = 0x0022_0055;
    pub const ILLUMINATION_TYPE: u32 = 0x0022_0016;
    pub const CODE_MEANING: u32 = 0x0008_0104;
    pub const X_OFFSET: u32 = 0x0040_072A;
    pub const Y_OFFSET: u32 = 0x0040_073A;
    pub const Z_OFFSET: u32 = 0x0040_074A;
    pub const SPECIMEN_DESCRIPTION: u32 = 0x0040_0560;
    pub const SPECIMEN_UID: u32 = 0x0040_0554;
    pub const SHARED_GROUPS: u32 = 0x5200_9229;
    pub const PER_FRAME_GROUPS: u32 = 0x5200_9230;
    pub const PIXEL_MEASURES: u32 = 0x0028_9110;
    pub const SPACING_BETWEEN_SLICES: u32 = 0x0018_0088;
    pub const DIRECTORY_RECORDS: u32 = 0x0004_1220;
    pub const DIRECTORY_RECORD_TYPE: u32 = 0x0004_1430;
    pub const REFERENCED_FILE_ID: u32 = 0x0004_1500;
    pub const MEDIA_STORAGE_SOP_CLASS: u32 = 0x0002_0002;
}
use tags::*;

fn err(kind: ErrorKind, msg: impl Into<String>) -> DicomError {
    DicomError::new(kind, msg)
}

/// `e` with the file it came from in front of its message.
fn in_file(path: &Path, e: DicomError) -> DicomError {
    DicomError::new(e.kind, format!("{}: {e}", path.display()))
}

// -- reading values -----------------------------------------------------------------

/// Elements of a data set or an item, read through their file.
#[derive(Clone, Copy)]
struct Ds<'a> {
    f: &'a DicomFile,
    els: &'a [Element],
}

impl<'a> Ds<'a> {
    fn top(f: &'a DicomFile) -> Self {
        Self { f, els: &f.elements }
    }

    fn el(&self, tag: u32) -> Option<&'a Element> {
        self.els.iter().find(|e| e.tag == tag)
    }

    fn conv(&self, tag: u32) -> Option<Converted> {
        let el = self.el(tag)?;
        if !matches!(el.value, DValue::Bytes(_) | DValue::Deferred) {
            return None;
        }
        let b = self.f.value_bytes(el).ok()?;
        if b.is_empty() {
            return None;
        }
        Some(convert(el.vr, &b, self.f.encoding.little))
    }

    fn floats(&self, tag: u32) -> Option<Vec<f64>> {
        match self.conv(tag)? {
            Converted::Float(v) => Some(v),
            Converted::Int(v) => Some(v.iter().map(|&x| x as f64).collect()),
            Converted::UInt(v) => Some(v.iter().map(|&x| x as f64).collect()),
            Converted::Text(v) => v.iter().map(|s| s.trim().parse().ok()).collect(),
            _ => None,
        }
    }

    fn float(&self, tag: u32) -> Option<f64> {
        self.floats(tag)?.first().copied().filter(|v| v.is_finite())
    }

    fn int(&self, tag: u32) -> Option<i64> {
        self.conv(tag)?.first_int()
    }

    fn texts(&self, tag: u32) -> Vec<String> {
        match self.conv(tag) {
            Some(Converted::Text(v)) => v,
            _ => Vec::new(),
        }
    }

    fn text(&self, tag: u32) -> Option<String> {
        self.texts(tag).into_iter().next().filter(|s| !s.is_empty())
    }

    fn items(&self, tag: u32) -> Vec<Ds<'a>> {
        match self.el(tag).map(|e| &e.value) {
            Some(DValue::Sequence(items)) => items.iter().map(|i| Ds { f: self.f, els: &i.elements }).collect(),
            _ => Vec::new(),
        }
    }

    fn item(&self, tag: u32) -> Option<Ds<'a>> {
        self.items(tag).into_iter().next()
    }

    /// `tag` in this data set, else in its shared functional groups' `group` sequence.
    fn shared(&self, group: u32, tag: u32) -> Option<Ds<'a>> {
        if self.el(tag).is_some() {
            return Some(*self);
        }
        self.item(SHARED_GROUPS)?.item(group).filter(|d| d.el(tag).is_some())
    }
}

/// The file meta group's Media Storage SOP Class UID.
fn media_class(f: &DicomFile) -> Option<String> {
    let el = f.get(MEDIA_STORAGE_SOP_CLASS)?;
    let b = f.value_bytes(el).ok()?;
    convert(el.vr, &b, true).first_text()
}

// -- which files ------------------------------------------------------------------

/// Whether the first bytes of a file are those of a DICOM file with a preamble.
pub fn is_dicom_head(head: &[u8]) -> bool {
    head.len() >= 132 && &head[128..132] == b"DICM"
}

/// Whether the first bytes are those of a whole-slide instance: the file meta group
/// names the class (it lies in the first kilobyte of every sample).
pub fn is_slide_head(head: &[u8]) -> bool {
    is_dicom_head(head) && head.windows(WSI.len()).any(|w| w == WSI.as_bytes())
}

fn head_of(path: &Path, n: usize) -> Vec<u8> {
    use std::io::Read;
    let mut buf = Vec::new();
    if let Ok(f) = std::fs::File::open(path) {
        let _ = f.take(n as u64).read_to_end(&mut buf);
    }
    buf
}

fn sorted_entries(folder: &Path) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let mut files = Vec::new();
    let mut folders = Vec::new();
    if let Ok(rd) = std::fs::read_dir(folder) {
        for e in rd.flatten() {
            let name = e.file_name();
            if name.to_string_lossy().starts_with('.') {
                continue;
            }
            match e.file_type() {
                Ok(t) if t.is_dir() => folders.push(e.path()),
                Ok(t) if t.is_file() => files.push(e.path()),
                _ => {}
            }
        }
    }
    files.sort();
    folders.sort();
    (files, folders)
}

/// The DICOM files (with a preamble) in `folder` and its sub-folders one level down.
pub fn folder_files(folder: &Path) -> Vec<PathBuf> {
    let (mut files, folders) = sorted_entries(folder);
    for sub in folders {
        files.extend(sorted_entries(&sub).0);
    }
    files.into_iter().filter(|p| is_dicom_head(&head_of(p, 132))).collect()
}

/// Files looked at per folder by `holds_slides`, and sub-folders: it runs for every
/// folder micro-reader opens, so a folder of 10,000 TIFFs must cost a few reads.
const LOOK_FILES: usize = 8;
const LOOK_FOLDERS: usize = 32;

/// Whether `folder` holds a whole-slide instance (itself or one level down), or a
/// DICOMDIR: among the first files of it and of its first sub-folders.
pub fn holds_slides(folder: &Path) -> bool {
    let (files, folders) = sorted_entries(folder);
    let slide = |ps: &[PathBuf]| ps.iter().take(LOOK_FILES).any(|p| {
        p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("DICOMDIR")) || is_slide_head(&head_of(p, 1024))
    }) || ps.iter().any(|p| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("DICOMDIR")));
    slide(&files) || folders.iter().take(LOOK_FOLDERS).any(|f| slide(&sorted_entries(f).0))
}

fn is_dicomdir(path: &Path) -> bool {
    path.file_name().is_some_and(|n| n.eq_ignore_ascii_case("DICOMDIR"))
}

/// The files a DICOMDIR lists (its IMAGE records), relative to its folder.
fn dicomdir_files(path: &Path) -> Result<Vec<PathBuf>> {
    let f = parse_file(path, &Options { stop_before_pixels: true, ..Options::default() })
        .map_err(|e| in_file(path, e))?;
    let folder = path.parent().unwrap_or(Path::new("."));
    let mut out = Vec::new();
    for rec in Ds::top(&f).items(DIRECTORY_RECORDS) {
        let parts = rec.texts(REFERENCED_FILE_ID);
        if parts.is_empty() {
            continue;
        }
        let mut p = folder.to_path_buf();
        for part in parts {
            p.push(part.trim());
        }
        // written on one system, read on another: the letter case may differ
        if !p.exists() {
            if let Some(found) = find_ignoring_case(&p) {
                p = found;
            }
        }
        if p.is_file() {
            out.push(p);
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

fn find_ignoring_case(p: &Path) -> Option<PathBuf> {
    let parent = p.parent()?;
    let parent = if parent.exists() { parent.to_path_buf() } else { find_ignoring_case(parent)? };
    let name = p.file_name()?.to_string_lossy().to_lowercase();
    std::fs::read_dir(&parent).ok()?.flatten()
        .find(|e| e.file_name().to_string_lossy().to_lowercase() == name)
        .map(|e| e.path())
}

/// The first file (by name) of the whole-slide series `instance` belongs to, among
/// the files beside it: the series' main file, which every instance of it opens.
pub fn series_main(instance: &Path) -> Result<Option<PathBuf>> {
    let folder = instance.parent().unwrap_or(Path::new("."));
    let options = Options { stop_before_pixels: true, max_value: 1 << 16 };
    let own = parse_file(instance, &options)?;
    if media_class(&own).as_deref() != Some(WSI) {
        return Ok(None);
    }
    let Some(series) = Ds::top(&own).text(SERIES_UID) else { return Ok(None) };
    for p in sorted_entries(folder).0 {
        let head = head_of(&p, 1024);
        if !is_slide_head(&head) {
            continue;
        }
        if p == instance {
            return Ok(Some(p));
        }
        if let Ok(f) = parse_file(&p, &options) {
            if Ds::top(&f).text(SERIES_UID).as_deref() == Some(series.as_str()) {
                return Ok(Some(p));
            }
        }
    }
    Ok(Some(instance.to_path_buf()))
}

// -- instances ----------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Role {
    Volume,
    Label,
    Overview,
    Macro,
    Thumbnail,
    Map,
}

impl Role {
    fn of(image_type: &[String]) -> Role {
        match image_type.get(2).map(|s| s.trim().to_ascii_uppercase()).as_deref() {
            Some("LABEL") => Role::Label,
            Some("OVERVIEW") => Role::Overview,
            Some("MACRO") => Role::Macro,
            Some("THUMBNAIL") => Role::Thumbnail,
            Some("LOCALIZER") | Some("REGIONLOCALIZER") => Role::Map,
            _ => Role::Volume,
        }
    }

    fn name(self) -> Option<&'static str> {
        match self {
            Role::Volume => None,
            Role::Label => Some("label"),
            Role::Overview => Some("overview"),
            Role::Macro => Some("macro"),
            Role::Thumbnail => Some("thumbnail"),
            Role::Map => Some("map"),
        }
    }
}

#[derive(Debug, Clone)]
struct OpticalPath {
    id: String,
    description: Option<String>,
    wavelength: Option<f64>,
    power: Option<f64>,
    na: Option<f64>,
    illumination: Option<String>,
}

#[derive(Debug, Clone, Copy)]
struct FramePos {
    col: i64,
    row: i64,
    z: Option<f64>,
    /// index into the instance's optical paths
    path: Option<usize>,
}

/// A plane's identity: its z offset (mm, in 1e-7 steps), or its place in an
/// instance that gives no offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum PlaneKey {
    Z(i64),
    Index(i64),
}

fn z_key(z: f64) -> PlaneKey {
    PlaneKey::Z((z * 1e7).round() as i64)
}

/// One instance (file), parsed.
struct Inst {
    file: u32,
    path: PathBuf,
    df: DicomFile,
    frames: FrameIndex,
    role: Role,
    image_type: Vec<String>,
    series_uid: String,
    series_number: Option<i64>,
    instance_number: Option<i64>,
    sop_uid: Option<String>,
    for_uid: Option<String>,
    rows: usize,
    cols: usize,
    tpm_rows: usize,
    tpm_cols: usize,
    planes: usize,
    samples: usize,
    dtype: DType,
    photometric: String,
    edf: bool,
    paths: Vec<OpticalPath>,
    spacing: Option<(f64, f64)>,
    between: Option<f64>,
    orientation: Option<[f64; 6]>,
    origin: Option<(f64, f64)>,
    shared_z: Option<f64>,
    concat: Option<(String, u64)>,
    sparse: Option<Vec<FramePos>>,
    codec: CodecSpec,
    /// what opening it found contradictory
    warnings: Vec<String>,
}

fn need(v: Option<i64>, what: &str, path: &Path) -> Result<usize> {
    v.filter(|&n| n > 0).map(|n| n as usize).ok_or_else(|| {
        err(ErrorKind::Malformed, format!("{}: no {what}", path.display()))
    })
}

fn codec_of(df: &DicomFile, frames: &FrameIndex, photometric: &str, samples: usize, itemsize: usize,
            planar: i64, path: &Path) -> Result<CodecSpec> {
    let ts = df.transfer_syntax.as_str();
    let name = super::uid_name(ts);
    let refuse = |why: &str| err(ErrorKind::Unsupported, format!(
        "{}: transfer syntax {ts} ({name}) {why}", path.display()));
    let raw = |big_endian| {
        if samples > 1 && planar == 1 {
            return Err(err(ErrorKind::Unsupported, format!(
                "{}: uncompressed frames with planar configuration 1 (colour by plane) are not read yet",
                path.display())));
        }
        if photometric.starts_with("YBR_FULL_422") {
            return Err(err(ErrorKind::Unsupported, format!(
                "{}: uncompressed YBR_FULL_422 frames (subsampled colour) are not read yet", path.display())));
        }
        Ok(CodecSpec { big_endian, ..CodecSpec::new("raw", itemsize, samples) })
    };
    if frames.in_memory {
        return Err(refuse("keeps its frames in a deflated data set, which micro-reader does not read for slides"));
    }
    match ts {
        "1.2.840.10008.1.2" | "1.2.840.10008.1.2.1" => raw(false),
        "1.2.840.10008.1.2.2" => raw(true),
        "1.2.840.10008.1.2.4.50" | "1.2.840.10008.1.2.4.51" | "1.2.840.10008.1.2.4.57"
        | "1.2.840.10008.1.2.4.70" => {
            let colour = if photometric.starts_with("YBR") {
                "ycbcr"
            } else if photometric == "RGB" {
                // RGB stored as RGB unless a JFIF or Adobe marker says otherwise
                // (as tifffile decides for TIFF's JPEG tiles)
                let first = frames.frames.first().and_then(|f| f.first()).copied();
                let head = first.and_then(|(o, n)| df.read_at(o, n.min(256)).ok()).unwrap_or_default();
                let marked = head.windows(4).any(|w| w == b"JFIF") || head.windows(5).any(|w| w == b"Adobe");
                if marked { "auto" } else { "rgb" }
            } else {
                "auto"
            };
            Ok(CodecSpec { colour, ..CodecSpec::new("jpeg", itemsize, samples) })
        }
        "1.2.840.10008.1.2.4.90" | "1.2.840.10008.1.2.4.91" => {
            // YBR_FULL(_422) with JPEG 2000: Y, Cb, Cr stored as they are, unless the
            // codestream applies its own colour transform (YBR_ICT / YBR_RCT do)
            let first = frames.frames.first().and_then(|f| f.first()).copied();
            let head = first.and_then(|(o, n)| df.read_at(o, n.min(4096)).ok()).unwrap_or_default();
            let colour = if samples == 3 && photometric.starts_with("YBR_FULL") && codestream_mct(&head) == Some(false) {
                "ycbcr"
            } else {
                "auto"
            };
            Ok(CodecSpec { colour, ..CodecSpec::new("jpeg2k", itemsize, samples) })
        }
        "1.2.840.10008.1.2.4.110" | "1.2.840.10008.1.2.4.111" | "1.2.840.10008.1.2.4.112" =>
            Ok(CodecSpec::new("jxl", itemsize, samples)),
        "1.2.840.10008.1.2.4.80" | "1.2.840.10008.1.2.4.81" =>
            Err(refuse("is JPEG-LS, which micro-reader does not decode yet (decision DCM-4)")),
        "1.2.840.10008.1.2.5" => Err(refuse("is RLE, which micro-reader does not decode yet (Workplan DCM5)")),
        "1.2.840.10008.1.2.4.201" | "1.2.840.10008.1.2.4.202" | "1.2.840.10008.1.2.4.203" =>
            Err(refuse("is HTJ2K, which micro-reader does not decode for slides yet (Workplan DCM5)")),
        _ => Err(refuse("is not one micro-reader reads")),
    }
}

/// Whether a JPEG 2000 codestream (or JP2 file) applies a colour transform: its
/// COD segment's multiple-component-transform byte; None when it is not found in `head`.
fn codestream_mct(head: &[u8]) -> Option<bool> {
    let soc = head.windows(4).position(|w| w == [0xFF, 0x4F, 0xFF, 0x51])?;
    let mut p = soc + 2;
    while p + 4 <= head.len() {
        if head[p] != 0xFF {
            return None;
        }
        let marker = head[p + 1];
        let len = u16::from_be_bytes([head[p + 2], head[p + 3]]) as usize;
        match marker {
            0x52 => return head.get(p + 8).map(|&m| m != 0),     // COD: Scod, order, layers (2), mct
            0x90 | 0x93 | 0xD9 => return None,                   // a tile, or the end: no COD seen
            _ => p += 2 + len,
        }
    }
    None
}

fn load(path: &Path, file: u32) -> Result<Option<Inst>> {
    let df = parse_file(path, &Options::default()).map_err(|e| in_file(path, e))?;
    let top = Ds::top(&df);
    let class = top.text(SOP_CLASS).or_else(|| media_class(&df));
    if class.as_deref() != Some(WSI) {
        return Ok(None);
    }
    let image_type = top.texts(IMAGE_TYPE);
    let role = Role::of(&image_type);
    let series_uid = top.text(SERIES_UID).ok_or_else(|| {
        err(ErrorKind::Malformed, format!("{}: no SeriesInstanceUID", path.display()))
    })?;
    let rows = need(top.int(ROWS), "Rows", path)?;
    let cols = need(top.int(COLUMNS), "Columns", path)?;
    let mut warnings = Vec::new();
    let mut tpm_rows = top.int(TPM_ROWS).filter(|&n| n > 0).map(|n| n as usize).unwrap_or(rows);
    let mut tpm_cols = top.int(TPM_COLUMNS).filter(|&n| n > 0).map(|n| n as usize).unwrap_or(cols);
    // one frame that is the whole image: the frame's own size wins (NOLIS thumbnails
    // give the total pixel matrix transposed)
    if df.number_of_frames() == 1 && (tpm_rows, tpm_cols) != (rows, cols) && (tpm_cols, tpm_rows) == (rows, cols) {
        warnings.push(format!("{}: the total pixel matrix is {tpm_cols} x {tpm_rows} but its one frame is {cols} x {rows}; the frame's size is used",
                              path.display()));
        (tpm_rows, tpm_cols) = (rows, cols);
    }
    let samples = top.int(SAMPLES).unwrap_or(1).max(1) as usize;
    let bits = top.int(BITS_ALLOCATED).unwrap_or(8);
    let signed = top.int(PIXEL_REPRESENTATION) == Some(1);
    let dtype = match (bits, signed) {
        (8, _) => DType::U8,
        (16, false) => DType::U16,
        (16, true) => DType::I16,
        (32, false) => DType::U32,
        (32, true) => DType::I32,
        _ => return Err(err(ErrorKind::Unsupported, format!(
            "{}: {bits}-bit samples are not read in whole-slide images", path.display()))),
    };
    let photometric = top.text(PHOTOMETRIC).unwrap_or_default().trim().to_string();
    let planar = top.int(PLANAR).unwrap_or(0);
    let frames = df.frame_index().map_err(|e| in_file(path, e))?;
    let codec = codec_of(&df, &frames, &photometric, samples, dtype.itemsize(), planar, path)?;
    if let Some(bad) = frames.frames.iter().position(|f| f.len() != 1) {
        return Err(err(ErrorKind::Unsupported, format!(
            "{}: frame {bad} is stored in {} fragments; whole-slide frames in several fragments are not read yet",
            path.display(), frames.frames[bad].len())));
    }
    let paths: Vec<OpticalPath> = top.items(OPTICAL_PATHS).iter().map(|p| OpticalPath {
        id: p.text(OPTICAL_PATH_ID).unwrap_or_default(),
        description: p.text(OPTICAL_PATH_DESCRIPTION),
        wavelength: p.float(ILLUMINATION_WAVELENGTH).filter(|&w| w > 0.0),
        power: p.float(OBJECTIVE_POWER).filter(|&w| w > 0.0),
        na: p.float(OBJECTIVE_NA).filter(|&w| w > 0.0),
        illumination: p.item(ILLUMINATION_TYPE).and_then(|c| c.text(CODE_MEANING)),
    }).collect();
    let paths = if paths.is_empty() {
        vec![OpticalPath { id: String::new(), description: None, wavelength: None, power: None,
                           na: None, illumination: None }]
    } else {
        paths
    };
    let measures = top.shared(PIXEL_MEASURES, PIXEL_SPACING);
    let spacing = measures.and_then(|m| m.floats(PIXEL_SPACING)).filter(|v| v.len() >= 2 && v[0] > 0.0 && v[1] > 0.0)
        .map(|v| (v[0], v[1]));
    let between = top.shared(PIXEL_MEASURES, SPACING_BETWEEN_SLICES).and_then(|m| m.float(SPACING_BETWEEN_SLICES))
        .filter(|&v| v > 0.0);
    let orientation = top.floats(ORIENTATION).filter(|v| v.len() == 6).map(|v| {
        let mut o = [0.0; 6];
        o.copy_from_slice(&v);
        o
    });
    let origin = top.item(TPM_ORIGIN).and_then(|o| Some((o.float(X_OFFSET)?, o.float(Y_OFFSET)?)));
    let shared_z = top.shared(PLANE_POSITION_SLIDE, Z_OFFSET).and_then(|d| d.float(Z_OFFSET))
        .or_else(|| top.item(SHARED_GROUPS).and_then(|g| g.item(PLANE_POSITION_SLIDE))
            .and_then(|p| p.float(Z_OFFSET)));
    let concat = top.text(CONCAT_UID).map(|u| (u, top.int(CONCAT_OFFSET).unwrap_or(0).max(0) as u64));
    // per-frame positions: TILED_SPARSE, or no organisation given with positions listed
    let dim_org = top.text(DIM_ORG).unwrap_or_default();
    let per_frame = top.items(PER_FRAME_GROUPS);
    let id_index = |id: &str| paths.iter().position(|p| p.id == id);
    let sparse = if dim_org != "TILED_FULL" && !per_frame.is_empty()
        && per_frame[0].item(PLANE_POSITION_SLIDE).is_some() {
        let mut out = Vec::with_capacity(per_frame.len());
        for (k, fr) in per_frame.iter().enumerate() {
            let pos = fr.item(PLANE_POSITION_SLIDE).ok_or_else(|| err(ErrorKind::Malformed, format!(
                "{}: frame {k} has no Plane Position (Slide)", path.display())))?;
            let path_id = fr.item(OPTICAL_PATH_ID_SEQ).and_then(|o| o.text(OPTICAL_PATH_ID));
            out.push(FramePos {
                col: pos.int(COLUMN_POSITION).unwrap_or(1),
                row: pos.int(ROW_POSITION).unwrap_or(1),
                z: pos.float(Z_OFFSET),
                path: path_id.as_deref().and_then(id_index),
            });
        }
        Some(out)
    } else {
        None
    };
    Ok(Some(Inst {
        file, path: path.to_path_buf(), role, image_type,
        series_number: top.int(SERIES_NUMBER),
        instance_number: top.int(INSTANCE_NUMBER),
        sop_uid: top.text(SOP_INSTANCE),
        for_uid: top.text(FOR_UID),
        rows, cols, tpm_rows, tpm_cols,
        planes: top.int(FOCAL_PLANES).filter(|&n| n > 0).unwrap_or(1) as usize,
        samples, dtype, photometric,
        edf: top.text(EDF).is_some_and(|s| s.trim().eq_ignore_ascii_case("YES")),
        paths, spacing, between, orientation, origin, shared_z, concat, sparse, codec, frames, series_uid,
        warnings,
        df,
    }))
}

/// The class of a DICOM object that is not a whole-slide image, by its name.
fn other_class(p: &Path) -> String {
    let options = Options { stop_before_pixels: true, max_value: 1 << 16 };
    parse_file(p, &options).ok()
        .and_then(|f| Ds::top(&f).text(SOP_CLASS).or_else(|| media_class(&f)))
        .map(|uid| { let n = super::uid_name(&uid); if n.is_empty() { uid } else { n.to_string() } })
        .unwrap_or_else(|| "of an unknown class".into())
}

// -- opening ------------------------------------------------------------------------

/// What `path` opens (DCM-7 = a) as micro-reader's model.
pub fn open(path: &Path) -> Result<FileModel> {
    let (root, files, only_series) = if path.is_dir() {
        (path.to_path_buf(), folder_files(path), None)
    } else if is_dicomdir(path) {
        return open_dicomdir(path);
    } else {
        let folder = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        let options = Options { stop_before_pixels: true, max_value: 1 << 16 };
        let own = parse_file(path, &options).map_err(|e| in_file(path, e))?;
        if media_class(&own).as_deref() == Some(DICOMDIR_CLASS) {
            return open_dicomdir(path);
        }
        let series = Ds::top(&own).text(SERIES_UID);
        let class = Ds::top(&own).text(SOP_CLASS).or_else(|| media_class(&own));
        if class.as_deref() != Some(WSI) {
            return Err(err(ErrorKind::Unsupported, format!(
                "{}: a DICOM {} instance; micro-reader reads whole-slide images (VL Whole Slide \
                 Microscopy Image) so far, the other DICOM images later (Workplan DCM7)",
                path.display(), class.as_deref().map(super::uid_name).filter(|s| !s.is_empty())
                    .unwrap_or("of an unknown class"))));
        }
        let siblings: Vec<PathBuf> = sorted_entries(&folder).0.into_iter()
            .filter(|p| is_slide_head(&head_of(p, 1024))).collect();
        (folder, siblings, series.map(|s| vec![s]))
    };
    open_listed(&root, files, only_series.as_deref())
}

/// A DICOMDIR opens the whole series of every whole-slide instance it lists: the
/// instances beside the listed ones with their SeriesInstanceUID too (an index may
/// list only some of them, as OpenSlide's Leica-4 lists one of six).
fn open_dicomdir(path: &Path) -> Result<FileModel> {
    let root = path.parent().unwrap_or(Path::new(".")).to_path_buf();
    let listed = dicomdir_files(path)?;
    let options = Options { stop_before_pixels: true, max_value: 1 << 16 };
    let mut series: Vec<String> = Vec::new();
    let mut folders: Vec<PathBuf> = Vec::new();
    for p in &listed {
        if let Ok(f) = parse_file(p, &options) {
            if let Some(uid) = Ds::top(&f).text(SERIES_UID) {
                if !series.contains(&uid) {
                    series.push(uid);
                }
            }
        }
        if let Some(parent) = p.parent() {
            if !folders.iter().any(|f| f == parent) {
                folders.push(parent.to_path_buf());
            }
        }
    }
    let mut files = listed.clone();
    for folder in folders {
        files.extend(sorted_entries(&folder).0.into_iter().filter(|p| is_slide_head(&head_of(p, 1024))));
    }
    files.sort();
    files.dedup();
    open_listed(&root, files, Some(&series))
}

fn open_listed(root: &Path, files: Vec<PathBuf>, only_series: Option<&[String]>) -> Result<FileModel> {
    let mut warnings = Vec::new();
    let mut notes = Vec::new();
    let mut insts = Vec::new();
    let mut used: Vec<PathBuf> = Vec::new();
    for p in &files {
        match load(p, used.len() as u32) {
            Ok(Some(mut i)) if only_series.is_none_or(|s| s.contains(&i.series_uid)) => {
                warnings.append(&mut i.warnings);
                used.push(p.clone());
                insts.push(i);
            }
            Ok(Some(_)) => {}
            Ok(None) => notes.push(format!("{} ({})", p.display(), other_class(p))),
            Err(e) => warnings.push(format!("{}: left out: {e}", p.display())),
        }
    }
    if insts.is_empty() {
        let why = warnings.first().cloned()
            .or_else(|| notes.first().map(|n| format!("it holds {} DICOM file(s) of other kinds, such as {n}", notes.len())))
            .unwrap_or_else(|| "no DICOM file with a preamble".into());
        return Err(err(ErrorKind::Unsupported, format!(
            "{}: no whole-slide DICOM image micro-reader reads ({why})", root.display())));
    }
    // series in order of SeriesNumber, then SeriesInstanceUID
    let mut by_series: Vec<(Option<i64>, String, Vec<usize>)> = Vec::new();
    for (k, i) in insts.iter().enumerate() {
        match by_series.iter_mut().find(|s| s.1 == i.series_uid) {
            Some(s) => s.2.push(k),
            None => by_series.push((i.series_number, i.series_uid.clone(), vec![k])),
        }
    }
    by_series.sort_by(|a, b| a.0.unwrap_or(i64::MAX).cmp(&b.0.unwrap_or(i64::MAX)).then(a.1.cmp(&b.1)));
    let mut systems: Vec<String> = Vec::new();         // Frame of Reference UIDs, in order
    let mut images = Vec::new();
    for (_, _, members) in &by_series {
        build_series(&insts, members, &mut systems, &mut images, &mut warnings)?;
    }
    for (n, image) in images.iter_mut().enumerate() {
        image.index = vec![("series", n as i64)];
    }
    let names = if systems.len() == 1 {
        vec!["slide".to_string()]
    } else {
        (1..=systems.len()).map(|k| format!("slide-{k}")).collect()
    };
    Ok(FileModel { path: root.to_path_buf(), format: "dicom-wsi", files: used,
                   tree: FileModel::series_tree(&images), images, systems: names, warnings, notes })
}

// -- series, pyramids, levels ---------------------------------------------------------

fn colour_family(photometric: &str) -> u8 {
    if photometric.starts_with("MONOCHROME") { 0 } else { 1 }
}

fn build_series(insts: &[Inst], members: &[usize], systems: &mut Vec<String>, images: &mut Vec<Image>,
                warnings: &mut Vec<String>) -> Result<()> {
    // pyramids of the VOLUME instances
    type Key = (bool, usize, u8, usize, DType);
    let mut pyramids: Vec<(Key, Vec<usize>)> = Vec::new();
    let mut sides: Vec<usize> = Vec::new();
    for &k in members {
        let i = &insts[k];
        if i.role != Role::Volume {
            sides.push(k);
            continue;
        }
        let key = (i.edf, i.planes, colour_family(&i.photometric), i.samples, i.dtype);
        match pyramids.iter_mut().find(|p| p.0 == key) {
            Some(p) => p.1.push(k),
            None => pyramids.push((key, vec![k])),
        }
    }
    // the main pyramid first (not extended focus, most planes), then extended focus
    pyramids.sort_by(|a, b| a.0.0.cmp(&b.0.0).then(b.0.1.cmp(&a.0.1)));
    for (key, ks) in &pyramids {
        let naming = if key.0 && pyramids.iter().any(|p| !p.0.0) {
            Naming::Own("extended focus".into())
        } else {
            Naming::MainScan
        };
        images.push(build_image(insts, ks, naming, None, systems, warnings)?);
    }
    sides.sort_by_key(|&k| (insts[k].role, insts[k].instance_number.unwrap_or(i64::MAX), insts[k].path.clone()));
    for k in sides {
        let role = insts[k].role.name();
        images.push(build_image(insts, &[k], Naming::Own(role.unwrap_or("image").into()), role, systems, warnings)?);
    }
    Ok(())
}

/// An instance of a level, with the parts of its concatenation joined.
struct Logical<'a> {
    first: &'a Inst,
    /// (instance, local frame) per frame, in frame order
    frames: Vec<(&'a Inst, usize)>,
    sparse: Option<Vec<FramePos>>,
}

fn logicals<'a>(insts: &'a [Inst], ks: &[usize]) -> Vec<Logical<'a>> {
    let mut out: Vec<Logical> = Vec::new();
    let mut concats: HashMap<&str, Vec<&Inst>> = HashMap::new();
    let mut order: Vec<&str> = Vec::new();
    for &k in ks {
        let i = &insts[k];
        match &i.concat {
            Some((uid, _)) => {
                if !concats.contains_key(uid.as_str()) {
                    order.push(uid.as_str());
                }
                concats.entry(uid.as_str()).or_default().push(i)
            }
            None => out.push(Logical { first: i, frames: (0..i.frames.frames.len()).map(|f| (i, f)).collect(),
                                        sparse: i.sparse.clone() }),
        }
    }
    for uid in order {
        let mut parts = concats.remove(uid).unwrap();
        parts.sort_by_key(|i| i.concat.as_ref().map(|c| c.1).unwrap_or(0));
        let mut frames = Vec::new();
        let mut sparse: Option<Vec<FramePos>> = if parts[0].sparse.is_some() { Some(Vec::new()) } else { None };
        for p in &parts {
            frames.extend((0..p.frames.frames.len()).map(|f| (*p, f)));
            if let (Some(s), Some(ps)) = (sparse.as_mut(), p.sparse.as_ref()) {
                s.extend(ps.iter().copied());
            }
        }
        out.push(Logical { first: parts[0], frames, sparse });
    }
    out.sort_by_key(|l| (l.first.instance_number.unwrap_or(i64::MAX), l.first.path.clone()));
    out
}

/// The plane keys of a logical instance, in its own plane order.
fn plane_keys(l: &Logical) -> Vec<PlaneKey> {
    let n = l.first.planes;
    if let Some(s) = &l.sparse {
        let mut zs: Vec<PlaneKey> = s.iter().filter_map(|f| f.z).map(z_key).collect();
        zs.sort();
        zs.dedup();
        if zs.len() == n {
            return zs;
        }
    }
    if n == 1 {
        if let Some(z) = l.first.shared_z.or_else(|| l.sparse.as_ref().and_then(|s| s.first()).and_then(|f| f.z)) {
            return vec![z_key(z)];
        }
    }
    (0..n as i64).map(PlaneKey::Index).collect()
}

fn natural_order(ids: &mut [String]) {
    if ids.iter().all(|s| s.trim().parse::<i64>().is_ok()) {
        ids.sort_by_key(|s| s.trim().parse::<i64>().unwrap());
    }
}

fn build_image(insts: &[Inst], ks: &[usize], naming: Naming, role: Option<&'static str>,
               systems: &mut Vec<String>, warnings: &mut Vec<String>) -> Result<Image> {
    // levels by size, largest first
    let mut sizes: Vec<(usize, usize)> = ks.iter().map(|&k| (insts[k].tpm_rows, insts[k].tpm_cols)).collect();
    sizes.sort_by_key(|&(r, c)| std::cmp::Reverse(r * c));
    sizes.dedup();
    let level_members: Vec<Vec<usize>> = sizes.iter()
        .map(|&s| ks.iter().copied().filter(|&k| (insts[k].tpm_rows, insts[k].tpm_cols) == s).collect())
        .collect();
    let level_logicals: Vec<Vec<Logical>> = level_members.iter().map(|m| logicals(insts, m)).collect();
    let base = &level_logicals[0];
    let first = base[0].first;
    // the image's channels and planes, from its full-resolution level
    let mut ids: Vec<String> = Vec::new();
    let mut infos: HashMap<String, &OpticalPath> = HashMap::new();
    for l in base {
        for p in &l.first.paths {
            if !ids.contains(&p.id) {
                ids.push(p.id.clone());
                infos.insert(p.id.clone(), p);
            }
        }
    }
    natural_order(&mut ids);
    // an associated image (label, overview, ...) is one picture, whatever optical
    // paths its instance lists (a fluorescence slide's label lists its three)
    let side = role.is_some();
    if side {
        ids = vec![String::new()];
    }
    let mut planes: Vec<PlaneKey> = base.iter().flat_map(plane_keys).collect();
    planes.sort();
    planes.dedup();
    if planes.iter().any(|p| matches!(p, PlaneKey::Z(_))) && planes.iter().any(|p| matches!(p, PlaneKey::Index(_))) {
        return Err(err(ErrorKind::Unsupported, format!(
            "{}: focal planes given both by offset and by position in an instance: a layout micro-reader has not seen yet",
            first.path.display())));
    }
    let samples = first.samples;
    let mut levels = Vec::new();
    for (lv, group) in level_logicals.iter().enumerate() {
        let lf = group[0].first;
        let (tile_rows, tile_cols) = (lf.rows, lf.cols);
        if let Some(bad) = group.iter().find(|l| (l.first.rows, l.first.cols) != (tile_rows, tile_cols)) {
            return Err(err(ErrorKind::Unsupported, format!(
                "{}: tiles of {}x{} beside tiles of {}x{} in one level", bad.first.path.display(),
                bad.first.cols, bad.first.rows, tile_cols, tile_rows)));
        }
        let mut grid = TileGrid::new(tile_rows, tile_cols, ids.len(), planes.len(), lf.tpm_rows, lf.tpm_cols);
        let mut codecs: Vec<CodecSpec> = Vec::new();
        let mut duplicates = 0usize;
        let mut short = 0usize;
        let level_planes: Vec<PlaneKey> = {
            let mut v: Vec<PlaneKey> = group.iter().flat_map(plane_keys).collect();
            v.sort();
            v.dedup();
            v
        };
        // a level's planes map onto the image's by key, else by order when they are as many
        let plane_of = |key: PlaneKey| -> Option<usize> {
            planes.iter().position(|&p| p == key)
                .or_else(|| (level_planes.len() == planes.len()).then(|| level_planes.iter().position(|&p| p == key)).flatten())
        };
        for l in group {
            let inst = l.first;
            let codec = match codecs.iter().position(|c| *c == inst.codec) {
                Some(n) => n,
                None => {
                    codecs.push(inst.codec.clone());
                    codecs.len() - 1
                }
            };
            let keys = plane_keys(l);
            let chan: Vec<Option<usize>> = if side {
                vec![Some(0); inst.paths.len()]
            } else {
                inst.paths.iter().map(|p| ids.iter().position(|id| *id == p.id)).collect()
            };
            let (down, across) = (grid.down, grid.across);
            let mut put = |c: Option<usize>, z: Option<usize>, r: i64, col: i64, frame: usize| {
                let (Some(c), Some(z)) = (c, z) else { return };
                if r < 0 || col < 0 || r as usize >= down || col as usize >= across {
                    return;
                }
                let (owner, local) = l.frames[frame];
                let (offset, length) = owner.frames.frames[local][0];
                let slot = grid.slot(c, z, r as usize, col as usize);
                if grid.segments[slot].is_some() {
                    duplicates += 1;
                    return;
                }
                grid.segments[slot] = Some(Segment { file: owner.file, offset, length, codec: codec as u16 });
            };
            match &l.sparse {
                Some(positions) => {
                    for (f, pos) in positions.iter().enumerate().take(l.frames.len()) {
                        let (c0, r0) = (pos.col - 1, pos.row - 1);
                        if c0 % tile_cols as i64 != 0 || r0 % tile_rows as i64 != 0 {
                            return Err(err(ErrorKind::Unsupported, format!(
                                "{}: frame {f} lies off the tile grid (column {}, row {}); a layout micro-reader has not seen yet",
                                inst.path.display(), pos.col, pos.row)));
                        }
                        let p = pos.path.or(if inst.paths.len() == 1 { Some(0) } else { None });
                        let key = match pos.z { Some(z) if keys.iter().any(|k| matches!(k, PlaneKey::Z(_))) => z_key(z),
                                                _ => keys[0] };
                        put(p.and_then(|p| chan[p]), plane_of(key), r0 / tile_rows as i64, c0 / tile_cols as i64, f);
                    }
                }
                None => {
                    let per_plane = down * across;
                    // frames per optical path only when there are frames for each
                    let in_frames = if l.frames.len() <= per_plane * inst.planes { 1 } else { inst.paths.len() };
                    let expected = per_plane * inst.planes * in_frames;
                    if l.frames.len() < expected {
                        short += expected - l.frames.len();
                    }
                    for f in 0..l.frames.len().min(expected) {
                        let col = f % across;
                        let r = (f / across) % down;
                        let z = (f / per_plane) % inst.planes;
                        let p = f / (per_plane * inst.planes);
                        put(chan[p], plane_of(keys[z]), r as i64, col as i64, f);
                    }
                }
            }
        }
        if duplicates > 0 {
            warnings.push(format!("{}: level {lv}: {duplicates} tiles stored twice; the first is read",
                                  lf.path.display()));
        }
        if short > 0 {
            warnings.push(format!("{}: level {lv}: {short} frames missing from what the layout lists; they read as 0",
                                  lf.path.display()));
        }
        let shape = if samples > 1 {
            vec![ids.len(), planes.len(), lf.tpm_rows, lf.tpm_cols, samples]
        } else {
            vec![ids.len(), planes.len(), lf.tpm_rows, lf.tpm_cols]
        };
        let mut extra = Vec::new();
        if let Some((x, y)) = lf.origin {
            extra.push(("origin_mm".to_string(), Value::List(vec![Value::Float(x), Value::Float(y)])));
        }
        if let Some((r, c)) = lf.spacing {
            extra.push(("pixel_spacing_mm".to_string(), Value::List(vec![Value::Float(r), Value::Float(c)])));
        }
        extra.push(("tiles_stored".to_string(), Value::Int(grid.stored() as i64)));
        levels.push(Level { shape, storage: Storage::Grid(grid), codecs, extra });
    }
    let metadata_and_edges = metadata(first, &level_logicals, &ids, &infos, &planes, role, systems, warnings);
    let (metadata, edges) = metadata_and_edges;
    Ok(Image {
        naming, role, index: Vec::new(),
        axes: if samples > 1 { "czyxs" } else { "czyx" },
        dtype: first.dtype, levels, metadata, edges,
    })
}

fn mm(v: f64) -> Quantity {
    Quantity { value: v, unit: "millimeter" }
}

fn text(v: impl Into<String>) -> Value {
    Value::Text(v.into())
}

/// `value` under `name` in `extra`, unless the de-identification profile lists `tag` (DCM-8).
fn put(extra: &mut Vec<(String, Value)>, name: &str, tag: u32, value: Option<Value>) {
    if let Some(v) = value {
        if !deid::is_identifying(tag) {
            extra.push((name.to_string(), v));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn metadata(first: &Inst, levels: &[Vec<Logical>], ids: &[String], infos: &HashMap<String, &OpticalPath>,
            planes: &[PlaneKey], role: Option<&'static str>, systems: &mut Vec<String>,
            warnings: &mut Vec<String>) -> (Metadata, Vec<Edge>) {
    let mut md = Metadata::default();
    let top = Ds::top(&first.df);
    if let Some((r, c)) = first.spacing {
        md.pixel_sizes.push(('x', mm(c)));
        md.pixel_sizes.push(('y', mm(r)));
    }
    let z_values: Vec<f64> = planes.iter().filter_map(|p| match p { PlaneKey::Z(v) => Some(*v as f64 / 1e7), _ => None }).collect();
    if planes.len() > 1 {
        // the planes' own offsets where every plane has one, else the spacing the file gives
        let step = if z_values.len() == planes.len() {
            z_values.windows(2).map(|w| w[1] - w[0]).filter(|&d| d > 0.0).reduce(f64::min)
        } else {
            None
        };
        if let Some(step) = step.or(first.between) {
            md.pixel_sizes.push(('z', mm(step)));
        }
    }
    md.channels = ids.iter().map(|id| {
        let Some(p) = infos.get(id) else { return Channel::default() };
        let mut extra = Vec::new();
        if !id.is_empty() {
            extra.push(("optical_path".to_string(), text(id.clone())));
        }
        if let Some(v) = p.power {
            extra.push(("objective_power".to_string(), Value::Float(v)));
        }
        if let Some(v) = p.na {
            extra.push(("objective_na".to_string(), Value::Float(v)));
        }
        if let Some(v) = &p.illumination {
            extra.push(("illumination".to_string(), text(v.clone())));
        }
        Channel {
            name: p.description.clone().or_else(|| Some(id.clone()).filter(|s| !s.is_empty())),
            color: None, emission: None,
            excitation: p.wavelength.map(|w| Quantity { value: w, unit: "nanometer" }),
            extra,
        }
    }).collect();
    // what the image is and where it came from (UIDs: the profile's Retain UIDs Option)
    let e = &mut md.extra;
    put(e, "image_type", IMAGE_TYPE, Some(Value::List(first.image_type.iter().map(|s| text(s.clone())).collect())));
    put(e, "photometric_interpretation", PHOTOMETRIC, Some(text(first.photometric.clone())));
    let mut syntaxes: Vec<String> = levels.iter().flatten().map(|l| l.first.df.transfer_syntax.clone()).collect();
    syntaxes.sort();
    syntaxes.dedup();
    e.push(("transfer_syntaxes".into(), Value::List(syntaxes.into_iter().map(text).collect())));
    put(e, "extended_depth_of_field", EDF, Some(Value::Bool(first.edf)));
    put(e, "specimen_label_in_image", LABEL_IN_IMAGE, top.text(LABEL_IN_IMAGE).map(|s| Value::Bool(s.trim() == "YES")));
    put(e, "burned_in_annotation", BURNED_IN, top.text(BURNED_IN).map(|s| Value::Bool(s.trim() == "YES")));
    put(e, "dimension_organization", DIM_ORG, top.text(DIM_ORG).map(text));
    put(e, "manufacturer", MANUFACTURER, top.text(MANUFACTURER).map(text));
    put(e, "model", MODEL, top.text(MODEL).map(text));
    put(e, "software_versions", SOFTWARE, Some(top.texts(SOFTWARE)).filter(|v| !v.is_empty())
        .map(|v| Value::List(v.into_iter().map(text).collect())));
    put(e, "study_uid", STUDY_UID, top.text(STUDY_UID).map(text));
    put(e, "series_uid", SERIES_UID, Some(text(first.series_uid.clone())));
    put(e, "frame_of_reference_uid", FOR_UID, first.for_uid.clone().map(text));
    let sops: Vec<Value> = levels.iter().flatten().filter_map(|l| l.first.sop_uid.clone()).map(text).collect();
    put(e, "sop_instance_uids", SOP_INSTANCE, Some(Value::List(sops)));
    let specimens: Vec<Value> = top.items(SPECIMEN_DESCRIPTION).iter().filter_map(|s| s.text(SPECIMEN_UID)).map(text).collect();
    if !specimens.is_empty() {
        put(e, "specimen_uids", SPECIMEN_UID, Some(Value::List(specimens)));
    }
    // where it lies on the slide (DCM-6 = a)
    let mut edges = Vec::new();
    // the orientation most levels give (Hologic's base level contradicts its others)
    let mut counts: Vec<([f64; 6], usize)> = Vec::new();
    for lv in levels {
        if let Some(o) = lv[0].first.orientation {
            match counts.iter_mut().find(|c| c.0 == o) {
                Some(c) => c.1 += 1,
                None => counts.push((o, 1)),
            }
        }
    }
    counts.sort_by_key(|c| std::cmp::Reverse(c.1));
    let orientation = counts.first().map(|c| c.0);
    if counts.len() > 1 {
        let o = orientation.unwrap();
        for (lv, l) in levels.iter().enumerate() {
            if l[0].first.orientation.is_some_and(|x| x != o) {
                warnings.push(format!(
                    "{}: level {lv} gives the orientation {:?} on the slide, the image's other levels {:?}; \
                     the majority is used", l[0].first.path.display(), l[0].first.orientation.unwrap(), o));
            }
        }
    }
    if let Some((ox, oy)) = first.origin {
        md.stage_position.push(('x', mm(ox)));
        md.stage_position.push(('y', mm(oy)));
    }
    let placed = role.is_none() || first.spacing.is_some();
    if let (Some(o), Some((ox, oy)), Some(uid), true, Some(_)) = (orientation, first.origin, &first.for_uid, placed, first.spacing) {
        let system = match systems.iter().position(|s| s == uid) {
            Some(n) => n,
            None => {
                systems.push(uid.clone());
                systems.len() - 1
            }
        };
        let oz = z_values.first().copied().unwrap_or(0.0);
        if o == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            md.position = vec![('x', mm(ox)), ('y', mm(oy))];
            md.coordinate_system = Some(system);
        } else {
            edges.push(Edge { system, matrix: [[o[0], o[3], 0.0, ox], [o[1], o[4], 0.0, oy], [o[2], o[5], 1.0, oz]] });
        }
    }
    (md, edges)
}

#[cfg(test)]
mod tests {
    use super::tags::*;
    use crate::dicom::dict::tag_of;

    #[test]
    fn colour_transform_of_a_codestream() {
        use super::codestream_mct;
        // SOC, SIZ (length 6), COD with mct 1 / 0
        let cs = |mct: u8| [vec![0xFF, 0x4F, 0xFF, 0x51, 0, 6, 0, 0, 0, 0],
                            vec![0xFF, 0x52, 0, 12, 0, 0, 0, 1, mct, 5, 4, 4, 0, 0]].concat();
        assert_eq!(codestream_mct(&cs(1)), Some(true));
        assert_eq!(codestream_mct(&cs(0)), Some(false));
        assert_eq!(codestream_mct(b"not a codestream"), None);
    }

    #[test]
    fn tag_numbers_are_the_dictionary_s() {
        for (kw, tag) in [
            ("SOPClassUID", SOP_CLASS), ("SOPInstanceUID", SOP_INSTANCE), ("ImageType", IMAGE_TYPE),
            ("Manufacturer", MANUFACTURER), ("ManufacturerModelName", MODEL), ("SoftwareVersions", SOFTWARE),
            ("StudyInstanceUID", STUDY_UID), ("SeriesInstanceUID", SERIES_UID), ("SeriesNumber", SERIES_NUMBER),
            ("InstanceNumber", INSTANCE_NUMBER), ("FrameOfReferenceUID", FOR_UID),
            ("DimensionOrganizationType", DIM_ORG), ("ConcatenationUID", CONCAT_UID),
            ("ConcatenationFrameOffsetNumber", CONCAT_OFFSET), ("SamplesPerPixel", SAMPLES),
            ("PhotometricInterpretation", PHOTOMETRIC), ("PlanarConfiguration", PLANAR), ("Rows", ROWS),
            ("Columns", COLUMNS), ("PixelSpacing", PIXEL_SPACING), ("BitsAllocated", BITS_ALLOCATED),
            ("PixelRepresentation", PIXEL_REPRESENTATION), ("BurnedInAnnotation", BURNED_IN),
            ("TotalPixelMatrixColumns", TPM_COLUMNS), ("TotalPixelMatrixRows", TPM_ROWS),
            ("TotalPixelMatrixOriginSequence", TPM_ORIGIN), ("SpecimenLabelInImage", LABEL_IN_IMAGE),
            ("ExtendedDepthOfField", EDF), ("ImageOrientationSlide", ORIENTATION),
            ("OpticalPathSequence", OPTICAL_PATHS), ("OpticalPathIdentifier", OPTICAL_PATH_ID),
            ("OpticalPathDescription", OPTICAL_PATH_DESCRIPTION), ("ObjectiveLensPower", OBJECTIVE_POWER),
            ("ObjectiveLensNumericalAperture", OBJECTIVE_NA),
            ("OpticalPathIdentificationSequence", OPTICAL_PATH_ID_SEQ),
            ("PlanePositionSlideSequence", PLANE_POSITION_SLIDE),
            ("ColumnPositionInTotalImagePixelMatrix", COLUMN_POSITION),
            ("RowPositionInTotalImagePixelMatrix", ROW_POSITION),
            ("TotalPixelMatrixFocalPlanes", FOCAL_PLANES), ("IlluminationWaveLength", ILLUMINATION_WAVELENGTH),
            ("IlluminationTypeCodeSequence", ILLUMINATION_TYPE), ("CodeMeaning", CODE_MEANING),
            ("XOffsetInSlideCoordinateSystem", X_OFFSET), ("YOffsetInSlideCoordinateSystem", Y_OFFSET),
            ("ZOffsetInSlideCoordinateSystem", Z_OFFSET), ("SpecimenDescriptionSequence", SPECIMEN_DESCRIPTION),
            ("SpecimenUID", SPECIMEN_UID), ("SharedFunctionalGroupsSequence", SHARED_GROUPS),
            ("PerFrameFunctionalGroupsSequence", PER_FRAME_GROUPS), ("PixelMeasuresSequence", PIXEL_MEASURES),
            ("SpacingBetweenSlices", SPACING_BETWEEN_SLICES), ("DirectoryRecordSequence", DIRECTORY_RECORDS),
            ("DirectoryRecordType", DIRECTORY_RECORD_TYPE), ("ReferencedFileID", REFERENCED_FILE_ID),
            ("MediaStorageSOPClassUID", MEDIA_STORAGE_SOP_CLASS),
        ] {
            assert_eq!(tag_of(kw), Some(tag), "{kw}");
        }
    }
}
