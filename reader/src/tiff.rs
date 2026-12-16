//! The TIFF family through the Rust API: `micro_reader_formats::tiff::model::ImageModel`
//! (Workplan MR25, MR56: the images and read plans in Rust) and the read engine, as
//! micro-reader's Python wrapper (`backends/_tiff_model.py`) drives them.
//!
//! Plain TIFF, OME-TIFF in one file or in a set its metadata file lists, ImageJ, LSM,
//! STK, the whole-slide variants (SVS, NDPI, SCN, BIF, QPTIFF, Philips, ...),
//! Micro-Manager and NDTiff stacks: whatever the model reads.
//!
//! A member of an OME-TIFF set whose `BinaryOnly` stub points to the set's metadata
//! file opens that file instead (`Opened::Instead`), as in Python.
//!
//! An OME-TIFF whose OME-XML places its images in a plate opens, with `plates`, as the
//! companion it is (`companion`).
//!
//! An older scanR plate's data file opens its plate's descriptor (`Opened::Instead`);
//! with `plates` off, it is read as the plane it is. Files whose segments the engine does not decode (the
//! model's `served`) and damaged files Python reads with tifffile are refused too.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use micro_reader_codecs::decode::HAS_LIBJPEG_TURBO;
use micro_reader_formats::tiff::model::{self as tm, ImageModel, Input, Nodata, Options, TImage};
use micro_reader_formats::tiff::page::{page, Page};
use micro_reader_formats::tiff::{kinds, series, structure};

use crate::engine::{self, Engine};
use crate::{engine_error, engine_rows, fold_read_samples, DType, Error, ErrorKind, FormatFile, ImageInfo, LevelInfo,
            Metadata, OpenOptions, ReadContext, Result};

/// The canonical axes, as the Python API's `axes="canonical"` gives them.
const CANONICAL: [char; 5] = ['t', 'c', 'z', 'y', 'x'];

/// What opening a TIFF gives: the file, the set's metadata file to open instead, or
/// (an OME-TIFF plate) the file read as the companion it is.
pub enum Opened {
    File(Box<TiffFile>),
    Instead(std::path::PathBuf),
    Plate(Box<crate::companion::CompanionFile>),
}

pub struct TiffFile {
    model: ImageModel,
    path: String,
    /// the model's images listed as the file's images, in order
    listed: Vec<usize>,
    /// per listed image: the model's images of its levels, full resolution first
    levels: Vec<Vec<usize>>,
    /// the engine's number of each of the model's files, opened when first read
    files: Mutex<HashMap<usize, u64>>,
    /// what opening warned about before the model (a stub's metadata file not followed)
    early: Vec<crate::Warning>,
    /// per listed image: its plate index, when its OME-XML places it in a plate (an
    /// OME-TIFF whose planes are all its own, opened with `plates`: `put_plate`)
    plate_index: Vec<Option<Vec<(&'static str, i64)>>>,
    plates: Vec<crate::Plate>,
}

fn refused(path: &str, what: &str) -> Error {
    Error::new(ErrorKind::Unsupported, format!(
        "{path}: {what}: not in micro-reader's Rust API yet (micro-reader's Python API reads it)"))
}

/// The size of the image's `s` axis (1 without one).
fn samples(im: &TImage) -> usize {
    im.axes.chars().position(|a| a == 's').map_or(1, |p| im.shape[p] as usize)
}

/// An image's shape over (t, c, z, y, x), its samples not folded (the OME-XML's sizes).
fn stored_shape(im: &TImage) -> [u64; 5] {
    CANONICAL.map(|a| im.axes.chars().position(|x| x == a).map_or(1, |p| im.shape[p]))
}

/// An image's shape over (t, c, z, y, x), its samples folded into c.
fn canonical_shape(im: &TImage) -> Vec<usize> {
    let mut out: Vec<usize> = CANONICAL.iter().map(|&a| {
        im.axes.chars().position(|x| x == a).map_or(1, |p| im.shape[p] as usize)
    }).collect();
    out[1] *= samples(im);
    out
}

impl TiffFile {
    pub fn open(path: &Path, options: &OpenOptions, engine: &Engine) -> Result<Opened> {
        Self::open_as(path, options, engine, true)
    }

    /// A TIFF read as a plain member of something else (a plate's plane, a slide's
    /// file): no OME set or older scanR plate it belongs to is followed (Python
    /// `tiff.open(companion=False)`).
    pub fn open_member(path: &Path, engine: &Engine) -> Result<Opened> {
        Self::open_as(path, &OpenOptions { mosaic: false, plates: false, ..Default::default() }, engine, false)
    }

    fn open_as(path: &Path, options: &OpenOptions, _engine: &Engine, companion: bool) -> Result<Opened> {
        let text = path.display().to_string();
        // as `ImageModel::open`, keeping the parse for the checks of micro-reader's
        // Python API before its model (`tiff._open`)
        // what tifffile raises, as micro-reader's `_truncation_guard` words it
        let (st, m) = structure::open_mapped(path).map_err(|e| match e.kind {
            ErrorKind::NotFormat(what) => Error::new(ErrorKind::Malformed, format!(
                "{}: {what}: {}", micro_reader_formats::text::repr(&text), e.message)),
            _ => e,
        })?;
        let r = m.reader(st.header);
        if !st.warnings.is_empty() || st.ifds.is_empty() {
            let why = st.warnings.first().cloned().unwrap_or_else(|| "no pages".into());
            // corrupt, in the Python model's words without tifffile (`tiff._tifffile_or_refuse`);
            // tifffile may read what is intact of such a file (a known gap of the crate)
            return Err(Error::new(ErrorKind::Malformed, format!(
                "{}: {why} (truncated file?)", micro_reader_formats::text::repr(&text))));
        }
        // a truncated file: the last page's directory, or the next one it points to, cut
        let last = st.ifds.last().expect("pages checked above");
        match structure::next_after(&r, &st.header, last.offset) {
            None => return Err(Error::new(ErrorKind::Malformed, format!(
                "{text}: the last page's directory ends early (truncated file?)"))),
            Some(next) if next >= m.len => return Err(Error::new(ErrorKind::Malformed, format!(
                "{text}: page {} is past the end of the file (byte {next} of {}): truncated file?",
                st.ifds.len(), m.len))),
            Some(_) => {}
        }
        let flags = series::file_flags(&r, &st);
        let pages: Vec<Page> = st.ifds.iter().enumerate()
            .map(|(k, i)| page(&r, i, k, flags.0, flags.1, flags.2)).collect();
        let mm = st.ifds.first().filter(|i| i.tags.iter().any(|t| t.code == 51123)).map(|_| kinds::mm_header(&r));
        let kinds = series::kinds_with(&r, &st, path, &pages, mm.as_ref());
        let mut early_warnings: Vec<crate::Warning> = Vec::new();
        let mut own_plate: Option<crate::companion::OwnPlate> = None;
        if !companion {
            // a member: read as the TIFF it is
        } else if kinds.contains(&"ome") {
            // as micro-reader's Python `tiff._open`: tifffile's `is_micromanager` is the
            // first page's MicroManagerMetadata tag (Micro-Manager splits its files by
            // size, mid-timepoint, so they are no members of a set)
            let micromanager = mm.is_some();
            let xml = pages[0].description.as_str();
            let shapes: Vec<(u64, u64, u64, Option<&str>)> = pages.iter()
                .map(|p| (p.imagelength, p.imagewidth, p.samplesperpixel, p.dtype)).collect();
            let (followed, said) = micro_reader_formats::companion_files::follow(path, xml, &shapes, 4, HAS_LIBJPEG_TURBO);
            let q = |s: &str| micro_reader_formats::text::repr(s);
            let mut warned: Vec<crate::Warning> = said.into_iter().map(|(k, w)| crate::Warning::of_kind(k, w)).collect();
            match followed {
                // a member of a set: the metadata file its BinaryOnly stub points to opens
                // it (`companion.metadata_file_of`)
                Ok(Some((target, _, _))) if options.multifile && !micromanager => return Ok(Opened::Instead(target)),
                Err((why, written)) if options.multifile && !micromanager => {
                    // a file its set does not list (a plate's calibration image) is not damaged
                    let kind = if why == "does not list it" { ErrorKind::Unsupported } else { ErrorKind::Malformed };
                    return Err(Error::new(kind, format!(
                        "{} keeps its metadata in {}, which {why}: the set it belongs to cannot be opened. \
                         multifile=False opens this file alone.", q(&text), q(&written))));
                }
                // CO-2: the file alone, its metadata from the file its stub points to
                // (`companion.member_view`)
                Ok(Some((target, companion, key))) => {
                    let at = target.display().to_string();
                    if options.independent_files {
                        warned.push(crate::Warning::of_kind("composite", crate::folders::independent_warning(
                            path, &format!("the OME-TIFF set of {}", q(&at)), true)));
                    }
                    let f = crate::companion::CompanionFile::member(path, companion, &key, &at, warned)?;
                    return Ok(Opened::Plate(Box::new(f)));
                }
                Err((why, written)) => {
                    warned.push(crate::Warning::new(crate::Category::Companion, format!(
                        "{} keeps its metadata in the companion {}, which {why}: it opens with default pixel \
                         sizes. Open the companion file to read the whole set.", q(&text), q(&written))));
                    early_warnings.extend(warned);
                }
                // a multi-file OME-TIFF opened alone: only the planes it holds
                // (`companion.single_file_view`)
                Ok(None) if !options.multifile && !micromanager => {
                    if let Some(mut f) = crate::companion::CompanionFile::single_file(path, &shapes)? {
                        if options.independent_files {
                            f.warn(crate::Warning::of_kind("composite", crate::folders::independent_warning(
                                path, "a multi-file OME-TIFF set (its OME-XML lists planes in other files)", true)));
                        }
                        return Ok(Opened::Plate(Box::new(f)));
                    }
                }
                Ok(None) => {}
            }
            // a plate its own OME-XML describes: read as the companion it is
            // (`tiff._ome_plate`); without one placed image, as a TIFF. When every plane
            // is the file's own, the images below with the plate put on (`put_plate`)
            if options.plates && options.multifile && xml.contains("<Plate") {
                own_plate = crate::companion::own_plate(path)?;
                if own_plate.is_none() {
                    if let Some(f) = crate::companion::CompanionFile::ome_plate(path)? {
                        return Ok(Opened::Plate(Box::new(f)));
                    }
                }
            }
        } else if options.multifile {
            // a data file of an older scanR plate (no OME companion): its descriptor opens
            // the plate; with multifile=False, this one plane
            if let Some(target) = micro_reader_formats::plates::scanr::old_plate_of(path) {
                return Ok(Opened::Instead(target));
            }
        }
        let (kind, found) = series::series_with(&r, &st, path, &pages, mm.as_ref(), flags, &[]);
        let Some(found) = found else {
            // where tifffile raises (an NDTiff index or OME-XML it refuses, vendor metadata
            // it cannot read): the Python model's words without tifffile (`_tiff_rust`)
            return Err(Error::new(ErrorKind::Malformed, format!(
                "{}: its {kind} metadata cannot be read, so its images cannot be laid out",
                micro_reader_formats::text::repr(&text))));
        };
        let inp = Input { path, r: &r, st: &st, pages: &pages, kinds: &kinds, series: &found, mm: mm.as_ref(),
                          flags, plain: false };
        // resolutions="all": the model's indices hold "resolution" (its warnings name it, as
        // Python's do); the levels are listed by `levels::AllLevels`, so only the full
        // resolutions are listed here
        let opts = Options { mosaic: options.mosaic, all_levels: options.all_resolutions, rename: options.rename.clone(),
                             turbo: HAS_LIBJPEG_TURBO, path_text: text.clone() };
        let model = ImageModel::build(&inp, &opts)?;
        if let Some(why) = &model.served {
            return Err(refused(&text, &format!("a TIFF whose segments the read engine does not decode ({why})")));
        }
        if options.independent_files && model.files().len() > 1 {
            // a Micro-Manager stack split by size, or an OME-TIFF set the companion reader
            // does not read: one file of it is no image of its own
            return Err(Error::new(ErrorKind::Unsupported, format!(
                "{}: its images continue in {} other files, so independent_files=True cannot read it alone. \
                 Open it without independent_files", micro_reader_formats::text::repr(&text), model.files().len() - 1)));
        }
        let listed: Vec<usize> = (0..model.images.len()).filter(|&k| model.images[k].listed
            && !model.images[k].index.iter().any(|(n, v)| *n == "resolution" && *v > 0)).collect();
        let levels = listed.iter().map(|&k| {
            let p = &model.images[k].pyramid;
            if p.is_empty() { vec![k] } else { p.clone() }
        }).collect();
        let n = listed.len();
        let mut file = Self { model, path: text, listed, levels, files: Mutex::new(HashMap::new()),
                              early: early_warnings, plate_index: vec![None; n], plates: Vec::new() };
        if let Some(plan) = own_plate {
            if !file.put_plate(plan) {
                // the images do not match the OME-XML's: the plate read as the companion
                // it is, as before
                if let Some(f) = crate::companion::CompanionFile::ome_plate(path)? {
                    return Ok(Opened::Plate(Box::new(f)));
                }
            }
        }
        Ok(Opened::File(Box::new(file)))
    }

    /// The plate of an OME-TIFF whose every plane is its own (`companion::own_plate`) put
    /// on its images (Python `tiff._put_plate`): each image of a field takes its plate
    /// index, its levels with it (issue #40), and the images go in plate order, as the
    /// companion reader gives them. False, nothing changed, when the images are not the
    /// OME-XML's (a series left out, another shape).
    fn put_plate(&mut self, plan: crate::companion::OwnPlate) -> bool {
        let series_of = |im: &TImage| im.index.iter().find(|(k, _)| *k == "series").map(|(_, v)| *v as usize);
        let mut at: HashMap<usize, usize> = HashMap::new();
        for (k, &m) in self.listed.iter().enumerate() {
            match series_of(&self.model.images[m]) {
                Some(s) if !at.contains_key(&s) => { at.insert(s, k); }
                _ => return false,
            }
        }
        if plan.shapes.iter().any(|(s, shape)| at.get(s).is_none_or(|&k| stored_shape(&self.model.images[self.listed[k]]) != *shape)) {
            return false;
        }
        let mut index: Vec<Option<Vec<(&'static str, i64)>>> = vec![None; self.listed.len()];
        for (s, ix) in plan.index {
            index[at[&s]] = Some(ix);
        }
        let mut order: Vec<usize> = (0..self.listed.len()).collect();
        let series: Vec<usize> = self.listed.iter().map(|&m| series_of(&self.model.images[m]).unwrap_or(0)).collect();
        order.sort_by_key(|&k| (index[k].is_none(), index[k].as_ref().map(|v| v.iter().map(|x| x.1).collect::<Vec<_>>())
            .unwrap_or_default(), series[k]));
        self.listed = order.iter().map(|&k| self.listed[k]).collect();
        self.levels = order.iter().map(|&k| self.levels[k].clone()).collect();
        self.plate_index = order.iter().map(|&k| index[k].clone()).collect();
        self.plates = plan.plates;
        self.early.extend(plan.warnings);
        true
    }

    /// The engine's number of the model's file `k`, opened now if not yet.
    fn engine_file(&self, engine: &Engine, k: usize) -> Result<u64> {
        let mut files = self.files.lock().unwrap();
        if let Some(&id) = files.get(&k) {
            return Ok(id);
        }
        let path = self.model.files().get(k).cloned().ok_or_else(|| Error::new(ErrorKind::Malformed,
            format!("{}: a read plan names file {k}, which the model does not list", self.path)))?;
        let name = path.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
            format!("{}: the read engine needs a path in Unicode", path.display())))?;
        let id = engine.files.open(name).map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", path.display())))?;
        files.insert(k, id);
        Ok(id)
    }

    /// `region` over (t, stored c, z, y, x) of the model's image `k` into an output of
    /// byte `strides` along (t, stored c, z, y, x, sample).
    fn read_stored(&self, cx: &ReadContext<'_>, k: usize, region: &[(usize, usize)], strides: &[i64; 6],
                   out: &mut [u8]) -> Result<()> {
        let im = &self.model.images[k];
        let s = samples(im);
        let (mut reg, mut str_) = (Vec::new(), Vec::new());
        for a in im.axes.chars() {
            let (r, st) = match a {
                't' => (region[0], strides[0]),
                'c' => (region[1], strides[1]),
                'z' => (region[2], strides[2]),
                'y' => (region[3], strides[3]),
                'x' => (region[4], strides[4]),
                's' => (region.get(5).copied().unwrap_or((0, s)), strides[5]),
                other => return Err(Error::new(ErrorKind::Malformed, format!(
                    "{}: image axis {other:?} is not one of tczyxs", self.path))),
            };
            reg.push((r.0 as u64, r.1 as u64));
            str_.push(st);
        }
        let plan = self.model.plan(k, &reg, &str_, tm::RAW_TASK_BYTES)?;
        if plan.fill {
            let st = &self.model.stores[im.stored];
            fill(out, im.dtype, st.nodata);
        }
        if plan.rows.is_empty() {
            crate::count_decoded(0); // nothing stored there: nothing read
            return Ok(());
        }
        let st = &self.model.stores[im.stored];
        let spec = st.codec.as_ref().ok_or_else(|| Error::new(ErrorKind::Malformed,
            format!("{}: {}: a read plan without a codec", self.path, im.name)))?;
        let addr = out.as_mut_ptr() as usize;
        let flat = engine_rows(&plan.rows, addr, |f| Ok(self.engine_file(cx.engine, f as usize)? as i64))?;
        let tables = plan.tables.iter().map(|t| t.as_ref().clone()).collect();
        let plan = engine::Plan::new(&flat, vec![codec(spec)?], tables, (addr, out.len())).map_err(engine_error)?;
        cx.read_jobs(&plan).map_err(engine_error)?;
        Ok(())
    }
}

/// `out` (values of `dtype`, native byte order) all set to the no-data value.
fn fill(out: &mut [u8], dtype: &str, nodata: Nodata) {
    let v = match nodata {
        Nodata::Int(i) => i as f64,
        Nodata::Float(f) => f,
    };
    if v == 0.0 {
        out.fill(0);
        return;
    }
    let one: Vec<u8> = match dtype {
        "uint8" => vec![v as u8],
        "uint16" => (v as u16).to_ne_bytes().to_vec(),
        "int16" => (v as i16).to_ne_bytes().to_vec(),
        "uint32" => (v as u32).to_ne_bytes().to_vec(),
        "int32" => (v as i32).to_ne_bytes().to_vec(),
        "float32" => (v as f32).to_ne_bytes().to_vec(),
        "float64" => v.to_ne_bytes().to_vec(),
        _ => return,
    };
    for chunk in out.chunks_exact_mut(one.len()) {
        chunk.copy_from_slice(&one);
    }
}

/// The engine's codec for the TIFF model's codec (`_tiff_model.codec_spec`).
pub(crate) fn codec(c: &tm::Codec) -> Result<engine::Codec> {
    use micro_reader_codecs::decode::JpegColour;
    let kind = engine::Kind::parse(c.kind).ok_or_else(|| Error::new(ErrorKind::Unsupported,
        format!("codec {:?}: not one the read engine decodes", c.kind)))?;
    let colour = JpegColour::parse(c.colour).ok_or_else(|| Error::new(ErrorKind::Malformed,
        format!("JPEG colour {:?}", c.colour)))?;
    let out = engine::Codec {
        kind, itemsize: c.itemsize, samples: c.samples, predictor: c.predictor, big_endian: c.big_endian,
        colour, jpeg_header: c.jpeg_header, eer: c.eer,
        gap: if c.kind == "raw" { tm::SEPARATE_READ_BYTES } else { 32 << 10 },
        bgr: false, hdf5: Vec::new(), hdf5_mask: 0, bits: c.bits, reverse_bits: c.reverse_bits,
        scaled: c.scaled.map(|(stored, signed, square, scale)| engine::Scaled { stored, signed, square, scale }),
        // a strip or tile above the threshold is streamed by rows where the codec allows
        // (Python `_memory.should_stream`); the engine decodes it whole where it cannot
        // JPEG (cut at its restart markers), JPEG 2000 and JPEG XL above it by area, in
        // bands within the budget (`czi.rs` does the same for subblocks)
        row_bytes: 0,
        area: if matches!(c.kind, "jpeg" | "jpeg2k" | "jxl") { (8usize << 20).min(crate::memory::limit() / 4) } else { 0 },
        stream: if matches!(c.kind, "zlib" | "lzw" | "zstd" | "packbits" | "lzma" | "jpeg" | "jpeg2k" | "jxl") {
            crate::memory::stream_threshold()
        } else {
            0
        },
    };
    out.check().map_err(engine_error)?;
    Ok(out)
}

impl FormatFile for TiffFile {
    /// The other files of a multi-file OME-TIFF set the images' planes are in (Python
    /// `_tiff_model.ModelImage._member_paths`); none for one file and for Micro-Manager
    /// stacks, which `group_files` groups by their names.
    fn member_files(&self) -> Vec<PathBuf> {
        let files = self.model.files();
        self.listed.iter().flat_map(|&k| self.model.stores[self.model.images[k].stored].member_files.iter())
            .filter_map(|&f| files.get(f as usize).cloned()).collect()
    }

    fn format(&self) -> &str {
        self.model.format
    }

    fn images(&self) -> Vec<ImageInfo> {
        self.listed.iter().zip(&self.levels).zip(&self.plate_index).map(|((&k, levels), plate)| {
            let im = &self.model.images[k];
            let dt = crate::dtype_of(im.dtype);
            // a plate's field: its plate index, the model's "resolution" kept
            let index = match plate {
                Some(p) => p.iter().copied().chain(im.index.iter().copied().filter(|(n, _)| *n == "resolution")).collect(),
                None => im.index.clone(),
            };
            ImageInfo {
                name: im.name.clone(),
                index,
                axes: "tczyx".into(),
                native_axes: im.axes.clone(),
                samples: samples(im),
                dtype: dt.unwrap_or(DType::U8),
                // the model keeps its segment sizes to itself: (0, 0), not known here
                levels: levels.iter().map(|&j| LevelInfo { shape: canonical_shape(&self.model.images[j]), tile: (0, 0) })
                    .collect(),
                own_name: im.own_name.clone(),
                main_scan: im.main_scan,
                role: None,
                label: im.label.clone(),
                attachment: false,
                unreadable: dt.is_none().then(|| format!(
                    "pixel type {}: not one of the Rust API's types yet", im.dtype)),
            }
        }).collect()
    }

    /// `_tiff_model.ModelImage.read_unit`: the model's (none for uncompressed pages,
    /// read exactly).
    /// `_tiff_model.ModelImage.exact_reads`: uncompressed pages.
    fn exact_reads(&self, image: usize, level: usize) -> bool {
        self.levels.get(image).and_then(|l| l.get(level))
            .is_some_and(|&k| self.model.stores[self.model.images[k].stored].raw)
    }

    fn read_unit(&self, image: usize, level: usize) -> Option<Vec<usize>> {
        let unit = self.model.images[*self.levels[image].get(level)?].read_unit.as_ref()?;
        (!unit.is_empty()).then(|| unit.iter().map(|&n| n as usize).collect())
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        self.early.iter().cloned().chain(self.model.warnings.iter().map(|w| crate::Warning::of_kind(w.kind, w.text.clone())))
            .collect()
    }

    fn metadata(&self, image: usize) -> Result<Metadata> {
        let Some(m) = self.model.metadata(self.listed[image], true)? else { return Ok(Metadata::default()) };
        // the model names the system ("stage", "slide"); its index among the declared ones
        let coordinate_system = m.system.and_then(|s| self.coordinate_systems().iter().position(|c| c.id == s));
        Ok(Metadata { pixel_sizes: m.pixel_sizes, channels: m.channels, position: m.position,
                      index_values: m.index_values, coordinate_system, stage_position: m.stage_position,
                      // the planes' time stamps against the declared step (Python warns it
                      // when it reads the metadata)
                      warnings: m.warnings.into_iter().map(|t| crate::Warning::new(crate::Category::User, t)).collect(),
                      ..Default::default() })
    }

    /// Each timepoint's position, from its first OME Plane (issue #40, point 6).
    fn plane_positions(&self, image: usize) -> Result<Option<crate::PlanePositions>> {
        let Some(m) = self.model.metadata(self.listed[image], true)? else { return Ok(None) };
        let Some(mut p) = crate::PlanePositions::per_timepoint(&m.position, &m.timepoints) else { return Ok(None) };
        p.coordinate_system = m.system.and_then(|s| self.coordinate_systems().iter().position(|c| c.id == s));
        Ok(Some(p))
    }

    /// The plate its OME-XML describes (`put_plate`); none otherwise.
    fn plates(&self) -> Vec<crate::Plate> {
        self.plates.clone()
    }

    /// `_tiff_model._declare_coordinate_systems`: "stage" for an OME-TIFF, "slide" for
    /// the slide variants whose metadata places the slide (SVS, SCN, QPTIFF).
    fn coordinate_systems(&self) -> Vec<micro_reader_formats::spatial::CoordinateSystem> {
        use micro_reader_formats::spatial::{system_id, CoordinateSystem};
        let mut out = Vec::new();
        if self.model.format == "ome-tiff" {
            out.push(CoordinateSystem::new(system_id("stage", &[])));
        }
        if ["svs", "scn", "qpi"].contains(&self.model.variant) {
            out.push(CoordinateSystem::new(system_id("slide", &[])));
        }
        out
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        let k = self.levels[image][level];
        let im = &self.model.images[k];
        let item = crate::dtype_of(im.dtype).map_or(1, |d| d.itemsize());
        // only the samples asked for (a sixth range in `stored`)
        fold_read_samples(region, samples(im), item, out, |stored, strides, buf| {
            self.read_stored(cx, k, stored, &strides, buf)
        })
    }

    fn close(&self, engine: &Engine) {
        for (_, id) in self.files.lock().unwrap().drain() {
            engine.cache.lock().unwrap().forget(id);
            engine.files.close(id);
        }
    }
}
