//! micro-reader as a Rust library (Workplan MR38, decision MR-11 = c).
//!
//! Open a microscopy file, list its images with their resolution levels and
//! metadata, and read regions, all in Rust: the formats' parsers and image models
//! come from `micro-reader-formats`, the pixels from the read engine (`engine`),
//! which reads, decodes and places every piece of a region in one call on its own
//! threads.  Rust programs (micro-glancer, Workplan V12; dyna's engine, DR10) use
//! this API directly; micro-reader's Python package reaches the same engine through
//! its binding, micro-reader-core.
//!
//! ```no_run
//! let file = micro_reader::open("slide.czi")?;
//! let image = &file.images()[0];
//! let level = image.levels.len() - 1;                 // the smallest level
//! let region: Vec<(usize, usize)> = image.levels[level].shape.iter().map(|&n| (0, n)).collect();
//! let pixels = file.read_vec(0, level, &region)?;      // C order over t, c, z, y, x
//! # Ok::<(), micro_reader::Error>(())
//! ```
//!
//! Each format plugs in through [`FormatFile`] over its own model (decision V-5 = b).
//! A format that is not behind this API yet is refused by name; it never falls back
//! to Python.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

pub mod cache;
pub mod engine;
pub mod files;
pub mod folders;
pub mod groups;
#[cfg(feature = "json")]
pub mod json;
pub mod outline;
mod levels;
pub mod hdf5_filters;
pub mod index;
pub mod klb;
pub mod memory;
pub mod leica_frames;
pub mod oif_planes;
pub mod picture;
pub mod present;
pub mod select;
pub mod settings;
pub mod stepped;

mod cellh5;
mod companion;
mod czi;
mod dicom;
mod gatan;
mod hdf5;
mod lambda;
mod lif;
mod metamorph;
mod mrxs;
mod micromanager;
mod native;
mod ndpis;
mod nd2;
mod oif;
mod oir;
mod omp2info;
mod planes;
mod single;
mod plates;
mod tiff;
mod trestle;
mod vms;
mod vsi;

pub use micro_reader_formats::error::{Error, ErrorKind, Result};
pub use micro_reader_formats::model::{Category, Channel, DType, Metadata, PlanePositions, Quantity, Warning};
pub use micro_reader_formats::spatial::{self, Acquisition, CoordinateSystem, Endpoint, Plate, Transform,
                                        Transformation, Well};

use engine::Engine;

/// Decoded segments the default reader may keep (bytes), and the largest one it keeps.
pub const DEFAULT_CACHE_LIMIT: usize = 256 << 20;
pub const DEFAULT_ITEM_LIMIT: usize = 16 << 20;

/// One resolution level of an image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LevelInfo {
    /// over the image's `axes` (samples folded into c)
    pub shape: Vec<usize>,
    /// (rows, columns) of the largest stored tile: a reader's natural read size;
    /// (0, 0) when the format model does not say
    pub tile: (usize, usize),
}

/// One image of a file, as micro-reader's Python `File.images` lists it.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageInfo {
    /// the image's name by micro-reader's naming rule (MR-2, `micro_reader_formats::naming`)
    pub name: String,
    /// the image's index values ("series", "tile", ...) in index order; "resolution"
    /// (0) in every image's when any image of the file is a pyramid
    pub index: Vec<(&'static str, i64)>,
    /// one letter per axis, "tczyx" (the canonical order of micro-reader's Python API)
    pub axes: String,
    /// the image's own axes, as the file stores them (letters of "tczyxs", slowest
    /// first; `s` the samples of a pixel): "yxs" for an RGB picture, "zyx" for a stack,
    /// "tczyxs" where the format has no order of its own. The presentations of
    /// [`present`] start from them.
    pub native_axes: String,
    /// samples per pixel the file stores (3 for RGB). They are folded into the
    /// channels, as micro-reader's Python API and eubi-bridge present them: channel
    /// `k` is sample `k % samples` of stored channel `k / samples`.
    pub samples: usize,
    pub dtype: DType,
    /// full resolution first
    pub levels: Vec<LevelInfo>,
    /// the format's own name for the image, where its specification gives one (naming
    /// rule 2: a Leica element's Name, an OME `Image@Name`, a slide's associated image by
    /// its role)
    pub own_name: Option<String>,
    /// a slide's main scan, named after the main file's stem (naming rule 2)
    pub main_scan: bool,
    /// an associated image's role ("label", "macro", "overview", "thumbnail"), None for
    /// an image that is no attachment
    pub role: Option<String>,
    /// a label the format records for the image (a scene or position name; naming rule 3)
    pub label: Option<String>,
    /// an associated image (a slide's label or preview), not a scan
    pub attachment: bool,
    /// why this image cannot be read through the Rust API yet, or None
    pub unreadable: Option<String>,
}

impl ImageInfo {
    /// The bytes a read of `region` fills.
    pub fn region_bytes(&self, region: &[(usize, usize)]) -> usize {
        region.iter().map(|(a, b)| b.saturating_sub(*a)).product::<usize>() * self.dtype.itemsize()
    }
}

/// What a format's read is given: the engine and the threads it may use.
pub struct ReadContext<'a> {
    pub engine: &'a Engine,
    pub threads: usize,
    /// the samples the engine read or decoded for this read (Python
    /// `ReadStats.pixels_read`), and whether it ran at all
    decoded: std::sync::atomic::AtomicU64,
    ran: std::sync::atomic::AtomicBool,
}

impl<'a> ReadContext<'a> {
    pub fn new(engine: &'a Engine, threads: usize) -> Self {
        Self { engine, threads, decoded: Default::default(), ran: Default::default() }
    }

    /// Runs `plan` on the engine (`Engine::read_jobs` on this read's threads), counting
    /// the samples it read or decoded.
    pub fn read_jobs(&self, plan: &engine::Plan) -> std::result::Result<Vec<(usize, usize)>, String> {
        use std::sync::atomic::Ordering::Relaxed;
        let jobs = self.engine.read_jobs(plan, self.threads)?;
        self.decoded.fetch_add(jobs.iter().map(|j| j.1 as u64).sum(), Relaxed);
        self.ran.store(true, Relaxed);
        Ok(jobs)
    }

    /// Adds samples read or decoded outside the engine ([`count_decoded`]).
    pub(crate) fn add_decoded(&self, n: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        self.decoded.fetch_add(n, Relaxed);
        self.ran.store(true, Relaxed);
    }

    /// The samples read or decoded: the engine's count plus what formats read outside
    /// it counted ([`count_decoded`]), or `asked` when neither counted (counted as exact).
    pub fn decoded(&self, asked: u64) -> u64 {
        use std::sync::atomic::Ordering::Relaxed;
        if self.ran.load(Relaxed) { self.decoded.load(Relaxed) } else { asked }
    }
}

thread_local! {
    /// The samples this thread's read decoded or read outside the read engine.
    static DECODED_OUTSIDE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// A format that reads outside the read engine counts the samples it read or decoded,
/// as the Python reader's `ReadStats.pixels_read` does: a whole picture when it is decoded,
/// rows read as spans, 0 for a read served from what it kept. Collected on the thread
/// [`File`]'s read runs on.
pub(crate) fn count_decoded(n: u64) {
    DECODED_OUTSIDE.with(|c| c.set(Some(c.get().unwrap_or(0) + n)));
}

/// What [`count_decoded`] counted on this thread since last taken.
fn take_decoded() -> Option<u64> {
    DECODED_OUTSIDE.with(|c| c.take())
}

/// A file of one format, over that format's own model (decision V-5 = b).  The
/// file's images are listed once, at open; reads may come from several threads.
pub trait FormatFile: Send + Sync {
    /// The file's format as micro-reader's Python `File.format` names it: the variant
    /// the format reader found ("ome-tiff", "lsm", "nd2-run", "xlef", "dicom-wsi").
    fn format(&self) -> &str;
    fn images(&self) -> Vec<ImageInfo>;
    /// What the file's opening warned about.
    fn warnings(&self) -> Vec<crate::Warning>;
    /// Image `image`'s metadata (its full resolution's; a level is scaled by its shape).
    fn metadata(&self, image: usize) -> Result<Metadata>;
    /// Read `region`, (start, stop) along each of the image's axes, of level `level`
    /// into `out`: C order over the axes (samples folded into c), native byte order, exactly
    /// `ImageInfo::region_bytes` long, already zero (nothing stored stays 0).
    fn read(&self, cx: &ReadContext<'_>, image: usize, level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()>;
    /// The file is closed: let go of what it holds in the engine.
    fn close(&self, engine: &Engine);
    /// Where each plane of image `image` lies, for a file that records a position per
    /// plane ([`PlanePositions`]; issue #40, point 6). Read only when asked. None by
    /// default: the image's `Metadata::position` holds for every plane, as far as the
    /// format reads.
    fn plane_positions(&self, _image: usize) -> Result<Option<PlanePositions>> {
        Ok(None)
    }
    /// The shared coordinate systems the file's positions are in (plan 4.2), declared
    /// from what opening read, never from an image's metadata; `Metadata::coordinate_system`
    /// is an index into them. None by default.
    fn coordinate_systems(&self) -> Vec<CoordinateSystem> {
        Vec::new()
    }
    /// Image `image`'s edges other than its position (plan 3.3): (the index of the shared
    /// system it maps into, the affine from the image's own coordinates, pixel index
    /// times pixel size along x, y and z: rows x, y, z, the shift last). None by default.
    fn edges(&self, _image: usize) -> Vec<(usize, [[f64; 4]; 3])> {
        Vec::new()
    }
    /// The plates the file's images are in (an image's index values "plate" and "well"
    /// point into them). None by default.
    fn plates(&self) -> Vec<Plate> {
        Vec::new()
    }
    /// The file or folder the format read, when it is not the file opened (`File.path`:
    /// a DICOM series' folder). None by default: the file opened.
    fn path(&self) -> Option<&Path> {
        None
    }
    /// The files the images are read from, other than the file itself: a file set's
    /// members (Python `File._member_files`, the images' `_member_paths`). The file's own
    /// path may be among them: `File::member_files` leaves it out. None by default: a file
    /// that reads only itself.
    fn member_files(&self) -> Vec<PathBuf> {
        Vec::new()
    }
    /// Files that belong to the set without being read as its images (Python
    /// `File._side_files`: CellVoyager correction images, a MetaMorph set's previews, a
    /// Micro-Manager acquisition's text files). They still open alone. None by default.
    fn side_files(&self) -> Vec<PathBuf> {
        Vec::new()
    }
    /// Image `image`'s parts when it is ragged (Python `image.parts`): its channel groups
    /// that share one sampling (a plate field whose channels have different z, a CZI
    /// scene whose channels have different pixel types), each an image of its own, index
    /// `part` added. None by default: an image that is not ragged.
    fn parts(&self, _image: usize) -> Vec<ImageInfo> {
        Vec::new()
    }
    /// The metadata of part `part` of image `image`.
    fn part_metadata(&self, image: usize, part: usize) -> Result<Metadata> {
        Err(Error::new(ErrorKind::Argument, format!("image {image} has no part {part}")))
    }
    /// Read `region` of level `level` of part `part` of image `image`, as [`FormatFile::read`].
    fn read_part(&self, _cx: &ReadContext<'_>, image: usize, part: usize, _level: usize, _region: &[(usize, usize)],
                 _out: &mut [u8]) -> Result<()> {
        Err(Error::new(ErrorKind::Argument, format!("image {image} has no part {part}")))
    }
    /// For the outline's hint (Python `File._mosaic_levels`, Workplan MR28): whether
    /// opening with `mosaic` would give the tile images `images` of series `series` as
    /// one image. None when it would not, or when that is not known from what opening
    /// read; else the number of resolution levels that image would have, 0 meaning as
    /// many as one tile. Never reads the file. None by default.
    fn mosaic_levels(&self, _series: i64, _images: &[usize]) -> Option<usize> {
        None
    }
    /// For a file set (a plate, an OME companion set, a MetaMorph or Micro-Manager
    /// acquisition): every member file opened once and checked to be the plane its
    /// index describes (Python `File.check_members`), on `threads` threads. The number
    /// checked and what is wrong with each that does not fit. (0, none) by default: a
    /// file that is no set.
    fn check_members(&self, _threads: usize) -> Result<(usize, Vec<String>)> {
        Ok((0, Vec::new()))
    }
    /// A CZI's canvas (Python `File.canvas(**key)`): a file of one image, every
    /// full-resolution subblock with these values of the key dimensions on one canvas.
    /// Other formats have none.
    fn canvas(&self, _key: &[(&str, i64)], _engine: &Engine) -> Result<Box<dyn FormatFile>> {
        Err(Error::new(ErrorKind::Unsupported, format!("{} files have no canvas (a CZI file has)", self.format())))
    }
    /// The read unit of level `level` of image `image` (Python `Image.read_unit` of the
    /// image as the format has it): the block, over the image's `native_axes` (samples
    /// last, not folded), that reads as cheaply as any part of it -- a tile, a chunk, a
    /// plane read whole. None by default: the format declares none.
    fn read_unit(&self, _image: usize, _level: usize) -> Option<Vec<usize>> {
        None
    }
    /// Whether any rectangle of level `level` of image `image` is read exactly, only its
    /// own bytes (`Image.exact_reads`: uncompressed pixels). False by default.
    fn exact_reads(&self, _image: usize, _level: usize) -> bool {
        false
    }
    /// Whether [`FormatFile::read`] writes every byte of `out` itself (0 where nothing is
    /// stored), so that [`File::read`] need not zero `out` first. False by default. (The
    /// zeroing is a memset of the whole output, where a fresh output's pages are first
    /// touched: 2026-12-07, a 227 MB AmiraMesh read 92 ms with it, the Python route's 63
    /// without.)
    fn fills_reads(&self) -> bool {
        false
    }
    /// What the format says of level `level` of image `image` beyond the common model
    /// (micro-reader's Python backend attributes). None by default.
    fn image_facts(&self, _image: usize, _level: usize) -> ImageFacts {
        ImageFacts::default()
    }
    /// The names the file lists images under (naming, MR-2), as (image, name), for the
    /// errors a format raises that name an image (a member that does not fit names the
    /// image as listed, as Python's renamed image does). Nothing by default.
    fn named(&self, _names: &[(usize, String)]) {}
    /// The member files the format keeps parsed or open now (a plate's members, a Luxendo
    /// experiment's HDF5 files): bounded by `settings::open_members` and
    /// `settings::open_hdf5_files`. 0 by default.
    fn open_members(&self) -> usize {
        0
    }
    /// What the format says of the file beyond the common model. None by default.
    fn file_facts(&self) -> FileFacts {
        FileFacts::default()
    }
    /// What reads found since the last call that warns, once (a CZI whose directory a
    /// read found damaged: a large one is checked on a sample at open). None by default.
    fn late_warnings(&self) -> Vec<crate::Warning> {
        Vec::new()
    }
}

/// A tiled level's read unit (the slide formats' rule in micro-reader's Python
/// backends: DICOM, MRXS, Trestle, VMS): its tile along y and x, every sample along s,
/// 1 along the other axes, over the image's native axes (t, c, z, y, x, s when it
/// gives none).
pub(crate) fn tiled_unit(info: &ImageInfo, level: usize) -> Option<Vec<usize>> {
    Some(plane_unit(info, info.levels.get(level)?.tile))
}

/// A unit of (`ty`, `tx`) along y and x, every sample along s, 1 along the other
/// axes, over the image's native axes (t, c, z, y, x, s when it gives none): a file
/// set's planes (Python `_fileset.FileSetImage`: (1, 1, 1) + the member's unit).
pub(crate) fn plane_unit(info: &ImageInfo, (ty, tx): (usize, usize)) -> Vec<usize> {
    let axes = if info.native_axes.is_empty() {
        if info.samples > 1 { "tczyxs" } else { "tczyx" }
    } else {
        info.native_axes.as_str()
    };
    axes.chars().map(|a| match a {
        'y' => ty,
        'x' => tx,
        's' => info.samples.max(1),
        _ => 1,
    }).collect()
}

/// What a format says of one image (one level of it) beyond the common model: the
/// attributes micro-reader's Python backends give their images.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImageFacts {
    /// CZI: the image's corner in the file's own pixel coordinates, (y, x) (Python
    /// `image.origin`); what [`File::region_box`] measures from.
    pub origin: Option<(i64, i64)>,
    /// CZI: a resolution level's zoom (Python `image.zoom`).
    pub zoom: Option<f64>,
    /// ND2: the order the file stores an RGB image's samples in, e.g. ['B', 'G', 'R']
    /// (Python `image.sample_order`; reads always give R, G, B). None: the format has
    /// no sample order; Some(None): the file does not state it, or one sample.
    pub sample_order: Option<Option<Vec<char>>>,
    /// A raster picture's colour palette (Python `image.palette`): its colours, rows of
    /// `.1` bytes (3: R G B, 4: with alpha); the pixels are indices into it. None: the
    /// format has no palettes; Some(None): a picture without a colour palette.
    pub palette: Option<Option<(Vec<u8>, usize)>>,
    /// A mosaic (opened with `mosaic`): its tiles in drawing order, later on top (Python
    /// `Mosaic.tiles`). Each tile is named by the index it has as an image of the file
    /// opened with separate tiles, with its corner (y, x) on this canvas; the canvas's
    /// own corner in the tiles' pixel grid is [`ImageFacts::origin`]. None: no mosaic.
    pub tiles: Option<Vec<MosaicTile>>,
    /// LIF (deprecated in Python, `image.metadata.position` replaces it): a tile's raw
    /// (FieldX, FieldY, PosX, PosY) from the TileScanInfo attachment. None: the format has
    /// none; Some(None): an image without tiles (Python `LifImage.tile_position`).
    pub tile_position: Option<Option<(i64, i64, f64, f64)>>,
}

/// One tile of a mosaic ([`ImageFacts::tiles`]).
#[derive(Debug, Clone, PartialEq)]
pub struct MosaicTile {
    /// The tile's index as an image of the file opened with separate tiles ("tile" among
    /// them); a level of it at a mosaic's level.
    pub index: Vec<(&'static str, i64)>,
    /// The tile's corner on the canvas, (y, x) in the canvas level's pixels.
    pub y: i64,
    pub x: i64,
}

/// What a format says of the file beyond the common model: the attributes
/// micro-reader's Python backends give their files.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FileFacts {
    /// CZI: the file is checked for a damaged subblock directory (Python `File.damage`,
    /// empty for a sound file): None for other formats, Some(None) for a sound file.
    pub damage: Option<Option<micro_reader_formats::czi::structure::Damage>>,
    /// HDF5 layouts (BigDataViewer, Imaris, Luxendo, ...): the files the file's external
    /// links point to (Python `File.link_files`); None for other formats.
    pub link_files: Option<Vec<PathBuf>>,
    /// A member of an OME companion set opened alone: the file its metadata came from
    /// (Python `File.companion`).
    pub companion: Option<String>,
}

/// Where a rectangle given in a file's own pixel coordinates lies in an image
/// ([`File::region_box`], Python's CZI `read_region`): the part of the image inside
/// it, and where that part goes in the rectangle (the rest is background, 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionBox {
    /// (start, stop) along the image's y and x: what to read
    pub y: (usize, usize),
    pub x: (usize, usize),
    /// where the part read starts in the rectangle (y, x)
    pub at: (usize, usize),
    /// the rectangle's size (height, width)
    pub size: (usize, usize),
}

/// One read of [`read_many`]: `region` of level `level` of image `image` of `file` into
/// `out`, laid out as [`File::read`] lays it out.
pub struct ReadRequest<'a> {
    pub file: &'a File,
    pub image: usize,
    pub level: usize,
    pub region: Vec<(usize, usize)>,
    pub out: &'a mut [u8],
    /// set by [`read_many`]: the samples read or decoded (as [`File::read_counted`])
    pub decoded: u64,
}

/// Many images' regions read in one go, each into its own buffer (micro-reader's
/// Python `read_many`, Workplan MR23: the files of a join, such as a z stack of
/// one-plane TIFFs). The requests may come from many files; they are read side by side
/// on `threads` threads, each straight into its buffer, and each buffer ends as
/// [`File::read`] leaves it. The first error found is returned (the other requests
/// still run).
///
/// Unlike the Python reader, the requests' strips and tiles are not planned into one
/// engine call: each request is its own read, the requests run in parallel.
pub fn read_many(requests: &mut [ReadRequest<'_>], threads: usize) -> Result<()> {
    let threads = threads.max(1);
    if requests.len() <= 1 || threads == 1 {
        let mut first = None;
        for r in requests.iter_mut() {
            match r.file.read_counted(r.image, r.level, &r.region, r.out) {
                Ok(n) => r.decoded = n,
                Err(e) => { first.get_or_insert(e); }
            }
        }
        return first.map_or(Ok(()), Err);
    }
    // the threads go to the requests; a request's own read gets the rest
    let workers = threads.min(requests.len());
    let inner = (threads / workers).max(1);
    let queue = std::sync::Mutex::new(requests.iter_mut().enumerate());
    let errors: std::sync::Mutex<Vec<(usize, Error)>> = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let next = queue.lock().unwrap().next();
                let Some((k, r)) = next else { break };
                match r.file.read_on(r.image, r.level, &r.region, r.out, inner) {
                    Ok(n) => r.decoded = n,
                    Err(e) => errors.lock().unwrap().push((k, e)),
                }
            });
        }
    });
    let mut errors = errors.into_inner().unwrap();
    errors.sort_by_key(|(k, _)| *k);
    errors.into_iter().next().map_or(Ok(()), |(_, e)| Err(e))
}

/// Why a ragged image whose parts lie on no common grid cannot be read whole (Python
/// `UnsupportedFormatError`, "... is ragged and its parts do not share a z grid").
pub const RAGGED: &str = "it is ragged and its parts do not share a z grid: read its parts (File::parts)";

/// How a file is opened, with micro-reader's Python defaults.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenOptions {
    /// mosaic tiles placed as one image (true) or each tile its own image (false)
    pub mosaic: bool,
    /// a file that is a plate read as one
    pub plates: bool,
    /// indices made array axes, for files that do not say what a dimension is (Python
    /// `open(rename=...)`): ("sequence", "z") reads a plain multi-page TIFF as one
    /// z-stack. The target is t, c or z, or one of them per dimension of that index,
    /// outer first ("tz" for two unnamed dimensions). A format that cannot do it for
    /// that index refuses (so far only TIFF can).
    pub rename: Vec<(String, String)>,
    /// a file of a multi-file set opens the whole set (true), or alone (false): an
    /// OME-TIFF set's member, a plate's plane, a Luxendo stack, one ND2 file of a
    /// well-plate run, one `.flex` or `.C01` file of its folder's plate
    pub multifile: bool,
    /// the file read as an image of its own, never as a member of a set (decision MR-20,
    /// a stopgap until each multi-file format has its policy, MR73): its own pixels and
    /// only the metadata that describes them. A part that is an image of its own (a
    /// MetaMorph or Micro-Manager plane, an OME-TIFF set's member, a plate's plane) is
    /// read as itself, with a "composite" warning naming its set; an OME-TIFF member gets
    /// the set's metadata cut to its own planes. A part that is no image of its own, a
    /// set's index file and a TIFF whose images continue in other files are refused.
    /// Implies `multifile` false.
    pub independent_files: bool,
    /// the format reader named (micro-reader's registry name, "tiff"): `path` is read by
    /// it as it is, no part, folder or content check
    pub backend: Option<String>,
    /// every resolution level of an image listed as an image of its own, right after its
    /// full resolution, its index `resolution` k (Python `resolutions="all"`); for the
    /// formats that list levels ([`levels::LISTS_LEVELS`])
    pub all_resolutions: bool,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self { mosaic: false, plates: true, rename: Vec::new(), multifile: true, independent_files: false, backend: None,
               all_resolutions: false }
    }
}

/// The engine (open files, decoded-segment cache, thread pools) and the threads a
/// read may use.  Files opened by one reader share its cache.
#[derive(Clone)]
pub struct Reader {
    engine: Arc<Engine>,
    threads: usize,
}

impl Default for Reader {
    fn default() -> Self {
        Self::new(DEFAULT_CACHE_LIMIT, DEFAULT_ITEM_LIMIT)
    }
}

impl Reader {
    /// A reader whose cache holds at most `cache_limit` bytes of decoded segments,
    /// none larger than `item_limit`; reads use every CPU the process may use.
    pub fn new(cache_limit: usize, item_limit: usize) -> Self {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        Self { engine: Arc::new(Engine::new(cache_limit, item_limit)), threads }
    }

    /// A reader over `engine` (shared with other readers or programs: its open files,
    /// its cache), reads on `threads` threads.
    pub fn with_engine(engine: Arc<Engine>, threads: usize) -> Self {
        Self { engine, threads: threads.max(1) }
    }

    /// The same reader with reads on `threads` threads (1: the caller's only).
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    pub fn open(&self, path: impl AsRef<Path>) -> Result<File> {
        self.open_with(path, OpenOptions::default())
    }

    /// Open `path` as micro-reader's Python API opens it: a part of a composite (a
    /// member of a Micro-Manager stack, an NDTiff dataset, a plate's plane, a slide's
    /// data file, ...) opens its main file, by the formats' owner rules.
    pub fn open_with(&self, path: impl AsRef<Path>, options: OpenOptions) -> Result<File> {
        let normal = normpath(path.as_ref());
        let given = normal.as_path();
        let options = OpenOptions { rename: check_rename(&options.rename)?, ..options };
        // an independent file: every multi-file reader asked for this one file alone
        let options = if options.independent_files { OpenOptions { multifile: false, ..options } } else { options };
        let _heads = HeadScope::enter();
        // each folder listed once: the owner rules and the format's checks share it
        // (a large folder's file types are read on at most the reader's threads)
        let _listings = micro_reader_formats::text::ListingScope::enter(self.threads);
        let mut said = folders::Said::new();
        let main = match &options.backend {
            Some(_) => given.to_path_buf(),
            None if options.independent_files => folders::independent_file(given, &mut said)?,
            None => folders::main_file(given, options.multifile, options.plates, &mut said)?,
        };
        let mut file = match self.open_main(&main, &options, None, said) {
            // a folder opened the file it holds that is chosen first (an index file over
            // images): when that one fails, name the others
            Err(mut e) if options.backend.is_none() && main != given && given.is_dir()
                && matches!(e.kind, ErrorKind::Malformed | ErrorKind::Unsupported)
                && folders::same_path(&micro_reader_formats::parts::dirname(&std::path::absolute(&main).unwrap_or(main.clone())), given) => {
                let others = folders::other_images(given, &main);
                if !others.is_empty() {
                    e.message = format!("{} (the folder also holds {}: open one of them)", e.message,
                                        others.iter().take(10).cloned().collect::<Vec<_>>().join(", "));
                }
                return Err(e);
            }
            other => other?,
        };
        if options.backend.is_none() && options.multifile && main != given && unlisted_image(&file, given) {
            // a file named like a member that its set does not list (a TIFF named like a
            // Harmony plane, no part of the index): it opens as itself, as group_files
            // lists it (a single), not as the set, which would leave its pixels out
            drop(file);
            return self.open_with(path, OpenOptions { multifile: false, ..options });
        }
        file.opened = given.to_path_buf();
        // an index asked to become an axis that the format kept an index
        let mut left: Vec<&str> = options.rename.iter().map(|(n, _)| n.as_str())
            .filter(|n| file.own.iter().any(|im| im.index.iter().any(|(k, _)| k == n))).collect();
        left.sort();
        if !left.is_empty() {
            return Err(Error::new(ErrorKind::Unsupported, format!(
                "rename: {}: the {} backend cannot make [{}] an axis",
                micro_reader_formats::text::repr(&path.as_ref().display().to_string()), file.backend,
                left.iter().map(|n| micro_reader_formats::text::repr(n)).collect::<Vec<_>>().join(", "))));
        }
        Ok(file)
    }

    /// `path`'s main file opened; `instead_of`: the file whose set's metadata file
    /// `path` is (once: a metadata file is no member itself).
    fn open_main(&self, path: &Path, options: &OpenOptions, instead_of: Option<&Path>, said: folders::Said)
                 -> Result<File> {
        let warnings: Vec<Warning> = said.into_iter().map(|(kind, text)| Warning::of_kind(kind, text)).collect();
        let mut kept: Option<Head> = None;
        let backend: &'static str = if let Some(named) = &options.backend {
            match BACKENDS.iter().find(|b| **b == named.as_str()) {
                Some(b) => b,
                None => return Err(Error::new(ErrorKind::Unsupported, format!(
                    "unknown backend {}; available: [{}]", micro_reader_formats::text::repr(named),
                    BACKENDS.iter().map(|b| micro_reader_formats::text::repr(b)).collect::<Vec<_>>().join(", ")))),
            }
        } else if path.is_dir() {
            // a main file that is a folder: a DICOM whole-slide series, a Luxendo experiment
            folders::folder_backend(path).ok_or_else(|| Error::new(ErrorKind::Unsupported, format!(
                "no micro-reader backend reads the folder {} as one image",
                micro_reader_formats::text::repr(&path.display().to_string()))))?
        } else {
            // read once: the first bytes recognise the format, the kept head goes on to the
            // single-file readers that parse their headers from it (`read_kept_head`)
            let k = read_kept_head(path)?;
            let b = detect(&k.0[..k.0.len().min(micro_reader_formats::parts::HEAD_BYTES)], path)
                .ok_or_else(|| folders::unrecognised(path))?;
            kept = Some(k);
            b
        };
        if options.independent_files && folders::SET_INDEX.contains(&backend) {
            // a set's index file (a companion, an .nd, a plate's index) holds no image of
            // its own: its images are the set's
            let p = micro_reader_formats::text::repr(&path.display().to_string());
            return Err(Error::new(ErrorKind::Unsupported, format!(
                "{p} is the index file of a {backend} set: independent_files=True reads image files as images of \
                 their own. Open {p} without independent_files to read the set, or open its image files")));
        }
        if path.is_dir() {
            let inner: Box<dyn FormatFile> = match backend {
                "luxendo" => Box::new(hdf5::H5File::open(path, "luxendo", options.mosaic)?),
                "dicom" => Box::new(dicom::DicomFile::open(path)?),
                other => return Err(Error::new(ErrorKind::Unsupported, format!(
                    "{}: the {other} backend reads files, not folders",
                    micro_reader_formats::text::repr(&path.display().to_string())))),
            };
            return self.finish(path, inner, warnings, backend, options.all_resolutions);
        }
        let (kept, size) = match kept {
            Some(k) => k,
            None => read_kept_head(path)?,
        };
        let head = kept[..kept.len().min(micro_reader_formats::parts::HEAD_BYTES)].to_vec();
        let given = Some((&kept[..], size));
        let inner: Box<dyn FormatFile> = match Some(backend) {
            Some("companion") => Box::new(companion::CompanionFile::open(path, options.plates)?),
            Some("czi") => Box::new(czi::CziFile::open(path, options, &self.engine)?),
            Some("tiff") => match tiff::TiffFile::open(path, options, &self.engine)? {
                tiff::Opened::File(f) => f,
                tiff::Opened::Plate(f) => f,
                tiff::Opened::Instead(target) => {
                    if let Some(first) = instead_of {
                        return Err(Error::new(ErrorKind::Malformed, format!(
                            "{} points to {} for its metadata, which points on to {}: a chain of metadata files is not supported", first.display(), path.display(), target.display())));
                    }
                    // the metadata file may itself be a part of a composite (scanR's
                    // data/metadata.ome.xml is its plate descriptor's): its main file opens
                    let mut said = folders::Said::new();
                    let main = folders::main_file(&target, true, false, &mut said)?;
                    return self.open_main(&main, &OpenOptions { backend: None, ..options.clone() }, Some(path), said);
                }
            },
            Some("trestle") => Box::new(trestle::TrestleFile::open(path)?),
            Some("vsi") => Box::new(vsi::VsiFile::open(path, &head, &self.engine)?),
            Some("oif") => Box::new(oif::OifFile::open(path, &head)?),
            Some("oir") => Box::new(oir::OirFile::open(path)?),
            Some("nd2") => Box::new(nd2::Nd2File::open(path, options)?),
            Some("lif") => Box::new(lif::LifFile::open(path, options)?),
            Some("metamorph") => Box::new(metamorph::MetamorphFile::open(path)?),
            Some("micromanager") => Box::new(micromanager::MicromanagerFile::open(path)?),
            Some(b @ ("harmony" | "columbus")) => Box::new(plates::harmony(path, b == "columbus")?),
            Some("cv7000") => Box::new(plates::cv7000(path)?),
            Some("incell") => Box::new(plates::incell(path)?),
            Some("metaxpress") => Box::new(plates::metaxpress(path, &self.engine)?),
            Some("flex") => Box::new(plates::flex(path, options.multifile)?),
            Some("cellomics") => Box::new(plates::CellomicsFile::open(path, options.multifile)?),
            Some("scanr") => match companion::CompanionFile::scanr(path)? {
                Some(f) => Box::new(f),
                None => Box::new(plates::scanr_old(path, &self.engine)?),
            },
            Some("jdce") => Box::new(plates::jdce(path)?),
            Some("mrc") => Box::new(single::mrc(path, given)?),
            Some("dv") => Box::new(single::dv(path, given)?),
            Some("nifti") => Box::new(single::nifti(path)?),
            Some("ics") => Box::new(single::ics(path)?),
            Some("nrrd") => Box::new(single::nrrd(path)?),
            Some("klb") => Box::new(single::klb(path, given)?),
            Some("ecat") => Box::new(single::ecat(path)?),
            Some("amira") => Box::new(single::amira(path)?),
            Some("obf") => Box::new(single::obf(path)?),
            Some("sdt") => Box::new(single::sdt(path)?),
            Some("dcimg") => Box::new(single::dcimg(path)?),
            Some("gatan") => Box::new(gatan::GatanFile::open(path)?),
            Some("ptu") => Box::new(single::ptu(path)?),
            Some("raster") => Box::new(single::raster(path)?),
            Some("mrxs") => Box::new(mrxs::MrxsFile::open(path)?),
            Some("vms") => Box::new(vms::VmsFile::open(path)?),
            Some("ndpis") => Box::new(ndpis::NdpisFile::open(path, &self.engine)?),
            Some("omp2info") => Box::new(omp2info::Omp2File::open(path, self.clone(), options.mosaic)?),
            Some("dicom") => Box::new(dicom::DicomFile::open(path)?),
            Some("cellh5") => Box::new(cellh5::CellH5File::open(path)?),
            Some(b @ ("bdv" | "ilastik" | "hdf5" | "ims")) => Box::new(hdf5::H5File::open(path, b, options.mosaic)?),
            Some(other) => return Err(Error::new(ErrorKind::Unsupported, format!(
                "{}: a {other} file; micro-reader's Rust API does not read {other} yet (Workplan V12 adds the formats one at a time; micro-reader's Python API reads it)",
                path.display()))),
            None => return Err(folders::unrecognised(path)),
        };
        self.finish(path, inner, warnings, backend, options.all_resolutions)
    }

    /// A file of a format micro-reader does not read itself, opened by `inner` (a reader
    /// in another crate: microgate's OME-Zarr through ome-zarr-pyramid, Workplan MR70).
    /// `path` is what was opened (its stem names the images when `inner` gives no path),
    /// `backend` the name [`File::backend`] reports. The file then behaves as any other:
    /// its images are named by micro-reader's naming rule (MR-2), its coordinate systems
    /// checked (I1), and it reads through this reader's engine and threads.
    pub fn open_format(&self, path: impl AsRef<Path>, inner: Box<dyn FormatFile>, backend: &'static str)
                       -> Result<File> {
        self.finish(path.as_ref(), inner, Vec::new(), backend, false)
    }

    /// The file `inner` opened at `path`, its images listed as micro-reader's Python API
    /// lists them, its coordinate systems checked (I1: ids micro-reader makes, unique).
    fn finish(&self, path: &Path, inner: Box<dyn FormatFile>, mut warnings: Vec<Warning>, backend: &'static str,
              all_resolutions: bool) -> Result<File> {
        let inner: Box<dyn FormatFile> = if all_resolutions && levels::LISTS_LEVELS.contains(&backend) {
            Box::new(levels::AllLevels::new(inner))
        } else {
            inner
        };
        let path = inner.path().map_or_else(|| path.to_path_buf(), Path::to_path_buf);
        let path = path.as_path();
        let systems = inner.coordinate_systems();
        for (k, s) in systems.iter().enumerate() {
            if !spatial::is_made_id(&s.id) || systems[..k].iter().any(|o| o.id == s.id) {
                return Err(Error::new(ErrorKind::Malformed, format!(
                    "{}: coordinate system id {:?} is not one micro-reader makes or is declared twice (I1)",
                    path.display(), s.id)));
            }
        }
        let plates = inner.plates();
        let mut images = inner.images();
        // as micro-reader's Python API (`_base.py` _index_resolutions): when any image
        // of the file is a pyramid, every index holds "resolution", last (0 = full
        // resolution, also for an image without lower levels); otherwise none does
        let pyramidal = images.iter().any(|im| im.levels.len() > 1);
        for im in &mut images {
            // a format without an order of its own: t, c, z, y, x (and s)
            if im.native_axes.is_empty() {
                im.native_axes = if im.samples > 1 { "tczyxs" } else { "tczyx" }.into();
            }
            let at = im.index.iter().position(|(k, _)| *k == "resolution");
            let value = at.map(|i| im.index.remove(i).1);
            if pyramidal {
                im.index.push(("resolution", value.unwrap_or(0)));
            }
        }
        // one image per lambda scan (`_lambda.py` gather, MR-5)
        let own = images.clone();
        let (mut images, sources) = lambda::gather(images);
        // one naming rule for every format (MR-2), from what opening read
        // (`_naming.assign_names`): the full resolutions are named; a level image listed
        // with `resolutions="all"` (index resolution > 0, right after its full
        // resolution) takes its full resolution's name
        let level = |im: &ImageInfo| all_resolutions && im.index.iter().any(|(k, v)| *k == "resolution" && *v > 0);
        let bases: Vec<usize> = (0..images.len()).filter(|&k| !level(&images[k])).collect();
        let names = {
            let facts: Vec<micro_reader_formats::naming::NameFacts> = bases.iter().map(|&k| {
                let im = &images[k];
                micro_reader_formats::naming::NameFacts {
                    index: &im.index, own_name: im.own_name.as_deref(), label: im.label.as_deref(),
                    main_scan: im.main_scan,
                }
            }).collect();
            micro_reader_formats::naming::assign_names(&facts, &spatial::file_stem(path), &plates)
        };
        let mut last = String::new();
        let mut named = bases.iter().copied().zip(names).peekable();
        for (k, im) in images.iter_mut().enumerate() {
            if named.peek().is_some_and(|(b, _)| *b == k) {
                last = named.next().unwrap().1;
            }
            im.name = last.clone();
        }
        // the format's own errors name images as listed (one format image per file image)
        let listed: Vec<(usize, String)> = images.iter().zip(&sources).filter_map(|(im, s)| match s {
            lambda::Source::One(k) if !level(im) => Some((*k, im.name.clone())),
            _ => None,
        }).collect();
        inner.named(&listed);
        warnings.extend(inner.warnings());
        Ok(File { path: path.to_path_buf(), opened: path.to_path_buf(), backend, images, warnings, sources, own, systems, plates, inner,
                  engine: self.engine.clone(), threads: self.threads, said: Default::default() })
    }
}

/// `path` as Python's `os.path.normpath` gives it, as micro-reader's Python `open` takes
/// a path: the platform's separators, "." left out, "a/../b" as "b"; a relative path
/// stays relative.
pub fn normpath(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out: Vec<Component> = Vec::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => match out.last() {
                Some(Component::Normal(_)) => {
                    out.pop();
                }
                Some(Component::RootDir) | Some(Component::Prefix(_)) => {}
                _ => out.push(c),
            },
            _ => out.push(c),
        }
    }
    if out.is_empty() {
        return PathBuf::from(".");
    }
    out.into_iter().collect()
}

/// The process's shared default reader.
fn default_reader() -> &'static Reader {
    static DEFAULT: OnceLock<Reader> = OnceLock::new();
    DEFAULT.get_or_init(Reader::default)
}

/// Open `path` with the process's shared default reader.
pub fn open(path: impl AsRef<Path>) -> Result<File> {
    default_reader().open(path)
}

/// [`Reader::group_files`] with the process's shared default reader.
pub fn group_files<P: AsRef<Path>>(paths: &[P], plates: bool) -> Result<groups::Grouping> {
    default_reader().group_files(paths, plates)
}

/// A file's first bytes, as micro-reader's Python registry reads them for its sniffs
/// and owner rules (`_parts.HEAD_BYTES`).
static HEADS_TRACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static HEADS: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());

/// Start (`on`) or stop recording the files whose first bytes are read (to recognise a
/// format, or to group files): for tests that check what an `open` or a `group_files`
/// reads. Starting clears the record; both return the files recorded until then.
pub fn trace_heads(on: bool) -> Vec<PathBuf> {
    let mut heads = HEADS.lock().unwrap_or_else(|e| e.into_inner());
    HEADS_TRACED.store(on, std::sync::atomic::Ordering::Relaxed);
    std::mem::take(&mut *heads)
}

fn traced(path: &Path) {
    if HEADS_TRACED.load(std::sync::atomic::Ordering::Relaxed) {
        HEADS.lock().unwrap_or_else(|e| e.into_inner()).push(path.to_path_buf());
    }
}

/// The first bytes kept while a file opens (`_parts.KEPT_HEAD_BYTES`): a single-file
/// reader's header and tables mostly fit, so it opens nothing again.
pub(crate) const KEPT_HEAD_BYTES: usize = 256 << 10;

/// A file's kept head and its size, shared.
pub(crate) type Head = (std::sync::Arc<Vec<u8>>, u64);

thread_local! {
    /// The heads read within one `open` (`HeadScope`), by absolute path.
    static HEADS_KEPT: std::cell::RefCell<Option<std::collections::HashMap<PathBuf, Head>>> =
        const { std::cell::RefCell::new(None) };
}

/// Within one `open` (`_parts.head_scope`): each file's head is read once (the part check
/// and the format check share it) and its reader takes it instead of opening the file
/// again: on NFS every stat, open and close asks the server (0.1-0.5 ms each). Nested
/// scopes share the outermost one.
pub(crate) struct HeadScope {
    outermost: bool,
}

impl HeadScope {
    pub(crate) fn enter() -> Self {
        let outermost = HEADS_KEPT.with(|h| {
            let mut h = h.borrow_mut();
            let first = h.is_none();
            if first {
                *h = Some(Default::default());
            }
            first
        });
        Self { outermost }
    }
}

impl Drop for HeadScope {
    fn drop(&mut self) {
        if self.outermost {
            HEADS_KEPT.with(|h| *h.borrow_mut() = None);
        }
    }
}

/// The file's first bytes and its size, from the same handle: `KEPT_HEAD_BYTES` kept for
/// the rest of the `open` within a `HeadScope`, else `parts::HEAD_BYTES`.
pub(crate) fn read_kept_head(path: &Path) -> Result<Head> {
    use std::io::Read;
    let key = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    if let Some(found) = HEADS_KEPT.with(|h| h.borrow().as_ref().and_then(|m| m.get(&key).cloned())) {
        return Ok(found);
    }
    traced(path);
    let io = |e: std::io::Error| Error::new(
        if e.kind() == std::io::ErrorKind::NotFound { ErrorKind::NotFound } else { ErrorKind::Io },
        format!("{}: {e}", path.display()));
    let scoped = HEADS_KEPT.with(|h| h.borrow().is_some());
    let n = if scoped { KEPT_HEAD_BYTES } else { micro_reader_formats::parts::HEAD_BYTES };
    let f = std::fs::File::open(path).map_err(io)?;
    let size = f.metadata().map_err(io)?.len();
    let mut head = Vec::with_capacity(n.min(size as usize));
    f.take(n as u64).read_to_end(&mut head).map_err(io)?;
    let found = (std::sync::Arc::new(head), size);
    if scoped {
        HEADS_KEPT.with(|h| {
            if let Some(m) = h.borrow_mut().as_mut() {
                m.insert(key, found.clone());
            }
        });
    }
    Ok(found)
}

/// The first `parts::HEAD_BYTES` of `path` (the format checks' view).
pub(crate) fn read_head(path: &Path) -> Result<Vec<u8>> {
    let (head, _) = read_kept_head(path)?;
    Ok(head[..head.len().min(micro_reader_formats::parts::HEAD_BYTES)].to_vec())
}

/// micro-reader's Python backends in the order its registry asks them
/// (`_registry.BACKENDS`).
pub const BACKENDS: &[&str] = &["vsi", "flex", "dicom", "mrxs", "vms", "trestle", "ptu", "nrrd", "tiff", "czi",
                            "luxendo", "bdv", "ilastik", "hdf5", "cellh5", "ims", "nd2", "oir", "omp2info", "oif",
                            "lif", "harmony", "columbus", "scanr", "cellomics", "jdce", "metaxpress", "metamorph",
                            "micromanager", "incell", "cv7000", "companion", "ndpis", "ics", "nifti", "ecat",
                            "amira", "obf", "sdt", "dcimg", "raster", "klb", "gatan", "dv", "mrc"];

/// The format of `path` (its backend name): the first backend, in the registry's
/// order, whose sniff in Rust knows it.  Backends whose sniff is not in Rust yet are
/// skipped; none of them comes before TIFF.
pub(crate) fn detect(head: &[u8], path: &Path) -> Option<&'static str> {
    BACKENDS.iter().copied().find(|&b| sniff(b, head, path))
}

/// Whether backend `b`'s sniff knows the file `path` whose first bytes are `head` (the
/// backend's `sniff(head, path)`); false for a backend whose sniff is not in Rust.
pub(crate) fn sniff(b: &str, head: &[u8], path: &Path) -> bool {
    const TIFF_MAGIC: [&[u8]; 4] = [b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"];
    match b {
        "trestle" => TIFF_MAGIC.iter().any(|m| head.starts_with(m))
            && micro_reader_formats::trestle::is_trestle(path),
        // micro-reader-core's `nd2_sniff`: the first chunk's magic, or a JPEG 2000 box
        // file named .nd2 (legacy ND2)
        "lif" => micro_reader_formats::lif::owners::sniff(head),
        "bdv" | "ilastik" | "hdf5" | "ims" => micro_reader_formats::hdf5::rules::sniff(b, head, path),
        "nifti" => micro_reader_formats::nifti::is_nifti(&head[..head.len().min(540)], &path.to_string_lossy()),
        "ecat" => micro_reader_formats::ecat::is_ecat(&head[..head.len().min(16)]),
        "amira" => micro_reader_formats::amira::is_amira(&head[..head.len().min(16)]),
        "obf" => micro_reader_formats::obf::is_obf(&head[..head.len().min(16)]),
        "sdt" => micro_reader_formats::sdt::is_sdt(&head[..head.len().min(1024)]),
        "dcimg" => micro_reader_formats::dcimg::is_dcimg(&head[..head.len().min(8)]),
        "gatan" => micro_reader_formats::gatan::is_dm(&head[..head.len().min(16)]),
        "cellh5" => micro_reader_formats::hdf5::rules::is_hdf5(head) && micro_reader_formats::cellh5::is_cellh5(path),
        "nd2" => head.starts_with(&micro_reader_formats::nd2::model::CHUNK_MAGIC)
            || (micro_reader_formats::nd2::legacy::is_legacy(head)
                && path.to_string_lossy().to_lowercase().ends_with(".nd2")),
        _ => micro_reader_formats::rules::sniff(b, head, path) == Some(true),
    }
}

/// Whether `opened`, a file that opened the set `file` by its name, is an image the set
/// does not list: neither one of its members nor one of its side files (Python
/// `_registry._unlisted_image`). A side file that is no image (an index's text or XML
/// companion) still opens the set.
fn unlisted_image(file: &File, opened: &Path) -> bool {
    if !opened.is_file() || !folders::SET_INDEX.contains(&file.backend) {
        return false;               // not a set an index lists (a Luxendo experiment's parts)
    }
    let Ok(head) = read_head(opened) else { return false };
    let mut said = folders::Said::new();
    match folders::part_of(opened, Some(&head), &mut said) {
        Ok(Some(part)) if part.member => {}
        _ => return false,          // a structural part (a side file, an experiment's .xml)
    }
    let key = folders::key(opened);
    let listed: Vec<PathBuf> = file.member_files().into_iter().chain(file.side_files()).collect();
    if listed.is_empty() || listed.iter().any(|p| folders::key(p) == key) {
        return false;
    }
    BACKENDS.iter().any(|&b| b != file.backend && sniff(b, &head, opened))
}

/// The owner rule of backend `kind` (as micro-reader-core's `owner_part`); None for a
/// backend without one.
pub(crate) fn owner_rule(kind: &str, path: &Path, h: Option<&[u8]>) -> Option<Result<micro_reader_formats::parts::Owned>> {
    use micro_reader_formats::{bdv, dv, ics, metamorph, micromanager};
    Some(Ok(match kind {
        "dv" => dv::owner(path, h),
        "ics" => ics::owner(path),
        "metamorph" => metamorph::owner(path, h),
        "micromanager" => return Some(micromanager::owner(path, h).map_err(|e| Error::new(ErrorKind::Malformed, e))),
        "bdv" => bdv::owner(path, h),
        "tiff" => micro_reader_formats::tiff::owners::owner(path, h),
        "lif" => micro_reader_formats::lif::owners::owner(path, h),
        "ims" => micro_reader_formats::hdf5::rules::ims_owner(path, h),
        "luxendo" => micro_reader_formats::hdf5::rules::luxendo_owner(path),
        "columbus" => micro_reader_formats::plates::columbus::owner(path),
        // `dicom.owner`: a whole-slide instance other than its series' first file is a
        // part of that series
        "dicom" => {
            let Some(head) = h else {
                // a folder holding whole-slide instances is a dataset of its own
                if path.is_dir() && micro_reader_formats::dicom::slide::holds_slides(path) {
                    return Some(Ok((Some(micro_reader_formats::parts::Part::of(path.to_path_buf())), Vec::new())));
                }
                return None;
            };
            if !micro_reader_formats::dicom::slide::is_slide_head(head) {
                return None;
            }
            // the series' main file as an absolute path (Python's `dicom_series_mains` of
            // the absolute folder)
            let main = micro_reader_formats::dicom::slide::series_main(&folders::absolute(path)).ok().flatten()?;
            let same = |p: &Path| std::path::absolute(p).ok().map(|a| a.to_string_lossy().to_lowercase());
            if same(&main) == same(path) {
                return None;
            }
            (Some(micro_reader_formats::parts::Part::of(main)), Vec::new())
        }
        other => return micro_reader_formats::rules::owner(other, path, h).map(Ok),
    }))
}

/// The indices that can become an array axis (Python `_base.SAMPLED_INDICES`).
pub const SAMPLED_INDICES: [&str; 7] = ["illumination", "phase", "block", "emission", "excitation", "lifetime",
                                         "sequence"];

/// `rename` checked and in lower case (Python `_registry._check_rename`).
fn check_rename(rename: &[(String, String)]) -> Result<Vec<(String, String)>> {
    use micro_reader_formats::text::repr;
    // Python's ValueError texts, its reprs included
    let bad = |m: String| Err(Error::new(ErrorKind::Argument, m));
    let rename: Vec<(String, String)> = rename.iter().map(|(k, v)| (k.to_lowercase(), v.to_lowercase())).collect();
    for (name, axis) in &rename {
        if !SAMPLED_INDICES.contains(&name.as_str()) {
            let all = SAMPLED_INDICES.iter().map(|n| repr(n)).collect::<Vec<_>>().join(", ");
            return bad(format!("rename: {} is not an index that can become an axis (those are ({all}))", repr(name)));
        }
        if axis.is_empty() || axis.chars().any(|a| !"tcz".contains(a)) {
            return bad(format!("rename {}: {} is not 't', 'c' or 'z' (or one of them per axis of the index, such as 'tz')",
                               repr(name), repr(axis)));
        }
    }
    let letters: String = rename.iter().map(|(_, v)| v.as_str()).collect();
    if letters.chars().enumerate().any(|(i, a)| letters[..i].contains(a)) {
        let dict = rename.iter().map(|(k, v)| format!("{}: {}", repr(k), repr(v))).collect::<Vec<_>>().join(", ");
        return bad(format!("rename {{{dict}}}: two indices onto one axis (each axis is given once)"));
    }
    Ok(rename)
}

/// An open file: its images, metadata and region reads.  Dropping it closes it.
pub struct File {
    /// the file read: the one opened, or the main file of the composite it is a part of
    path: PathBuf,
    /// the path `open` was given (normalised): a part of a composite, a folder, or `path`
    opened: PathBuf,
    /// the format reader that opened it, by micro-reader's registry name ("tiff")
    backend: &'static str,
    images: Vec<ImageInfo>,
    /// what opening it warned about (the owner rules' and the format's)
    warnings: Vec<Warning>,
    /// where each image comes from: an image of the format, or a lambda scan's bands
    sources: Vec<lambda::Source>,
    /// the format's own images (each band of a lambda scan one)
    own: Vec<ImageInfo>,
    systems: Vec<CoordinateSystem>,
    plates: Vec<Plate>,
    inner: Box<dyn FormatFile>,
    engine: Arc<Engine>,
    threads: usize,
    /// the images whose metadata warnings were said (Python says them once, when it
    /// first reads an image's metadata)
    said: std::sync::Mutex<std::collections::HashSet<usize>>,
}

/// `paths` each once (by [`folders::key`], the first spelling kept), sorted.
fn files_once(paths: impl Iterator<Item = PathBuf>) -> Vec<PathBuf> {
    let mut seen = std::collections::HashSet::new();
    let mut out: Vec<PathBuf> = paths.filter(|p| seen.insert(folders::key(p))).collect();
    out.sort();
    out
}

impl std::fmt::Debug for File {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("File").field("path", &self.path).field("format", &self.inner.format())
            .field("images", &self.images.len()).finish()
    }
}

impl File {
    /// The file read: the one opened, or the main file of the composite it is a part of.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The file's format as micro-reader's Python `File.format` names it: the variant
    /// its format reader found ("ome-tiff", "lsm", "opera-flex", "nd2-run", "xlef").
    pub fn format(&self) -> &str {
        self.inner.format()
    }

    /// The path `open` was given, normalised as `os.path.normpath` does: a part of a
    /// composite, a folder, or [`File::path`] (Python `File.opened`).
    pub fn opened(&self) -> &Path {
        &self.opened
    }

    /// The format reader that opened the file, by micro-reader's registry name ("tiff",
    /// "flex", "nd2"), as Python's `File.backend`.
    pub fn backend(&self) -> &'static str {
        self.backend
    }

    pub fn images(&self) -> &[ImageInfo] {
        &self.images
    }

    /// What opening the file warned about.
    pub fn warnings(&self) -> &[Warning] {
        &self.warnings
    }

    /// The other files this file's images are read from: a file set's members (a
    /// plate's image files, an OME companion's TIFFs, a Leica XLEF's XLIFs and frames),
    /// each once, sorted; the file itself is left out, however its path is spelled
    /// (Python `File._member_files`, for `group_files`). Empty for a file that reads
    /// only itself.
    pub fn member_files(&self) -> Vec<PathBuf> {
        let own = folders::key(&self.path);
        files_once(self.inner.member_files().into_iter().filter(|p| folders::key(p) != own))
    }

    /// Files that belong to this file set without being read as its images (Python
    /// `File._side_files`): CellVoyager correction images, a MetaMorph set's previews,
    /// a Micro-Manager acquisition's text files, an ICS file's pixel file. They still open
    /// alone. Each once, sorted.
    pub fn side_files(&self) -> Vec<PathBuf> {
        files_once(self.inner.side_files().into_iter())
    }

    /// Image `image`'s metadata at resolution level `level` (Python
    /// `image.resolutions[level].metadata`): the full resolution's, its pixel sizes
    /// scaled by the shape ratio along x, y and z.
    pub fn level_metadata(&self, image: usize, level: usize) -> Result<Metadata> {
        let md = self.metadata(image)?;
        if level == 0 {
            return Ok(md);
        }
        let info = self.image(image)?;
        let lv = info.levels.get(level).ok_or_else(|| Error::new(ErrorKind::Argument, format!(
            "level {level}: image {image} has {} resolution levels", info.levels.len())))?;
        Ok(levels::scaled(md, &info.levels[0].shape, &lv.shape))
    }

    /// Where each plane of image `image` lies (its full resolution's, which every level
    /// keeps, as it keeps `Metadata::position`), for a file that records a position per
    /// plane; None when the image's position holds for every plane, as far as the format
    /// reads. Over the image's stored plane axes ([`PlanePositions::axes`]), read only
    /// when asked.
    pub fn plane_positions(&self, image: usize) -> Result<Option<PlanePositions>> {
        self.image(image)?;
        let found = match &self.sources[image] {
            lambda::Source::One(k) => self.inner.plane_positions(*k)?,
            lambda::Source::Bands(_) => None,
        };
        // as `checked_metadata`: a position only in a nominal system the file declares
        Ok(found.filter(|p| p.coordinate_system.is_none_or(|s| self.systems.get(s).is_some_and(|s| !s.estimated))))
    }

    /// Image `image`'s metadata, its channels the folded ones (samples folded into c, as
    /// [`File::images`] lists the image).
    pub fn metadata(&self, image: usize) -> Result<Metadata> {
        let info = self.image(image)?;
        let mut md = self.stored_metadata(image)?;
        let samples = info.samples.max(1);
        if samples > 1 {
            let stored = info.levels.first().map_or(1, |l| l.shape[1] / samples);
            md.channels = folded_channels(std::mem::take(&mut md.channels), stored, samples);
        }
        Ok(md)
    }

    /// Image `image` presented as `p` ([`present`]: its own axes, canonical ones or
    /// exactly those asked for; RGB samples kept or folded into c; size-1 axes dropped).
    pub fn view(&self, image: usize, p: &present::Presentation) -> Result<present::View> {
        let bands = match &self.sources.get(image) {
            Some(lambda::Source::Bands(b)) => b.len(),
            _ => 1,
        };
        present::view(self.image(image)?, bands, p)
    }

    /// The wavelengths of a lambda scan's bands, in band order (Python
    /// `metadata.index_values["emission"]` of an image with an `l` axis); empty for any
    /// other image.
    pub fn band_values(&self, image: usize) -> Result<Vec<Option<Quantity>>> {
        self.image(image)?;
        match &self.sources[image] {
            lambda::Source::Bands(bands) => bands.iter().map(|&b| Ok(self.inner.metadata(b)?.index_values.iter()
                .find(|(k, _)| *k == lambda::EMISSION).map(|(_, q)| *q))).collect(),
            lambda::Source::One(_) => Ok(Vec::new()),
        }
    }

    /// The metadata of image `image` as `view` presents it (`AxesImage.metadata`): the
    /// channels folded when the view folds samples into c, and no pixel size of an axis
    /// the view does not have.
    ///
    /// A view with a lambda scan's `l` axis has its first band's metadata, without the
    /// band's wavelength ([`File::band_values`] lists them all).
    pub fn view_metadata(&self, image: usize, view: &present::View) -> Result<Metadata> {
        let info = self.image(image)?;
        let mut md = match &self.sources[image] {
            lambda::Source::Bands(bands) if view.lambda_axis => {
                let stored = info.levels.first().map_or(1, |l| l.shape[1] / bands.len() / info.samples.max(1));
                let mut md = self.checked_metadata(info, self.inner.metadata(bands[0])?, stored)?;
                md.index_values.retain(|(k, _)| *k != lambda::EMISSION);
                if view.fold {
                    md.channels = folded_channels(std::mem::take(&mut md.channels), stored, view.samples);
                }
                md
            }
            _ if view.fold => self.metadata(image)?,
            _ => self.stored_metadata(image)?,
        };
        // an image presented anew lists no pixel size of an axis it does not have
        if !view.as_stored {
            md.pixel_sizes.retain(|(a, _)| view.axes.contains(*a));
        }
        Ok(md)
    }

    /// [`File::view_metadata`] at resolution level `level` (`AxesImage.resolutions`): level
    /// 0's, its pixel sizes scaled by the shape ratio.
    pub fn view_level_metadata(&self, image: usize, level: usize, view: &present::View) -> Result<Metadata> {
        let md = self.view_metadata(image, view)?;
        if level == 0 {
            return Ok(md);
        }
        let info = self.image(image)?;
        let lv = info.levels.get(level).ok_or_else(|| Error::new(ErrorKind::Argument, format!(
            "level {level}: image {image} has {} resolution levels", info.levels.len())))?;
        Ok(levels::scaled(md, &info.levels[0].shape, &lv.shape))
    }

    /// Part `part` of image `image` presented as `p` (a ragged image's part as Python
    /// gives it: its own axes, samples kept, is `Presentation { axes: Native, samples:
    /// Keep, squeeze: No }`).
    pub fn part_view(&self, image: usize, part: usize, p: &present::Presentation) -> Result<present::View> {
        let (_, info) = self.part(image, part)?;
        present::view(&info, 1, p)
    }

    /// The metadata of part `part` of image `image` as `view` presents it (as
    /// [`File::view_metadata`]).
    pub fn part_view_metadata(&self, image: usize, part: usize, view: &present::View) -> Result<Metadata> {
        let (k, info) = self.part(image, part)?;
        let mut md = if view.fold {
            self.part_metadata(image, part)?
        } else {
            let stored = info.levels.first().map_or(1, |l| l.shape[1] / info.samples.max(1));
            self.checked_metadata(&info, self.inner.part_metadata(k, part)?, stored)?
        };
        if !view.as_stored {
            md.pixel_sizes.retain(|(a, _)| view.axes.contains(*a));
        }
        Ok(md)
    }

    /// Read `region` (a range per axis of `view`) of level `level` of part `part` of image
    /// `image`, laid out over the view's axes in C order.
    pub fn read_part_view(&self, image: usize, part: usize, level: usize, view: &present::View,
                          region: &[(usize, usize)]) -> Result<Vec<u8>> {
        self.read_part_view_counted(image, part, level, view, region).map(|(data, _)| data)
    }

    /// [`File::read_part_view`] and the samples read or decoded (as [`File::read_counted`]).
    pub fn read_part_view_counted(&self, image: usize, part: usize, level: usize, view: &present::View,
                                  region: &[(usize, usize)]) -> Result<(Vec<u8>, u64)> {
        let (_, info) = self.part(image, part)?;
        if level >= view.shapes.len() {
            return Err(Error::new(ErrorKind::Malformed, format!(
                "{}: {}: no level {level} (the part has {})", self.path.display(), info.name, view.shapes.len())));
        }
        let canonical = present::canonical_region(&info, view, level, region)?;
        let mut data = vec![0u8; info.region_bytes(&canonical)];
        let decoded = self.read_part_counted(image, part, level, &canonical, &mut data)?;
        let item = info.dtype.itemsize();
        let mut out = vec![0u8; region.iter().map(|(a, b)| b - a).product::<usize>() * item];
        present::arrange(view, region, &canonical, &data, item, &mut out);
        Ok((out, decoded))
    }

    /// Read `region` (a range per axis of `view`) of level `level` of image `image`, laid
    /// out over the view's axes in C order.
    pub fn read_view(&self, image: usize, level: usize, view: &present::View, region: &[(usize, usize)])
                     -> Result<Vec<u8>> {
        self.read_view_counted(image, level, view, region).map(|(data, _)| data)
    }

    /// [`File::read_view`] and the samples read or decoded (as [`File::read_counted`]).
    pub fn read_view_counted(&self, image: usize, level: usize, view: &present::View, region: &[(usize, usize)])
                             -> Result<(Vec<u8>, u64)> {
        let item = self.image(image)?.dtype.itemsize();
        let mut out = vec![0u8; region.iter().map(|(a, b)| b - a).product::<usize>() * item];
        let decoded = self.read_view_into_counted(image, level, view, region, &mut out)?;
        Ok((out, decoded))
    }

    /// [`File::read_view_counted`] into `out` (the region's size over the view's axes in C
    /// order): no buffer of its own for the result, and no copy of it.
    pub fn read_view_into_counted(&self, image: usize, level: usize, view: &present::View,
                                  region: &[(usize, usize)], out: &mut [u8]) -> Result<u64> {
        let info = self.image(image)?;
        if level >= view.shapes.len() {
            return Err(Error::new(ErrorKind::Malformed, format!(
                "{}: {}: no level {level} (the image has {})", self.path.display(), info.name, view.shapes.len())));
        }
        let item = info.dtype.itemsize();
        let want = region.iter().map(|(a, b)| b - a).product::<usize>() * item;
        if out.len() != want {
            return Err(Error::new(ErrorKind::Argument, format!(
                "{}: {}: the output holds {} bytes, the region {want}", self.path.display(), info.name, out.len())));
        }
        let canonical = present::canonical_region(info, view, level, region)?;
        let mut data = vec![0u8; info.region_bytes(&canonical)];
        let decoded = self.read_counted(image, level, &canonical, &mut data)?;
        // laid out on the read's own threads (kept samples interleaved anew: #37)
        match self.engine.pool(self.threads) {
            Ok(pool) if self.threads > 1 =>
                pool.install(|| present::arrange_on(view, region, &canonical, &data, item, out, self.threads)),
            _ => present::arrange(view, region, &canonical, &data, item, out),
        }
        Ok(decoded)
    }

    /// Image `image`'s metadata with a channel per stored channel (samples not folded).
    fn stored_metadata(&self, image: usize) -> Result<Metadata> {
        let md = match &self.sources[image] {
            lambda::Source::One(k) => self.inner.metadata(*k)?,
            lambda::Source::Bands(bands) => lambda::metadata(self.inner.as_ref(), &self.own, bands)?,
        };
        let info = self.image(image)?;
        let mut md = self.checked_metadata(info, md, info.levels.first().map_or(1, |l| l.shape[1] / info.samples.max(1)))?;
        if !self.said.lock().unwrap().insert(image) {
            md.warnings.clear();
        }
        Ok(md)
    }

    /// `md` of `info` with `stored` channels: unknown ones filled in, I2 and I3 checked.
    fn checked_metadata(&self, info: &ImageInfo, mut md: Metadata, stored: usize) -> Result<Metadata> {
        // as micro-reader's Python API: a file that says nothing of its channels has
        // that many unknown ones (`Metadata.unknown`)
        if md.channels.is_empty() {
            md.channels = vec![Channel::default(); stored];
        }
        // I2, I3: a position names a nominal system the file declares; no system without one
        match md.coordinate_system {
            Some(_) if md.position.is_empty() => md.coordinate_system = None,
            Some(s) if self.systems.get(s).is_none_or(|s| s.estimated) => return Err(Error::new(
                ErrorKind::Malformed, format!(
                    "{}: {}: its position is in coordinate system {s}, which is not a nominal system the file declares ({}) (I2)",
                    self.path.display(), info.name,
                    self.systems.iter().map(|s| s.id.as_str()).collect::<Vec<_>>().join(", ")))),
            _ => {}
        }
        Ok(md)
    }

    /// The shared coordinate systems the file's positions are in (plan 3.3, 4.2):
    /// `Metadata::coordinate_system` is an index into them. Empty for a format that
    /// declares none.
    pub fn coordinate_systems(&self) -> &[CoordinateSystem] {
        &self.systems
    }

    /// The system image `image`'s position is in, when it has a position.
    pub fn coordinate_system_of(&self, metadata: &Metadata) -> Option<&CoordinateSystem> {
        metadata.coordinate_system.and_then(|s| self.systems.get(s))
    }

    /// The plates the file's images are in: an image's index value "plate" is a plate's
    /// number here, "well" a well's in that plate. Empty for a file that is no plate.
    pub fn plates(&self) -> &[Plate] {
        &self.plates
    }

    /// The tree of what contains what (plan 3.1, 3.17): a root named after the file's
    /// stem holding plate > well > field, or series, each holding its full-resolution
    /// images; a field or series of one image collapses into it; tiles and the orthogonal
    /// indices (view, illumination, ...) make no collection. Built from the images'
    /// indices and the plates alone. Errs when they disagree (an image's plate or well
    /// that `plates` does not hold).
    pub fn collection(&self) -> Result<spatial::Collection> {
        let indices: Vec<&[(&str, i64)]> = self.images.iter().map(|im| {
            let index: &[(&'static str, i64)] = &im.index;
            index as &[(&str, i64)]
        }).collect();
        spatial::collection(&spatial::file_stem(&self.path), &indices, &self.plates)
            .map_err(|why| Error::new(ErrorKind::Malformed, format!("{}: {why}", self.path.display())))
    }

    /// [`File::collection`] over the images whose indices are `indices` (Python's tree of a
    /// file whose `images` were changed: views of them, some of them), in that order: the
    /// leaves are numbered by their place in `indices`.
    pub fn collection_of(&self, indices: &[Vec<(String, i64)>]) -> Result<spatial::Collection> {
        let owned: Vec<Vec<(&str, i64)>> = indices.iter()
            .map(|ix| ix.iter().map(|(k, v)| (k.as_str(), *v)).collect()).collect();
        let refs: Vec<&[(&str, i64)]> = owned.iter().map(|v| v.as_slice()).collect();
        spatial::collection(&spatial::file_stem(&self.path), &refs, &self.plates)
            .map_err(|why| Error::new(ErrorKind::Malformed, format!("{}: {why}", self.path.display())))
    }

    /// An image's key (plan 1.14): its index without "resolution", the name of its own
    /// coordinate system in an edge.
    pub fn image_key(&self, image: usize) -> Result<Vec<(&'static str, i64)>> {
        Ok(self.image(image)?.index.iter().filter(|(k, _)| *k != "resolution").copied().collect())
    }

    /// The edges of the file's transformation graph other than positions (plan 3.3):
    /// from an image's own system into a shared one, over the image's axes. One set per
    /// image key (an image's levels share its edges). Empty for every format but
    /// BigDataViewer (affine views and registrations) and a DICOM slide that is turned.
    pub fn coordinate_transformations(&self) -> Vec<Transformation> {
        self.transformations_said(&present::Presentation::default()).0
    }

    /// [`File::coordinate_transformations`] over the axes the images are presented
    /// with as `p` (Python's edges of a file opened with `axes=` / `samples=` /
    /// `squeeze=`: over each image's own axes).
    pub fn coordinate_transformations_as(&self, p: &present::Presentation) -> Vec<Transformation> {
        self.transformations_said(p).0
    }

    /// [`File::transformation_warnings`] with the images presented as `p`.
    pub fn transformation_warnings_as(&self, p: &present::Presentation) -> Vec<Warning> {
        self.transformations_said(p).1
    }

    /// What listing the transformations warns about (Python warns it when it lists
    /// them): an image whose edge leaves the plane its axes keep has no edge into that
    /// system (a BigDataViewer view opened with fewer than x, y and z).
    pub fn transformation_warnings(&self) -> Vec<Warning> {
        self.transformations_said(&present::Presentation::default()).1
    }

    /// What the format says of level `level` of image `image` beyond the common model
    /// (a CZI image's origin and a level's zoom, an ND2 image's sample order).
    pub fn image_facts(&self, image: usize, level: usize) -> Result<ImageFacts> {
        let info = self.image(image)?;
        if level >= info.levels.len() {
            return Err(Error::new(ErrorKind::Argument, format!(
                "level {level}: image {image} has {} resolution levels", info.levels.len())));
        }
        let own = match &self.sources[image] {
            lambda::Source::One(j) => *j,
            lambda::Source::Bands(bands) => bands[0],
        };
        Ok(self.inner.image_facts(own, level))
    }

    /// The read unit of each level of image `image` presented as `v` (Python
    /// `Image.read_unit`, `_axes.AxesImage` / `_lambda.LambdaImage`): the format's unit
    /// over the view's axes, 1 along an axis it does not have (a lambda scan's `l`),
    /// samples folded into c with the channels; None where the format declares none,
    /// and for a lambda scan's bands along c (Python's `ChannelStack` has none).
    pub fn view_units(&self, image: usize, v: &present::View) -> Result<Vec<Option<Vec<usize>>>> {
        let info = self.image(image)?;
        let own = match &self.sources[image] {
            lambda::Source::One(j) => *j,
            lambda::Source::Bands(bands) => bands[0],
        };
        Ok((0..v.shapes.len()).map(|level| {
            if v.bands > 1 && !v.lambda_axis {
                return None;
            }
            let unit = self.inner.read_unit(own, level)?;
            let mut by_axis: Vec<(char, usize)> = info.native_axes.chars().zip(unit).collect();
            if v.fold {
                let s = by_axis.iter().find(|(a, _)| *a == 's').map_or(1, |(_, n)| *n);
                by_axis.retain(|(a, _)| *a != 's');
                match by_axis.iter_mut().find(|(a, _)| *a == 'c') {
                    Some(c) => c.1 *= s,
                    None => by_axis.push(('c', s)),
                }
            }
            Some(v.axes.chars().map(|a| by_axis.iter().find(|(b, _)| *b == a).map_or(1, |(_, n)| *n)).collect())
        }).collect())
    }

    /// `Image.exact_reads` of level `level` of image `image`: the format reads any
    /// rectangle exactly (uncompressed pixels). A lambda scan's bands: no.
    pub fn exact_reads(&self, image: usize, level: usize) -> Result<bool> {
        self.image(image)?;
        Ok(match &self.sources[image] {
            lambda::Source::One(j) => self.inner.exact_reads(*j, level),
            lambda::Source::Bands(_) => false,
        })
    }

    /// What the format says of the file beyond the common model (a CZI file's damage
    /// report, an HDF5 file's link files).
    pub fn file_facts(&self) -> FileFacts {
        self.inner.file_facts()
    }

    /// What reads found that warns, once (`FormatFile::late_warnings`): said after reads.
    pub fn late_warnings(&self) -> Vec<Warning> {
        self.inner.late_warnings()
    }

    /// Where the rectangle of `height` x `width` pixels at (`y`, `x`) in the file's own
    /// pixel coordinates lies in level `level` of image `image` (Python's CZI
    /// `read_region`): measured from the image's origin ([`ImageFacts::origin`]); the
    /// part outside the image is background. Refused for an image without an origin.
    pub fn region_box(&self, image: usize, level: usize, y: i64, x: i64, height: i64, width: i64)
                      -> Result<RegionBox> {
        let info = self.image(image)?;
        let Some((oy, ox)) = self.image_facts(image, level)?.origin else {
            return Err(Error::new(ErrorKind::Unsupported, format!(
                "{}: {} has no origin in the file's own pixel coordinates (a CZI image has)",
                self.path.display(), micro_reader_formats::text::repr(&info.name))));
        };
        if width < 0 || height < 0 {
            return Err(Error::new(ErrorKind::Argument, format!("negative region size {width} x {height}")));
        }
        let shape = &info.levels[level].shape;
        let (ny, nx) = (shape[shape.len() - 2] as i64, shape[shape.len() - 1] as i64);
        let clip = |v: i64, n: i64| v.clamp(0, n);
        let (y0, x0) = (clip(y - oy, ny), clip(x - ox, nx));
        let (y1, x1) = (clip(y + height - oy, ny).max(y0), clip(x + width - ox, nx).max(x0));
        Ok(RegionBox { y: (y0 as usize, y1 as usize), x: (x0 as usize, x1 as usize),
                       at: ((y0 + oy - y) as usize, (x0 + ox - x) as usize), size: (height as usize, width as usize) })
    }

    fn transformations_said(&self, p: &present::Presentation) -> (Vec<Transformation>, Vec<Warning>) {
        let mut out = Vec::new();
        let mut said = Vec::new();
        let mut seen: Vec<Vec<(&'static str, i64)>> = Vec::new();
        for (k, info) in self.images.iter().enumerate() {
            let key: Vec<(&'static str, i64)> = info.index.iter().filter(|(n, _)| *n != "resolution").copied().collect();
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
            let own = match &self.sources[k] {
                lambda::Source::One(j) => *j,
                lambda::Source::Bands(bands) => bands[0],
            };
            let edges = self.inner.edges(own);
            if edges.is_empty() {
                continue;
            }
            // over the axes the image is presented with (its listed axes when the
            // presentation cannot be made)
            let axes = self.view(k, p).map_or_else(|_| info.axes.clone(), |v| v.axes);
            for (system, matrix) in edges {
                match spatial::edge_over(&matrix, &axes) {
                    Some(transform) => out.push(Transformation { transform, input: Endpoint::Image(k),
                                                                 output: Endpoint::System(system) }),
                    None => said.push(Warning::new(Category::User, format!(
                        "{}: {} has no edge into {}: its views leave the plane its axes {} keep (open it with x, y and z, e.g. squeeze=False, for the edge)", self.path.display(), micro_reader_formats::text::repr(&info.name),
                        micro_reader_formats::text::repr(&self.systems[system].id), micro_reader_formats::text::repr(&axes)))),
                }
            }
        }
        (out, said)
    }

    fn image(&self, image: usize) -> Result<&ImageInfo> {
        self.images.get(image).ok_or_else(|| Error::new(ErrorKind::Malformed, format!(
            "{}: no image {image} (the file has {})", self.path.display(), self.images.len())))
    }

    /// Read `region`, (start, stop) along each of the image's axes, of level `level`
    /// into `out`: C order over the axes (samples folded into c), native byte order; `out` must be
    /// exactly `ImageInfo::region_bytes(region)` long.  Parts of the region with
    /// nothing stored are 0.
    pub fn read(&self, image: usize, level: usize, region: &[(usize, usize)], out: &mut [u8]) -> Result<()> {
        self.read_on(image, level, region, out, self.threads).map(|_| ())
    }

    /// [`File::read`] on `threads` threads for this read only (1: on the caller's thread),
    /// instead of the reader's ([`Reader::with_threads`]): a caller that plans its own
    /// threads (dyna's engine, through microgate) passes them per read.
    pub fn read_with_threads(&self, image: usize, level: usize, region: &[(usize, usize)], out: &mut [u8],
                             threads: usize) -> Result<()> {
        self.read_on(image, level, region, out, threads.max(1)).map(|_| ())
    }

    /// [`File::read`], returning the samples read or decoded to fill `out` (Python
    /// `ReadStats.pixels_read`: the read engine's count; a read that does not go through
    /// the engine counts the samples asked for).
    pub fn read_counted(&self, image: usize, level: usize, region: &[(usize, usize)], out: &mut [u8]) -> Result<u64> {
        self.read_on(image, level, region, out, self.threads)
    }

    /// [`File::read`] on `threads` threads: the samples read or decoded.
    fn read_on(&self, image: usize, level: usize, region: &[(usize, usize)], out: &mut [u8], threads: usize)
               -> Result<u64> {
        let info = self.image(image)?;
        let zero = !(matches!(&self.sources[image], lambda::Source::One(_)) && self.inner.fills_reads());
        if !self.checked_region(info, level, region, out, zero)? {
            return Ok(0);
        }
        let cx = ReadContext::new(&self.engine, threads);
        take_decoded();
        let done = match &self.sources[image] {
            lambda::Source::One(k) => self.inner.read(&cx, *k, level, region, out),
            lambda::Source::Bands(bands) => lambda::read(self.inner.as_ref(), &cx, &self.own, bands, region, out),
        };
        let outside = take_decoded();
        done?;
        if let Some(n) = outside {
            cx.add_decoded(n);
        }
        Ok(cx.decoded(region.iter().map(|(a, b)| (b - a) as u64).product()))
    }

    /// For a file set (a plate, an OME companion set, a MetaMorph or Micro-Manager
    /// acquisition): open every member file once and check that it is the plane its index
    /// describes (size, type, one plane), as Python's `File.check_members`. Reading makes
    /// the same check plane by plane, at no cost; this finds a file that does not fit
    /// before anything is read, at the cost of opening every member. Returns the number
    /// of members checked (0 for a file that is not a file set); a `Malformed` error
    /// (`CorruptFileError`) names the members that do not fit.
    pub fn check_members(&self) -> Result<usize> {
        let (checked, bad) = self.inner.check_members(self.threads)?;
        if bad.is_empty() {
            return Ok(checked);
        }
        let mut shown = bad.iter().take(5).cloned().collect::<Vec<_>>().join("; ");
        if bad.len() > 5 {
            shown.push_str(&format!("; ... ({} in all)", bad.len()));
        }
        Err(Error::new(ErrorKind::Malformed, format!("{}: {} of {checked} member files do not fit the index: {shown}",
                                                     micro_reader_formats::text::repr(&self.path.to_string_lossy()),
                                                     bad.len())))
    }

    /// A CZI file's canvas (Python `File.canvas(**key)`): every full-resolution
    /// subblock whose key dimensions (rotation, view, illumination, phase, block) have
    /// the values `key` gives, composed on one canvas, as a file of that one image,
    /// named "<file name> canvas", its index the key. A dimension with several values
    /// must be given. An `Argument` error for an unknown or missing key; `Unsupported`
    /// for a file of another format.
    pub fn canvas(&self, key: &[(&str, i64)]) -> Result<File> {
        let inner = self.inner.canvas(key, &self.engine)?;
        let mut images = inner.images();
        for im in &mut images {
            if im.native_axes.is_empty() {
                im.native_axes = if im.samples > 1 { "tczyxs" } else { "tczyx" }.into();
            }
        }
        Ok(File { path: self.path.clone(), opened: self.opened.clone(), backend: self.backend, own: images.clone(),
                  sources: (0..images.len()).map(lambda::Source::One).collect(), images, warnings: Vec::new(),
                  systems: inner.coordinate_systems(), plates: Vec::new(), inner, engine: self.engine.clone(),
                  threads: self.threads, said: Default::default() })
    }

    /// Image `image`'s parts when it is ragged (Python `image.parts`): its channel
    /// groups that share one sampling, each an image of its own with index `part` (a plate
    /// field whose channels have different z, a CZI scene whose channels have different
    /// pixel types). Empty for an image that is not ragged (Python lists the image itself).
    /// A ragged image reads whole when its parts lie on one grid, zeros where a part has
    /// no plane; otherwise its `unreadable` says so and its parts are read instead.
    /// Whether image `image`'s channels do not share one sampling (Python `image.is_ragged`):
    /// it has parts ([`File::parts`]) whose shapes differ along an axis other than c. Parts
    /// that differ in their channels and pixel type only (a CZI scene of 8- and 16-bit
    /// channels, Python's `ChannelStack`) make a mixed-type image, not a ragged one.
    pub fn open_members(&self) -> usize {
        self.inner.open_members()
    }

    /// Release the file's handles now (dropping the file does it too): what opening
    /// worked out stays (its images, metadata and facts), and a read afterwards opens
    /// what it needs again.
    pub fn release(&self) {
        self.inner.close(&self.engine);
    }

    pub fn is_ragged(&self, image: usize) -> Result<bool> {
        let parts = self.parts(image)?;
        let shape = |im: &ImageInfo| -> Vec<usize> {
            let s = &im.levels[0].shape;
            im.axes.chars().zip(s).filter(|(a, _)| *a != 'c').map(|(_, &n)| n).collect()
        };
        Ok(parts.len() > 1 && parts.iter().any(|p| shape(p) != shape(&parts[0])))
    }

    pub fn parts(&self, image: usize) -> Result<Vec<ImageInfo>> {
        self.image(image)?;
        let lambda::Source::One(k) = &self.sources[image] else {
            return Ok(Vec::new());
        };
        let pyramidal = self.images.iter().any(|im| im.levels.len() > 1);
        Ok(self.inner.parts(*k).into_iter().map(|mut im| {
            if im.native_axes.is_empty() {
                im.native_axes = if im.samples > 1 { "tczyxs" } else { "tczyx" }.into();
            }
            im.index.retain(|(k, _)| *k != "resolution");
            if pyramidal {
                im.index.push(("resolution", 0));
            }
            im
        }).collect())
    }

    /// The metadata of part `part` of image `image` (its channels the folded ones).
    pub fn part_metadata(&self, image: usize, part: usize) -> Result<Metadata> {
        let (k, info) = self.part(image, part)?;
        let samples = info.samples.max(1);
        let stored = info.levels.first().map_or(1, |l| l.shape[1] / samples);
        let mut md = self.checked_metadata(&info, self.inner.part_metadata(k, part)?, stored)?;
        if samples > 1 {
            md.channels = folded_channels(std::mem::take(&mut md.channels), stored, samples);
        }
        Ok(md)
    }

    /// Read `region` of level `level` of part `part` of image `image`, as [`File::read`].
    pub fn read_part(&self, image: usize, part: usize, level: usize, region: &[(usize, usize)], out: &mut [u8])
                     -> Result<()> {
        let (k, info) = self.part(image, part)?;
        if !self.checked_region(&info, level, region, out, true)? {
            return Ok(());
        }
        let cx = ReadContext::new(&self.engine, self.threads);
        self.inner.read_part(&cx, k, part, level, region, out)
    }

    /// [`File::read_part`], returning the samples read or decoded (as [`File::read_counted`]).
    pub fn read_part_counted(&self, image: usize, part: usize, level: usize, region: &[(usize, usize)],
                             out: &mut [u8]) -> Result<u64> {
        let (k, info) = self.part(image, part)?;
        if !self.checked_region(&info, level, region, out, true)? {
            return Ok(0);
        }
        let cx = ReadContext::new(&self.engine, self.threads);
        self.inner.read_part(&cx, k, part, level, region, out)?;
        Ok(cx.decoded(region.iter().map(|(a, b)| (b - a) as u64).product()))
    }

    /// [`File::read_part`] into a new buffer.
    pub fn read_part_vec(&self, image: usize, part: usize, level: usize, region: &[(usize, usize)]) -> Result<Vec<u8>> {
        let (_, info) = self.part(image, part)?;
        let mut out = vec![0u8; info.region_bytes(region)];
        self.read_part(image, part, level, region, &mut out)?;
        Ok(out)
    }

    /// The format's image and the listing of part `part` of image `image`.
    fn part(&self, image: usize, part: usize) -> Result<(usize, ImageInfo)> {
        let parts = self.parts(image)?;
        let (lambda::Source::One(k), Some(info)) = (&self.sources[image], parts.into_iter().nth(part)) else {
            return Err(Error::new(ErrorKind::Argument, format!(
                "{}: {}: no part {part} (the image has {})", self.path.display(), self.images[image].name,
                self.parts(image)?.len())));
        };
        Ok((*k, info))
    }

    /// Checks a read of `region` of level `level` of `info` into `out` and zeroes `out`
    /// when `zero` (the format does not fill its reads itself, `FormatFile::fills_reads`):
    /// false when there is nothing to read (an empty region).
    fn checked_region(&self, info: &ImageInfo, level: usize, region: &[(usize, usize)], out: &mut [u8], zero: bool)
                      -> Result<bool> {
        let bad = |m: String| Err(Error::new(ErrorKind::Malformed, format!("{}: {}: {m}", self.path.display(), info.name)));
        if let Some(why) = &info.unreadable {
            return Err(Error::new(ErrorKind::Unsupported, format!("{}: {}: {why}", self.path.display(), info.name)));
        }
        let Some(lv) = info.levels.get(level) else {
            return bad(format!("no level {level} (the image has {})", info.levels.len()));
        };
        if region.len() != lv.shape.len() {
            return bad(format!("a region needs {} ranges ({}), not {}", lv.shape.len(), info.axes, region.len()));
        }
        for ((a, b), (n, axis)) in region.iter().zip(lv.shape.iter().zip(info.axes.chars())) {
            if a > b || b > n {
                return bad(format!("{axis} range {a}..{b} outside 0..{n}"));
            }
        }
        let need = info.region_bytes(region);
        if out.len() != need {
            return bad(format!("the output holds {} bytes; the region needs {need}", out.len()));
        }
        if need == 0 {
            return Ok(false);
        }
        if zero {
            out.fill(0);
        }
        Ok(true)
    }

    /// [`File::read`] into a new buffer.
    pub fn read_vec(&self, image: usize, level: usize, region: &[(usize, usize)]) -> Result<Vec<u8>> {
        let info = self.image(image)?;
        let mut out = vec![0u8; info.region_bytes(region)];
        self.read(image, level, region, &mut out)?;
        Ok(out)
    }
}

impl Drop for File {
    fn drop(&mut self) {
        self.inner.close(&self.engine);
    }
}

/// `_axes.folded_channels`: `n` channels of `samples` samples each as `n * samples`
/// channels, channel-major. A list with one channel per sample already is kept;
/// otherwise each channel becomes "<name> R" / "G" / "B" ("A"), tinted, keeping its
/// wavelengths; an unnamed one among several is "Channel {c} R"; a single unnamed
/// channel gives unnamed, tinted channels; two channels of one name are "<name> {c} R";
/// other sample counts are numbered ("<name> 0") and untinted.
fn folded_channels(channels: Vec<Channel>, n: usize, samples: usize) -> Vec<Channel> {
    if channels.len() == n * samples {
        return channels;
    }
    let channels = if channels.len() == n { channels } else { vec![Channel::default(); n] };
    let labels: Vec<String> = match samples {
        3 => ["R", "G", "B"].map(String::from).to_vec(),
        4 => ["R", "G", "B", "A"].map(String::from).to_vec(),
        _ => (0..samples).map(|i| i.to_string()).collect(),
    };
    let colors: Vec<Option<&str>> = match samples {
        3 => vec![Some("#FF0000"), Some("#00FF00"), Some("#0000FF")],
        4 => vec![Some("#FF0000"), Some("#00FF00"), Some("#0000FF"), Some("#FFFFFF")],
        _ => vec![None; samples],
    };
    let named = |c: &Channel| c.name.as_deref().is_some_and(|s| !s.is_empty());
    let single_unnamed = n == 1 && !named(&channels[0]);
    let mut out = Vec::with_capacity(n * samples);
    for (c, ch) in channels.iter().enumerate() {
        let same = channels.iter().filter(|o| o.name == ch.name).count();
        let label = if named(ch) {
            let name = ch.name.clone().unwrap_or_default();
            if same == 1 { name } else { format!("{name} {c}") }
        } else {
            format!("Channel {c}")
        };
        for i in 0..samples {
            out.push(Channel {
                name: (!single_unnamed).then(|| format!("{label} {}", labels[i])),
                color: colors[i].map(String::from),
                emission: ch.emission,
                excitation: ch.excitation,
                ..Default::default()
            });
        }
    }
    out
}

/// A read engine error (it names the file and offset) as this crate's error.
pub(crate) fn engine_error(message: String) -> Error {
    // the engine's errors are text: a block over the memory budget is told by the
    // advice every `memory::too_large` gives (a `MemoryLimitError`, not a corrupt file)
    let kind = if message.contains("micro_reader.set_memory_limit(") { ErrorKind::MemoryLimit } else { ErrorKind::Malformed };
    Error::new(kind, message)
}

/// An engine codec with micro-reader-core's defaults (as its Python `Codec`), for the
/// fields a format sets: raw, one byte, one sample.
pub(crate) fn codec_defaults() -> engine::Codec {
    engine::Codec {
        kind: engine::Kind::parse("raw").expect("the engine reads raw"), itemsize: 1, samples: 1, predictor: 1,
        big_endian: false, colour: micro_reader_codecs::decode::JpegColour::parse("auto").expect("auto colour"),
        jpeg_header: false, eer: (7, 2, 2), gap: 32 << 10, bgr: false, hdf5: Vec::new(), hdf5_mask: 0, bits: 0,
        reverse_bits: false, scaled: None, row_bytes: 0, area: 0, stream: 0,
    }
}

/// The engine's codec for a format model's codec spec.
pub(crate) fn codec(spec: &micro_reader_formats::model::CodecSpec) -> Result<engine::Codec> {
    use micro_reader_codecs::decode::JpegColour;
    let kind = engine::Kind::parse(spec.kind).ok_or_else(|| Error::new(ErrorKind::Unsupported,
        format!("codec {:?}: not one the read engine decodes", spec.kind)))?;
    let colour = JpegColour::parse(spec.colour).ok_or_else(|| Error::new(ErrorKind::Malformed,
        format!("JPEG colour {:?}", spec.colour)))?;
    let c = engine::Codec {
        kind, itemsize: spec.itemsize, samples: spec.samples, predictor: 1, big_endian: spec.big_endian,
        colour, jpeg_header: false, eer: (7, 2, 2), gap: if spec.gap != 0 { spec.gap } else { 32 << 10 },
        bgr: spec.bgr, hdf5: Vec::new(), hdf5_mask: 0, bits: 0, reverse_bits: false, scaled: None,
        row_bytes: 0, area: 0, stream: 0,
    };
    c.check().map_err(engine_error)?;
    Ok(c)
}

/// The pixel type a format model names, by numpy's name ("uint16") or type string in
/// little-endian or no byte order ("<u2", "|u1", "u1"); None for the types the Rust API
/// does not have (complex, bool, big-endian strings).
pub(crate) fn dtype_of(name: &str) -> Option<DType> {
    let code = name.strip_prefix(['<', '|', '=']).unwrap_or(name);
    Some(match code {
        "uint8" | "u1" => DType::U8,
        "uint16" | "u2" => DType::U16,
        "int16" | "i2" => DType::I16,
        "uint32" | "u4" => DType::U32,
        "int32" | "i4" => DType::I32,
        "float32" | "f4" => DType::F32,
        "float64" | "f8" => DType::F64,
        "int8" | "i1" => DType::I8,
        "uint64" | "u8" => DType::U64,
        "int64" | "i8" => DType::I64,
        "float16" | "f2" => DType::F16,
        "bool" | "b1" | "?" => DType::Bool,
        "complex64" | "c8" => DType::C64,
        "complex128" | "c16" => DType::C128,
        _ => return None,
    })
}

/// The pixel type that holds every value of `a` and of `b` unchanged, as numpy's
/// `result_type` gives it (uint8 + uint16 -> uint16, uint16 + int16 -> int32,
/// int16 + float32 -> float32, int32 + float32 -> float64); None when that is a
/// type images here do not have.
pub(crate) fn promote(a: DType, b: DType) -> Option<DType> {
    use DType::*;
    if a == b {
        return Some(a);
    }
    match (a, b) {
        // numpy: bool with any type is that type
        (Bool, x) | (x, Bool) => return Some(x),
        // a complex type with any other: complex64 when float32 holds both real parts
        (C64 | C128, _) | (_, C64 | C128) => {
            let wide = |d: DType| matches!(d, C128 | F64 | U32 | I32 | U64 | I64);
            return Some(if wide(a) || wide(b) { C128 } else { C64 });
        }
        _ => {}
    }
    // (float, signed, bits)
    let facts = |d: DType| match d {
        U8 => (false, false, 8), U16 => (false, false, 16), I16 => (false, true, 16),
        U32 => (false, false, 32), I32 => (false, true, 32), F32 => (true, true, 32), F64 => (true, true, 64),
        I8 => (false, true, 8), U64 => (false, false, 64), I64 => (false, true, 64), F16 => (true, true, 16),
        Bool | C64 | C128 => unreachable!("handled above"),
    };
    let ((fa, sa, ba), (fb, sb, bb)) = (facts(a), facts(b));
    let pick = |float: bool, signed: bool, bits: u32| match (float, signed, bits) {
        (true, _, 16) => Some(F16), (true, _, 32) => Some(F32), (true, _, 64) => Some(F64),
        (false, false, 8) => Some(U8), (false, false, 16) => Some(U16), (false, false, 32) => Some(U32),
        (false, false, 64) => Some(U64),
        (false, true, 8) => Some(I8), (false, true, 16) => Some(I16), (false, true, 32) => Some(I32),
        (false, true, 64) => Some(I64),
        _ => None,
    };
    if fa || fb {
        // an integer of 8 bits fits a float16, of 16 bits a float32, a wider one a float64
        let need = |f: bool, bits: u32| if f { bits } else if bits <= 16 { 2 * bits } else { 64 };
        return pick(true, true, need(fa, ba).max(need(fb, bb)));
    }
    if sa == sb {
        return pick(false, sa, ba.max(bb));
    }
    let (ub, ib) = if sa { (bb, ba) } else { (ba, bb) };
    // no integer holds uint64 and int64: numpy gives float64
    if ub == 64 {
        return Some(F64);
    }
    pick(false, true, if ub < ib { ib } else { 2 * ub })
}

/// An IEEE half-precision value (its bits) as a float64.
pub(crate) fn f16_to_f64(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = ((h >> 10) & 0x1f, (h & 0x3ff) as f64);
    sign * match e {
        0 => m * 2f64.powi(-24),
        31 => if m == 0.0 { f64::INFINITY } else { f64::NAN },
        _ => (1.0 + m / 1024.0) * 2f64.powi(e as i32 - 15),
    }
}

/// The half-precision bits of `v`, a value a float16 holds exactly (an integer of
/// eight bits, all that [`widen`] makes one of).
fn f16_of(v: f64) -> u16 {
    let sign = if v.is_sign_negative() { 0x8000 } else { 0 };
    let a = v.abs();
    if a == 0.0 {
        return sign;
    }
    let e = a.log2().floor() as i32;
    let m = ((a / 2f64.powi(e) - 1.0) * 1024.0).round() as u16;
    sign | (((e + 15) as u16) << 10) | m
}

/// `src`, values of type `from` in native byte order, into `dst` as type `to`,
/// a type [`promote`] gave, so every value stays as it is.
pub(crate) fn widen(src: &[u8], from: DType, dst: &mut [u8], to: DType) {
    if from == to {
        dst.copy_from_slice(src);
        return;
    }
    let (fi, ti) = (from.itemsize(), to.itemsize());
    if matches!(to, DType::C64 | DType::C128) {
        for (s, d) in src.chunks_exact(fi).zip(dst.chunks_exact_mut(ti)) {
            let (re, im) = match from {
                DType::C64 => (f32::from_ne_bytes(s[..4].try_into().unwrap()) as f64,
                               f32::from_ne_bytes(s[4..].try_into().unwrap()) as f64),
                DType::C128 => (f64::from_ne_bytes(s[..8].try_into().unwrap()),
                                f64::from_ne_bytes(s[8..].try_into().unwrap())),
                _ => {
                    let mut one = [0u8; 8];
                    widen(s, from, &mut one, DType::F64);
                    (f64::from_ne_bytes(one), 0.0)
                }
            };
            if to == DType::C64 {
                d[..4].copy_from_slice(&(re as f32).to_ne_bytes());
                d[4..].copy_from_slice(&(im as f32).to_ne_bytes());
            } else {
                d[..8].copy_from_slice(&re.to_ne_bytes());
                d[8..].copy_from_slice(&im.to_ne_bytes());
            }
        }
        return;
    }
    for (s, d) in src.chunks_exact(fi).zip(dst.chunks_exact_mut(ti)) {
        // every value of these types is exact as a float64 (64-bit integers are
        // widened only to float64, as numpy does)
        let v = match from {
            DType::U8 => s[0] as f64,
            DType::U16 => u16::from_ne_bytes([s[0], s[1]]) as f64,
            DType::I16 => i16::from_ne_bytes([s[0], s[1]]) as f64,
            DType::U32 => u32::from_ne_bytes(s.try_into().unwrap()) as f64,
            DType::I32 => i32::from_ne_bytes(s.try_into().unwrap()) as f64,
            DType::F32 => f32::from_ne_bytes(s.try_into().unwrap()) as f64,
            DType::F64 => f64::from_ne_bytes(s.try_into().unwrap()),
            DType::I8 => s[0] as i8 as f64,
            DType::U64 => u64::from_ne_bytes(s.try_into().unwrap()) as f64,
            DType::I64 => i64::from_ne_bytes(s.try_into().unwrap()) as f64,
            DType::F16 => f16_to_f64(u16::from_ne_bytes([s[0], s[1]])),
            DType::Bool => s[0] as f64,
            // promote widens a complex type only to a complex one (above)
            DType::C64 | DType::C128 => unreachable!("a complex type widened to a real one"),
        };
        match to {
            DType::U8 => d[0] = v as u8,
            DType::U16 => d.copy_from_slice(&(v as u16).to_ne_bytes()),
            DType::I16 => d.copy_from_slice(&(v as i16).to_ne_bytes()),
            DType::U32 => d.copy_from_slice(&(v as u32).to_ne_bytes()),
            DType::I32 => d.copy_from_slice(&(v as i32).to_ne_bytes()),
            DType::F32 => d.copy_from_slice(&(v as f32).to_ne_bytes()),
            DType::F64 => d.copy_from_slice(&v.to_ne_bytes()),
            DType::I8 => d[0] = v as i8 as u8,
            DType::U64 => d.copy_from_slice(&(v as u64).to_ne_bytes()),
            DType::I64 => d.copy_from_slice(&(v as i64).to_ne_bytes()),
            DType::F16 => d.copy_from_slice(&f16_of(v).to_ne_bytes()),
            DType::Bool => d[0] = (v != 0.0) as u8,
            DType::C64 | DType::C128 => unreachable!("complex handled above"),
        }
    }
}


/// A read of `region` over (t, folded c, z, y, x), C order, into `out`, for an image
/// with `samples` samples per stored channel and `item` bytes per sample: channel k of
/// the output is sample k % S of stored channel k / S.  `read_stored` gets the region
/// with c over whole stored channels, the output's byte strides along (t, stored c, z,
/// y, x, sample), and the output it fills.  A c range that starts or stops inside a
/// stored channel's samples reads the stored channels around it, then copies the
/// wanted ones.
pub(crate) fn fold_read(region: &[(usize, usize)], samples: usize, item: usize, out: &mut [u8],
                        mut read_stored: impl FnMut(&[(usize, usize)], [i64; 6], &mut [u8]) -> Result<()>)
                        -> Result<()> {
    fn n(r: &[(usize, usize)], d: usize) -> usize {
        r[d].1 - r[d].0
    }
    let s = samples.max(1);
    // the bytes of one folded channel of one time point: z, y, x
    let slab = n(region, 2) * n(region, 3) * n(region, 4) * item;
    let strides = |r: &[(usize, usize)]| {
        let slab = slab as i64;
        [n(r, 1) as i64 * slab, s as i64 * slab, (n(r, 3) * n(r, 4) * item) as i64, (n(r, 4) * item) as i64,
         item as i64, slab]
    };
    let stored = |r: &[(usize, usize)]| {
        let mut v = r.to_vec();
        v[1] = (r[1].0 / s, r[1].1 / s);
        v
    };
    let (a, b) = region[1];
    let (lo, hi) = (a / s * s, b.div_ceil(s) * s);
    if (lo, hi) == (a, b) {
        return read_stored(&stored(region), strides(region), out);
    }
    let mut wide = region.to_vec();
    wide[1] = (lo, hi);
    let mut tmp = vec![0u8; n(region, 0) * (hi - lo) * slab];
    read_stored(&stored(&wide), strides(&wide), &mut tmp)?;
    let (skip, keep) = ((a - lo) * slab, (b - a) * slab);
    for t in 0..n(region, 0) {
        let src = t * (hi - lo) * slab + skip;
        out[t * keep..(t + 1) * keep].copy_from_slice(&tmp[src..src + keep]);
    }
    Ok(())
}

/// [`fold_read`] for a format whose stored read takes a sample range: a region within one
/// stored channel asks for its samples only (`stored` then has a sixth range, the
/// samples, and the output starts at the first of them), as Python's TIFF reader reads
/// only the samples asked for of planar-separate pixels. Else as [`fold_read`].
pub(crate) fn fold_read_samples(region: &[(usize, usize)], samples: usize, item: usize, out: &mut [u8],
                                mut read_stored: impl FnMut(&[(usize, usize)], [i64; 6], &mut [u8]) -> Result<()>)
                                -> Result<()> {
    let s = samples.max(1);
    let (a, b) = region[1];
    if s > 1 && b > a && (a % s != 0 || b % s != 0) && a / s == (b - 1) / s {
        let n = |d: usize| region[d].1 - region[d].0;
        let slab = n(2) * n(3) * n(4) * item;
        let strides = [((b - a) * slab) as i64, (s * slab) as i64, (n(3) * n(4) * item) as i64, (n(4) * item) as i64,
                       item as i64, slab as i64];
        let mut stored = region.to_vec();
        stored[1] = (a / s, a / s + 1);
        stored.push((a % s, (b - 1) % s + 1));
        return read_stored(&stored, strides, out);
    }
    fold_read(region, samples, item, out, read_stored)
}

/// The engine's rows of a format's plan: FILE through `file` (the plan's file number ->
/// the engine's), DST moved to the output at `addr`.
pub(crate) fn engine_rows(rows: &[[i64; micro_reader_formats::model::PLAN_COLUMNS]], addr: usize,
                          mut file: impl FnMut(i64) -> Result<i64>) -> Result<Vec<i64>> {
    let mut flat = Vec::with_capacity(rows.len() * micro_reader_formats::model::PLAN_COLUMNS);
    for row in rows {
        let mut r = *row;
        r[engine::FILE] = file(r[engine::FILE])?;
        r[engine::DST] += addr as i64;
        flat.extend_from_slice(&r);
    }
    Ok(flat)
}

#[cfg(test)]
mod promote_tests {
    use super::{folded_channels, promote, widen, Channel, DType::*};

    #[test]
    fn folding_names_rgb_channels() {
        let named = |s: &str| Channel { name: Some(s.into()), ..Default::default() };
        let got: Vec<_> = folded_channels(vec![named("TL")], 1, 3).into_iter().map(|c| c.name).collect();
        assert_eq!(got, [Some("TL R".into()), Some("TL G".into()), Some("TL B".into())]);
        let got: Vec<_> = folded_channels(vec![named("BF"), named("BF")], 2, 3).into_iter().map(|c| c.name).collect();
        assert_eq!(got[0], Some("BF 0 R".into()));
        assert_eq!(got[3], Some("BF 1 R".into()));
        let got = folded_channels(vec![Channel::default()], 1, 3);
        assert!(got.iter().all(|c| c.name.is_none()));
        assert_eq!(got[1].color.as_deref(), Some("#00FF00"));
    }

    #[test]
    fn as_numpy() {
        assert_eq!(promote(U8, U16), Some(U16));
        assert_eq!(promote(U8, I16), Some(I16));
        assert_eq!(promote(U16, I16), Some(I32));
        assert_eq!(promote(I16, U32), Some(I64));
        assert_eq!(promote(U32, I32), Some(I64));
        assert_eq!(promote(U64, I64), Some(F64));
        assert_eq!(promote(U8, F16), Some(F16));
        assert_eq!(promote(I8, U8), Some(I16));
        assert_eq!(promote(U16, F16), Some(F32));
        assert_eq!(promote(U16, F32), Some(F32));
        assert_eq!(promote(I32, F32), Some(F64));
        assert_eq!(promote(F32, F64), Some(F64));
    }

    #[test]
    fn widening_keeps_values() {
        let src: Vec<u8> = [-3i16, 300].iter().flat_map(|v| v.to_ne_bytes()).collect();
        let mut dst = vec![0u8; 8];
        widen(&src, I16, &mut dst, F32);
        let got: Vec<f32> = dst.as_chunks::<4>().0.iter().map(|c| f32::from_ne_bytes(*c)).collect();
        assert_eq!(got, [-3.0, 300.0]);
        let src = [0u8, 7, 255];
        let mut dst = vec![0u8; 6];
        widen(&src, U8, &mut dst, F16);
        let back: Vec<f64> = dst.as_chunks::<2>().0.iter().map(|c| super::f16_to_f64(u16::from_ne_bytes(*c))).collect();
        assert_eq!(back, [0.0, 7.0, 255.0]);
        assert_eq!(super::f16_to_f64(0x3c00), 1.0);
        assert_eq!(super::f16_to_f64(0xc000), -2.0);
    }
}
