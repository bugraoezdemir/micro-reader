//! OME companion files and OME-TIFF plates through the Rust API:
//! `micro_reader_formats::companion_files::Companion` (Workplan RP5, MR56: the
//! companion's images, plates and metadata in Rust), its members' planes read through
//! the plane set (`planes`), as micro-reader's Python backend (`backends/companion.py`,
//! the Rust route) drives it.
//!
//! - A `.companion.ome` file: one image per OME `Image` that has any of its files
//!   (index `series`; with `plates`, the plate's `plate`, `acquisition`, `well`,
//!   `field`), its planes stacked to t, c, z from the member TIFFs.
//! - An OME-TIFF whose own OME-XML holds a `Plate` with placed images, opened with
//!   `plates` (CQ1's `MeasurementResult.ome.tif`): read as the companion it is, a plane
//!   that names no file one of this file's own (`tiff._ome_plate`). When every plane it
//!   lists is its own (Harmony's stitched images), only the plate is taken from here
//!   (`own_plate`): the TIFF reader makes the images, with the levels the file stores.

use std::path::Path;

use micro_reader_codecs::decode::HAS_LIBJPEG_TURBO;
use micro_reader_formats::companion::Plate;
use micro_reader_formats::companion_files::{parsed, CFile, CPlate, Companion};

use crate::engine::Engine;
use crate::planes::Planes;
use crate::{fold_read, DType, Error, ErrorKind, FormatFile, ImageInfo, LevelInfo, Metadata, ReadContext, Result};

pub struct CompanionFile {
    format: &'static str,
    companion: Companion,
    file: CFile,
    planes: Planes,
    /// the plane set's number of each image
    set_images: Vec<usize>,
    warnings: Vec<crate::Warning>,
    /// a member opened alone: the file its metadata came from
    member_of: Option<String>,
}

impl CompanionFile {
    /// Image `k`'s information alone (read_unit asks per image: building every
    /// image's each time made opening a file of thousands of images quadratic).
    fn image_info(&self, k: usize) -> Option<ImageInfo> {
        let im = self.file.images.get(k)?;
        let dt = crate::dtype_of(&im.dtype);
        let [nt, nc, nz, ny, nx] = im.shape.map(|n| n as usize);
        Some(ImageInfo {
            name: im.name.clone(),
            index: im.index.clone(),
            axes: "tczyx".into(),
            // a member's block: its own order leaves out what the metadata says
            // nothing about (Python `as_axes(squeeze=drop)`)
            native_axes: if im.drop.is_empty() { String::new() } else {
                let s = if im.samples > 1 { "tczyxs" } else { "tczyx" };
                s.chars().filter(|a| !im.drop.contains(*a)).collect()
            },
            samples: im.samples,
            dtype: dt.unwrap_or(DType::U8),
            levels: vec![LevelInfo { shape: vec![nt, nc * im.samples, nz, ny, nx], tile: (ny, nx) }],
            own_name: im.own_name.clone(),
            main_scan: false,
            role: None,
            label: None,
            attachment: false,
            unreadable: dt.is_none().then(|| format!(
                "pixel type {}: not one of the Rust API's types yet", im.dtype)),
        })
    }

    /// The companion at `path`; `own_planes`: an OME-TIFF whose planes without a file
    /// name are its own.
    fn open_as(path: &Path, plates: bool, own_planes: bool, format: &'static str) -> Result<Self> {
        Self::build(path, path, plates, own_planes, format, |_| Ok(None))
    }

    /// The companion at `source`, opened as `path` (the file the user named); `plan`:
    /// the plates, when they come from elsewhere than the OME-XML (scanR).
    fn build(path: &Path, source: &Path, plates: bool, own_planes: bool, format: &'static str,
             plan: impl FnOnce(&Companion) -> Result<Option<Vec<Plate>>>) -> Result<Self> {
        let text = path.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
            format!("{}: the companion reader needs a path in Unicode", path.display())))?;
        let source = std::path::absolute(source).unwrap_or_else(|_| source.to_path_buf());
        let companion = Companion::new(parsed(&source, own_planes)?, crate::settings::open_members(), true, HAS_LIBJPEG_TURBO);
        let mut warnings = Vec::new();
        if let Some((declared, at, used)) = companion.core.fallback.as_ref()
            .filter(|_| !companion.core.fallback_told.swap(true, std::sync::atomic::Ordering::Relaxed)) {
            use micro_reader_formats::text::repr;
            warnings.push(crate::Warning::new(crate::Category::Companion, format!("{}: its XML declares {} but its bytes are not ({at}); read as {}",
                                  repr(text), repr(declared), repr(used))));
        }
        let plan = plan(&companion)?;
        let file = companion.file(text, plates, plan.as_deref())?;
        Ok(Self::assemble(format, companion, file, warnings, crate::settings::open_members()))
    }

    /// One more warning, given with the file's own.
    pub fn warn(&mut self, warning: crate::Warning) {
        self.warnings.push(warning);
    }

    /// The file of `companion`'s images `file`, their planes added to its plane set.
    fn assemble(format: &'static str, companion: Companion, file: CFile, mut warnings: Vec<crate::Warning>, open: usize) -> Self {
        warnings.extend(file.warnings.iter().map(|(k, t)| crate::Warning::of_kind(k, t.clone())));
        let set_images = file.images.iter().map(|im| {
            let planes: Vec<_> = im.planes.iter().map(|(k, p, ifd)| (*k, p.clone(), Some(*ifd))).collect();
            companion.set.add_image(&planes, im.shape[3], im.shape[4], &im.dtype, im.samples, &im.name)
        }).collect();
        let planes = Planes::new(companion.set.clone(), open);
        Self { format, companion, file, planes, set_images, warnings, member_of: None }
    }

    /// CO-2, `open(multifile=false)` on a member of a set (Python
    /// `companion._rust_member_file`, docs/COMPANION.md): TIFF `path` alone, as the block
    /// of its companion image its planes form (`key`: the member as the companion lists
    /// it), axes the metadata says nothing about left out of its own order; its
    /// metadata from `companion`, read from `where_`. `warnings`: those due before.
    pub fn member(path: &Path, companion: Companion, key: &Path, where_: &str, mut warnings: Vec<crate::Warning>)
                  -> Result<Self> {
        if let Some((declared, at, used)) = companion.core.fallback.as_ref()
            .filter(|_| !companion.core.fallback_told.swap(true, std::sync::atomic::Ordering::Relaxed)) {
            use micro_reader_formats::text::repr;
            warnings.push(crate::Warning::new(crate::Category::Companion, format!("{}: its XML declares {} but its bytes are not ({at}); read as {}",
                                  repr(where_), repr(declared), repr(used))));
        }
        let file = companion.member_file(path, key, where_)?;
        // the members open in Rust, at most 4 at once (`Members(limit=4)`)
        let mut out = Self::assemble("member", companion, file, warnings, 4);
        out.member_of = Some(where_.to_string());
        Ok(out)
    }

    /// `open(multifile=false)` on an OME-TIFF whose own OME-XML lists planes in other
    /// files (Python `companion.single_file_view`): only the planes it holds, as the
    /// block of its image they form, with the metadata of that XML. None when its XML
    /// lists no other file, or is not one the companion reader reads (it opens as it
    /// is); `pages`: (rows, columns, samples, dtype) per page of the file.
    pub fn single_file(path: &Path, pages: &[(u64, u64, u64, Option<&str>)]) -> Result<Option<Self>> {
        use micro_reader_formats::text::repr;
        let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        let Ok(core) = parsed(&abs, false) else { return Ok(None) };
        let companion = Companion::new(core, 4, false, HAS_LIBJPEG_TURBO);
        if companion.core.members.iter().all(|m| crate::folders::same_path(m, &abs)) {
            return Ok(None);
        }
        let at = repr(&path.display().to_string());
        let key = companion.key_of(path, None)
            .or_else(|| companion.core.uuid.clone().and_then(|u| companion.key_of(path, Some(&u))))
            .ok_or_else(|| Error::new(ErrorKind::Malformed, format!(
                "{at}: its OME-XML lists planes in other files but none in this one")))?;
        if let Some(misfit) = companion.misfit(&key, pages) {
            return Err(Error::new(ErrorKind::Malformed, format!("{at}: its own OME-XML {misfit}")));
        }
        let where_ = path.display().to_string();
        Self::member(path, companion, &key, &where_, Vec::new()).map(Some)
    }

    /// A `.companion.ome` file.
    pub fn open(path: &Path, plates: bool) -> Result<Self> {
        Self::open_as(path, plates, false, "companion")
    }

    /// A scanR plate whose `data` folder holds its OME companion (`metadata.ome.xml`):
    /// the companion's images placed on the plate the descriptor and the images' file
    /// names give (`_scanr_rust.open_file`); None for an older plate.
    pub fn scanr(path: &Path) -> Result<Option<Self>> {
        use micro_reader_formats::plates::scanr;
        let folder = std::path::absolute(path).ok().and_then(|a| a.parent().map(Path::to_path_buf)).unwrap_or_default();
        let plate = scanr::Listing::of(&folder).unwrap_or(scanr::Listing(Vec::new()));
        let Some(data) = plate.find("data", true) else { return Ok(None) };
        let listing = scanr::Listing::of(&data).map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", data.display())))?;
        let Some(companion) = listing.find(scanr::COMPANION, false) else { return Ok(None) };
        Self::build(path, &companion, true, false, "scanr", |c| {
            let p = scanr::plan(path, &c.core)?;
            Ok(Some(vec![Plate { name: p.name, rows: p.rows, columns: p.columns, wells: p.wells,
                                 acquisitions: Vec::new(), places: p.places }]))
        }).map(Some)
    }

    /// An OME-TIFF read as the plate its OME-XML describes, or None when it does not
    /// place any image in a plate, its XML is not one the companion reader reads, or
    /// its OME-XML does not list it (`tiff._ome_plate`).
    pub fn ome_plate(path: &Path) -> Result<Option<Self>> {
        let source = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        let Ok(core) = parsed(&source, true) else { return Ok(None) };
        if !core.plates.as_ref().is_ok_and(|p| p.iter().any(|x| !x.places.is_empty())) {
            return Ok(None);
        }
        match Self::open_as(path, true, true, "tiff") {
            Ok(f) => Ok(Some(f)),
            Err(e) if e.kind == ErrorKind::NotInItsSet => Ok(None),
            Err(e) => Err(e),
        }
    }
}

/// The plate of an OME-TIFF whose every plane is its own (`own_plate`), for the TIFF
/// reader's images of the file.
pub struct OwnPlate {
    /// (series, its plate index) of each image in a plate, in the companion's order
    pub index: Vec<(usize, Vec<(&'static str, i64)>)>,
    /// (series, (t, c, z, y, x)) of every series with planes
    pub shapes: Vec<(usize, [u64; 5])>,
    pub plates: Vec<crate::Plate>,
    pub warnings: Vec<crate::Warning>,
}

/// `plates` on an OME-TIFF whose own OME-XML has a `Plate` and lists only planes of the
/// file itself (Harmony's stitched images, tifffile's one-file plates): the plate, for the
/// TIFF reader's own images of the file, which keep the resolution levels it stores
/// (issue #40: read as a companion, the plate had one level, and Harmony stores three).
/// None when a plane is in another file (CQ1's master: read as a companion), no image is
/// in a plate, or the XML is not one the companion reader reads (Python
/// `companion.own_plate`).
pub fn own_plate(path: &Path) -> Result<Option<OwnPlate>> {
    let source = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let Ok(core) = parsed(&source, true) else { return Ok(None) };
    if !core.plates.as_ref().is_ok_and(|p| p.iter().any(|x| !x.places.is_empty()))
        || !core.members.iter().all(|m| crate::folders::same_path(m, &source)) {
        return Ok(None);
    }
    let text = path.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
        format!("{}: the companion reader needs a path in Unicode", path.display())))?;
    let companion = Companion::new(core, 4, false, HAS_LIBJPEG_TURBO);
    let file = companion.file(text, true, None)?;
    Ok(Some(OwnPlate {
        index: file.images.iter().filter(|im| im.index.iter().any(|(k, _)| *k == "well"))
            .map(|im| (im.series, im.index.clone())).collect(),
        shapes: file.images.iter().map(|im| (im.series, im.shape)).collect(),
        plates: plates_of(&file.plates),
        warnings: file.warnings.iter().map(|(k, t)| crate::Warning::of_kind(k, t.clone())).collect(),
    }))
}

/// The companion's plates as the API's.
fn plates_of(plates: &[CPlate]) -> Vec<crate::Plate> {
    plates.iter().map(|p| crate::Plate {
        name: p.name.clone(),
        row_names: p.row_names.clone(),
        column_names: p.column_names.clone(),
        wells: p.wells.iter().map(|(r, c, name)| crate::Well { row: *r as usize, column: *c as usize, name: name.clone() })
            .collect(),
        acquisitions: p.acquisitions.iter().map(|(k, name)| crate::Acquisition { id: *k as i64, name: name.clone() })
            .collect(),
    }).collect()
}

impl FormatFile for CompanionFile {
    fn named(&self, names: &[(usize, String)]) {
        for (k, name) in names {
            if let Some(&s) = self.set_images.get(*k) {
                self.companion.set.rename(s, name);
            }
        }
    }

    /// `_RustCompanionImage.read_unit`: (1, 1, 1) + the member's (y, x) unit.
    fn read_unit(&self, image: usize, _level: usize) -> Option<Vec<usize>> {
        let (y, x) = self.file.images.get(image)?.unit?;
        Some(crate::plane_unit(&self.image_info(image)?, (y as usize, x as usize)))
    }

    /// `_MemberFile.companion`: a member opened alone names the file its metadata
    /// came from.
    fn file_facts(&self) -> crate::FileFacts {
        crate::FileFacts { companion: self.member_of.clone(), ..Default::default() }
    }

    fn check_members(&self, threads: usize) -> Result<(usize, Vec<String>)> {
        self.planes.check_members(&self.set_images, threads)
    }

    /// The member files the images' planes are in (`_fileset` images' `_member_paths`).
    fn member_files(&self) -> Vec<std::path::PathBuf> {
        self.file.images.iter().flat_map(|im| im.planes.iter().map(|(_, p, _)| p.clone())).collect()
    }

    fn format(&self) -> &str {
        match self.format {
            "companion" => "ome-companion",
            "tiff" | "member" => "ome-tiff",
            other => other,
        }
    }

    fn images(&self) -> Vec<ImageInfo> {
        (0..self.file.images.len()).filter_map(|k| self.image_info(k)).collect()
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        self.warnings.clone()
    }

    fn metadata(&self, image: usize) -> Result<Metadata> {
        let im = &self.file.images[image];
        let planes: Vec<_> = im.planes.iter().map(|(_, p, ifd)| (p.clone(), *ifd)).collect();
        // a member's block holds its own channels only (Python `_MemberImage`:
        // n_channels=shape[1]); without it a block beginning at channel c listed every
        // channel from c on
        let n_channels = self.member_of.is_some().then_some(im.shape[1] as usize);
        let (m, said) = self.companion.metadata(im.series, im.start, n_channels, Some(&planes))?;
        // the stage, the one system declared
        let coordinate_system = m.system.map(|_| 0);
        Ok(Metadata { pixel_sizes: m.pixel_sizes, channels: m.channels, position: m.position,
                      index_values: m.index_values, coordinate_system, stage_position: m.stage_position,
                      // the planes' time stamps against the declared step, a companion's
                      // metadata taken from elsewhere: as Python warns them on reading it
                      warnings: said.into_iter().map(|(k, text)| crate::Warning::of_kind(k, text)).collect(),
                      ..Default::default() })
    }

    /// Each timepoint's position, from its first OME Plane (issue #40, point 6); the
    /// companion's own, without the members' (they fill sizes, never positions).
    fn plane_positions(&self, image: usize) -> Result<Option<crate::PlanePositions>> {
        let im = &self.file.images[image];
        let n_channels = self.member_of.is_some().then_some(im.shape[1] as usize);
        let (m, _) = self.companion.metadata(im.series, im.start, n_channels, None)?;
        let mut timepoints = m.timepoints;
        timepoints.resize(im.shape[0] as usize, Vec::new());
        let Some(mut p) = crate::PlanePositions::per_timepoint(&m.position, &timepoints) else { return Ok(None) };
        p.coordinate_system = m.system.map(|_| 0);
        Ok(Some(p))
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, _level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        let im = &self.file.images[image];
        let dtype = crate::dtype_of(&im.dtype).unwrap_or(DType::U8);
        fold_read(region, im.samples, dtype.itemsize(), out, |stored, strides, buf| {
            self.planes.read(cx, self.set_images[image], dtype, im.samples, stored, &strides, buf)
        })
    }

    /// `companion._declare_coordinate_systems`: the stage, always (every Plane's
    /// position, plan 4.6).
    fn coordinate_systems(&self) -> Vec<crate::CoordinateSystem> {
        vec![crate::CoordinateSystem::new("stage")]
    }

    /// The companion's plates (`companion._rust_plates`).
    fn plates(&self) -> Vec<crate::Plate> {
        plates_of(&self.file.plates)
    }

    fn close(&self, engine: &Engine) {
        self.planes.close(engine);
    }
}
