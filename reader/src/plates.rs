//! High-content screening plates through the Rust API: the plate models of
//! `micro_reader_formats::plates` (Workplan RP5, MR-17: the index, the plate layout,
//! the fields, their planes and metadata in Rust) and the plane set (`planes`), as
//! micro-reader's Python wrappers (`backends/_<format>_rust.py`) drive them.
//!
//! One image per field (index `plate`, `acquisition`, `well`, `field`, and `part` for a
//! part of a field whose channels have different z), its planes stacked to t, c, z from
//! the member files; a plane without a file reads as 0.

use micro_reader_formats::text::repr;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use micro_reader_codecs::decode::HAS_LIBJPEG_TURBO;
use micro_reader_formats::plates::Member;
use micro_reader_formats::tiff::fileset::PlaneSet;

use crate::engine::Engine;
use crate::planes::Planes;
use micro_reader_formats::units::quantity_of;

use crate::{fold_read, Channel, DType, Error, ErrorKind, FormatFile, ImageInfo, LevelInfo, Metadata, Quantity,
            ReadContext, Result};


/// A plane of the plane set: (t, c, z), its file, its page.
type SetPlane = ((i64, i64, i64), PathBuf, Option<usize>);

/// One field image as a plate model gives it.
pub(crate) struct Field {
    pub name: String,
    pub index: Vec<(&'static str, i64)>,
    /// t, c, z
    pub sizes: (usize, usize, usize),
    pub planes: Vec<((usize, usize, usize), Member)>,
    /// why it cannot be read, or None
    pub unreadable: Option<String>,
    pub metadata: Metadata,
    /// the member whose plane gives this field's pixel type and plane size, when the
    /// format asks each field's own (Flex, JDCE); else the plate's first
    pub first: Option<Member>,
    /// a ragged field's parts (its channels' z differ): each an image of its own
    /// (Python `image.parts`), index `part` added
    pub parts: Vec<Field>,
}

struct Image {
    name: String,
    index: Vec<(&'static str, i64)>,
    shape: [usize; 5],
    dtype: Option<DType>,
    dtype_name: String,
    tile: (usize, usize),
    /// the planes' read unit (y, x): the first member's (Python `plane_info`)
    unit: Option<(u64, u64)>,
    set_image: Option<usize>,
    unreadable: Option<String>,
    metadata: Metadata,
    /// a ragged whole's parts (Python `image.parts`)
    parts: Vec<Image>,
}

/// The coordinate systems a plate's positions are in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Systems {
    /// the format places nothing
    None,
    /// one stage, when any field is placed (an older scanR plate)
    Stage,
    /// x / y relative to each well's centre: one system per well (plan 4.9)
    Wells,
}

/// A plate as the plate formats lay it out (`_<format>_rust.build`): rows "A", "B", ...,
/// columns "1", "2", ..., wells named by both ("B2").
pub(crate) fn layout(name: &str, rows: u64, columns: u64, wells: &[(u64, u64)]) -> crate::Plate {
    use crate::spatial::row_label;
    crate::Plate {
        name: name.to_string(),
        row_names: (0..rows as usize).map(row_label).collect(),
        column_names: (1..=columns).map(|k| k.to_string()).collect(),
        wells: wells.iter().map(|&(r, c)| crate::Well {
            row: r as usize, column: c as usize, name: format!("{}{}", row_label(r as usize), c + 1),
        }).collect(),
        acquisitions: Vec::new(),
    }
}

pub struct PlateFile {
    format: &'static str,
    plates: Vec<crate::Plate>,
    systems: Systems,
    /// the bits kept of every pixel read (an older scanR plate's stored top bit cleared)
    mask: Option<u16>,
    images: Vec<Image>,
    planes: Planes,
    warnings: Vec<crate::Warning>,
    /// every member file a field's planes are in (`_fileset` images' `_member_paths`)
    members: Vec<PathBuf>,
    /// files of the plate that are not read (`_side_files`: CellVoyager corrections)
    sides: Vec<PathBuf>,
    /// per image, where each timepoint lies when that moves (`FormatFile::plane_positions`;
    /// empty: no image's does)
    positions: Vec<Option<crate::PlanePositions>>,
}

/// Axis-keyed quantities with string keys (the plate models') as the metadata's.
pub(crate) fn by_axis(items: &[(&str, Quantity)]) -> Vec<(char, Quantity)> {
    items.iter().filter_map(|(a, q)| a.chars().next().map(|c| (c, *q))).collect()
}

impl PlateFile {
    /// The plate of `fields`, read through a plane set (`pages`: members are multi-page
    /// TIFFs whose pages are the planes). `first`: the member whose plane gives the pixel
    /// type; `hint`: the plane's (rows, columns) when the index says.
    pub(crate) fn new(format: &'static str, pages: bool, first: &Member, hint: Option<(u64, u64)>,
                      fields: Vec<Field>, warnings: Vec<crate::Warning>) -> Result<Self> {
        let set = Arc::new(PlaneSet::new(pages, crate::settings::open_members(), HashMap::new(), HAS_LIBJPEG_TURBO));
        let ifd = |m: &Member| m.page.map(|p| p as usize);
        let plate = set.info(&first.path, ifd(first), 1, hint)?;
        let mut images = Vec::with_capacity(fields.len());
        let (mut members, mut seen) = (Vec::new(), std::collections::HashSet::new());
        // a field's image on the plane set (its parts too)
        fn made(set: &PlaneSet, plate: &(String, Option<(u64, u64)>, (u64, u64)), f: Field,
                members: &mut Vec<PathBuf>, seen: &mut std::collections::HashSet<PathBuf>) -> Result<Image> {
            let ifd = |m: &Member| m.page.map(|p| p as usize);
            for (_, m) in &f.planes {
                if seen.insert(m.path.clone()) {
                    members.push(m.path.clone());
                }
            }
            let (dtype_name, unit, (ny, nx)) = match &f.first {
                Some(m) => set.info(&m.path, ifd(m), 1, None)?,
                None => plate.clone(),
            };
            let dtype = crate::dtype_of(&dtype_name);
            let tile = unit.map_or((ny as usize, nx as usize), |(a, b)| (a as usize, b as usize));
            let (t, c, z) = f.sizes;
            let shape = [t, c, z, ny as usize, nx as usize];
            let set_image = (f.unreadable.is_none() && dtype.is_some()).then(|| {
                let planes: Vec<SetPlane> = f.planes.iter()
                    .map(|((t, c, z), m)| ((*t as i64, *c as i64, *z as i64), m.path.clone(), ifd(m))).collect();
                set.add_image(&planes, ny, nx, &dtype_name, 1, &f.name)
            });
            let parts = f.parts.into_iter().map(|p| made(set, plate, p, members, seen)).collect::<Result<Vec<_>>>()?;
            Ok(Image { name: f.name, index: f.index, shape, dtype, dtype_name: dtype_name.clone(), tile, unit,
                       set_image, unreadable: f.unreadable, metadata: f.metadata, parts })
        }
        for f in fields {
            images.push(made(&set, &plate, f, &mut members, &mut seen)?);
        }
        Ok(Self { format, plates: Vec::new(), systems: Systems::None, mask: None, images,
                  planes: Planes::new(set, crate::settings::open_members()), warnings, members, sides: Vec::new(),
                  positions: Vec::new() })
    }

    /// The same file with files of the plate that are not read (CellVoyager correction
    /// images): `FormatFile::side_files`.
    pub(crate) fn with_sides(mut self, sides: Vec<PathBuf>) -> Self {
        self.sides = sides;
        self
    }

    /// The same file with each image's positions per timepoint (None: its position holds
    /// for every plane).
    pub(crate) fn with_plane_positions(mut self, positions: Vec<Option<crate::PlanePositions>>) -> Self {
        self.positions = positions;
        self
    }

    /// The same file with its plates, its positions in `systems`.
    pub(crate) fn with_plates(mut self, plates: Vec<crate::Plate>, systems: Systems) -> Self {
        self.plates = plates;
        self.systems = systems;
        self
    }

    fn placed(&self) -> bool {
        self.images.iter().any(|im| !im.metadata.position.is_empty())
    }
}

impl FormatFile for PlateFile {
    fn open_members(&self) -> usize {
        self.planes.set.open_count()
    }
    fn named(&self, names: &[(usize, String)]) {
        for (k, name) in names {
            if let Some(s) = self.images.get(*k).and_then(|im| im.set_image) {
                self.planes.set.rename(s, name);
            }
        }
    }

    /// `_fileset.FileSetImage.read_unit`: (1, 1, 1) + the planes' (y, x) unit.
    fn read_unit(&self, image: usize, _level: usize) -> Option<Vec<usize>> {
        let im = self.images.get(image)?;
        let (y, x) = im.unit?;
        // this image's information alone: building every image's per call made opening
        // a plate of thousands of fields quadratic
        Some(crate::plane_unit(&info_of(im), (y as usize, x as usize)))
    }

    fn member_files(&self) -> Vec<PathBuf> {
        self.members.clone()
    }

    fn side_files(&self) -> Vec<PathBuf> {
        self.sides.clone()
    }

    fn format(&self) -> &str {
        self.format
    }

    fn images(&self) -> Vec<ImageInfo> {
        self.images.iter().map(info_of).collect()
    }

    fn check_members(&self, threads: usize) -> Result<(usize, Vec<String>)> {
        let sets: Vec<usize> = self.images.iter().flat_map(|im| std::iter::once(im).chain(&im.parts))
            .filter_map(|im| im.set_image).collect();
        self.planes.check_members(&sets, threads)
    }

    fn parts(&self, image: usize) -> Vec<ImageInfo> {
        self.images[image].parts.iter().map(info_of).collect()
    }

    fn part_metadata(&self, image: usize, part: usize) -> Result<Metadata> {
        Ok(self.metadata_of(&self.images[image].parts[part]))
    }

    fn read_part(&self, cx: &ReadContext<'_>, image: usize, part: usize, _level: usize, region: &[(usize, usize)],
                 out: &mut [u8]) -> Result<()> {
        self.read_image(cx, &self.images[image].parts[part], region, out)
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        self.warnings.clone()
    }

    fn metadata(&self, image: usize) -> Result<Metadata> {
        Ok(self.metadata_of(&self.images[image]))
    }

    /// Where each timepoint lies, for a plate whose fields move (Harmony's autofocus), in
    /// the image's coordinate system.
    fn plane_positions(&self, image: usize) -> Result<Option<crate::PlanePositions>> {
        let Some(Some(p)) = self.positions.get(image) else { return Ok(None) };
        let system = self.metadata_of(&self.images[image]).coordinate_system;
        Ok(system.map(|s| crate::PlanePositions { coordinate_system: Some(s), ..p.clone() }))
    }

    fn coordinate_systems(&self) -> Vec<crate::CoordinateSystem> {
        match self.systems {
            Systems::None => Vec::new(),
            Systems::Stage if self.placed() => vec![crate::CoordinateSystem::new("stage")],
            Systems::Stage => Vec::new(),
            Systems::Wells => crate::spatial::well_systems(&self.plates),
        }
    }

    fn plates(&self) -> Vec<crate::Plate> {
        self.plates.clone()
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, _level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        self.read_image(cx, &self.images[image], region, out)
    }

    fn close(&self, engine: &Engine) {
        self.planes.close(engine);
    }
}

/// An image (a field's whole or one of its parts) as listed.
fn info_of(im: &Image) -> ImageInfo {
    ImageInfo {
        name: im.name.clone(),
        index: im.index.clone(),
        axes: "tczyx".into(),
        native_axes: String::new(),
        samples: 1,
        dtype: im.dtype.unwrap_or(DType::U8),
        levels: vec![LevelInfo { shape: im.shape.to_vec(), tile: im.tile }],
        own_name: None,
        main_scan: false,
        role: None,
        label: None,
        attachment: false,
        unreadable: im.unreadable.clone().or_else(|| im.dtype.is_none().then(|| format!(
            "pixel type {}: not one of the Rust API's types yet", im.dtype_name))),
    }
}

impl PlateFile {
    /// An image's metadata, its position in the plate's systems.
    fn metadata_of(&self, im: &Image) -> Metadata {
        let mut md = im.metadata.clone();
        let value = |name: &str| im.index.iter().find(|(k, _)| *k == name).map(|(_, v)| *v as usize);
        md.coordinate_system = match self.systems {
            _ if md.position.is_empty() => None,
            Systems::None => None,
            Systems::Stage => Some(0),
            Systems::Wells => match (value("plate"), value("well")) {
                (Some(p), Some(w)) if self.plates.get(p).is_some_and(|x| w < x.wells.len()) =>
                    Some(crate::spatial::well_system_index(&self.plates, p, w)),
                _ => None,
            },
        };
        md
    }

    /// Reads an image (a field's whole or one of its parts).
    fn read_image(&self, cx: &ReadContext<'_>, im: &Image, region: &[(usize, usize)], out: &mut [u8]) -> Result<()> {
        let (Some(k), Some(dtype)) = (im.set_image, im.dtype) else {
            return Err(Error::new(ErrorKind::Unsupported, format!("{}: not readable", im.name)));
        };
        fold_read(region, 1, dtype.itemsize(), out, |stored, strides, buf| {
            self.planes.read(cx, k, dtype, 1, stored, &strides, buf)
        })?;
        if let (Some(mask), DType::U16) = (self.mask, dtype) {
            for v in out.as_chunks_mut::<2>().0 {
                let x = u16::from_ne_bytes(*v) & mask;
                v.copy_from_slice(&x.to_ne_bytes());
            }
        }
        Ok(())
    }
}

/// A format name the model makes ("harmony-v6") as a `&'static str`: each distinct
/// name is kept once for the process (there are a handful).
pub(crate) fn intern(name: &str) -> &'static str {
    static NAMES: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut names = NAMES.lock().unwrap();
    if let Some(n) = names.iter().find(|n| **n == name) {
        return n;
    }
    let n: &'static str = Box::leak(name.to_string().into_boxed_str());
    names.push(n);
    n
}

/// The plate index of a field.
fn plate_index(well: usize, field: i64) -> Vec<(&'static str, i64)> {
    vec![("plate", 0), ("acquisition", 0), ("well", well as i64), ("field", field)]
}

/// Harmony and Columbus (`_harmony_rust.build`).
pub(crate) fn harmony(path: &Path, columbus: bool) -> Result<PlateFile> {
    let m = micro_reader_formats::plates::harmony::open(path, columbus)?;
    let (t, c, z, _, _) = m.shape;
    let fields = m.fields.iter().map(|f| Field {
        parts: Vec::new(), name: f.name.clone(),
        index: plate_index(f.well, f.field),
        sizes: (t, c, z),
        planes: f.planes.clone(),
        unreadable: None,
        first: None,
        metadata: Metadata {
            pixel_sizes: by_axis(&f.meta.pixel_sizes),
            position: by_axis(&f.meta.position),
            channels: f.meta.channels.iter().map(|(name, em, ex)| Channel {
                name: name.clone(), emission: *em, excitation: *ex, ..Default::default()
            }).collect(),
            ..Default::default()
        },
    }).collect();
    let (ny, nx) = (m.shape.3 as u64, m.shape.4 as u64);
    // pages: the first page's size is checked against the index's (`page_info`)
    let f = PlateFile::new(intern(&m.format), m.pages, &m.first, (!m.pages).then_some((ny, nx)), fields,
                           m.warnings.iter().map(|(k, t)| crate::Warning::of_kind(k, t.clone())).collect())?
        .with_plates(vec![layout(&m.plate_name, m.rows, m.columns, &m.wells)], Systems::Wells)
        .with_plane_positions(m.fields.iter().map(|f| crate::PlanePositions::per_timepoint(
            &by_axis(&f.meta.position),
            &f.meta.timepoints.iter().map(|p| by_axis(p)).collect::<Vec<_>>())).collect());
    if let Some(im) = f.images.first().filter(|im| (im.shape[3], im.shape[4]) != (ny as usize, nx as usize)) {
        return Err(Error::new(ErrorKind::Malformed, format!(
            "{} page {}: {} x {}, the index {} says {ny} x {nx}", repr(&m.first.path.display().to_string()),
            m.first.page.unwrap_or(0), im.shape[3], im.shape[4], repr(&path.display().to_string()))));
    }
    Ok(f)
}

/// A field's whole image and, when its channels have different z, its parts: the whole
/// is listed; a whole off the parts' grid is not readable (`_fileset.PlaneImage`).
fn whole_of<C>(name: &str, mut index: Vec<(&'static str, i64)>, img: &micro_reader_formats::plates::FieldImage<C>,
               metadata: Metadata) -> Field {
    let (t, c, z) = img.shape;
    if let Some(p) = img.part {
        index.push(("part", p as i64));
    }
    Field {
        parts: Vec::new(), name: match img.part {
            Some(p) => format!("{name} part {p}"),
            None => name.to_string(),
        },
        index,
        sizes: (t, c, z),
        planes: img.planes.clone(),
        unreadable: (!img.readable).then(|| crate::RAGGED.to_string()),
        metadata,
        first: None,
    }
}

/// CellVoyager CV7000 / CV8000 (`_cv7000_rust.build`).
pub(crate) fn cv7000(path: &Path) -> Result<PlateFile> {
    let m = micro_reader_formats::plates::cv7000::open(path)?;
    let made = |name: &str, index: Vec<(&'static str, i64)>, w: &micro_reader_formats::plates::cv7000::Image| {
        whole_of(name, index, &w.image, Metadata {
            pixel_sizes: by_axis(&w.pixel_sizes),
            position: by_axis(&w.position),
            channels: w.channels.iter().map(|(name, color, ex, em)| Channel {
                name: name.clone(), color: color.clone(), excitation: *ex, emission: *em, ..Default::default()
            }).collect(),
            ..Default::default()
        })
    };
    let fields = m.fields.iter().map(|f| {
        let index = plate_index(f.well, f.field);
        let mut whole = made(&f.name, index.clone(), &f.whole);
        whole.parts = f.parts.iter().map(|p| made(&f.name, index.clone(), p)).collect();
        whole
    }).collect();
    let hint = m.shape_hint.map(|(a, b)| (a as u64, b as u64));
    // the instrument's correction files (`_Cv7000File._side_files`: SC_ shading, DC_ dark
    // current, OTF_ optical transfer): parts of the plate, images on their own when opened
    let folder = std::path::absolute(path).ok().and_then(|a| a.parent().map(Path::to_path_buf)).unwrap_or_default();
    // (the listing the check of the plate's planes made: `text::listing`)
    let sides = micro_reader_formats::text::listing(&folder).map(|d| d.iter().map(|(n, _)| n)
        .filter(|n| ["SC_", "DC_", "OTF_"].iter().any(|p| n.to_uppercase().starts_with(p)))
        .map(|n| folder.join(n)).collect()).unwrap_or_default();
    Ok(PlateFile::new("cv7000", false, &m.first, hint, fields, m.warnings.iter().map(|(k, t)| crate::Warning::of_kind(k, t.clone())).collect())?
        .with_plates(vec![layout(&m.name, m.rows, m.columns, &m.wells)], Systems::Wells).with_sides(sides))
}

/// InCell Analyzer (`_incell_rust.build`, `incell._InCellImage._read_metadata`).
pub(crate) fn incell(path: &Path) -> Result<PlateFile> {
    let m = micro_reader_formats::plates::incell::open(path)?;
    let made = |name: &str, index: Vec<(&'static str, i64)>, w: &micro_reader_formats::plates::FieldImage| {
        let mut sizes = by_axis(&m.pixel_sizes);
        if let Some(q) = w.dz.filter(|d| *d != 0.0).and_then(|d| quantity_of(d, Some("micrometer"), true, None)) {
            sizes.retain(|(a, _)| *a != 'z');
            sizes.push(('z', q));
        }
        let channels = w.channels.iter().map(|c| match m.channels.iter().find(|(k, _)| k == c) {
            Some((_, (name, ex, em))) => Channel { name: name.clone(), excitation: *ex, emission: *em, ..Default::default() },
            None => Channel::default(),
        }).collect();
        whole_of(name, index, w, Metadata { pixel_sizes: sizes, channels, ..Default::default() })
    };
    let fields = m.fields.iter().map(|f| {
        let index = plate_index(f.well, f.field);
        let mut whole = made(&f.name, index.clone(), &f.whole);
        whole.parts = f.parts.iter().map(|p| made(&f.name, index.clone(), p)).collect();
        whole
    }).collect();
    // the Python reader warns of missing images first, then of the layout
    let mut warnings: Vec<crate::Warning> = m.warnings.iter().filter(|(k, _)| *k == "missing").map(|(k, t)| crate::Warning::of_kind(k, t.clone())).collect();
    warnings.extend(m.warnings.iter().filter(|(k, _)| *k == "layout").map(|(k, t)| crate::Warning::of_kind(k, t.clone())));
    Ok(PlateFile::new("incell", false, &m.first, None, fields, warnings)?
        .with_plates(vec![layout(&m.name, m.rows, m.columns, &m.wells)], Systems::None))
}

/// MetaXpress (`_metaxpress_rust.build`, `metaxpress._MetaXpressImage._read_metadata`):
/// the pixel sizes (x and y) are the first member TIFF's.
pub(crate) fn metaxpress(path: &Path, engine: &Arc<Engine>) -> Result<PlateFile> {
    let m = micro_reader_formats::plates::metaxpress::open(path)?;
    let member = crate::tiff::TiffFile::open_member(&m.first.path, engine)?;
    let sizes: Vec<(char, Quantity)> = match member {
        crate::tiff::Opened::File(f) => f.metadata(0)?.pixel_sizes.into_iter().filter(|(a, _)| *a == 'x' || *a == 'y').collect(),
        _ => Vec::new(),
    };
    let names: Vec<Channel> = m.channel_names.iter().map(|n| Channel {
        name: n.as_ref().map(value_text), ..Default::default()
    }).collect();
    let (t, c, z) = m.shape;
    let fields = m.fields.iter().map(|f| Field {
        parts: Vec::new(), name: f.name.clone(),
        index: plate_index(f.well, f.field),
        sizes: (t, c, z),
        planes: f.planes.clone(),
        unreadable: None,
        metadata: Metadata { pixel_sizes: sizes.clone(), channels: names.clone(), ..Default::default() },
        first: None,
    }).collect();
    let mut warnings: Vec<crate::Warning> = m.warnings.iter().filter(|(k, _)| *k == "missing").map(|(k, t)| crate::Warning::of_kind(k, t.clone())).collect();
    warnings.extend(m.warnings.iter().filter(|(k, _)| *k == "layout").map(|(k, t)| crate::Warning::of_kind(k, t.clone())));
    Ok(PlateFile::new("metaxpress", false, &m.first, None, fields, warnings)?
        .with_plates(vec![layout(&m.name, m.rows, m.columns, &m.wells)], Systems::None))
}

/// A value of an HTD file as Python's `str()` gives it.
fn value_text(v: &micro_reader_formats::plates::metaxpress::Value) -> String {
    use micro_reader_formats::plates::metaxpress::Value as V;
    match v {
        V::Text(s) => s.clone(),
        V::Int(i) => i.to_string(),
        V::Bool(b) => if *b { "True" } else { "False" }.to_string(),
    }
}

/// Opera Flex (`_flex_rust.build`): each field's pixel type from its first page.
pub(crate) fn flex(path: &Path, multifile: bool) -> Result<PlateFile> {
    let m = micro_reader_formats::plates::flex::open(path, multifile)?;
    let first = m.fields.first().and_then(|f| f.planes.iter().find(|(k, _)| *k == (0, 0, 0)).map(|(_, p)| p.clone()))
        .ok_or_else(|| Error::new(ErrorKind::Malformed, format!("{}: no field with a first plane", path.display())))?;
    let fields = m.fields.iter().map(|f| Field {
        parts: Vec::new(), name: f.name.clone(),
        index: vec![("plate", f.plate as i64), ("acquisition", 0), ("well", f.well as i64), ("field", f.field)],
        sizes: f.shape,
        planes: f.planes.clone(),
        unreadable: None,
        metadata: Metadata {
            pixel_sizes: by_axis(&f.pixel_sizes),
            position: by_axis(&f.position),
            channels: f.names.iter().map(|n| Channel { name: Some(n.clone()), ..Default::default() }).collect(),
            ..Default::default()
        },
        first: f.planes.iter().find(|(k, _)| *k == (0, 0, 0)).map(|(_, p)| p.clone()),
    }).collect();
    let plates = m.plates.iter().map(|p| layout(&p.name, p.rows, p.columns, &p.wells)).collect();
    Ok(PlateFile::new("opera-flex", true, &first, None, fields, m.warnings.iter().map(|(k, t)| crate::Warning::of_kind(k, t.clone())).collect())?
        .with_plates(plates, Systems::Wells))
}

/// ImageXpress HCS.ai (`_jdce_rust.build`): each field's pixel type from its first plane.
pub(crate) fn jdce(path: &Path) -> Result<PlateFile> {
    let m = micro_reader_formats::plates::jdce::open(path)?;
    let channels: Vec<Channel> = m.channels.iter().map(|(name, em, ex)| Channel {
        name: name.clone(), emission: *em, excitation: *ex, ..Default::default()
    }).collect();
    let first = m.fields.first().and_then(|f| f.planes.first()).map(|(_, p)| p.clone())
        .ok_or_else(|| Error::new(ErrorKind::Malformed, format!("{}: no field with a plane", path.display())))?;
    let fields = m.fields.iter().map(|f| Field {
        parts: Vec::new(), name: f.name.clone(),
        index: plate_index(f.well, f.field),
        sizes: m.shape,
        planes: f.planes.clone(),
        unreadable: None,
        metadata: Metadata {
            pixel_sizes: by_axis(&f.meta.pixel_sizes),
            position: by_axis(&f.meta.position),
            channels: channels.clone(),
            ..Default::default()
        },
        first: f.planes.first().map(|(_, p)| p.clone()),
    }).collect();
    Ok(PlateFile::new("imagexpress-jdce", false, &first, None, fields, m.warnings.iter().map(|(k, t)| crate::Warning::of_kind(k, t.clone())).collect())?
        .with_plates(vec![layout(&m.name, m.rows, m.columns, &m.wells)], Systems::Wells))
}

/// Decoded Cellomics planes kept (`cellomics.DECODE_CACHE_BYTES`).
const CELLOMICS_CACHE_BYTES: usize = 64 << 20;

/// Cellomics `.C01` plates (`_cellomics_rust.build`): each channel of a field is a file
/// that decodes whole; decoded planes are kept, the least recently used dropped first.
pub struct CellomicsFile {
    m: micro_reader_formats::plates::cellomics::Cellomics,
    dtype: DType,
    cache: std::sync::Mutex<Vec<(PathBuf, Arc<Vec<u8>>)>>,
}

impl CellomicsFile {
    /// One field's information (read_unit asks per field: building every field's per
    /// call made opening a plate of thousands of fields quadratic).
    fn field_info(&self, f: &micro_reader_formats::plates::cellomics::Field) -> ImageInfo {
        let (ny, nx) = (self.m.shape_yx.0 as usize, self.m.shape_yx.1 as usize);
        ImageInfo {
            name: f.name.clone(),
            index: vec![("plate", f.plate as i64), ("acquisition", 0), ("well", f.well as i64), ("field", f.field as i64)],
            axes: "tczyx".into(),
            native_axes: String::new(),
            samples: 1,
            dtype: self.dtype,
            levels: vec![LevelInfo { shape: vec![1, f.files.len(), 1, ny, nx], tile: (ny, nx) }],
            own_name: None,
            main_scan: false,
            role: None,
            label: None,
            attachment: false,
            unreadable: None,
        }
    }

    pub fn open(path: &Path, multifile: bool) -> Result<Self> {
        let m = micro_reader_formats::plates::cellomics::open(path, multifile)?;
        let dtype = if m.sixteen { DType::U16 } else { DType::U8 };
        Ok(Self { m, dtype, cache: std::sync::Mutex::new(Vec::new()) })
    }

    fn plane(&self, path: &Path, field: &str) -> Result<Arc<Vec<u8>>> {
        let mut cache = self.cache.lock().unwrap();
        if let Some(at) = cache.iter().position(|(p, _)| p == path) {
            let hit = cache.remove(at);
            let plane = hit.1.clone();
            cache.push(hit);
            return Ok(plane);
        }
        drop(cache);
        let plane = Arc::new(micro_reader_formats::plates::cellomics::plane(path, self.m.shape_yx, self.m.sixteen, field)?);
        let mut cache = self.cache.lock().unwrap();
        cache.push((path.to_path_buf(), plane.clone()));
        while cache.len() > 1 && cache.iter().map(|(_, p)| p.len()).sum::<usize>() > CELLOMICS_CACHE_BYTES {
            cache.remove(0);
        }
        Ok(plane)
    }
}

impl FormatFile for CellomicsFile {
    /// `_CellomicsImage.read_unit`: one plane of one channel.
    fn read_unit(&self, image: usize, level: usize) -> Option<Vec<usize>> {
        crate::tiled_unit(&self.field_info(self.m.fields.get(image)?), level)
    }

    /// The fields' channel files there (`_CellomicsImage._member_paths`).
    fn member_files(&self) -> Vec<PathBuf> {
        self.m.fields.iter().flat_map(|f| f.files.iter().flatten().cloned()).collect()
    }

    fn format(&self) -> &str {
        "cellomics"
    }

    fn images(&self) -> Vec<ImageInfo> {
        self.m.fields.iter().map(|f| self.field_info(f)).collect()
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        // the Python reader warns of the layout first, then of missing images
        let mut w: Vec<crate::Warning> = self.m.warnings.iter().filter(|(k, _)| *k == "layout")
            .map(|(k, t)| crate::Warning::of_kind(k, t.clone())).collect();
        w.extend(self.m.warnings.iter().filter(|(k, _)| *k == "missing").map(|(k, t)| crate::Warning::of_kind(k, t.clone())));
        w
    }

    fn metadata(&self, image: usize) -> Result<Metadata> {
        Ok(Metadata {
            pixel_sizes: self.m.sizes.iter().filter_map(|(a, v)| {
                quantity_of(*v, Some("um"), true, None).and_then(|q| a.chars().next().map(|c| (c, q)))
            }).collect(),
            channels: vec![Channel::default(); self.m.fields[image].files.len()],
            ..Default::default()
        })
    }

    fn read(&self, _cx: &ReadContext<'_>, image: usize, _level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        let f = &self.m.fields[image];
        let item = self.dtype.itemsize();
        let nx = self.m.shape_yx.1 as usize;
        let (ys, xs) = (region[3], region[4]);
        let row = (xs.1 - xs.0) * item;
        let plane_bytes = (ys.1 - ys.0) * row;
        if region[0].0 > 0 || region[2].0 > 0 {
            return Ok(());
        }
        for (n, c) in (region[1].0..region[1].1).enumerate() {
            let Some(path) = &f.files[c] else { continue };
            let plane = self.plane(path, &f.name)?;
            for (k, y) in (ys.0..ys.1).enumerate() {
                let from = (y * nx + xs.0) * item;
                let at = n * plane_bytes + k * row;
                out[at..at + row].copy_from_slice(&plane[from..from + row]);
            }
        }
        Ok(())
    }

    /// The plates the `.C01` names lay out (`_cellomics_rust.build`); Cellomics places
    /// nothing, so no coordinate systems.
    fn plates(&self) -> Vec<crate::Plate> {
        self.m.plates.iter().map(|p| layout(&p.name, p.rows, p.columns, &p.wells)).collect()
    }

    fn close(&self, _engine: &Engine) {
        self.cache.lock().unwrap().clear();
    }
}

/// An older scanR plate (`_scanr_rust.RustOldScanrFile`): the plate from the descriptor,
/// the data file names and the acquisition log; 12-bit pixels stored with the top bit set
/// (seen on the first plane, `scanr._flagged`) read without it.
pub(crate) fn scanr_old(path: &Path, engine: &Arc<Engine>) -> Result<PlateFile> {
    use micro_reader_formats::plates::scanr;
    let folder = std::path::absolute(path).ok().and_then(|a| a.parent().map(Path::to_path_buf)).unwrap_or_default();
    let plate = scanr::Listing::of(&folder).unwrap_or(scanr::Listing(Vec::new()));
    let data = plate.find("data", true).ok_or_else(|| Error::new(ErrorKind::Malformed, format!(
        "{}: the scanR plate folder {} has no data folder (its images)", repr(&path.display().to_string()),
        repr(&folder.display().to_string()))))?;
    let listing = scanr::Listing::of(&data).map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", data.display())))?;
    let m = scanr::old(path, &listing, &plate)?;
    let sizes: Vec<(char, Quantity)> = m.pixel_size.and_then(|v| quantity_of(v, Some("micrometer"), true, None))
        .map(|q| vec![('x', q), ('y', q)]).unwrap_or_default();
    let channels: Vec<Channel> = m.channels.iter().map(|n| Channel { name: Some(n.clone()), ..Default::default() }).collect();
    let (t, c, z) = m.shape;
    let fields = m.fields.iter().map(|f| Field {
        parts: Vec::new(), name: f.name.clone(),
        index: plate_index(f.well, f.field),
        sizes: (t, c, z),
        planes: f.planes.clone(),
        unreadable: None,
        metadata: Metadata { pixel_sizes: sizes.clone(), channels: channels.clone(), position: by_axis(&f.position),
                             ..Default::default() },
        first: None,
    }).collect();
    let mut file = PlateFile::new("scanr", false, &m.first, None, fields,
                                  m.warnings.iter().map(|(k, t)| crate::Warning::of_kind(k, t.clone())).collect())?
        .with_plates(vec![layout(&m.name, m.rows, m.columns, &m.wells)], Systems::Stage);
    if file.images.first().is_some_and(|im| im.dtype == Some(DType::U16)) && flagged(&m.first.path, engine)? {
        file.mask = Some(0x7FFF);
        file.warnings.push(crate::Warning::new(crate::Category::StoredValues, format!(
            "{}: the plate's pixels are 12-bit values stored with the top bit set (0x8000 + value, e.g. {}); read without it, as the measured values",
            micro_reader_formats::text::repr(&path.display().to_string()),
            micro_reader_formats::text::repr(&m.first.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()))));
    }
    Ok(file)
}

/// `scanr._flagged`: every pixel of the 16-bit plane at `path` has the top bit and none of
/// bits 12-14.
fn flagged(path: &Path, engine: &Arc<Engine>) -> Result<bool> {
    let opened = crate::tiff::TiffFile::open_member(path, engine)?;
    let crate::tiff::Opened::File(f) = opened else { return Ok(false) };
    let images = f.images();
    let Some(im) = images.first() else { return Ok(false) };
    if im.dtype != DType::U16 {
        return Ok(false);
    }
    let region: Vec<(usize, usize)> = im.levels[0].shape.iter().map(|&n| (0, n)).collect();
    let mut out = vec![0u8; im.region_bytes(&region)];
    let cx = ReadContext::new(engine, 1);
    f.read(&cx, 0, 0, &region, &mut out)?;
    f.close(engine);
    Ok(!out.is_empty() && out.as_chunks::<2>().0.iter().all(|v| u16::from_ne_bytes(*v) & 0xF000 == 0x8000))
}
