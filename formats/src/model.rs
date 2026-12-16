//! micro-reader's image model, shared by every format (Workplan WP20, task MR19).
//!
//! A format module builds a [`FileModel`]: the files it reads, its images with
//! their resolution levels, and the tree they form (decision MR-1 = d: the
//! model is the tree; Python's `File.images`, `File.plates` and
//! `File.collection` are views of it).  Each level says where its pixels are:
//! tiles on a grid, each one stored segment of one file ([`TileGrid`]), from
//! which [`plan`] builds the read engine's plan for any region without Python.
//!
//! This is the first cut, made with DICOM (DCM4), the first format in Rust.
//! The types grow as the other formats move here (plates, ragged parts, mosaic
//! tiles, other storage layouts).

use std::path::PathBuf;

/// The type of a pixel sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    U8,
    U16,
    I16,
    U32,
    I32,
    F32,
    F64,
    I8,
    U64,
    I64,
    F16,
    /// one byte per value, 0 or 1 (numpy's bool: 1-bit pictures, EER frames kept as bool)
    Bool,
    /// two float32, real then imaginary (MRC mode 4)
    C64,
    /// two float64
    C128,
}

impl DType {
    pub fn itemsize(self) -> usize {
        match self {
            DType::U8 | DType::I8 | DType::Bool => 1,
            DType::U16 | DType::I16 | DType::F16 => 2,
            DType::U32 | DType::I32 | DType::F32 => 4,
            DType::F64 | DType::U64 | DType::I64 | DType::C64 => 8,
            DType::C128 => 16,
        }
    }

    /// numpy's name for it.
    pub fn name(self) -> &'static str {
        match self {
            DType::U8 => "uint8",
            DType::U16 => "uint16",
            DType::I16 => "int16",
            DType::U32 => "uint32",
            DType::I32 => "int32",
            DType::F32 => "float32",
            DType::F64 => "float64",
            DType::I8 => "int8",
            DType::U64 => "uint64",
            DType::I64 => "int64",
            DType::F16 => "float16",
            DType::Bool => "bool",
            DType::C64 => "complex64",
            DType::C128 => "complex128",
        }
    }
}

/// A value of metadata the model passes on as read.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Text(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    List(Vec<Value>),
}

/// A physical value in one of OME-Zarr's unit names ("millimeter", "nanometer").
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quantity {
    pub value: f64,
    pub unit: &'static str,
}

#[derive(Debug, Clone, Default)]
pub struct Channel {
    pub name: Option<String>,
    /// "#RRGGBB"
    pub color: Option<String>,
    pub emission: Option<Quantity>,
    pub excitation: Option<Quantity>,
    pub extra: Vec<(String, Value)>,
}

/// What a warning is about: micro-reader's Python warning classes (`_errors.py`), all
/// `UserWarning`s.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Category {
    /// none of the others (Python `UserWarning`)
    #[default]
    User,
    /// images or planes the file names are missing (`MissingImagesWarning`)
    MissingImages,
    /// a file of a multi-file image is missing, unused or disagrees (`CompositeWarning`)
    Composite,
    /// an OME companion set's metadata is followed with a correction (`CompanionWarning`)
    Companion,
    /// the grid axes are not perpendicular (`SkewedGridWarning`)
    SkewedGrid,
    /// the pixels are stored as other values than they mean (`StoredValuesWarning`)
    StoredValues,
    /// a plate's layout does not hold its wells (`PlateLayoutWarning`)
    PlateLayout,
    /// a CZI file's directory does not match its subblocks (`DamagedFileWarning`)
    DamagedFile,
}

impl Category {
    /// The Python warning class of this category.
    pub fn python_name(self) -> &'static str {
        match self {
            Category::User => "UserWarning",
            Category::MissingImages => "MissingImagesWarning",
            Category::Composite => "CompositeWarning",
            Category::Companion => "CompanionWarning",
            Category::SkewedGrid => "SkewedGridWarning",
            Category::StoredValues => "StoredValuesWarning",
            Category::PlateLayout => "PlateLayoutWarning",
            Category::DamagedFile => "DamagedFileWarning",
        }
    }

    /// The category of a kind word the format modules tag their warnings with
    /// ("missing", "composite", "layout", "companion", "stored", "skewed", "damaged";
    /// any other, such as "user", is [`Category::User`]).
    pub fn of_kind(kind: &str) -> Category {
        match kind {
            "missing" => Category::MissingImages,
            "composite" => Category::Composite,
            "layout" => Category::PlateLayout,
            "companion" => Category::Companion,
            "stored" => Category::StoredValues,
            "skewed" => Category::SkewedGrid,
            "damaged" => Category::DamagedFile,
            _ => Category::User,
        }
    }
}

/// A warning: what it is about and its text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Warning {
    pub category: Category,
    pub text: String,
}

impl Warning {
    pub fn new(category: Category, text: impl Into<String>) -> Self {
        Self { category, text: text.into() }
    }

    /// A warning a format module tagged with a kind word ([`Category::of_kind`]).
    pub fn of_kind(kind: &str, text: impl Into<String>) -> Self {
        Self::new(Category::of_kind(kind), text)
    }
}

impl std::fmt::Display for Warning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

/// One image's metadata (docs/METADATA.md): what the file does not say is absent.
#[derive(Debug, Clone, Default)]
pub struct Metadata {
    /// axis ('x', 'y', 'z', 't') -> size of a pixel
    pub pixel_sizes: Vec<(char, Quantity)>,
    pub channels: Vec<Channel>,
    /// where the first pixel lies in `coordinate_system`, for an image the system
    /// only scales and shifts (an image that is turned or mirrored has an edge instead)
    pub position: Vec<(char, Quantity)>,
    /// index into `FileModel::systems`, set exactly when `position` is
    pub coordinate_system: Option<usize>,
    /// coordinates the file records whose convention is not verified
    pub stage_position: Vec<(char, Quantity)>,
    /// the values of the image's indices the file records ("emission": a lambda
    /// scan band's wavelength)
    pub index_values: Vec<(&'static str, Quantity)>,
    pub extra: Vec<(String, Value)>,
    /// what reading this metadata warned about (Python warns when it reads an image's
    /// metadata: a softWoRx log's channel names, a member file's own metadata ...).
    /// Said once, as Python says it: the first read of an image's metadata carries
    /// them, a later read of the same metadata none.
    pub warnings: Vec<Warning>,
}

/// Where each plane's first pixel lies (issue #40, point 6): `Metadata::position` per
/// plane, for a file that records a position per plane, not only per image (a CZI
/// tile whose stage moves between timepoints). Read only when asked: it may cost a
/// read per plane.
///
/// One array over the image's plane axes (those before y and x), each of size 1 where
/// the positions do not change along it, then the coordinates: a tile scan's T x 1 x 1
/// x 3. The planes at index 0 hold `Metadata::position`; NaN where a plane records none.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanePositions {
    /// the plane axes, in the image's order ("tcz")
    pub axes: String,
    /// along each of `axes`: the image's size, or 1 where the positions do not change
    pub shape: Vec<usize>,
    /// the coordinates, as `Metadata::position` has them, with their units
    pub coordinates: Vec<(char, &'static str)>,
    /// C order over `shape`, then `coordinates`
    pub values: Vec<f64>,
    /// as `Metadata::coordinate_system`
    pub coordinate_system: Option<usize>,
}

impl PlanePositions {
    /// Positions per timepoint (over (t, c, z), c and z of size 1) from each timepoint's
    /// position (empty: none recorded), in the coordinates and units of the image's
    /// `position`. None when the image has no position, or when no timepoint lies
    /// elsewhere: `position` then holds for every plane. `coordinate_system` is left
    /// None, for the caller.
    pub fn per_timepoint(position: &[(char, Quantity)], timepoints: &[Vec<(char, Quantity)>]) -> Option<Self> {
        if position.is_empty() || timepoints.len() < 2 {
            return None;
        }
        let coordinates: Vec<(char, &'static str)> = position.iter().map(|(a, q)| (*a, q.unit)).collect();
        let mut values = vec![f64::NAN; timepoints.len() * coordinates.len()];
        for (t, found) in timepoints.iter().enumerate() {
            for (k, (a, unit)) in coordinates.iter().enumerate() {
                if let Some(v) = found.iter().find(|(b, _)| b == a).and_then(|(_, q)| crate::units::to(*q, unit)) {
                    values[t * coordinates.len() + k] = v.value;
                }
            }
        }
        let first: Vec<f64> = coordinates.iter().map(|(a, unit)| position.iter().find(|(b, _)| b == a)
            .and_then(|(_, q)| crate::units::to(*q, unit)).map_or(f64::NAN, |q| q.value)).collect();
        if values.chunks(coordinates.len()).all(|row| row.iter().zip(&first).all(|(v, f)| v == f || v.is_nan())) {
            return None;
        }
        Some(PlanePositions { axes: "tcz".to_string(), shape: vec![timepoints.len(), 1, 1], coordinates, values,
                              coordinate_system: None })
    }

    /// The positions of plane `at` (an index along each of `axes`; along an axis of
    /// size 1 any index is that one entry).
    pub fn at(&self, at: &[usize]) -> Vec<(char, Quantity)> {
        let mut k = 0;
        for (n, i) in self.shape.iter().zip(at) {
            k = k * n + if *n == 1 { 0 } else { (*i).min(n - 1) };
        }
        let m = self.coordinates.len();
        self.coordinates.iter().zip(&self.values[k * m..k * m + m])
            .map(|(&(a, unit), &value)| (a, Quantity { value, unit })).collect()
    }
}

/// An affine from the image's own coordinates (pixel index times pixel size along
/// x, y and z, in the pixel sizes' unit) into a shared coordinate system: rows x, y,
/// z of a 3 x 4 matrix, the shift last.
#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    /// index into `FileModel::systems`
    pub system: usize,
    pub matrix: [[f64; 4]; 3],
}

/// How a level's segments decode: the read engine's codec, by name.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CodecSpec {
    /// "raw", "jpeg", "jpeg2k", "jxl", "jpegxr", "zstd", "zstd-czi", "lzw", ...
    pub kind: &'static str,
    pub itemsize: usize,
    /// samples per pixel stored together
    pub samples: usize,
    /// JPEG: "auto", "ycbcr" or "rgb"
    pub colour: &'static str,
    pub big_endian: bool,
    /// the segment holds B, G, R(, A): placed as R, G, B(, A) (CZI)
    pub bgr: bool,
    /// raw reads: bytes worth skipping between rows rather than one more read (0: the engine's default)
    pub gap: usize,
}

impl CodecSpec {
    pub fn new(kind: &'static str, itemsize: usize, samples: usize) -> Self {
        Self { kind, itemsize, samples, colour: "auto", big_endian: false, bgr: false, gap: 0 }
    }
}

/// One stored segment: `length` bytes at `offset` of `FileModel::files[file]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    pub file: u32,
    pub offset: u64,
    pub length: u64,
    /// index into `Level::codecs`
    pub codec: u16,
}

/// Tiles of `tile_rows` x `tile_cols` pixels on a fixed grid, one segment per
/// channel, plane, tile row and tile column (`None`: not stored, reads as 0).
/// A segment holds a whole tile, also at the right and bottom edges.
#[derive(Debug, Clone)]
pub struct TileGrid {
    pub tile_rows: usize,
    pub tile_cols: usize,
    pub channels: usize,
    pub planes: usize,
    pub down: usize,
    pub across: usize,
    pub segments: Vec<Option<Segment>>,
}

impl TileGrid {
    pub fn new(tile_rows: usize, tile_cols: usize, channels: usize, planes: usize,
               rows: usize, cols: usize) -> Self {
        let down = rows.div_ceil(tile_rows.max(1));
        let across = cols.div_ceil(tile_cols.max(1));
        Self { tile_rows, tile_cols, channels, planes, down, across,
               segments: vec![None; channels * planes * down * across] }
    }

    pub fn slot(&self, c: usize, z: usize, r: usize, col: usize) -> usize {
        ((c * self.planes + z) * self.down + r) * self.across + col
    }

    pub fn get(&self, c: usize, z: usize, r: usize, col: usize) -> Option<Segment> {
        self.segments[self.slot(c, z, r, col)]
    }

    pub fn stored(&self) -> usize {
        self.segments.iter().filter(|s| s.is_some()).count()
    }
}

/// One tile of a placed layout: where it lies in the level, its stored shape, and
/// which segment holds it (the format module resolves it when a read needs it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlacedTile {
    /// y0, y1, x0, x1 in the level's pixels
    pub rect: [i64; 4],
    /// the stored segment's rows and columns (a pyramid level's tile stores fewer
    /// than its full-resolution source covers)
    pub rows: usize,
    pub cols: usize,
    /// the format module's number for the segment (CZI: the subblock's directory order)
    pub source: u32,
}

/// The tiles of one plane in drawing order (later tiles cover earlier ones), with a
/// grid index so a region finds its tiles without scanning them all (slide scans
/// have tens of thousands).
#[derive(Debug, Clone, Default)]
pub struct PlanePlacement {
    pub tiles: Vec<PlacedTile>,
    /// the grid's cell: the largest tile's rows and columns
    pub cell: (i64, i64),
    pub grid: std::collections::HashMap<(i64, i64), Vec<u32>>,
}

impl PlanePlacement {
    pub fn new(tiles: Vec<PlacedTile>) -> Self {
        let cell = (tiles.iter().map(|t| t.rect[1] - t.rect[0]).max().unwrap_or(1).max(1),
                    tiles.iter().map(|t| t.rect[3] - t.rect[2]).max().unwrap_or(1).max(1));
        let mut grid: std::collections::HashMap<(i64, i64), Vec<u32>> = std::collections::HashMap::new();
        for (i, t) in tiles.iter().enumerate() {
            let [y0, y1, x0, x1] = t.rect;
            if y0 >= y1 || x0 >= x1 {
                continue;
            }
            for cy in y0.div_euclid(cell.0)..=(y1 - 1).div_euclid(cell.0) {
                for cx in x0.div_euclid(cell.1)..=(x1 - 1).div_euclid(cell.1) {
                    grid.entry((cy, cx)).or_default().push(i as u32);
                }
            }
        }
        Self { tiles, cell, grid }
    }

    /// The tiles after `after` (drawing order) that overlap `rect`, in order.
    pub fn query(&self, rect: [i64; 4], after: i64) -> Vec<usize> {
        let [y0, y1, x0, x1] = rect;
        if y0 >= y1 || x0 >= x1 {
            return Vec::new();
        }
        let mut found: Vec<usize> = Vec::new();
        for cy in y0.div_euclid(self.cell.0)..=(y1 - 1).div_euclid(self.cell.0) {
            for cx in x0.div_euclid(self.cell.1)..=(x1 - 1).div_euclid(self.cell.1) {
                if let Some(list) = self.grid.get(&(cy, cx)) {
                    found.extend(list.iter().map(|&i| i as usize).filter(|&i| i as i64 > after));
                }
            }
        }
        found.sort_unstable();
        found.dedup();
        found.retain(|&i| overlaps(rect, self.tiles[i].rect));
        found
    }

    /// The parts of tile `i` inside `region` that no later tile covers.
    pub fn visible(&self, i: usize, region: [i64; 4]) -> Vec<[i64; 4]> {
        let t = self.tiles[i].rect;
        let clip = [t[0].max(region[0]), t[1].min(region[1]), t[2].max(region[2]), t[3].min(region[3])];
        if clip[0] >= clip[1] || clip[2] >= clip[3] {
            return Vec::new();
        }
        let mut pieces = vec![clip];
        for j in self.query(clip, i as i64) {
            pieces = pieces.iter().flat_map(|p| subtract(*p, self.tiles[j].rect)).collect();
            if pieces.is_empty() {
                break;
            }
        }
        pieces
    }
}

fn overlaps(a: [i64; 4], b: [i64; 4]) -> bool {
    a[0].max(b[0]) < a[1].min(b[1]) && a[2].max(b[2]) < a[3].min(b[3])
}

/// Rectangle `a` minus rectangle `b` (y0, y1, x0, x1): up to four disjoint pieces,
/// above, below, left, right (the order the Python reader uses).
pub fn subtract(a: [i64; 4], b: [i64; 4]) -> Vec<[i64; 4]> {
    let [ay0, ay1, ax0, ax1] = a;
    let (iy0, iy1, ix0, ix1) = (ay0.max(b[0]), ay1.min(b[1]), ax0.max(b[2]), ax1.min(b[3]));
    if iy0 >= iy1 || ix0 >= ix1 {
        return vec![a];
    }
    let mut out = Vec::new();
    if ay0 < iy0 {
        out.push([ay0, iy0, ax0, ax1]);
    }
    if iy1 < ay1 {
        out.push([iy1, ay1, ax0, ax1]);
    }
    if ax0 < ix0 {
        out.push([iy0, iy1, ax0, ix0]);
    }
    if ix1 < ax1 {
        out.push([iy0, iy1, ix1, ax1]);
    }
    out
}

/// Tiles placed at their own positions, possibly overlapping (CZI mosaics), per
/// plane: the plane is the index tuple over the image's axes before y and x.
#[derive(Debug, Clone, Default)]
pub struct Placed {
    pub planes: std::collections::BTreeMap<Vec<usize>, PlanePlacement>,
}

/// Where a level's pixels are.
#[derive(Debug, Clone)]
pub enum Storage {
    /// tiles on a fixed grid (DICOM)
    Grid(TileGrid),
    /// tiles at their own positions, later ones on top (CZI)
    Placed(Placed),
}

/// One resolution level: its shape over `Image::axes` and where its pixels are.
#[derive(Debug, Clone)]
pub struct Level {
    pub shape: Vec<usize>,
    pub storage: Storage,
    pub codecs: Vec<CodecSpec>,
    pub extra: Vec<(String, Value)>,
}

impl Level {
    pub fn grid(&self) -> Option<&TileGrid> {
        match &self.storage {
            Storage::Grid(g) => Some(g),
            Storage::Placed(_) => None,
        }
    }

    /// (rows, columns) of the largest stored tile.
    pub fn tile(&self) -> (usize, usize) {
        match &self.storage {
            Storage::Grid(g) => (g.tile_rows, g.tile_cols),
            Storage::Placed(p) => p.planes.values()
                .fold((1, 1), |a, pl| (a.0.max(pl.cell.0 as usize), a.1.max(pl.cell.1 as usize))),
        }
    }
}

/// How an image gets its name (rule MR-2, applied by `_naming.py` for now).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Naming {
    /// a slide's main scan: the main file's stem
    MainScan,
    /// the format's own name, or the role of an associated image
    Own(String),
}

#[derive(Debug, Clone)]
pub struct Image {
    pub naming: Naming,
    /// for an associated image: "label", "overview", "macro", "thumbnail", "map"
    pub role: Option<&'static str>,
    /// the image's index values in index order ("series", ...)
    pub index: Vec<(&'static str, i64)>,
    /// "czyx", or "czyxs" with samples (RGB)
    pub axes: &'static str,
    pub dtype: DType,
    /// full resolution first
    pub levels: Vec<Level>,
    pub metadata: Metadata,
    pub edges: Vec<Edge>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeKind {
    /// the file
    Root,
    /// a series value: one image (containment)
    Series,
    /// an image's resolution levels (representation)
    Multiscale,
}

/// A node of the file's tree: what contains what (decision MR-1 = d).
#[derive(Debug, Clone)]
pub struct Node {
    pub kind: NodeKind,
    pub name: Option<String>,
    /// for a multiscale: index into `FileModel::images`
    pub image: Option<usize>,
    pub children: Vec<Node>,
}

#[derive(Debug, Clone)]
pub struct FileModel {
    /// the file (or folder) the model describes: `File.path`
    pub path: PathBuf,
    /// the format variant ("dicom-wsi")
    pub format: &'static str,
    /// every file the images read from
    pub files: Vec<PathBuf>,
    pub images: Vec<Image>,
    pub tree: Node,
    /// the shared coordinate systems, by a name the binding turns into an id
    /// ("slide" when there is one, "slide-1", "slide-2" ... otherwise)
    pub systems: Vec<String>,
    /// what the user should hear of (files left out, contradictions)
    pub warnings: Vec<String>,
    /// what opening passed over on purpose (other objects beside the images): debug
    pub notes: Vec<String>,
}

impl FileModel {
    /// The tree of the images as they are: a series node holding a multiscale per image.
    pub fn series_tree(images: &[Image]) -> Node {
        Node {
            kind: NodeKind::Root, name: None, image: None,
            children: (0..images.len()).map(|k| Node {
                kind: NodeKind::Series, name: None, image: None,
                children: vec![Node { kind: NodeKind::Multiscale, name: None, image: Some(k),
                                      children: Vec::new() }],
            }).collect(),
        }
    }
}

// -- read plans -------------------------------------------------------------------

/// What a placed tile's segment is, when a read needs it (`plan_placed`).
#[derive(Debug, Clone, Copy)]
pub struct Resolved {
    /// index into `FileModel::files`
    pub file: u32,
    pub offset: u64,
    /// compressed bytes (0 for uncompressed rows)
    pub length: u64,
    /// index into the level's codecs; None: the engine cannot read it (the caller does)
    pub codec: Option<u16>,
    /// uncompressed: rows are read straight from the file
    pub raw: bool,
}

/// A piece the engine cannot read, for the caller: plane, tile (drawing order) and the
/// piece (y0, y1, x0, x1 in the level's pixels).
pub type Leftover = (Vec<usize>, usize, [i64; 4]);

/// The engine's plan for a region of a placed level: per plane in `planes` (start,
/// stop per plane axis), the part of each tile inside rows `y` and columns `x` that
/// no later tile covers. Rows are as `plan` makes them; `strides` are the output's
/// byte strides along the plane axes, then y, x and samples. Uncompressed pieces
/// are cut in row bands of about `band_bytes`, so a large plane reads on several
/// threads. `resolve` gives a tile's segment (read from the file on first use).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn plan_placed(level: &Level, planes: &[(usize, usize)], y: (usize, usize), x: (usize, usize),
                   samples: usize, itemsize: usize, strides: &[i64], band_bytes: usize,
                   resolve: &mut dyn FnMut(&PlacedTile) -> crate::error::Result<Resolved>)
    -> crate::error::Result<(Vec<[i64; PLAN_COLUMNS]>, Vec<Leftover>)> {
    let Storage::Placed(placed) = &level.storage else { return Ok((Vec::new(), Vec::new())) };
    let n = planes.len();
    let (sy, sx, ss) = (strides[n], strides[n + 1], strides[n + 2]);
    let region = [y.0 as i64, y.1 as i64, x.0 as i64, x.1 as i64];
    let mut rows = Vec::new();
    let mut left = Vec::new();
    if region[0] >= region[1] || region[2] >= region[3] {
        return Ok((rows, left));
    }
    let mut key = vec![0usize; n];
    let total: usize = planes.iter().map(|(a, b)| b.saturating_sub(*a)).product();
    for k in 0..total {
        // the k-th plane of the region, last axis fastest
        let mut rest = k;
        for d in (0..n).rev() {
            let len = planes[d].1 - planes[d].0;
            key[d] = planes[d].0 + rest % len;
            rest /= len;
        }
        let Some(plane) = placed.planes.get(&key) else { continue };
        let base: i64 = (0..n).map(|d| (key[d] - planes[d].0) as i64 * strides[d]).sum();
        for i in plane.query(region, -1) {
            let t = plane.tiles[i];
            let pieces = plane.visible(i, region);
            if pieces.is_empty() {
                continue;
            }
            let r = resolve(&t)?;
            let Some(codec) = r.codec else {
                left.extend(pieces.into_iter().map(|p| (key.clone(), i, p)));
                continue;
            };
            for [y0, y1, x0, x1] in pieces {
                let (ty0, tx0) = (t.rect[0], t.rect[2]);
                let bands: Vec<(i64, i64)> = if r.raw {
                    let per = (band_bytes / ((x1 - x0) as usize * samples * itemsize).max(1)).max(1);
                    (y0..y1).step_by(per).map(|a| (a, (a + per as i64).min(y1))).collect()
                } else {
                    vec![(y0, y1)]
                };
                for (a, b) in bands {
                    let dst = base + (a - region[0]) * sy + (x0 - region[2]) * sx;
                    rows.push([r.file as i64, r.offset as i64, if r.raw { 0 } else { r.length as i64 },
                               codec as i64, -1, t.rows as i64, t.cols as i64,
                               a - ty0, b - ty0, x0 - tx0, x1 - tx0, 0, samples as i64,
                               dst, sy, sx, ss]);
                }
            }
        }
    }
    Ok((rows, left))
}

/// The columns of a plan row, as the read engine numbers them (core's engine.rs).
pub const PLAN_COLUMNS: usize = 17;

/// A region of a level: (start, stop) along c, z, y, x and samples.
#[derive(Debug, Clone, Copy)]
pub struct Region {
    pub c: (usize, usize),
    pub z: (usize, usize),
    pub y: (usize, usize),
    pub x: (usize, usize),
    pub s: (usize, usize),
}

/// The engine's plan for `region` of `level`: one row per tile piece. In a row,
/// FILE is an index into `FileModel::files`, CODEC an index into `level.codecs`,
/// and DST a byte offset into the output, whose strides (bytes, along c, z, y, x and
/// samples) are `strides`; the caller maps them to engine file numbers, its codec
/// list and the output's address. Also returns whether any tile the region touches
/// is not stored (the caller fills the output with 0 first).
pub fn plan(level: &Level, region: Region, strides: [i64; 5]) -> (Vec<[i64; PLAN_COLUMNS]>, bool) {
    let Some(g) = level.grid() else { return (Vec::new(), false) };
    let (ny, nx) = (level.shape[2], level.shape[3]);
    let mut rows = Vec::new();
    let mut missing = false;
    let (y0, y1) = (region.y.0.min(ny), region.y.1.min(ny));
    let (x0, x1) = (region.x.0.min(nx), region.x.1.min(nx));
    if y0 >= y1 || x0 >= x1 || region.c.0 >= region.c.1 || region.z.0 >= region.z.1 {
        return (rows, false);
    }
    let (tr0, tr1) = (y0 / g.tile_rows, (y1 - 1) / g.tile_rows + 1);
    let (tc0, tc1) = (x0 / g.tile_cols, (x1 - 1) / g.tile_cols + 1);
    for c in region.c.0..region.c.1 {
        for z in region.z.0..region.z.1 {
            let base = (c - region.c.0) as i64 * strides[0] + (z - region.z.0) as i64 * strides[1];
            for tr in tr0..tr1 {
                let sy = tr * g.tile_rows;
                let (a, b) = (y0.max(sy), y1.min(sy + g.tile_rows));
                for tc in tc0..tc1 {
                    let sx = tc * g.tile_cols;
                    let (l, r) = (x0.max(sx), x1.min(sx + g.tile_cols));
                    let Some(seg) = g.get(c, z, tr, tc) else {
                        missing = true;
                        continue;
                    };
                    let codec = &level.codecs[seg.codec as usize];
                    let count = if codec.kind == "raw" { 0 } else { seg.length as i64 };
                    let dst = base + (a - y0) as i64 * strides[2] + (l - x0) as i64 * strides[3];
                    rows.push([seg.file as i64, seg.offset as i64, count, seg.codec as i64, -1,
                               g.tile_rows as i64, g.tile_cols as i64,
                               (a - sy) as i64, (b - sy) as i64, (l - sx) as i64, (r - sx) as i64,
                               region.s.0 as i64, region.s.1 as i64,
                               dst, strides[2], strides[3], strides[4]]);
                }
            }
        }
    }
    (rows, missing)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn level() -> Level {
        // 2 channels, 1 plane, 20 x 30 pixels in tiles of 8 x 8: 3 x 4 tiles
        let mut grid = TileGrid::new(8, 8, 2, 1, 20, 30);
        for k in 0..grid.segments.len() {
            if k != 5 {                                  // channel 0, tile row 1, column 1 not stored
                grid.segments[k] = Some(Segment { file: (k % 2) as u32, offset: 1000 + 64 * k as u64,
                                                  length: 64, codec: 0 });
            }
        }
        Level { shape: vec![2, 1, 20, 30], storage: Storage::Grid(grid),
                codecs: vec![CodecSpec::new("raw", 1, 1)], extra: Vec::new() }
    }

    #[test]
    fn a_region_plans_one_row_per_tile_piece() {
        let lv = level();
        // y 5..17, x 3..29 of channel 1: tile rows 0..2, columns 0..3
        let r = Region { c: (1, 2), z: (0, 1), y: (5, 17), x: (3, 29), s: (0, 1) };
        let strides = [12 * 26, 12 * 26, 26, 1, 1];
        let (rows, missing) = plan(&lv, r, strides);
        assert!(!missing);
        assert_eq!(rows.len(), 3 * 4);
        let first = rows[0];
        // segment of channel 1, tile (0, 0); rows 5..8 and columns 3..8 of it, at the output's start
        assert_eq!(first[1], 1000 + 64 * lv.grid().unwrap().slot(1, 0, 0, 0) as i64);
        assert_eq!(&first[5..13], &[8, 8, 5, 8, 3, 8, 0, 1]);
        assert_eq!(first[13], 0);
        // the last: tile (2, 3), rows 16..17 -> 0..1 of it, columns 24..29 -> 0..5
        let last = rows[rows.len() - 1];
        assert_eq!(&last[7..11], &[0, 1, 0, 5]);
        assert_eq!(last[13], (16 - 5) * 26 + (24 - 3));
    }

    #[test]
    fn a_tile_not_stored_is_reported() {
        let lv = level();
        let r = Region { c: (0, 1), z: (0, 1), y: (8, 16), x: (8, 16), s: (0, 1) };
        let (rows, missing) = plan(&lv, r, [64, 64, 8, 1, 1]);
        assert!(missing && rows.is_empty());
    }

    #[test]
    fn the_spatial_index_finds_only_the_tiles_a_region_touches() {
        // a 30 x 30 grid of 6 x 8 tiles (test_czi.py's large grid)
        let tiles = (0..30).flat_map(|j| (0..30).map(move |i| PlacedTile {
            rect: [j * 6, j * 6 + 6, i * 8, i * 8 + 8], rows: 6, cols: 8, source: (j * 30 + i) as u32 }))
            .collect();
        let p = PlanePlacement::new(tiles);
        assert_eq!(p.query([60, 66, 80, 88], -1).len(), 1);
        assert_eq!(p.query([59, 67, 79, 89], -1).len(), 9);
        // a later tile on top hides what it covers
        let p = PlanePlacement::new(vec![
            PlacedTile { rect: [0, 10, 0, 10], rows: 10, cols: 10, source: 0 },
            PlacedTile { rect: [5, 10, 0, 10], rows: 5, cols: 10, source: 1 }]);
        assert_eq!(p.visible(0, [0, 10, 0, 10]), vec![[0, 5, 0, 10]]);
        assert!(p.visible(0, [6, 9, 2, 3]).is_empty());
    }

    #[test]
    fn regions_outside_the_level_plan_nothing() {
        let lv = level();
        let r = Region { c: (0, 2), z: (0, 1), y: (20, 30), x: (0, 30), s: (0, 1) };
        assert!(plan(&lv, r, [1, 1, 1, 1, 1]).0.is_empty());
    }
}
