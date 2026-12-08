//! The spatial model every micro-reader crate shares (plan "NGFF 0.6 and RFC 8: one
//! spatial model", section 3): a file's shared coordinate systems, the edges between
//! an image and them, the ids micro-reader makes, and a plate's layout.
//!
//! A file declares its coordinate systems when it opens, from what opening read,
//! never from an image's metadata. An image's `Metadata::position` is in the system
//! `Metadata::coordinate_system` names (an index into the file's systems), set
//! exactly when the position is not empty (I3), and only ever a nominal system (I2).
//! Edges other than positions (BigDataViewer's affine views and registrations, a
//! turned DICOM slide) are [`Transformation`]s from an image's own system into a
//! shared one.

use std::path::Path;

/// A shared coordinate system of an opened file (plan 1.4): a pattern-safe `id`
/// ([`system_id`] makes one), a readable `name`, and whether a registration
/// estimated it (`estimated`; positions only go into nominal systems, 3.7).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoordinateSystem {
    pub id: String,
    pub name: String,
    pub estimated: bool,
}

impl CoordinateSystem {
    /// A nominal system named by its id.
    pub fn new(id: impl Into<String>) -> Self {
        let id = id.into();
        Self { name: id.clone(), id, estimated: false }
    }

    /// A nominal system with a readable name of its own ("well B2").
    pub fn named(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self { id: id.into(), name: name.into(), estimated: false }
    }

    /// A system a registration estimated ("global-registered").
    pub fn estimated(id: impl Into<String>) -> Self {
        Self { estimated: true, ..Self::new(id) }
    }
}

/// One end of an edge: a shared system (its index into the file's systems) or an
/// image's own system (the image's number in `File::images`; its key is its index
/// without "resolution", plan 1.14).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endpoint {
    System(usize),
    Image(usize),
}

/// What an edge does, over the image's axes in their order (NGFF 0.6).
#[derive(Debug, Clone, PartialEq)]
pub enum Transform {
    /// the shift per axis
    Translation(Vec<f64>),
    /// an M x (N + 1) matrix, rows and columns in the axes' order, the shift last
    Affine(Vec<Vec<f64>>),
}

/// An edge of the file's transformation graph other than a position (plan 1.5, 3.9).
#[derive(Debug, Clone, PartialEq)]
pub struct Transformation {
    pub transform: Transform,
    pub input: Endpoint,
    pub output: Endpoint,
}

impl Transformation {
    /// The NGFF type: "translation" or "affine".
    pub fn kind(&self) -> &'static str {
        match self.transform {
            Transform::Translation(_) => "translation",
            Transform::Affine(_) => "affine",
        }
    }
}

/// Two placements this close are the same (micrometres): an axis an image lacks
/// must map to 0 within it.
pub const SAME_PLACEMENT: f64 = 1e-9;
/// A linear part this close to the identity is a translation.
pub const IDENTITY: f64 = 1e-12;

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance
}

/// An affine `matrix` (rows x, y, z of a 3 x 4 matrix, the shift last, from the
/// image's own coordinates into a shared system) over the image's `axes` in their
/// order, the same names in the same order on both sides. Axes other than x, y and
/// z keep their values; an edge whose linear part is the identity is a translation.
/// An x, y or z axis the image does not have is at 0: its column drops, and its row
/// must map the image to 0 too, or the edge cannot be written over `axes` (None).
pub fn edge_over(matrix: &[[f64; 4]; 3], axes: &str) -> Option<Transform> {
    let xyz = ['x', 'y', 'z'];
    let at = |a: char| xyz.iter().position(|x| *x == a);
    for (k, axis) in xyz.iter().enumerate() {
        if !axes.contains(*axis) {
            let mut kept: Vec<usize> = xyz.iter().enumerate().filter(|(_, o)| axes.contains(**o)).map(|(j, _)| j).collect();
            kept.push(3);
            if !kept.iter().all(|&j| close(matrix[k][j], 0.0, SAME_PLACEMENT)) {
                return None;
            }
        }
    }
    let rows: Vec<Vec<f64>> = axes.chars().map(|a| {
        let row: Vec<f64> = match at(a) {
            Some(k) => axes.chars().map(|b| at(b).map_or(0.0, |j| matrix[k][j])).chain([matrix[k][3]]).collect(),
            None => axes.chars().map(|b| if b == a { 1.0 } else { 0.0 }).chain([0.0]).collect(),
        };
        row.into_iter().map(|v| v + 0.0).collect()                 // + 0.0: no -0.0
    }).collect();
    let n = rows.len();
    if (0..n).all(|i| (0..n).all(|j| close(rows[i][j], if i == j { 1.0 } else { 0.0 }, IDENTITY))) {
        return Some(Transform::Translation(rows.iter().map(|r| r[n]).collect()));
    }
    Some(Transform::Affine(rows))
}

/// `text` as one part of an id micro-reader makes (plan 3.23): every character
/// outside `[a-zA-Z0-9_-]` becomes "_", and so does a "-" that starts or ends the
/// part or follows another "-". So a part is pattern-safe, holds no "." and, joined
/// to others with "-", never makes "--" (both are reserved). None for an empty text:
/// there is nothing to name.
pub fn clean_id_part(text: &str) -> Option<String> {
    if text.is_empty() {
        return None;
    }
    let chars: Vec<char> = text.chars().collect();
    Some(chars.iter().enumerate().map(|(i, &ch)| match ch {
        '-' if i > 0 && i + 1 < chars.len() && chars[i - 1] != '-' => '-',
        '-' => '_',
        c if c.is_ascii_alphanumeric() || c == '_' => c,
        _ => '_',
    }).collect())
}

/// The id of a system micro-reader makes (plan 3.23, 8.14): `what` it is ("stage",
/// "slide", "global", "well"), then the tokens that scope it, each cleaned
/// ([`clean_id_part`]; an empty one is left out) and joined with "-":
/// `system_id("well", &["p1", "B2"])` is "well-p1-B2".
pub fn system_id(what: &str, scope: &[&str]) -> String {
    std::iter::once(what).chain(scope.iter().copied()).filter_map(clean_id_part).collect::<Vec<_>>().join("-")
}

/// Whether `id` is one micro-reader makes (I1): `[a-zA-Z0-9_-]+` without "--".
pub fn is_made_id(id: &str) -> bool {
    !id.is_empty() && !id.contains("--") && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// A file's name without its extension, the root name of the file's tree (plan
/// 3.17, decided 2026-10-21): `xyz.czi` -> `xyz`, `cells.ome.tif` / `cells.ome.zarr`
/// -> `cells`, `Index.idx.xml` -> `Index.idx`, an OME companion `set.companion.ome`
/// -> `set`; a folder keeps its whole name, except `.zarr`.
pub fn file_stem(path: &Path) -> String {
    let text = path.to_string_lossy();
    let trimmed = text.trim_end_matches(['/', '\\']);
    let base = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed).to_string();
    let lower = base.to_ascii_lowercase();
    if let Some(stem) = lower.strip_suffix(".companion.ome") {
        return if stem.is_empty() { base } else { base[..stem.len()].to_string() };
    }
    // ".ome.<alphanumeric>"
    if let Some(dot) = lower.rfind('.') {
        let ext = &lower[dot + 1..];
        if !ext.is_empty() && ext.chars().all(|c| c.is_ascii_alphanumeric()) && lower[..dot].ends_with(".ome") {
            let stem = &base[..dot - 4];
            return if stem.is_empty() { base } else { stem.to_string() };
        }
    }
    if let Some(stem) = lower.strip_suffix(".zarr") {
        return if stem.is_empty() { base } else { base[..stem.len()].to_string() };
    }
    if Path::new(trimmed).is_dir() {
        return base;
    }
    // os.path.splitext: the last ".", not a leading one
    match base.rfind('.') {
        Some(dot) if base[..dot].chars().any(|c| c != '.') => base[..dot].to_string(),
        _ => base,
    }
}

/// A well that holds images: its 0-based row and column and its name ("B2": row 1,
/// column 1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Well {
    pub row: usize,
    pub column: usize,
    pub name: String,
}

/// One imaging run of a plate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Acquisition {
    pub id: i64,
    pub name: String,
}

/// A plate: its name ("" when the file has none), the row and column names of its
/// layout (`row_names[i]` names row `i`), the wells that hold images (an image's
/// index value "well" `i` is `wells[i]`) and its imaging runs (empty when the file
/// does not record them).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plate {
    pub name: String,
    pub row_names: Vec<String>,
    pub column_names: Vec<String>,
    pub wells: Vec<Well>,
    pub acquisitions: Vec<Acquisition>,
}

/// A plate row's name: "A" .. "Z", then "AA", "AB", ... (`_plate.row_label`).
pub fn row_label(row: usize) -> String {
    let mut n = row + 1;
    let mut out = Vec::new();
    while n > 0 {
        n -= 1;
        out.push((b'A' + (n % 26) as u8) as char);
        n /= 26;
    }
    out.iter().rev().collect()
}

/// The row and column names of a plate layout of `rows` x `columns` as the file
/// describes it, grown to hold every well of `wells` ((row, column), 0-based) when it is
/// smaller, with the warning that says so (`_plate.layout`). A plate's wells always lie
/// inside its layout. Seen: a CellVoyager slide holder described as 1 x 4 slides whose
/// records address the wells of the 18-well slide in it.
pub fn layout_names(rows: usize, columns: usize, wells: &[(usize, usize)], place: &str)
                    -> (Vec<String>, Vec<String>, Option<String>) {
    let need_rows = wells.iter().map(|w| w.0 + 1).max().unwrap_or(0);
    let need_columns = wells.iter().map(|w| w.1 + 1).max().unwrap_or(0);
    let mut warning = None;
    let (mut r, mut c) = (rows, columns);
    if need_rows > rows || need_columns > columns {
        let mut outside: Vec<String> = wells.iter().filter(|(a, b)| *a >= rows || *b >= columns)
            .map(|&(a, b)| format!("{}{}", row_label(a), b + 1)).collect();
        outside.sort();
        let more = if outside.len() > 5 { " ..." } else { "" };
        r = rows.max(need_rows);
        c = columns.max(need_columns);
        warning = Some(format!(
            "{place}: the file describes a {rows} x {columns} layout, but wells {}{more} hold images outside it; the layout is given as {r} x {c} to hold them",
            outside.iter().take(5).cloned().collect::<Vec<_>>().join(", ")));
    }
    ((0..r).map(row_label).collect(), (1..=c).map(|k| k.to_string()).collect(), warning)
}

/// The id of the coordinate system of well `well` of plate `plate` (indices into
/// `plates` and its wells), for formats whose positions are relative to the well's
/// centre (plan 4.9): "well-B2", or "well-p1-B2" when `plates` holds several.
pub fn well_system(plates: &[Plate], plate: usize, well: usize) -> String {
    let name = &plates[plate].wells[well].name;
    if plates.len() > 1 {
        system_id("well", &[&format!("p{plate}"), name])
    } else {
        system_id("well", &[name])
    }
}

/// One system per well with images of `plates`, plate by plate in well order
/// ([`well_system`]'s ids; names "well B2", or "plate 1 well B2" with several plates).
pub fn well_systems(plates: &[Plate]) -> Vec<CoordinateSystem> {
    let several = plates.len() > 1;
    plates.iter().enumerate().flat_map(|(p, plate)| plate.wells.iter().enumerate().map(move |(w, well)| {
        let name = if several { format!("plate {p} well {}", well.name) } else { format!("well {}", well.name) };
        (p, w, name)
    })).map(|(p, w, name)| CoordinateSystem::named(well_system(plates, p, w), name)).collect()
}

/// The index into [`well_systems`] of well `well` of plate `plate`.
pub fn well_system_index(plates: &[Plate], plate: usize, well: usize) -> usize {
    plates[..plate].iter().map(|p| p.wells.len()).sum::<usize>() + well
}

/// One child of a [`Collection`]: a collection, or an image (its number in the file's
/// images).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Child {
    Collection(Collection),
    Image(usize),
}

/// A group in a file's tree (plan 1.2, 3.1, 3.17): what contains what. `kind` says what
/// it is ("plate", "well", "field", "series"; None for the root), `index` its value of
/// that index (None for the root), `children` the collections and full-resolution
/// images in it, in the file's image order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Collection {
    pub name: String,
    pub kind: Option<&'static str>,
    pub index: Option<i64>,
    pub children: Vec<Child>,
}

impl Collection {
    /// Every image under this collection, depth first (the leaves).
    pub fn images(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for child in &self.children {
            match child {
                Child::Collection(c) => out.extend(c.images()),
                Child::Image(k) => out.push(*k),
            }
        }
        out
    }

    /// Each child's name in the tree, in `children` order (3.17): a collection's own
    /// name; for an image (its index in `indices`), its index values that no ancestor
    /// holds, as "tile3" or "view1_illumination0" (in the index's own order, without
    /// "resolution"), or "image" when every value is held.
    pub fn names(&self, indices: &[&[(&str, i64)]]) -> Vec<String> {
        let held: &[&str] = match self.kind {
            None => &[],
            Some("plate") => &["plate"],
            Some("well") => &["plate", "well"],
            Some("field") => &["plate", "well", "field"],
            Some("series") => &["series"],
            Some(other) => return self.children.iter().map(|c| match c {
                Child::Collection(c) => c.name.clone(),
                Child::Image(k) => image_name(indices[*k], &[other]),
            }).collect(),
        };
        self.children.iter().map(|c| match c {
            Child::Collection(c) => c.name.clone(),
            Child::Image(k) => image_name(indices[*k], held),
        }).collect()
    }
}

/// An image's name in a tree (3.17): its index values outside `held` (the index names
/// its ancestors hold), each as name + value, joined with "_", in the index's own order
/// and without "resolution"; "image" when none is left.
pub fn image_name(index: &[(&str, i64)], held: &[&str]) -> String {
    let parts: Vec<String> = index.iter().filter(|(n, _)| *n != "resolution" && !held.contains(n))
        .map(|(n, v)| format!("{n}{v}")).collect();
    if parts.is_empty() { "image".into() } else { parts.join("_") }
}

/// The kinds of collection that collapse into their image when they hold only one; a
/// plate and a well never collapse (3.17).
const COLLAPSING: [&str; 2] = ["field", "series"];

/// The tree of a file (plan 3.17, `_spatial.file_collection`), from its images' indices
/// (`indices[k]`: image k's index; only full-resolution images, "resolution" 0 or none,
/// are leaves) and its plates, never from metadata.
///
/// The root has kind None and `stem` as its name. Inside a plate, plate > well > field
/// nest, each from the image's index ("plate", "well", "field"), named from `plates`
/// (the plate's name, "plate<n>" for one without; the well's name; "field<n>"); outside
/// plates, an image with a "series" index sits in "series<n>", any other directly under
/// the root. A field or series that holds one image collapses: the image sits in its
/// parent. Tile, part, resolution and the orthogonal indices (view, illumination, ...)
/// make no collection. Errs (the index and the plates disagree) naming what is wrong.
pub fn collection(stem: &str, indices: &[&[(&str, i64)]], plates: &[Plate]) -> Result<Collection, String> {
    // a node under construction: (kind, value, members, children by (kind, value))
    struct Node {
        kind: Option<&'static str>,
        value: Option<i64>,
        members: Vec<Member>,
    }
    enum Member {
        Node(Box<Node>),
        Image(usize),
    }
    fn child<'a>(node: &'a mut Node, kind: &'static str, value: i64) -> &'a mut Node {
        let at = node.members.iter().position(|m| matches!(m, Member::Node(n) if n.kind == Some(kind) && n.value == Some(value)));
        let at = at.unwrap_or_else(|| {
            node.members.push(Member::Node(Box::new(Node { kind: Some(kind), value: Some(value), members: Vec::new() })));
            node.members.len() - 1
        });
        match &mut node.members[at] {
            Member::Node(n) => n,
            Member::Image(_) => unreachable!("found or pushed a node"),
        }
    }
    let mut top = Node { kind: None, value: None, members: Vec::new() };
    for (k, index) in indices.iter().enumerate() {
        let get = |n: &str| index.iter().find(|(m, _)| *m == n).map(|(_, v)| *v);
        if get("resolution").unwrap_or(0) != 0 {
            continue;
        }
        let path: Vec<(&'static str, i64)> = if get("plate").is_some() || get("well").is_some() {
            if get("plate").is_none() {
                return Err(format!("image {k} has a well but no plate in its index (a plate image names its plate, 0 when there is one)"));
            }
            ["plate", "well", "field"].into_iter().filter_map(|n| get(n).map(|v| (n, v))).collect()
        } else if let Some(s) = get("series") {
            vec![("series", s)]
        } else {
            Vec::new()
        };
        let mut node = &mut top;
        for (kind, value) in path {
            node = child(node, kind, value);
        }
        node.members.push(Member::Image(k));
    }
    fn named(kind: &'static str, value: i64, plate: Option<i64>, plates: &[Plate]) -> Result<String, String> {
        if kind != "plate" && kind != "well" {
            return Ok(format!("{kind}{value}"));
        }
        let p = if kind == "plate" { value } else { plate.unwrap_or(-1) };
        let found = usize::try_from(p).ok().and_then(|p| plates.get(p)).ok_or_else(|| format!(
            "images of plate {p} are in no plate of the file's plates ({} plate(s)): the index and the plates disagree",
            plates.len()))?;
        if kind == "plate" {
            return Ok(if found.name.is_empty() { format!("plate{p}") } else { found.name.clone() });
        }
        usize::try_from(value).ok().and_then(|w| found.wells.get(w)).map(|w| w.name.clone()).ok_or_else(|| format!(
            "images of well {value} are in no well of plate {p} ({} well(s) with images): the index and the plates disagree",
            found.wells.len()))
    }
    fn build(node: Node, plate: Option<i64>, stem: &str, plates: &[Plate]) -> Result<Collection, String> {
        let plate = if node.kind == Some("plate") { node.value } else { plate };
        let name = match (node.kind, node.value) {
            (Some(kind), Some(value)) => named(kind, value, plate, plates)?,
            _ => stem.to_string(),
        };
        let mut children = Vec::with_capacity(node.members.len());
        for m in node.members {
            match m {
                Member::Image(k) => children.push(Child::Image(k)),
                Member::Node(n) => {
                    let collapses = n.kind.is_some_and(|k| COLLAPSING.contains(&k)) && n.members.len() == 1
                        && matches!(n.members[0], Member::Image(_));
                    if collapses {
                        let Member::Image(k) = n.members[0] else { unreachable!("checked above") };
                        children.push(Child::Image(k));
                    } else {
                        children.push(Child::Collection(build(*n, plate, stem, plates)?));
                    }
                }
            }
        }
        Ok(Collection { name, kind: node.kind, index: node.value, children })
    }
    build(top, None, stem, plates)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids() {
        assert_eq!(system_id("stage", &[]), "stage");
        assert_eq!(system_id("stage", &["s3"]), "stage-s3");
        assert_eq!(system_id("well", &["p1", "B2"]), "well-p1-B2");
        assert_eq!(system_id("global", &["registered"]), "global-registered");
        assert_eq!(clean_id_part("-a--b.c-").unwrap(), "_a-_b_c_");
        assert_eq!(clean_id_part("ä b").unwrap(), "__b");
        assert!(is_made_id("well-p1-B2") && !is_made_id("a--b") && !is_made_id("a.b"));
    }

    #[test]
    fn stems() {
        for (path, stem) in [("xyz.czi", "xyz"), ("cells.ome.tif", "cells"), ("Index.idx.xml", "Index.idx"),
                             ("set.companion.ome", "set"), ("a/b/c.ome.zarr", "c"), ("x.zarr/", "x"),
                             (".hidden", ".hidden"), ("noext", "noext")] {
            assert_eq!(file_stem(Path::new(path)), stem, "{path}");
        }
    }

    #[test]
    fn rows_and_wells() {
        assert_eq!((row_label(0), row_label(25), row_label(26), row_label(27)), ("A".into(), "Z".into(), "AA".into(), "AB".into()));
        let plate = |name: &str| Plate { name: name.into(), row_names: vec![], column_names: vec![],
                                         wells: vec![Well { row: 1, column: 1, name: "B2".into() }], acquisitions: vec![] };
        let one = [plate("p")];
        assert_eq!(well_systems(&one), vec![CoordinateSystem::named("well-B2", "well B2")]);
        let two = [plate("a"), plate("b")];
        assert_eq!(well_systems(&two)[1], CoordinateSystem::named("well-p1-B2", "plate 1 well B2"));
        assert_eq!(well_system_index(&two, 1, 0), 1);
    }

    #[test]
    fn trees() {
        let w = |n: &str| Well { row: 0, column: 0, name: n.into() };
        let plates = [Plate { name: String::new(), row_names: vec![], column_names: vec![],
                              wells: vec![w("A1"), w("B2")], acquisitions: vec![] }];
        let a: &[(&str, i64)] = &[("plate", 0), ("well", 0), ("field", 0)];
        let b: &[(&str, i64)] = &[("plate", 0), ("well", 0), ("field", 1), ("tile", 0)];
        let c: &[(&str, i64)] = &[("plate", 0), ("well", 0), ("field", 1), ("tile", 1)];
        let d: &[(&str, i64)] = &[("plate", 0), ("well", 1), ("field", 0)];
        let tree = collection("x", &[a, b, c, d], &plates).unwrap();
        assert_eq!(tree.name, "x");
        let Child::Collection(plate) = &tree.children[0] else { panic!() };
        assert_eq!((plate.name.as_str(), plate.kind), ("plate0", Some("plate")));
        let Child::Collection(well) = &plate.children[0] else { panic!() };
        assert_eq!(well.name, "A1");
        // field 0 holds one image: it collapses; field 1 holds two tiles
        assert_eq!(well.children[0], Child::Image(0));
        let Child::Collection(field) = &well.children[1] else { panic!() };
        assert_eq!(field.names(&[a, b, c, d]), vec!["tile0", "tile1"]);
        assert_eq!(tree.images(), vec![0, 1, 2, 3]);
        let s0: &[(&str, i64)] = &[("series", 0), ("resolution", 0)];
        let s0r: &[(&str, i64)] = &[("series", 0), ("resolution", 1)];
        let plain: &[(&str, i64)] = &[("view", 1)];
        let t = collection("y", &[s0, s0r, plain], &[]).unwrap();
        assert_eq!(t.children, vec![Child::Image(0), Child::Image(2)]);
        assert_eq!(t.names(&[s0, s0r, plain]), vec!["series0", "view1"]);
        assert!(collection("z", &[&[("well", 0)]], &plates).is_err());
    }

    #[test]
    fn edges() {
        let shift = [[1.0, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, 6.0], [0.0, 0.0, 1.0, 0.0]];
        assert_eq!(edge_over(&shift, "tczyx"), Some(Transform::Translation(vec![0.0, 0.0, 0.0, 6.0, 5.0])));
        assert_eq!(edge_over(&shift, "yx"), Some(Transform::Translation(vec![6.0, 5.0])));
        let lifted = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 2.0]];
        assert_eq!(edge_over(&lifted, "yx"), None);
        let turned = [[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        assert!(matches!(edge_over(&turned, "yx"), Some(Transform::Affine(_))));
    }
}
