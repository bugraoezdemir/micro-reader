//! File sets whose planes are TIFF pages or files (Workplan MR56 stage 4): the read
//! plans of micro-reader's `_fileset.PlaneImage` in Rust. A set's member files are
//! opened on demand -- at most `limit` at once, as `_fileset.Members` keeps them -- as
//! plain pages (an index file says what every page is: OME companions, MetaMorph `.nd`,
//! Micro-Manager, Flex) or as one 2-D image each (Harmony, CellVoyager, ... planes).
//! An image of the set is its planes, (t, c, z) -> (member, IFD); a read of it is one
//! plan for the engine over every member it touches, each plane checked to be one plane
//! of the image's size and type first (as `PlaneImage._fits` checks). A companion's
//! members are checked against the companion when first opened (`Core.check_member`).
//! A plane may also be plane `k` of a member's one stack of `n` planes (`At::Stack`:
//! MetaMorph `.nd` members, `metamorph._plane_image`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use super::model::{ImageModel, Options};
use crate::error::{Error, ErrorKind, Result};
use crate::model::PLAN_COLUMNS;
use crate::text::repr;

/// What a companion expects of one member (`Core.check_member`).
#[derive(Debug, Clone)]
pub struct MemberCheck {
    /// the member's UUID as the companion lists it
    pub listed: Option<String>,
    /// the companion's own UUID and path
    pub companion_uuid: Option<String>,
    pub companion: String,
    /// (IFD, rows, columns, dtype or None, samples) of each page the companion lists
    pub pages: Vec<(usize, u64, u64, Option<String>, usize)>,
}

/// Where a plane is in its member.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum At {
    /// the member's first image, one 2-D plane
    First,
    /// a page (IFD) of a member opened as pages
    Ifd(usize),
    /// plane `0` of the member's one stack of `1` planes (MetaMorph)
    Stack(usize, usize),
}

impl At {
    pub fn of(ifd: Option<usize>) -> At {
        ifd.map_or(At::First, At::Ifd)
    }
}

struct Member {
    model: ImageModel,
    /// IFD -> (image, page in it) of plain pages
    pages: HashMap<usize, (usize, usize)>,
    /// the member model's files -> the set's
    global: Vec<u32>,
}

/// One image of the set: its planes and what a plane must be.
struct SetImage {
    planes: HashMap<(i64, i64, i64), (u32, At)>,
    rows: u64,
    cols: u64,
    dtype: String,
    samples: usize,
    name: String,
}

struct State {
    /// open members, least recently used first
    open: Vec<(u32, Arc<Member>)>,
    checked: std::collections::HashSet<u32>,
}

/// The set's files in the order first named, and each one's number: a plate of
/// thousands of one-plane files looks its members up by path once per plane.
#[derive(Default)]
struct Files {
    list: Vec<PathBuf>,
    numbers: HashMap<PathBuf, u32>,
}

pub struct PlaneSet {
    pages: bool,
    limit: usize,
    /// every member file and every file the members read from (rows' FILE)
    files: Mutex<Files>,
    checks: HashMap<PathBuf, MemberCheck>,
    images: Mutex<Vec<SetImage>>,
    state: Mutex<State>,
    turbo: bool,
}

/// A planned read of a set's image: the engine's rows, the tables they name, and the
/// planes (their place in the region, t c z flattened) to fill first: with 0 (a plane
/// without a file) or with a member's no-data value.
pub struct SetPlan {
    pub rows: Vec<[i64; PLAN_COLUMNS]>,
    pub tables: Vec<Arc<Vec<u8>>>,
    pub zero: Vec<usize>,
    pub nodata: Vec<(usize, super::model::Nodata)>,
    /// per row, the member image's codec (an index into `codecs`)
    pub codecs: Vec<super::model::Codec>,
    pub row_codec: Vec<usize>,
}

fn corrupt(text: String) -> Error {
    Error::new(ErrorKind::Malformed, text)
}

/// The error when a member's segments go to the older route: the binding reads the
/// image there.
pub const OLDER_ROUTE: &str = "[older route]";

/// Python's repr of a tuple of integers.
fn py_tuple(v: &[u64]) -> String {
    match v.len() {
        1 => format!("({},)", v[0]),
        _ => format!("({})", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")),
    }
}

impl PlaneSet {
    /// `pages`: members are plain pages; `limit`: members open at once; `checks`: a
    /// companion's expectations per member path; `turbo`: the codecs link libjpeg-turbo.
    /// The members parsed and kept now (at most the set's limit).
    pub fn open_count(&self) -> usize {
        self.state.lock().unwrap().open.len()
    }

    pub fn new(pages: bool, limit: usize, checks: HashMap<PathBuf, MemberCheck>, turbo: bool) -> Self {
        PlaneSet { pages, limit: limit.max(1), files: Mutex::new(Files::default()), checks,
                   images: Mutex::new(Vec::new()), state: Mutex::new(State { open: Vec::new(), checked: Default::default() }),
                   turbo }
    }

    fn file(&self, path: &Path) -> u32 {
        let mut files = self.files.lock().unwrap();
        if let Some(&k) = files.numbers.get(path) {
            return k;
        }
        let k = files.list.len() as u32;
        files.list.push(path.to_path_buf());
        files.numbers.insert(path.to_path_buf(), k);
        k
    }

    /// Image `k`'s planes in (t, c, z) order: the plane, its member file and where in it
    /// (`PlaneImage._planes`, what `File.check_members` checks).
    pub fn image_planes(&self, k: usize) -> Vec<((i64, i64, i64), PathBuf, At)> {
        let files = self.files.lock().unwrap();
        let images = self.images.lock().unwrap();
        let Some(im) = images.get(k) else { return Vec::new() };
        let mut out: Vec<_> = im.planes.iter().map(|(key, (f, at))| (*key, files.list[*f as usize].clone(), *at)).collect();
        out.sort_by_key(|(key, _, _)| *key);
        out
    }

    /// Every file the plans name so far (rows' FILE indexes into it).
    pub fn files(&self) -> Vec<PathBuf> {
        self.files.lock().unwrap().list.clone()
    }

    /// The path of file `k` of the plans (see [`PlaneSet::files`]), without copying the others: a
    /// read opens its files one by one, and a plate lists ten thousand.
    pub fn file_path(&self, k: usize) -> Option<PathBuf> {
        self.files.lock().unwrap().list.get(k).cloned()
    }

    /// Add an image: `planes` ((t, c, z), member path, IFD or None), each plane `rows` x
    /// `cols` of `dtype` with `samples` samples. Returns its number.
    #[allow(clippy::type_complexity)]
    pub fn add_image(&self, planes: &[((i64, i64, i64), PathBuf, Option<usize>)], rows: u64, cols: u64, dtype: &str,
                     samples: usize, name: &str) -> usize {
        let planes = planes.iter().map(|(k, p, ifd)| (*k, p.clone(), At::of(*ifd))).collect::<Vec<_>>();
        self.add_planes(&planes, rows, cols, dtype, samples, name)
    }

    /// Add an image of planes anywhere in their members (`At`). Returns its number.
    #[allow(clippy::type_complexity)]
    pub fn add_planes(&self, planes: &[((i64, i64, i64), PathBuf, At)], rows: u64, cols: u64, dtype: &str,
                      samples: usize, name: &str) -> usize {
        let planes = planes.iter().map(|(k, p, at)| (*k, (self.file(p), *at))).collect();
        let mut images = self.images.lock().unwrap();
        images.push(SetImage { planes, rows, cols, dtype: dtype.to_string(), samples, name: name.to_string() });
        images.len() - 1
    }

    /// Name image `k` `name` (what its file lists it as), for the errors that name it.
    pub fn rename(&self, k: usize, name: &str) {
        if let Some(im) = self.images.lock().unwrap().get_mut(k) {
            im.name = name.to_string();
        }
    }

    /// `f` of member `path`'s model (opened as the set opens its members).
    pub fn with_model<R>(&self, path: &Path, f: impl FnOnce(&ImageModel) -> Result<R>) -> Result<R> {
        let m = self.member(self.file(path))?;
        f(&m.model)
    }

    /// `metamorph._plane_image` of member `path`: (dtype, read unit (y, x) or None,
    /// shape (y, x), planes) of its one stack of single-sample planes.
    #[allow(clippy::type_complexity)]
    pub fn stack_info(&self, path: &Path) -> Result<(String, Option<(u64, u64)>, (u64, u64), usize)> {
        let m = self.member(self.file(path))?;
        let shown = path.to_string_lossy();
        let planes = stack(&shown, &m)?;
        let im = &m.model.images[0];
        let unit = im.read_unit.as_ref().map(|u| yx(&im.axes, u));
        Ok((im.dtype.to_string(), unit, yx(&im.axes, &im.shape), planes))
    }

    /// Member `file` opened (the least recently used one closed past the limit) and,
    /// the first time, checked against the companion.
    fn member(&self, file: u32) -> Result<Arc<Member>> {
        {
            let mut st = self.state.lock().unwrap();
            if let Some(i) = st.open.iter().position(|(f, _)| *f == file) {
                let e = st.open.remove(i);
                let m = e.1.clone();
                st.open.push(e);
                return Ok(m);
            }
        }
        let path = self.files.lock().unwrap().list[file as usize].clone();
        let shown = path.to_string_lossy().into_owned();
        let opts = Options { mosaic: false, all_levels: false, turbo: self.turbo, path_text: shown.clone(),
                             rename: if self.pages { vec![("sequence".into(), "z".into())] } else { Vec::new() } };
        let model = ImageModel::open(&path, self.pages, &opts).map_err(|e| match e.kind {
            // the Python route's words: "'<member>': not a TIFF file: header=b'...'"
            ErrorKind::NotFormat(_) => Error::new(ErrorKind::Malformed, format!("{}: {e}", repr(&shown))),
            _ => e,
        })?;
        if let Some(why) = &model.served {
            return Err(Error::new(ErrorKind::Unsupported, format!("{OLDER_ROUTE} {}: {why}", repr(&shown))));
        }
        let mut pages = HashMap::new();
        if self.pages {
            for k in 0..model.images.len() {
                for (j, ifd) in model.page_ifds(k).into_iter().enumerate() {
                    if let Some(i) = ifd {
                        pages.insert(i, (k, j));
                    }
                }
            }
        }
        let global = model.files().iter().map(|f| self.file(f)).collect();
        let m = Arc::new(Member { model, pages, global });
        let first = { !self.state.lock().unwrap().checked.contains(&file) };
        if first {
            if let Some(check) = self.checks.get(&path) {
                self.check(&shown, &m, check)?;
            }
        }
        let mut st = self.state.lock().unwrap();
        st.checked.insert(file);
        st.open.push((file, m.clone()));
        while st.open.len() > self.limit {
            st.open.remove(0);
        }
        Ok(m)
    }

    /// `Core.check_member`: the member belongs when any UUID check passes (its own UUID
    /// is the one listed for it, its `BinaryOnly` stub points to the companion, or its
    /// own UUID is the companion's own: it embeds the companion's XML, as Yokogawa CQ1
    /// writes its MIP and Sum projections); its listed pages must have the companion's
    /// size and type.
    fn check(&self, path: &str, m: &Member, c: &MemberCheck) -> Result<()> {
        let (own, points_to) = m.model.own_uuids();
        let checks = [match (&own, &c.listed) { (Some(a), Some(b)) => Some(a == b), _ => None },
                      match (&points_to, &c.companion_uuid) { (Some(a), Some(b)) => Some(a == b), _ => None },
                      // only ever passes: a member with a UUID of its own is not refused for it
                      match (&own, &c.companion_uuid) { (Some(a), Some(b)) if a == b => Some(true), _ => None }];
        if checks.contains(&Some(false)) && !checks.contains(&Some(true)) {
            let mut told = Vec::new();
            let none = |v: &Option<String>| v.clone().unwrap_or_else(|| "None".into());
            if checks[0] == Some(false) {
                told.push(format!("its UUID is {}, the companion lists {}", none(&own), none(&c.listed)));
            }
            if checks[1] == Some(false) {
                told.push(format!("it points to the companion {}, this one is {}", none(&points_to), none(&c.companion_uuid)));
            }
            return Err(Error::new(ErrorKind::NotInItsSet, format!("{} is not part of the set {} describes: {}", repr(path),
                                       repr(&c.companion), told.join("; "))));
        }
        for (ifd, y, x, dtype, samples) in &c.pages {
            let (k, _) = self.page(path, m, *ifd, *samples)?;
            let im = &m.model.images[k];
            let got = yx(&im.axes, &im.shape);
            if got != (*y, *x) || dtype.as_ref().is_some_and(|d| d != im.dtype) {
                return Err(corrupt(format!("{} page {ifd}: {} x {} {}, the companion {} expects {y} x {x} {}", repr(path),
                                           got.0, got.1, im.dtype, repr(&c.companion), dtype.clone().unwrap_or_else(|| "None".into()))));
            }
        }
        Ok(())
    }

    /// `_fileset._page`: (image, page in it) of IFD `ifd` of a member opened as pages.
    fn page(&self, path: &str, m: &Member, ifd: usize, samples: usize) -> Result<(usize, usize)> {
        let Some(&(k, j)) = m.pages.get(&ifd) else {
            return Err(corrupt(format!("{} has no page {ifd} (IFD)", repr(path))));
        };
        let im = &m.model.images[k];
        if samples == 1 {
            if im.axes != "yx" && im.axes != "zyx" {
                return Err(Error::new(ErrorKind::Unsupported, format!(
                    "{} page {ifd}: a {} image, not one plane (the file set's index says one sample per pixel)", repr(path), im.axes)));
            }
        } else if (im.axes != "yxs" && im.axes != "zyxs") || im.shape.last().copied() != Some(samples as u64) {
            return Err(corrupt(format!("{} page {ifd}: a {} {} image, not one plane of {samples} samples (as the file set's \
                                        index says)", repr(path), im.axes, py_tuple(&im.shape))));
        }
        Ok((k, j))
    }

    /// (dtype, read unit (y, x) or None, shape (y, x)) of page `ifd` of member `path`
    /// (`Members.page_info`), or of its first image (`Members.plane_info`) without an
    /// IFD; `shape`: what the image must be (2-D members).
    #[allow(clippy::type_complexity)]
    pub fn info(&self, path: &Path, ifd: Option<usize>, samples: usize, shape: Option<(u64, u64)>)
        -> Result<(String, Option<(u64, u64)>, (u64, u64))> {
        let file = self.file(path);
        let m = self.member(file)?;
        let shown = path.to_string_lossy();
        let k = match ifd {
            Some(i) => self.page(&shown, &m, i, samples)?.0,
            None => {
                let im = m.model.images.first().ok_or_else(|| corrupt(format!("{}: no image", repr(&shown))))?;
                if im.axes != "yx" || shape.is_some_and(|s| (im.shape[0], im.shape[1]) != s) {
                    let want = match shape {
                        Some((y, x)) => format!("one {y} x {x} plane"),
                        None => "a 2-D plane".into(),
                    };
                    return Err(corrupt(format!("{}: a {} {} image, the file set expects {want}", repr(&shown), im.axes,
                                               py_tuple(&im.shape))));
                }
                0
            }
        };
        let im = &m.model.images[k];
        let unit = im.read_unit.as_ref().map(|u| yx(&im.axes, u));
        Ok((im.dtype.to_string(), unit, yx(&im.axes, &im.shape)))
    }

    /// The plan of image `k` for `region`: (start, stop) along t, c, z, y, x (and the
    /// samples), into an output of byte `strides` along them.
    pub fn plan(&self, k: usize, region: &[(i64, i64)], strides: &[i64], task: u64) -> Result<SetPlan> {
        let image = {
            let images = self.images.lock().unwrap();
            let im = images.get(k).ok_or_else(|| corrupt(format!("no image {k}")))?;
            (im.planes.clone(), im.rows, im.cols, im.dtype.clone(), im.samples, im.name.clone())
        };
        let (planes, rows, cols, dtype, samples, name) = image;
        let (ts, cs, zs, ys, xs) = (region[0], region[1], region[2], region[3], region[4]);
        let extra = region.get(5).copied();
        let mut out = SetPlan { rows: Vec::new(), tables: Vec::new(), zero: Vec::new(), nodata: Vec::new(),
                                codecs: Vec::new(), row_codec: Vec::new() };
        let mut n = 0usize;
        for t in ts.0..ts.1 {
            for c in cs.0..cs.1 {
                for z in zs.0..zs.1 {
                    let here = n;
                    n += 1;
                    let base = (t - ts.0) * strides[0] + (c - cs.0) * strides[1] + (z - zs.0) * strides[2];
                    let Some(&(file, at)) = planes.get(&(t, c, z)) else {
                        out.zero.push(here);
                        continue;
                    };
                    let m = self.member(file)?;
                    let path = self.files.lock().unwrap().list[file as usize].to_string_lossy().into_owned();
                    let (mk, page) = self.fit(&path, &m, at, samples, (rows, cols), &dtype, &name)?;
                    let im = &m.model.images[mk];
                    let mut reg: Vec<(u64, u64)> = Vec::new();
                    let mut st: Vec<i64> = Vec::new();
                    if !im.axes.starts_with('y') {               // a stack: zyx(s), or an STK's lead axis
                        reg.push((page as u64, page as u64 + 1));
                        st.push(0);
                    }
                    reg.push((ys.0 as u64, ys.1 as u64));
                    reg.push((xs.0 as u64, xs.1 as u64));
                    st.extend([strides[3], strides[4]]);
                    if let Some(s) = extra {
                        reg.push((s.0 as u64, s.1 as u64));
                        st.push(strides[5]);
                    }
                    let p = m.model.plan(mk, &reg, &st, task)?;
                    if p.fill {
                        out.nodata.push((here, m.model.stores[im.stored].nodata));
                    }
                    let codec = m.model.stores[im.stored].codec.clone()
                        .ok_or_else(|| Error::new(ErrorKind::Unsupported, format!("{OLDER_ROUTE} {}", repr(&path))))?;
                    let ci = match out.codecs.iter().position(|c| *c == codec) {
                        Some(i) => i,
                        None => {
                            out.codecs.push(codec);
                            out.codecs.len() - 1
                        }
                    };
                    for mut row in p.rows {
                        row[0] = m.global[row[0] as usize] as i64;
                        row[3] = ci as i64;
                        if row[4] >= 0 {
                            let t = &p.tables[row[4] as usize];
                            row[4] = match out.tables.iter().position(|x| x == t) {
                                Some(i) => i as i64,
                                None => {
                                    out.tables.push(t.clone());
                                    (out.tables.len() - 1) as i64
                                }
                            };
                        }
                        row[13] += base;
                        out.rows.push(row);
                        out.row_codec.push(ci);
                    }
                }
            }
        }
        Ok(out)
    }
}

impl PlaneSet {
    /// `_page` and `_fits`: (image, page) of a plane of member `m` (IFD, its first image,
    /// or a plane of its stack: `metamorph._NDImage._fits_member`), checked to be one plane
    /// of `shape` (y, x) and `dtype`.
    #[allow(clippy::too_many_arguments)]
    fn fit(&self, path: &str, m: &Member, at: At, samples: usize, shape: (u64, u64), dtype: &str, name: &str)
        -> Result<(usize, usize)> {
        let (mk, page) = match at {
            At::Ifd(i) => self.page(path, m, i, samples)?,
            At::First => (0, 0),
            At::Stack(k, n) => {
                let planes = stack(path, m)?;
                let im = &m.model.images[0];
                let got = yx(&im.axes, &im.shape);
                if planes != n || got != shape || im.dtype != dtype {
                    return Err(corrupt(format!("{}: {planes} ({}, {}) {} plane(s), {} expects {n} {} x {} {dtype} plane(s) per file",
                                               repr(path), got.0, got.1, im.dtype, repr(name), shape.0, shape.1)));
                }
                return Ok((0, k));
            }
        };
        let im = m.model.images.get(mk).ok_or_else(|| corrupt(format!("{}: no image", repr(path))))?;
        let fits = match at {
            At::First => im.axes == "yx" && im.shape == [shape.0, shape.1],
            _ => yx(&im.axes, &im.shape) == shape,
        } && im.dtype == dtype;
        if !fits {
            let what = match at {
                At::Ifd(i) => format!("page {i}: "),
                _ => String::new(),
            };
            return Err(corrupt(format!("{}: {what}a {} {} {} image, {} expects one {} x {} {dtype} plane",
                                       repr(path), im.axes, py_tuple(&im.shape), im.dtype, repr(name), shape.0, shape.1)));
        }
        Ok((mk, page))
    }

    /// `PlaneImage._check_one`: None when the plane of member `path` (`at`) is one plane of
    /// image `k`'s size and type, else what is wrong.
    pub fn check_member(&self, k: usize, path: &Path, at: At) -> Result<Option<String>> {
        let (rows, cols, dtype, samples, name) = {
            let images = self.images.lock().unwrap();
            let im = images.get(k).ok_or_else(|| corrupt(format!("no image {k}")))?;
            (im.rows, im.cols, im.dtype.clone(), im.samples, im.name.clone())
        };
        let file = self.file(path);
        let shown = path.to_string_lossy().into_owned();
        let found = self.member(file).and_then(|m| self.fit(&shown, &m, at, samples, (rows, cols), &dtype, &name).map(|_| ()));
        match found {
            Ok(()) => Ok(None),
            Err(e) if matches!(e.kind, ErrorKind::Malformed | ErrorKind::Unsupported | ErrorKind::Truncated
                                       | ErrorKind::NotInItsSet)
                && !e.message.contains(OLDER_ROUTE) => {
                Ok(Some(e.message))
            }
            Err(e) => Err(e),
        }
    }
}

/// `metamorph._plane_image`: the planes of member `m`'s one stack of single-sample planes.
fn stack(path: &str, m: &Member) -> Result<usize> {
    let images = &m.model.images;
    if images.len() != 1 {
        return Err(corrupt(format!("{}: {} runs of pages of different sizes; a MetaMorph .nd member holds one stack of planes",
                                   repr(path), images.len())));
    }
    let im = &images[0];
    if im.axes == "yx" {
        return Ok(1);
    }
    if im.axes.len() == 3 && &im.axes[1..] == "yx" {
        return Ok(im.shape[0] as usize);
    }
    Err(Error::new(ErrorKind::Unsupported, format!(
        "{}: a {} image; MetaMorph .nd members are read as stacks of single-sample planes (RGB not read yet)", repr(path), im.axes)))
}

/// The (y, x) entries of a shape or read unit over `axes`.
fn yx(axes: &str, v: &[u64]) -> (u64, u64) {
    (v[axes.find('y').unwrap_or(0)], v[axes.find('x').unwrap_or(0)])
}
