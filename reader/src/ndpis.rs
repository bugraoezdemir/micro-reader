//! Hamamatsu NDPIS sets through the Rust API: `micro_reader_formats::ndpis` (the set
//! file, each member's channel name, emission wavelength and colour band) over the
//! reader's TIFF file of each member `.ndpi`, as micro-reader's Python backend
//! (`backends/ndpis.py`) composes them.
//!
//! Image 0 is the slide: channel k is member k's colour band of its RGB rendering, at
//! each of its levels (a missing member reads as zeros); then the first member's other
//! images (its macro image, ...), as they are.

use std::path::Path;
use std::sync::Arc;

use micro_reader_formats::units::quantity_of;

use crate::engine::Engine;
use crate::tiff::{Opened, TiffFile};
use crate::{Channel, Error, ErrorKind, FormatFile, ImageInfo, Metadata, ReadContext, Result};

struct Member {
    path: std::path::PathBuf,
    file: Box<TiffFile>,
    name: Option<String>,
    wavelength: Option<f64>,
    band: usize,
}

pub struct NdpisFile {
    members: Vec<Option<Member>>,
    /// the first member there
    first: usize,
    /// the slide (image 0) as listed, then the first member's other images
    images: Vec<ImageInfo>,
    warnings: Vec<crate::Warning>,
}

impl NdpisFile {
    pub fn open(path: &Path, engine: &Arc<Engine>) -> Result<Self> {
        let set = micro_reader_formats::ndpis::open(path)?;
        let warnings = set.warnings.iter().map(|(k, text)| crate::Warning::of_kind(k, text.clone())).collect();
        let mut members = Vec::new();
        for m in set.members {
            let Some(m) = m else {
                members.push(None);
                continue;
            };
            let opened = TiffFile::open_member(&m.path, engine)?;
            let Opened::File(file) = opened else {
                return Err(Error::new(ErrorKind::Unsupported, format!(
                    "{}: an NDPIS member that is not one TIFF file", m.path.display())));
            };
            members.push(Some(Member { path: m.path, file, name: m.name, wavelength: m.wavelength, band: m.band }));
        }
        let first = members.iter().position(Option::is_some).ok_or_else(|| Error::new(ErrorKind::Malformed,
            format!("{}: none of its NDPI files is there", path.display())))?;
        let own = members[first].as_ref().unwrap().file.images();
        let base = own.first().ok_or_else(|| Error::new(ErrorKind::Malformed,
            format!("{}: its first NDPI file holds no image", path.display())))?;
        if base.samples != 3 {
            return Err(Error::new(ErrorKind::Unsupported, format!(
                "{}: NDPIS members of {} samples (RGB renderings, 'yxs', expected)", path.display(), base.samples)));
        }
        // every member's levels the first one's shape (`_NdpisImage`: "member 'b.ndpi' is
        // (y, x, 3) at level k, 'a.ndpi' (y, x, 3)")
        let first_name = crate::native::file_name(&members[first].as_ref().unwrap().path);
        let yxs = |shape: &[usize], samples: usize| {
            let n = shape.len();
            format!("({}, {}, {samples})", shape[n - 2], shape[n - 1])
        };
        for m in members.iter().flatten() {
            let theirs = m.file.images();
            let Some(t) = theirs.first().filter(|t| t.samples == 3) else {
                return Err(Error::new(ErrorKind::Malformed, format!(
                    "{}: member {} holds no RGB rendering ('yxs'), unlike {}", path.display(),
                    crate::native::file_name(&m.path), first_name)));
            };
            for (k, b) in base.levels.iter().enumerate() {
                let theirs = t.levels.get(k);
                if theirs.is_none_or(|a| a.shape != b.shape) {
                    let shape = theirs.map_or_else(|| "missing".to_string(), |a| yxs(&a.shape, t.samples));
                    return Err(Error::new(ErrorKind::Malformed, format!(
                        "{}: member {} is {shape} at level {k}, {} {}", path.display(),
                        crate::native::file_name(&m.path), first_name, yxs(&b.shape, base.samples))));
                }
            }
        }
        let n = members.len();
        let mut slide = base.clone();
        slide.name = path.file_stem().map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        slide.index = vec![("series", 0)];
        slide.samples = 1;
        // `_NdpisImage`: the members along c
        slide.native_axes = "cyx".into();
        // the slide is no member's image: it has no name of its own
        (slide.own_name, slide.main_scan, slide.role, slide.label) = (None, false, None, None);
        for l in &mut slide.levels {
            l.shape[1] = n;
        }
        let mut images = vec![slide];
        for (k, extra) in own.iter().enumerate().skip(1) {
            let mut e = extra.clone();
            match e.index.iter_mut().find(|(name, _)| *name == "series") {
                Some(v) => v.1 = k as i64,
                None => e.index.insert(0, ("series", k as i64)),
            }
            images.push(e);
        }
        Ok(Self { members, first, images, warnings })
    }

    fn first(&self) -> &Member {
        self.members[self.first].as_ref().unwrap()
    }
}

impl FormatFile for NdpisFile {
    /// The first member's images (macro, label) have its units; the channel stack none.
    fn read_unit(&self, image: usize, level: usize) -> Option<Vec<usize>> {
        if image > 0 {
            return self.first().file.read_unit(image, level);
        }
        None
    }

    /// The NDPI files there (Python `_NdpisImage._member_paths`).
    fn member_files(&self) -> Vec<std::path::PathBuf> {
        self.members.iter().flatten().map(|m| m.path.clone()).collect()
    }

    fn format(&self) -> &str {
        "ndpis"
    }

    fn images(&self) -> Vec<ImageInfo> {
        self.images.clone()
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        self.warnings.clone()
    }

    /// `_NdpisImage._read_metadata`: the first member's pixel sizes and position, a
    /// channel per member (its name and emission wavelength).
    fn metadata(&self, image: usize) -> Result<Metadata> {
        if image > 0 {
            return self.first().file.metadata(image);
        }
        let base = self.first().file.metadata(0)?;
        Ok(Metadata {
            pixel_sizes: base.pixel_sizes,
            position: base.position,
            coordinate_system: base.coordinate_system,
            channels: self.members.iter().map(|m| match m {
                None => Channel::default(),
                Some(m) => Channel {
                    name: m.name.clone(),
                    emission: m.wavelength.and_then(|w| quantity_of(w, Some("nanometer"), true, None)),
                    ..Default::default()
                },
            }).collect(),
            ..Default::default()
        })
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        if image > 0 {
            return self.first().file.read(cx, image, level, region, out);
        }
        // t, z are 1: each channel a contiguous plane of the region
        let im = &self.images[0];
        let plane = (region[3].1 - region[3].0) * (region[4].1 - region[4].0) * im.dtype.itemsize();
        for (i, c) in (region[1].0..region[1].1).enumerate() {
            let part = &mut out[i * plane..(i + 1) * plane];
            match &self.members[c] {
                None => part.fill(0),
                Some(m) => {
                    let r = [region[0], (m.band, m.band + 1), region[2], region[3], region[4]];
                    m.file.read(cx, 0, level, &r, part)?;
                }
            }
        }
        Ok(())
    }

    fn close(&self, engine: &Engine) {
        for m in self.members.iter().flatten() {
            m.file.close(engine);
        }
    }
}
