//! MIRAX slides through the Rust API: `micro_reader_formats::mrxs` (Slidedat.ini, the
//! index, the levels' tiles and their read plans) and the read engine, as micro-reader's
//! Python backend (`backends/mrxs.py`) drives them.
//!
//! Image 0 is the scan (brightfield: RGB samples; fluorescence: one channel per filter),
//! its levels full size first; then the associated images (macro, label, thumbnail: an
//! attachment each). What no tile covers reads as the slide's fill colour (brightfield)
//! or 0 (fluorescence).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use micro_reader_formats::mrxs::{self, Slide};

use crate::engine::{self, Engine};
use crate::{engine_error, engine_rows, fold_read, Channel, DType, Error, ErrorKind, FormatFile, ImageInfo,
            LevelInfo, Metadata, Quantity, ReadContext, Result};

pub struct MrxsFile {
    s: Slide,
    stem: String,
    files: Mutex<HashMap<usize, u64>>,
}

impl MrxsFile {
    pub fn open(path: &Path) -> Result<Self> {
        let s = mrxs::open(path)?;
        let stem = path.file_stem().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        Ok(Self { s, stem, files: Mutex::new(HashMap::new()) })
    }

    fn fluorescence(&self) -> bool {
        !self.s.filters.is_empty()
    }

    /// RGB samples per pixel of image `image` (1: a fluorescence scan).
    fn samples(&self, image: usize) -> usize {
        if image == 0 && self.fluorescence() { 1 } else { 3 }
    }

    fn engine_file(&self, engine: &Engine, k: usize) -> Result<u64> {
        let mut files = self.files.lock().unwrap();
        if let Some(&id) = files.get(&k) {
            return Ok(id);
        }
        let p = self.s.files.get(k).ok_or_else(|| Error::new(ErrorKind::Malformed,
            format!("a MIRAX read plan names data file {k}, which the slide does not list")))?;
        let text = p.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
            format!("{}: the read engine needs a path in Unicode", p.display())))?;
        let id = engine.files.open(text).map_err(|e| Error::new(ErrorKind::Io, format!("{text}: {e}")))?;
        files.insert(k, id);
        Ok(id)
    }

    /// Per level of image `image`: (channels, rows, columns, tile).
    fn levels(&self, image: usize) -> Vec<(usize, usize, usize, (usize, usize))> {
        if image == 0 {
            let c = if self.fluorescence() { self.s.filters.len() } else { 1 };
            self.s.levels.iter().map(|l| {
                let tile = l.tiles.first().map(|t| (t.rect[1] - t.rect[0], t.rect[3] - t.rect[2])).unwrap_or((256, 256));
                (c, l.height as usize, l.width as usize, (tile.0 as usize, tile.1 as usize))
            }).collect()
        } else {
            let a = &self.s.associated[image - 1];
            vec![(1, a.rows as usize, a.cols as usize, (a.rows as usize, a.cols as usize))]
        }
    }
}

impl FormatFile for MrxsFile {
    /// `_MrxsImage`'s read unit: a tile, every sample.
    fn read_unit(&self, image: usize, level: usize) -> Option<Vec<usize>> {
        crate::tiled_unit(self.images().get(image)?, level)
    }

    /// The slide's data files (Python `_member_paths`: the model's files).
    fn member_files(&self) -> Vec<PathBuf> {
        self.s.files.clone()
    }

    fn format(&self) -> &str {
        "mrxs"
    }

    fn images(&self) -> Vec<ImageInfo> {
        (0..1 + self.s.associated.len()).map(|k| {
            let samples = self.samples(k);
            let role = (k > 0).then(|| self.s.associated[k - 1].name.to_string());
            ImageInfo {
                name: role.clone().unwrap_or_else(|| self.stem.clone()),
                index: vec![("series", k as i64)],
                axes: "tczyx".into(),
                native_axes: if samples > 1 { "czyxs" } else { "czyx" }.into(),
                samples,
                dtype: DType::U8,
                levels: self.levels(k).into_iter().map(|(c, y, x, tile)| LevelInfo {
                    shape: vec![1, c * samples, 1, y, x], tile,
                }).collect(),
                attachment: role.is_some(),
                own_name: role.clone(),
                main_scan: role.is_none(),
                role: role.clone(),
                label: None,
                unreadable: None,
            }
        }).collect()
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        Vec::new()
    }

    /// `_MrxsImage._read_metadata`: the scan's pixel size (µm), its filters as channels.
    fn metadata(&self, image: usize) -> Result<Metadata> {
        let mut md = Metadata::default();
        if image == 0 {
            if let Some(l) = self.s.levels.first() {
                let down = l.downsample;
                for (axis, v) in [('x', l.mpp.0), ('y', l.mpp.1)] {
                    if v != 0.0 {
                        md.pixel_sizes.push((axis, Quantity { value: v * down, unit: "micrometer" }));
                    }
                }
            }
            md.channels = self.s.filters.iter().map(|f| Channel {
                name: Some(f.name.clone()).filter(|n| !n.is_empty()), color: f.color.clone(), ..Default::default()
            }).collect();
        }
        if md.channels.is_empty() {
            md.channels = vec![Channel::default()];
        }
        Ok(md)
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        let samples = self.samples(image);
        let fill: Vec<u8> = if image == 0 && !self.fluorescence() {
            let (r, g, b) = self.s.fill;
            vec![r, g, b]
        } else {
            vec![0; samples]
        };
        fold_read(region, samples, 1, out, |stored, st, buf| {
            // the background first: each pixel's samples the fill colour
            for c in 0..stored[1].1 - stored[1].0 {
                for z in 0..stored[2].1 - stored[2].0 {
                    for y in 0..stored[3].1 - stored[3].0 {
                        for x in 0..stored[4].1 - stored[4].0 {
                            let at = c as i64 * st[1] + z as i64 * st[2] + y as i64 * st[3] + x as i64 * st[4];
                            for (s, v) in fill.iter().enumerate() {
                                buf[(at + s as i64 * st[5]) as usize] = *v;
                            }
                        }
                    }
                }
            }
            if stored[0].0 > 0 {
                return Ok(());
            }
            let r = |a: (usize, usize)| (a.0 as i64, a.1 as i64);
            let region5 = [r(stored[1]), r(stored[2]), r(stored[3]), r(stored[4]), (0, samples as i64)];
            let strides = [st[1], st[2], st[3], st[4], if samples > 1 { st[5] } else { 1 }];
            let rows = mrxs::region_plan(&self.s, image, level, region5, strides)
                .map_err(|e| Error::new(ErrorKind::Malformed, e))?;
            if rows.is_empty() {
                crate::count_decoded(0); // nothing stored there: nothing read
                return Ok(());
            }
            let addr = buf.as_mut_ptr() as usize;
            let flat = engine_rows(&rows, addr, |f| Ok(self.engine_file(cx.engine, f as usize)? as i64))?;
            let kind = engine::Kind::parse(mrxs::codec(&self.s, image, level)).ok_or_else(|| Error::new(
                ErrorKind::Unsupported, "a MIRAX codec the read engine does not decode"))?;
            let codec = engine::Codec { kind, itemsize: 1, samples: 3, ..crate::codec_defaults() };
            let plan = engine::Plan::new(&flat, vec![codec], Vec::new(), (addr, buf.len())).map_err(engine_error)?;
            cx.read_jobs(&plan).map_err(engine_error)?;
            Ok(())
        })
    }

    fn close(&self, engine: &Engine) {
        for (_, id) in self.files.lock().unwrap().drain() {
            engine.cache.lock().unwrap().forget(id);
            engine.files.close(id);
        }
    }
}
