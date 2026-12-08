//! Hamamatsu VMS slides through the Rust API: `micro_reader_formats::vms` (the .vms
//! keys, the grid of JPEGs, their restart offsets and read plans) and the read engine,
//! as micro-reader's Python backend (`backends/vms.py`) drives them.
//!
//! Image 0 is the scan, its levels the grid and the map; image 1 the macro image (an
//! attachment). What no tile covers reads as white (255).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use micro_reader_formats::vms::{self, Vms};

use crate::engine::{self, Engine};
use crate::{engine_error, engine_rows, fold_read, Channel, DType, Error, ErrorKind, FormatFile, ImageInfo,
            LevelInfo, Metadata, Quantity, ReadContext, Result};

pub struct VmsFile {
    v: Vms,
    stem: String,
    /// every file plan rows number: the grid's JPEGs, then the map and the macro image
    paths: Vec<std::path::PathBuf>,
    /// per file its JPEG header patched to one tile (the engine's tables)
    tables: Vec<Vec<u8>>,
    files: Mutex<HashMap<usize, u64>>,
}

impl VmsFile {
    pub fn open(path: &Path) -> Result<Self> {
        let v = vms::open(path)?;
        let stem = path.file_stem().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        let all: Vec<&vms::Jpeg> = v.jpegs.iter().chain(v.map.iter()).chain(v.macro_image.iter()).collect();
        let paths = all.iter().map(|j| j.path.clone()).collect();
        let tables = all.iter().map(|j| j.header.clone()).collect();
        Ok(Self { v, stem, paths, tables, files: Mutex::new(HashMap::new()) })
    }

    /// Per level of image `image`: (rows, columns, tile rows, tile columns).
    fn levels(&self, image: usize) -> Vec<(u64, u64, u64, u64)> {
        let v = &self.v;
        if image == 0 {
            let j0 = &v.jpegs[0];
            let mut levels = vec![(v.height, v.width, j0.tile_h, j0.tile_w)];
            if let Some(m) = &v.map {
                levels.push((m.height, m.width, m.tile_h.min(1024), m.tile_w.min(1024)));
            }
            levels
        } else {
            let m = v.macro_image.as_ref().expect("image 1 is the macro image");
            vec![(m.height, m.width, m.height, m.width)]
        }
    }

    fn engine_file(&self, engine: &Engine, k: usize) -> Result<u64> {
        let mut files = self.files.lock().unwrap();
        if let Some(&id) = files.get(&k) {
            return Ok(id);
        }
        let p = self.paths.get(k).ok_or_else(|| Error::new(ErrorKind::Malformed,
            format!("a VMS read plan names file {k}, which the slide does not list")))?;
        let text = p.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
            format!("{}: the read engine needs a path in Unicode", p.display())))?;
        let id = engine.files.open(text).map_err(|e| Error::new(ErrorKind::Io, format!("{text}: {e}")))?;
        files.insert(k, id);
        Ok(id)
    }
}

impl FormatFile for VmsFile {
    /// `_VmsImage`'s read unit: a tile, every sample.
    fn read_unit(&self, image: usize, level: usize) -> Option<Vec<usize>> {
        crate::tiled_unit(self.images().get(image)?, level)
    }

    /// The grid's JPEGs, the map and the macro image (Python `_member_paths`).
    fn member_files(&self) -> Vec<std::path::PathBuf> {
        self.paths.clone()
    }

    fn format(&self) -> &str {
        "vms"
    }

    fn images(&self) -> Vec<ImageInfo> {
        (0..1 + self.v.macro_image.is_some() as usize).map(|k| {
            let role = (k > 0).then(|| "macro".to_string());
            ImageInfo {
                name: role.clone().unwrap_or_else(|| self.stem.clone()),
                index: vec![("series", k as i64)],
                axes: "tczyx".into(),
                native_axes: "czyxs".into(),
                samples: 3,
                dtype: DType::U8,
                levels: self.levels(k).into_iter().map(|(r, c, tr, tc)| LevelInfo {
                    shape: vec![1, 3, 1, r as usize, c as usize],
                    tile: (tr.min(r) as usize, tc.min(c) as usize),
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

    /// `_VmsImage._read_metadata` at level 0: µm per pixel, x and y.
    fn metadata(&self, image: usize) -> Result<Metadata> {
        let mut md = Metadata { channels: vec![Channel::default()], ..Default::default() };
        if image == 0 {
            for (axis, v) in [('x', self.v.mpp.0), ('y', self.v.mpp.1)] {
                if let Some(v) = v.filter(|v| *v != 0.0) {
                    md.pixel_sizes.push((axis, Quantity { value: v, unit: "micrometer" }));
                }
            }
        }
        Ok(md)
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        fold_read(region, 3, 1, out, |stored, st, buf| {
            // white first: where no tile is
            for z in 0..stored[2].1 - stored[2].0 {
                for y in 0..stored[3].1 - stored[3].0 {
                    for x in 0..stored[4].1 - stored[4].0 {
                        let at = z as i64 * st[2] + y as i64 * st[3] + x as i64 * st[4];
                        for s in 0..3 {
                            buf[(at + s * st[5]) as usize] = 255;
                        }
                    }
                }
            }
            if stored[0].0 > 0 || stored[1].0 > 0 || stored[2].0 > 0 {
                return Ok(());
            }
            let r = |a: (usize, usize)| (a.0 as u64, a.1 as u64);
            let (y, x, s, strides) = (r(stored[3]), r(stored[4]), (0, 3), [st[3], st[4], st[5]]);
            let v = &self.v;
            let rows = match (image, level) {
                (0, 0) => vms::plan(v, y, x, s, strides)?,
                (0, 1) => vms::plan_whole(v.map.as_ref().expect("the map level"), v.jpegs.len(), y, x, s, strides)?,
                (1, 0) => vms::plan_whole(v.macro_image.as_ref().expect("the macro image"),
                                          v.jpegs.len() + v.map.is_some() as usize, y, x, s, strides)?,
                _ => return Err(Error::new(ErrorKind::Malformed, "no such VMS image or level")),
            };
            if rows.is_empty() {
                crate::count_decoded(0); // nothing stored there: nothing read
                return Ok(());
            }
            let addr = buf.as_mut_ptr() as usize;
            let flat = engine_rows(&rows, addr, |f| Ok(self.engine_file(cx.engine, f as usize)? as i64))?;
            let jpeg = engine::Kind::parse("jpeg").expect("the engine reads JPEG");
            let codecs = vec![
                engine::Codec { kind: jpeg, itemsize: 1, samples: 3, jpeg_header: true, ..crate::codec_defaults() },
                engine::Codec { kind: jpeg, itemsize: 1, samples: 3, ..crate::codec_defaults() },
            ];
            let plan = engine::Plan::new(&flat, codecs, self.tables.clone(), (addr, buf.len())).map_err(engine_error)?;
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
