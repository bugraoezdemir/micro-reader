//! Trestle slides through the Rust API: `micro_reader_formats::trestle` (the slide, its
//! levels and read plans in Rust) and the read engine, as micro-reader's Python backend
//! (`backends/trestle.py`) drives them.
//!
//! The slide is one RGB image (index `series` 0) with its levels; a macro image beside
//! it, when the slide has one, is image `series` 1. Tiles overlap: each draws its
//! visible part, in OpenSlide's order, over the slide's background colour (white
//! without one).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use micro_reader_formats::trestle::{self, Trestle};

use crate::engine::{self, Engine};
use crate::{engine_error, engine_rows, fold_read, Channel, DType, Error, ErrorKind, FormatFile, ImageInfo,
            LevelInfo, Metadata, Quantity, ReadContext, Result};

pub struct TrestleFile {
    t: Trestle,
    /// the files plan rows number: the TIFF, then the macro image
    paths: Vec<PathBuf>,
    files: Mutex<HashMap<usize, u64>>,
}

impl TrestleFile {
    pub fn open(path: &Path) -> Result<Self> {
        let t = trestle::open(path)?;
        let mut paths = vec![t.path.clone()];
        paths.extend(t.macro_image.iter().map(|m| m.0.clone()));
        Ok(Self { t, paths, files: Mutex::new(HashMap::new()) })
    }

    fn engine_file(&self, engine: &Engine, k: usize) -> Result<u64> {
        let mut files = self.files.lock().unwrap();
        if let Some(&id) = files.get(&k) {
            return Ok(id);
        }
        let p = self.paths.get(k).ok_or_else(|| Error::new(ErrorKind::Malformed,
            format!("a Trestle read plan names file {k}, which the slide does not list")))?;
        let text = p.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
            format!("{}: the read engine needs a path in Unicode", p.display())))?;
        let id = engine.files.open(text).map_err(|e| Error::new(ErrorKind::Io, format!("{text}: {e}")))?;
        files.insert(k, id);
        Ok(id)
    }

    /// Rows `y`, columns `x` of `level` of image `image` (1: the macro image) into
    /// `out`, the output's byte `strides` along (t, c, z, y, x, sample).
    fn read_stored(&self, cx: &ReadContext<'_>, image: usize, level: usize, region: &[(usize, usize)],
                   strides: &[i64; 6], out: &mut [u8]) -> Result<()> {
        let fill = self.t.background.unwrap_or((255, 255, 255));
        let (ny, nx) = (region[3].1 - region[3].0, region[4].1 - region[4].0);
        for (s, v) in [fill.0, fill.1, fill.2].into_iter().enumerate() {
            for y in 0..ny as i64 {
                for x in 0..nx as i64 {
                    out[(y * strides[3] + x * strides[4] + s as i64 * strides[5]) as usize] = v;
                }
            }
        }
        if region[0].0 > 0 || region[1].0 > 0 || region[2].0 > 0 {
            return Ok(());
        }
        let (y, x) = ((region[3].0 as u64, region[3].1 as u64), (region[4].0 as u64, region[4].1 as u64));
        let st = [strides[3], strides[4], strides[5]];
        let rows = if image > 0 {
            let Some((p, rows_n, cols_n)) = &self.t.macro_image else { return Ok(()) };
            let len = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            let (y1, x1) = (y.1.min(*rows_n), x.1.min(*cols_n));
            if y.0 >= y1 || x.0 >= x1 {
                return Ok(());
            }
            vec![[1, 0, len as i64, 1, -1, *rows_n as i64, *cols_n as i64, y.0 as i64, y1 as i64, x.0 as i64,
                  x1 as i64, 0, 3, 0, st[0], st[1], st[2]]]
        } else {
            trestle::plan(&self.t, level, y, x, (0, 3), st)
        };
        if rows.is_empty() {
            crate::count_decoded(0); // nothing stored there: nothing read
            return Ok(());
        }
        let addr = out.as_mut_ptr() as usize;
        let flat = engine_rows(&rows, addr, |f| Ok(self.engine_file(cx.engine, f as usize)? as i64))?;
        let jpeg = engine::Codec {
            kind: engine::Kind::parse("jpeg").expect("the engine decodes JPEG"), itemsize: 1, samples: 3,
            ..crate::codec_defaults()
        };
        jpeg.check().map_err(engine_error)?;
        let tables = self.t.levels.iter().map(|l| l.tables.clone()).collect();
        let plan = engine::Plan::new(&flat, vec![jpeg.clone(), jpeg], tables, (addr, out.len())).map_err(engine_error)?;
        cx.read_jobs(&plan).map_err(engine_error)?;
        Ok(())
    }
}

impl FormatFile for TrestleFile {
    /// `_TrestleImage`'s read unit: a tile, every sample.
    fn read_unit(&self, image: usize, level: usize) -> Option<Vec<usize>> {
        crate::tiled_unit(self.images().get(image)?, level)
    }

    /// The TIFF and its macro image (Python `_member_paths`).
    fn member_files(&self) -> Vec<PathBuf> {
        self.paths.clone()
    }

    fn format(&self) -> &str {
        "trestle"
    }

    fn images(&self) -> Vec<ImageInfo> {
        let rgb = |rows: u64, cols: u64| vec![1, 3, 1, rows as usize, cols as usize];
        let stem = self.t.path.file_stem().map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        let mut out = vec![ImageInfo {
            name: stem,
            index: vec![("series", 0)],
            axes: "tczyx".into(),
            native_axes: "czyxs".into(),
            samples: 3,
            dtype: DType::U8,
            levels: self.t.levels.iter().map(|l| LevelInfo {
                shape: rgb(l.height, l.width), tile: (l.tile_h as usize, l.tile_w as usize),
            }).collect(),
            own_name: None,
            main_scan: true,
            role: None,
            label: None,
            attachment: false,
            unreadable: None,
        }];
        if let Some((_, rows, cols)) = &self.t.macro_image {
            out.push(ImageInfo {
                name: "macro".into(),
                index: vec![("series", 1)],
                axes: "tczyx".into(),
                native_axes: "czyxs".into(),
                samples: 3,
                dtype: DType::U8,
                levels: vec![LevelInfo { shape: rgb(*rows, *cols), tile: (*rows as usize, *cols as usize) }],
                own_name: Some("macro".into()),
                main_scan: false,
                role: Some("macro".into()),
                label: None,
                attachment: true,
                unreadable: None,
            });
        }
        out
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        Vec::new()
    }

    fn metadata(&self, image: usize) -> Result<Metadata> {
        let mut md = Metadata { channels: vec![Channel::default()], ..Default::default() };
        if image == 0 {
            for (axis, v) in [('x', self.t.mpp.0), ('y', self.t.mpp.1)] {
                if let Some(v) = v.filter(|v| *v != 0.0) {
                    md.pixel_sizes.push((axis, Quantity { value: v, unit: "micrometer" }));
                }
            }
        }
        Ok(md)
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        fold_read(region, 3, 1, out, |stored, strides, buf| self.read_stored(cx, image, level, stored, &strides, buf))
    }

    fn close(&self, engine: &Engine) {
        for (_, id) in self.files.lock().unwrap().drain() {
            engine.cache.lock().unwrap().forget(id);
            engine.files.close(id);
        }
    }
}
