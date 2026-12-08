//! CellH5 through the Rust API: `micro_reader_formats::cellh5` (the positions, their
//! chunks and filters, channels and voxel size in Rust) and the read engine, as
//! micro-reader's Python backend (`backends/cellh5.py`) drives them.
//!
//! One image per position (index `series`), stored c, t, z, y, x and listed over
//! t, c, z, y, x; a chunk never written reads as 0.

use std::path::Path;
use std::sync::Mutex;

use micro_reader_formats::cellh5::{self, CellH5};

use crate::engine::{self, Engine};
use crate::{engine_error, engine_rows, Channel, DType, Error, ErrorKind, FormatFile, ImageInfo, LevelInfo,
            Metadata, Quantity, ReadContext, Result};

pub struct CellH5File {
    m: CellH5,
    dtypes: Vec<Option<DType>>,
    file: Mutex<Option<u64>>,
}

impl CellH5File {
    pub fn open(path: &Path) -> Result<Self> {
        let m = cellh5::open(path)?;
        let dtypes = m.images.iter().map(|im| crate::dtype_of(im.dtype.trim_start_matches(['<', '>', '|', '='])))
            .collect();
        Ok(Self { m, dtypes, file: Mutex::new(None) })
    }

    fn engine_file(&self, engine: &Engine) -> Result<u64> {
        let mut file = self.file.lock().unwrap();
        if let Some(id) = *file {
            return Ok(id);
        }
        let text = self.m.path.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
            format!("{}: the read engine needs a path in Unicode", self.m.path.display())))?;
        let id = engine.files.open(text).map_err(|e| Error::new(ErrorKind::Io, format!("{text}: {e}")))?;
        *file = Some(id);
        Ok(id)
    }
}

impl FormatFile for CellH5File {
    fn format(&self) -> &str {
        "cellh5"
    }

    /// `_CellH5Image.read_unit`: the dataset's chunk, over c, t, z, y, x.
    fn read_unit(&self, image: usize, _level: usize) -> Option<Vec<usize>> {
        Some(self.m.images.get(image)?.chunk.iter().map(|&n| n as usize).collect())
    }

    fn images(&self) -> Vec<ImageInfo> {
        self.m.images.iter().enumerate().map(|(k, im)| {
            let s: Vec<usize> = im.shape.iter().map(|&n| n as usize).collect();
            ImageInfo {
                name: im.name.clone(),
                index: vec![("series", k as i64)],
                axes: "tczyx".into(),
                native_axes: "ctzyx".into(),
                samples: 1,
                dtype: self.dtypes[k].unwrap_or(DType::U8),
                levels: vec![LevelInfo { shape: vec![s[1], s[0], s[2], s[3], s[4]],
                                         tile: (im.chunk[3] as usize, im.chunk[4] as usize) }],
                own_name: Some(im.name.clone()).filter(|n| !n.is_empty()),
                main_scan: false,
                role: None,
                label: None,
                attachment: false,
                unreadable: self.dtypes[k].is_none().then(|| format!(
                    "pixel type {}: not one of the Rust API's types yet", im.dtype)),
            }
        }).collect()
    }

    fn warnings(&self) -> Vec<crate::Warning> {
        Vec::new()
    }

    /// `_CellH5Image._read_metadata`.
    fn metadata(&self, image: usize) -> Result<Metadata> {
        let im = &self.m.images[image];
        let mut md = Metadata::default();
        for (axis, v) in ['x', 'y', 'z'].into_iter().zip(self.m.voxel) {
            if let Some(v) = v.filter(|v| *v != 0.0 && (axis != 'z' || im.shape[2] > 1)) {
                md.pixel_sizes.push((axis, Quantity { value: v, unit: "micrometer" }));
            }
        }
        if let Some(step) = im.time_step.filter(|s| *s != 0.0 && im.shape[1] > 1) {
            md.pixel_sizes.push(('t', Quantity { value: step, unit: "second" }));
        }
        md.channels = (0..im.shape[0] as usize).map(|c| match self.m.channels.get(c) {
            Some(ch) => Channel { name: ch.name.clone(), color: ch.color.clone(), ..Default::default() },
            None => Channel::default(),
        }).collect();
        Ok(md)
    }

    fn read(&self, cx: &ReadContext<'_>, image: usize, _level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        let im = &self.m.images[image];
        let item = im.itemsize as i64;
        // the output's strides along t, c, z, y, x, then the stored order c, t, z, y, x
        let mut st = [0i64; 5];
        let mut s = item;
        for i in (0..5).rev() {
            st[i] = s;
            s *= (region[i].1 - region[i].0) as i64;
        }
        let r = |i: usize| (region[i].0 as u64, region[i].1 as u64);
        let mut masks = Vec::new();
        let rows = cellh5::plan(&self.m, image, [r(1), r(0), r(2), r(3), r(4)], [st[1], st[0], st[2], st[3], st[4]],
                                &mut masks);
        if rows.is_empty() {
            crate::count_decoded(0); // nothing stored there: nothing read
            return Ok(());
        }
        let id = self.engine_file(cx.engine)? as i64;
        let addr = out.as_mut_ptr() as usize;
        let flat = engine_rows(&rows, addr, |_| Ok(id))?;
        let kind = engine::Kind::parse("hdf5").expect("the engine decodes HDF5 chunks");
        let codecs = masks.iter().map(|&mask| {
            let c = engine::Codec { kind, itemsize: im.itemsize, samples: 1, big_endian: im.big_endian,
                                    hdf5: im.filters.clone(), hdf5_mask: mask, ..crate::codec_defaults() };
            c.check().map_err(engine_error).map(|_| c)
        }).collect::<Result<Vec<_>>>()?;
        let plan = engine::Plan::new(&flat, codecs, Vec::new(), (addr, out.len())).map_err(engine_error)?;
        cx.read_jobs(&plan).map_err(engine_error)?;
        Ok(())
    }

    fn close(&self, engine: &Engine) {
        if let Some(id) = self.file.lock().unwrap().take() {
            engine.cache.lock().unwrap().forget(id);
            engine.files.close(id);
        }
    }
}
