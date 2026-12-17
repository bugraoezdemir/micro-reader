//! Images whose planes are 2-D member files or pages of other files (a Micro-Manager
//! acquisition, a MetaMorph `.nd` set, OME companion files, plates of TIFF planes),
//! read through micro-reader-formats' `PlaneSet` and the read engine, as micro-reader's
//! Python `_fileset.PlaneImage` reads them: a plane without a file reads as 0, one
//! missing segments as its member's no-data value. At most twice the set's open-member
//! limit of engine files stay open (`Members.release_files`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use micro_reader_formats::tiff::fileset::PlaneSet;
use micro_reader_formats::tiff::model::Nodata;

use crate::engine::{self, Engine};
use crate::{engine_error, engine_rows, DType, Error, ErrorKind, ReadContext, Result};

/// Planes are read in row bands of about this size (`tiff.RAW_TASK_BYTES`).
const RAW_TASK_BYTES: u64 = micro_reader_formats::tiff::model::RAW_TASK_BYTES;

/// A set file's engine file: (engine number, reads holding it, last use).
type Held = (u64, usize, u64);

pub(crate) struct Planes {
    pub set: Arc<PlaneSet>,
    /// engine files kept open past reads
    keep: usize,
    files: Mutex<(HashMap<usize, Held>, u64)>,
}

/// One value of `dtype` in native byte order.
fn value_bytes(dtype: DType, nodata: Nodata) -> Vec<u8> {
    let v = match nodata {
        Nodata::Int(i) => i as f64,
        Nodata::Float(f) => f,
    };
    match dtype {
        DType::U8 => vec![v as u8],
        DType::I8 => vec![v as i8 as u8],
        DType::U16 => (v as u16).to_ne_bytes().to_vec(),
        DType::I16 => (v as i16).to_ne_bytes().to_vec(),
        DType::U32 => (v as u32).to_ne_bytes().to_vec(),
        DType::I32 => (v as i32).to_ne_bytes().to_vec(),
        DType::U64 => (v as u64).to_ne_bytes().to_vec(),
        DType::I64 => (v as i64).to_ne_bytes().to_vec(),
        DType::F32 => (v as f32).to_ne_bytes().to_vec(),
        DType::F64 => v.to_ne_bytes().to_vec(),
        DType::F16 => vec![0, 0],
        DType::Bool => vec![(v != 0.0) as u8],
        DType::C64 => [(v as f32).to_ne_bytes(), 0f32.to_ne_bytes()].concat(),
        DType::C128 => [v.to_ne_bytes(), 0f64.to_ne_bytes()].concat(),
    }
}

impl Planes {
    /// `File::check_members` of the set's images `images` (`PlaneImage._check_members`):
    /// every member file (and page) they read, once, opened and checked to be one
    /// plane of its image's size and type, on `threads` threads. Returns the number
    /// checked and what is wrong with those that do not fit, in plane order.
    pub fn check_members(&self, images: &[usize], threads: usize) -> Result<(usize, Vec<String>)> {
        use micro_reader_formats::tiff::fileset::At;
        use rayon::prelude::*;
        let mut seen = std::collections::HashSet::new();
        let mut tasks = Vec::new();
        for &k in images {
            for (_, path, at) in self.set.image_planes(k) {
                // a MetaMorph stack is checked once, whole (`check(..., depth=n)`)
                let at = match at {
                    At::Stack(_, n) => At::Stack(0, n),
                    other => other,
                };
                if seen.insert((path.clone(), at)) {
                    tasks.push((k, path, at));
                }
            }
        }
        let check = || tasks.par_iter().map(|(k, path, at)| self.set.check_member(*k, path, *at))
            .collect::<Vec<_>>();
        let found = match rayon::ThreadPoolBuilder::new().num_threads(threads.max(1)).build() {
            Ok(pool) => pool.install(check),
            Err(_) => check(),
        };
        let mut bad = Vec::new();
        for f in found {
            if let Some(text) = f? {
                bad.push(text);
            }
        }
        Ok((tasks.len(), bad))
    }

    /// `set`'s images read with at most `2 * limit` engine files left open.
    pub fn new(set: Arc<PlaneSet>, limit: usize) -> Self {
        Planes { set, keep: 2 * limit.max(1), files: Mutex::new((HashMap::new(), 0)) }
    }

    /// The engine's numbers of the set's `files`, opened if not yet, held for a read.
    ///
    /// A file not open yet is opened outside the set's lock, so reads of other files go
    /// on meanwhile (a plate of ten thousand files opens one for nearly every read); a
    /// read that finds it opened by another meanwhile holds that one and closes its own.
    fn hold(&self, engine: &Engine, files: &[usize]) -> Result<HashMap<usize, u64>> {
        let mut out = HashMap::new();
        let mut missing = Vec::new();
        {
            let mut guard = self.files.lock().unwrap();
            let (open, clock) = &mut *guard;
            for &k in files {
                *clock += 1;
                match open.get_mut(&k) {
                    Some(h) => {
                        h.1 += 1;
                        h.2 = *clock;
                        out.insert(k, h.0);
                    }
                    None => missing.push(k),
                }
            }
        }
        for k in missing {
            let path = self.set.file_path(k).ok_or_else(|| Error::new(ErrorKind::Malformed,
                format!("a plane set's read plan names file {k}, which the set does not list")))?;
            let text = path.to_str().ok_or_else(|| Error::new(ErrorKind::Io,
                format!("{}: the read engine needs a path in Unicode", path.display())))?;
            let id = engine.files.open(text).map_err(|e| Error::new(ErrorKind::Io, format!("{text}: {e}")))?;
            let mut guard = self.files.lock().unwrap();
            let (open, clock) = &mut *guard;
            *clock += 1;
            match open.get_mut(&k) {
                Some(h) => {
                    h.1 += 1;
                    h.2 = *clock;
                    out.insert(k, h.0);
                    drop(guard);
                    engine.files.close(id);
                }
                None => {
                    open.insert(k, (id, 1, *clock));
                    out.insert(k, id);
                }
            }
        }
        Ok(out)
    }

    /// End a read's hold; then close the least recently used files no read holds,
    /// past `keep`.
    fn release(&self, engine: &Engine, files: &[usize]) {
        let mut guard = self.files.lock().unwrap();
        let (open, _) = &mut *guard;
        for k in files {
            if let Some(h) = open.get_mut(k) {
                h.1 = h.1.saturating_sub(1);
            }
        }
        if open.len() <= self.keep {
            return;
        }
        let mut idle: Vec<(u64, usize)> = open.iter().filter(|(_, h)| h.1 == 0).map(|(k, h)| (h.2, *k)).collect();
        idle.sort_unstable();
        let excess = open.len() - self.keep;
        let closing: Vec<u64> = idle.into_iter().take(excess).filter_map(|(_, k)| open.remove(&k)).map(|h| h.0)
            .collect();
        // closed outside the set's lock
        drop(guard);
        for id in closing {
            engine.cache.lock().unwrap().forget(id);
            engine.files.close(id);
        }
    }

    /// `region` over (t, c, z, y, x) of the set's image `k` (`samples` per pixel, of
    /// `dtype`) into `out`, the output's byte `strides` along (t, c, z, y, x, sample).
    /// `out` holds zeros.
    #[allow(clippy::too_many_arguments)]
    pub fn read(&self, cx: &ReadContext<'_>, k: usize, dtype: DType, samples: usize, region: &[(usize, usize)],
                strides: &[i64; 6], out: &mut [u8]) -> Result<()> {
        let mut ranges: Vec<(i64, i64)> = region.iter().map(|&(a, b)| (a as i64, b as i64)).collect();
        let mut st = strides[..5].to_vec();
        if samples > 1 {
            ranges.push((0, samples as i64));
            st.push(strides[5]);
        }
        let plan = self.set.plan(k, &ranges, &st, RAW_TASK_BYTES)?;
        // planes missing segments: their member's no-data value first
        let (nc, nz) = (region[1].1 - region[1].0, region[2].1 - region[2].0);
        let (ny, nx) = (region[3].1 - region[3].0, region[4].1 - region[4].0);
        for &(p, nodata) in &plan.nodata {
            let one = value_bytes(dtype, nodata);
            if one.iter().all(|&b| b == 0) {
                continue;
            }
            let (it, ic, iz) = (p / (nc * nz), p / nz % nc, p % nz);
            let base = it as i64 * strides[0] + ic as i64 * strides[1] + iz as i64 * strides[2];
            for y in 0..ny as i64 {
                for x in 0..nx as i64 {
                    for s in 0..samples as i64 {
                        let at = (base + y * strides[3] + x * strides[4] + s * strides[5]) as usize;
                        out[at..at + one.len()].copy_from_slice(&one);
                    }
                }
            }
        }
        if plan.rows.is_empty() {
            crate::count_decoded(0); // nothing stored there: nothing read
            return Ok(());
        }
        let codecs = plan.codecs.iter().map(crate::tiff::codec).collect::<Result<Vec<_>>>()?;
        let mut files: Vec<usize> = plan.rows.iter().map(|r| r[0] as usize).collect();
        files.sort_unstable();
        files.dedup();
        let numbers = self.hold(cx.engine, &files)?;
        let addr = out.as_mut_ptr() as usize;
        let done = (|| {
            let flat = engine_rows(&plan.rows, addr, |f| Ok(numbers[&(f as usize)] as i64))?;
            let tables = plan.tables.iter().map(|t| t.as_ref().clone()).collect();
            let plan = engine::Plan::new(&flat, codecs, tables, (addr, out.len())).map_err(engine_error)?;
            cx.read_jobs(&plan).map(|_| ()).map_err(engine_error)
        })();
        self.release(cx.engine, &files);
        done
    }

    /// Close every engine file of the set.
    pub fn close(&self, engine: &Engine) {
        for (_, (id, _, _)) in self.files.lock().unwrap().0.drain() {
            engine.cache.lock().unwrap().forget(id);
            engine.files.close(id);
        }
    }
}
