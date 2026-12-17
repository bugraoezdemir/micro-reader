//! The read engine: one call reads, decodes and places every piece of a read plan.
//!
//! A plan is a table of pieces (one row of `NCOL` integers each, columns below) plus
//! the codec specs and byte tables its rows point to.  A piece is a rectangle of one
//! stored segment (a TIFF strip or tile): rows `y0..y1`, columns `x0..x1` and samples
//! `c0..c1` of a segment `seg_rows` x `seg_cols` x `samples`, written to the
//! destination at address `dst` with byte strides (row, column, sample).
//!
//! - Uncompressed segments (`Kind::Raw`) are read in place: only the rows and
//!   columns asked for, straight into the destination when its memory has the
//!   file's layout.
//! - Compressed segments are read whole, decoded once however many pieces of the
//!   call need them (pieces with the same file and offset), predictors undone and
//!   samples brought to native byte order, kept in the cache when small, and each
//!   piece's rectangle copied out.
//!
//! Every destination rectangle is checked to lie inside the output buffer before
//! anything is written.  Pieces write disjoint memory (the plan's promise: they
//! come from slicing one output array), so they run on the threads in any order.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use micro_reader_codecs::decode::{self, EerParams, JpegColour};
use rayon::prelude::*;

use crate::cache::Cache;
use crate::files::{quoted, Files, Source};

pub const FILE: usize = 0;
pub const OFFSET: usize = 1;
pub const COUNT: usize = 2;
pub const CODEC: usize = 3;
pub const TABLE: usize = 4;
pub const SEG_ROWS: usize = 5;
pub const SEG_COLS: usize = 6;
pub const Y0: usize = 7;
pub const Y1: usize = 8;
pub const X0: usize = 9;
pub const X1: usize = 10;
pub const C0: usize = 11;
pub const C1: usize = 12;
pub const DST: usize = 13;
pub const DST_ROW: usize = 14;
pub const DST_COL: usize = 15;
pub const DST_SAMPLE: usize = 16;
pub const NCOL: usize = 17;

/// Uncompressed reads: bytes read at a time when rows are buffered.
const CHUNK_BYTES: usize = 4 << 20;

/// Work below this (bytes read raw, plus 8 x the bytes of segments to decode) runs
/// on the caller's thread: waking the pool's threads costs more than they save.  The
/// Python path reads a request below 8 MB of raw rows as one task.
const SMALL_WORK: usize = 2 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Raw,
    None,
    Lzw,
    Zlib,
    PackBits,
    Zstd,
    Jpeg,
    Jpeg2k,
    WebP,
    Jxl,
    Png,
    Eer,
    /// JPEG XR (CZI slide scans), through jxrlib
    JpegXr,
    /// CZI's zstd with a header (compression 6): the header's first byte is its
    /// length; hi-lo byte packing of 16-bit samples when its flag is set
    ZstdCzi,
    /// an HDF5 chunk through its filter pipeline (`Codec::hdf5`; hdf5_filters.rs)
    Hdf5,
    /// LZMA / xz (TIFF compression 34925)
    Lzma,
    /// CZI's chunked compression (7): a varint header (chunk sizes, method zstd / LZ4,
    /// hi-lo packing), then the chunks back to back
    ChunkedCzi,
}

impl Kind {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "raw" => Self::Raw,
            "none" => Self::None,
            "lzw" => Self::Lzw,
            "zlib" => Self::Zlib,
            "packbits" => Self::PackBits,
            "zstd" => Self::Zstd,
            "jpeg" => Self::Jpeg,
            "jpeg2k" => Self::Jpeg2k,
            "webp" => Self::WebP,
            "jxl" => Self::Jxl,
            "png" => Self::Png,
            "eer" => Self::Eer,
            "jpegxr" => Self::JpegXr,
            "zstd-czi" => Self::ZstdCzi,
            "hdf5" => Self::Hdf5,
            "lzma" => Self::Lzma,
            "chunked-czi" => Self::ChunkedCzi,
            _ => return None,
        })
    }

    /// Codecs that give the stored bytes (the predictor and byte order apply after).
    fn bytes(self) -> bool {
        matches!(self, Self::None | Self::Lzw | Self::Zlib | Self::PackBits | Self::Zstd
                       | Self::ZstdCzi | Self::Hdf5 | Self::Lzma | Self::ChunkedCzi)
    }
}

/// How one layout's segments decode.
#[derive(Clone, Debug)]
pub struct Codec {
    pub kind: Kind,
    /// bytes per sample (1, 2, 4 or 8)
    pub itemsize: usize,
    /// samples per pixel stored together (TIFF contig samples)
    pub samples: usize,
    /// TIFF predictor: 1 none, 2 horizontal, 3 floating point
    pub predictor: u8,
    /// stored samples are big-endian (byte codecs and raw reads; image codecs give
    /// little-endian)
    pub big_endian: bool,
    pub colour: JpegColour,
    /// JPEG: the table is a header the segment follows (NDPI: header + bytes + EOI)
    /// rather than JPEGTables spliced in front of it
    pub jpeg_header: bool,
    /// EER: (skip, horizontal, vertical) bits
    pub eer: (u32, u32, u32),
    /// raw reads: bytes worth skipping between rows rather than issuing one more
    /// read per row
    pub gap: usize,
    /// the segment holds B, G, R(, A) samples (CZI): placed as R, G, B(, A)
    pub bgr: bool,
    /// HDF5: the dataset's filter pipeline, (filter id, parameters) in the order
    /// written, and the chunks' filter mask (bit i: filter i skipped)
    pub hdf5: Vec<(u16, Vec<u32>)>,
    pub hdf5_mask: u32,
    /// byte codecs: samples packed at this many bits (TIFF BitsPerSample below the
    /// sample type's: 1-bit masks, 12-bit cameras, 24-bit in 32), unpacked after
    /// decoding to unsigned native samples; 0: whole samples
    pub bits: u32,
    /// byte codecs: the bits of every stored byte reversed (TIFF FillOrder 2)
    pub reverse_bits: bool,
    /// byte codecs: the stored samples are scaled values, given as float32 measured
    /// values (`itemsize` 4; MD Gel, Workplan MR-18)
    pub scaled: Option<Scaled>,
    /// bytes from one stored row to the next when rows are padded to more than their
    /// pixels (ND2 rows that are no whole number of pixels); 0: rows of whole pixels,
    /// back to back. Raw reads and the codecs giving stored bytes without a predictor.
    pub row_bytes: usize,
    /// image codecs that decode a rectangle alone (JPEG 2000: OpenJPEG decodes the
    /// code-blocks covering it; JPEG XL: jxl-oxide the groups; JPEG with restart
    /// markers: cut at them, `jpeg_restarts`): each piece decodes only its own rows and
    /// columns, in bands of at most this many bytes, never cached -- for every segment
    /// when `stream` is 0 (legacy ND2 frames over the memory budget), else for the
    /// segments over `stream` (CZI subblocks); 0: whole. A JPEG that cannot be cut is
    /// decoded whole.
    pub area: usize,
    /// segments that decode to more than this many bytes are not decoded whole: an
    /// image codec with `area` decodes the piece's rectangle; a byte codec without a
    /// predictor that can be streamed (zlib, LZW, zstd, CZI's zstd without hi-lo
    /// packing, PackBits) decodes the piece's rows from the segment's start, in bands,
    /// never cached (ND2 "lossless" frames and CZI subblocks over the memory budget;
    /// `_stream`); 0: whole
    pub stream: usize,
}

/// Stored integer samples given as float32 measured values, as tifffile's MD Gel
/// transform computes them (in float32): squared then times `scale`, or times `scale`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scaled {
    /// bytes per stored sample (1, 2 or 4) and whether they are signed
    pub stored: usize,
    pub signed: bool,
    /// the stored value is the square root of the measured one (MDFileTag 2)
    pub square: bool,
    pub scale: f64,
}

impl Codec {
    pub fn check(&self) -> Result<(), String> {
        if ![1, 2, 4, 8].contains(&self.itemsize) || self.samples == 0 {
            return Err(format!("codec {:?}: {} samples of {} bytes", self.kind, self.samples,
                               self.itemsize));
        }
        if !matches!(self.predictor, 1..=3)
            || (self.predictor != 1 && !self.kind.bytes()) {
            return Err(format!("codec {:?}: predictor {}", self.kind, self.predictor));
        }
        if self.kind == Kind::Eer {
            let (skip, horz, vert) = self.eer;
            EerParams { height: 1, width: 1, skipbits: skip, horzbits: horz, vertbits: vert,
                        superres: 0, itemsize: self.itemsize }.check()?;
            if self.samples != 1 {
                return Err("codec eer: one sample per pixel".into());
            }
        }
        if self.kind == Kind::Hdf5 {
            if let Some((id, _)) = self.hdf5.iter().find(|(id, p)| !crate::hdf5_filters::supported(*id, p)) {
                return Err(format!("codec hdf5: filter {id} (parameters not decoded by the engine)"));
            }
        }
        if self.bits != 0 {
            if !self.kind.bytes() || self.predictor != 1 {
                return Err(format!("codec {:?}: packed samples need a byte codec without predictor", self.kind));
            }
            decode::unpack_bits_check(self.bits, 1, self.itemsize)?;
        }
        if self.reverse_bits && !self.kind.bytes() {
            return Err(format!("codec {:?}: reversed bits need a byte codec", self.kind));
        }
        if let Some(s) = self.scaled {
            if !self.kind.bytes() || self.kind == Kind::Raw || self.bits != 0 || self.itemsize != 4
                || ![1, 2, 4].contains(&s.stored) {
                return Err(format!("codec {:?}: scaled values need a byte codec, whole stored samples of \
                                    1, 2 or 4 bytes and float32 output", self.kind));
            }
        }
        if self.row_bytes != 0 && (!matches!(self.kind, Kind::Raw | Kind::None | Kind::Zlib | Kind::Zstd
                                                     | Kind::Lzw | Kind::PackBits | Kind::Lzma)
                                    || self.predictor != 1 || self.bits != 0 || self.scaled.is_some()
                                    || !self.row_bytes.is_multiple_of(self.itemsize)) {
            return Err(format!("codec {:?}: padded rows ({} bytes) need raw or byte-codec samples \
                                without predictor, the row a whole number of samples", self.kind, self.row_bytes));
        }
        if self.area != 0 && !(self.kind == Kind::Jpeg2k && self.colour != JpegColour::YCbCr
                               || matches!(self.kind, Kind::Jxl | Kind::Jpeg)) {
            return Err(format!("codec {:?}: area decoding is for JPEG 2000, JPEG XL and JPEG", self.kind));
        }
        if self.bgr && !matches!(self.samples, 3 | 4) {
            return Err(format!("codec {:?}: B, G, R order with {} samples", self.kind,
                               self.samples));
        }
        Ok(())
    }

    /// Bytes from one stored row of `cols` pixels to the next.
    #[inline]
    fn row_len(&self, cols: usize) -> usize {
        if self.row_bytes != 0 { self.row_bytes } else { cols * self.samples * self.itemsize }
    }

    /// The stored sample that destination sample `c` takes.
    #[inline]
    fn stored(&self, c: usize) -> usize {
        if self.bgr && c < 3 { 2 - c } else { c }
    }

    /// Whether stored samples need their bytes reversed to native order.
    fn swap(&self) -> bool {
        self.itemsize > 1 && self.big_endian != cfg!(target_endian = "big")
    }
}

/// One row of the plan, checked.
#[derive(Clone, Copy, Debug)]
struct Piece {
    file: u64,
    offset: u64,
    count: usize,
    codec: usize,
    table: Option<usize>,
    seg_rows: usize,
    seg_cols: usize,
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
    c0: usize,
    c1: usize,
    dst: usize,
    dst_row: usize,
    dst_col: usize,
    dst_sample: usize,
}

fn nonneg(v: i64, what: &str, row: usize) -> Result<usize, String> {
    usize::try_from(v).map_err(|_| format!("read plan row {row}: {what} {v} is negative"))
}

impl Piece {
    fn parse(r: &[i64], row: usize, codecs: &[Codec], tables: usize, out: (usize, usize))
        -> Result<Self, String> {
        let n = |c: usize, what: &str| nonneg(r[c], what, row);
        let table = if r[TABLE] < 0 { None } else { Some(n(TABLE, "table")?) };
        let p = Piece {
            file: n(FILE, "file")? as u64, offset: n(OFFSET, "offset")? as u64,
            count: n(COUNT, "count")?, codec: n(CODEC, "codec")?, table,
            seg_rows: n(SEG_ROWS, "segment rows")?, seg_cols: n(SEG_COLS, "segment columns")?,
            y0: n(Y0, "y0")?, y1: n(Y1, "y1")?, x0: n(X0, "x0")?, x1: n(X1, "x1")?,
            c0: n(C0, "c0")?, c1: n(C1, "c1")?, dst: n(DST, "destination")?,
            dst_row: n(DST_ROW, "row stride")?, dst_col: n(DST_COL, "column stride")?,
            dst_sample: n(DST_SAMPLE, "sample stride")?,
        };
        let codec = codecs.get(p.codec)
            .ok_or_else(|| format!("read plan row {row}: no codec {}", p.codec))?;
        if p.table.is_some_and(|t| t >= tables) {
            return Err(format!("read plan row {row}: no table {}", r[TABLE]));
        }
        let rows_ok = codec.kind == Kind::Raw || p.y1 <= p.seg_rows;
        if codec.row_bytes != 0 && codec.row_bytes < p.seg_cols * codec.samples * codec.itemsize {
            return Err(format!("read plan row {row}: rows of {} bytes cannot hold {} pixels of {} bytes",
                               codec.row_bytes, p.seg_cols, codec.samples * codec.itemsize));
        }
        if p.y0 >= p.y1 || p.x0 >= p.x1 || p.c0 >= p.c1 || !rows_ok || p.x1 > p.seg_cols
            || p.c1 > codec.samples {
            return Err(format!("read plan row {row}: rectangle rows {}..{}, columns {}..{}, \
                                samples {}..{} outside its {} x {} x {} segment",
                               p.y0, p.y1, p.x0, p.x1, p.c0, p.c1, p.seg_rows, p.seg_cols,
                               codec.samples));
        }
        // the last byte written, from the strides: inside the output buffer
        let last = (p.y1 - p.y0 - 1).checked_mul(p.dst_row)
            .and_then(|a| (p.x1 - p.x0 - 1).checked_mul(p.dst_col).and_then(|b| a.checked_add(b)))
            .and_then(|a| (p.c1 - p.c0 - 1).checked_mul(p.dst_sample).and_then(|b| a.checked_add(b)))
            .and_then(|a| a.checked_add(codec.itemsize))
            .and_then(|a| a.checked_add(p.dst));
        match last {
            Some(end) if p.dst >= out.0 && end <= out.0 + out.1 => {}
            _ => return Err(format!("read plan row {row}: destination outside the output buffer")),
        }
        // the stride of an axis of one element is never stepped (numpy gives such axes
        // any stride, often 0): set it to what a contiguous layout has, so the fast
        // paths see contiguous memory as contiguous
        let mut p = p;
        if p.c1 - p.c0 == 1 {
            p.dst_sample = codec.itemsize;
        }
        if p.x1 - p.x0 == 1 {
            p.dst_col = (p.c1 - p.c0) * p.dst_sample;
        }
        if p.y1 - p.y0 == 1 {
            p.dst_row = (p.x1 - p.x0) * p.dst_col;
        }
        Ok(p)
    }

    fn rows(&self) -> usize {
        self.y1 - self.y0
    }
}

/// The engine: its files, its decoded-segment cache, and thread pools by size.
pub struct Engine {
    pub files: Files,
    pub cache: Mutex<Cache>,
    /// the process the pools were made in, and the pools by size
    pools: Mutex<(u32, HashMap<usize, Arc<rayon::ThreadPool>>)>,
}

/// What one call reads: checked pieces and what they point to.
pub struct Plan {
    pieces: Vec<Piece>,
    codecs: Vec<Codec>,
    tables: Vec<Vec<u8>>,
}

impl Plan {
    /// `rows`: the plan table, `NCOL` integers per piece; `out`: (address, length)
    /// of the output buffer every destination must lie in.
    pub fn new(rows: &[i64], codecs: Vec<Codec>, tables: Vec<Vec<u8>>, out: (usize, usize))
        -> Result<Self, String> {
        if !rows.len().is_multiple_of(NCOL) {
            return Err(format!("read plan: {} integers, not rows of {NCOL}", rows.len()));
        }
        for c in &codecs {
            c.check()?;
        }
        let pieces = rows.as_chunks::<NCOL>().0.iter().enumerate()
            .map(|(i, r)| Piece::parse(r, i, &codecs, tables.len(), out))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { pieces, codecs, tables })
    }
}

/// A unit of work: an uncompressed piece, or a segment and every piece it feeds.
enum Job {
    /// uncompressed pieces that read the same rows of one file (an ND2 frame's
    /// samples placed in another order): the rows read once for all of them
    Raw(Vec<usize>),
    Segment(Vec<usize>),
    /// a piece decoded alone, its rectangle only (`Codec::area`)
    Area(usize),
    /// a piece decoded alone as a stream, its rows only (`Codec::stream`)
    Stream(usize),
}

impl Engine {
    pub fn new(cache_limit: usize, item_limit: usize) -> Self {
        Self { files: Files::default(), cache: Mutex::new(Cache::new(cache_limit, item_limit)),
               pools: Mutex::new((std::process::id(), HashMap::new())) }
    }

    /// The pool of `threads` threads, made on first use in this process. A forked child
    /// (`multiprocessing`'s "fork") has its parent's engine, but not the threads of its
    /// pools: a read on one would wait for them forever (issue #40, point 4). The child
    /// makes its own pools, and leaves its parent's alone: dropping one would wake threads
    /// that are not there. The files stay: they are read at an offset (`pread`), not from
    /// a shared position.
    pub(crate) fn pool(&self, threads: usize) -> Result<Arc<rayon::ThreadPool>, String> {
        let mut guard = self.pools.lock().unwrap_or_else(|p| p.into_inner());
        let (made_in, pools) = &mut *guard;
        let pid = std::process::id();
        if *made_in != pid {
            pools.drain().for_each(std::mem::forget);
            *made_in = pid;
        }
        if let Some(p) = pools.get(&threads) {
            return Ok(p.clone());
        }
        let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(threads)
            .thread_name(|i| format!("micro-reader-core-{i}")).build()
            .map_err(|e| format!("read engine: no thread pool: {e}"))?);
        pools.insert(threads, pool.clone());
        Ok(pool)
    }

    /// Run `plan` on `threads` threads (1: on the caller's); returns, per job, the
    /// job's first piece and the samples it read or decoded (a segment several
    /// pieces need counts once, on its first piece).
    pub fn read_jobs(&self, plan: &Plan, threads: usize) -> Result<Vec<(usize, usize)>, String> {
        // the files, looked up once
        let mut sources: HashMap<u64, Arc<Source>> = HashMap::new();
        for p in &plan.pieces {
            if let std::collections::hash_map::Entry::Vacant(e) = sources.entry(p.file) {
                let s = self.files.get(p.file)
                    .ok_or_else(|| format!("read engine: file {} is not open", p.file))?;
                e.insert(s);
            }
        }
        // pieces of one segment are one job: decoded once
        let mut jobs: Vec<Job> = Vec::new();
        let mut at: HashMap<(u64, u64), usize> = HashMap::new();
        // a raw piece: file, offset, codec and its y / x box
        type RawKey = (u64, u64, usize, usize, usize, usize, usize);
        let mut raw_at: HashMap<RawKey, usize> = HashMap::new();
        for (i, p) in plan.pieces.iter().enumerate() {
            if plan.codecs[p.codec].kind == Kind::Raw {
                match raw_at.entry((p.file, p.offset, p.codec, p.y0, p.y1, p.x0, p.x1)) {
                    std::collections::hash_map::Entry::Occupied(e) => {
                        if let Job::Raw(v) = &mut jobs[*e.get()] {
                            v.push(i)
                        }
                    }
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(jobs.len());
                        jobs.push(Job::Raw(vec![i]));
                    }
                }
                continue;
            }
            let c = &plan.codecs[p.codec];
            let over = c.stream != 0 && p.seg_rows * c.row_len(p.seg_cols) > c.stream;
            if c.area != 0 && (c.stream == 0 || over) {
                jobs.push(Job::Area(i));
                continue;
            }
            if over {
                jobs.push(Job::Stream(i));
                continue;
            }
            match at.get(&(p.file, p.offset)) {
                Some(&j) => {
                    if let Job::Segment(v) = &mut jobs[j] {
                        v.push(i)
                    }
                }
                None => {
                    at.insert((p.file, p.offset), jobs.len());
                    jobs.push(Job::Segment(vec![i]));
                }
            }
        }
        let run = |job: &Job| -> Result<usize, String> {
            match job {
                Job::Raw(v) => {
                    let ps: Vec<&Piece> = v.iter().map(|&i| &plan.pieces[i]).collect();
                    raw(&sources[&ps[0].file], &ps, &plan.codecs[ps[0].codec])
                }
                Job::Segment(v) => self.segment(plan, &sources, v),
                // a piece that cannot be decoded alone: its segment decoded whole
                Job::Area(i) => {
                    let p = &plan.pieces[*i];
                    match area(&sources[&p.file], p, &plan.codecs[p.codec])? {
                        Some(n) => Ok(n),
                        None => self.segment(plan, &sources, &[*i]),
                    }
                }
                Job::Stream(i) => {
                    let p = &plan.pieces[*i];
                    match streamed(&sources[&p.file], p, &plan.codecs[p.codec])? {
                        Some(n) => Ok(n),
                        None => self.segment(plan, &sources, &[*i]),
                    }
                }
            }
        };
        let counted = |job: &Job| -> Result<(usize, usize), String> {
            let first = match job {
                Job::Area(i) | Job::Stream(i) => *i,
                Job::Raw(v) | Job::Segment(v) => v[0],
            };
            // a raw job's read buffer (segments reserve in `segment`, after the cache)
            let _hold = match job {
                Job::Raw(_) => Some(crate::memory::reserve(CHUNK_BYTES, "a raw read buffer of the read engine")
                    .map_err(|e| e.message)?),
                _ => None,
            };
            run(job).map(|n| (first, n))
        };
        let work: usize = jobs.iter().map(|job| match job {
            Job::Raw(v) => {
                let p = &plan.pieces[v[0]];
                let c = &plan.codecs[p.codec];
                p.rows() * (p.x1 - p.x0) * c.samples * c.itemsize
            }
            Job::Area(i) | Job::Stream(i) => {
                let p = &plan.pieces[*i];
                let c = &plan.codecs[p.codec];
                p.rows() * (p.x1 - p.x0) * c.samples * c.itemsize
            }
            Job::Segment(v) => {
                let p = &plan.pieces[v[0]];
                let c = &plan.codecs[p.codec];
                8 * p.seg_rows * p.seg_cols * c.samples * c.itemsize
            }
        }).sum();
        // the memory budget: each job reserves what it decodes while it decodes it (a
        // segment and its compressed bytes, a raw read buffer; streamed and area jobs
        // their bands), never more. A hold for the whole batch, taken on this thread
        // before the pool runs the jobs, could deadlock: while this thread waits for the
        // pool it may run other parallel work (rayon steals), and that work could wait
        // for a thread that waits for the room this hold keeps (a viewer's concurrent
        // overview reads of a Columbus plate hung so, 2026-12-15)
        if threads <= 1 || jobs.len() < 2 || work < SMALL_WORK {
            return jobs.iter().map(counted).collect();
        }
        self.pool(threads)?.install(|| jobs.par_iter().map(counted).collect())
    }

    /// Decode (or take from the cache) the segment of pieces `v`, copy each out.
    fn segment(&self, plan: &Plan, sources: &HashMap<u64, Arc<Source>>, v: &[usize])
        -> Result<usize, String> {
        let first = &plan.pieces[v[0]];
        let codec = &plan.codecs[first.codec];
        let source = &sources[&first.file];
        let key = (first.file, first.offset);
        let need = first.seg_rows * codec.row_len(first.seg_cols);
        let (cached, keep) = {
            let mut cache = self.cache.lock().unwrap();
            (cache.get(key), need <= cache.item_limit && need <= cache.room())
        };
        if let Some(seg) = cached {
            if seg.len() != need {
                // a cached segment decoded for a plan that saw another shape
                return Err(format!("read engine: segment at byte {} of {} holds {} bytes, the plan expects {need}", first.offset,
                                   quoted(&source.path), seg.len()));
            }
            for &i in v {
                place(&seg, &plan.pieces[i], codec);
            }
            return Ok(0);
        }
        // decoded whole: refused when it cannot fit the memory budget (the streamed and
        // area paths, which need not decode it whole, came first)
        if !crate::memory::fits(need) {
            let how = if codec.kind == Kind::Jpeg { " that cannot be cut at restart markers" } else { "" };
            return Err(crate::memory::too_large(&format!("a segment at byte {} of {}{how}", first.offset,
                                                         quoted(&source.path)), need).message);
        }
        // this segment and its compressed bytes, reserved while they are decoded (on the
        // thread that decodes them: nothing else runs on it meanwhile)
        let bytes = if crate::memory::fits(need + first.count) { need + first.count } else { need };
        let _hold = crate::memory::reserve(bytes, &format!("a segment at byte {} of {}", first.offset, quoted(&source.path)))
            .map_err(|e| e.message)?;
        let table = first.table.map(|t| plan.tables[t].as_slice());
        SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let (data, spare) = &mut *scratch;
            let result = if v.len() == 1 && whole_segment(first, codec) {
                // the destination has the segment's layout: decoded straight into it
                // (no buffer, no copy), then copied into the cache if it keeps it.
                // SAFETY: Piece::parse checked the rectangle lies in the output buffer;
                // with these strides it is `need` contiguous bytes, and the plan's other
                // pieces write elsewhere
                let dst = unsafe { std::slice::from_raw_parts_mut(first.dst as *mut u8, need) };
                if !fills_whole(codec.kind) {
                    dst.fill(0);
                }
                decode_into(source, first, codec, table, data, dst).map(|()| {
                    if keep {
                        self.cache.lock().unwrap().put(key, Arc::new(dst.to_vec()));
                    }
                })
            } else if keep {
                // decoded into its own memory, which the cache keeps
                let mut seg = Vec::new();
                decode_segment(source, first, codec, table, data, &mut seg).map(|()| {
                    for &i in v {
                        place(&seg, &plan.pieces[i], codec);
                    }
                    self.cache.lock().unwrap().put(key, Arc::new(seg));
                })
            } else {
                // not kept: this thread's buffer, reused (no fresh pages per segment)
                decode_segment(source, first, codec, table, data, spare).map(|()| {
                    for &i in v {
                        place(spare, &plan.pieces[i], codec);
                    }
                })
            };
            for buf in [data, spare] {
                if buf.capacity() > SCRATCH_KEEP {
                    *buf = Vec::new();               // a rare large segment: not held on to
                }
            }
            result.map(|()| first.seg_rows * first.seg_cols * codec.samples)
        })
    }
}

/// Bytes of scratch memory a thread keeps between segments.
const SCRATCH_KEEP: usize = 4 << 20;

thread_local! {
    /// (compressed bytes, decoded segment not cached) of the thread's current segment
    static SCRATCH: std::cell::RefCell<(Vec<u8>, Vec<u8>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// Whether piece `p` is its whole segment and its destination has the decoded
/// segment's layout (rows of whole pixels, back to back): the segment can be
/// decoded straight into it.
fn whole_segment(p: &Piece, codec: &Codec) -> bool {
    let px = codec.samples * codec.itemsize;
    codec.row_len(p.seg_cols) == p.seg_cols * px
        && p.y0 == 0 && p.y1 == p.seg_rows && p.x0 == 0 && p.x1 == p.seg_cols && p.c0 == 0
        && p.c1 == codec.samples && !codec.bgr && p.dst_sample == codec.itemsize
        && p.dst_col == px && p.dst_row == p.seg_cols * px
}

/// Whether the decoder of `kind` writes every byte of the segment or fails: zstd
/// checks its length; libjpeg writes every scanline, a truncated stream included;
/// jxrlib copies the whole rectangle or errs.  The others may stop short, and a
/// short segment must read as zeros (not as what the memory held before).
fn fills_whole(kind: Kind) -> bool {
    matches!(kind, Kind::Zstd | Kind::ZstdCzi | Kind::Jpeg | Kind::JpegXr | Kind::Hdf5 | Kind::ChunkedCzi)
}

/// Read `p.count` bytes of a segment and decode them to native-order samples,
/// `seg_rows` x `seg_cols` x `samples`, into `seg` (sized here).
fn decode_segment(source: &Source, p: &Piece, codec: &Codec, table: Option<&[u8]>,
                  data: &mut Vec<u8>, seg: &mut Vec<u8>) -> Result<(), String> {
    if !fills_whole(codec.kind) {
        seg.clear();
    }
    seg.resize(p.seg_rows * codec.row_len(p.seg_cols), 0);
    decode_into(source, p, codec, table, data, seg)
}

/// [`decode_segment`] into `seg`, exactly the segment's size (zeros first where
/// the decoder may stop short: [`fills_whole`]).
fn decode_into(source: &Source, p: &Piece, codec: &Codec, table: Option<&[u8]>,
               data: &mut Vec<u8>, seg: &mut [u8]) -> Result<(), String> {
    if let Some(s) = codec.scaled {
        // the stored samples decoded, then given as the measured values
        let stored_codec = Codec { itemsize: s.stored, scaled: None, ..codec.clone() };
        let mut stored = vec![0u8; seg.len() / 4 * s.stored];
        decode_into(source, p, &stored_codec, table, data, &mut stored)?;
        scale_values(&stored, s, seg);
        return Ok(());
    }
    data.clear();
    data.resize(p.count, 0);
    if !source.read_exact_at(data, p.offset).map_err(|e| io_error(source, p.offset, e))? {
        return Err(source.ends_early(p.offset));
    }
    if codec.reverse_bits {
        for b in data.iter_mut() {
            *b = b.reverse_bits();
        }
    }
    let data: &[u8] = data;
    let (rows, cols, ns, item) = (p.seg_rows, p.seg_cols, codec.samples, codec.itemsize);
    let corrupt = |e: String| format!("{}: segment at byte {}: {e}", quoted(&source.path), p.offset);
    let check = |got: (usize, usize, usize)| -> Result<(), String> {
        if got != (cols, rows, ns) {
            return Err(format!("{}: segment at byte {} decodes to {} x {} x {}, the TIFF tags \
                                say {rows} x {cols} x {ns}", quoted(&source.path), p.offset,
                               got.1, got.0, got.2));
        }
        Ok(())
    };
    if codec.bits != 0 {
        return decode_packed(data, codec, rows, cols, seg, &corrupt);
    }
    match codec.kind {
        Kind::Raw => unreachable!("raw pieces are read in place"),
        Kind::None => {
            let n = data.len().min(seg.len());
            seg[..n].copy_from_slice(&data[..n]);
        }
        Kind::Zstd => {
            let n = decode::zstd(data, seg).map_err(|e| corrupt(format!("corrupt zstd data: {e}")))?;
            if n != seg.len() {
                return Err(corrupt(format!("zstd data decodes to {n} bytes, expected {}", seg.len())));
            }
        }
        // a short segment (LZW without EOI, ...) leaves zeros, as TIFF readers do
        Kind::Lzw => {
            decode::lzw(data, seg).map_err(|e| corrupt(format!("corrupt LZW data: {e}")))?;
        }
        Kind::Zlib => {
            decode::zlib(data, seg).map_err(|e| corrupt(format!("corrupt deflate data: {e}")))?;
        }
        Kind::PackBits => {
            decode::packbits(data, seg).map_err(|e| corrupt(format!("corrupt PackBits data: {e}")))?;
        }
        Kind::Jpeg => {
            let joined;
            let data = match table {
                Some(header) if codec.jpeg_header => {
                    joined = [header, data, b"\xff\xd9"].concat();
                    &joined[..]
                }
                // abbreviated stream: JPEGTables without their EOI, the segment without its SOI
                Some(tables) if tables.len() >= 2 && data.len() >= 2 => {
                    joined = [&tables[..tables.len() - 2], &data[2..]].concat();
                    &joined[..]
                }
                _ => data,
            };
            let (w, h, n, _) = decode::jpeg(data, seg, codec.colour)
                .map_err(|e| corrupt(format!("corrupt JPEG data: {e}")))?;
            check((w, h, n))?;
        }
        Kind::Jpeg2k => {
            // "ycbcr": Y, Cb, Cr without a colour transform the codestream would name (DICOM)
            let (w, h, n, _, _) = if codec.colour == JpegColour::YCbCr {
                decode::jpeg2k_ycbcr(data, seg)
            } else {
                decode::jpeg2k(data, seg)
            }.map_err(corrupt)?;
            check((w, h, n))?;
        }
        Kind::WebP => {
            let (w, h, n, _) = decode::webp(data, seg).map_err(corrupt)?;
            check((w, h, n))?;
        }
        Kind::Jxl => {
            let (w, h, n, _) = decode::jxl(data, seg).map_err(corrupt)?;
            check((w, h, n))?;
        }
        Kind::Png => {
            let (w, h, n, _) = decode::png(data, seg).map_err(corrupt)?;
            check((w, h, n))?;
        }
        Kind::Eer => {
            let (skipbits, horzbits, vertbits) = codec.eer;
            decode::eer(data, seg, EerParams { height: rows, width: cols, skipbits,
                                                       horzbits, vertbits, superres: 0,
                                                       itemsize: item })
                .map_err(|e| corrupt(format!("corrupt EER data: {e}")))?;
        }
        Kind::ZstdCzi => {
            // header: its length, then (from 3 bytes on) chunk 1 = preprocessing,
            // whose bit 0 is hi-lo byte packing (all low bytes, then all high bytes)
            let header = *data.first().ok_or_else(|| corrupt("empty zstd subblock".into()))?
                as usize;
            if header > data.len() {
                return Err(corrupt(format!("zstd header of {header} bytes in {}", data.len())));
            }
            let hilo = header >= 3 && data[1] == 1 && data[2] & 1 == 1;
            let body = &data[header..];
            let zstd = |out: &mut [u8]| -> Result<(), String> {
                let n = decode::zstd(body, out)
                    .map_err(|e| corrupt(format!("corrupt zstd data: {e}")))?;
                if n != out.len() {
                    return Err(corrupt(format!("zstd data decodes to {n} bytes, expected {}",
                                               out.len())));
                }
                Ok(())
            };
            if hilo && item == 2 {
                let mut packed = vec![0u8; seg.len()];
                zstd(&mut packed)?;
                let half = seg.len() / 2;
                let (lo, hi) = packed.split_at(half);
                for ((v, &l), &h) in seg.as_chunks_mut::<2>().0.iter_mut().zip(lo).zip(hi) {
                    *v = [l, h];
                }
            } else {
                zstd(seg)?;
            }
        }
        Kind::JpegXr => {
            jpegxr(data, seg, codec, ns, item, &corrupt, &check)?;
        }
        Kind::ChunkedCzi => chunked_czi(data, seg, item).map_err(corrupt)?,
        Kind::Hdf5 => {
            let out = crate::hdf5_filters::decode(&codec.hdf5, data, codec.hdf5_mask, item, seg.len())
                .map_err(corrupt)?;
            seg.copy_from_slice(&out);
        }
        // a short stream leaves zeros, as for LZW
        Kind::Lzma => {
            decode::lzma(data, seg).map_err(|e| corrupt(format!("corrupt LZMA data: {e}")))?;
        }
    }
    if codec.kind.bytes() {
        match codec.predictor {
            3 => floating_point_predictor(seg, rows, cols, ns, item),
            2 => {
                if codec.swap() {
                    swap_bytes(seg, item);
                }
                horizontal_predictor(seg, rows, cols, ns, item);
            }
            _ => {
                if codec.swap() {
                    swap_bytes(seg, item);
                }
            }
        }
    } else if item > 1 && cfg!(target_endian = "big") {
        swap_bytes(seg, item);                   // image codecs write little-endian
    }
    Ok(())
}

/// A CZI subblock of chunked compression (7; Zeiss, "Chunked compression", experimental
/// in libCZI): varint header fields {1: compressed sizes, 2: method 0 zstd / 1 LZ4, 3:
/// decompressed sizes ([C]: every chunk C bytes; [C, L]: all C but the last, L; or one per
/// chunk), 4: preprocessing 1 = hi-lo byte packing}, then the chunks back to back.
fn chunked_czi(data: &[u8], seg: &mut [u8], item: usize) -> Result<(), String> {
    fn varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
        let (mut value, mut shift) = (0u64, 0u32);
        loop {
            let byte = *buf.get(*pos).ok_or("chunked subblock header ends early")?;
            *pos += 1;
            if shift < 64 {
                value |= ((byte & 0x7f) as u64) << shift;
            }
            if byte & 0x80 == 0 {
                return Ok(value);
            }
            shift += 7;
        }
    }
    let mut pos = 0;
    let mut fields: Vec<(u64, &[u8])> = Vec::new();
    loop {
        let kind = varint(data, &mut pos)?;
        if kind == 0 {
            break;
        }
        let length = varint(data, &mut pos)? as usize;
        let body = data.get(pos..pos + length).ok_or("chunked subblock header ends early")?;
        match fields.iter_mut().find(|(k, _)| *k == kind) {
            Some(f) => f.1 = body,
            None => fields.push((kind, body)),
        }
        pos += length;
    }
    let field = |k: u64| fields.iter().find(|(f, _)| *f == k).map(|(_, v)| *v);
    let (Some(f1), Some(f3)) = (field(1), field(3)) else {
        return Err("chunked subblock without chunk sizes".into());
    };
    let list = |b: &[u8]| -> Result<Vec<u64>, String> {
        let (mut out, mut p) = (Vec::new(), 0);
        while p < b.len() {
            out.push(varint(b, &mut p)?);
        }
        Ok(out)
    };
    let compressed = list(f1)?;
    let sizes = list(f3)?;
    let mut decompressed = vec![*sizes.first().unwrap_or(&0); compressed.len()];
    if sizes.len() == 2 {
        if let Some(last) = decompressed.last_mut() {
            *last = sizes[1];
        }
    } else if sizes.len() != 1 && sizes.len() != compressed.len() {
        return Err(format!("chunked sizes {sizes:?}"));
    } else if sizes.len() == compressed.len() {
        decompressed = sizes.clone();
    }
    let method = field(2).and_then(|b| b.first().copied()).unwrap_or(0);
    if method > 1 {
        return Err(format!("chunked method {method}"));
    }
    let hilo = field(4).and_then(|b| b.first().copied()) == Some(1);
    let total: u64 = decompressed.iter().sum();
    if total != seg.len() as u64 {
        return Err(format!("chunked data decodes to {total} bytes, expected {}", seg.len()));
    }
    let body = &data[pos..];
    let decode = |out: &mut [u8]| -> Result<(), String> {
        let (mut src, mut dst) = (0usize, 0usize);
        for (&c, &d) in compressed.iter().zip(&decompressed) {
            let chunk = body.get(src..src + c as usize).ok_or("chunked data ends early")?;
            let target = &mut out[dst..dst + d as usize];
            if method == 0 {
                decode::zstd(chunk, target).map_err(|e| format!("corrupt zstd data: {e}"))?;
            } else {
                decode::lz4_block(chunk, target).map_err(|e| format!("corrupt LZ4 data: {e}"))?;
            }
            src += c as usize;
            dst += d as usize;
        }
        Ok(())
    };
    if hilo && item == 2 {
        let mut packed = vec![0u8; seg.len()];
        decode(&mut packed)?;
        let half = seg.len() / 2;
        let (lo, hi) = packed.split_at(half);
        for ((v, &l), &h) in seg.as_chunks_mut::<2>().0.iter_mut().zip(lo).zip(hi) {
            *v = [l, h];
        }
        Ok(())
    } else {
        decode(seg)
    }
}

/// Native stored samples -> float32 measured values (tifffile's transform: the value as
/// float32, squared, times the scale as float32).
fn scale_values(stored: &[u8], s: Scaled, out: &mut [u8]) {
    let scale = s.scale as f32;
    let value = |b: &[u8]| -> f32 {
        match (s.stored, s.signed) {
            (1, false) => b[0] as f32,
            (1, true) => b[0] as i8 as f32,
            (2, false) => u16::from_ne_bytes([b[0], b[1]]) as f32,
            (2, true) => i16::from_ne_bytes([b[0], b[1]]) as f32,
            (4, false) => u32::from_ne_bytes([b[0], b[1], b[2], b[3]]) as f32,
            _ => i32::from_ne_bytes([b[0], b[1], b[2], b[3]]) as f32,
        }
    };
    for (src, dst) in stored.chunks_exact(s.stored).zip(out.as_chunks_mut::<4>().0.iter_mut()) {
        let v = value(src);
        let m = if s.square { v * v * scale } else { v * scale };
        dst.copy_from_slice(&m.to_ne_bytes());
    }
}

/// A segment of packed samples (`Codec::bits`): its bytes decoded by the byte codec,
/// rows starting on a byte boundary, then unpacked to native unsigned samples as
/// micro-reader's TIFF reader unpacks them -- whole bytes of a little-endian file
/// (24-bit) assembled little-endian, anything else as one bit stream, most
/// significant bit first. A stream that decodes short leaves zeros.
fn decode_packed(data: &[u8], codec: &Codec, rows: usize, cols: usize, seg: &mut [u8],
                 corrupt: &dyn Fn(String) -> String) -> Result<(), String> {
    let (ns, item, bits) = (codec.samples, codec.itemsize, codec.bits as usize);
    let runlen = cols * ns;
    let run_bytes = (runlen * bits).div_ceil(8);
    let mut packed = vec![0u8; rows * run_bytes];
    match codec.kind {
        Kind::None => {
            let n = data.len().min(packed.len());
            packed[..n].copy_from_slice(&data[..n]);
        }
        Kind::Lzw => {
            decode::lzw(data, &mut packed).map_err(|e| corrupt(format!("corrupt LZW data: {e}")))?;
        }
        Kind::Zlib => {
            decode::zlib(data, &mut packed).map_err(|e| corrupt(format!("corrupt deflate data: {e}")))?;
        }
        Kind::PackBits => {
            decode::packbits(data, &mut packed).map_err(|e| corrupt(format!("corrupt PackBits data: {e}")))?;
        }
        Kind::Zstd => {
            decode::zstd(data, &mut packed).map_err(|e| corrupt(format!("corrupt zstd data: {e}")))?;
        }
        Kind::Lzma => {
            decode::lzma(data, &mut packed).map_err(|e| corrupt(format!("corrupt LZMA data: {e}")))?;
        }
        other => return Err(corrupt(format!("packed samples with {other:?}"))),
    }
    if bits % 8 == 0 && !codec.big_endian {
        let nb = bits / 8;
        for r in 0..rows {
            let src = &packed[r * run_bytes..(r + 1) * run_bytes];
            let dst = &mut seg[r * runlen * item..(r + 1) * runlen * item];
            for k in 0..runlen {
                let mut v = 0u32;
                for b in 0..nb {
                    v |= (src[k * nb + b] as u32) << (8 * b);
                }
                dst[k * item..(k + 1) * item].copy_from_slice(&v.to_le_bytes()[..item]);
            }
        }
    } else {
        decode::unpack_bits(&packed, seg, codec.bits, runlen, item).map_err(corrupt)?;
    }
    if item > 1 && cfg!(target_endian = "big") {
        swap_bytes(seg, item);                   // unpacked little-endian
    }
    Ok(())
}

/// A JPEG XR segment through jxrlib.  With `codec.bgr` the samples end up B, G,
/// R(, A) as stored (8-bit Zeiss tiles decode that way without a conversion pass;
/// others come out R, G, B and are swapped here).
#[cfg(feature = "jxrlib")]
fn jpegxr(data: &[u8], seg: &mut [u8], codec: &Codec, ns: usize, item: usize,
          corrupt: &dyn Fn(String) -> String,
          check: &dyn Fn((usize, usize, usize)) -> Result<(), String>) -> Result<(), String> {
    let (w, h, n, bytes, _kind, order) = decode::jpegxr(data, seg, codec.bgr)
        .map_err(|e| corrupt(format!("corrupt JPEG XR data: {e}")))?;
    check((w, h, n))?;
    if bytes != item {
        return Err(corrupt(format!("JPEG XR samples of {bytes} bytes, the file says {item}")));
    }
    if codec.bgr && order != "bgr" && ns >= 3 {
        for px in seg.chunks_exact_mut(ns * item) {
            for b in 0..item {
                px.swap(b, 2 * item + b);
            }
        }
    }
    Ok(())
}

#[cfg(not(feature = "jxrlib"))]
fn jpegxr(_data: &[u8], _seg: &mut [u8], _codec: &Codec, _ns: usize, _item: usize,
          corrupt: &dyn Fn(String) -> String,
          _check: &dyn Fn((usize, usize, usize)) -> Result<(), String>) -> Result<(), String> {
    Err(corrupt("JPEG XR: micro-reader-core was built without jxrlib".into()))
}

fn io_error(source: &Source, offset: u64, e: std::io::Error) -> String {
    format!("{}: reading at byte {offset}: {e}", quoted(&source.path))
}

pub fn swap_bytes(buf: &mut [u8], item: usize) {
    micro_reader_formats::swap::swap_units(buf, item);
}

/// TIFF predictor 2: each sample is the difference to the one a pixel left of it
/// (native-order samples, wrapping integer sums).
pub fn horizontal_predictor(seg: &mut [u8], rows: usize, cols: usize, ns: usize, item: usize) {
    macro_rules! run {
        ($t:ty) => {{
            let row_len = cols * ns * item;
            for row in seg.chunks_exact_mut(row_len).take(rows) {
                let mut prev = vec![0 as $t; ns];
                for (k, v) in row.chunks_exact_mut(item).enumerate() {
                    let s = k % ns;
                    let x = <$t>::from_ne_bytes(v.try_into().unwrap()).wrapping_add(prev[s]);
                    v.copy_from_slice(&x.to_ne_bytes());
                    prev[s] = x;
                }
            }
        }};
    }
    match item {
        1 => run!(u8),
        2 => run!(u16),
        4 => run!(u32),
        _ => run!(u64),
    }
}

/// TIFF predictor 3 (libtiff `fpAcc`): per row, bytes summed with a stride of one
/// pixel (`ns` bytes), then the byte planes (most significant first) put back
/// together as native-order samples.  The file's byte order plays no part.
pub fn floating_point_predictor(seg: &mut [u8], rows: usize, cols: usize, ns: usize, item: usize) {
    let values = cols * ns;
    let row_len = values * item;
    let mut tmp = vec![0u8; row_len];
    for row in seg.chunks_exact_mut(row_len).take(rows) {
        for j in ns..row_len {
            row[j] = row[j].wrapping_add(row[j - ns]);
        }
        for v in 0..values {
            for k in 0..item {
                // plane k holds byte k of every value, most significant first
                let b = row[k * values + v];
                let at = if cfg!(target_endian = "big") { k } else { item - 1 - k };
                tmp[v * item + at] = b;
            }
        }
        row.copy_from_slice(&tmp);
    }
}

/// Copy samples of `item` bytes from `src` to `dst`, reversing each when `swap`.
///
/// # Safety
/// `dst` must be valid for `n * item` bytes.
#[inline]
unsafe fn copy_items(src: &[u8], dst: *mut u8, item: usize, swap: bool) {
    std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
    if swap {
        // swapped in place, as words: the byte-by-byte loop this replaces made big-endian
        // planes (Micro-Manager's TIFFs) read 5x slower than numpy's swap (2026-12-01)
        swap_bytes(std::slice::from_raw_parts_mut(dst, src.len()), item);
    }
}

/// Write rows `y0..y1` (relative to the piece's first row: `rows` holds them, each
/// `row_len` bytes, starting at column 0 of the segment) to the piece's destination,
/// columns `x0..x1` and samples `c0..c1` (B, G, R segments reversed: `codec.bgr`).
#[allow(clippy::too_many_arguments)]
fn scatter(rows: &[u8], row_len: usize, first: usize, n: usize, p: &Piece, codec: &Codec,
           swap: bool) {
    let (ns, item) = (codec.samples, codec.itemsize);
    let width = p.x1 - p.x0;
    let nc = p.c1 - p.c0;
    let px = ns * item;
    // contiguous destination rows holding every sample: one copy per row
    let whole = !codec.bgr && p.c0 == 0 && p.c1 == ns && p.dst_sample == item && p.dst_col == px;
    for r in 0..n {
        let src = &rows[r * row_len..(r + 1) * row_len];
        // SAFETY: Piece::parse checked the rectangle against the output buffer
        let base = p.dst + (first + r) * p.dst_row;
        unsafe {
            if whole {
                copy_items(&src[p.x0 * px..p.x1 * px], base as *mut u8, item, swap);
            } else if !swap && matches!(item, 1 | 2 | 4 | 8) {
                // some samples of each pixel (one channel of interleaved ones; RGB as
                // c, y, x; B, G, R reversed): one strided pass per sample, typed. Before
                // the per-pixel copy below, which made one memcpy call per pixel (ND2
                // frames of two channels read 6x slower than numpy's copy)
                for c in 0..nc {
                    let s0 = p.x0 * px + codec.stored(p.c0 + c) * item;
                    let d0 = base + c * p.dst_sample;
                    match item {
                        1 => strided::<u8>(src, s0, px, d0, p.dst_col, width),
                        2 => strided::<u16>(src, s0, px, d0, p.dst_col, width),
                        4 => strided::<u32>(src, s0, px, d0, p.dst_col, width),
                        _ => strided::<u64>(src, s0, px, d0, p.dst_col, width),
                    }
                }
            } else {
                for x in 0..width {
                    for c in 0..nc {
                        let s = (p.x0 + x) * px + codec.stored(p.c0 + c) * item;
                        copy_items(&src[s..s + item],
                                   (base + x * p.dst_col + c * p.dst_sample) as *mut u8, item, swap);
                    }
                }
            }
        }
    }
}

/// Copy `n` samples of type `T`, `src[s0]`, `src[s0 + step]`, ... (bytes) to the
/// addresses `d0`, `d0 + dst_step`, ... (unaligned on both sides).
///
/// # Safety
/// The destination addresses must be valid for writes of `T`.
#[inline]
unsafe fn strided<T: Copy>(src: &[u8], s0: usize, step: usize, d0: usize, dst_step: usize,
                           n: usize) {
    let size = std::mem::size_of::<T>();
    if n == 0 {
        return;
    }
    assert!(s0 + (n - 1) * step + size <= src.len(), "strided copy past its source");
    let from = src.as_ptr().add(s0);
    for x in 0..n {
        let v = std::ptr::read_unaligned(from.add(x * step) as *const T);
        std::ptr::write_unaligned((d0 + x * dst_step) as *mut T, v);
    }
}

/// Piece `p` of a segment decoded alone, its rectangle only (`Codec::area`), in bands
/// of rows; None for a JPEG that cannot be cut at restart markers (decoded whole).
fn area(source: &Source, p: &Piece, codec: &Codec) -> Result<Option<usize>, String> {
    if !matches!(codec.kind, Kind::Jpeg2k | Kind::Jxl | Kind::Jpeg) {
        return Ok(None);
    }
    let mut data = vec![0u8; p.count];
    if !source.read_exact_at(&mut data, p.offset).map_err(|e| io_error(source, p.offset, e))? {
        return Err(source.ends_early(p.offset));
    }
    let (ns, item) = (codec.samples, codec.itemsize);
    if codec.kind == Kind::Jpeg {
        return jpeg_cut(source, p, codec, &data);
    }
    let width = p.x1 - p.x0;
    let row_len = width * ns * item;
    let band = (codec.area / row_len.max(1)).max(1);
    let q = Piece { x0: 0, x1: width, seg_cols: width, ..*p };
    let mut buf = Vec::new();
    let mut a = p.y0;
    while a < p.y1 {
        let b = p.y1.min(a + band);
        let _hold = crate::memory::reserve((b - a) * row_len, &format!("{}: rows of a segment", quoted(&source.path)))
            .map_err(|e| e.message)?;
        buf.clear();
        buf.resize((b - a) * row_len, 0);
        let (x0, y0, x1, y1) = (p.x0 as u32, a as u32, p.x1 as u32, b as u32);
        let (w, h, n) = if codec.kind == Kind::Jxl {
            let (w, h, n, _) = decode::jxl_area(&data, &mut buf, x0, y0, x1, y1)
                .map_err(|e| format!("{}: segment at byte {}: {e}", quoted(&source.path), p.offset))?;
            (w, h, n)
        } else {
            let (w, h, n, _, _) = decode::jpeg2k_area(&data, &mut buf, x0, y0, x1, y1)
                .map_err(|e| format!("{}: segment at byte {}: {e}", quoted(&source.path), p.offset))?;
            (w, h, n)
        };
        if (w, h, n) != (width, b - a, ns) {
            return Err(format!("{}: area at byte {} decodes to {h} x {w} x {n}, expected {} x {width} x {ns}",
                               quoted(&source.path), p.offset, b - a));
        }
        if item > 1 && cfg!(target_endian = "big") {
            swap_bytes(&mut buf, item);
        }
        scatter(&buf, row_len, a - p.y0, b - a, &q, codec, false);
        a = b;
    }
    Ok(Some(p.rows() * width * ns))
}

/// Piece `p` of a JPEG segment `data` cut at its restart markers (`_jpeg_restarts`): the
/// intervals covering a band of rows behind the JPEG's header decode alone; None when
/// the JPEG cannot be cut within the memory budget.
fn jpeg_cut(source: &Source, p: &Piece, codec: &Codec, data: &[u8]) -> Result<Option<usize>, String> {
    if codec.jpeg_header || p.table.is_some() {
        return Ok(None);
    }
    let Some(ix) = micro_reader_formats::jpeg_restarts::RestartIndex::build(data) else { return Ok(None) };
    let row_len = codec.row_len(p.seg_cols);
    if !crate::memory::fits(ix.smallest_band(row_len as u64) as usize) || ix.width as usize != p.seg_cols {
        return Ok(None);
    }
    let groups = (codec.area / (ix.group_bytes(row_len as u64) as usize).max(1)).max(1) as u64;
    let per_group = ix.group * ix.mcu_height;
    for (g0, g1) in ix.bands(p.y0 as u64, p.y1 as u64, groups) {
        let (a, b) = ix.byte_range(g0, g1);
        let (cs, first, stop) = ix.codestream(&data[a as usize..(b as usize).min(data.len())], g0, g1);
        let band_bytes = (stop - first) as usize * row_len;
        let _hold = crate::memory::reserve(2 * band_bytes, &format!("{}: rows of a JPEG", quoted(&source.path)))
            .map_err(|e| e.message)?;
        let mut band = vec![0u8; band_bytes];
        let (gw, gh, _, _) = decode::jpeg(&cs, &mut band, codec.colour)
            .map_err(|e| format!("{}: segment at byte {}: {e}", quoted(&source.path), p.offset))?;
        if (gh as u64, gw) != (stop - first, p.seg_cols) {
            return Err(format!("{}: a cut JPEG decodes to {gh} x {gw}, expected {} x {}", quoted(&source.path),
                               stop - first, p.seg_cols));
        }
        // the band's own rows, not the overlap
        let ra = (p.y0 as u64).max(g0 * per_group);
        let rb = (p.y1 as u64).min(g1 * per_group).min(ix.height);
        if ra < rb {
            let rows = &band[(ra - first) as usize * row_len..(rb - first) as usize * row_len];
            scatter(rows, row_len, (ra as usize) - p.y0, (rb - ra) as usize, p, codec, false);
        }
    }
    Ok(Some(p.rows() * (p.x1 - p.x0) * codec.samples))
}

/// Copy piece `p`'s rectangle out of its decoded (native-order) segment.
fn place(seg: &[u8], p: &Piece, codec: &Codec) {
    let row_len = codec.row_len(p.seg_cols);
    scatter(&seg[p.y0 * row_len..p.y1 * row_len], row_len, 0, p.rows(), p, codec, false);
}

/// Rows of a streamed segment decoded at a time (`raster.STREAM_PIECE_BYTES`, nd2's).
const STREAM_PIECE_BYTES: usize = 8 << 20;

/// Piece `p` of a segment too large to decode whole (`Codec::stream`): its rows decoded
/// from the segment's start as a stream (`micro_reader_codecs::stream`), in bands within
/// the memory budget; rows the stream does not reach stay zero. Returns the samples
/// decoded. A predictor is undone band by band (it works within a row); LZMA, which
/// has no resumable stream, is decoded once from its start into a sink that keeps the
/// piece's rows only.
fn streamed(source: &Source, p: &Piece, codec: &Codec) -> Result<Option<usize>, String> {
    if codec.bits != 0 || codec.reverse_bits || codec.scaled.is_some()
        || (codec.predictor != 1 && codec.row_bytes != 0) {
        return Ok(None);
    }
    let (ns, item) = (codec.samples, codec.itemsize);
    // the band's rows in native order: the predictor undone as for a whole segment
    // (`decode_segment`), so the copy out swaps nothing more
    let finish = |buf: &mut [u8], n: usize| -> bool {
        match codec.predictor {
            3 => {
                floating_point_predictor(buf, n, p.seg_cols, ns, item);
                false
            }
            2 => {
                if codec.swap() {
                    swap_bytes(buf, item);
                }
                horizontal_predictor(buf, n, p.seg_cols, ns, item);
                false
            }
            _ => codec.swap(),
        }
    };
    if codec.kind == Kind::Lzma {
        return lzma_streamed(source, p, codec, finish).map(Some);
    }
    let (mut offset, mut count) = (p.offset, p.count as u64);
    let name = match codec.kind {
        Kind::Zlib => "zlib",
        Kind::Lzw => "lzw",
        Kind::Zstd => "zstd",
        Kind::PackBits => "packbits",
        Kind::ZstdCzi => {
            // a header, then a zstd frame; hi-lo packing splits the whole tile into its
            // low and high bytes: decoded whole (`czi._stream_codec`)
            let mut head = [0u8; 3];
            if !source.read_exact_at(&mut head, p.offset).map_err(|e| io_error(source, p.offset, e))? {
                return Err(source.ends_early(p.offset));
            }
            let header = head[0] as u64;
            let hilo = header >= 3 && head[1] == 1 && head[2] & 1 == 1;
            if (hilo && codec.itemsize == 2) || header > count {
                return Ok(None);
            }
            offset += header;
            count -= header;
            "zstd"
        }
        _ => return Ok(None),
    };
    let decoder = micro_reader_codecs::stream::StreamDecoder::new(source.path.clone(), offset, count, name, None)
        .map_err(|e| format!("{}: {e}", quoted(&source.path)))?;
    let row_len = codec.row_len(p.seg_cols);
    let band = (STREAM_PIECE_BYTES.min(crate::memory::limit() / 4) / row_len).max(1);
    let mut y = p.y0;
    while y < p.y1 {
        let n = band.min(p.y1 - y);
        let _hold = crate::memory::reserve(n * row_len, &format!("{}: rows of a segment", quoted(&source.path)))
            .map_err(|e| e.message)?;
        let mut buf = vec![0u8; n * row_len];
        decoder.read_into((y * row_len) as u64, &mut buf).map_err(|e| format!("{}: {name}: {e}", quoted(&source.path)))?;
        let swap = finish(&mut buf, n);
        scatter(&buf, row_len, y - p.y0, n, p, codec, swap);
        y += n;
    }
    Ok(Some(p.rows() * (p.x1 - p.x0) * (p.c1 - p.c0)))
}

/// [`streamed`] for LZMA: the segment decoded once from its start into a sink that
/// keeps rows `p.y0..p.y1` a band at a time (each finished and copied out when full) and
/// stops the decoder at the last of them. Rows the data does not reach stay zero.
fn lzma_streamed(source: &Source, p: &Piece, codec: &Codec, finish: impl Fn(&mut [u8], usize) -> bool)
    -> Result<usize, String> {
    let mut data = vec![0u8; p.count];
    if !source.read_exact_at(&mut data, p.offset).map_err(|e| io_error(source, p.offset, e))? {
        return Err(source.ends_early(p.offset));
    }
    let row_len = codec.row_len(p.seg_cols);
    let band_rows = (STREAM_PIECE_BYTES.min(crate::memory::limit() / 4) / row_len).max(1).min(p.rows());
    let _hold = crate::memory::reserve(band_rows * row_len, &format!("{}: rows of a segment", quoted(&source.path)))
        .map_err(|e| e.message)?;

    struct Rows<'a, F: Fn(&mut [u8], usize) -> bool> {
        at: usize,
        end: usize,
        start: usize,
        band: Vec<u8>,
        fill: usize,
        // the row of the output the band starts at (counted from p.y0)
        row: usize,
        row_len: usize,
        p: &'a Piece,
        codec: &'a Codec,
        finish: F,
        done: bool,
    }
    impl<F: Fn(&mut [u8], usize) -> bool> Rows<'_, F> {
        fn flush(&mut self) {
            if self.fill == 0 {
                return;
            }
            let n = self.fill / self.row_len;
            let swap = (self.finish)(&mut self.band[..n * self.row_len], n);
            scatter(&self.band[..n * self.row_len], self.row_len, self.row, n, self.p, self.codec, swap);
            self.row += n;
            self.fill = 0;
        }
    }
    impl<F: Fn(&mut [u8], usize) -> bool> std::io::Write for Rows<'_, F> {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            let mut d = data;
            if self.at < self.start {
                let skip = (self.start - self.at).min(d.len());
                d = &d[skip..];
                self.at += skip;
            }
            while !d.is_empty() && self.at < self.end {
                let take = (self.band.len() - self.fill).min(self.end - self.at).min(d.len());
                self.band[self.fill..self.fill + take].copy_from_slice(&d[..take]);
                self.fill += take;
                self.at += take;
                d = &d[take..];
                if self.fill == self.band.len() || self.at == self.end {
                    self.flush();
                }
            }
            self.at += d.len();
            if self.at >= self.end {
                // every row asked for is out: stop the decoder
                self.done = true;
                return Err(std::io::Error::other("the rows asked for are decoded"));
            }
            Ok(data.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let mut rows = Rows { at: 0, start: p.y0 * row_len, end: p.y1 * row_len, band: vec![0u8; band_rows * row_len],
                          fill: 0, row: 0, row_len, p, codec, finish, done: false };
    let result = micro_reader_codecs::decode::lzma_to_writer(&data, &mut rows);
    if !rows.done {
        if let Err(e) = result {
            return Err(format!("{}: segment at byte {}: corrupt LZMA data: {e}", quoted(&source.path), p.offset));
        }
        // the data ended first: what was decoded goes out, whole rows only
        rows.fill -= rows.fill % row_len;
        Rows::flush(&mut rows);
    }
    Ok(p.rows() * (p.x1 - p.x0) * (p.c1 - p.c0))
}

/// Read pieces `ps` of an uncompressed segment (stride `seg_cols` pixels; all the same
/// rows and columns, placed apart) in place: the rows read once,
/// only its rows and columns; returns the samples read.
fn raw(source: &Source, ps: &[&Piece], codec: &Codec) -> Result<usize, String> {
    let p = ps[0];
    let (ns, item, swap) = (codec.samples, codec.itemsize, codec.swap());
    let px = ns * item;
    let row_len = codec.row_len(p.seg_cols);
    let rows = p.rows();
    let width = p.x1 - p.x0;
    let at = |r: usize, x: usize| p.offset + (r * row_len + x * px) as u64;
    let read = |buf: &mut [u8], offset: u64| -> Result<(), String> {
        match source.read_exact_at(buf, offset) {
            Ok(true) => Ok(()),
            Ok(false) => Err(source.ends_early(offset)),
            Err(e) => Err(io_error(source, offset, e)),
        }
    };
    let whole_pixels = !codec.bgr && p.c0 == 0 && p.c1 == ns && p.dst_sample == item
        && p.dst_col == px;
    // straight into the destination: one piece only (several share the rows read)
    let direct = whole_pixels && !swap && ps.len() == 1;
    if direct && codec.row_bytes == 0 && p.x0 == 0 && p.x1 == p.seg_cols && p.dst_row == row_len {
        // the destination has the file's layout: one read straight into it
        // SAFETY: Piece::parse checked the rectangle against the output buffer
        let dst = unsafe { std::slice::from_raw_parts_mut(p.dst as *mut u8, rows * row_len) };
        read(dst, at(p.y0, 0))?;
        return Ok(rows * p.seg_cols * ns);
    }
    if rows > 1 && (p.x0, p.x1) != (0, p.seg_cols) && (p.seg_cols - width) * px <= codec.gap.min(crate::settings::read_gap()) {
        // a few skipped bytes per row cost less than one more read per row: read
        // from the first row's columns to the last row's, in chunks
        let per_chunk = (CHUNK_BYTES / row_len).max(1).min(rows);
        return raw_buffer(per_chunk * row_len, |buf| {
            let mut r = 0;
            while r < rows {
                let n = per_chunk.min(rows - r);
                let span = (n - 1) * row_len + width * px;
                read(&mut buf[p.x0 * px..p.x0 * px + span], at(p.y0 + r, p.x0))?;
                for p in ps {
                    scatter(&buf[..n * row_len], row_len, r, n, p, codec, swap);
                }
                r += n;
            }
            Ok((rows - 1) * p.seg_cols * ns + width * ns)
        });
    }
    if p.x0 == 0 && p.x1 == p.seg_cols {
        // whole rows are contiguous: read them in chunks
        let per_chunk = (CHUNK_BYTES / row_len).max(1).min(rows);
        return raw_buffer(per_chunk * row_len, |buf| {
            let mut r = 0;
            while r < rows {
                let n = per_chunk.min(rows - r);
                read(&mut buf[..n * row_len], at(p.y0 + r, 0))?;
                for p in ps {
                    scatter(&buf[..n * row_len], row_len, r, n, p, codec, swap);
                }
                r += n;
            }
            Ok(rows * p.seg_cols * ns)
        });
    }
    // row by row: straight into the destination when its rows have the file's layout
    if direct {
        for r in 0..rows {
            // SAFETY: as above, one row of the checked rectangle
            let dst = unsafe {
                std::slice::from_raw_parts_mut((p.dst + r * p.dst_row) as *mut u8, width * px)
            };
            read(dst, at(p.y0 + r, p.x0))?;
        }
        return Ok(rows * width * ns);
    }
    raw_buffer(row_len, |buf| {
        for r in 0..rows {
            read(&mut buf[p.x0 * px..p.x1 * px], at(p.y0 + r, p.x0))?;
            for p in ps {
                scatter(buf, row_len, r, 1, p, codec, swap);
            }
        }
        Ok(rows * width * ns)
    })
}

thread_local! {
    /// the thread's buffer for uncompressed rows, reused between pieces
    static RAW: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` on `n` bytes of this thread's raw-read buffer (grown, never zeroed
/// again once grown; let go when a rare piece made it larger than a chunk).
fn raw_buffer<R>(n: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    RAW.with(|buf| {
        let mut buf = buf.borrow_mut();
        if buf.len() < n {
            buf.resize(n, 0);
        }
        let result = f(&mut buf[..n]);
        if buf.len() > CHUNK_BYTES + (1 << 20) {
            *buf = Vec::new();
        }
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packed_codec(bits: u32, itemsize: usize, big_endian: bool) -> Codec {
        Codec { kind: Kind::None, itemsize, samples: 1, predictor: 1, big_endian, colour: JpegColour::Auto,
                jpeg_header: false, eer: (7, 2, 2), gap: 0, bgr: false, hdf5: Vec::new(), hdf5_mask: 0,
                bits, reverse_bits: false, scaled: None, row_bytes: 0, area: 0, stream: 0 }
    }

    #[test]
    fn scaled_values_as_tifffile_computes_them() {
        let stored: Vec<u8> = [3u16, 0, 65535].iter().flat_map(|v| v.to_ne_bytes()).collect();
        let mut out = vec![0u8; 12];
        scale_values(&stored, Scaled { stored: 2, signed: false, square: true, scale: 1.0 / 3.0 }, &mut out);
        let v: Vec<f32> = out.as_chunks::<4>().0.iter().map(|c| f32::from_ne_bytes(*c)).collect();
        let third = (1.0f64 / 3.0) as f32;
        assert_eq!(v, vec![9.0 * third, 0.0, 65535f32 * 65535f32 * third]);
        scale_values(&stored, Scaled { stored: 2, signed: false, square: false, scale: 2.5 }, &mut out);
        let v: Vec<f32> = out.as_chunks::<4>().0.iter().map(|c| f32::from_ne_bytes(*c)).collect();
        assert_eq!(v, vec![7.5, 0.0, 65535.0 * 2.5]);
    }

    #[test]
    fn packed_samples_unpack_as_tiff_packs_them() {
        let corrupt = |e: String| e;
        // 12-bit: two rows of 3 samples, each row starting on a byte (5 bytes per row)
        let data = [0xAB, 0xC1, 0x23, 0x45, 0x60, 0xFF, 0xF0, 0x00, 0x00, 0x10];
        let mut seg = vec![0u8; 2 * 3 * 2];
        decode_packed(&data, &packed_codec(12, 2, false), 2, 3, &mut seg, &corrupt).unwrap();
        let v: Vec<u16> = seg.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        assert_eq!(v, vec![0xABC, 0x123, 0x456, 0xFFF, 0x000, 0x001]);
        // 24-bit in a little-endian file: whole bytes, little-endian
        let mut seg = vec![0u8; 4];
        decode_packed(&[1, 2, 3], &packed_codec(24, 4, false), 1, 1, &mut seg, &corrupt).unwrap();
        assert_eq!(u32::from_le_bytes(seg[..].try_into().unwrap()), 0x030201);
        // ... and big-endian: one bit stream, most significant first
        decode_packed(&[1, 2, 3], &packed_codec(24, 4, true), 1, 1, &mut seg, &corrupt).unwrap();
        assert_eq!(u32::from_le_bytes(seg[..].try_into().unwrap()), 0x010203);
    }

    /// `data` as a zlib stream of stored (uncompressed) deflate blocks of `block` bytes.
    fn zlib_stored(data: &[u8], block: usize) -> Vec<u8> {
        let mut out = vec![0x78, 0x01];
        let chunks: Vec<&[u8]> = data.chunks(block).collect();
        for (k, c) in chunks.iter().enumerate() {
            out.push((k + 1 == chunks.len()) as u8);
            out.extend((c.len() as u16).to_le_bytes());
            out.extend((!(c.len() as u16)).to_le_bytes());
            out.extend_from_slice(c);
        }
        let (mut a, mut b) = (1u32, 0u32);
        for &x in data {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        out.extend(((b << 16) | a).to_be_bytes());
        out
    }

    #[test]
    fn streamed_segments_read_as_whole_ones() {
        // a zlib segment of 40 rows x 30 pixels x 2 samples of u16, padded rows (row_bytes)
        let (rows, cols, ns, item, row_bytes) = (40usize, 30usize, 2usize, 2usize, 128usize);
        let raw: Vec<u8> = (0..rows * row_bytes).map(|i| (i * 7 % 251) as u8).collect();
        let path = std::env::temp_dir().join(format!("mr-stream-test-{}.bin", std::process::id()));
        let mut bytes = vec![9u8; 5];
        bytes.extend(zlib_stored(&raw, 1000));
        std::fs::write(&path, &bytes).unwrap();
        let engine = Engine::new(1 << 20, 1 << 18);
        let id = engine.files.open(path.to_str().unwrap()).unwrap();
        let read = |stream: usize, (y0, y1): (usize, usize), (x0, x1): (usize, usize), (c0, c1): (usize, usize)| {
            let codec = Codec { kind: Kind::Zlib, itemsize: item, samples: ns, row_bytes, stream,
                                ..packed_codec(0, item, false) };
            let (w, nc) = (x1 - x0, c1 - c0);
            let mut out = vec![0u8; (y1 - y0) * w * nc * item];
            let addr = out.as_mut_ptr() as usize;
            let row: [i64; NCOL] = [id as i64, 5, (bytes.len() - 5) as i64, 0, -1, rows as i64, cols as i64,
                                    y0 as i64, y1 as i64, x0 as i64, x1 as i64, c0 as i64, c1 as i64,
                                    addr as i64, (w * nc * item) as i64, (nc * item) as i64, item as i64];
            let plan = Plan::new(&row, vec![codec], Vec::new(), (addr, out.len())).unwrap();
            engine.cache.lock().unwrap().forget(id);
            engine.read_jobs(&plan, 1).unwrap();
            out
        };
        for (ys, xs, cs) in [((0, 40), (0, 30), (0, 2)), ((3, 37), (5, 29), (1, 2)), ((39, 40), (0, 1), (0, 2))] {
            assert_eq!(read(1, ys, xs, cs), read(0, ys, xs, cs), "rows {ys:?} columns {xs:?} samples {cs:?}");
        }
        engine.files.close(id);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn horizontal_predictor_sums_per_sample() {
        let mut seg: Vec<u8> = vec![1, 10, 1, 10, 1, 10];      // 1 row, 3 px, 2 samples
        horizontal_predictor(&mut seg, 1, 3, 2, 1);
        assert_eq!(seg, vec![1, 10, 2, 20, 3, 30]);
    }

    #[test]
    fn floating_point_predictor_restores_values() {
        // 1 row of two float32 values, encoded as libtiff's fpDiff does
        let values = [1.5f32, -2.25f32];
        let mut planes = vec![0u8; 8];
        for (v, x) in values.iter().enumerate() {
            for (k, b) in x.to_be_bytes().iter().enumerate() {
                planes[k * 2 + v] = *b;
            }
        }
        for j in (1..8).rev() {
            planes[j] = planes[j].wrapping_sub(planes[j - 1]);
        }
        floating_point_predictor(&mut planes, 1, 2, 1, 4);
        let got: Vec<f32> = planes.as_chunks::<4>().0.iter()
            .map(|c| f32::from_ne_bytes(*c)).collect();
        assert_eq!(got, values);
    }
}
