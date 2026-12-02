//! A deflate stream read as decoded bytes at any offset, without decoding it whole
//! (micro-reader's `_stream` for one block, in Rust): decoders keep their place, so a read
//! further on continues where the last one stopped, and the block's decoders share an
//! index of checkpoints -- the inflater's state every `every` decoded bytes -- so a read
//! before a decoder's place resumes from the nearest one instead of the stream's start.
//! Memory: each decoder's 32 KiB window and its 64 KiB of compressed input; at most
//! `MAX_IDLE` decoders are kept between reads, at most `MAX_CHECKPOINTS` checkpoints.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Take};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use miniz_oxide::inflate::stream::{inflate, InflateState};
use miniz_oxide::{DataFormat, MZError, MZFlush, MZStatus};

/// Decoders kept between reads (`_stream.MAX_IDLE`).
pub const MAX_IDLE: usize = 32;
/// Checkpoints per stream, and their least spacing (`_stream`).
pub const MAX_CHECKPOINTS: usize = 128;
pub const MIN_CHECKPOINT_EVERY: u64 = 1 << 20;
const CHUNK: usize = 1 << 16;

type Source = BufReader<Take<File>>;

fn open_source(path: &Path, offset: u64, length: u64) -> io::Result<Source> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    Ok(BufReader::with_capacity(CHUNK, file.take(length)))
}

/// The inflater's state at one point of the stream.
struct Checkpoint {
    out_pos: u64,
    in_pos: u64,
    state: Box<InflateState>,
}

/// Raw deflate decoded with miniz_oxide's streaming inflater (whose state can be copied).
struct Deflate {
    src: Source,
    state: Box<InflateState>,
    in_pos: u64,
    done: bool,
}

impl Deflate {
    fn open(path: &Path, offset: u64, length: u64) -> io::Result<Self> {
        Ok(Self { src: open_source(path, offset, length)?, state: InflateState::new_boxed(DataFormat::Raw), in_pos: 0, done: false })
    }

    fn resume(path: &Path, offset: u64, length: u64, point: &Checkpoint) -> io::Result<Self> {
        let src = open_source(path, offset + point.in_pos, length - point.in_pos)?;
        Ok(Self { src, state: point.state.clone(), in_pos: point.in_pos, done: false })
    }
}

impl Read for Deflate {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.done || out.is_empty() {
            return Ok(0);
        }
        loop {
            let input = self.src.fill_buf()?;
            let eof = input.is_empty();
            let result = inflate(&mut self.state, input, out, MZFlush::None);
            self.src.consume(result.bytes_consumed);
            self.in_pos += result.bytes_consumed as u64;
            match result.status {
                Ok(MZStatus::StreamEnd) => {
                    self.done = true;
                    return Ok(result.bytes_written);
                }
                Ok(_) | Err(MZError::Buf) => {
                    if result.bytes_written > 0 {
                        return Ok(result.bytes_written);
                    }
                    if eof || (result.bytes_consumed == 0 && result.status.is_err()) {
                        self.done = true;
                        return Ok(0);
                    }
                }
                Err(e) => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("inflate: {e:?}"))),
            }
        }
    }
}

fn read_full(reader: &mut Deflate, out: &mut [u8]) -> io::Result<usize> {
    let mut done = 0;
    while done < out.len() {
        match reader.read(&mut out[done..]) {
            Ok(0) => break,
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(done)
}

/// One decoder: its open stream (None before its first read) and its place.
struct Decoder {
    reader: Option<Deflate>,
    pos: u64,
}

/// A deflate stream of `length` compressed bytes at `offset` of a file, `size` bytes
/// decoded, read at any decoded offset.
pub struct Inflated {
    path: PathBuf,
    offset: u64,
    length: u64,
    every: u64,
    points: Mutex<Vec<Arc<Checkpoint>>>,
    idle: Mutex<Vec<Decoder>>,
}

impl std::fmt::Debug for Inflated {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Inflated({:?}, {}, {})", self.path, self.offset, self.length)
    }
}

impl Inflated {
    pub fn new(path: &Path, offset: u64, length: u64, size: u64) -> Self {
        let every = MIN_CHECKPOINT_EVERY.max(size / MAX_CHECKPOINTS as u64);
        Inflated { path: path.to_path_buf(), offset, length, every, points: Mutex::new(Vec::new()), idle: Mutex::new(Vec::new()) }
    }

    fn best(&self, start: u64) -> Option<Arc<Checkpoint>> {
        let points = self.points.lock().unwrap_or_else(|p| p.into_inner());
        let k = points.partition_point(|p| p.out_pos <= start);
        (k > 0).then(|| points[k - 1].clone())
    }

    fn record(&self, out_pos: u64, d: &Deflate) {
        let mut points = self.points.lock().unwrap_or_else(|p| p.into_inner());
        if points.len() >= MAX_CHECKPOINTS {
            return;
        }
        let k = points.partition_point(|p| p.out_pos <= out_pos);
        let near = (k > 0 && out_pos - points[k - 1].out_pos < self.every)
            || (k < points.len() && points[k].out_pos - out_pos < self.every);
        if !near {
            points.insert(k, Arc::new(Checkpoint { out_pos, in_pos: d.in_pos, state: d.state.clone() }));
        }
    }

    /// `_stream._acquire`: the idle decoder furthest along but not past `start`, else
    /// one past it (it resumes from a checkpoint), else a new one.
    fn acquire(&self, start: u64) -> Decoder {
        let mut idle = self.idle.lock().unwrap_or_else(|p| p.into_inner());
        let before = (0..idle.len()).filter(|&k| idle[k].pos <= start).max_by_key(|&k| idle[k].pos);
        match before {
            Some(k) => idle.remove(k),
            None if !idle.is_empty() => idle.remove(0),
            None => Decoder { reader: None, pos: 0 },
        }
    }

    fn release(&self, d: Decoder) {
        let mut idle = self.idle.lock().unwrap_or_else(|p| p.into_inner());
        idle.push(d);
        while idle.len() > MAX_IDLE {
            idle.remove(0);
        }
    }

    /// Close every idle decoder (its file handle); the checkpoints stay.
    pub fn forget(&self) {
        self.idle.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }

    /// Decoded bytes from `start` into `out`: the bytes written, fewer where the stream ends.
    pub fn read_at(&self, out: &mut [u8], start: u64) -> io::Result<usize> {
        let mut d = self.acquire(start);
        let got = self.advance(&mut d, start, out);
        if got.is_ok() {
            self.release(d);
        }
        got
    }

    /// `StreamDecoder.advance`: continue from the decoder's place, or from a checkpoint
    /// nearer to `start` (also one ahead of it), or start the stream again.
    fn advance(&self, d: &mut Decoder, start: u64, out: &mut [u8]) -> io::Result<usize> {
        let point = self.best(start);
        let behind = d.reader.is_none() || start < d.pos;
        if let Some(p) = point.filter(|p| behind || p.out_pos > d.pos) {
            d.reader = Some(Deflate::resume(&self.path, self.offset, self.length, &p)?);
            d.pos = p.out_pos;
        } else if behind {
            d.reader = Some(Deflate::open(&self.path, self.offset, self.length)?);
            d.pos = 0;
        }
        let reader = d.reader.as_mut().unwrap();
        let every = self.every as usize;
        let mut scratch = vec![0u8; CHUNK.min((start - d.pos) as usize).max(1)];
        while d.pos < start {
            let want = ((start - d.pos) as usize).min(scratch.len()).min(every);
            let n = read_full(reader, &mut scratch[..want])?;
            d.pos += n as u64;
            self.record(d.pos, reader);
            if n < want {
                return Ok(0);
            }
        }
        let mut written = 0;
        while written < out.len() {
            let want = (out.len() - written).min(every);
            let n = read_full(reader, &mut out[written..written + want])?;
            written += n;
            d.pos += n as u64;
            self.record(d.pos, reader);
            if n < want {
                break;
            }
        }
        Ok(written)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_anywhere() {
        let data: Vec<u8> = (0..3_000_000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let packed = miniz_oxide::deflate::compress_to_vec(&data, 6);
        let dir = std::env::temp_dir().join(format!("mrf-inflate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("d.bin");
        let mut file = vec![7u8; 5];
        file.extend_from_slice(&packed);
        std::fs::write(&path, &file).unwrap();
        let s = Inflated::new(&path, 5, packed.len() as u64, data.len() as u64);
        for (at, n) in [(0usize, 100usize), (2_500_000, 1000), (10, 50_000), (1_200_000, 900_000), (2_999_990, 100)] {
            let mut out = vec![0u8; n];
            let got = s.read_at(&mut out, at as u64).unwrap();
            let end = (at + n).min(data.len());
            assert_eq!(got, end - at);
            assert_eq!(&out[..got], &data[at..end]);
        }
        s.forget();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
