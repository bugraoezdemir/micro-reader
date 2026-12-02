//! PicoQuant PTU (TTTR) files, read in Rust (Workplan WP20): time-tagged photon
//! records of a FLIM scan, made into an image histogram (frames, planes, lines,
//! pixels, channels, delay-time bins) the way ptufile (Christoph Gohlke, BSD-3)
//! makes it, the reference this module is checked against:
//!
//! - The header: "PQTTTR" and tags of 48 bytes (name, index, type, value), strings,
//!   arrays and blobs after their tag, up to `Header_End`; the records follow.
//! - Records: 32-bit T3 records of PicoHarp (0x00010303) and HydraHarp v1 / v2,
//!   TimeHarp 260, MultiHarp (0x00010304 - 0x00010307): sync count (with overflows),
//!   delay time, channel, or a marker.
//! - The scan: a line starts at a line-start marker and its pixels split the line
//!   time evenly (or along a sine, `ImgHdr_SinCorrection`); a frame starts at the
//!   first line after a frame marker. Odd lines run backwards when bidirectional.
//! - The histogram's sizes: frames less incomplete first and last ones, channels
//!   from the first to the last with photons, bins up to the largest delay time.
//!
//! Unlike the other modules this one makes the pixels too: a PTU file holds no
//! pixels to decode, only photons to count (`histogram`).

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

fn unsupported(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, m)
}

/// A tag's value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Empty,
    Bool(bool),
    Int(i64),
    Float(f64),
    /// days since 1899-12-30 (TDateTime)
    DateTime(f64),
    Text(String),
    Floats(Vec<f64>),
    Bytes(Vec<u8>),
}

impl Value {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(v) => Some(*v as f64),
            Value::Float(v) | Value::DateTime(v) => Some(*v),
            Value::Bool(v) => Some(*v as i64 as f64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(v) => Some(*v),
            Value::Bool(v) => Some(*v as i64),
            Value::Float(v) => Some(*v as i64),
            _ => None,
        }
    }
}

/// A tag: name, index (-1: not an array element), value.
#[derive(Debug, Clone)]
pub struct Tag {
    pub name: String,
    pub index: i32,
    pub value: Value,
}

/// What a pass over the records found (ptufile's `decode_info`).
#[derive(Debug, Clone, Default)]
pub struct Info {
    pub photons: u64,
    pub markers: u64,
    pub frames: u64,
    pub lines: u64,
    pub channels_max: u32,
    pub channels_active: u64,
    pub channels_first: u32,
    pub channels_last: u32,
    pub bins_max: u32,
    pub bins_used: u32,
    pub skip_first_frame: bool,
    pub line_time: u64,
    pub acquisition_time: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Pt3,
    Ht3,
    Ht3v1,
}

/// An opened PTU file.
pub struct Ptu {
    pub path: PathBuf,
    pub tags: Vec<Tag>,
    pub version: String,
    pub record_offset: u64,
    pub records: u64,
    pub record_type: u32,
    kind: Kind,
    map: Option<memmap2::Mmap>,
    pub info: Info,
    /// the histogram's shape: frames, planes, lines, pixels, channels, bins
    pub shape: [usize; 6],
    /// 4: a z-stack (frames hold `planes` planes each), 3: an image
    pub ndim: u32,
    pub pixel_time: u64,
    pub line_time: u64,
    pub bidirectional: bool,
    /// pixel index per global time in a line (sinusoidal scans)
    pub pixel_at_time: Option<Vec<u16>>,
    pub line_start: u32,
    pub line_stop: u32,
    pub frame_change: u32,
}

impl std::fmt::Debug for Ptu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ptu").field("path", &self.path).field("shape", &self.shape).finish()
    }
}

const PT3: u32 = 0x0001_0303;
const HT3V1: u32 = 0x0001_0304;
const HT3: [u32; 4] = [0x0101_0304, 0x0001_0305, 0x0001_0306, 0x0001_0307];

/// A decoded record: 0 photon, 1 overflow (or reserved), 2 marker.
#[derive(Clone, Copy, Default)]
struct Rec {
    time: u32,
    dtime: u32,
    channel: u32,
    marker: u32,
    special: u8,
}

#[inline(always)]
fn decode(kind: Kind, r: u32, overflow: &mut u64) -> Rec {
    match kind {
        Kind::Pt3 => {
            let time = r & 0xFFFF;
            let dtime = (r >> 16) & 0xFFF;
            let ch = (r >> 28) & 0xF;
            if ch != 0xF {
                Rec { time, dtime, channel: if ch > 0 && ch < 5 { ch - 1 } else { 4 }, marker: 0, special: 0 }
            } else if dtime == 0 {
                *overflow += 65536;
                Rec { time, special: 1, ..Rec::default() }
            } else {
                Rec { time, marker: dtime, special: 2, ..Rec::default() }
            }
        }
        Kind::Ht3 | Kind::Ht3v1 => {
            let time = r & 0x3FF;
            let dtime = (r >> 10) & 0x7FFF;
            if r >> 31 == 0 {
                return Rec { time, dtime, channel: (r >> 25) & 0x3F, marker: 0, special: 0 };
            }
            let t = (r >> 25) & 0x3F;
            if t == 0x3F {
                *overflow += if kind == Kind::Ht3v1 || time <= 1 { 1024 } else { time as u64 * 1024 };
                Rec { time, dtime, special: 1, ..Rec::default() }
            } else if t > 0 && t < 16 {
                Rec { time, dtime, marker: t, special: 2, ..Rec::default() }
            } else {
                Rec { time, dtime, special: 1, ..Rec::default() }
            }
        }
    }
}

fn read_tags(b: &[u8]) -> Result<(Vec<Tag>, String, usize)> {
    if b.len() < 16 || &b[..8] != b"PQTTTR\0\0" {
        return Err(Error::new(ErrorKind::NotFormat("PTU"), "not a PicoQuant TTTR file"));
    }
    let version = String::from_utf8_lossy(&b[8..16]).trim_matches('\0').to_string();
    let mut tags = Vec::new();
    let mut p = 16usize;
    let i64_at = |p: usize| i64::from_le_bytes(b[p..p + 8].try_into().unwrap());
    loop {
        if p + 48 > b.len() {
            return Err(corrupt("PTU: the header ends before Header_End"));
        }
        let name_raw = &b[p..p + 32];
        let end = name_raw.iter().rposition(|&c| c != 0).map_or(0, |k| k + 1);
        let name: String = name_raw[..end].iter().filter(|c| c.is_ascii()).map(|&c| c as char).collect();
        let index = i32::from_le_bytes(b[p + 32..p + 36].try_into().unwrap());
        let code = u32::from_le_bytes(b[p + 36..p + 40].try_into().unwrap());
        let raw = i64_at(p + 40);
        p += 48;
        if name == "Header_End" {
            break;
        }
        if name == "Fast_Load_End" {
            continue;
        }
        let mut blob = |n: i64| -> Result<&[u8]> {
            let n = usize::try_from(n).map_err(|_| corrupt(format!("PTU: tag {name} of size {n}")))?;
            let s = b.get(p..p + n).ok_or_else(|| corrupt(format!("PTU: tag {name} runs past the file")))?;
            p += n;
            Ok(s)
        };
        let value = match code {
            0x1000_0008 | 0x1100_0008 | 0x1200_0008 => Value::Int(raw),
            0x0000_0008 => Value::Bool(raw != 0),
            0x2000_0008 => Value::Float(f64::from_bits(raw as u64)),
            0x2100_0008 => Value::DateTime(f64::from_bits(raw as u64)),
            0xFFFF_0008 => Value::Empty,
            0x4001_FFFF => {
                let s = blob(raw)?;
                let end = s.iter().rposition(|&c| c != 0).map_or(0, |k| k + 1);
                Value::Text(s[..end].iter().map(|&c| cp1252(c)).collect())
            }
            0x4002_FFFF => {
                let s = blob(raw)?;
                let units: Vec<u16> = s.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
                Value::Text(String::from_utf16_lossy(&units).trim_end_matches('\0').to_string())
            }
            0x2001_FFFF => {
                let s = blob(raw)?;
                Value::Floats(s.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c)).collect())
            }
            0xFFFF_FFFF => Value::Bytes(blob(raw)?.to_vec()),
            _ => return Err(corrupt(format!("PTU: tag {name} of unknown type {code:#x}"))),
        };
        tags.push(Tag { name, index, value });
    }
    Ok((tags, version, p))
}

/// Windows-1252, as ptufile decodes ANSI strings (undefined bytes dropped).
fn cp1252(c: u8) -> char {
    const HIGH: [u16; 32] = [
        0x20AC, 0, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0, 0x017D, 0,
        0, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0, 0x017E, 0x0178,
    ];
    if (0x80..0xA0).contains(&c) {
        char::from_u32(HIGH[(c - 0x80) as usize] as u32).unwrap_or('\u{FFFD}')
    } else {
        c as char
    }
}

/// The last value of tag `name` that is not an array element (ptufile keeps the last).
pub fn tag<'a>(tags: &'a [Tag], name: &str) -> Option<&'a Value> {
    tags.iter().rev().find(|t| t.name == name && t.index < 0).map(|t| &t.value)
}

/// Python's round(): half to even.
fn round_even(v: f64) -> f64 {
    v.round_ties_even()
}

fn mask(tags: &[Tag], name: &str) -> u32 {
    match tag(tags, name).and_then(Value::as_i64) {
        Some(v) if (1..=32).contains(&v) => 1u32 << (v - 1),
        _ => 0,
    }
}

fn scan_info(kind: Kind, recs: &[u8], line_start: u32, line_stop: u32, frame_change: u32, lines_in_frame: i64) -> Info {
    let (maxbins, maxchannels) = if kind == Kind::Pt3 { (4096u32, 4u32) } else { (32768, 64) };
    let mut nb = 0u32;
    let (mut nphotons, mut nmarkers, mut nlines, mut nframes) = (0u64, 0u64, 0u64, 0u64);
    let mut overflow = 0u64;
    let mut active = 0u64;
    let mut time_in_lines = 0u64;
    let mut line_t0 = u64::MAX;
    let mut y: i64 = 0;
    let (mut skip_first, mut skip_last) = (false, false);
    let mut last_time = 0u32;
    for c in recs.as_chunks::<4>().0 {
        let r = decode(kind, u32::from_le_bytes(*c), &mut overflow);
        last_time = r.time;
        if r.special == 0 {
            nphotons += 1;
            if r.channel < maxchannels {
                active |= 1u64 << r.channel;
            }
            if r.dtime > nb && r.dtime < maxbins {
                nb = r.dtime;
            }
        } else if r.special == 2 {
            nmarkers += 1;
            let t = overflow + r.time as u64;
            if r.marker & frame_change != 0 {
                if lines_in_frame > y + 1 {
                    if nframes == 1 {
                        skip_first = true;
                    } else {
                        skip_last = true;
                    }
                } else {
                    skip_last = false;
                }
                if r.marker & line_stop == 0 {
                    line_t0 = u64::MAX;
                }
                y = 0;
            }
            if r.marker & line_stop != 0 {
                if line_t0 != u64::MAX && (lines_in_frame == 0 || lines_in_frame >= y) {
                    time_in_lines += t - line_t0;
                }
                line_t0 = u64::MAX;
            }
            if r.marker & line_start != 0 {
                line_t0 = t;
                if y == 0 {
                    nframes += 1;
                }
                y += 1;
                if lines_in_frame == 0 || lines_in_frame >= y {
                    nlines += 1;
                }
            }
        }
    }
    let (mut first, mut last) = (64u32, 0u32);
    for i in 0..64 {
        if active & (1u64 << i) != 0 {
            first = first.min(i);
            last = i;
        }
    }
    if first == 64 {
        first = 0;
        last = 0;
    }
    if nframes > 1 && y > 0 && lines_in_frame > y + 1 {
        skip_last = true;
    }
    if nframes == 0 {
        skip_first = false;
    } else {
        if skip_first {
            nframes -= 1;
        }
        if skip_last && nframes > 0 {
            nframes -= 1;
        }
    }
    let line_time = if nlines > 0 { (time_in_lines as f64 / nlines as f64).round() as u64 } else { 0 };
    Info {
        photons: nphotons, markers: nmarkers, frames: nframes, lines: nlines, channels_max: maxchannels,
        channels_active: active, channels_first: first, channels_last: last, bins_max: maxbins, bins_used: nb + 1,
        skip_first_frame: skip_first, line_time, acquisition_time: overflow + last_time as u64,
    }
}

/// ptufile's `sinusoidal_correction` (the amount as a percentage of the amplitude).
fn sinusoidal(sincorrect: f64, line_time: u64, pixels: u64) -> Result<Vec<u16>> {
    if !(sincorrect > 0.0 && sincorrect <= 100.0) || line_time < 2 || pixels < 2 || pixels >= u16::MAX as u64 {
        return Err(unsupported(format!("PTU: sinusoidal correction {sincorrect} for lines of {line_time} and {pixels} pixels")));
    }
    let limit = (-sincorrect / 100.0).asin();
    let step = (-limit - limit) / line_time as f64;
    let a: Vec<f64> = (0..line_time).map(|i| (i as f64 * step + limit).sin()).collect();
    let f = -0.5 * pixels as f64 / a[0];
    let a0 = a[0] * f;
    Ok(a.iter().map(|v| (v * f - a0) as u16).collect())
}

pub fn is_ptu(head: &[u8]) -> bool {
    head.len() >= 8 && &head[..8] == b"PQTTTR\0\0"
}

pub fn open(path: &Path) -> Result<Ptu> {
    let file = std::fs::File::open(path).map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", path.display())))?;
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let map = if len > 0 {
        Some(unsafe { memmap2::Mmap::map(&file) }.map_err(|e| Error::new(ErrorKind::Io, format!("{}: {e}", path.display())))?)
    } else {
        None
    };
    let b: &[u8] = map.as_deref().unwrap_or(&[]);
    let (tags, version, offset) = read_tags(b)?;
    let int = |n: &str| tag(&tags, n).and_then(Value::as_i64);
    let float = |n: &str| tag(&tags, n).and_then(Value::as_f64);
    let record_type = int("TTResultFormat_TTTRRecType").ok_or_else(|| corrupt("PTU: no TTResultFormat_TTTRRecType"))? as u32;
    let mode = int("Measurement_Mode").unwrap_or(0);
    let kind = match record_type {
        PT3 => Kind::Pt3,
        HT3V1 => Kind::Ht3v1,
        t if HT3.contains(&t) => Kind::Ht3,
        t => return Err(unsupported(format!("PTU: T2 or unknown records ({t:#010x}); only T3 records make an image"))),
    };
    if mode != 3 {
        return Err(unsupported(format!("PTU: measurement mode {mode}, not T3")));
    }
    if !matches!(int("TTResultFormat_BitsPerRecord"), Some(0) | Some(32) | None) {
        return Err(corrupt("PTU: records not of 32 bits"));
    }
    let submode = int("Measurement_SubMode").unwrap_or(0);
    let dims = int("ImgHdr_Dimensions");
    let ndim = if submode == 3 && dims.unwrap_or(3) == 3 {
        3
    } else if submode == 3 && dims == Some(4) {
        4
    } else {
        return Err(unsupported(format!("PTU: a point or line measurement (submode {submode}); images and z-stacks are read")));
    };
    let pix_x = int("ImgHdr_PixX").ok_or_else(|| unsupported("PTU: an image without ImgHdr_PixX"))?;
    let pix_y = int("ImgHdr_PixY").ok_or_else(|| unsupported("PTU: an image without ImgHdr_PixY"))?;
    if tag(&tags, "ImgHdr_LineStart").is_none() {
        return Err(unsupported("PTU: an image without line markers (old-style image reconstruction)"));
    }
    let (line_start, line_stop, frame_change) = (mask(&tags, "ImgHdr_LineStart"), mask(&tags, "ImgHdr_LineStop"), mask(&tags, "ImgHdr_Frame"));
    let count = int("TTResult_NumberOfRecords").unwrap_or(0);
    let available = (b.len() - offset) as u64 / 4;
    let records = if count <= 0 { available } else { (count as u64).min(available) };
    let recs = &b[offset..offset + records as usize * 4];
    let lines_in_frame = if ndim != 4 { pix_y.max(1) } else { 0 };
    let info = scan_info(kind, recs, line_start, line_stop, frame_change, lines_in_frame);
    let pixels = pix_x.max(1) as u64;
    let lines = pix_y.max(1) as u64;
    let gres = float("MeasDesc_GlobalResolution").ok_or_else(|| corrupt("PTU: no MeasDesc_GlobalResolution"))?;
    let tpp = float("ImgHdr_TimePerPixel");
    let pt = if tpp.unwrap_or(0.0) > 0.0 {
        tpp.unwrap() / gres / 1e3
    } else if info.lines > 0 {
        info.line_time as f64 / pixels as f64
    } else {
        1e-3 / gres
    };
    let pixel_time = (round_even(pt) as u64).max(1);
    let line_f = if let Some(tpp) = tpp {
        let mut lt = (pixels * pixel_time) as f64;
        let ptime = tpp / gres / 1e3;
        if ptime > 0.0 && (pixels as f64 * ptime - lt).abs() > ptime / 2.0 {
            lt = pixels as f64 * ptime;
        }
        lt
    } else if info.lines > 0 {
        info.line_time as f64
    } else {
        1e-3 / gres
    };
    let line_time = round_even(line_f) as u64;
    let channels = (1 + info.channels_last - info.channels_first).max(1) as usize;
    let bins = info.bins_used as usize;
    let planes = int("ImgHdr_PixZ").unwrap_or(1).max(1) as usize;
    let shape = if ndim == 4 {
        [(info.frames as usize / planes).max(1), planes, lines as usize, pixels as usize, channels, bins]
    } else {
        [(info.frames as usize).max(1), 1, lines as usize, pixels as usize, channels, bins]
    };
    let sin = float("ImgHdr_SinCorrection").unwrap_or(0.0);
    let pixel_at_time = if sin != 0.0 { Some(sinusoidal(sin, line_time, pixels)?) } else { None };
    let bidirectional = int("ImgHdr_BiDirect").unwrap_or(0) > 0;
    Ok(Ptu {
        path: path.to_path_buf(), tags, version, record_offset: offset as u64, records, record_type, kind, map, info, shape,
        ndim, pixel_time, line_time, bidirectional, pixel_at_time,
        line_start, line_stop, frame_change,
    })
}

/// Ranges of the histogram to make, as (start, stop) per axis of `Ptu::shape`.
pub type Selection = [(usize, usize); 6];

impl Ptu {
    fn recs(&self) -> &[u8] {
        let b: &[u8] = self.map.as_deref().unwrap_or(&[]);
        &b[self.record_offset as usize..(self.record_offset + self.records * 4) as usize]
    }

    /// The histogram of `sel` (frames, planes, lines, pixels, channels, bins; channels
    /// counted from the first channel with photons), counts of photons as u16 that wrap
    /// as ptufile's do, in C order of the selection's sizes (ptufile's `decode_image`).
    pub fn histogram(&self, sel: &Selection) -> Result<Vec<u16>> {
        let mut out = vec![0u16; sel.iter().map(|&(a, b)| b.saturating_sub(a)).product()];
        self.histogram_into(sel, &mut out)?;
        Ok(out)
    }

    /// `histogram` added into `out` (zeros, C order of the selection's sizes).
    pub fn histogram_into(&self, sel: &Selection, out: &mut [u16]) -> Result<()> {
        for (k, &(a, b)) in sel.iter().enumerate() {
            if a >= b || b > self.shape[k] {
                return Err(Error::new(ErrorKind::Malformed, format!("PTU: selection {a}..{b} of axis {k} of {}", self.shape[k])));
            }
        }
        let size: Vec<usize> = sel.iter().map(|&(a, b)| b - a).collect();
        if out.len() != size.iter().product::<usize>() {
            return Err(Error::new(ErrorKind::Malformed, format!("PTU: an output of {} counts for a selection of {size:?}", out.len())));
        }
        let st: [usize; 6] = {
            let mut s = [1usize; 6];
            for k in (0..5).rev() {
                s[k] = s[k + 1] * size[k + 1];
            }
            s
        };
        let (startt, stopt) = sel[0];
        let (startz, stopz) = sel[1];
        let (starty, stopy) = sel[2];
        let (startx, stopx) = (sel[3].0 as i64, sel[3].1 as i64);
        let first = self.info.channels_first;
        let (startc, stopc) = (sel[4].0 as u32 + first, sel[4].1 as u32 + first);
        let (starth, stoph) = (sel[5].0 as u32, sel[5].1 as u32);
        let nplanes = if self.ndim == 4 { self.shape[1] as i64 } else { 1 };
        let pixels = self.shape[3] as i64;
        let line_time = self.line_time as i64;
        let (lstart, lstop, fchange) = (self.line_start, self.line_stop, self.frame_change);
        let mut line_t0 = u64::MAX;
        let mut overflow = 0u64;
        let mut iframe: i64 = if self.info.skip_first_frame { -2 } else { -1 };
        let (mut it, mut iz, mut iy): (i64, i64, i64) = (-1, -1, -1);
        let mut base = 0usize; // offset of the current line in `out`
        let sin = self.pixel_at_time.as_deref();
        for c in self.recs().as_chunks::<4>().0 {
            let r = decode(self.kind, u32::from_le_bytes(*c), &mut overflow);
            let t = overflow + r.time as u64;
            if r.special == 0 {
                if line_t0 == u64::MAX || r.channel < startc || r.channel >= stopc || r.dtime < starth || r.dtime >= stoph {
                    continue;
                }
                let mut ix = t.wrapping_sub(line_t0) as i64;
                if self.bidirectional && iy % 2 == 1 {
                    ix = line_time - 1 - ix;
                }
                let ix = if ix < 0 || ix >= line_time {
                    continue;
                } else if let Some(s) = sin {
                    s[ix as usize] as i64
                } else {
                    ix * pixels / line_time
                };
                if ix >= startx && ix < stopx {
                    let k = base + (ix - startx) as usize * st[3] + (r.channel - startc) as usize * st[4] + (r.dtime - starth) as usize;
                    out[k] = out[k].wrapping_add(1);
                }
            } else if r.special == 2 {
                if r.marker & fchange != 0 {
                    line_t0 = u64::MAX;
                    iy = -1;
                }
                if r.marker & lstop != 0 {
                    line_t0 = u64::MAX;
                }
                if r.marker & lstart != 0 {
                    iy += 1;
                    if iy == 0 {
                        iframe += 1;
                        if iframe >= 0 {
                            it = iframe / nplanes;
                            iz = iframe % nplanes;
                            if it >= stopt as i64 {
                                break;
                            }
                        }
                    }
                    if iframe >= 0 && it >= startt as i64 && iz >= startz as i64 && iz < stopz as i64
                        && iy >= starty as i64 && iy < stopy as i64 {
                        line_t0 = t;
                        base = (it as usize - startt) * st[0] + (iz as usize - startz) * st[1] + (iy as usize - starty) * st[2];
                    } else {
                        line_t0 = u64::MAX;
                    }
                }
            }
        }
        Ok(())
    }
}
