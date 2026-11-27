//! Where each frame's bytes are, found without reading the pixels.
//!
//! **Native (uncompressed) pixel data:** frame k starts k frame-lengths into the
//! value. One-bit data counts as frames only when they end on byte boundaries.
//!
//! **Encapsulated pixel data**, in this order:
//! 1. **Extended Offset Table** (7FE0,0001): one 64-bit offset per frame, counted
//!    from the first fragment's item tag.
//! 2. **Basic Offset Table**, when it is not empty: the same, with 32-bit offsets.
//! 3. **One frame:** every fragment belongs to it.
//! 4. **As many fragments as frames:** one each.
//! 5. **Codestream starts:** a fragment that begins a JPEG, JPEG-LS, JPEG 2000 or
//!    JPEG XL codestream begins a frame. Only the first bytes of each fragment
//!    are read. The count of starts must equal the number of frames.
//!
//! An offset table that names a place inside a fragment, or a count that does
//! not match, is an error naming both.
//!
//! A frame is a list of byte ranges, one per fragment. Whole-slide frames have a
//! single range, which the native engine reads directly.

use crate::dicom::error::{DicomError, ErrorKind, Result};
use crate::dicom::parse::{DicomFile, Fragment, Value, PIXEL_DATA};
use crate::dicom::value::{convert, Converted};
use crate::dicom::vr::Vr;

pub const NUMBER_OF_FRAMES: u32 = 0x0028_0008;
pub const ROWS: u32 = 0x0028_0010;
pub const COLUMNS: u32 = 0x0028_0011;
pub const SAMPLES_PER_PIXEL: u32 = 0x0028_0002;
pub const BITS_ALLOCATED: u32 = 0x0028_0100;
pub const EXTENDED_OFFSET_TABLE: u32 = 0x7FE0_0001;
pub const PHOTOMETRIC: u32 = 0x0028_0004;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameIndex {
    /// Per frame, its byte ranges (offset, length) in order.
    pub frames: Vec<Vec<(u64, u64)>>,
    /// The ranges point into the inflated data set (deflated files), not the file.
    pub in_memory: bool,
    /// How the frames were found: "native", "extended offset table",
    /// "basic offset table", "single frame", "one fragment per frame", "codestream starts".
    pub method: &'static str,
}

impl FrameIndex {
    /// True when every frame is one range.
    pub fn contiguous(&self) -> bool {
        self.frames.iter().all(|f| f.len() == 1)
    }
}

impl DicomFile {
    fn int(&self, tag: u32) -> Option<i64> {
        let el = self.get(tag)?;
        let b = self.value_bytes(el).ok()?;
        convert(el.vr, &b, self.encoding.little).first_int()
    }

    fn text(&self, tag: u32) -> Option<String> {
        let el = self.get(tag)?;
        let b = self.value_bytes(el).ok()?;
        convert(el.vr, &b, self.encoding.little).first_text()
    }

    /// NumberOfFrames, 1 when absent.
    pub fn number_of_frames(&self) -> u64 {
        self.int(NUMBER_OF_FRAMES).filter(|&n| n > 0).unwrap_or(1) as u64
    }

    pub fn frame_index(&self) -> Result<FrameIndex> {
        let el = self.get(PIXEL_DATA).ok_or_else(|| {
            DicomError::new(ErrorKind::Unsupported, "the file has no Pixel Data (7FE0,0010)")
        })?;
        let n = self.number_of_frames();
        let in_memory = self.memory.is_some();
        match &el.value {
            Value::Fragments(fr) => self.encapsulated(&fr.offset_table, &fr.items, n, in_memory),
            Value::Deferred | Value::Bytes(_) => {
                let need = |t: u32, what: &str| {
                    self.int(t).filter(|&v| v > 0).ok_or_else(|| {
                        DicomError::new(ErrorKind::Malformed, format!("native pixel data without {what}"))
                            .with_tag(t)
                    })
                };
                let rows = need(ROWS, "Rows")? as u64;
                let cols = need(COLUMNS, "Columns")? as u64;
                let spp = self.int(SAMPLES_PER_PIXEL).unwrap_or(1).max(1) as u64;
                let bits = need(BITS_ALLOCATED, "Bits Allocated")? as u64;
                // uncompressed YBR_FULL_422 holds two samples per pixel (PS3.3 C.7.6.3.1.2)
                let samples = if spp == 3 && self.text(PHOTOMETRIC).as_deref() == Some("YBR_FULL_422") {
                    rows * cols * 2
                } else {
                    rows * cols * spp
                };
                let frame_len = if bits.is_multiple_of(8) {
                    samples * bits / 8
                } else if n == 1 {
                    (samples * bits).div_ceil(8)
                } else if (samples * bits).is_multiple_of(8) {
                    samples * bits / 8
                } else {
                    return Err(DicomError::new(ErrorKind::Unsupported, format!(
                        "{n} frames of {bits}-bit pixels that do not end on byte boundaries")));
                };
                let total = el.length as u64;
                if total < n * frame_len {
                    return Err(DicomError::new(ErrorKind::Malformed, format!(
                        "the pixel data holds {total} bytes, {n} frames of {rows} x {cols} x {spp} need {}",
                        n * frame_len)).with_tag(PIXEL_DATA).at(el.offset));
                }
                Ok(FrameIndex {
                    frames: (0..n).map(|k| vec![(el.offset + k * frame_len, frame_len)]).collect(),
                    in_memory,
                    method: "native",
                })
            }
            Value::Sequence(_) => Err(DicomError::new(ErrorKind::Malformed, "Pixel Data is a sequence")),
        }
    }

    fn encapsulated(&self, bot: &[u8], items: &[Fragment], n: u64, in_memory: bool) -> Result<FrameIndex> {
        if items.is_empty() {
            return Err(DicomError::new(ErrorKind::Malformed, "encapsulated pixel data without fragments")
                .with_tag(PIXEL_DATA));
        }
        let range = |f: &Fragment| (f.offset, f.length as u64);
        let first = items[0].item_offset;
        let from_starts = |starts: &[u64], what: &'static str| -> Result<FrameIndex> {
            let mut idx = Vec::with_capacity(starts.len());
            for (k, &s) in starts.iter().enumerate() {
                match items.binary_search_by_key(&(first + s), |f| f.item_offset) {
                    Ok(i) => idx.push(i),
                    Err(_) => {
                        return Err(DicomError::new(ErrorKind::Malformed, format!(
                            "the {what} gives frame {k} the offset {s}, which is not the start of a fragment"))
                            .with_tag(PIXEL_DATA))
                    }
                }
            }
            if idx.windows(2).any(|w| w[1] <= w[0]) {
                return Err(DicomError::new(ErrorKind::Malformed, format!("the {what} is not increasing")));
            }
            let mut frames = Vec::with_capacity(idx.len());
            for (k, &i) in idx.iter().enumerate() {
                let j = idx.get(k + 1).copied().unwrap_or(items.len());
                frames.push(items[i..j].iter().map(range).collect());
            }
            Ok(FrameIndex { frames, in_memory, method: what })
        };
        // 1. Extended Offset Table
        if let Some(eot) = self.get(EXTENDED_OFFSET_TABLE) {
            let b = self.value_bytes(eot)?;
            let starts = match convert(Vr::UV, &b, self.encoding.little) {
                Converted::UInt(v) => v,
                _ => Vec::new(),
            };
            if starts.len() as u64 != n {
                return Err(DicomError::new(ErrorKind::Malformed, format!(
                    "the extended offset table lists {} frames, Number of Frames is {n}", starts.len()))
                    .with_tag(EXTENDED_OFFSET_TABLE));
            }
            return from_starts(&starts, "extended offset table");
        }
        // 2. Basic Offset Table
        if !bot.is_empty() {
            let starts: Vec<u64> = match convert(Vr::UL, bot, self.encoding.little) {
                Converted::UInt(v) => v,
                _ => Vec::new(),
            };
            if starts.len() as u64 == n {
                return from_starts(&starts, "basic offset table");
            }
            // a table of the wrong length: fall through to the other methods
        }
        // 3. one frame
        if n == 1 {
            return Ok(FrameIndex { frames: vec![items.iter().map(range).collect()], in_memory,
                                   method: "single frame" });
        }
        // 4. one fragment per frame
        if items.len() as u64 == n {
            return Ok(FrameIndex { frames: items.iter().map(|f| vec![range(f)]).collect(), in_memory,
                                   method: "one fragment per frame" });
        }
        // 5. codestream starts
        let mut starts = Vec::new();
        for (i, f) in items.iter().enumerate() {
            let head = self.read_at(f.offset, (f.length as u64).min(12))?;
            if is_codestream_start(&head) {
                starts.push(i);
            }
        }
        if starts.first() == Some(&0) && starts.len() as u64 == n {
            let mut frames = Vec::with_capacity(starts.len());
            for (k, &i) in starts.iter().enumerate() {
                let j = starts.get(k + 1).copied().unwrap_or(items.len());
                frames.push(items[i..j].iter().map(range).collect());
            }
            return Ok(FrameIndex { frames, in_memory, method: "codestream starts" });
        }
        Err(DicomError::new(ErrorKind::Malformed, format!(
            "{n} frames in {} fragments, no offset table, and {} fragments begin a codestream",
            items.len(), starts.len())).with_tag(PIXEL_DATA))
    }

    /// A frame's bytes, its fragments joined.
    pub fn frame_bytes(&self, index: &FrameIndex, k: usize) -> Result<Vec<u8>> {
        let ranges = index.frames.get(k).ok_or_else(|| {
            DicomError::new(ErrorKind::Malformed, format!("frame {k} of {}", index.frames.len()))
        })?;
        let mut out = Vec::with_capacity(ranges.iter().map(|r| r.1 as usize).sum());
        for &(o, l) in ranges {
            out.extend(self.read_at(o, l)?);
        }
        Ok(out)
    }
}

fn is_codestream_start(b: &[u8]) -> bool {
    b.starts_with(&[0xFF, 0xD8])                                   // JPEG, JPEG-LS (SOI)
        || b.starts_with(&[0xFF, 0x4F, 0xFF, 0x51])                // JPEG 2000 / HTJ2K codestream
        || b.starts_with(&[0, 0, 0, 0x0C, b'j', b'P', b' ', b' ']) // JP2 file
        || b.starts_with(&[0xFF, 0x0A])                            // JPEG XL codestream
        || b.starts_with(&[0, 0, 0, 0x0C, b'J', b'X', b'L', b' ']) // JPEG XL container
}
