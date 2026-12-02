//! A TIFF page's attributes (Workplan MR25, stage 2a), as tifffile's `TiffPage`
//! computes them from an IFD's tags: the data type, shape and axes, the strip or
//! tile layout, its data offsets and byte counts, and the key that groups pages of
//! one series (tifffile's `TiffPage.hash`).
//!
//! Not yet ported (named, so the parity check shows them): NDPI's McuStarts (the
//! JPEG restart markers tifffile turns into tiles), the image size read from a
//! JPEG header when a RAW file's IFD gives none, STK's UIC1 tag read again with
//! the plane count, and EER super-resolution.

use super::structure::{Header, Ifd, Reader, Tag};

/// The tags a page's attributes come from.
fn tag(ifd: &Ifd, code: u16) -> Option<&Tag> {
    ifd.tags.iter().find(|t| t.code == code)
}

fn first(r: &Reader, ifd: &Ifd, code: u16) -> Option<u64> {
    tag(ifd, code).and_then(|t| r.uints(t).ok()).and_then(|v| v.first().copied())
}

pub fn text(r: &Reader, ifd: &Ifd, code: u16) -> String {
    text_head(r, ifd, code, usize::MAX)
}

/// The first `n` bytes of an ASCII tag's value, up to a NUL.
fn text_head(r: &Reader, ifd: &Ifd, code: u16, n: usize) -> String {
    tag(ifd, code).and_then(|t| r.bytes(t, (t.count as usize).min(n)))
        .map(|b| {
            let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
            String::from_utf8_lossy(&b[..end]).into_owned()
        }).unwrap_or_default()
}

/// numpy's name for (sample format, bits per sample), as tifffile's SAMPLE_DTYPES.
pub fn dtype_of(sampleformat: u64, bits: &[u64]) -> Option<&'static str> {
    if bits.len() > 1 {
        return (sampleformat == 1 && bits == [5, 6, 5]).then_some("uint8");
    }
    let b = *bits.first()?;
    Some(match (sampleformat, b) {
        (1 | 4, 1) => "bool",
        (1 | 4, 2..=8) => "uint8",
        (1 | 4, 9..=16) => "uint16",
        (1 | 4, 17..=32) => "uint32",
        (1 | 4, 64) => "uint64",
        (2, 8) => "int8",
        (2, 16) => "int16",
        (2, 32) => "int32",
        (2, 64) => "int64",
        (3, 16) => "float16",
        (3, 24 | 32) => "float32",
        (3, 64) => "float64",
        (6, 64) => "complex64",
        (6, 128) => "complex128",
        _ => return None,
    })
}

/// One page as tifffile describes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Page {
    pub offset: u64,
    pub subfiletype: u64,
    pub imagewidth: u64,
    pub imagelength: u64,
    pub imagedepth: u64,
    pub tilewidth: u64,
    pub tilelength: u64,
    pub tiledepth: u64,
    pub samplesperpixel: u64,
    /// one value, or one per sample when they differ
    pub bitspersample: Vec<u64>,
    pub sampleformat: u64,
    pub rowsperstrip: u64,
    pub compression: u64,
    pub planarconfig: u64,
    pub fillorder: u64,
    pub photometric: u64,
    pub predictor: u64,
    pub extrasamples: Vec<u64>,
    pub dtype: Option<&'static str>,
    pub shape: Vec<u64>,
    pub axes: &'static str,
    /// (separate samples, depth, length, width, contiguous samples)
    pub shaped: [u64; 5],
    pub dataoffsets: Vec<u64>,
    pub databytecounts: Vec<u64>,
    /// the first ImageDescription, up to a NUL: of the chain's first page (and its
    /// SubIFDs) and Philips pages only, empty for the others
    pub description: String,
    /// the Software tag (of pages after the first: its first 64 bytes)
    pub software: String,
    /// SubSampling (YCbCr), when the tag is there
    pub subsampling: Option<Vec<u64>>,
    /// the TileWidth tag is there; ImageDepth and TileDepth both are
    pub tiled_tag: bool,
    pub depth_tags: bool,
    /// STK (UIC1tag) or LSM (CZ_LSMINFO) page
    pub stk_or_lsm: bool,
    /// NDPI: the JPEG header every restart interval (a tile) is decoded with
    pub jpegheader: Option<Vec<u8>>,
}

impl Page {
    /// The values tifffile's `TiffPage.hash` is made of (with the file's format).
    pub fn key(&self, h: &Header) -> Vec<u64> {
        let mut k = self.shaped.to_vec();
        k.extend([h.little as u64, h.big as u64, h.ndpi as u64, self.rowsperstrip, self.tilewidth,
                  self.tilelength, self.tiledepth, self.sampleformat]);
        k.extend(self.bitspersample.iter().copied());
        k.extend([self.fillorder, self.predictor, self.compression, 1000 + self.extrasamples.len() as u64]);
        k.extend(self.extrasamples.iter().copied());
        k.push(self.photometric);
        k
    }

    pub fn size(&self) -> u64 {
        self.shape.iter().product()
    }

    pub fn itemsize(&self) -> u64 {
        match self.dtype {
            Some("bool" | "uint8" | "int8") => 1,
            Some("uint16" | "int16" | "float16") => 2,
            Some("uint32" | "int32" | "float32") => 4,
            Some("uint64" | "int64" | "float64" | "complex64") => 8,
            Some("complex128") => 16,
            _ => 0,
        }
    }

    /// tifffile's `nbytes`: the page's pixels in bytes.
    pub fn nbytes(&self) -> u64 {
        self.size() * self.itemsize()
    }

    /// tifffile's `is_contiguous`: the pixels can be read in one piece from the
    /// first data offset.
    pub fn is_contiguous(&self) -> bool {
        if self.sampleformat == 5 || self.compression != 1 || self.bitspersample.len() != 1
            || !matches!(self.bitspersample[0], 8 | 16 | 32 | 64)
            || (self.samplesperpixel > 1 && !matches!(self.planarconfig, 1 | 2)) {
            return false;
        }
        if self.tiled_tag {
            if self.imagewidth != self.tilewidth || self.tilelength == 0
                || !self.imagelength.is_multiple_of(self.tilelength)
                || !self.tilewidth.is_multiple_of(16) || !self.tilelength.is_multiple_of(16) {
                return false;
            }
            if self.depth_tags && (self.imagelength != self.tilelength
                || self.tiledepth == 0 || !self.imagedepth.is_multiple_of(self.tiledepth)) {
                return false;
            }
        }
        let (o, b) = (&self.dataoffsets, &self.databytecounts);
        if o.is_empty() {
            return false;
        }
        if o.len() == 1 || self.stk_or_lsm {
            return true;
        }
        if b.iter().sum::<u64>() != self.nbytes() {
            return false;
        }
        (0..o.len() - 1).all(|i| b.get(i).is_some_and(|&n| n != 0 && o[i] + n == o[i + 1]))
    }

    pub fn is_subsampled(&self) -> bool {
        match &self.subsampling {
            Some(s) => s.as_slice() != [1, 1],
            None => self.photometric == 6,
        }
    }

    /// tifffile's `is_final`: stored as it is read (no predictor, no fill order, no subsampling).
    pub fn is_final(&self) -> bool {
        self.is_contiguous() && self.fillorder == 1 && self.predictor == 1 && !self.is_subsampled()
    }
}

/// The page of `ifd`. `index`: its place in the chain; `lsm`, `vista`, `philips`:
/// whether the file's first page is one of those (tifffile applies their fixes to
/// every page of such a file).
pub fn page(r: &Reader, ifd: &Ifd, index: usize, file_lsm: bool, file_vista: bool, file_philips: bool) -> Page {
    if ifd.tags.is_empty() || (ifd.tags.len() == 1 && ifd.tags[0].code == 52545) {
        // no tags (FIBICS writes such IFDs), or only a C2PA manifest: tifffile stops
        // there and the page keeps its defaults (no data type, no shape, no data)
        return Page {
            offset: ifd.offset, subfiletype: 0, imagewidth: 0, imagelength: 0, imagedepth: 1, tilewidth: 0,
            tilelength: 0, tiledepth: 1, samplesperpixel: 1, bitspersample: vec![1], sampleformat: 1,
            rowsperstrip: (1 << 32) - 1, compression: 1, planarconfig: 1, fillorder: 1, photometric: 0,
            predictor: 1, extrasamples: Vec::new(), dtype: None, shape: Vec::new(), axes: "",
            shaped: [0; 5], dataoffsets: Vec::new(), databytecounts: Vec::new(), description: String::new(),
            software: String::new(), subsampling: None, tiled_tag: false, depth_tags: false,
            stk_or_lsm: false, jpegheader: None,
        };
    }
    let get = |code: u16, default: u64| first(r, ifd, code).unwrap_or(default);
    let has = |code: u16| tag(ifd, code).is_some();
    // the Software tag's beginning is all the checks need, but the first page's is
    // kept whole (ScanImage writes its settings there, tens of KB on every page)
    let software = if index == 0 { text(r, ifd, 305) } else { text_head(r, ifd, 305, 64) };
    // the description is read for the first page (the file's kind, its metadata);
    // tifffile reads the others' only when asked, and they can be large (ScanImage)
    let description = if index == 0 || software.starts_with("Philips DP") { text(r, ifd, 270) } else { String::new() };
    let is_lsm = has(34412);
    let is_vista = software == "ISS Vista";
    let is_philips = software.starts_with("Philips DP") && description.trim_end().ends_with("</DataObject>");
    let is_indica = software.starts_with("IndicaLabsImageWriter");
    let mut p = Page {
        offset: ifd.offset,
        subfiletype: get(254, 0),
        imagewidth: get(256, 0),
        imagelength: get(257, 0),
        imagedepth: get(32997, 1),
        tilewidth: get(322, 0),
        tilelength: get(323, 0),
        tiledepth: get(32998, 1),
        samplesperpixel: get(277, 1),
        bitspersample: vec![1],
        sampleformat: 1,
        rowsperstrip: get(278, (1 << 32) - 1),
        compression: get(259, 1),
        planarconfig: get(284, 1),
        fillorder: get(266, 1),
        photometric: get(262, 0),
        predictor: get(317, 1),
        extrasamples: tag(ifd, 338).and_then(|t| r.uints(t).ok()).unwrap_or_default(),
        dtype: None,
        shape: Vec::new(),
        axes: "YX",
        shaped: [1, 1, 1, 1, 1],
        dataoffsets: Vec::new(),
        databytecounts: Vec::new(),
        description,
        software,
        subsampling: tag(ifd, 530).and_then(|t| r.uints(t).ok()),
        tiled_tag: has(322),
        depth_tags: has(32997) && has(32998),
        stk_or_lsm: has(33628) || has(34412),
        jpegheader: None,
    };
    if p.subfiletype == 0 {
        match first(r, ifd, 255) {
            Some(2) => p.subfiletype = 1,
            Some(3) => p.subfiletype = 2,
            _ => {}
        }
    }
    let offsets = |codes: [u16; 3]| -> Vec<u64> {
        for c in codes {
            if let Some(t) = tag(ifd, c) {
                return r.uints(t).unwrap_or_default();
            }
        }
        Vec::new()
    };
    p.dataoffsets = offsets([324, 273, 513]);
    p.databytecounts = offsets([325, 279, 514]);
    if matches!(p.compression, 2..=4) && p.dataoffsets.len() == 1 && p.dataoffsets[0] > 0
        && (p.databytecounts.is_empty() || p.databytecounts[0] == 0) {
        // a single CCITT strip without its length: up to the next IFD, else the end
        let start = p.dataoffsets[0];
        p.databytecounts = vec![if ifd.next > start { ifd.next - start } else { r.len - start }];
    }
    let mut bits_fixed = false;
    if p.compression == 6 {
        // old-style JPEG (libtiff's hack)
        if !has(262) || p.photometric == 2 {
            p.photometric = 6;
        }
        if !has(258) {
            p.bitspersample = vec![8];
            bits_fixed = true;
        }
        if !has(277) && matches!(p.photometric, 0 | 1 | 2 | 6) {
            p.samplesperpixel = 3;
        }
    } else if is_lsm || (index != 0 && file_lsm) {
        if p.compression == 1 && p.predictor != 1 {
            p.predictor = 1;
        }
    } else if is_vista || (index != 0 && file_vista) {
        p.imagedepth = 1;
    } else if is_philips || (index != 0 && file_philips) {
        p.imagedepth = 1;
        p.tiledepth = 1;
    }
    if p.compression == 1 && p.predictor != 1 {
        p.predictor = 1;
    }
    // BitsPerSample
    if let Some(t) = tag(ifd, 258) {
        let mut v = r.uints(t).unwrap_or_default();
        if (is_lsm || (index != 0 && file_lsm)) && t.count == 2 {
            // old LSM writers point two 16-bit values elsewhere although they fit
            let packed = (v[0] as u32 & 0xFFFF) | ((v[1] as u32) << 16);
            if let Ok(b) = r.read_at(packed as u64, 4) {
                if b.len() == 4 {
                    v = vec![r.u16(&b[0..2]) as u64, r.u16(&b[2..4]) as u64];
                }
            }
        }
        if !bits_fixed && !v.is_empty() {
            if t.count == 1 {
                p.bitspersample = vec![v[0]];
            } else {
                let v: Vec<u64> = v.into_iter().take(p.samplesperpixel as usize).collect();
                p.bitspersample = if v.iter().any(|&x| x != v[0]) { v } else { vec![v[0]] };
            }
        }
    }
    // SampleFormat
    if let Some(t) = tag(ifd, 339) {
        let v = r.uints(t).unwrap_or_default();
        if !v.is_empty() {
            p.sampleformat = if t.count == 1 {
                v[0]
            } else {
                let v: Vec<u64> = v.into_iter().take(p.samplesperpixel as usize).collect();
                v[0]
            };
        }
    } else if p.bitspersample == [32] && (is_indica) {
        p.sampleformat = 3;
    }
    if has(322) {
        p.rowsperstrip = 0;
    } else if has(257) {
        if !has(278) || tag(ifd, 278).is_some_and(|t| t.count > 1) {
            p.rowsperstrip = p.imagelength;
        }
        p.rowsperstrip = p.rowsperstrip.min(p.imagelength);
    }
    p.dtype = dtype_of(p.sampleformat, &p.bitspersample);
    let (l, w, d, s) = (p.imagelength, p.imagewidth, p.imagedepth, p.samplesperpixel);
    if p.photometric == 2 || s > 1 {
        if p.planarconfig == 1 {
            p.shaped = [1, d, l, w, s];
            if d == 1 {
                p.shape = vec![l, w, s];
                p.axes = "YXS";
            } else {
                p.shape = vec![d, l, w, s];
                p.axes = "ZYXS";
            }
        } else {
            p.shaped = [s, d, l, w, 1];
            if d == 1 {
                p.shape = vec![s, l, w];
                p.axes = "SYX";
            } else {
                p.shape = vec![s, d, l, w];
                p.axes = "SZYX";
            }
        }
    } else {
        p.shaped = [1, d, l, w, 1];
        if d == 1 {
            p.shape = vec![l, w];
            p.axes = "YX";
        } else {
            p.shape = vec![d, l, w];
            p.axes = "ZYX";
        }
    }
    if p.databytecounts.is_empty() {
        p.databytecounts = vec![p.size() * (p.bitspersample[0] / 8)];
    }
    if l > 0 && p.rowsperstrip > 0 && !is_lsm {
        let mut maxstrips = l.div_ceil(p.rowsperstrip) * p.imagedepth;
        if p.planarconfig == 2 {
            maxstrips *= p.samplesperpixel;
        }
        p.databytecounts.truncate(maxstrips as usize);
        p.dataoffsets.truncate(maxstrips as usize);
    }
    // NDPI: its one JPEG cut at the restart markers (McuStarts) into tiles
    if has(65426) && has(65420) && has(271) {
        if let (Some(t), Some(&off0), Some(&size)) = (tag(ifd, 65426), p.dataoffsets.first(), p.databytecounts.first()) {
            let mut m: Vec<u64> = r.uints(t).unwrap_or_default();
            if let Some(h) = tag(ifd, 65432) {
                for (x, hi) in m.iter_mut().zip(r.uints(h).unwrap_or_default()) {
                    *x += hi << 32;
                }
            }
            let valid = !m.is_empty() && 0 < m[0] && m[0] < size && *m.last().unwrap() < size
                && m.windows(2).all(|w| w[1] > w[0]);
            if valid {
                if let Some((tl, tw, header)) = r.read_at(off0, m[0] as usize).ok()
                    .and_then(|b| ndpi_jpeg_tile(&b)) {
                    p.tilelength = tl;
                    p.tilewidth = tw;
                    p.jpegheader = Some(header);
                    let mut counts: Vec<u64> = m.windows(2).map(|w| w[1] - w[0]).collect();
                    counts.push(size - m[m.len() - 1]);
                    p.databytecounts = counts;
                    p.dataoffsets = m.iter().map(|x| x + off0).collect();
                }
            }
        }
    }
    p
}

/// tifffile's `ndpi_jpeg_tile`: (tile length, tile width, the JPEG header patched
/// to one restart interval) of a JPEG with restart markers; None without DRI, SOF0
/// and SOS.
pub fn ndpi_jpeg_tile(jpeg: &[u8]) -> Option<(u64, u64, Vec<u8>)> {
    let be16 = |i: usize| -> Option<u64> { jpeg.get(i..i + 2).map(|b| u16::from_be_bytes([b[0], b[1]]) as u64) };
    let (mut interval, mut sof, mut sos) = (0u64, 0usize, 0usize);
    let (mut mw, mut mh) = (1u64, 1u64);
    let mut i = 0usize;
    while i < jpeg.len() {
        let marker = be16(i)?;
        i += 2;
        if marker == 0xFFD8 || (0xFFD0..=0xFFD7).contains(&marker) || marker == 0xFF01 {
            continue;
        }
        if marker == 0xFFD9 {
            break;
        }
        let length = be16(i)? as usize;
        i += 2;
        if marker == 0xFFDD {
            interval = be16(i)?;
        } else if marker == 0xFFC0 {
            sof = i + 1;
            let n = *jpeg.get(i + 5)? as usize;
            i += 6;
            mw = 1;
            mh = 1;
            for _ in 0..n {
                let factor = *jpeg.get(i + 1)? as u64;
                i += 3;
                mw = mw.max(factor >> 4);
                mh = mh.max(factor & 0xF);
            }
            mw *= 8;
            mh *= 8;
            i = sof - 1;
        } else if marker == 0xFFDA {
            sos = i + length - 2;
            break;
        }
        i += length.checked_sub(2)?;
    }
    if interval == 0 || sof == 0 || sos == 0 {
        return None;
    }
    let (tl, tw) = (mh, interval * mw);
    if tl > 65535 || tw > 65535 || sof + 4 > sos || sos > jpeg.len() {
        return None;
    }
    let mut h = jpeg[..sof].to_vec();
    h.extend((tl as u16).to_be_bytes());
    h.extend((tw as u16).to_be_bytes());
    h.extend(&jpeg[sof + 4..sos]);
    Some((tl, tw, h))
}
