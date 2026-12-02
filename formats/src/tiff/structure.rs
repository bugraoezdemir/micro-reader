//! A TIFF file's structure (Workplan WP20, task MR25, stage 1): the header, the
//! chain of image file directories (IFDs) with every tag, and the SubIFDs, for
//! classic TIFF, BigTIFF and Hamamatsu NDPI (classic TIFF with 64-bit offsets:
//! an 8-byte next-IFD offset, and 4 high bytes per tag after the IFD).
//!
//! As tifffile reads them (its `TiffFile`, `TiffPages._seek`, `TiffPage.__init__`,
//! `TiffTag.fromfile`), which micro-reader's TIFF backends use today and which stays
//! the reference in tests until the port replaces it (decision V-3 = a).

use std::borrow::Cow;
use std::collections::HashSet;
use std::fs::File;
use std::path::Path;

use crate::error::{Error, ErrorKind, Result};

/// More tags than this in one IFD is a corrupted tag list (tifffile's limit).
pub const MAX_TAGS: u64 = 4096;
/// Tags whose value field is always an offset (tifffile's TAG_READERS: tags with
/// readers of their own), however small the value.
pub const READ_TAGS: [u16; 33] = [301, 320, 33723, 33628, 33629, 33630, 33631, 34118, 34361, 34362, 34363,
                                  34386, 34412, 34680, 34682, 37706, 37724, 33923, 43314, 40100, 50288, 50296,
                                  50839, 51123, 33471, 33560, 34665, 34853, 40965, 51192, 65426, 65432, 65439];

/// The TIFF data types: (code, size of one value in bytes).
pub fn type_size(dtype: u16) -> Option<u64> {
    Some(match dtype {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        5 | 10 | 12 | 16 | 17 | 18 => 8,
        _ => return None,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub little: bool,
    /// BigTIFF (version 43)
    pub big: bool,
    /// NDPI: classic TIFF with 64-bit IFD and tag offsets
    pub ndpi: bool,
    pub first: u64,
}

/// A tag value stored inside its entry: at most 8 bytes, kept without an allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inline {
    len: u8,
    b: [u8; 8],
}

impl Inline {
    pub fn new(s: &[u8]) -> Inline {
        let mut b = [0u8; 8];
        let n = s.len().min(8);
        b[..n].copy_from_slice(&s[..n]);
        Inline { len: n as u8, b }
    }
}

impl std::ops::Deref for Inline {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.b[..self.len as usize]
    }
}

/// One tag entry.
#[derive(Debug, Clone, PartialEq)]
pub struct Tag {
    pub code: u16,
    pub dtype: u16,
    pub count: u64,
    /// where the value's bytes are in the file (inside the entry when they fit)
    pub value_offset: u64,
    /// the value's bytes when they are inside the entry (else read from `value_offset`)
    pub raw: Option<Inline>,
    /// NDPI: one LONG (or SLONG, IFD) whose high bytes are set, a 64-bit value
    pub wide: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Ifd {
    pub offset: u64,
    pub tags: Vec<Tag>,
    /// the next IFD's offset as written (0: the last)
    pub next: u64,
    /// the IFDs the SubIFDs tag (330) points to
    pub subifds: Vec<Ifd>,
    /// tags left out for a value offset outside the file (tifffile logs each)
    pub dropped: Vec<u16>,
}

pub struct TiffStructure {
    pub header: Header,
    pub ifds: Vec<Ifd>,
    /// why the chain stopped early, when it did (tifffile logs these and stops too)
    pub warnings: Vec<String>,
}

/// An open TIFF file and, on Windows, its memory map: the structure is read from
/// the map there (a `ReadFile` per 4 KB block costs microseconds, and the IFDs of a
/// Micro-Manager stack are spread over gigabytes, one block each). Not on other
/// systems: `pread` is cheap there, and a file shortened by another process while
/// mapped would end the process (SIGBUS); Windows refuses to shorten a mapped file.
/// The map is for parsing: `unmap` it before keeping the file open (a mapped file
/// cannot be rewritten while the map exists, a file handle does not stop that).
pub struct Mapped {
    pub file: File,
    pub len: u64,
    map: Option<memmap2::Mmap>,
}

impl Mapped {
    pub fn open(path: &Path) -> std::io::Result<Mapped> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        #[cfg(windows)]
        // SAFETY: read only; Windows does not let another process shorten the file
        // while the map exists, and this process never writes it
        let map = if len > 0 { unsafe { memmap2::Mmap::map(&file) }.ok() } else { None };
        #[cfg(not(windows))]
        let map = None;
        Ok(Mapped { file, len, map })
    }

    pub fn reader(&self, header: Header) -> Reader<'_> {
        Reader { f: &self.file, len: self.len, header, cache: Default::default(), map: self.map.as_deref() }
    }

    /// The file without its map: reads go through the file from now on.
    pub fn unmap(&mut self) {
        self.map = None;
    }
}

pub struct Reader<'a> {
    f: &'a File,
    pub len: u64,
    pub header: Header,
    /// recently read 4 KB blocks (an IFD, its tag values and the next IFD are
    /// usually close together: one read each instead of one per value)
    cache: std::cell::RefCell<Vec<(u64, std::rc::Rc<Vec<u8>>)>>,
    /// the file's bytes when mapped (`Mapped`): read from here, no cache
    map: Option<&'a [u8]>,
}

/// The block size and count of the reader's cache.
const BLOCK: u64 = 4096;
const BLOCKS: usize = 32;
/// Reads this large go through the file even when it is mapped: one copy is faster
/// than a page fault per 4 KB (a Micro-Manager stack's 8 MB description).
const LARGE: usize = 256 << 10;

impl<'a> Reader<'a> {
    pub fn new(f: &'a File, len: u64, header: Header) -> Self {
        Self { f, len, header, cache: Default::default(), map: None }
    }

    fn block(&self, at: u64) -> std::io::Result<std::rc::Rc<Vec<u8>>> {
        let mut c = self.cache.borrow_mut();
        if let Some(k) = c.iter().position(|(b, _)| *b == at) {
            let e = c.remove(k);
            let v = e.1.clone();
            c.insert(0, e);
            return Ok(v);
        }
        drop(c);
        let v = std::rc::Rc::new(self.read_direct(at, BLOCK as usize)?);
        let mut c = self.cache.borrow_mut();
        c.insert(0, (at, v.clone()));
        c.truncate(BLOCKS);
        Ok(v)
    }

    /// `n` bytes at `offset` (fewer at the end of the file).
    pub fn read_at(&self, offset: u64, n: usize) -> std::io::Result<Vec<u8>> {
        let n = n.min(self.len.saturating_sub(offset) as usize);
        if let Some(m) = self.map.filter(|_| n < LARGE) {
            let at = offset.min(m.len() as u64) as usize;
            return Ok(m[at..(at + n).min(m.len())].to_vec());
        }
        if n == 0 || n > 2 * BLOCK as usize {
            return self.read_direct(offset, n);
        }
        let end = offset + n as u64;
        let mut out = Vec::with_capacity(n);
        let mut pos = offset;
        while pos < end {
            let at = pos / BLOCK * BLOCK;
            let block = self.block(at)?;
            let start = (pos - at) as usize;
            if start >= block.len() {
                break;
            }
            let take = (block.len() - start).min((end - pos) as usize);
            out.extend_from_slice(&block[start..start + take]);
            pos += take as u64;
        }
        Ok(out)
    }

    /// `read_at`, borrowed from the map when the file is mapped (no copy).
    pub fn slice_at(&self, offset: u64, n: usize) -> std::io::Result<Cow<'a, [u8]>> {
        if let Some(m) = self.map.filter(|_| n < LARGE) {
            let n = n.min(self.len.saturating_sub(offset) as usize);
            let at = offset.min(m.len() as u64) as usize;
            return Ok(Cow::Borrowed(&m[at..(at + n).min(m.len())]));
        }
        self.read_at(offset, n).map(Cow::Owned)
    }

    /// The first `n` bytes (at most) of a tag's value: from its entry, else from the
    /// file (None when that read fails).
    pub fn bytes<'s>(&'s self, t: &'s Tag, n: usize) -> Option<Cow<'s, [u8]>> {
        match &t.raw {
            Some(b) => Some(Cow::Borrowed(&b[..n.min(b.len())])),
            None => self.slice_at(t.value_offset, n).ok(),
        }
    }

    fn read_direct(&self, offset: u64, n: usize) -> std::io::Result<Vec<u8>> {
        let n = n.min(self.len.saturating_sub(offset) as usize);
        let mut buf = vec![0u8; n];
        let mut done = 0;
        while done < n {
            #[cfg(windows)]
            let k = std::os::windows::fs::FileExt::seek_read(self.f, &mut buf[done..], offset + done as u64)?;
            #[cfg(unix)]
            let k = std::os::unix::fs::FileExt::read_at(self.f, &mut buf[done..], offset + done as u64)?;
            if k == 0 {
                break;
            }
            done += k;
        }
        buf.truncate(done);
        Ok(buf)
    }

    pub fn u16(&self, b: &[u8]) -> u16 {
        let a = [b[0], b[1]];
        if self.header.little { u16::from_le_bytes(a) } else { u16::from_be_bytes(a) }
    }

    pub fn u32(&self, b: &[u8]) -> u32 {
        let a = [b[0], b[1], b[2], b[3]];
        if self.header.little { u32::from_le_bytes(a) } else { u32::from_be_bytes(a) }
    }

    pub fn u64(&self, b: &[u8]) -> u64 {
        let a: [u8; 8] = b[..8].try_into().unwrap();
        if self.header.little { u64::from_le_bytes(a) } else { u64::from_be_bytes(a) }
    }

    fn offset_size(&self) -> usize {
        if self.header.big || self.header.ndpi { 8 } else { 4 }
    }

    fn offset_of(&self, b: &[u8]) -> u64 {
        if self.offset_size() == 8 { self.u64(b) } else { self.u32(b) as u64 }
    }

    /// The IFD at `offset`: its tags and the next IFD's offset.
    pub fn ifd(&self, offset: u64) -> Result<Ifd> {
        let h = self.header;
        let (nsize, tsize) = if h.big { (8usize, 20usize) } else { (2, 12) };
        let head = self.slice_at(offset, nsize)?;
        if head.len() < nsize {
            return Err(Error::new(ErrorKind::Truncated, format!("corrupted tag list @{offset}")));
        }
        let tagno = if h.big { self.u64(&head) } else { self.u16(&head) as u64 };
        if tagno > MAX_TAGS {
            return Err(Error::new(ErrorKind::Malformed, format!("suspicious number of tags {tagno}")));
        }
        let n = tagno as usize;
        let osize = self.offset_size();
        let body = self.slice_at(offset + nsize as u64, n * tsize + osize)?;
        if body.len() < n * tsize {
            return Err(Error::new(ErrorKind::Truncated, "corrupted IFD structure"));
        }
        let next = if body.len() >= n * tsize + osize { self.offset_of(&body[n * tsize..n * tsize + osize]) } else { 0 };
        // NDPI: the high 4 bytes of each entry's value / offset follow the next-IFD offset
        let high = if h.ndpi {
            let b = self.slice_at(offset + nsize as u64 + (n * tsize) as u64 + 8, 4 * n)?;
            if b.len() < 4 * n { None } else { Some(b) }
        } else {
            None
        };
        let mut tags = Vec::with_capacity(n);
        let mut dropped: Vec<u16> = Vec::new();
        for i in 0..n {
            let e = &body[i * tsize..(i + 1) * tsize];
            let entry_offset = offset + nsize as u64 + (i * tsize) as u64;
            let code = self.u16(&e[0..2]);
            let dtype = self.u16(&e[2..4]);
            let (count, field, field_at): (u64, Inline, u64) = if h.big {
                (self.u64(&e[4..12]), Inline::new(&e[12..20]), entry_offset + 12)
            } else if let Some(hb) = &high {
                let mut v = [0u8; 8];
                v[..4].copy_from_slice(&e[8..12]);
                v[4..].copy_from_slice(&hb[i * 4..i * 4 + 4]);
                (self.u32(&e[4..8]) as u64, Inline::new(&v), entry_offset + 8)
            } else {
                (self.u32(&e[4..8]) as u64, Inline::new(&e[8..12]), entry_offset + 8)
            };
            let Some(size) = type_size(dtype) else {
                // tifffile logs an unknown data type and leaves the tag out
                continue;
            };
            let total = count.saturating_mul(size);
            let threshold = if h.big { 8 } else { 4 };
            // NDPI strings are never stored inline; tags with readers of their own
            // always point to their value (as tifffile reads them)
            let offset_field = total > threshold || (h.ndpi && dtype == 2) || READ_TAGS.contains(&code);
            let (value_offset, raw, wide) = if offset_field {
                let at = if field.len() == 8 { self.u64(&field) } else { self.u32(&field) as u64 };
                if at < 8 || at.saturating_add(total) > self.len {
                    // tifffile refuses an invalid value offset and leaves the tag out
                    dropped.push(code);
                    continue;
                }
                // read when asked for (tifffile, too, reads most values only then)
                (at, None, false)
            } else if h.ndpi && count == 1 && matches!(dtype, 4 | 9 | 13) && field[4..8] != [0, 0, 0, 0] {
                (field_at, Some(field), true)
            } else {
                (field_at, Some(Inline::new(&field[..total as usize])), false)
            };
            tags.push(Tag { code, dtype, count, value_offset, raw, wide });
        }
        Ok(Ifd { offset, tags, next, subifds: Vec::new(), dropped })
    }

    /// A tag's values as unsigned integers (BYTE, SHORT, LONG, LONG8, IFD, IFD8 and
    /// their signed kinds as stored), reading a large value from the file.
    pub fn uints(&self, tag: &Tag) -> Result<Vec<u64>> {
        if tag.wide {
            return Ok(vec![self.u64(tag.raw.as_deref().unwrap_or(&[0; 8]))]);
        }
        let size = type_size(tag.dtype).unwrap_or(1) as usize;
        let bytes: Cow<[u8]> = match &tag.raw {
            Some(r) => Cow::Borrowed(&r[..]),
            None => self.slice_at(tag.value_offset, tag.count as usize * size)?,
        };
        Ok(bytes.chunks_exact(size).map(|c| match size {
            1 => c[0] as u64,
            2 => self.u16(c) as u64,
            4 => self.u32(c) as u64,
            _ => self.u64(c),
        }).collect())
    }
}

/// The header of a TIFF file; `ndpi`: read a classic little-endian file as NDPI
/// (tifffile does so for the `.ndpi` extension).
pub fn header(f: &File, ndpi: bool) -> Result<Header> {
    let len = f.metadata()?.len();
    let r = Reader::new(f, len, Header { little: true, big: false, ndpi: false, first: 0 });
    let b = r.read_at(0, 16)?;
    // what tifffile says ("not a TIFF file: header=b'...'", its first 4 bytes): the kind's
    // phrase comes first when the error is shown
    let not_tiff = || Error::new(ErrorKind::NotFormat("not a TIFF file"),
                                 format!("header={}", crate::text::bytes_repr(&b[..b.len().min(4)])));
    if b.len() < 8 {
        return Err(not_tiff());
    }
    let little = match &b[0..2] {
        b"II" | b"EP" => true,
        b"MM" => false,
        _ => return Err(not_tiff()),
    };
    let r = Reader { header: Header { little, ..r.header }, cache: Default::default(), ..r };
    let version = r.u16(&b[2..4]);
    match version {
        43 => {
            if b.len() < 16 || r.u16(&b[4..6]) != 8 || r.u16(&b[6..8]) != 0 {
                return Err(Error::new(ErrorKind::Malformed, "invalid BigTIFF offset size"));
            }
            Ok(Header { little, big: true, ndpi: false, first: r.u64(&b[8..16]) })
        }
        42 if little && ndpi => {
            if b.len() < 12 {
                return Err(Error::new(ErrorKind::Truncated, "the NDPI header ends early"));
            }
            Ok(Header { little, big: false, ndpi: true, first: r.u64(&b[4..12]) })
        }
        42 => Ok(Header { little, big: false, ndpi: false, first: r.u32(&b[4..8]) as u64 }),
        _ => Err(Error::new(ErrorKind::Unsupported, format!("TIFF version {version} is not read"))),
    }
}

/// The structure of the TIFF file at `path`: the IFD chain as tifffile walks it
/// (stopping, with a warning, at a corrupted tag list, an offset past the end or a
/// loop), and the SubIFDs of each IFD (one level deep, as OME-TIFF pyramids use them).
/// `tiff._check_complete`'s read: the next-IFD offset written after the IFD at `offset`
/// (its entry count, then that many entries, then the offset), or None when the file
/// ends before it.
pub fn next_after(r: &Reader, h: &Header, offset: u64) -> Option<u64> {
    let (nsize, tsize, osize) = if h.big { (8u64, 20u64, 8usize) } else if h.ndpi { (2, 12, 8) } else { (2, 12, 4) };
    let uint = |b: &[u8]| -> u64 {
        let mut v = 0u64;
        for k in 0..b.len() {
            let byte = if h.little { b[b.len() - 1 - k] } else { b[k] };
            v = (v << 8) | byte as u64;
        }
        v
    };
    let c = r.read_at(offset, nsize as usize).ok()?;
    if c.len() != nsize as usize {
        return None;
    }
    let at = offset.checked_add(nsize)?.checked_add(uint(&c).checked_mul(tsize)?)?;
    let raw = r.read_at(at, osize).ok()?;
    (raw.len() == osize).then(|| uint(&raw))
}

pub fn open(path: &Path) -> Result<TiffStructure> {
    open_mapped(path).map(|(s, _)| s)
}

/// `open`, with the file it read (mapped on Windows) for the reads that follow.
pub fn open_mapped(path: &Path) -> Result<(TiffStructure, Mapped)> {
    let m = Mapped::open(path)?;
    let s = structure_of(&m, path)?;
    Ok((s, m))
}

/// The header and the first IFD of `path` only (not the chain): what a file of a
/// multi-file set is asked for when its own pages are not needed.
pub fn open_first(path: &Path) -> Result<(Header, Option<Ifd>, Mapped)> {
    let m = Mapped::open(path)?;
    let ndpi = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("ndpi"));
    let header = header(&m.file, ndpi)?;
    let first = if header.first == 0 || header.first >= m.len { None } else { m.reader(header).ifd(header.first).ok() };
    Ok((header, first, m))
}

fn structure_of(m: &Mapped, path: &Path) -> Result<TiffStructure> {
    let ndpi = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("ndpi"));
    let header = header(&m.file, ndpi)?;
    let r = m.reader(header);
    let mut ifds = Vec::new();
    let mut warnings = Vec::new();
    let mut seen = HashSet::new();
    let mut offset = header.first;
    while offset != 0 {
        if offset >= r.len {
            warnings.push(format!("invalid page offset {offset}"));
            break;
        }
        if !seen.insert(offset) {
            warnings.push(format!("the IFD chain loops at {offset}"));
            break;
        }
        match r.ifd(offset) {
            Ok(mut ifd) => {
                for code in &ifd.dropped {
                    warnings.push(format!("page {}: tag {code} has an invalid value offset", ifds.len()));
                }
                if let Some(t) = ifd.tags.iter().find(|t| t.code == 330) {
                    for sub in r.uints(t)? {
                        if sub > 0 && sub < r.len {
                            if let Ok(s) = r.ifd(sub) {
                                ifd.subifds.push(s);
                            }
                        }
                    }
                }
                offset = ifd.next;
                ifds.push(ifd);
            }
            Err(e) => {
                warnings.push(format!("corrupted tag list of page {} @{offset}: {}", ifds.len(), e.message));
                break;
            }
        }
    }
    Ok(TiffStructure { header, ifds, warnings })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn classic(entries: &[(u16, u16, u32, u32)], big_endian: bool) -> Vec<u8> {
        let w16 = |v: u16| if big_endian { v.to_be_bytes() } else { v.to_le_bytes() };
        let w32 = |v: u32| if big_endian { v.to_be_bytes() } else { v.to_le_bytes() };
        let mut b = Vec::new();
        b.extend_from_slice(if big_endian { b"MM" } else { b"II" });
        b.extend_from_slice(&w16(42));
        b.extend_from_slice(&w32(8));
        b.extend_from_slice(&w16(entries.len() as u16));
        for &(code, dtype, count, value) in entries {
            b.extend_from_slice(&w16(code));
            b.extend_from_slice(&w16(dtype));
            b.extend_from_slice(&w32(count));
            b.extend_from_slice(&w32(value));
        }
        b.extend_from_slice(&w32(0));
        b
    }

    fn file(bytes: &[u8]) -> (tempdir_lite::Dir, std::path::PathBuf) {
        let d = tempdir_lite::Dir::new();
        let p = d.path.join("t.tif");
        std::fs::File::create(&p).unwrap().write_all(bytes).unwrap();
        (d, p)
    }

    mod tempdir_lite {
        pub struct Dir {
            pub path: std::path::PathBuf,
        }
        impl Dir {
            pub fn new() -> Self {
                use std::sync::atomic::{AtomicU32, Ordering};
                static N: AtomicU32 = AtomicU32::new(0);
                let path = std::env::temp_dir().join(format!("mrf-tiff-{}-{}", std::process::id(),
                                                             N.fetch_add(1, Ordering::Relaxed)));
                std::fs::create_dir_all(&path).unwrap();
                Self { path }
            }
        }
        impl Drop for Dir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.path);
            }
        }
    }

    #[test]
    fn a_classic_ifd_in_both_byte_orders() {
        for be in [false, true] {
            // width 10 (SHORT, inline), length 20 (LONG), strip offset 99
            let (_d, p) = file(&classic(&[(256, 3, 1, if be { 10 << 16 } else { 10 }), (257, 4, 1, 20), (273, 4, 1, 99)], be));
            let s = open(&p).unwrap();
            assert_eq!(s.ifds.len(), 1);
            let f = File::open(&p).unwrap();
            let r = Reader::new(&f, f.metadata().unwrap().len(), s.header);
            let w = s.ifds[0].tags.iter().find(|t| t.code == 256).unwrap();
            assert_eq!(r.uints(w).unwrap(), vec![10]);
            assert_eq!(r.uints(&s.ifds[0].tags[1]).unwrap(), vec![20]);
            assert_eq!(s.ifds[0].tags[2].value_offset, 8 + 2 + 2 * 12 + 8);
        }
    }

    #[test]
    fn not_a_tiff_and_an_unknown_type() {
        let (_d, p) = file(b"PNG\x0d\x0a\x1a\x0a and more bytes");
        assert!(open(&p).is_err());
        let (_d, p) = file(&classic(&[(256, 99, 1, 10), (257, 4, 1, 20)], false));
        let s = open(&p).unwrap();
        assert_eq!(s.ifds[0].tags.iter().map(|t| t.code).collect::<Vec<_>>(), vec![257]);
    }
}
