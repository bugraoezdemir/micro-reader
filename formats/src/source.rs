//! Where a format module's bytes come from: a file, read through a buffer and
//! skipped over by seeking (pixel data is never read while parsing), or memory
//! (DICOM's deflated data sets, tests). Shared by the format modules.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::sync::Arc;

use crate::error::{Error as DicomError, ErrorKind, Result};

enum Inner {
    File(BufReader<File>),
    Memory(Arc<Vec<u8>>),
}

pub struct Reader {
    inner: Inner,
    pos: u64,
    len: u64,
}

impl Reader {
    pub fn from_file(file: File) -> Result<Self> {
        let len = file.metadata()?.len();
        Ok(Self { inner: Inner::File(BufReader::with_capacity(64 << 10, file)), pos: 0, len })
    }

    pub fn from_memory(data: Arc<Vec<u8>>) -> Self {
        let len = data.len() as u64;
        Self { inner: Inner::Memory(data), pos: 0, len }
    }

    pub fn pos(&self) -> u64 {
        self.pos
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn remaining(&self) -> u64 {
        self.len.saturating_sub(self.pos)
    }

    fn short(&self, n: u64, what: &str) -> DicomError {
        DicomError::new(ErrorKind::Truncated,
                        format!("the file ends {} bytes into {what} of {n} bytes", self.remaining()))
            .at(self.pos)
    }

    pub fn read_exact(&mut self, buf: &mut [u8], what: &str) -> Result<()> {
        if (buf.len() as u64) > self.remaining() {
            return Err(self.short(buf.len() as u64, what));
        }
        match &mut self.inner {
            Inner::File(f) => f.read_exact(buf)?,
            Inner::Memory(m) => {
                let p = self.pos as usize;
                buf.copy_from_slice(&m[p..p + buf.len()]);
            }
        }
        self.pos += buf.len() as u64;
        Ok(())
    }

    pub fn read_vec(&mut self, n: u64, what: &str) -> Result<Vec<u8>> {
        if n > self.remaining() {
            return Err(self.short(n, what));
        }
        let mut v = vec![0u8; n as usize];
        self.read_exact(&mut v, what)?;
        Ok(v)
    }

    pub fn skip(&mut self, n: u64, what: &str) -> Result<()> {
        if n > self.remaining() {
            return Err(self.short(n, what));
        }
        if let Inner::File(f) = &mut self.inner {
            f.seek_relative(n as i64)?;
        }
        self.pos += n;
        Ok(())
    }

    pub fn seek_to(&mut self, pos: u64) -> Result<()> {
        if let Inner::File(f) = &mut self.inner {
            // relative: the buffer survives when `pos` lies inside it (an absolute
            // seek would discard it, once per look-ahead)
            f.seek_relative(pos as i64 - self.pos as i64)?;
        }
        self.pos = pos;
        Ok(())
    }

    /// An absolute seek: after `read_small_at`, whose positioned reads move the
    /// file's cursor on Windows behind the buffer's back.
    pub fn seek_absolute(&mut self, pos: u64) -> Result<()> {
        if let Inner::File(f) = &mut self.inner {
            f.seek(SeekFrom::Start(pos))?;
        }
        self.pos = pos;
        Ok(())
    }

    /// Up to `n` bytes from the current position, without moving.
    pub fn peek(&mut self, n: usize) -> Result<Vec<u8>> {
        let n = n.min(self.remaining() as usize);
        let here = self.pos;
        let v = self.read_vec(n as u64, "a look ahead")?;
        self.seek_to(here)?;
        Ok(v)
    }

    pub fn u16(&mut self, little: bool, what: &str) -> Result<u16> {
        let mut b = [0u8; 2];
        self.read_exact(&mut b, what)?;
        Ok(if little { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) })
    }

    pub fn u32(&mut self, little: bool, what: &str) -> Result<u32> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b, what)?;
        Ok(if little { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) })
    }

    /// `buf.len()` bytes at `pos`, bypassing the buffer (one positioned read): for
    /// walking item headers far apart, such as the fragments of pixel data. The
    /// reader must then move with `seek_absolute`.
    pub fn read_small_at(&mut self, pos: u64, buf: &mut [u8], what: &str) -> Result<()> {
        if pos + buf.len() as u64 > self.len {
            return Err(DicomError::new(ErrorKind::Truncated,
                                       format!("the file ends inside {what} of {} bytes", buf.len()))
                .at(pos));
        }
        match &mut self.inner {
            Inner::Memory(m) => {
                let p = pos as usize;
                buf.copy_from_slice(&m[p..p + buf.len()]);
            }
            Inner::File(f) => {
                let file = f.get_ref();
                let mut done = 0;
                while done < buf.len() {
                    #[cfg(windows)]
                    let n = std::os::windows::fs::FileExt::seek_read(file, &mut buf[done..], pos + done as u64)?;
                    #[cfg(unix)]
                    let n = std::os::unix::fs::FileExt::read_at(file, &mut buf[done..], pos + done as u64)?;
                    if n == 0 {
                        return Err(DicomError::new(ErrorKind::Truncated, format!("the file ends inside {what}")).at(pos));
                    }
                    done += n;
                }
            }
        }
        Ok(())
    }

    /// The rest of the data, for inflating a deflated data set.
    pub fn rest(&mut self) -> Result<Vec<u8>> {
        let n = self.remaining();
        self.read_vec(n, "the deflated data set")
    }
}

/// Bytes at `offset`: from the file at `path`, or from memory.
pub fn read_at(path: &std::path::Path, memory: Option<&Arc<Vec<u8>>>, offset: u64, length: u64)
    -> Result<Vec<u8>> {
    if let Some(m) = memory {
        let (a, b) = (offset as usize, (offset + length) as usize);
        if b > m.len() {
            return Err(DicomError::new(ErrorKind::Truncated, "a value past the end of the data").at(offset));
        }
        return Ok(m[a..b].to_vec());
    }
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(offset))?;
    let mut v = vec![0u8; length as usize];
    f.read_exact(&mut v).map_err(|e| DicomError::from(e).at(offset))?;
    Ok(v)
}
