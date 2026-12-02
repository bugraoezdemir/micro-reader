//! The start of a file, served from bytes the caller already read when they cover it.
//!
//! `micro_reader.open` reads the first megabyte of a file to recognise its format. A
//! single-file reader that parsed its header from those bytes instead of opening the file
//! again saves a stat, an open and a close: on NFS each costs 0.1-0.5 ms, because the
//! client checks the file with the server (2026-12-01: the Rust models of MRC, DV and KLB
//! opened 1.12x slower than the Python readers on the cluster's share, all of it these
//! calls). The file is opened only for bytes past the head.

use std::fs::File;
use std::io;
use std::path::Path;

/// The first bytes of a file and its size (what the caller read), and the file, opened
/// when a read goes past them.
pub struct Prefix<'a> {
    path: &'a Path,
    head: &'a [u8],
    size: u64,
    file: Option<File>,
}

impl<'a> Prefix<'a> {
    /// `given`: the file's first bytes and its size, as the caller read them (one handle:
    /// they belong together); None asks the file system for the size.
    pub fn new(path: &'a Path, given: Option<(&'a [u8], u64)>) -> io::Result<Self> {
        let (head, size) = match given {
            Some((head, size)) => (head, size),
            None => (&[][..], std::fs::metadata(path)?.len()),
        };
        Ok(Self { path, head, size, file: None })
    }

    /// The file's size in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Up to `n` bytes from byte `at`: fewer where the file ends, as reading to the end
    /// gives.
    pub fn read(&mut self, at: u64, n: usize) -> io::Result<Vec<u8>> {
        let end = at.saturating_add(n as u64).min(self.size).max(at);
        if end <= self.head.len() as u64 {
            return Ok(self.head[at as usize..end as usize].to_vec());
        }
        if self.file.is_none() {
            self.file = Some(File::open(self.path)?);
        }
        let f = self.file.as_ref().expect("opened above");
        let mut out = vec![0u8; (end - at) as usize];
        let mut done = 0;
        while done < out.len() {
            #[cfg(unix)]
            let k = std::os::unix::fs::FileExt::read_at(f, &mut out[done..], at + done as u64)?;
            #[cfg(windows)]
            let k = std::os::windows::fs::FileExt::seek_read(f, &mut out[done..], at + done as u64)?;
            if k == 0 {
                break;
            }
            done += k;
        }
        out.truncate(done);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serves_the_head_and_reads_past_it() {
        let dir = std::env::temp_dir().join(format!("mr-prefix-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("f.bin");
        let data: Vec<u8> = (0..5000u32).map(|k| (k % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        // the head covers the read: no file opened
        let mut p = Prefix::new(&path, Some((&data[..1000], 5000))).unwrap();
        assert_eq!(p.read(10, 20).unwrap(), data[10..30]);
        assert!(p.file.is_none());
        // past the head: from the file; at the end: fewer bytes
        assert_eq!(p.read(900, 300).unwrap(), data[900..1200]);
        assert_eq!(p.read(4990, 100).unwrap(), data[4990..]);
        // nothing given: the size from the file system
        let mut q = Prefix::new(&path, None).unwrap();
        assert_eq!(q.size(), 5000);
        assert_eq!(q.read(0, 16).unwrap(), data[..16]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
