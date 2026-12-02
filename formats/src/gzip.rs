//! gzip streams (one or several members), inflated with miniz_oxide: NRRD's and NIfTI's
//! compressed data.

use crate::error::{Error, ErrorKind, Result};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

/// The inflated bytes of the gzip members at the start of `data`.
pub fn gunzip(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut p = 0usize;
    while p + 18 <= data.len() && data[p] == 0x1F && data[p + 1] == 0x8B {
        let flags = data[p + 3];
        let mut q = p + 10;
        if flags & 4 != 0 {
            let n = u16::from_le_bytes([data[q], data[q + 1]]) as usize;
            q += 2 + n;
        }
        for bit in [8u8, 16] {
            if flags & bit != 0 {
                q += data.get(q..).and_then(|s| s.iter().position(|&c| c == 0)).ok_or_else(|| corrupt("a gzip header without its end"))? + 1;
            }
        }
        if flags & 2 != 0 {
            q += 2;
        }
        let mut state = miniz_oxide::inflate::stream::InflateState::new_boxed(miniz_oxide::DataFormat::Raw);
        let mut buf = vec![0u8; 1 << 20];
        let mut input = data.get(q..).ok_or_else(|| corrupt("a gzip stream cut short"))?;
        let mut consumed = 0usize;
        loop {
            let r = miniz_oxide::inflate::stream::inflate(&mut state, input, &mut buf, miniz_oxide::MZFlush::None);
            out.extend_from_slice(&buf[..r.bytes_written]);
            input = &input[r.bytes_consumed..];
            consumed += r.bytes_consumed;
            match r.status {
                Ok(miniz_oxide::MZStatus::StreamEnd) => break,
                Ok(_) if r.bytes_consumed == 0 && r.bytes_written == 0 => return Err(corrupt("a gzip stream cut short")),
                Ok(_) => {}
                Err(e) => return Err(corrupt(format!("gzip data that does not inflate ({e:?})"))),
            }
        }
        p = q + consumed + 8;
    }
    if out.is_empty() && !data.is_empty() {
        return Err(corrupt("gzip encoding without gzip data"));
    }
    Ok(out)
}

