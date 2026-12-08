//! HDF5's filter pipeline for the read engine (Workplan MR5): a stored chunk ->
//! its bytes, undoing the filters in reverse (bit i of the chunk's filter mask set:
//! filter i was skipped), as backends/_hdf5.py `Layout.decode` does: deflate,
//! shuffle, Fletcher-32 (checked), LZ4 (HDF5's framing), LZF, zstd and scaleoffset
//! for integers. Every stage's output is bounded by the chunk's size plus a small
//! slack; more is damage.

use micro_reader_codecs::decode;

pub const DEFLATE: u16 = 1;
pub const SHUFFLE: u16 = 2;
pub const FLETCHER32: u16 = 3;
pub const SCALEOFFSET: u16 = 6;
pub const LZF: u16 = 32000;
pub const LZ4: u16 = 32004;
pub const ZSTD: u16 = 32015;
/// bytes a stage may give out beyond the chunk (scaleoffset's header, checksums)
pub const STAGE_SLACK: usize = 64;
const SO_HEADER: usize = 21;

/// The filters the engine decodes (and their parameters).
pub fn supported(id: u16, params: &[u32]) -> bool {
    match id {
        DEFLATE | SHUFFLE | FLETCHER32 | LZF | LZ4 | ZSTD => true,
        // integers scaled by bits (BigDataViewer's): parameters as HDF5 writes them
        SCALEOFFSET => params.len() == 20 && params[0] == 2 && params[3] == 0 && [1, 2, 4, 8].contains(&params[4]),
        _ => false,
    }
}

/// HDF5's Fletcher-32 checksum (H5_checksum_fletcher32): big-endian 16-bit words, an
/// odd last byte the high byte of one more.
pub fn fletcher32(data: &[u8]) -> u32 {
    let (mut sum1, mut sum2) = (0u32, 0u32);
    let mut words = data.as_chunks::<2>().0.iter();
    let mut left = data.len() / 2;
    loop {
        let n = left.min(360);
        if n == 0 {
            break;
        }
        left -= n;
        for w in words.by_ref().take(n) {
            sum1 += ((w[0] as u32) << 8) | w[1] as u32;
            sum2 += sum1;
        }
        sum1 = (sum1 & 0xffff) + (sum1 >> 16);
        sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    }
    if data.len() % 2 == 1 {
        sum1 += (data[data.len() - 1] as u32) << 8;
        sum2 += sum1;
        sum1 = (sum1 & 0xffff) + (sum1 >> 16);
        sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    }
    sum1 = (sum1 & 0xffff) + (sum1 >> 16);
    sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    (sum2 << 16) | sum1
}

fn lz4_unframe(data: &[u8], limit: usize) -> Result<Vec<u8>, String> {
    if data.len() < 12 {
        return Err(format!("an LZ4 chunk of {} bytes", data.len()));
    }
    let total = u64::from_be_bytes(data[..8].try_into().unwrap()) as usize;
    if total > limit {
        return Err(format!("an LZ4 chunk claims {total} bytes, the chunk holds at most {limit}"));
    }
    let block = match (u32::from_be_bytes(data[8..12].try_into().unwrap()) as usize).min(total) {
        0 => total,
        b => b,
    };
    let mut out = vec![0u8; total];
    let (mut pos, mut done) = (12usize, 0usize);
    while done < total {
        let size = block.min(total - done);
        if pos + 4 > data.len() {
            return Err("LZ4 chunk ends early".into());
        }
        let stored = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + stored > data.len() {
            return Err("LZ4 chunk ends early".into());
        }
        if stored == size {
            out[done..done + size].copy_from_slice(&data[pos..pos + size]);
        } else {
            let n = decode::lz4_block(&data[pos..pos + stored], &mut out[done..done + size])?;
            if n != size {
                return Err(format!("lz4: {n} bytes, expected {size}"));
            }
        }
        pos += stored;
        done += size;
    }
    Ok(out)
}

/// Unsigned values of `bits` bits each (1-64), most significant bit first.
fn unpack(packed: &[u8], n: usize, bits: u32) -> Vec<u64> {
    let mut out = Vec::with_capacity(n);
    let (mut acc, mut have, mut next) = (0u128, 0u32, 0usize);
    let mask: u128 = (1u128 << bits) - 1;
    for _ in 0..n {
        while have < bits {
            acc = (acc << 8) | packed.get(next).copied().unwrap_or(0) as u128;
            next += 1;
            have += 8;
        }
        out.push(((acc >> (have - bits)) & mask) as u64);
        have -= bits;
        acc &= (1u128 << have) - 1;
    }
    out
}

/// `_hdf5.scaleoffset_decode` for integers.
fn scaleoffset(data: &[u8], cd: &[u32]) -> Result<Vec<u8>, String> {
    let (factor, n, size, order, fill_defined) = (cd[1], cd[2] as usize, cd[4] as usize, cd[6], cd[7]);
    let width = 8 * size as u32;
    if factor == width {
        return Ok(data.to_vec());
    }
    if data.len() < SO_HEADER {
        return Err(format!("a scaleoffset chunk of {} bytes", data.len()));
    }
    let minbits = u32::from_le_bytes(data[..4].try_into().unwrap());
    let put = |values: &[u64]| -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * size);
        for v in values {
            let b = v.to_le_bytes();
            if order == 1 {
                out.extend(b[..size].iter().rev());
            } else {
                out.extend_from_slice(&b[..size]);
            }
        }
        out
    };
    if minbits == width {
        // full precision: the values as they are (the writer's order, little endian)
        let raw = data.get(SO_HEADER..SO_HEADER + n * size).ok_or("a scaleoffset chunk ends early")?;
        let values: Vec<u64> = raw.chunks_exact(size).map(|c| {
            let mut b = [0u8; 8];
            b[..size].copy_from_slice(c);
            u64::from_le_bytes(b)
        }).collect();
        return Ok(put(&values));
    }
    if minbits > width {
        return Err(format!("scaleoffset chunk with {minbits} bits per value for a {width}-bit type"));
    }
    let mlen = (data[4] as usize).min(8);
    let mut mb = [0u8; 8];
    mb[..mlen].copy_from_slice(&data[5..5 + mlen]);
    let minval = u64::from_le_bytes(mb);
    // the packed values, unpacked straight into the output as little-endian `size`
    // bytes each, then offset (and the fill value put back) in place
    let mut out = vec![0u8; n * size];
    if minbits > 0 {
        let need = (n * minbits as usize).div_ceil(8);
        let packed = data.get(SO_HEADER..SO_HEADER + need).ok_or("a scaleoffset chunk ends early")?;
        if minbits <= 32 && size <= 4 {
            if decode::unpack_bits(packed, &mut out, minbits, n, size)? != n {
                return Err("a scaleoffset chunk ends early".into());
            }
        } else {
            for (c, v) in out.chunks_exact_mut(size).zip(unpack(packed, n, minbits)) {
                c.copy_from_slice(&v.to_le_bytes()[..size]);
            }
        }
    }
    let wmask: u64 = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
    let all: u64 = if minbits == 64 { u64::MAX } else { (1u64 << minbits) - 1 };
    let mut fill_bytes = Vec::new();
    for v in &cd[8..] {
        fill_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut fb = [0u8; 8];
    fb[..size.min(fill_bytes.len())].copy_from_slice(&fill_bytes[..size.min(fill_bytes.len())]);
    let fill = u64::from_le_bytes(fb);
    let fills = fill_defined != 0;
    for c in out.chunks_exact_mut(size) {
        let mut b = [0u8; 8];
        b[..size].copy_from_slice(c);
        let v = u64::from_le_bytes(b);
        let v = if fills && v == all { fill } else { v.wrapping_add(minval) & wmask };
        let b = v.to_le_bytes();
        if order == 1 {
            for (d, s) in c.iter_mut().zip(b[..size].iter().rev()) {
                *d = *s;
            }
        } else {
            c.copy_from_slice(&b[..size]);
        }
    }
    Ok(out)
}

/// A stored chunk -> its `chunk_nbytes` bytes (the dataset's byte order).
pub fn decode(filters: &[(u16, Vec<u32>)], data: &[u8], mask: u32, itemsize: usize,
              chunk_nbytes: usize) -> Result<Vec<u8>, String> {
    let stage = chunk_nbytes + STAGE_SLACK;
    let mut cur: Vec<u8> = data.to_vec();
    for (i, (id, params)) in filters.iter().enumerate().rev() {
        if mask & (1 << i) != 0 {
            continue;
        }
        cur = match *id {
            DEFLATE => {
                let mut out = vec![0u8; stage];
                let n = decode::zlib(&cur, &mut out).map_err(|e| format!("corrupt deflate data: {e}"))?;
                out.truncate(n);
                out
            }
            LZ4 => lz4_unframe(&cur, stage)?,
            LZF => {
                let mut out = vec![0u8; chunk_nbytes];
                let n = decode::lzf(&cur, &mut out).map_err(|e| format!("corrupt LZF data: {e}"))?;
                if n != chunk_nbytes {
                    return Err(format!("corrupt LZF data: {n} bytes, expected {chunk_nbytes}"));
                }
                out
            }
            ZSTD => {
                let mut out = vec![0u8; chunk_nbytes];
                let n = decode::zstd(&cur, &mut out).map_err(|e| format!("corrupt zstd data: {e}"))?;
                if n != chunk_nbytes {
                    return Err(format!("corrupt zstd data: {n} bytes, expected {chunk_nbytes}"));
                }
                out
            }
            SHUFFLE => {
                if itemsize > 1 {
                    let n = cur.len() / itemsize;
                    let mut out = vec![0u8; cur.len()];
                    for b in 0..itemsize {
                        for k in 0..n {
                            out[k * itemsize + b] = cur[b * n + k];
                        }
                    }
                    out[n * itemsize..].copy_from_slice(&cur[n * itemsize..]);
                    out
                } else {
                    cur
                }
            }
            SCALEOFFSET => scaleoffset(&cur, params)?,
            FLETCHER32 => {
                if cur.len() < 4 {
                    return Err(format!("a Fletcher-32 chunk of {} bytes", cur.len()));
                }
                let body = cur.len() - 4;
                let stored = u32::from_le_bytes(cur[body..].try_into().unwrap());
                let found = fletcher32(&cur[..body]);
                let swapped = ((found & 0x00FF00FF) << 8) | ((found >> 8) & 0x00FF00FF);
                if stored != found && stored != swapped {
                    return Err(format!("the Fletcher-32 checksum does not match (stored {stored:#010x}, \
                                        data {found:#010x}): damaged data"));
                }
                cur.truncate(body);
                cur
            }
            other => return Err(format!("HDF5 filter {other} is not decoded by the engine")),
        };
        if cur.len() > stage {
            return Err(format!("a filter stage gives {} bytes, the chunk holds {chunk_nbytes}", cur.len()));
        }
    }
    if cur.len() != chunk_nbytes {
        return Err(format!("chunk decodes to {} bytes, expected {chunk_nbytes}", cur.len()));
    }
    Ok(cur)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fletcher_as_hdf5() {
        // the values backends/_hdf5.py's fletcher32 gives (big-endian words)
        assert_eq!(fletcher32(b"abcde"), 0x4ff029c7);
        assert_eq!(fletcher32(b"abcdef"), 0x50562a2d);
        let long: Vec<u8> = (0..300).flat_map(|_| 0..=255u8).collect();
        assert_eq!(fletcher32(&long), 0x95104ab5);
    }

    #[test]
    fn shuffle_undone() {
        let f = vec![(SHUFFLE, vec![])];
        let out = decode(&f, &[1, 3, 2, 4], 0, 2, 4).unwrap();
        assert_eq!(out, vec![1, 2, 3, 4]);
    }
}
