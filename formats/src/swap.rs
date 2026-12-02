//! Byte order: the values of a buffer turned to the other byte order, fast.
//!
//! `chunks_exact_mut(n).reverse()` with `n` known only at run time is a loop the
//! compiler cannot vectorise: a big-endian 125 MB ICS read spent 25 ms in it, where numpy
//! swaps at memory speed (2026-12-01). `swap_units` swaps 2-, 4- and 8-byte units as
//! words, which compiles to vector byte shuffles.

/// Reverse the bytes of every `unit`-byte value of `buf` (a complex value's two floats are
/// two units). `buf.len()` is a multiple of `unit`; a `unit` of 0 or 1 changes nothing.
pub fn swap_units(buf: &mut [u8], unit: usize) {
    match unit {
        0 | 1 => {}
        2 => {
            for v in buf.as_chunks_mut::<2>().0 {
                *v = u16::from_ne_bytes(*v).swap_bytes().to_ne_bytes();
            }
        }
        4 => {
            for v in buf.as_chunks_mut::<4>().0 {
                *v = u32::from_ne_bytes(*v).swap_bytes().to_ne_bytes();
            }
        }
        8 => {
            for v in buf.as_chunks_mut::<8>().0 {
                *v = u64::from_ne_bytes(*v).swap_bytes().to_ne_bytes();
            }
        }
        _ => {
            for v in buf.chunks_exact_mut(unit) {
                v.reverse();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swaps_every_unit_size() {
        for unit in [1usize, 2, 3, 4, 8, 16] {
            let data: Vec<u8> = (0..unit * 37).map(|k| (k * 7 + 3) as u8).collect();
            let mut want = data.clone();
            for v in want.chunks_exact_mut(unit) {
                v.reverse();
            }
            let mut got = data.clone();
            swap_units(&mut got, unit);
            assert_eq!(got, want, "unit {unit}");
            // an unaligned start
            let mut tail = data[1..].to_vec();
            tail.truncate(tail.len() / unit * unit);
            let mut want_tail = tail.clone();
            for v in want_tail.chunks_exact_mut(unit) {
                v.reverse();
            }
            swap_units(&mut tail, unit);
            assert_eq!(tail, want_tail, "unit {unit}, unaligned");
        }
    }
}
