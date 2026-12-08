//! Plane TIFFs of an Olympus OIF / OIB that are not stored raw, decoded in Rust
//! (Workplan MR56 stage 6): micro-reader-core's `OifModel.decode_plane` and the Rust API's
//! OIF reads share it.

use micro_reader_formats::error::Error;
use micro_reader_formats::oif::{Layout, Oif};

/// `OifModel.decode_plane`: the strips of a plane TIFF read from its file (or the OIB's
/// stream), decompressed, the predictor undone, in native byte order.
pub fn decode_plane(m: &Oif, name: &str, l: &Layout) -> Result<Vec<u8>, Error> {
    use micro_reader_codecs::decode;
    use micro_reader_formats::error::ErrorKind;
    let unsupported = |what: String| Error::new(ErrorKind::Unsupported, format!("{}: {what}", micro_reader_formats::text::repr(name)));
    if l.tiled || l.fillorder != 1 || l.bits != 8 * l.itemsize {
        return Err(unsupported("a tiled plane TIFF, one with FillOrder 2 or packed samples".into()));
    }
    let (rows, cols, item) = (l.rows as usize, l.cols as usize, l.itemsize as usize);
    let rps = l.rows_per_strip.max(1) as usize;
    let mut out = vec![0u8; rows * cols * item];
    let row = cols * item;
    for (k, (&off, &count)) in l.offsets.iter().zip(&l.counts).enumerate() {
        let y0 = k * rps;
        if y0 >= rows {
            break;
        }
        let y1 = (y0 + rps).min(rows);
        let data = m.read(name, off, count)?;
        let seg = &mut out[y0 * row..y1 * row];
        let corrupt = |e: String| Error::new(ErrorKind::Malformed, format!("{}: strip {k}: {e}", micro_reader_formats::text::repr(name)));
        // a short strip leaves zeros, as TIFF readers do
        match l.compression {
            1 => {
                let n = data.len().min(seg.len());
                seg[..n].copy_from_slice(&data[..n]);
            }
            5 => { decode::lzw(&data, seg).map_err(corrupt)?; }
            8 | 32946 => { decode::zlib(&data, seg).map_err(corrupt)?; }
            32773 => { decode::packbits(&data, seg).map_err(corrupt)?; }
            34925 => { decode::lzma(&data, seg).map_err(corrupt)?; }
            50000 => { decode::zstd(&data, seg).map_err(corrupt)?; }
            c => return Err(unsupported(format!("compression {c}"))),
        }
        let swap = item > 1 && l.big_endian != cfg!(target_endian = "big");
        match l.predictor {
            3 => crate::engine::floating_point_predictor(seg, y1 - y0, cols, 1, item),
            p => {
                if swap {
                    crate::engine::swap_bytes(seg, item);
                }
                if p == 2 {
                    crate::engine::horizontal_predictor(seg, y1 - y0, cols, 1, item);
                }
            }
        }
    }
    Ok(out)
}
