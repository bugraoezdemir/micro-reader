//! Decoders of the raster kinds new to micro-reader (read in Rust only): PNM, TGA, PCX and
//! GIF. The caller (micro-reader-core) gives what the header says (micro-reader-formats'
//! `raster::more`) and an output sized from it; pixels are written top row first, samples
//! in R G B (A) order, 16-bit samples native.

/// PNM pixels (`data`: from the first pixel byte) as stored: `magic` 1 to 6 (`P1` ...
/// `P6`); `wide`: 16-bit samples (`out` holds native u16s). PBM bits as stored (1 black).
pub fn pnm(data: &[u8], magic: u8, width: usize, height: usize, samples: usize, wide: bool,
           out: &mut [u8]) -> Result<(), String> {
    let n = width * height * samples;
    let item = if wide { 2 } else { 1 };
    if out.len() != n * item {
        return Err(format!("PNM: an output of {} bytes for {height} x {width} x {samples}", out.len()));
    }
    match magic {
        4 => {
            let row = width.div_ceil(8);
            if data.len() < row * height {
                return Err("PNM pixel data ends early".into());
            }
            for y in 0..height {
                for x in 0..width {
                    out[y * width + x] = (data[y * row + x / 8] >> (7 - x % 8)) & 1;
                }
            }
        }
        5 | 6 => {
            if data.len() < n * item {
                return Err("PNM pixel data ends early".into());
            }
            if wide {
                for (o, i) in out.chunks_exact_mut(2).zip(data.chunks_exact(2)) {
                    o.copy_from_slice(&u16::from_be_bytes([i[0], i[1]]).to_ne_bytes());
                }
            } else {
                out.copy_from_slice(&data[..n]);
            }
        }
        1..=3 => {
            // ASCII: numbers between whitespace (P1: each 0 / 1 digit is a value, spaces optional)
            let mut k = 0;
            let mut pos = 0;
            while k < n {
                while pos < data.len() && (data[pos].is_ascii_whitespace() || data[pos] == b'#') {
                    if data[pos] == b'#' {
                        while pos < data.len() && data[pos] != b'\n' {
                            pos += 1;
                        }
                    } else {
                        pos += 1;
                    }
                }
                if pos >= data.len() {
                    return Err(format!("PNM pixel data ends early ({k} of {n} values)"));
                }
                let start = pos;
                if magic == 1 {
                    pos += 1;
                } else {
                    while pos < data.len() && data[pos].is_ascii_digit() {
                        pos += 1;
                    }
                }
                let v: u32 = std::str::from_utf8(&data[start..pos]).ok().and_then(|t| t.parse().ok())
                    .ok_or_else(|| format!("PNM pixel value {:?} is not a number", String::from_utf8_lossy(&data[start..pos.max(start + 1).min(data.len())])))?;
                if wide {
                    out[2 * k..2 * k + 2].copy_from_slice(&(v.min(65535) as u16).to_ne_bytes());
                } else {
                    out[k] = v.min(255) as u8;
                }
                k += 1;
            }
        }
        _ => return Err(format!("PNM P{magic}")),
    }
    Ok(())
}

/// A 5-bit field scaled to 8 bits as micro-reader's BMP decoder does: `(v * 255 + 15) / 31`.
fn five(v: u16) -> u8 {
    ((v as u32 * 255 + 15) / 31) as u8
}

/// TGA pixels (`data`: the whole file) from `offset`: `depth` 8 (an index or a grey),
/// 16 with 2 samples (grey, alpha), 15 / 16 (5-5-5), 24 (B G R) or 32 (B G R A);
/// run-length encoded when `rle`; stored bottom row first unless `top_down`, right to
/// left when `right_to_left`.
#[allow(clippy::too_many_arguments)]
pub fn tga(data: &[u8], offset: usize, width: usize, height: usize, depth: u8, samples: usize, rle: bool,
           top_down: bool, right_to_left: bool, out: &mut [u8]) -> Result<(), String> {
    let n = width * height;
    if out.len() != n * samples {
        return Err(format!("TGA: an output of {} bytes for {height} x {width} x {samples}", out.len()));
    }
    let size = (depth as usize).div_ceil(8);
    if !matches!((depth, samples), (8, 1) | (16, 2) | (15 | 16, 3) | (24, 3) | (32, 4)) {
        return Err(format!("TGA: {depth}-bit pixels as {samples} samples"));
    }
    let src = data.get(offset..).ok_or("TGA pixel data ends early")?;
    // the stored pixels, in stored order (raw: the file's bytes themselves)
    let mut stored = Vec::new();
    let stored: &[u8] = if rle {
        stored.reserve(n * size);
        let mut pos = 0;
        while stored.len() < n * size {
            let h = *src.get(pos).ok_or("TGA run-length data ends early")?;
            let count = (h & 0x7F) as usize + 1;
            pos += 1;
            if h & 0x80 != 0 {
                let px = src.get(pos..pos + size).ok_or("TGA run-length data ends early")?;
                for _ in 0..count {
                    stored.extend_from_slice(px);
                }
                pos += size;
            } else {
                let px = src.get(pos..pos + count * size).ok_or("TGA run-length data ends early")?;
                stored.extend_from_slice(px);
                pos += count * size;
            }
        }
        stored.truncate(n * size);
        &stored
    } else {
        src.get(..n * size).ok_or("TGA pixel data ends early")?
    };
    // row by row: stored row r -> output row y; each kind's loop on its own
    let row_in = width * size;
    let row_out = width * samples;
    for r in 0..height {
        let y = if top_down { r } else { height - 1 - r };
        let i = &stored[r * row_in..(r + 1) * row_in];
        let o = &mut out[y * row_out..(y + 1) * row_out];
        match depth {
            8 | 16 if samples == size => o.copy_from_slice(i),
            24 => {
                for (o, px) in o.chunks_exact_mut(3).zip(i.chunks_exact(3)) {
                    o[0] = px[2];
                    o[1] = px[1];
                    o[2] = px[0];
                }
            }
            32 => {
                for (o, px) in o.chunks_exact_mut(4).zip(i.chunks_exact(4)) {
                    o[0] = px[2];
                    o[1] = px[1];
                    o[2] = px[0];
                    o[3] = px[3];
                }
            }
            _ => {
                for (o, px) in o.chunks_exact_mut(3).zip(i.chunks_exact(2)) {
                    let v = u16::from_le_bytes([px[0], px[1]]);
                    o[0] = five((v >> 10) & 31);
                    o[1] = five((v >> 5) & 31);
                    o[2] = five(v & 31);
                }
            }
        }
        if right_to_left {
            // the pixels of the row in reverse order (each pixel's samples kept)
            let mut k = 0;
            let mut j = width - 1;
            while k < j {
                for s in 0..samples {
                    o.swap(k * samples + s, j * samples + s);
                }
                k += 1;
                j -= 1;
            }
        }
    }
    Ok(())
}

/// PCX pixels (`data`: the whole file; the run-length data starts at byte 128): `planes`
/// planes of `bits` bits, `bytes_per_line` bytes per plane line. Out: an index or grey
/// (1 plane; 1 bit: as stored), an index of 16 colours (4 planes of 1 bit), or R G B
/// (3 planes of 8 bits).
pub fn pcx(data: &[u8], width: usize, height: usize, planes: usize, bits: usize, bytes_per_line: usize,
           out: &mut [u8]) -> Result<(), String> {
    let samples = if planes == 3 { 3 } else { 1 };
    if out.len() != width * height * samples {
        return Err(format!("PCX: an output of {} bytes for {height} x {width} x {samples}", out.len()));
    }
    let line = planes * bytes_per_line;
    let total = line * height;
    let src = data.get(128..).ok_or("PCX pixel data ends early")?;
    let mut raw = Vec::with_capacity(total);
    let mut pos = 0;
    while raw.len() < total {
        let b = *src.get(pos).ok_or("PCX pixel data ends early")?;
        pos += 1;
        if b & 0xC0 == 0xC0 {
            let v = *src.get(pos).ok_or("PCX pixel data ends early")?;
            pos += 1;
            raw.extend(std::iter::repeat_n(v, (b & 0x3F) as usize));
        } else {
            raw.push(b);
        }
    }
    raw.truncate(total);
    for y in 0..height {
        let row = &raw[y * line..(y + 1) * line];
        let plane = |p: usize| &row[p * bytes_per_line..(p + 1) * bytes_per_line];
        let o = &mut out[y * width * samples..(y + 1) * width * samples];
        match (bits, planes) {
            (8, 1) => o.copy_from_slice(&plane(0)[..width]),
            (8, 3) => {
                for x in 0..width {
                    for p in 0..3 {
                        o[x * 3 + p] = plane(p)[x];
                    }
                }
            }
            (1, 4) => {
                for (x, v) in o.iter_mut().enumerate() {
                    *v = (0..4).map(|p| ((plane(p)[x / 8] >> (7 - x % 8)) & 1) << p).sum();
                }
            }
            (1 | 2 | 4, 1) => {
                let per = 8 / bits;
                let mask = (1u8 << bits) - 1;
                for (x, v) in o.iter_mut().enumerate() {
                    let shift = 8 - bits * (x % per + 1);
                    *v = (plane(0)[x / per] >> shift) & mask;
                }
            }
            _ => return Err(format!("PCX with {planes} planes of {bits} bits")),
        }
    }
    Ok(())
}

/// One GIF frame for `gif`: its rectangle, how its data is coded, what happens after it.
#[derive(Debug, Clone)]
pub struct GifFrame {
    pub left: usize,
    pub top: usize,
    pub width: usize,
    pub height: usize,
    pub interlaced: bool,
    pub min_code: u8,
    /// the first data sub-block's length byte
    pub data: usize,
    pub disposal: u8,
    pub transparent: Option<u8>,
}

/// A frame's indices: its sub-blocks joined and LZW-decoded (LSB first); a stream that
/// ends early leaves the rest 0.
fn gif_indices(data: &[u8], f: &GifFrame) -> Result<Vec<u8>, String> {
    let mut joined = Vec::new();
    let mut pos = f.data;
    loop {
        let n = *data.get(pos).ok_or("GIF image data ends early")? as usize;
        pos += 1;
        if n == 0 {
            break;
        }
        joined.extend_from_slice(data.get(pos..pos + n).ok_or("GIF image data ends early")?);
        pos += n;
    }
    let mut out = vec![0u8; f.width * f.height];
    let mut decoder = weezl::decode::Decoder::new(weezl::BitOrder::Lsb, f.min_code.max(2));
    let (mut input, mut written) = (&joined[..], 0);
    while written < out.len() {
        let r = decoder.decode_bytes(input, &mut out[written..]);
        written += r.consumed_out;
        input = &input[r.consumed_in..];
        match r.status {
            Ok(weezl::LzwStatus::Done) | Ok(weezl::LzwStatus::NoProgress) => break,
            Ok(weezl::LzwStatus::Ok) if r.consumed_in == 0 && r.consumed_out == 0 => break,
            Ok(_) => {}
            Err(e) => return Err(format!("GIF LZW: {e}")),
        }
    }
    if f.interlaced {
        let mut rows = Vec::with_capacity(f.height);
        for (start, step) in [(0, 8), (4, 8), (2, 4), (1, 2)] {
            rows.extend((start..f.height).step_by(step));
        }
        let mut placed = vec![0u8; out.len()];
        for (k, &y) in rows.iter().enumerate() {
            placed[y * f.width..(y + 1) * f.width].copy_from_slice(&out[k * f.width..(k + 1) * f.width]);
        }
        out = placed;
    }
    Ok(out)
}

/// Every frame of a GIF (`data`: the whole file) drawn on its `width` x `height` logical
/// screen in turn: a frame's transparent index leaves what is under it; after a frame,
/// disposal 2 clears its rectangle to the background (`background`, or the transparent
/// index when the frame has one) and 3 restores what was there before it. The screen
/// starts as the first frame's transparent index, else `background`.
///
/// `samples` 1: the indices, (frames, height, width). Else each frame's palette
/// (`tables[k]`; `tables[frames]`: the global one, for the background) is applied as the
/// frame is drawn: 0 greys (height, width), 3 R G B (height, width, 3); an index past a
/// palette is black.
#[allow(clippy::too_many_arguments)]
pub fn gif(data: &[u8], width: usize, height: usize, background: u8, frames: &[GifFrame], samples: u8,
           tables: &[Vec<[u8; 3]>], out: &mut [u8]) -> Result<(), String> {
    let s = if samples == 3 { 3 } else { 1 };
    let plane = width * height * s;
    if out.len() != plane * frames.len() {
        return Err(format!("GIF: an output of {} bytes for {} x {height} x {width} x {s}", out.len(), frames.len()));
    }
    if samples != 1 && tables.len() != frames.len() + 1 {
        return Err(format!("GIF: {} palettes for {} frames", tables.len(), frames.len()));
    }
    // index -> what the screen holds (the index, a grey or R G B)
    let colour = |table: Option<&Vec<[u8; 3]>>, v: u8| -> [u8; 3] {
        match table {
            None => [v, v, v],
            Some(t) => t.get(v as usize).copied().unwrap_or([0, 0, 0]),
        }
    };
    let table_of = |k: usize| (samples != 1).then(|| &tables[k]);
    let put = |screen: &mut [u8], at: usize, c: [u8; 3]| {
        if s == 3 {
            screen[at * 3..at * 3 + 3].copy_from_slice(&c);
        } else {
            screen[at] = c[0];
        }
    };
    let first = frames.first().and_then(|f| f.transparent);
    let start = match first {
        Some(t) => colour(table_of(0), t),
        None => colour(table_of(frames.len()), background),
    };
    let mut screen = vec![0u8; plane];
    for at in 0..width * height {
        put(&mut screen, at, start);
    }
    for (k, f) in frames.iter().enumerate() {
        let indices = gif_indices(data, f)?;
        let before = (f.disposal == 3).then(|| screen.clone());
        let (x0, x1, y1) = (f.left.min(width), (f.left + f.width).min(width), (f.top + f.height).min(height));
        // index -> screen value, once per frame
        let map: Vec<[u8; 3]> = (0..=255u8).map(|v| colour(table_of(k), v)).collect();
        for y in f.top.min(height)..y1 {
            let src = &indices[(y - f.top) * f.width + (x0 - f.left)..(y - f.top) * f.width + (x1 - f.left)];
            let at = y * width + x0;
            match (s, f.transparent, samples) {
                (1, None, 1) => screen[at..at + src.len()].copy_from_slice(src),
                (1, t, _) => {
                    for (o, &v) in screen[at..at + src.len()].iter_mut().zip(src) {
                        if Some(v) != t {
                            *o = map[v as usize][0];
                        }
                    }
                }
                _ => {
                    for (o, &v) in screen[at * 3..(at + src.len()) * 3].chunks_exact_mut(3).zip(src) {
                        if Some(v) != f.transparent {
                            o.copy_from_slice(&map[v as usize]);
                        }
                    }
                }
            }
        }
        out[k * plane..(k + 1) * plane].copy_from_slice(&screen);
        match f.disposal {
            2 => {
                let fill = match f.transparent {
                    Some(t) => colour(table_of(k), t),
                    None => colour(table_of(frames.len()), background),
                };
                for y in f.top.min(height)..y1 {
                    for x in f.left.min(width)..x1 {
                        put(&mut screen, y * width + x, fill);
                    }
                }
            }
            3 => screen = before.unwrap(),
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pnm_ascii_and_binary() {
        let mut out = [0u8; 4];
        pnm(b"1 0\n0 1", 1, 2, 2, 1, false, &mut out).unwrap();
        assert_eq!(out, [1, 0, 0, 1]);
        pnm(b"1001", 1, 2, 2, 1, false, &mut out).unwrap();
        assert_eq!(out, [1, 0, 0, 1]);
        let mut wide = [0u8; 4];
        pnm(b"\x01\x02\x03\x04", 5, 2, 1, 1, true, &mut wide).unwrap();
        assert_eq!([u16::from_ne_bytes([wide[0], wide[1]]), u16::from_ne_bytes([wide[2], wide[3]])], [0x0102, 0x0304]);
        let mut bits = [0u8; 10];
        pnm(b"\xA0\x40", 4, 10, 1, 1, false, &mut bits).unwrap();
        assert_eq!(bits, [1, 0, 1, 0, 0, 0, 0, 0, 0, 1]);
        assert!(pnm(b"\xA0", 4, 10, 1, 1, false, &mut bits).is_err());
    }

    #[test]
    fn pcx_runs_and_planes() {
        let mut d = vec![0u8; 128];
        // 2 x 1 RGB, bytes_per_line 2: R plane [run of 2 x 7], G [1, 2], B [3, 4]
        d.extend_from_slice(&[0xC2, 7, 1, 2, 3, 4]);
        let mut out = [0u8; 6];
        pcx(&d, 2, 1, 3, 8, 2, &mut out).unwrap();
        assert_eq!(out, [7, 1, 3, 7, 2, 4]);
    }
}
