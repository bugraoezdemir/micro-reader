//! Stepped reads (micro-reader's Python `image[::4, ::4]`, `Image._read_stepped`): every
//! `step`-th position along each axis, read a piece of at most [`STEPPED_READ_BYTES`] at
//! a time, so a thinned read of a large image never holds the whole span.
//!
//! A span that fits is read whole once and thinned. Otherwise, along the outermost axis
//! still too large, runs of positions that fit are read (each starting at a selected
//! position: a compressed tile or strip is decoded once, as for the whole span), or only
//! the selected positions one at a time, when one step alone spans more than fits or no
//! read unit holds two of them (`_positions_alone`); the next axis splits what is still
//! too large. Peak memory: the output and one piece.

use crate::present::View;
use crate::{Error, ErrorKind, File, Result};

/// A stepped read larger than this is read a piece at a time (Python
/// `STEPPED_READ_BYTES`).
pub const STEPPED_READ_BYTES: usize = 64 << 20;
/// From this step on, positions that lie in units of their own are read alone (Python
/// `SKIP_READ_MIN_STEP`, measured 2026-11-20).
pub const SKIP_READ_MIN_STEP: usize = 4;

/// The number of positions `range(a, b, step)` holds.
fn count(a: usize, b: usize, step: usize) -> usize {
    if b > a { (b - a).div_ceil(step) } else { 0 }
}

/// Reads a block (a unit-step span per axis) into a new buffer.
type Block<'a> = dyn Fn(&[(usize, usize)]) -> Result<Vec<u8>> + 'a;

struct Stepped<'a> {
    read: &'a Block<'a>,
    item: usize,
    /// the read unit along each axis (the tile along y and x, 1 elsewhere)
    unit: Vec<usize>,
    /// the output's strides in items
    strides: Vec<usize>,
}

impl Stepped<'_> {
    /// Whether a stepped read along `axis` reads only its selected positions, one at a
    /// time (`Image._positions_alone`).
    fn positions_alone(&self, axis: usize, step: usize) -> bool {
        step >= SKIP_READ_MIN_STEP && step >= 2 * self.unit[axis]
    }

    /// The piece `spans` thinned by `steps` into `out` from position `dst` on.
    fn piece(&self, spans: &mut Vec<(usize, usize)>, steps: &mut Vec<usize>, axis: usize, dst: &mut Vec<usize>,
             out: &mut [u8]) -> Result<()> {
        let size: usize = spans.iter().map(|(a, b)| b - a).product();
        if size == 0 {
            return Ok(());
        }
        let last = spans.len() - 1;
        if size * self.item <= STEPPED_READ_BYTES || axis == last {
            let data = (self.read)(spans)?;
            self.thin(spans, steps, dst, &data, out);
            return Ok(());
        }
        let ((a, b), step) = (spans[axis], steps[axis]);
        let per = (STEPPED_READ_BYTES / (size / (b - a) * self.item)).max(1);
        let (start, keep_step) = (dst[axis], steps[axis]);
        if per >= step && !self.positions_alone(axis, step) {
            let run = per - per % step;
            let mut j = a;
            while j < b {
                let k = b.min(j + run);
                spans[axis] = (j, k);
                dst[axis] = start + (j - a) / step;
                self.piece(spans, steps, axis + 1, dst, out)?;
                j += run;
            }
        } else {
            steps[axis] = 1;
            for (n, j) in (a..b).step_by(step).enumerate() {
                spans[axis] = (j, j + 1);
                dst[axis] = start + n;
                self.piece(spans, steps, axis + 1, dst, out)?;
            }
            steps[axis] = keep_step;
        }
        spans[axis] = (a, b);
        dst[axis] = start;
        Ok(())
    }

    /// `data` (the block `spans`, C order) thinned by `steps` into `out` from `dst` on.
    fn thin(&self, spans: &[(usize, usize)], steps: &[usize], dst: &[usize], data: &[u8], out: &mut [u8]) {
        let n = spans.len();
        let shape: Vec<usize> = spans.iter().map(|(a, b)| b - a).collect();
        let counts: Vec<usize> = spans.iter().zip(steps).map(|((a, b), s)| count(*a, *b, *s)).collect();
        if counts.contains(&0) {
            return;
        }
        let mut src_strides = vec![1usize; n];
        for i in (0..n - 1).rev() {
            src_strides[i] = src_strides[i + 1] * shape[i + 1];
        }
        let item = self.item;
        let mut at = vec![0usize; n - 1];
        loop {
            let mut src = 0;
            let mut to = 0;
            for i in 0..n - 1 {
                src += at[i] * steps[i] * src_strides[i];
                to += (dst[i] + at[i]) * self.strides[i];
            }
            to += dst[n - 1] * self.strides[n - 1];
            if steps[n - 1] == 1 {
                let len = counts[n - 1] * item;
                out[to * item..to * item + len].copy_from_slice(&data[src * item..src * item + len]);
            } else {
                for j in 0..counts[n - 1] {
                    let s = (src + j * steps[n - 1]) * item;
                    let d = (to + j) * item;
                    out[d..d + item].copy_from_slice(&data[s..s + item]);
                }
            }
            // the next row
            let mut i = n - 1;
            loop {
                if i == 0 {
                    return;
                }
                i -= 1;
                at[i] += 1;
                if at[i] < counts[i] {
                    break;
                }
                at[i] = 0;
            }
        }
    }
}

/// The output's strides (in items) and the checked byte count of a stepped read.
fn layout(spans: &[(usize, usize)], steps: &[usize], item: usize, out: usize, what: &dyn Fn(String) -> Error)
          -> Result<Option<Vec<usize>>> {
    if spans.len() != steps.len() || spans.is_empty() {
        return Err(what(format!("{} spans and {} steps", spans.len(), steps.len())));
    }
    if let Some(s) = steps.iter().find(|s| **s == 0) {
        return Err(what(format!("step {s}: steps count from 1")));
    }
    let counts: Vec<usize> = spans.iter().zip(steps).map(|((a, b), s)| count(*a, *b, *s)).collect();
    let need = counts.iter().product::<usize>() * item;
    if out != need {
        return Err(what(format!("the output holds {out} bytes; the stepped region needs {need}")));
    }
    if need == 0 {
        return Ok(None);
    }
    let n = spans.len();
    let mut strides = vec![1usize; n];
    for i in (0..n - 1).rev() {
        strides[i] = strides[i + 1] * counts[i + 1];
    }
    Ok(Some(strides))
}

/// The read unit along each of `axes`: `tile` along y and x, 1 elsewhere.
fn units(axes: &str, tile: (usize, usize)) -> Vec<usize> {
    axes.chars().map(|a| match a {
        'y' => tile.0.max(1),
        'x' => tile.1.max(1),
        _ => 1,
    }).collect()
}

impl File {
    /// Every `steps[i]`-th position of `spans[i]` along each axis of level `level` of
    /// image `image` (Python `image[a:b:s, ...]`) into `out`: C order over the axes, each
    /// `ceil((b - a) / s)` long, native byte order, exactly that many bytes. Read a piece
    /// of at most [`STEPPED_READ_BYTES`] at a time; the samples read or decoded (as
    /// [`File::read_counted`]).
    pub fn read_stepped(&self, image: usize, level: usize, spans: &[(usize, usize)], steps: &[usize],
                        out: &mut [u8]) -> Result<u64> {
        let info = self.images().get(image).ok_or_else(|| Error::new(ErrorKind::Argument, format!("no image {image}")))?;
        let what = |m: String| Error::new(ErrorKind::Argument, format!("{}: {}: {m}", self.path().display(), info.name));
        let item = info.dtype.itemsize();
        let Some(strides) = layout(spans, steps, item, out.len(), &what)? else { return Ok(0) };
        let tile = info.levels.get(level).map_or((1, 1), |l| l.tile);
        let decoded = std::cell::Cell::new(0u64);
        let read = |block: &[(usize, usize)]| {
            let mut data = vec![0u8; info.region_bytes(block)];
            decoded.set(decoded.get() + self.read_counted(image, level, block, &mut data)?);
            Ok(data)
        };
        let s = Stepped { read: &read, item, unit: units(&info.axes, tile), strides };
        s.piece(&mut spans.to_vec(), &mut steps.to_vec(), 0, &mut vec![0; spans.len()], out)?;
        Ok(decoded.get())
    }

    /// As [`File::read_stepped`], over the axes of `view` (Python `image[::4]` of an image
    /// `open` presents anew).
    pub fn read_view_stepped(&self, image: usize, level: usize, view: &View, spans: &[(usize, usize)],
                             steps: &[usize], out: &mut [u8]) -> Result<u64> {
        let info = self.images().get(image).ok_or_else(|| Error::new(ErrorKind::Argument, format!("no image {image}")))?;
        let what = |m: String| Error::new(ErrorKind::Argument, format!("{}: {}: {m}", self.path().display(), info.name));
        let item = info.dtype.itemsize();
        let Some(strides) = layout(spans, steps, item, out.len(), &what)? else { return Ok(0) };
        let tile = info.levels.get(level).map_or((1, 1), |l| l.tile);
        let decoded = std::cell::Cell::new(0u64);
        let read = |block: &[(usize, usize)]| {
            let (data, n) = self.read_view_counted(image, level, view, block)?;
            decoded.set(decoded.get() + n);
            Ok(data)
        };
        let s = Stepped { read: &read, item, unit: units(&view.axes, tile), strides };
        s.piece(&mut spans.to_vec(), &mut steps.to_vec(), 0, &mut vec![0; spans.len()], out)?;
        Ok(decoded.get())
    }
}

#[cfg(test)]
mod tests {
    use super::count;

    #[test]
    fn counts() {
        assert_eq!(count(0, 10, 3), 4);
        assert_eq!(count(2, 3, 4), 1);
        assert_eq!(count(5, 5, 1), 0);
    }
}
