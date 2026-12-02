//! Rows of a JPEG too large to decode whole, cut at its restart markers (micro-reader's
//! `_jpeg_restarts`, the reference; docs/PLAN.md, "memory-bounded reads of huge
//! compressed blocks", step 4): the index of a sequential JPEG's restart intervals, and
//! the JPEG of some groups of MCU rows alone -- the intervals covering them behind the
//! JPEG's own header with the frame height changed, which any decoder decodes.
//!
//! Cut only: baseline / extended sequential JPEG (SOF0, SOF1), one scan of all
//! components, intervals that start on MCU rows often enough. Progressive, lossless and
//! arithmetic JPEG, and JPEG without restart markers, are decoded whole (None).

/// Where the restart intervals of one sequential JPEG start and end, in bytes of its
/// codestream.
#[derive(Debug, Clone)]
pub struct RestartIndex {
    /// SOI up to the scan header, kept
    pub header: Vec<u8>,
    /// offset of the frame height in `header`
    sof: usize,
    pub height: u64,
    pub width: u64,
    pub mcu_rows: u64,
    pub mcu_height: u64,
    /// MCU rows between interval starts that fall on an MCU row
    pub group: u64,
    per_group: u64,
    starts: Vec<u64>,
    ends: Vec<u64>,
    /// groups decoded above and below and dropped (chroma subsampled)
    overlap: u64,
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn be16(b: &[u8], at: usize) -> Option<u64> {
    Some(u16::from_be_bytes([*b.get(at)?, *b.get(at + 1)?]) as u64)
}

impl RestartIndex {
    /// `RestartIndex.build`: the index of the JPEG codestream `data`, or None when it
    /// cannot be cut.
    pub fn build(data: &[u8]) -> Option<RestartIndex> {
        if data.get(..2) != Some(b"\xff\xd8") {
            return None;
        }
        let (mut pos, mut sof, mut frame, mut interval, mut scan) = (2usize, 0usize, None, 0u64, None);
        while pos + 4 <= data.len() {
            if data[pos] != 0xFF {
                return None;
            }
            let marker = data[pos + 1];
            if marker == 0xFF {
                pos += 1;
                continue;
            }
            let length = be16(data, pos + 2)? as usize;
            let body = &data[(pos + 4).min(data.len())..(pos + 2 + length).min(data.len()).max((pos + 4).min(data.len()))];
            if marker == 0xC0 || marker == 0xC1 {
                if frame.is_some() {
                    return None;
                }
                sof = pos + 5;
                let (height, width, n) = (be16(body, 1)?, be16(body, 3)?, *body.get(5)? as usize);
                let sampling: Option<Vec<(u8, u8)>> = (0..n).map(|k| body.get(7 + 3 * k).map(|b| (b >> 4, b & 15))).collect();
                frame = Some((height, width, sampling?));
            } else if (0xC2..=0xCF).contains(&marker) && ![0xC4, 0xC8, 0xCC].contains(&marker) {
                return None;
            } else if marker == 0xDD {
                interval = be16(body, 0)?;
            } else if marker == 0xDA {
                let f = frame.as_ref()?;
                if *body.first()? as usize != f.2.len() {
                    return None;
                }
                scan = Some(pos + 2 + length);
                break;
            }
            pos += 2 + length;
        }
        let scan = scan?;
        let (height, width, sampling) = frame?;
        if interval == 0 || height == 0 {
            return None;
        }
        let (mcu_w, mcu_h) = if sampling.len() == 1 {
            (8u64, 8u64)
        } else {
            (8 * sampling.iter().map(|s| s.0 as u64).max()?, 8 * sampling.iter().map(|s| s.1 as u64).max()?)
        };
        if mcu_w == 0 || mcu_h == 0 {
            return None;
        }
        let across = width.div_ceil(mcu_w);
        let mcu_rows = height.div_ceil(mcu_h);
        if across == 0 {
            return None;
        }
        let lcm = interval / gcd(interval, across) * across;
        let group = lcm / across;
        // RST0..RST7 and EOI in the entropy-coded data (0xFF 0x00 is a stuffed 0xFF)
        let (mut rst, mut end) = (Vec::new(), data.len() as u64);
        let mut k = scan.min(data.len());
        while k + 1 < data.len() {
            if data[k] == 0xFF && ((0xD0..=0xD7).contains(&data[k + 1]) || data[k + 1] == 0xD9) {
                if data[k + 1] == 0xD9 {
                    end = k as u64;
                    break;
                }
                rst.push(k as u64);
                k += 2;
            } else {
                k += 1;
            }
        }
        let mut starts = vec![scan as u64];
        starts.extend(rst.iter().map(|p| p + 2));
        let mut ends = rst.clone();
        ends.push(end);
        if starts.len() as u64 != (across * mcu_rows).div_ceil(interval) {
            return None;
        }
        let mut distinct = sampling.clone();
        distinct.sort_unstable();
        distinct.dedup();
        Some(RestartIndex {
            header: data[..scan].to_vec(), sof, height, width, mcu_rows, mcu_height: mcu_h, group,
            per_group: group * across / interval, starts, ends, overlap: (distinct.len() > 1) as u64,
        })
    }

    /// Decoded bytes of one group of MCU rows, `row_bytes` per image row.
    pub fn group_bytes(&self, row_bytes: u64) -> u64 {
        self.group * self.mcu_height * row_bytes
    }

    /// Memory of the smallest band: one group, the overlap above and below, and the
    /// decoder's own planes.
    pub fn smallest_band(&self, row_bytes: u64) -> u64 {
        2 * (1 + 2 * self.overlap) * self.group_bytes(row_bytes)
    }

    /// (g0, g1): the groups of MCU rows covering image rows `y0..y1`, `groups` at a time.
    pub fn bands(&self, y0: u64, y1: u64, groups: u64) -> Vec<(u64, u64)> {
        let per = self.group * self.mcu_height;
        let (g0, g1) = (y0 / per, y1.div_ceil(per));
        (g0..g1).step_by(groups.max(1) as usize).map(|g| (g, g1.min(g + groups.max(1)))).collect()
    }

    /// The intervals of groups `g0..g1` with the overlap: (first interval, end interval,
    /// first image row, end image row).
    fn span(&self, g0: u64, g1: u64) -> (usize, usize, u64, u64) {
        let groups = self.mcu_rows.div_ceil(self.group);
        let (g0, g1) = (g0.saturating_sub(self.overlap), groups.min(g1 + self.overlap));
        let j0 = (g0 * self.per_group) as usize;
        let j1 = (self.starts.len() as u64).min(g1 * self.per_group) as usize;
        let first = g0 * self.group * self.mcu_height;
        let stop = self.height.min(g1 * self.group * self.mcu_height);
        (j0, j1, first, stop)
    }

    /// The bytes of the original codestream `codestream` needs for groups `g0..g1`:
    /// (start, stop).
    pub fn byte_range(&self, g0: u64, g1: u64) -> (u64, u64) {
        let (j0, j1, _, _) = self.span(g0, g1);
        (self.starts[j0], self.ends[j1 - 1])
    }

    /// The JPEG of groups `g0..g1` (and the overlap), from `raw` (the bytes `byte_range`
    /// names), and the image rows it holds: (codestream, first row, end row).
    pub fn codestream(&self, raw: &[u8], g0: u64, g1: u64) -> (Vec<u8>, u64, u64) {
        let (j0, j1, first, stop) = self.span(g0, g1);
        let mut header = self.header.clone();
        let h = ((stop - first) as u16).to_be_bytes();
        header[self.sof] = h[0];
        header[self.sof + 1] = h[1];
        let base = self.starts[j0];
        let mut out = header;
        for j in j0..j1 {
            let (a, b) = ((self.starts[j] - base) as usize, (self.ends[j] - base) as usize);
            out.extend_from_slice(&raw[a.min(raw.len())..b.min(raw.len())]);
            if j < j1 - 1 {
                out.extend_from_slice(&[0xFF, 0xD0 + ((j - j0) % 8) as u8]);
            }
        }
        out.extend_from_slice(b"\xff\xd9");
        (out, first, stop)
    }
}
