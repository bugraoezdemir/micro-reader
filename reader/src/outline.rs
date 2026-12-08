//! A file's structure as text (micro-reader's Python `File.outline()`, `_outline.py`):
//! a tree of its containment indices (plate > well > field, or series), each leaf with
//! its tiles, the orthogonal indices that vary inside it, the image shape and the
//! pyramid levels; a series of separate tiles that `mosaic` would place says so.
//!
//! Images are shown as micro-reader's `open` presents them by default (canonical
//! axes, RGB samples kept: [`crate::present::Presentation::default`]).

use micro_reader_formats::text::repr;

use crate::present::Presentation;
use crate::{File, ImageInfo, Result};

const INDENT: &str = "  ";

/// The containment indices (`_plate.CONTAINMENT`): the others are orthogonal.
const CONTAINMENT: [&str; 7] = ["plate", "well", "field", "series", "tile", "part", "resolution"];

/// The outline lines `File`'s `repr` shows (Python `File.REPR_LINES`).
pub const REPR_LINES: usize = 6;

/// Sorted integers as runs: [0, 1, 2, 5, 7, 8] -> "0-2, 5, 7-8".
pub fn runs(values: &[i64]) -> String {
    let mut v: Vec<i64> = values.to_vec();
    v.sort_unstable();
    v.dedup();
    let mut parts = Vec::new();
    let mut start: Option<i64> = None;
    for (n, &x) in v.iter().enumerate() {
        let s = *start.get_or_insert(x);
        if n + 1 == v.len() || v[n + 1] != x + 1 {
            parts.push(if s == x { s.to_string() } else { format!("{s}-{x}") });
            start = None;
        }
    }
    parts.join(", ")
}

/// A shape as Python prints a tuple: "(1, 3, 512)", "(5,)", "()".
fn tuple(shape: &[usize]) -> String {
    match shape {
        [one] => format!("({one},)"),
        _ => format!("({})", shape.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", ")),
    }
}

fn value(im: &ImageInfo, name: &str) -> Option<i64> {
    im.index.iter().find(|(k, _)| *k == name).map(|(_, v)| *v)
}

/// A full resolution (Python `image.level == 0`): not a level listed as an image of
/// its own (`resolutions="all"`).
fn full(im: &ImageInfo) -> bool {
    value(im, "resolution").is_none_or(|v| v == 0)
}

/// A part's shape over its own axes, samples last (Python `part.shape`).
fn native_shape(im: &ImageInfo) -> Vec<usize> {
    let mut shape = im.levels[0].shape.clone();
    if im.native_axes.ends_with('s') && im.samples > 1 {
        if let Some(c) = im.axes.find('c') {
            shape[c] /= im.samples;
        }
        shape.push(im.samples);
    }
    shape
}

impl File {
    /// The file's structure (Python `File.outline()`): the header line, then its
    /// plates, wells and fields, or its series, each with its tiles, the orthogonal
    /// indices that vary in it ("x view 2"), the image shape and the pyramid levels.
    pub fn outline(&self) -> Result<String> {
        self.outline_as(&Presentation::default())
    }

    /// [`File::outline`] with the images presented as `p` (Python's outline of a file
    /// opened with `axes=` / `samples=` / `squeeze=`).
    pub fn outline_as(&self, p: &Presentation) -> Result<String> {
        let mut lines = vec![self.header()];
        lines.extend(self.outline_lines_as(p)?.into_iter().map(|l| format!("{INDENT}{l}")));
        Ok(lines.join("\n"))
    }

    /// The file's summary as Python's `repr(File)` gives it: the header and the first
    /// [`REPR_LINES`] outline lines (the header alone when the outline fails).
    pub fn summary(&self) -> String {
        self.summary_as(&Presentation::default())
    }

    /// [`File::summary`] with the images presented as `p`.
    pub fn summary_as(&self, p: &Presentation) -> String {
        let Ok(lines) = self.outline_lines_as(p) else { return self.header() };
        let mut shown: Vec<String> = lines.iter().take(REPR_LINES).cloned().collect();
        if lines.len() > shown.len() {
            shown.push(format!("... {} more lines: .outline()", lines.len() - shown.len()));
        }
        std::iter::once(self.header()).chain(shown.into_iter().map(|l| format!("{INDENT}{l}")))
            .collect::<Vec<_>>().join("\n")
    }

    /// `<micro_reader.File 'path' backend='tiff' format='ome-tiff' images=3 plates=1>`
    fn header(&self) -> String {
        let plates = if self.plates().is_empty() { String::new() } else { format!(" plates={}", self.plates().len()) };
        format!("<micro_reader.File {} backend={} format={} images={}{plates}>",
                repr(&self.path().to_string_lossy()), repr(self.backend()), repr(self.format()), self.images().len())
    }

    /// The outline of the file, one string per line, without the header (Python
    /// `_outline.outline_lines`).
    pub fn outline_lines(&self) -> Result<Vec<String>> {
        self.outline_lines_as(&Presentation::default())
    }

    /// [`File::outline_lines`] with the images presented as `p`.
    pub fn outline_lines_as(&self, p: &Presentation) -> Result<Vec<String>> {
        let images: Vec<usize> = (0..self.images().len()).filter(|&k| full(&self.images()[k])).collect();
        let mut lines = Vec::new();
        let rest: Vec<usize> = if self.plates().is_empty() {
            images.clone()
        } else {
            for (pl, plate) in self.plates().iter().enumerate() {
                let name = if plate.name.is_empty() { String::new() } else { format!(" {}", repr(&plate.name)) };
                let n = plate.wells.len();
                lines.push(format!("plate {pl}{name}: {} x {}, {n} well{} with images", plate.row_names.len(),
                                   plate.column_names.len(), if n == 1 { "" } else { "s" }));
                for (w, well) in plate.wells.iter().enumerate() {
                    lines.push(format!("{INDENT}well {}", well.name));
                    for (f, members) in self.well_fields(pl, w) {
                        lines.push(format!("{INDENT}{INDENT}field {f}: {}", self.leaf(&members, p)?));
                    }
                }
            }
            images.iter().copied().filter(|&k| value(&self.images()[k], "well").is_none()).collect()
        };
        let mut by_series: Vec<(i64, Vec<usize>)> = Vec::new();
        for k in rest {
            let s = value(&self.images()[k], "series").unwrap_or(0);
            match by_series.iter_mut().find(|(g, _)| *g == s) {
                Some((_, members)) => members.push(k),
                None => by_series.push((s, vec![k])),
            }
        }
        by_series.sort_by_key(|(s, _)| *s);
        for (series, members) in by_series {
            let mut line = format!("series {series}: {}", self.leaf(&members, p)?);
            let mut tiles: Vec<Option<i64>> = members.iter().map(|&k| value(&self.images()[k], "tile")).collect();
            tiles.sort_unstable();
            tiles.dedup();
            if tiles.len() > 1 {
                if let Some(hint) = self.mosaic_hint(series, &members) {
                    line.push(' ');
                    line.push_str(&hint);
                }
            }
            lines.push(line);
        }
        Ok(lines)
    }

    /// What one leaf (a field, or a series) holds (`_outline._leaf`).
    fn leaf(&self, members: &[usize], p: &Presentation) -> Result<String> {
        let infos: Vec<&ImageInfo> = members.iter().map(|&k| &self.images()[k]).collect();
        let mut parts = Vec::new();
        let tiles: Vec<i64> = infos.iter().filter_map(|im| value(im, "tile")).collect();
        if !tiles.is_empty() {
            let mut distinct = tiles.clone();
            distinct.sort_unstable();
            distinct.dedup();
            parts.push(if distinct.len() > 1 { format!("tiles {}", runs(&tiles)) } else { format!("tile {}", tiles[0]) });
        }
        let mut names: Vec<&str> = Vec::new();
        for im in &infos {
            for (n, _) in &im.index {
                if !CONTAINMENT.contains(n) && !names.contains(n) {
                    names.push(n);
                }
            }
        }
        let varying: Vec<String> = names.iter().filter_map(|n| {
            let mut values: Vec<Option<i64>> = infos.iter().map(|im| value(im, n)).collect();
            values.sort_unstable();
            values.dedup();
            (values.len() > 1).then(|| format!("{n} {}", values.len()))
        }).collect();
        if !varying.is_empty() {
            parts.push(format!("x {}", varying.join(", ")));
        }
        let views = members.iter().map(|&k| self.view(k, p)).collect::<Result<Vec<_>>>()?;
        let first = &views[0];
        let same = views.iter().all(|v| v.shapes[0] == first.shapes[0] && v.axes == first.axes);
        parts.push(if same {
            format!("{} {} {}", first.axes, tuple(&first.shapes[0]), infos[0].dtype.name())
        } else {
            "shapes vary".to_string()
        });
        let levels = infos[0].levels.len();
        if levels > 1 {
            parts.push(format!("{levels} levels"));
        }
        // a ragged or mixed-type image's parts: Python lists them for an image `open`
        // gives as stored (an image presented anew lists itself as its one part)
        let own = if first.as_stored { self.parts(members[0])? } else { Vec::new() };
        if own.len() > 1 {
            let mut types: Vec<&str> = own.iter().map(|q| q.dtype.name()).collect();
            types.sort_unstable();
            types.dedup();
            let typed = types.len() > 1;
            let shown: Vec<String> = own.iter().map(|q| if typed {
                format!("{} {}", tuple(&native_shape(q)), q.dtype.name())
            } else {
                tuple(&native_shape(q))
            }).collect();
            parts.push(format!("{}{}", if typed { "parts: " } else { "ragged: " }, shown.join(" + ")));
        }
        Ok(parts.join(", "))
    }

    /// `_outline._mosaic_hint`: where a series is read as separate tiles and `mosaic`
    /// would place them on one canvas, say so.
    fn mosaic_hint(&self, series: i64, members: &[usize]) -> Option<String> {
        let inner = members.iter().map(|&k| match &self.sources[k] {
            crate::lambda::Source::One(j) => Some(*j),
            crate::lambda::Source::Bands(_) => None,
        }).collect::<Option<Vec<usize>>>()?;
        let levels = self.inner.mosaic_levels(series, &inner)?;
        let stored = if levels > self.images()[members[0]].levels.len() {
            format!(", with its {levels} stored levels")
        } else {
            String::new()
        };
        Some(format!("(tiles=\"mosaic\": its tiles as one image{stored})"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_and_tuples() {
        assert_eq!(runs(&[0, 1, 2, 5, 7, 8]), "0-2, 5, 7-8");
        assert_eq!(runs(&[3, 3]), "3");
        assert_eq!(tuple(&[5]), "(5,)");
        assert_eq!(tuple(&[1, 3, 512]), "(1, 3, 512)");
    }
}
