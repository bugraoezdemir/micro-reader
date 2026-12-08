//! Image names: one rule for every format and entry point (decision MR-2, "micro-reader:
//! specifications of the supported formats", 2026-10-29), from what a format read to
//! open the file, never from metadata.
//!
//! 1. A plate's image: "well B2 field 0", the field counted from 0 as its index; with
//!    several plates in the file the plate's name in front ("P1 well B2 field 0"). No
//!    plate format names its fields, so plates always build their names.
//! 2. Otherwise the format's own name, where its specification gives images one (a
//!    Leica element's Name, an OME `Image@Name`, an Imaris `Image/Name`, a BigDataViewer
//!    setup's name, a slide's associated image by its role in lower case). A slide's main
//!    scan has no name in its format: it takes the main file's stem.
//! 3. Otherwise, in a file of several images, a label the format records for the image
//!    (a CZI scene name, an ND2 XY point name, a position label; only to tell images of
//!    one file apart), or else the image's index values in index order, those that
//!    differ between the file's images: "series 2", "series 1, tile 3", "view 1".
//! 4. Otherwise (one image in the file) the main file's stem, never the member that was
//!    opened, so every entry point of a dataset gives the same name.
//!
//! Two images left with one name get the index values that differ between them
//! appended: "Series001, emission 3". A resolution level carries its image's name.

use crate::spatial::Plate;

/// What a format gives an image for its name.
#[derive(Debug, Clone, Copy, Default)]
pub struct NameFacts<'a> {
    /// the image's index values in index order ("resolution" is no part of a name)
    pub index: &'a [(&'a str, i64)],
    /// the format's own name for it (rule 2)
    pub own_name: Option<&'a str>,
    /// a label the format records for it (rule 3)
    pub label: Option<&'a str>,
    /// a slide's main scan: the stem (rule 2)
    pub main_scan: bool,
}

fn values<'a>(index: &'a [(&'a str, i64)]) -> Vec<(&'a str, i64)> {
    index.iter().copied().filter(|(k, _)| *k != "resolution").collect()
}

fn get(values: &[(&str, i64)], key: &str) -> Option<i64> {
    values.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

fn plate_name(values: &[(&str, i64)], plates: &[Plate]) -> String {
    let p = get(values, "plate").unwrap_or(0);
    let plate = usize::try_from(p).ok().and_then(|p| plates.get(p));
    let w = get(values, "well");
    let well = match (plate, w) {
        (Some(plate), Some(w)) if w >= 0 && (w as usize) < plate.wells.len() => plate.wells[w as usize].name.clone(),
        (_, Some(w)) => w.to_string(),
        (_, None) => "None".to_string(),
    };
    let name = format!("well {well} field {}", get(values, "field").unwrap_or(0));
    if plates.len() > 1 {
        let plate_name = plate.map(|p| p.name.clone()).filter(|n| !n.is_empty()).unwrap_or_else(|| format!("plate {p}"));
        return format!("{plate_name} {name}");
    }
    name
}

fn joined(values: &[(&str, i64)], keys: &[&str]) -> String {
    keys.iter().filter_map(|k| get(values, k).map(|v| format!("{k} {v}"))).collect::<Vec<_>>().join(", ")
}

/// The name of every image of a file (`images`, full resolution, in the file's order)
/// by the rule above: `stem` is the main file's stem (`spatial::file_stem`), `plates`
/// the file's plates.
pub fn assign_names(images: &[NameFacts<'_>], stem: &str, plates: &[Plate]) -> Vec<String> {
    if images.is_empty() {
        return Vec::new();
    }
    let several = images.len() > 1;
    let every: Vec<Vec<(&str, i64)>> = images.iter().map(|im| values(im.index)).collect();
    // built names show the index values that tell the file's images apart: a value
    // every image shares is left out
    let varying: Vec<&str> = if several {
        every[0].iter().map(|(k, _)| *k).filter(|k| {
            let first = get(&every[0], k);
            every.iter().any(|v| get(v, k) != first)
        }).collect()
    } else {
        Vec::new()
    };
    // (name, keys used in it)
    let mut named: Vec<(String, Vec<&str>)> = Vec::with_capacity(images.len());
    for (im, vals) in images.iter().zip(&every) {
        let keys: Vec<&str> = vals.iter().map(|(k, _)| *k).collect();
        let entry = if get(vals, "well").is_some() && !plates.is_empty() {
            (plate_name(vals, plates), vec!["plate", "well", "field"])
        } else if im.main_scan {
            (stem.to_string(), Vec::new())
        } else if let Some(own) = im.own_name.filter(|s| !s.is_empty()) {
            (own.to_string(), Vec::new())
        } else if let Some(label) = im.label.filter(|s| several && !s.is_empty()) {
            (label.to_string(), Vec::new())
        } else if several {
            let mut shown: Vec<&str> = keys.iter().copied().filter(|k| varying.contains(k)).collect();
            if shown.is_empty() {
                shown = keys.clone();
            }
            (joined(vals, &shown), keys.clone())
        } else {
            (stem.to_string(), keys.clone())
        };
        named.push(entry);
    }
    // two images left with one name: the index values that differ between them appended
    let mut out: Vec<String> = named.iter().map(|(n, _)| n.clone()).collect();
    let mut done = vec![false; named.len()];
    for i in 0..named.len() {
        if done[i] {
            continue;
        }
        let group: Vec<usize> = (i..named.len()).filter(|&j| named[j].0 == named[i].0).collect();
        for &j in &group {
            done[j] = true;
        }
        if group.len() < 2 {
            continue;
        }
        let (first_vals, used) = (&every[group[0]], &named[group[0]].1);
        let keys: Vec<&str> = first_vals.iter().map(|(k, _)| *k)
            .filter(|k| !used.contains(k))
            .filter(|k| {
                let first = get(&every[group[0]], k);
                group.iter().any(|&j| get(&every[j], k) != first)
            }).collect();
        for &j in &group {
            let extra = joined(&every[j], &keys);
            if !extra.is_empty() {
                out[j] = format!("{}, {extra}", named[j].0);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spatial::Well;

    fn facts<'a>(index: &'a [(&'a str, i64)]) -> NameFacts<'a> {
        NameFacts { index, ..Default::default() }
    }

    #[test]
    fn one_image_takes_the_stem() {
        assert_eq!(assign_names(&[facts(&[("series", 0)])], "cells", &[]), vec!["cells"]);
    }

    #[test]
    fn several_show_what_varies() {
        let a: &[(&str, i64)] = &[("series", 0), ("tile", 0), ("resolution", 0)];
        let b: &[(&str, i64)] = &[("series", 0), ("tile", 1), ("resolution", 0)];
        assert_eq!(assign_names(&[facts(a), facts(b)], "x", &[]), vec!["tile 0", "tile 1"]);
        let c: &[(&str, i64)] = &[("series", 1), ("tile", 3)];
        let d: &[(&str, i64)] = &[("series", 2), ("tile", 0)];
        assert_eq!(assign_names(&[facts(c), facts(d)], "x", &[]), vec!["series 1, tile 3", "series 2, tile 0"]);
    }

    #[test]
    fn own_names_labels_main_scans() {
        let a: &[(&str, i64)] = &[("series", 0)];
        let b: &[(&str, i64)] = &[("series", 1)];
        let c: &[(&str, i64)] = &[("series", 2)];
        let images = [NameFacts { main_scan: true, ..facts(a) },
                      NameFacts { own_name: Some("label"), ..facts(b) },
                      NameFacts { label: Some("Scene 1"), ..facts(c) }];
        assert_eq!(assign_names(&images, "slide", &[]), vec!["slide", "label", "Scene 1"]);
        // a label alone in its file is not used
        assert_eq!(assign_names(&[NameFacts { label: Some("Scene 1"), ..facts(a) }], "f", &[]), vec!["f"]);
    }

    #[test]
    fn duplicates_get_what_differs() {
        let a: &[(&str, i64)] = &[("series", 0), ("emission", 3)];
        let b: &[(&str, i64)] = &[("series", 0), ("emission", 4)];
        let images = [NameFacts { own_name: Some("Series001"), ..facts(a) },
                      NameFacts { own_name: Some("Series001"), ..facts(b) }];
        assert_eq!(assign_names(&images, "f", &[]), vec!["Series001, emission 3", "Series001, emission 4"]);
    }

    #[test]
    fn plates_build_names() {
        let well = |n: &str| Well { row: 0, column: 0, name: n.into() };
        let plate = |n: &str| Plate { name: n.into(), row_names: vec![], column_names: vec![], wells: vec![well("B2")],
                                      acquisitions: vec![] };
        let a: &[(&str, i64)] = &[("plate", 0), ("well", 0), ("field", 0)];
        let b: &[(&str, i64)] = &[("plate", 1), ("well", 0), ("field", 2)];
        assert_eq!(assign_names(&[facts(a)], "f", &[plate("P1")]), vec!["well B2 field 0"]);
        assert_eq!(assign_names(&[facts(a), facts(b)], "f", &[plate("P1"), plate("")]),
                   vec!["P1 well B2 field 0", "plate 1 well B2 field 2"]);
    }
}
