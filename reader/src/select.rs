//! Finding images by their index (micro-reader's Python `File.select`, `index_range`,
//! and a well's fields, `_plate.navigate`).
//!
//! `select` takes, per index name, the values any of which an image's value must be:
//! numbers, runs of positions ([`Value::Span`]) or, for a plate's places, names. A
//! plate's places have a position and a name, a keyword each: `plate` / `plate_name`,
//! `acquisition` / `acquisition_name`, `well` / `well_name`, `row` / `row_name`,
//! `column` / `column_name`; `row` and `column` are another address of the well. Well,
//! row and column names compare without letter case and leading zeros ("B02" is "B2").

use crate::{Error, ErrorKind, File, ImageInfo, Plate, Result};

/// Every index name, in index order (Python `INDEX_NAMES`).
pub const INDEX_NAMES: [&str; 17] = ["plate", "acquisition", "well", "field", "series", "tile", "rotation", "view",
                                     "illumination", "phase", "block", "emission", "excitation", "lifetime", "sequence",
                                     "part", "resolution"];
/// `select`'s other address of a plate's wells: not index names.
pub const WELL_ADDRESS: [&str; 2] = ["row", "column"];
/// `select`'s name keywords.
pub const PLACE_NAMES: [&str; 5] = ["plate_name", "acquisition_name", "well_name", "row_name", "column_name"];
/// The positions whose names `select` matches.
const PLACES: [&str; 5] = ["plate", "acquisition", "well", "row", "column"];
/// The places whose names vendors spell differently (A1 / A01 / a1).
const LOOSE_NAMES: [&str; 3] = ["well", "row", "column"];
const OLD_SERIES: &str = "scene";

/// One value `select` accepts for an index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Value {
    /// a number (a 0-based position for a plate's places)
    Number(i64),
    /// a place's name (`well="C3"`)
    Name(String),
    /// every position from `start` (0 when None) up to `stop` (no end when None) in
    /// steps of `step` (1 when None): a slice
    Span { start: Option<i64>, stop: Option<i64>, step: Option<i64> },
    /// no value: images whose index lacks the name
    Missing,
}

impl Value {
    /// Python's repr of the value.
    fn repr(&self) -> String {
        let opt = |v: &Option<i64>| v.map_or("None".to_string(), |x| x.to_string());
        match self {
            Value::Number(n) => n.to_string(),
            Value::Name(s) => micro_reader_formats::text::repr(s),
            Value::Span { start, stop, step } => format!("slice({}, {}, {})", opt(start), opt(stop), opt(step)),
            Value::Missing => "None".to_string(),
        }
    }

    /// Whether `x` (an image's value, None when its index lacks the name) is this value.
    fn matches(&self, x: Option<i64>) -> bool {
        match (self, x) {
            (Value::Number(n), Some(v)) => *n == v,
            (Value::Span { start, stop, step }, Some(v)) => {
                let (a, s) = (start.unwrap_or(0), step.unwrap_or(1));
                v >= a && stop.is_none_or(|b| v < b) && (v - a) % s == 0
            }
            (Value::Missing, None) => true,
            _ => false,
        }
    }
}

fn type_error(text: String) -> Error {
    Error::new(ErrorKind::Type, text)
}

/// A slice's bounds checked (Python `Span`).
fn check_span(name: &str, v: &Value) -> Result<()> {
    let Value::Span { start, stop, step } = v else { return Ok(()) };
    for b in [start, stop].into_iter().flatten() {
        if *b < 0 {
            return Err(Error::new(ErrorKind::Argument, format!(
                "select({name}={}): a slice's bounds are 0-based positions, not {b} (no negative bounds: which \
                 position is last depends on what is selected)", v.repr())));
        }
    }
    if let Some(s) = step.filter(|s| *s < 1) {
        return Err(Error::new(ErrorKind::Argument, format!(
            "select({name}={}): a slice's step is a whole number from 1, not {s}", v.repr())));
    }
    Ok(())
}

/// How a place's name is compared (`_plate.name_key`): a well, row or column name in
/// upper case with the leading zeros of its number dropped ("B02" -> "B2", "03" -> "3").
pub fn name_key(place: &str, name: &str) -> String {
    if !LOOSE_NAMES.contains(&place) {
        return name.to_string();
    }
    let text = name.trim().to_uppercase();
    let letters: String = text.chars().take_while(|c| c.is_ascii_uppercase()).collect();
    let digits = &text[letters.len()..];
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return text;
    }
    let number = digits.trim_start_matches('0');
    format!("{letters}{}", if number.is_empty() { "0" } else { number })
}

/// A condition on a plate's place: (place, positions, name keys).
type Condition = (&'static str, Vec<Value>, Vec<String>);

/// The name keys of every `place` of `plates` (`_plate.known_names`).
fn known_names(plates: &[Plate], place: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut add = |n: &str| {
        let k = name_key(place, n);
        if !out.contains(&k) {
            out.push(k);
        }
    };
    for plate in plates {
        match place {
            "plate" => add(&plate.name),
            "acquisition" => plate.acquisitions.iter().for_each(|a| add(&a.name)),
            "well" => {
                plate.wells.iter().for_each(|w| add(&w.name));
                // every well of the layout, imaged or not
                for r in &plate.row_names {
                    for c in &plate.column_names {
                        add(&format!("{r}{c}"));
                    }
                }
            }
            "row" => plate.row_names.iter().for_each(|n| add(n)),
            _ => plate.column_names.iter().for_each(|n| add(n)),
        }
    }
    out
}

/// (positions, names) of an image's places (`_plate.places_of`); None for an image in
/// no plate.
#[allow(clippy::type_complexity)]
fn places_of(plates: &[Plate], im: &ImageInfo) -> Option<([Option<i64>; 5], [Option<String>; 5])> {
    let get = |n: &str| im.index.iter().find(|(k, _)| *k == n).map(|(_, v)| *v);
    let (p, w) = (get("plate").unwrap_or(0), get("well")?);
    let plate = plates.get(usize::try_from(p).ok()?)?;
    let well = plate.wells.get(usize::try_from(w).ok()?)?;
    let a = get("acquisition");
    let acq = a.and_then(|a| usize::try_from(a).ok()).and_then(|a| plate.acquisitions.get(a)).map(|x| x.name.clone());
    Some(([Some(p), a, Some(w), Some(well.row as i64), Some(well.column as i64)],
          [Some(plate.name.clone()), acq, Some(well.name.clone()), plate.row_names.get(well.row).cloned(),
           plate.column_names.get(well.column).cloned()]))
}

impl File {
    /// The images whose index matches `wanted`: per name, the values any of which the
    /// image's value must be (Python `File.select`). An unknown name is an error
    /// (`KeyError`); a known one no image has selects nothing. A place's name no plate
    /// has is an error naming the names there are (`ValueError`).
    pub fn select(&self, wanted: &[(&str, Vec<Value>)]) -> Result<Vec<usize>> {
        let mut unknown: Vec<&str> = wanted.iter().map(|(n, _)| *n)
            .filter(|n| !INDEX_NAMES.contains(n) && !WELL_ADDRESS.contains(n) && !PLACE_NAMES.contains(n)).collect();
        if unknown.contains(&OLD_SERIES) {
            return Err(Error::new(ErrorKind::Key,
                                  "the image index 'scene' is now called 'series' (micro-reader 0.1.0); use 'series'"));
        }
        if !unknown.is_empty() {
            unknown.sort_unstable();
            unknown.dedup();
            let list = |names: &[&str]| names.iter().map(|n| micro_reader_formats::text::repr(n)).collect::<Vec<_>>();
            let all: Vec<&str> = WELL_ADDRESS.iter().chain(PLACE_NAMES.iter()).copied().collect();
            return Err(Error::new(ErrorKind::Key, format!(
                "unknown indices [{}]; the indices are ({}), and a plate's {}", list(&unknown).join(", "),
                list(&INDEX_NAMES).join(", "), all.join(", "))));
        }
        for (name, values) in wanted {
            for v in values {
                check_span(name, v)?;
            }
        }
        // `place_conditions`: the conditions on a plate's places, taken out of `wanted`
        let mut rest: Vec<(&str, &Vec<Value>)> = wanted.iter().map(|(n, v)| (*n, v)).collect();
        let mut conditions: Vec<Condition> = Vec::new();
        for place in PLACES {
            let named = format!("{place}_name");
            if let Some(at) = rest.iter().position(|(n, _)| *n == named) {
                let (_, values) = rest.remove(at);
                if let Some(wrong) = values.iter().find(|v| !matches!(v, Value::Name(_))) {
                    return Err(type_error(format!("select({named}=...): a name, not {}; for a 0-based position, \
                                                   {place}={}", wrong.repr(), wrong.repr())));
                }
                let names = values.iter().filter_map(|v| match v { Value::Name(s) => Some(name_key(place, s)), _ => None })
                    .collect();
                conditions.push((place, Vec::new(), names));
            }
            if let Some(at) = rest.iter().position(|(n, _)| *n == place) {
                let values = rest[at].1;
                if WELL_ADDRESS.contains(&place) || values.iter().any(|v| matches!(v, Value::Name(_))) {
                    rest.remove(at);
                    conditions.push((place,
                                     values.iter().filter(|v| !matches!(v, Value::Name(_))).cloned().collect(),
                                     values.iter().filter_map(|v| match v {
                                         Value::Name(s) => Some(name_key(place, s)),
                                         _ => None,
                                     }).collect()));
                }
            }
        }
        let given: Vec<&str> = conditions.iter().map(|(p, _, _)| *p).collect();
        if (given.contains(&"well") || rest.iter().any(|(n, _)| *n == "well"))
            && (given.contains(&"row") || given.contains(&"column")) {
            return Err(type_error("select: give well= / well_name= or row= / column= (and their _name), not both \
                                   (row and column are another address of the well)".to_string()));
        }
        let plates = self.plates();
        if !conditions.is_empty() && plates.is_empty() {
            return Err(Error::new(ErrorKind::Argument, "select: plate names, well names, rows and columns are a \
                                                        plate's places; the file has no plates (open it with \
                                                        plates=True)"));
        }
        // `check_place_names`
        for (place, _, labels) in &conditions {
            if labels.is_empty() {
                continue;
            }
            let mut there = known_names(plates, place);
            let mut missing: Vec<&String> = labels.iter().filter(|l| !there.contains(l)).collect();
            if missing.is_empty() {
                continue;
            }
            missing.sort();
            missing.dedup();
            there.sort();
            let mut shown = there.iter().take(24).map(|n| micro_reader_formats::text::repr(n)).collect::<Vec<_>>().join(", ");
            if there.len() > 24 {
                shown.push_str(", ...");
            }
            return Err(Error::new(ErrorKind::Argument, format!(
                "select: no {place} named {} in the file's plates; the {place} names are: {}",
                missing.iter().map(|n| micro_reader_formats::text::repr(n)).collect::<Vec<_>>().join(", "),
                if shown.is_empty() { "none recorded".to_string() } else { shown })));
        }
        let mut out = Vec::new();
        'images: for (k, im) in self.images().iter().enumerate() {
            if !conditions.is_empty() {
                let Some((positions, names)) = places_of(plates, im) else { continue };
                for (place, numbers, labels) in &conditions {
                    let at = PLACES.iter().position(|p| p == place).unwrap();
                    let by_number = numbers.iter().any(|v| v.matches(positions[at]));
                    let by_name = names[at].as_deref().is_some_and(|n| labels.contains(&name_key(place, n)));
                    if !by_number && !by_name {
                        continue 'images;
                    }
                }
            }
            for (name, allowed) in &rest {
                let value = im.index.iter().find(|(n, _)| n == name).map(|(_, v)| *v);
                if !allowed.iter().any(|v| v.matches(value)) {
                    continue 'images;
                }
            }
            out.push(k);
        }
        Ok(out)
    }

    /// The widest range of each index in the file: how many distinct values it takes,
    /// in index order (Python `File.index_range`): with 3 tiles in series 0 and 5 in
    /// series 1, "tile" is 5.
    pub fn index_range(&self) -> Vec<(&'static str, usize)> {
        INDEX_NAMES.iter().filter_map(|&name| {
            let mut values: Vec<i64> = self.images().iter()
                .filter_map(|im| im.index.iter().find(|(k, _)| *k == name).map(|(_, v)| *v)).collect();
            if values.is_empty() {
                return None;
            }
            values.sort_unstable();
            values.dedup();
            Some((name, values.len()))
        }).collect()
    }

    /// The fields of well `well` of plate `plate` that hold images, by field number,
    /// each with its images (full resolutions only), in `images` order (Python
    /// `plate.wells[w].fields`, `_plate.navigate`).
    pub fn well_fields(&self, plate: usize, well: usize) -> Vec<(i64, Vec<usize>)> {
        let mut fields: Vec<(i64, Vec<usize>)> = Vec::new();
        for (k, im) in self.images().iter().enumerate() {
            let get = |n: &str| im.index.iter().find(|(x, _)| *x == n).map(|(_, v)| *v);
            if get("resolution").unwrap_or(0) != 0 || get("well") != Some(well as i64)
                || get("plate").unwrap_or(0) != plate as i64 {
                continue;
            }
            let f = get("field").unwrap_or(0);
            match fields.iter_mut().find(|(g, _)| *g == f) {
                Some((_, members)) => members.push(k),
                None => fields.push((f, vec![k])),
            }
        }
        fields.sort_by_key(|(f, _)| *f);
        fields
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn name_keys() {
        assert_eq!(name_key("well", "b02"), "B2");
        assert_eq!(name_key("column", "03"), "3");
        assert_eq!(name_key("column", "00"), "0");
        assert_eq!(name_key("well", "x-1"), "X-1");
        assert_eq!(name_key("plate", "b02"), "b02");
    }

    #[test]
    fn spans() {
        let s = Value::Span { start: Some(2), stop: None, step: Some(2) };
        assert!(s.matches(Some(4)) && !s.matches(Some(3)) && !s.matches(Some(0)) && !s.matches(None));
        assert!(Value::Missing.matches(None));
    }
}
