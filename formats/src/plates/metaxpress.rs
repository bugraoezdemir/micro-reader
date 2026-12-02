//! Molecular Devices MetaXpress / ImageXpress plates (`.HTD` + TIFFs), as micro-reader's
//! Python reader (backends/metaxpress.py) reads them. The `.HTD` (CSV-like, Latin-1) gives
//! the plate (`XWells` x `YWells`, `WellsSelection<row>`), the sites (`SiteSelection<row>`
//! when `Sites` is TRUE), the waves (`NWavelengths`, `WaveName<n>`), `TimePoints` and
//! `ZSteps` (folders `TimePoint_<t>`, `ZStep_<z>`); the files are named
//! `<plate>_<well>[_s<site>][_w<wave>]<rest>.TIF`.

use std::path::{Path, PathBuf};

use crate::error::{Error, ErrorKind, Result};

use super::{keep_fields, layout, quoted, row_label, Member};

fn corrupt(m: impl Into<String>) -> Error {
    Error::new(ErrorKind::Malformed, m)
}

/// A value of the `.HTD`: TRUE / FALSE, a whole number, or text.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Bool(bool),
    Int(i64),
    Text(String),
}

/// Python's int() of a stripped text (digits with an optional sign, underscores between digits).
fn py_int(v: &str) -> Option<i64> {
    let t = v.trim();
    let body = t.strip_prefix(['+', '-']).unwrap_or(t);
    if body.is_empty() || body.starts_with('_') || body.ends_with('_') || body.contains("__")
        || !body.chars().all(|c| c.is_ascii_digit() || c == '_') {
        return None;
    }
    t.replace('_', "").parse().ok()
}

/// One CSV line as `csv.reader(..., skipinitialspace=True)` splits it.
fn csv_fields(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut field = String::new();
    let mut chars = line.chars().peekable();
    let mut start = true;
    let mut quoted = false;
    while let Some(c) = chars.next() {
        if start && c == ' ' {
            continue;
        }
        if start && c == '"' {
            quoted = true;
            start = false;
            continue;
        }
        start = false;
        if quoted {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    field.push('"');
                    chars.next();
                } else {
                    quoted = false;
                }
            } else {
                field.push(c);
            }
        } else if c == ',' {
            out.push(std::mem::take(&mut field));
            start = true;
        } else {
            field.push(c);
        }
    }
    out.push(field);
    out
}

/// `parse_htd`: {key: [values]} in file order (a repeated key: the last line's values).
pub fn parse_htd(text: &str) -> Vec<(String, Vec<Value>)> {
    let mut out: Vec<(String, Vec<Value>)> = Vec::new();
    for line in text.split('\n') {
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line.is_empty() {
            continue;
        }
        let row = csv_fields(line);
        let values = row[1..].iter().map(|v| {
            let v = v.trim();
            match v.to_uppercase().as_str() {
                "TRUE" => Value::Bool(true),
                "FALSE" => Value::Bool(false),
                _ => py_int(v).map(Value::Int).unwrap_or_else(|| Value::Text(v.to_string())),
            }
        }).collect();
        let key = row[0].trim().to_string();
        match out.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 = values,
            None => out.push((key, values)),
        }
    }
    out
}

fn get<'a>(htd: &'a [(String, Vec<Value>)], key: &str) -> Option<&'a Vec<Value>> {
    htd.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn one<'a>(htd: &'a [(String, Vec<Value>)], key: &str) -> Option<&'a Value> {
    get(htd, key).and_then(|v| v.first())
}

/// Python's int() of a value as `_one` gives it (True is 1).
fn as_int(v: Option<&Value>) -> Option<i64> {
    match v {
        Some(Value::Int(i)) => Some(*i),
        Some(Value::Bool(b)) => Some(*b as i64),
        _ => None,
    }
}

fn grid(htd: &[(String, Vec<Value>)], prefix: &str, rows: i64, columns: i64) -> Vec<(i64, i64)> {
    if get(htd, &format!("{prefix}1")).is_none() {
        return (0..rows).flat_map(|r| (0..columns).map(move |c| (r, c))).collect();
    }
    let mut cells = Vec::new();
    for r in 0..rows {
        let flags = get(htd, &format!("{prefix}{}", r + 1)).cloned().unwrap_or_default();
        for c in 0..columns {
            if flags.get(c as usize) == Some(&Value::Bool(true)) {
                cells.push((r, c));
            }
        }
    }
    cells
}

/// A plane file's name: (base, well letters, column, site, wave, rest).
pub type Name = (String, String, u64, Option<u64>, Option<u64>, String);
/// A site's planes (t, wave, z) and their files.
type Planes<M> = Vec<((i64, i64, i64), M)>;

/// `NAME_RE.match`: (base, well letters, column, site, wave, rest) of a file name.
pub fn parse_name(name: &str) -> Option<Name> {
    let lower = name.to_ascii_lowercase();
    let ext = if lower.ends_with(".tiff") { 5 } else if lower.ends_with(".tif") { 4 } else { return None };
    let body: Vec<char> = name[..name.len() - ext].chars().collect();
    // the shortest base: the first '_' (after at least one character) that a well follows
    for split in 1..body.len() {
        if body[split] != '_' {
            continue;
        }
        let r = &body[split + 1..];
        if r.contains(&'.') {
            continue; // [^.]* cannot hold the dot; a later base would hold it no better
        }
        let letters = if r.len() >= 3 && r[0].is_ascii_alphabetic() && r[1].is_ascii_alphabetic() && r[2].is_ascii_digit() {
            2
        } else if r.len() >= 2 && r[0].is_ascii_alphabetic() && r[1].is_ascii_digit() {
            1
        } else {
            continue;
        };
        let mut p = letters;
        let col_end = (p..r.len().min(p + 3)).take_while(|&i| r[i].is_ascii_digit()).last().unwrap() + 1;
        let col: u64 = r[p..col_end].iter().collect::<String>().parse().ok()?;
        p = col_end;
        let number = |tag: char, p: &mut usize| -> Option<u64> {
            if *p + 2 < r.len() + 1 && *p + 1 < r.len() && r[*p] == '_' && r[*p + 1].eq_ignore_ascii_case(&tag)
                && r.get(*p + 2).is_some_and(|c| c.is_ascii_digit()) {
                let e = (*p + 2..r.len()).take_while(|&i| r[i].is_ascii_digit()).last().unwrap() + 1;
                let v = r[*p + 2..e].iter().collect::<String>().parse().ok();
                *p = e;
                return v;
            }
            None
        };
        let site = number('s', &mut p);
        let wave = number('w', &mut p);
        let base: String = body[..split].iter().collect();
        let well: String = r[..letters].iter().collect();
        return Some((base, well, col, site, wave, r[p..].iter().collect()));
    }
    None
}

fn row_number(letters: &str) -> i64 {
    letters.to_ascii_uppercase().chars().fold(0i64, |n, c| n * 26 + (c as i64 - 'A' as i64 + 1)) - 1
}

#[derive(Debug, Clone)]
pub struct Field {
    pub name: String,
    pub well: usize,
    pub field: i64,
    /// (t, c, z) indices -> file
    pub planes: Vec<((usize, usize, usize), Member)>,
}

#[derive(Debug, Clone)]
pub struct MetaXpress {
    pub name: String,
    pub rows: u64,
    pub columns: u64,
    pub wells: Vec<(u64, u64)>,
    pub warnings: Vec<(&'static str, String)>,
    /// t, c, z
    pub shape: (usize, usize, usize),
    pub channel_names: Vec<Option<Value>>,
    pub first: Member,
    pub fields: Vec<Field>,
}

fn is_dir(p: &Path) -> bool {
    p.is_dir()
}

pub fn open(path: &Path) -> Result<MetaXpress> {
    let at = quoted(path);
    let bytes = std::fs::read(path)?;
    let text: String = bytes.iter().map(|&b| b as char).collect(); // Latin-1
    let htd = parse_htd(&text);
    let (rows, columns) = match (one(&htd, "YWells"), one(&htd, "XWells")) {
        (Some(r), Some(c)) => match (as_int(Some(r)), as_int(Some(c))) {
            (Some(r), Some(c)) if r >= 1 && c >= 1 => (r, c),
            _ => return Err(corrupt(format!("{at}: the HTD file gives no plate size (XWells / YWells)"))),
        },
        _ => return Err(corrupt(format!("{at}: the HTD file gives no plate size (XWells / YWells)"))),
    };
    let n_z = match one(&htd, "ZSteps") {
        None => 1,
        Some(v) => as_int(Some(v)).filter(|z| *z >= 1).unwrap_or(1),
    };
    let wells = grid(&htd, "WellsSelection", rows, columns);
    let has_sites = one(&htd, "Sites") == Some(&Value::Bool(true));
    let sites = if has_sites {
        grid(&htd, "SiteSelection", as_int(one(&htd, "YSites")).unwrap_or(1), as_int(one(&htd, "XSites")).unwrap_or(1))
    } else {
        vec![(0, 0)]
    };
    let has_waves = one(&htd, "Waves") == Some(&Value::Bool(true));
    let n_waves = if has_waves { as_int(one(&htd, "NWavelengths")).unwrap_or(1) } else { 1 };
    let names: Vec<Option<Value>> = (1..=n_waves).map(|w| {
        if !has_waves {
            return None;
        }
        one(&htd, &format!("WaveName{w}")).filter(|v| !matches!(v, Value::Bool(false) | Value::Int(0)) && *v != &Value::Text(String::new())).cloned()
    }).collect();
    let n_times = as_int(one(&htd, "TimePoints")).filter(|t| *t != 0).unwrap_or(1);
    let folder = std::path::absolute(path).ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default();
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    // the plate's TIFFs: (row, column, site, wave, t, z) -> path
    let mut found: std::collections::HashMap<(i64, i64, u64, u64, i64, i64), PathBuf> = Default::default();
    for t in 1..=n_times {
        let sub = folder.join(format!("TimePoint_{t}"));
        let at_t = if is_dir(&sub) { sub } else if n_times == 1 { folder.clone() } else { continue };
        for z in 1..=n_z {
            let sub = at_t.join(format!("ZStep_{z}"));
            let place = if is_dir(&sub) { sub } else if n_z == 1 { at_t.clone() } else { continue };
            let Ok(rd) = std::fs::read_dir(&place) else { continue };
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                let Some((base, well, col, site, wave, rest)) = parse_name(&name) else { continue };
                if base.to_lowercase() != stem.to_lowercase() || rest.to_lowercase().contains("thumb") {
                    continue;
                }
                if site.is_some() != has_sites || wave.is_some() != has_waves {
                    continue;
                }
                let key = (row_number(&well), col as i64 - 1, site.unwrap_or(1), wave.unwrap_or(1), t, z);
                let p = place.join(&name);
                if let Some(prev) = found.get(&key) {
                    return Err(corrupt(format!("{} and {} are the same plane", quoted(&p), quoted(prev))));
                }
                found.insert(key, p);
            }
        }
    }
    let expected = |r: i64, c: i64, s: u64, w: i64, t: i64, z: i64| -> PathBuf {
        let mut name = format!("{stem}_{}{:02}", row_label(r as u64), c + 1);
        if has_sites {
            name.push_str(&format!("_s{s}"));
        }
        if has_waves {
            name.push_str(&format!("_w{w}"));
        }
        name.push_str(".TIF");
        let mut p = folder.clone();
        if n_times > 1 {
            p = p.join(format!("TimePoint_{t}"));
        }
        if n_z > 1 {
            p = p.join(format!("ZStep_{z}"));
        }
        p.join(name)
    };
    type Key = (i64, i64, u64);
    let mut listed: Vec<(Key, Planes<Option<Member>>)> = Vec::new();
    for (r, c) in &wells {
        for s in 1..=sites.len() as u64 {
            let mut planes = Vec::new();
            for t in 1..=n_times {
                for w in 1..=n_waves {
                    for z in 1..=n_z {
                        let p = found.get(&(*r, *c, s, w as u64, t, z)).cloned().unwrap_or_else(|| expected(*r, *c, s, w, t, z));
                        planes.push(((t, w, z), Some(Member { path: p, page: None })));
                    }
                }
            }
            listed.push(((*r, *c, s), planes));
        }
    }
    let wanted: Vec<(i64, i64, i64)> = (1..=n_times).flat_map(|t| (1..=n_waves).flat_map(move |w| (1..=n_z).map(move |z| (t, w, z)))).collect();
    let (kept, missing) = keep_fields(&listed, &wanted, &at, |k: &Key| format!("({}, {}, {})", k.0, k.1, k.2))?;
    let mut wells_rc: Vec<(u64, u64)> = kept.iter().map(|((r, c, _), _)| (*r as u64, *c as u64)).collect();
    wells_rc.sort_unstable();
    wells_rc.dedup();
    let first = kept[0].1[0].1.clone();
    let well_of = |k: &Key| wells_rc.binary_search(&(k.0 as u64, k.1 as u64)).unwrap();
    let mut order: Vec<&(Key, Planes<Member>)> = kept.iter().collect();
    order.sort_by_key(|(k, _)| (well_of(k), k.2));
    let fields = order.into_iter().map(|(key, planes)| Field {
        name: format!("{stem} well {}{} field {}", row_label(key.0 as u64), key.1 + 1, key.2 - 1),
        well: well_of(key), field: key.2 as i64 - 1,
        planes: planes.iter().map(|((t, w, z), m)| (((t - 1) as usize, (w - 1) as usize, (z - 1) as usize), m.clone())).collect(),
    }).collect();
    let ((rows_l, cols_l), layout_warning) = layout(rows as u64, columns as u64, &wells_rc, &at);
    let mut warnings = Vec::new();
    warnings.extend(missing.map(|w| ("missing", w)));
    warnings.extend(layout_warning.map(|w| ("layout", w)));
    Ok(MetaXpress { name: stem, rows: rows_l, columns: cols_l, wells: wells_rc, warnings,
                    shape: (n_times as usize, n_waves as usize, n_z as usize), channel_names: names, first, fields })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_htd() {
        assert_eq!(parse_name("plate_A01_s2_w1abc.TIF"), Some(("plate".into(), "A".into(), 1, Some(2), Some(1), "abc".into())));
        assert_eq!(parse_name("my_plate_B12_w3.tif").map(|n| (n.0, n.1, n.2, n.4)), Some(("my_plate".into(), "B".into(), 12, Some(3))));
        let h = parse_htd("\"XWells\", 12\r\n\"Sites\", TRUE\r\n\"WaveName1\", \"DAPI\"\r\n");
        assert_eq!(one(&h, "XWells"), Some(&Value::Int(12)));
        assert_eq!(one(&h, "Sites"), Some(&Value::Bool(true)));
        assert_eq!(one(&h, "WaveName1"), Some(&Value::Text("DAPI".into())));
    }
}
