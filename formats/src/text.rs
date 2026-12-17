//! Text and file-name helpers the formats share: Python's repr of a string (messages
//! quote paths and values as the Python reader does), `_parts.find` (a file a format
//! names, found apart from letter case) and `datetime.fromisoformat` (the time stamps
//! CV7000 and CZI measure their time steps from).

use std::path::{Path, PathBuf};

/// Python's repr of a str.
pub fn repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::from(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

/// Python's repr of a path string, as messages quote it.
pub fn quoted(p: &Path) -> String {
    repr(&p.to_string_lossy())
}

/// Python's repr of a float: the shortest digits that read back, in fixed notation
/// for exponents -4..15, else as `1.5e-05` / `1e+16`.
pub fn float_repr(v: f64) -> String {
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0.0" } else { "0.0" }.to_string();
    }
    let e = format!("{v:e}");
    let (mantissa, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let sign = if mantissa.starts_with('-') { "-" } else { "" };
    let digits: String = mantissa.trim_start_matches('-').replace('.', "");
    if !(-4..16).contains(&exp) {
        let m = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits };
        return format!("{sign}{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    }
    if exp >= 0 {
        let point = exp as usize + 1;
        if digits.len() <= point {
            format!("{sign}{digits}{}.0", "0".repeat(point - digits.len()))
        } else {
            format!("{sign}{}.{}", &digits[..point], &digits[point..])
        }
    } else {
        format!("{sign}0.{}{digits}", "0".repeat((-exp - 1) as usize))
    }
}

/// What `find` found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Found {
    /// The file, spelled as the folder spells it.
    File(PathBuf),
    /// No such file.
    None,
    /// Several entries match apart from letter case (sorted): the rule names one file,
    /// so none is used (`_parts.find` warns with a CompositeWarning).
    Several(Vec<String>),
}

impl Found {
    pub fn file(self) -> Option<PathBuf> {
        match self {
            Found::File(p) => Some(p),
            _ => None,
        }
    }
}

/// A folder's entries: each name (lossy) and its `DirEntry`, whose file type costs nothing
/// more where the listing gives it.
pub type Listing = Vec<(String, std::fs::DirEntry)>;

thread_local! {
    /// The folders listed within one `open` (`ListingScope`), by absolute path; None: the
    /// folder could not be listed.
    static LISTINGS: std::cell::RefCell<Option<std::collections::HashMap<PathBuf, Option<std::sync::Arc<Listing>>>>> =
        const { std::cell::RefCell::new(None) };
    /// The threads a check of a listing may use within the scope (`ListingScope::enter`);
    /// 1 outside one.
    static LISTING_THREADS: std::cell::Cell<usize> = const { std::cell::Cell::new(1) };
}

/// Within one `open`: each folder is listed once, however many owner rules and existence
/// checks ask about it. A Harmony export keeps every plane in one `Images` folder (half a
/// million files), and its index was looked up there by the Leica and Harmony owner rules
/// and its planes checked there again: three listings of 30-40 s each on NFS (2026-12).
/// Nested scopes share the outermost one, as `HeadScope` does.
pub struct ListingScope {
    outermost: bool,
}

impl ListingScope {
    /// `threads`: the most threads a check of a listing may use within the scope (the
    /// reader's own setting, `Reader::threads`); a nested scope keeps the outermost's.
    pub fn enter(threads: usize) -> Self {
        let outermost = LISTINGS.with(|l| {
            let mut l = l.borrow_mut();
            let first = l.is_none();
            if first {
                *l = Some(Default::default());
            }
            first
        });
        if outermost {
            LISTING_THREADS.with(|t| t.set(threads.max(1)));
        }
        Self { outermost }
    }
}

impl Drop for ListingScope {
    fn drop(&mut self) {
        if self.outermost {
            LISTINGS.with(|l| *l.borrow_mut() = None);
            LISTING_THREADS.with(|t| t.set(1));
        }
    }
}

/// The most threads a check of a listing may use: the outermost `ListingScope`'s, 1
/// outside one.
pub fn listing_threads() -> usize {
    LISTING_THREADS.with(std::cell::Cell::get)
}

/// `folder`'s entries (`""`: the current folder), None when it cannot be listed: listed
/// once within a `ListingScope`, else every time.
pub fn listing(folder: &Path) -> Option<std::sync::Arc<Listing>> {
    let dir = if folder.as_os_str().is_empty() { Path::new(".") } else { folder };
    let key = std::path::absolute(dir).unwrap_or_else(|_| dir.to_path_buf());
    if let Some(found) = LISTINGS.with(|l| l.borrow().as_ref().and_then(|m| m.get(&key).cloned())) {
        return found;
    }
    let found = std::fs::read_dir(dir).ok().map(|rd| {
        std::sync::Arc::new(rd.flatten().map(|e| (e.file_name().to_string_lossy().into_owned(), e)).collect::<Listing>())
    });
    LISTINGS.with(|l| {
        if let Some(m) = l.borrow_mut().as_mut() {
            m.insert(key, found.clone());
        }
    });
    found
}

/// `_parts.find`: `name` in `folder`, the exact name, else the one entry whose name
/// differs only in letter case.
pub fn find(folder: &Path, name: &str) -> Found {
    let Some(entries) = listing(folder) else {
        let exact = folder.join(name);
        return if exact.exists() { Found::File(exact) } else { Found::None };
    };
    if entries.iter().any(|(e, _)| e == name) {
        return Found::File(folder.join(name));
    }
    let lower = name.to_lowercase();
    let mut matches: Vec<String> = entries.iter().filter(|(e, _)| e.to_lowercase() == lower).map(|(e, _)| e.clone()).collect();
    match matches.len() {
        0 => Found::None,
        1 => Found::File(folder.join(&matches[0])),
        _ => {
            matches.sort();
            Found::Several(matches)
        }
    }
}

/// The message `_parts.find` warns with when several entries match.
pub fn several_message(folder: &Path, name: &str, matches: &[String]) -> String {
    let listed: Vec<String> = matches.iter().map(|m| repr(m)).collect();
    format!("{}: {} files match {} apart from letter case ([{}]): none is used",
            quoted(folder), matches.len(), repr(name), listed.join(", "))
}

/// `os.path.splitext(name)[0]`: the name without its last extension (a leading dot
/// starts no extension).
pub fn stem(name: &str) -> &str {
    let lead = name.len() - name.trim_start_matches('.').len();
    match name[lead..].rfind('.') {
        Some(k) => &name[..lead + k],
        None => name,
    }
}

/// `os.path.splitext(name)[1]`: the extension `stem` leaves ("" without one).
pub fn extension(name: &str) -> &str {
    &name[stem(name).len()..]
}

/// `urllib.parse.unquote`: %XX escapes decoded as UTF-8 (invalid bytes replaced).
pub fn unquote(s: &str) -> String {
    if !s.contains('%') {
        return s.to_string();
    }
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut k = 0;
    while k < b.len() {
        if b[k] == b'%' && k + 2 < b.len() {
            let hex = std::str::from_utf8(&b[k + 1..k + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok());
            if let Some(v) = hex {
                out.push(v);
                k += 3;
                continue;
            }
        }
        out.push(b[k]);
        k += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `os.path.normpath` of a relative reference written with `/` (Windows separators
/// on Windows): `.` dropped, `..` folded where it can be, leading `..` kept.
pub fn normpath(rel: &str) -> String {
    let sep = if cfg!(windows) { '\\' } else { '/' };
    let text = if cfg!(windows) { rel.replace('/', "\\") } else { rel.to_string() };
    let rooted = text.starts_with(sep);
    let mut parts: Vec<&str> = Vec::new();
    for p in text.split(sep) {
        match p {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|l| *l != "..") {
                    parts.pop();
                } else if !rooted {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    let joined = parts.join(&sep.to_string());
    match (rooted, joined.is_empty()) {
        (true, _) => format!("{sep}{joined}"),
        (false, true) => ".".to_string(),
        (false, false) => joined,
    }
}

/// `_parts.resolve`: a file a format references by a relative path (URL-quoted,
/// possibly with backslashes and another letter case): the path joined, else each
/// level found with `find`. Err: the message `CorruptFileError` carries.
pub fn resolve(folder: &Path, reference: &str, where_: &str) -> std::result::Result<PathBuf, String> {
    let rel = normpath(&unquote(reference).replace('\\', "/"));
    let path = folder.join(&rel);
    if path.exists() {
        return Ok(path);
    }
    let sep = if cfg!(windows) { '\\' } else { '/' };
    let mut current = folder.to_path_buf();
    for part in rel.split(sep) {
        match find(&current, part) {
            Found::File(p) => current = p,
            _ => return Err(format!("{where_}: referenced file {} not found", repr(reference))),
        }
    }
    Ok(current)
}

/// Python's `'{:g}'.format(v)`.
pub fn fmt_g(v: f64) -> String {
    if v == 0.0 {
        return if v.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    if !v.is_finite() {
        return if v.is_nan() { "nan".into() } else if v > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let e = format!("{v:.5e}");
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    if !(-4..6).contains(&exp) {
        let m = mant.trim_end_matches('0').trim_end_matches('.');
        return format!("{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    }
    let s = format!("{:.*}", (5 - exp).max(0) as usize, v);
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

/// Bytes decoded as cp1252 (Python's codec: the five bytes it leaves undefined fail ->
/// None).
pub fn cp1252(raw: &[u8]) -> Option<String> {
    const HIGH: [u16; 32] = [
        0x20AC, 0, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0, 0x017D, 0,
        0, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0, 0x017E, 0x0178,
    ];
    raw.iter().map(|&b| if (0x80..0xA0).contains(&b) {
        match HIGH[(b - 0x80) as usize] { 0 => None, u => char::from_u32(u as u32) }
    } else {
        Some(b as char)
    }).collect()
}

/// Python's repr of bytes (`str(b"...")`).
pub fn bytes_repr(b: &[u8]) -> String {
    let q = if b.contains(&b'\'') && !b.contains(&b'"') { '"' } else { '\'' };
    let mut out = format!("b{q}");
    for &c in b {
        match c {
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            c if c as char == q => {
                out.push('\\');
                out.push(q);
            }
            0x20..=0x7e => out.push(c as char),
            c => out.push_str(&format!("\\x{c:02x}")),
        }
    }
    out.push(q);
    out
}

/// NaN, Infinity and -Infinity outside strings made `null` (serde_json does not read them).
pub fn json_without_non_finite(text: &str) -> std::borrow::Cow<'_, str> {
    if !(text.contains("NaN") || text.contains("Infinity")) {
        return std::borrow::Cow::Borrowed(text);
    }
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let (mut k, mut start, mut in_str) = (0usize, 0usize, false);
    while k < b.len() {
        let c = b[k];
        if in_str {
            if c == b'\\' {
                k += 2;
                continue;
            }
            if c == b'"' {
                in_str = false;
            }
            k += 1;
            continue;
        }
        if c == b'"' {
            in_str = true;
            k += 1;
            continue;
        }
        let word = if b[k..].starts_with(b"-Infinity") {
            9
        } else if b[k..].starts_with(b"Infinity") {
            8
        } else if b[k..].starts_with(b"NaN") {
            3
        } else {
            0
        };
        if word > 0 {
            out.push_str(&text[start..k]);
            out.push_str("null");
            k += word;
            start = k;
            continue;
        }
        k += 1;
    }
    out.push_str(&text[start..]);
    std::borrow::Cow::Owned(out)
}

/// Python's `datetime.fromisoformat` as microseconds since 1970 (UTC when the time names
/// its offset), or None.
pub fn iso_micros(v: &str) -> Option<i64> {
    let v = v.trim();
    let (date, rest) = if v.len() > 10 && matches!(v.as_bytes()[10], b'T' | b' ') { (&v[..10], &v[11..]) } else { (v, "") };
    let d: Vec<&str> = date.split('-').collect();
    if d.len() != 3 || d[0].len() != 4 || d[1].len() != 2 || d[2].len() != 2 {
        return None;
    }
    let (y, mo, day): (i64, i64, i64) = (d[0].parse().ok()?, d[1].parse().ok()?, d[2].parse().ok()?);
    if !(1..=12).contains(&mo) || !(1..=31).contains(&day) {
        return None;
    }
    // the time and its offset
    let (time, offset) = match rest.find(['+', '-', 'Z']) {
        Some(k) => (&rest[..k], &rest[k..]),
        None => (rest, ""),
    };
    let mut secs = 0i64;
    let mut micros = 0i64;
    if !time.is_empty() {
        let (hms, frac) = match time.split_once(['.', ',']) {
            Some((a, b)) => (a, b),
            None => (time, ""),
        };
        let t: Vec<&str> = hms.split(':').collect();
        let h: i64 = t.first()?.parse().ok()?;
        let mi: i64 = t.get(1).map_or(Some(0), |s| s.parse().ok())?;
        let s: i64 = t.get(2).map_or(Some(0), |s| s.parse().ok())?;
        if h > 23 || mi > 59 || s > 59 || t.len() > 3 {
            return None;
        }
        secs = h * 3600 + mi * 60 + s;
        if !frac.is_empty() {
            if !frac.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let six: String = frac.chars().chain(std::iter::repeat('0')).take(6).collect();
            micros = six.parse().ok()?;
        }
    }
    let off = match offset {
        "" => 0,
        "Z" => 0,
        o => {
            let sign = if o.starts_with('-') { -1 } else { 1 };
            let body = o[1..].replace(':', "");
            if body.len() < 4 {
                return None;
            }
            sign * (body[..2].parse::<i64>().ok()? * 3600 + body[2..4].parse::<i64>().ok()? * 60)
        }
    };
    // days since 1970-01-01 (proleptic Gregorian)
    let (yy, mm) = if mo <= 2 { (y - 1, mo + 9) } else { (y, mo - 3) };
    let era = yy.div_euclid(400);
    let yoe = yy - era * 400;
    let doy = (153 * mm + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    Some(((days * 86400 + secs - off) * 1_000_000) + micros)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::sync::Arc;

    fn names(folder: &Path) -> BTreeSet<String> {
        listing(folder).expect("listed").iter().map(|(n, _)| n.clone()).collect()
    }

    fn set(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|n| n.to_string()).collect()
    }

    /// Within a scope a folder is listed once, nested scopes share the outermost one (its
    /// threads too), and after the scope it is listed again; outside one, every time.
    #[test]
    fn a_folder_is_listed_once_within_a_scope() {
        let dir = std::env::temp_dir().join(format!("mr-listing-scope-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let add = |name: &str| std::fs::write(dir.join(name), b"x").unwrap();
        add("a");
        assert_eq!(listing_threads(), 1);
        assert_eq!(names(&dir), set(&["a"]));
        add("b");
        assert_eq!(names(&dir), set(&["a", "b"]), "outside a scope: listed every time");
        {
            let _outer = ListingScope::enter(4);
            assert_eq!(listing_threads(), 4);
            let first = listing(&dir).unwrap();
            add("c");
            {
                let _inner = ListingScope::enter(2);
                assert_eq!(listing_threads(), 4, "a nested scope keeps the outermost's threads");
                assert!(Arc::ptr_eq(&first, &listing(&dir).unwrap()), "a nested scope shares the listing");
            }
            assert!(Arc::ptr_eq(&first, &listing(&dir).unwrap()), "the outer scope outlives the nested one");
            assert_eq!(names(&dir), set(&["a", "b"]), "within the scope: listed once");
            assert!(listing(&dir.join("missing")).is_none());
        }
        assert_eq!(listing_threads(), 1);
        assert_eq!(names(&dir), set(&["a", "b", "c"]), "after the scope: listed again");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
