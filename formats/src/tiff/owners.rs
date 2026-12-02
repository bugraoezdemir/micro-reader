//! The TIFF backend's owner rules and grouping tests (Workplan MR56 stage 5; Python's
//! `tiff.owner`, `may_own`, `may_index`, `worth_opening`): NDTiff datasets and
//! Micro-Manager stacks are one image whichever of their files is opened; an OME-TIFF
//! that names other files of its set is worth opening as an index.

use std::cmp::Ordering;
use std::path::{Path, PathBuf};

use crate::parts::{basename, dirname, find, join, Owned, Part};

/// Micro-Manager stack files: `<prefix>_MMStack*.tif` (tifffile's rule).
pub const MMSTACK: &str = "_mmstack";
/// The frame index of an NDTiff dataset (Micro-Manager 2), in its folder.
pub const NDTIFF_INDEX: &str = "NDTiff.index";
/// OME-TIFF file names (a file of a multi-file set names the others).
pub const OME_SUFFIXES: [&str; 5] = [".ome.tif", ".ome.tiff", ".ome.btf", ".ome.tf2", ".ome.tf8"];
const MAGIC: [&[u8; 4]; 4] = [b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"];

/// `may_index`: an OME-TIFF may be one file of a multi-file set (reads nothing).
pub fn may_index(name: &str) -> bool {
    let lower = name.to_lowercase();
    OME_SUFFIXES.iter().any(|s| lower.ends_with(s))
}

/// `may_own`: a Micro-Manager stack or side file, an NDTiff.index, or any file next to
/// one (`index_here`: the folder has an NDTiff.index; the caller lists folders once).
pub fn may_own(name: &str, index_here: bool) -> bool {
    let lower = name.to_lowercase();
    lower.contains(MMSTACK) || lower == NDTIFF_INDEX.to_lowercase() || index_here
}

/// One part of `_natural`'s key: text, or a run of digits compared as a number.
#[derive(Debug, PartialEq, Eq)]
enum Piece {
    Text(String),
    Number(String),
}

impl Ord for Piece {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Piece::Text(a), Piece::Text(b)) => a.cmp(b),
            (Piece::Number(a), Piece::Number(b)) => {
                let (a, b) = (a.trim_start_matches('0'), b.trim_start_matches('0'));
                a.len().cmp(&b.len()).then_with(|| a.cmp(b))
            }
            // re.split(r"(\d+)") alternates text and numbers: never compared
            (Piece::Text(_), Piece::Number(_)) => Ordering::Less,
            (Piece::Number(_), Piece::Text(_)) => Ordering::Greater,
        }
    }
}

impl PartialOrd for Piece {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// `_natural`: the name's lower case split into text and digit runs.
fn natural(name: &str) -> Vec<Piece> {
    let mut out = Vec::new();
    let mut text = String::new();
    let mut digits = String::new();
    for c in name.to_lowercase().chars() {
        if c.is_ascii_digit() {
            digits.push(c);
        } else {
            if !digits.is_empty() {
                out.push(Piece::Text(std::mem::take(&mut text)));
                out.push(Piece::Number(std::mem::take(&mut digits)));
            }
            text.push(c);
        }
    }
    out.push(Piece::Text(text));
    if !digits.is_empty() {
        out.push(Piece::Number(digits));
        out.push(Piece::Text(String::new()));
    }
    out
}

/// `_ndtiff_first_file`: the file of the first frame NDTiff.index lists.
fn ndtiff_first_file(index: &Path) -> Option<String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(index).ok()?;
    let mut four = [0u8; 4];
    f.read_exact(&mut four).ok()?;
    let n = i32::from_le_bytes(four);
    let at = f.stream_position().ok()? as i64 + n as i64;
    if at < 0 {
        return None;                                     // seek before the start: OSError
    }
    f.seek(SeekFrom::Start(at as u64)).ok()?;
    f.read_exact(&mut four).ok()?;
    let k = i32::from_le_bytes(four);
    if !(1..4096).contains(&k) {
        return None;
    }
    let mut name = Vec::new();
    f.take(k as u64).read_to_end(&mut name).ok()?;
    String::from_utf8(name).ok()
}

/// `tiff.owner`: an NDTiff dataset's index, folder and other files are parts of the
/// dataset's first file; the files of a Micro-Manager stack (and its metadata.txt) of
/// the first in natural order.
pub fn owner(path: &Path, head: Option<&[u8]>) -> Owned {
    let mut w = Vec::new();
    let name = basename(path);
    let lower = name.to_lowercase();
    let tiff_name = lower.ends_with(".tif") || lower.ends_with(".tiff");
    let stack_file = tiff_name && head.is_some_and(|h| MAGIC.iter().any(|m| h.starts_with(*m)));
    let side_file = lower.ends_with("_metadata.txt");
    if head.is_some() && lower.contains(MMSTACK) && (stack_file || side_file) {
        let at = lower.find(MMSTACK).unwrap() + MMSTACK.len();
        let prefix = &lower[..at];
        let folder = dirname(path);
        let listed = if folder.as_os_str().is_empty() { Path::new(".") } else { folder.as_path() };
        let mut members: Vec<String> = std::fs::read_dir(listed).map(|it| it.filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|e| {
                let l = e.to_lowercase();
                l.starts_with(prefix) && (l.ends_with(".tif") || l.ends_with(".tiff"))
            }).collect()).unwrap_or_default();
        members.sort_by_key(|m| natural(m));
        return match members.first() {
            Some(m) if *m != name => {
                let main = join(&folder, m);
                (Some(Part::of(main)), w)
            }
            _ => (None, w),
        };
    }
    let mut member = false;
    let index: PathBuf = if path.is_dir() {
        match find(path, NDTIFF_INDEX, &mut w) {
            Some(i) => i,
            None => return (None, w),
        }
    } else if lower == NDTIFF_INDEX.to_lowercase() {
        path.to_path_buf()
    } else {
        let i = join(&dirname(path), NDTIFF_INDEX);
        if !i.is_file() {
            return (None, w);
        }
        member = true;
        i
    };
    let folder = dirname(&index);
    let first = ndtiff_first_file(&index);
    if member && first.as_ref().is_none_or(|f| f.to_lowercase() == lower) {
        return (None, w);                                // the dataset's own first file
    }
    let main = first.as_deref().filter(|f| !f.is_empty()).and_then(|f| find(&folder, f, &mut w));
    let expected = join(&folder, first.as_deref().filter(|f| !f.is_empty()).unwrap_or("<the files NDTiff.index lists>"));
    (Some(Part { main, expected, standalone: member && stack_file, member: false, hint: String::new() }), w)
}

/// The file names the TiffData of an OME-XML name (`<UUID ... FileName="...">`,
/// `_UUID_FILE`).
fn uuid_files(text: &str) -> Vec<&str> {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(lt) = rest.find('<') {
        let tag = &rest[lt + 1..];
        // an optional `prefix:`, then UUID and a word boundary
        let mut body = tag;
        if let Some(colon) = tag.find(':') {
            if colon > 0 && tag[..colon].chars().all(word) {
                body = &tag[colon + 1..];
            }
        }
        let after = body.strip_prefix("UUID").filter(|r| !r.starts_with(word));
        let Some(after) = after.or_else(|| tag.strip_prefix("UUID").filter(|r| !r.starts_with(word))) else {
            rest = tag;
            continue;
        };
        // [^>]* then the last `FileName="` before the tag's end (greedy), word-bounded
        let end = after.find('>').unwrap_or(after.len());
        let inside = &after[..end];
        let mut found = None;
        let mut from = 0;
        while let Some(k) = inside[from..].find("FileName=\"") {
            let at = from + k;
            let bounded = at == 0 || !inside[..at].ends_with(word);
            if bounded {
                let value = &after[at + 10..];
                if let Some(q) = value.find('"') {
                    if q > 0 {
                        found = Some((at, &value[..q], at + 10 + q + 1));
                    }
                }
            }
            from = at + 1;
        }
        match found {
            Some((_, name, stop)) => {
                out.push(name);
                rest = &after[stop..];
            }
            None => rest = tag,
        }
    }
    out
}

/// `worth_opening`: an OME-TIFF whose first page's OME-XML names another file of its
/// set (not a `BinaryOnly` stub, not a Micro-Manager file).
pub fn worth_opening(path: &Path) -> bool {
    let name = basename(path).to_lowercase();
    if name.contains(MMSTACK) {
        return false;
    }
    let Ok((header, Some(ifd), m)) = super::structure::open_first(path) else { return false };
    if ifd.tags.iter().any(|t| t.code == 51123) {
        return false;
    }
    let r = m.reader(header);
    let text = super::model::description(&r, &ifd);
    if !text.contains("<OME") || text.contains("BinaryOnly") {
        return false;
    }
    uuid_files(&text).iter().any(|f| basename(Path::new(&f.replace('\\', "/"))).to_lowercase() != name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_order_puts_pos0_before_pos0_1_and_pos1() {
        let mut v = vec!["a_MMStack_Pos1.ome.tif", "a_MMStack_Pos0_1.ome.tif", "a_MMStack_Pos0.ome.tif",
                         "a_MMStack_Pos10.ome.tif", "a_MMStack_Pos2.ome.tif"];
        v.sort_by_key(|m| natural(m));
        assert_eq!(v, ["a_MMStack_Pos0.ome.tif", "a_MMStack_Pos0_1.ome.tif", "a_MMStack_Pos1.ome.tif",
                       "a_MMStack_Pos2.ome.tif", "a_MMStack_Pos10.ome.tif"]);
    }

    #[test]
    fn uuid_file_names_as_the_regex_finds_them() {
        let x = r#"<OME><Image><TiffData><UUID FileName="a.ome.tif">u1</UUID></TiffData>
                   <TiffData><ome:UUID x="1" FileName="b.ome.tif">u2</ome:UUID><UUIDX FileName="c"/>
                   <UUID>u3</UUID><UUID AFileName="d" FileName="e.tif"/></TiffData></Image></OME>"#;
        assert_eq!(uuid_files(x), vec!["a.ome.tif", "b.ome.tif", "e.tif"]);
    }
}
