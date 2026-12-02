//! Composite files' parts (docs/COMPOSITE.md; Python's `_parts`): which main file a part
//! belongs to, as each format's `owner` rule says (`dv::owner`, `ics::owner`,
//! `metamorph::owner`, `micromanager::owner`, `bdv::owner`).

use std::path::{Path, PathBuf};

/// Bytes read from the start of a file for owner rules and sniffing (`_parts.HEAD_BYTES`).
pub const HEAD_BYTES: usize = 1024;

/// `_parts.Part`: the path is a part of the composite whose main file is `main` (None:
/// missing; `expected` names it); `standalone`: the part is an image of its own, read as
/// itself when the main file is missing; `hint`: what can be opened when `main` is
/// missing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    pub main: Option<PathBuf>,
    pub expected: PathBuf,
    pub standalone: bool,
    pub member: bool,
    pub hint: String,
}

impl Part {
    pub fn of(main: PathBuf) -> Part {
        Part { expected: main.clone(), main: Some(main), standalone: false, member: false, hint: String::new() }
    }

    pub fn standalone(main: PathBuf) -> Part {
        Part { standalone: true, ..Part::of(main) }
    }

    pub fn missing(expected: PathBuf, hint: String) -> Part {
        Part { main: None, expected, standalone: false, member: false, hint }
    }
}

/// An owner rule's answer: the part (None: not a part), and the warnings it gives, as
/// (kind, text).
pub type Owned = (Option<Part>, Vec<(&'static str, String)>);

/// `_parts.read_head`: a file's first `HEAD_BYTES` (None: unreadable).
pub fn read_head(path: &Path) -> Option<Vec<u8>> {
    use std::io::Read;
    let f = std::fs::File::open(path).ok()?;
    let mut out = Vec::with_capacity(HEAD_BYTES);
    f.take(HEAD_BYTES as u64).read_to_end(&mut out).ok()?;
    Some(out)
}

/// `os.path.dirname` of a path as given (not made absolute).
pub fn dirname(path: &Path) -> PathBuf {
    path.parent().map(Path::to_path_buf).unwrap_or_default()
}

/// `os.path.dirname(os.path.abspath(path))`.
pub fn abs_dirname(path: &Path) -> PathBuf {
    std::path::absolute(path).ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default()
}

/// `os.path.basename`.
pub fn basename(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// `os.path.join(folder, name)`, with Python's "" folder: the name alone.
pub fn join(folder: &Path, name: &str) -> PathBuf {
    if folder.as_os_str().is_empty() { PathBuf::from(name) } else { folder.join(name) }
}

/// `_parts.find` with its several-match warning collected.
pub fn find(folder: &Path, name: &str, warnings: &mut Vec<(&'static str, String)>) -> Option<PathBuf> {
    match crate::text::find(folder, name) {
        crate::text::Found::File(p) => Some(join(folder, &basename(&p))),
        crate::text::Found::None => None,
        crate::text::Found::Several(m) => {
            warnings.push(("composite", crate::text::several_message(folder, name, &m)));
            None
        }
    }
}

/// `os.path.samefile`.
pub fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

/// `name[:-k]`: the name without its last `k` characters.
pub fn cut(name: &str, k: usize) -> String {
    let n = name.chars().count();
    name.chars().take(n.saturating_sub(k)).collect()
}

/// Python's `os.path.normpath` on this platform.
pub fn normpath(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}
