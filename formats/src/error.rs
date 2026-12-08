//! The format modules' one error type: what went wrong and where, as the byte
//! offset, the element (DICOM) and the path through nested structures.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// The file could not be opened or read.
    Io,
    /// The file is not there (Python's `FileNotFoundError`, an `OSError`).
    NotFound,
    /// The bytes are not a file of the format: the phrase says which ("not a DICOM file").
    NotFormat(&'static str),
    /// The file ends inside an element, an item or the pixel data.
    Truncated,
    /// The structure contradicts the standard (a length past its container, an item
    /// where an element must be, an offset table pointing inside a fragment ...).
    Malformed,
    /// Valid DICOM that this parser does not handle yet, named.
    Unsupported,
    /// A block that must be decoded whole does not fit the memory budget (micro-reader's
    /// `MemoryLimitError`).
    MemoryLimit,
    /// A path that names several datasets (a folder holding several images): the
    /// message lists them (micro-reader's `MicroReaderError` of `open(folder)`).
    Ambiguous,
    /// An argument the caller gave is not one the function takes (micro-reader's
    /// `ValueError` of `open(rename=...)`).
    Argument,
    /// A name the caller gave that is not one the function knows (micro-reader's
    /// `KeyError` of `select(nme=...)`).
    Key,
    /// An argument of the wrong kind (micro-reader's `TypeError`: a number where a name
    /// must be).
    Type,
    /// A file an OME set's metadata names that is not the one it describes (its UUID is
    /// another): micro-reader's `NotInItsSet`, a `CorruptFileError`.
    NotInItsSet,
}

impl ErrorKind {
    pub const NOT_DICOM: ErrorKind = ErrorKind::NotFormat("not a DICOM file");
    pub const NOT_CZI: ErrorKind = ErrorKind::NotFormat("not a CZI file");

    pub fn word(self) -> &'static str {
        match self {
            ErrorKind::Io => "I/O error",
            ErrorKind::NotFound => "not found",
            ErrorKind::NotFormat(phrase) => phrase,
            ErrorKind::Truncated => "truncated",
            ErrorKind::Malformed => "malformed",
            ErrorKind::Unsupported => "unsupported",
            ErrorKind::MemoryLimit => "over the memory limit",
            ErrorKind::Ambiguous => "several datasets",
            ErrorKind::Argument | ErrorKind::Key | ErrorKind::Type => "invalid argument",
            ErrorKind::NotInItsSet => "not in its set",
        }
    }

    /// The exception micro-reader's Python API raises for an error of this kind: what a
    /// Python binding maps it to, and what `group_files` names in a group's notes
    /// ("cannot be read: CorruptFileError: ...").
    pub fn python_name(self) -> &'static str {
        match self {
            ErrorKind::Io => "OSError",
            ErrorKind::NotFound => "FileNotFoundError",
            ErrorKind::NotFormat(_) | ErrorKind::Truncated | ErrorKind::Malformed => "CorruptFileError",
            ErrorKind::Unsupported => "UnsupportedFormatError",
            ErrorKind::MemoryLimit => "MemoryLimitError",
            ErrorKind::Ambiguous => "MicroReaderError",
            ErrorKind::Argument => "ValueError",
            ErrorKind::Key => "KeyError",
            ErrorKind::Type => "TypeError",
            ErrorKind::NotInItsSet => "NotInItsSet",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Error {
    pub kind: ErrorKind,
    pub message: String,
    /// Byte offset in the file (in the inflated data for deflated files).
    pub offset: Option<u64>,
    /// The element being read.
    pub tag: Option<u32>,
    /// Outermost first, such as `PerFrameFunctionalGroupsSequence[3]`.
    pub path: Vec<String>,
    /// Warnings due before this error, in order, as (kind, text): what the Python reader
    /// warns before it raises (a plate whose files are all missing: the missing-images
    /// warning, then the error).
    pub warnings: Vec<(&'static str, String)>,
}

impl Error {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self { kind, message: message.into(), offset: None, tag: None, path: Vec::new(), warnings: Vec::new() }
    }

    /// The error with `earlier` warnings first (those given before it).
    pub fn before(mut self, earlier: &[(&'static str, String)]) -> Self {
        let mut w = earlier.to_vec();
        w.append(&mut self.warnings);
        self.warnings = w;
        self
    }

    pub fn at(mut self, offset: u64) -> Self {
        if self.offset.is_none() {
            self.offset = Some(offset);
        }
        self
    }

    pub fn with_tag(mut self, tag: u32) -> Self {
        if self.tag.is_none() {
            self.tag = Some(tag);
        }
        self
    }

    /// Adds an outer step of the path (errors travel outwards).
    pub fn within(mut self, step: String) -> Self {
        self.path.insert(0, step);
        self
    }
}

/// A DICOM tag as "(gggg,eeee) Keyword".
pub fn tag_text(tag: u32) -> String {
    #[cfg(feature = "dicom")]
    let kw = crate::dicom::dict::keyword(tag);
    #[cfg(not(feature = "dicom"))]
    let kw = "";
    if kw.is_empty() {
        format!("({:04X},{:04X})", tag >> 16, tag & 0xFFFF)
    } else {
        format!("({:04X},{:04X}) {kw}", tag >> 16, tag & 0xFFFF)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.kind == ErrorKind::NotInItsSet {
            // the text micro-reader's Python plane sets look for (`_fileset.NOT_IN_ITS_SET`)
            write!(f, "malformed: [not in its set] {}", self.message)?;
        } else {
            write!(f, "{}: {}", self.kind.word(), self.message)?;
        }
        let mut parts = Vec::new();
        if let Some(t) = self.tag {
            parts.push(format!("element {}", tag_text(t)));
        }
        if !self.path.is_empty() {
            parts.push(format!("in {}", self.path.join(" > ")));
        }
        if let Some(o) = self.offset {
            parts.push(format!("at byte {o}"));
        }
        if !parts.is_empty() {
            write!(f, " ({})", parts.join(", "))?;
        }
        Ok(())
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::new(ErrorKind::Truncated, "the file ends early")
        } else {
            Error::new(ErrorKind::Io, e.to_string())
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;
