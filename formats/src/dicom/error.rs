//! The parser's one error type: what went wrong and where, as the byte offset, the
//! element and the path through nested sequences.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// The file could not be opened or read.
    Io,
    /// The bytes are not a DICOM file.
    NotDicom,
    /// The file ends inside an element, an item or the pixel data.
    Truncated,
    /// The structure contradicts the standard (a length past its container, an item
    /// where an element must be, an offset table pointing inside a fragment ...).
    Malformed,
    /// Valid DICOM that this parser does not handle yet, named.
    Unsupported,
}

impl ErrorKind {
    pub fn word(self) -> &'static str {
        match self {
            ErrorKind::Io => "I/O error",
            ErrorKind::NotDicom => "not a DICOM file",
            ErrorKind::Truncated => "truncated",
            ErrorKind::Malformed => "malformed",
            ErrorKind::Unsupported => "unsupported",
        }
    }
}

#[derive(Debug, Clone)]
pub struct DicomError {
    pub kind: ErrorKind,
    pub message: String,
    /// Byte offset in the file (in the inflated data for deflated files).
    pub offset: Option<u64>,
    /// The element being read.
    pub tag: Option<u32>,
    /// Outermost first, such as `PerFrameFunctionalGroupsSequence[3]`.
    pub path: Vec<String>,
}

impl DicomError {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self { kind, message: message.into(), offset: None, tag: None, path: Vec::new() }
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

pub fn tag_text(tag: u32) -> String {
    let kw = crate::dicom::dict::keyword(tag);
    if kw.is_empty() {
        format!("({:04X},{:04X})", tag >> 16, tag & 0xFFFF)
    } else {
        format!("({:04X},{:04X}) {kw}", tag >> 16, tag & 0xFFFF)
    }
}

impl fmt::Display for DicomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.word(), self.message)?;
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

impl std::error::Error for DicomError {}

impl From<std::io::Error> for DicomError {
    fn from(e: std::io::Error) -> Self {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            DicomError::new(ErrorKind::Truncated, "the file ends early")
        } else {
            DicomError::new(ErrorKind::Io, e.to_string())
        }
    }
}

pub type Result<T> = std::result::Result<T, DicomError>;
