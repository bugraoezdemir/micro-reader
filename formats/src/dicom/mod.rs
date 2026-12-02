//! DICOM (Workplan WP18, task DCM3; decision DCM-2 = a, our own parser in Rust).
//!
//! It reads a file's structure:
//! - the preamble and file meta;
//! - the four element encodings;
//! - sequences of any depth;
//! - encapsulated pixel data, by fragment.
//!
//! It finds every frame's byte ranges without reading pixels. Element values are
//! turned into numbers and strings only on request (`value::convert`).
//!
//! Decoding is not done here: frames go to micro-reader-codecs or to
//! micro-reader-core's engine. The identifying attributes of decision DCM-8 are
//! parsed, but `deid::is_identifying` marks them, so the Python layer never puts
//! them into metadata.
//!
//! The data dictionary, the UID registry and the de-identification table are
//! generated from the standard (`scripts/gen_dicom_tables.py`); the edition is
//! recorded in each file.

pub mod deid;
pub mod dict;
pub mod error;
pub mod frames;
pub mod parse;
pub mod slide;
pub mod source;
pub mod tables;
pub mod value;
pub mod vr;

pub use error::{DicomError, ErrorKind, Result};
pub use frames::FrameIndex;
pub use parse::{parse_bytes, parse_file, DicomFile, Element, Encoding, Fragment, Fragments, Item, Options,
                Value};
pub use vr::Vr;

/// A UID's name from the registry (PS3.6 table A-1), or "".
pub fn uid_name(uid: &str) -> &'static str {
    tables::uids::UIDS
        .binary_search_by(|e| e.0.cmp(uid))
        .map(|i| tables::uids::UIDS[i].1)
        .unwrap_or("")
}

#[cfg(test)]
mod tests;
