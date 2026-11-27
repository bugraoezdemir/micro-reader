//! micro-reader-formats: micro-reader's file-format parsers, in pure Rust
//! (decision MR-12 = a: one crate, a module per format).
//!
//! Each module reads its format's structure and finds the byte ranges of the
//! pixel data without reading or decoding pixels. Decoding happens elsewhere
//! (micro-reader-codecs, micro-reader-core's engine). The crate has no Python in
//! it: micro-reader-core binds it for Python, and Rust programs such as
//! micro-glancer link it directly.
//!
//! Every format is a cargo feature, on by default, so a program can leave out
//! the formats it does not need. The formats so far:
//! - `dicom`: DICOM files, whole-slide images first (Workplan WP18).
//!
//! The other formats move here from micro-reader's Python backends under MR19.
//! What they have in common (positioned reads, errors that name the place) moves
//! out of the `dicom` module into shared modules when the second format arrives.

#[cfg(feature = "dicom")]
pub mod dicom;
