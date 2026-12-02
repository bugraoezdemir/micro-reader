//! Zeiss CZI (Workplan WP20, task RP1: the second format in Rust, after DICOM).
//!
//! Stage 1, the file's structure: `structure`. The image model and the read plans
//! (stage 2) and the metadata (stage 3) follow; until the port matches micro-reader's
//! Python parser on every CZI of the real-data matrix, that parser reads CZI.

pub mod image;
pub mod meta;
pub mod structure;
