//! Nikon ND2 (Workplan WP20, task RP2: ND2 in Rust).
//!
//! Stage 1, the structure: `structure` (the chunk map, Nikon's CLX-lite and XML
//! metadata, the image attributes and the experiment loops), as micro-reader's
//! Python parser (backends/_nd2_structure.py, after nd2 by Talley Lambert) reads
//! them. Stage 3, the metadata: `meta` (pixel sizes, channels, positions, XY
//! points, the order of RGB samples), as backends/_nd2_metadata.py computes it. The
//! images: `model` (one file's positions, point plates, NIS-Elements well-plate runs,
//! read plans), as backends/nd2.py and _nd2_run.py build them (Workplan MR56).

pub mod legacy;
pub mod meta;
pub mod model;
pub mod structure;
