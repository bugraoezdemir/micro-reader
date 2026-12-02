//! Leica LIF, LOF, LIFEXT, XLIF, XLEF and XLCF (Workplan WP20, task RP3: Leica in
//! Rust).
//!
//! Stage 1, the structure: `structure` (the binary containers' XML and memory
//! blocks, the XML files' references, every image element with its memory block
//! and the layout of its samples), as micro-reader's Python reader
//! (backends/lif.py) finds them. Stage 3: `meta`, what the metadata reads of each
//! image element (backends/_lif_metadata.py `facts`), so Python parses no XML. The
//! images, their metadata and read plans: `model` (Workplan MR56).

pub mod meta;
pub mod model;
pub mod owners;
pub mod structure;
