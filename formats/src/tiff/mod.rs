//! TIFF and its variants (Workplan WP20, task MR25: the TIFF family in Rust).
//!
//! Stage 1, the structure: `structure` (header, IFD chain, tags, SubIFDs). Series,
//! levels and metadata per variant follow; until the port matches micro-reader's
//! TIFF backends (on tifffile) on every TIFF of the real-data matrix, they read TIFF.

pub mod fileset;
pub mod kinds;
pub mod meta;
pub mod metadata;
pub mod model;
pub mod ome;
pub mod omexml;
pub mod owners;
pub mod page;
pub mod rare;
pub mod pyjson;
pub mod series;
pub mod slides;
pub mod structure;
pub mod tags;
pub mod vendors;
