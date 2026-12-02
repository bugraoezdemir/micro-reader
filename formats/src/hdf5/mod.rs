//! HDF5 (Workplan WP20, task MR5: the HDF5 family in Rust; Imaris, BigDataViewer,
//! ilastik, Luxendo, Fiji HDF5 and Huygens read on it, h5py test-only).
//!
//! Stage 3a, the structure: `structure` walks a file's groups and finds every
//! dataset with its shape, data type, layout, filter pipeline and chunks (byte
//! ranges for the engine), reading the parts of the format the local samples use
//! (the MR5 survey of 2026-11-28): superblocks 0 and 2, object headers 1 and 2,
//! symbol-table and link-message groups, layout version 3 with the version 1 B-tree
//! chunk index. Dense (fractal-heap) groups and attributes come next; until then a
//! file that needs them is refused by name, and micro-reader reads it with h5py.

pub mod objects;
pub mod structure;
pub mod bigdataviewer;
pub mod imaris;
pub mod luxendo;
pub mod models;
pub mod plan;
pub mod rules;
pub mod tree;
