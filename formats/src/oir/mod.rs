//! Olympus / Evident OIR (Workplan WP20, task RP4: Olympus in Rust).
//!
//! Stage 1, the structure: `structure` (the header, the block index, each plane's
//! pixel blocks named by their UID, the frame-properties and lsmimage XML, the
//! channels' lookup-table colours, and the continuation files), as micro-reader's
//! Python reader (backends/oir.py `_scan` and `_continuations`) finds them.
//!
//! Stage 2, the model (`model`): the planes, the frame, the channels and the facts the
//! metadata is made from, and read plans for the engine.

pub mod model;
pub mod omp2info;
pub mod structure;
