//! Olympus / Evident cellSens VSI and its ETS tile stores (Workplan WP20, task RP4).
//!
//! `ets`: an ETS file's header and tile table, as micro-reader's Python reader
//! (backends/_ets.py, after slideio's etsfile.cpp) reads them, and read plans for the
//! engine. `tree`: the `.vsi`'s metadata tree (backends/_vsi_tree.py).

pub mod ets;
pub mod model;
pub mod tree;
