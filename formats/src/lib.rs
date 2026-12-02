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
//! - `czi`: Zeiss CZI (Workplan RP1), being ported.
//! - `tiff`: TIFF, BigTIFF, NDPI and the variants (Workplan MR25), being ported.
//! - `nd2`: Nikon ND2 (Workplan RP2), being ported.
//! - `lif`: Leica LIF, LOF, XLIF, XLEF (Workplan RP3), being ported.
//! - `hdf5`: HDF5 (Workplan MR5), being written.
//! - `oir`: Olympus / Evident OIR (Workplan RP4), being ported.
//! - `vsi`: cellSens VSI and its ETS tile files (Workplan RP4), being ported.
//! - `mrc`, `dv`: MRC and DeltaVision, with the raw section reader they share (Workplan RP6), being ported.
//! - `klb`, `ndpis`, `ics`, `raster`: KLB, Hamamatsu NDPIS sets, ICS / IDS and JPEG / PNG / BMP headers (Workplan RP6), being ported.
//! - `metamorph`, `micromanager`: MetaMorph .nd sets and Micro-Manager image-per-file acquisitions (Workplan RP6), being ported.
//! - `bdv`: BigDataViewer / BigStitcher XML (Workplan RP6), being ported.
//! - `mrxs`, `cellh5`, `vms`, `trestle`, `ptu`, `nrrd`, `gatan`, `nifti`, `ecat`, `amira`, `obf`, `sdt`, `dcimg`, `incell3000`, `sif`, `spe`, `xrm`, `fits`, `slidebook7`, `spider`, `omexml`, `zvi`, `biorad`, `lei`: formats new to micro-reader, in Rust only.
//!
//! The other formats move here from micro-reader's Python backends (Workplan WP20).
//! What they share is at the crate's root: the image model (`model`), the error
//! type (`error`), the reader (`source`), units (`units`) and metadata values (`value`).

pub mod error;
pub mod model;
pub mod parts;
pub mod source;
pub mod text;
pub mod jpeg_restarts;
pub mod units;
pub mod swap;
pub mod prefix;
pub mod value;

#[cfg(any(feature = "nrrd", feature = "nifti"))]
pub mod gzip;
#[cfg(feature = "ics")]
pub mod inflate;
/// Every backend's sniff, name tests and owner rules (MR19); needs the default features.
#[cfg(all(feature = "plates", feature = "oif", feature = "mrc", feature = "dv", feature = "raster", feature = "metamorph",
          feature = "micromanager", feature = "ics", feature = "ndpis"))]
pub mod rules;

#[cfg(feature = "oif")]
pub mod cfb;

#[cfg(feature = "dicom")]
pub mod dicom;

#[cfg(feature = "czi")]
pub mod czi;

#[cfg(feature = "tiff")]
pub mod tiff;

#[cfg(feature = "nd2")]
pub mod nd2;

#[cfg(feature = "lif")]
pub mod lif;

#[cfg(feature = "hdf5")]
pub mod hdf5;

#[cfg(feature = "oir")]
pub mod oir;

#[cfg(feature = "oif")]
pub mod oif;

#[cfg(feature = "plates")]
pub mod plates;

#[cfg(feature = "companion")]
pub mod companion;
#[cfg(feature = "companion")]
pub mod companion_files;

#[cfg(feature = "vsi")]
pub mod vsi;

#[cfg(feature = "mrc")]
pub mod mrc;

#[cfg(feature = "dv")]
pub mod dv;

#[cfg(feature = "klb")]
pub mod klb;

#[cfg(feature = "ndpis")]
pub mod ndpis;

#[cfg(feature = "ics")]
pub mod ics;

#[cfg(feature = "raster")]
pub mod raster;

#[cfg(feature = "metamorph")]
pub mod metamorph;

#[cfg(feature = "micromanager")]
pub mod micromanager;

#[cfg(feature = "bdv")]
pub mod bdv;

#[cfg(feature = "mrxs")]
pub mod mrxs;

#[cfg(feature = "cellh5")]
pub mod cellh5;

#[cfg(feature = "vms")]
pub mod vms;

#[cfg(feature = "trestle")]
pub mod trestle;

#[cfg(feature = "ptu")]
pub mod ptu;

#[cfg(feature = "nrrd")]
pub mod nrrd;

#[cfg(feature = "gatan")]
pub mod gatan;

#[cfg(feature = "nifti")]
pub mod nifti;
#[cfg(feature = "ecat")]
pub mod ecat;
#[cfg(feature = "amira")]
pub mod amira;
#[cfg(feature = "obf")]
pub mod obf;
#[cfg(feature = "sdt")]
pub mod sdt;
#[cfg(feature = "dcimg")]
pub mod dcimg;
#[cfg(feature = "incell3000")]
pub mod incell3000;
#[cfg(feature = "sif")]
pub mod sif;
#[cfg(feature = "spe")]
pub mod spe;
#[cfg(feature = "xrm")]
pub mod xrm;
#[cfg(feature = "fits")]
pub mod fits;
#[cfg(feature = "slidebook7")]
pub mod slidebook7;
#[cfg(feature = "spider")]
pub mod spider;
#[cfg(feature = "omexml")]
pub mod omexml;
#[cfg(feature = "zvi")]
pub mod zvi;
#[cfg(feature = "biorad")]
pub mod biorad;
#[cfg(feature = "lei")]
pub mod lei;
