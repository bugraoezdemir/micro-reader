//! Identifying attributes (decision DCM-8): those the basic de-identification
//! profile lists (PS3.15, table E.1-1, generated into `tables/deid.rs`), less the
//! ones its Retain UIDs Option keeps. They are parsed (the reader may need them to
//! group files) but never reach metadata.

use crate::dicom::tables::deid::{MASKED, PRIVATE_LISTED, TAGS};

pub use crate::dicom::tables::deid::EDITION;

/// The basic-profile action for `tag` ("X", "D", "Z", ...), or None when the
/// element may be read into metadata.
pub fn action(tag: u32) -> Option<&'static str> {
    if crate::dicom::dict::is_private(tag) && PRIVATE_LISTED {
        return Some("X");
    }
    if let Ok(i) = TAGS.binary_search_by_key(&tag, |t| t.0) {
        return Some(TAGS[i].1);
    }
    MASKED.iter().find(|m| tag & m.1 == m.0).map(|m| m.2)
}

pub fn is_identifying(tag: u32) -> bool {
    action(tag).is_some()
}
