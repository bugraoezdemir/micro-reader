//! The data dictionary (PS3.6, generated into `tables/dictionary.rs`): keywords, and
//! the VR of each element for implicit VR data sets.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::dicom::tables::dictionary::{EXACT, MASKED};
use crate::dicom::vr::Vr;

#[derive(Debug, Clone, Copy)]
pub struct Entry {
    pub tag: u32,
    /// One VR, or several joined by '|' ("US|SS", "OB|OW").
    pub vr: &'static str,
    pub keyword: &'static str,
    pub vm: &'static str,
    pub retired: bool,
}

pub fn lookup(tag: u32) -> Option<Entry> {
    if let Ok(i) = EXACT.binary_search_by_key(&tag, |e| e.0) {
        let (t, vr, keyword, vm, retired) = EXACT[i];
        return Some(Entry { tag: t, vr, keyword, vm, retired });
    }
    // repeating groups (curves, overlays) apply to even groups only
    if (tag >> 16) & 1 == 0 {
        for &(value, mask, vr, keyword, vm, retired) in MASKED {
            if tag & mask == value {
                return Some(Entry { tag, vr, keyword, vm, retired });
            }
        }
    }
    None
}

/// The element's keyword, or "" for private and unknown elements.
pub fn keyword(tag: u32) -> &'static str {
    lookup(tag).map(|e| e.keyword).unwrap_or("")
}

/// The tag of a keyword (exact entries only).
pub fn tag_of(keyword: &str) -> Option<u32> {
    static INDEX: OnceLock<HashMap<&'static str, u32>> = OnceLock::new();
    INDEX
        .get_or_init(|| EXACT.iter().map(|e| (e.2, e.0)).collect())
        .get(keyword)
        .copied()
}

pub fn is_private(tag: u32) -> bool {
    (tag >> 16) & 1 == 1
}

/// The VR an implicit VR data set gives an element: the dictionary's (its first
/// choice where it lists several: "US|SS" reads as US, "OB|OW" as OW), UL for group
/// lengths, LO for private creators, UN otherwise.
pub fn implicit_vr(tag: u32) -> Vr {
    let elem = tag & 0xFFFF;
    if elem == 0 {
        return Vr::UL;
    }
    if is_private(tag) {
        return if (0x0010..=0x00FF).contains(&elem) { Vr::LO } else { Vr::UN };
    }
    match lookup(tag) {
        Some(e) => {
            if e.vr == "OB|OW" {
                return Vr::OW;
            }
            e.vr.split('|').next().and_then(Vr::parse).unwrap_or(Vr::UN)
        }
        None => Vr::UN,
    }
}
