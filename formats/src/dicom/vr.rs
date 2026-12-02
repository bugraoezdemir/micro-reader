//! Value representations (PS3.5, 6.2).

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Vr(pub [u8; 2]);

const KNOWN: [&[u8; 2]; 34] = [
    b"AE", b"AS", b"AT", b"CS", b"DA", b"DS", b"DT", b"FD", b"FL", b"IS", b"LO", b"LT", b"OB",
    b"OD", b"OF", b"OL", b"OV", b"OW", b"PN", b"SH", b"SL", b"SQ", b"SS", b"ST", b"SV", b"TM",
    b"UC", b"UI", b"UL", b"UN", b"UR", b"US", b"UT", b"UV",
];

impl Vr {
    pub const AT: Vr = Vr(*b"AT");
    pub const DS: Vr = Vr(*b"DS");
    pub const IS: Vr = Vr(*b"IS");
    pub const LO: Vr = Vr(*b"LO");
    pub const OB: Vr = Vr(*b"OB");
    pub const OV: Vr = Vr(*b"OV");
    pub const OW: Vr = Vr(*b"OW");
    pub const SQ: Vr = Vr(*b"SQ");
    pub const UI: Vr = Vr(*b"UI");
    pub const UL: Vr = Vr(*b"UL");
    pub const UN: Vr = Vr(*b"UN");
    pub const UV: Vr = Vr(*b"UV");
    pub const US: Vr = Vr(*b"US");

    pub fn from_bytes(b: [u8; 2]) -> Option<Vr> {
        KNOWN.iter().any(|k| **k == b).then_some(Vr(b))
    }

    pub fn parse(s: &str) -> Option<Vr> {
        let b = s.as_bytes();
        if b.len() != 2 {
            return None;
        }
        Vr::from_bytes([b[0], b[1]])
    }

    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.0).unwrap_or("??")
    }

    /// Explicit VR elements of these VRs have 2 reserved bytes and a 4-byte length.
    pub fn long_length(&self) -> bool {
        matches!(&self.0, b"OB" | b"OD" | b"OF" | b"OL" | b"OV" | b"OW" | b"SQ" | b"SV" | b"UC"
                 | b"UN" | b"UR" | b"UT" | b"UV")
    }

    /// Character strings.
    pub fn is_text(&self) -> bool {
        matches!(&self.0, b"AE" | b"AS" | b"CS" | b"DA" | b"DS" | b"DT" | b"IS" | b"LO" | b"LT"
                 | b"PN" | b"SH" | b"ST" | b"TM" | b"UC" | b"UI" | b"UR" | b"UT")
    }

    /// Text VRs whose value is one string, never split at backslashes.
    pub fn is_single_text(&self) -> bool {
        matches!(&self.0, b"LT" | b"ST" | b"UR" | b"UT")
    }
}

impl std::fmt::Debug for Vr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}
