//! Element values as numbers and strings (PS3.5, 6.2), on request.
//!
//! Text is decoded as UTF-8 where it is valid and as ISO 8859-1 (Latin-1)
//! otherwise. That covers the default repertoire, ISO_IR 100 and ISO_IR 192.
//! Values are split at backslashes, except LT, ST, UR and UT. They lose
//! trailing spaces, and UIs also lose their padding NUL. DS and IS become
//! numbers where they parse, and stay text where they do not.

use crate::dicom::vr::Vr;

#[derive(Debug, Clone, PartialEq)]
pub enum Converted {
    Text(Vec<String>),
    Int(Vec<i64>),
    UInt(Vec<u64>),
    Float(Vec<f64>),
    /// AT: tags.
    Tags(Vec<u32>),
    Bytes(Vec<u8>),
}

pub fn decode_text(b: &[u8]) -> String {
    match std::str::from_utf8(b) {
        Ok(s) => s.to_string(),
        Err(_) => b.iter().map(|&c| c as char).collect(),
    }
}

fn texts(vr: Vr, b: &[u8]) -> Vec<String> {
    let s = decode_text(b);
    let trim = |t: &str| -> String {
        let t = if vr == Vr::UI { t.trim_end_matches(['\0', ' ']) } else { t.trim_end_matches([' ', '\0']) };
        // numbers, codes, dates and UIDs lose leading spaces too
        if matches!(&vr.0, b"CS" | b"DS" | b"IS" | b"UI" | b"DA" | b"DT" | b"TM" | b"AS" | b"AE") {
            t.trim_start().to_string()
        } else {
            t.to_string()
        }
    };
    if s.is_empty() {
        return Vec::new();
    }
    if vr.is_single_text() {
        return vec![trim(&s)];
    }
    s.split('\\').map(trim).collect()
}

fn chunks<const N: usize>(b: &[u8]) -> impl Iterator<Item = [u8; N]> + '_ {
    b.as_chunks::<N>().0.iter().copied()
}

pub fn convert(vr: Vr, b: &[u8], little: bool) -> Converted {
    macro_rules! num {
        ($t:ty, $n:literal, $wrap:ident, $as:ty) => {
            Converted::$wrap(chunks::<$n>(b)
                .map(|a| (if little { <$t>::from_le_bytes(a) } else { <$t>::from_be_bytes(a) }) as $as)
                .collect())
        };
    }
    match &vr.0 {
        b"US" => num!(u16, 2, UInt, u64),
        b"UL" => num!(u32, 4, UInt, u64),
        b"UV" => num!(u64, 8, UInt, u64),
        b"SS" => num!(i16, 2, Int, i64),
        b"SL" => num!(i32, 4, Int, i64),
        b"SV" => num!(i64, 8, Int, i64),
        b"FL" => num!(f32, 4, Float, f64),
        b"FD" => num!(f64, 8, Float, f64),
        b"AT" => {
            let v: Vec<u16> = chunks::<2>(b)
                .map(|a| if little { u16::from_le_bytes(a) } else { u16::from_be_bytes(a) })
                .collect();
            Converted::Tags(v.as_chunks::<2>().0.iter().map(|p| ((p[0] as u32) << 16) | p[1] as u32).collect())
        }
        b"DS" => {
            let t = texts(vr, b);
            let f: Option<Vec<f64>> = t.iter().map(|s| s.trim().parse::<f64>().ok()).collect();
            match f {
                Some(f) if !t.is_empty() => Converted::Float(f),
                _ => Converted::Text(t),
            }
        }
        b"IS" => {
            let t = texts(vr, b);
            let i: Option<Vec<i64>> = t
                .iter()
                .map(|s| {
                    let s = s.trim();
                    s.parse::<i64>().ok().or_else(|| {
                        // "1.0" and "+1" occur in the wild
                        s.parse::<f64>().ok().filter(|f| f.fract() == 0.0).map(|f| f as i64)
                    })
                })
                .collect();
            match i {
                Some(i) if !t.is_empty() => Converted::Int(i),
                _ => Converted::Text(t),
            }
        }
        _ if vr.is_text() => Converted::Text(texts(vr, b)),
        _ => Converted::Bytes(b.to_vec()),
    }
}

impl Converted {
    pub fn first_int(&self) -> Option<i64> {
        match self {
            Converted::Int(v) => v.first().copied(),
            Converted::UInt(v) => v.first().map(|&x| x as i64),
            Converted::Float(v) => v.first().map(|&x| x as i64),
            Converted::Text(v) => v.first().and_then(|s| s.trim().parse().ok()),
            _ => None,
        }
    }

    pub fn first_text(&self) -> Option<String> {
        match self {
            Converted::Text(v) => v.first().cloned(),
            _ => None,
        }
    }

    pub fn u64s(&self) -> Option<Vec<u64>> {
        match self {
            Converted::UInt(v) => Some(v.clone()),
            _ => None,
        }
    }
}
