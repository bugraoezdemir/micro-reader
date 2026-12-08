//! Units and physical values as micro-reader's metadata gives them (Python's
//! `_metadata.py`: `unit_name`, `quantity`, `Quantity.to`, `color_hex`), shared by
//! the format modules so every format names and converts units the same way.
//! Values are computed in the same order as the Python code, so they are equal to
//! the last bit.

use crate::model::Quantity;

/// OME-Zarr's length units with their size in metres.
pub const SPACE_UNITS: &[(&str, f64)] = &[
    ("angstrom", 1e-10), ("attometer", 1e-18), ("centimeter", 1e-2), ("decimeter", 1e-1),
    ("exameter", 1e18), ("femtometer", 1e-15), ("foot", 0.3048), ("gigameter", 1e9),
    ("hectometer", 1e2), ("inch", 0.0254), ("kilometer", 1e3), ("megameter", 1e6), ("meter", 1.0),
    ("micrometer", 1e-6), ("mile", 1609.344), ("millimeter", 1e-3), ("nanometer", 1e-9),
    ("parsec", 3.0857e16), ("petameter", 1e15), ("picometer", 1e-12), ("terameter", 1e12),
    ("yard", 0.9144), ("yoctometer", 1e-24), ("yottameter", 1e24), ("zeptometer", 1e-21),
    ("zettameter", 1e21),
];

/// OME-Zarr's time units with their size in seconds.
pub const TIME_UNITS: &[(&str, f64)] = &[
    ("attosecond", 1e-18), ("centisecond", 1e-2), ("day", 86400.0), ("decisecond", 1e-1),
    ("exasecond", 1e18), ("femtosecond", 1e-15), ("gigasecond", 1e9), ("hectosecond", 1e2),
    ("hour", 3600.0), ("kilosecond", 1e3), ("megasecond", 1e6), ("microsecond", 1e-6),
    ("millisecond", 1e-3), ("minute", 60.0), ("nanosecond", 1e-9), ("petasecond", 1e15),
    ("picosecond", 1e-12), ("second", 1.0), ("terasecond", 1e12), ("yoctosecond", 1e-24),
    ("yottasecond", 1e24), ("zeptosecond", 1e-21), ("zettasecond", 1e21),
];

/// How files spell units -> OME-Zarr's name (case matters for some: "Ms" is not "ms").
const ALIASES: &[(&str, &str)] = &[
    ("m", "meter"), ("metre", "meter"), ("meters", "meter"), ("metres", "meter"),
    ("cm", "centimeter"), ("mm", "millimeter"), ("um", "micrometer"), ("\u{b5}m", "micrometer"),
    ("\u{3bc}m", "micrometer"), ("micron", "micrometer"), ("microns", "micrometer"),
    ("micrometre", "micrometer"), ("micrometers", "micrometer"),
    ("\u{fffd}m", "micrometer"), ("\u{c2}\u{b5}m", "micrometer"),
    ("nm", "nanometer"),
    ("nanometre", "nanometer"), ("pm", "picometer"), ("a", "angstrom"), ("\u{e5}", "angstrom"),
    ("\u{c5}", "angstrom"), ("ang", "angstrom"), ("angstroms", "angstrom"), ("in", "inch"),
    ("inches", "inch"), ("ft", "foot"),
    ("s", "second"), ("sec", "second"), ("secs", "second"), ("seconds", "second"),
    ("ms", "millisecond"), ("msec", "millisecond"), ("milliseconds", "millisecond"),
    ("us", "microsecond"), ("\u{b5}s", "microsecond"), ("\u{3bc}s", "microsecond"),
    ("microseconds", "microsecond"), ("ns", "nanosecond"), ("ps", "picosecond"),
    ("fs", "femtosecond"), ("min", "minute"), ("mins", "minute"), ("minutes", "minute"),
    ("h", "hour"), ("hr", "hour"), ("hrs", "hour"), ("hours", "hour"), ("d", "day"), ("days", "day"),
];

/// Lengths in units larger than this many metres are given in micrometres.
pub const LARGEST_KEPT_LENGTH: f64 = 1e-3;

/// The size of a unit in metres (lengths) or seconds (times); `None` for other names.
pub fn factor_of(name: &str) -> Option<f64> {
    factor(name)
}

fn factor(name: &str) -> Option<f64> {
    SPACE_UNITS.iter().chain(TIME_UNITS).find(|(n, _)| *n == name).map(|(_, f)| *f)
}

fn known(name: &str) -> Option<&'static str> {
    SPACE_UNITS.iter().chain(TIME_UNITS).find(|(n, _)| *n == name).map(|(n, _)| *n)
}

pub fn is_space(name: &str) -> bool {
    SPACE_UNITS.iter().any(|(n, _)| *n == name)
}

/// OME-Zarr's name for a unit as a file spells it (`unit_name`).
pub fn unit_name(unit: Option<&str>) -> Option<&'static str> {
    let text = unit?.trim();
    if let Some(n) = known(text) {
        return Some(n);
    }
    if let Some((_, n)) = ALIASES.iter().find(|(a, _)| *a == text) {
        return Some(n);
    }
    let lowered = text.to_lowercase();
    if let Some(n) = known(&lowered) {
        return Some(n);
    }
    ALIASES.iter().find(|(a, _)| *a == lowered).map(|(_, n)| *n)
}

/// `Quantity.to`: the same value in another unit of the same kind.
pub fn to(q: Quantity, unit: &'static str) -> Option<Quantity> {
    if unit == q.unit {
        return Some(q);
    }
    let (own, target) = (factor(q.unit)?, factor(unit)?);
    if is_space(q.unit) != is_space(unit) {
        return None;
    }
    Some(Quantity { value: q.value * own / target, unit })
}

/// Python's float(): a number as a file writes it, spaces around allowed.
pub fn parse_number(text: &str) -> Option<f64> {
    let t = text.trim();
    if t.is_empty() {
        return None;
    }
    t.parse::<f64>().ok().or_else(|| match t.to_ascii_lowercase().as_str() {
        "inf" | "+inf" | "infinity" => Some(f64::INFINITY),
        "-inf" | "-infinity" => Some(f64::NEG_INFINITY),
        "nan" | "+nan" | "-nan" => Some(f64::NAN),
        _ => None,
    })
}

/// `quantity(value, unit, positive=, default_unit=)`: a Quantity from a file's value
/// and unit spelling; None when the value is missing, not finite, not positive (for
/// sizes) or the unit unknown. Lengths in units larger than a millimetre become
/// micrometres; other units stay the file's.
pub fn quantity(value: Option<&str>, unit: Option<&str>, positive: bool, default_unit: Option<&str>)
    -> Option<Quantity> {
    let number = parse_number(value?)?;
    quantity_of(number, unit, positive, default_unit)
}

/// `quantity` for a number already parsed.
pub fn quantity_of(number: f64, unit: Option<&str>, positive: bool, default_unit: Option<&str>)
    -> Option<Quantity> {
    if !number.is_finite() || (positive && number <= 0.0) {
        return None;
    }
    let spelled = match unit {
        Some(u) if !u.is_empty() => Some(u),
        _ => default_unit,
    };
    let name = unit_name(spelled)?;
    if SPACE_UNITS.iter().any(|(n, f)| *n == name && *f > LARGEST_KEPT_LENGTH) {
        return to(Quantity { value: number, unit: name }, "micrometer");
    }
    Some(Quantity { value: number, unit: name })
}

/// `color_hex` for text: "#RRGGBB" from "#RRGGBB", "#AARRGGBB", "RRGGBB" or "AARRGGBB".
pub fn color_hex(text: Option<&str>) -> Option<String> {
    let t = text?.trim().trim_start_matches('#');
    let hex = |s: &str| s.chars().all(|c| c.is_ascii_hexdigit());
    if t.len() == 8 && hex(t) {
        return Some(format!("#{}", t[2..].to_uppercase()));
    }
    if t.len() == 6 && hex(t) {
        return Some(format!("#{}", t.to_uppercase()));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metres_become_micrometres_as_python_computes_them() {
        let q = quantity(Some("6.5E-07"), Some("meter"), true, None).unwrap();
        assert_eq!(q.unit, "micrometer");
        assert_eq!(q.value, 6.5e-07 * 1.0 / 1e-6);
        assert_eq!(unit_name(Some("\u{b5}m")), Some("micrometer"));
        // as Python: the lower-case fallback maps "Ms" to milliseconds too
        assert_eq!(unit_name(Some("Ms")), Some("millisecond"));
        assert!(quantity(Some("0"), Some("m"), true, None).is_none());
        assert!(quantity(Some("-3"), Some("um"), false, None).is_some());
    }

    #[test]
    fn colours() {
        assert_eq!(color_hex(Some("#FF00FF00")).as_deref(), Some("#00FF00"));
        assert_eq!(color_hex(Some("ff0000")).as_deref(), Some("#FF0000"));
        assert_eq!(color_hex(Some("red")), None);
    }
}
