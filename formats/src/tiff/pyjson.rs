//! JSON as Python's `json.loads` reads it (for metadata that must match tifffile's
//! dicts value for value): integers stay integers, NaN, Infinity and -Infinity are
//! numbers, a repeated key keeps its first place with the last value, and raw
//! control characters in strings are refused (strict mode).

use super::meta::{set, MV};

struct P<'a> {
    s: &'a [u8],
    i: usize,
}

impl P<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn eat(&mut self, lit: &[u8]) -> bool {
        if self.s[self.i..].starts_with(lit) {
            self.i += lit.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Result<MV, ()> {
        if depth > 512 {
            return Err(());
        }
        self.ws();
        let c = *self.s.get(self.i).ok_or(())?;
        match c {
            b'{' => {
                self.i += 1;
                let mut d: Vec<(String, MV)> = Vec::new();
                // a repeated key is looked up by hash once the dict is large (Micro-Manager
                // comments and display settings: hundreds of keys)
                let mut index: Option<std::collections::HashMap<String, usize>> = None;
                self.ws();
                if self.eat(b"}") {
                    return Ok(MV::Dict(d));
                }
                loop {
                    self.ws();
                    if self.s.get(self.i) != Some(&b'"') {
                        return Err(());
                    }
                    let k = self.string()?;
                    self.ws();
                    if !self.eat(b":") {
                        return Err(());
                    }
                    let v = self.value(depth + 1)?;
                    if index.is_none() && d.len() < 16 {
                        set(&mut d, &k, v);
                    } else {
                        let ix = index.get_or_insert_with(|| {
                            d.iter().enumerate().map(|(i, (k, _))| (k.clone(), i)).collect()
                        });
                        match ix.get(&k) {
                            Some(&i) => d[i].1 = v,
                            None => {
                                ix.insert(k.clone(), d.len());
                                d.push((k, v));
                            }
                        }
                    }
                    self.ws();
                    if self.eat(b",") {
                        continue;
                    }
                    if self.eat(b"}") {
                        return Ok(MV::Dict(d));
                    }
                    return Err(());
                }
            }
            b'[' => {
                self.i += 1;
                let mut l = Vec::new();
                self.ws();
                if self.eat(b"]") {
                    return Ok(MV::List(l));
                }
                loop {
                    l.push(self.value(depth + 1)?);
                    self.ws();
                    if self.eat(b",") {
                        continue;
                    }
                    if self.eat(b"]") {
                        return Ok(MV::List(l));
                    }
                    return Err(());
                }
            }
            b'"' => Ok(MV::Str(self.string()?)),
            b't' if self.eat(b"true") => Ok(MV::Bool(true)),
            b'f' if self.eat(b"false") => Ok(MV::Bool(false)),
            b'n' if self.eat(b"null") => Ok(MV::None),
            b'N' if self.eat(b"NaN") => Ok(MV::Float(f64::NAN)),
            b'I' if self.eat(b"Infinity") => Ok(MV::Float(f64::INFINITY)),
            b'-' if self.eat(b"-Infinity") => Ok(MV::Float(f64::NEG_INFINITY)),
            _ => self.number(),
        }
    }

    fn number(&mut self) -> Result<MV, ()> {
        let start = self.i;
        let s = self.s;
        let mut j = self.i;
        if s.get(j) == Some(&b'-') {
            j += 1;
        }
        let d0 = j;
        if s.get(j) == Some(&b'0') {
            j += 1;
        } else {
            while j < s.len() && s[j].is_ascii_digit() {
                j += 1;
            }
        }
        if j == d0 {
            return Err(());
        }
        let mut float = false;
        if s.get(j) == Some(&b'.') && s.get(j + 1).is_some_and(|c| c.is_ascii_digit()) {
            float = true;
            j += 1;
            while j < s.len() && s[j].is_ascii_digit() {
                j += 1;
            }
        }
        if matches!(s.get(j), Some(b'e' | b'E')) {
            let mut k = j + 1;
            if matches!(s.get(k), Some(b'+' | b'-')) {
                k += 1;
            }
            if s.get(k).is_some_and(|c| c.is_ascii_digit()) {
                float = true;
                j = k;
                while j < s.len() && s[j].is_ascii_digit() {
                    j += 1;
                }
            }
        }
        self.i = j;
        let t = std::str::from_utf8(&s[start..j]).map_err(|_| ())?;
        if float {
            t.parse::<f64>().map(MV::Float).map_err(|_| ())
        } else {
            match t.parse::<i64>() {
                Ok(v) => Ok(MV::Int(v)),
                // Python keeps big integers exact; the nearest float is the best here
                Err(_) => t.parse::<f64>().map(MV::Float).map_err(|_| ()),
            }
        }
    }

    fn string(&mut self) -> Result<String, ()> {
        self.i += 1;
        let mut units: Vec<u16> = Vec::new();
        loop {
            let c = *self.s.get(self.i).ok_or(())?;
            match c {
                b'"' => {
                    self.i += 1;
                    return Ok(String::from_utf16_lossy(&units));
                }
                b'\\' => {
                    let e = *self.s.get(self.i + 1).ok_or(())?;
                    self.i += 2;
                    let ch = match e {
                        b'"' => '"', b'\\' => '\\', b'/' => '/', b'b' => '\u{8}', b'f' => '\u{c}',
                        b'n' => '\n', b'r' => '\r', b't' => '\t',
                        b'u' => {
                            let h = self.s.get(self.i..self.i + 4).ok_or(())?;
                            let h = std::str::from_utf8(h).map_err(|_| ())?;
                            let u = u16::from_str_radix(h, 16).map_err(|_| ())?;
                            self.i += 4;
                            units.push(u);
                            continue;
                        }
                        _ => return Err(()),
                    };
                    let mut b = [0u16; 2];
                    units.extend_from_slice(ch.encode_utf16(&mut b));
                }
                0..=0x1f => return Err(()),
                _ => {
                    // one UTF-8 character
                    let rest = &self.s[self.i..];
                    let n = match c {
                        0x00..=0x7f => 1,
                        0xc0..=0xdf => 2,
                        0xe0..=0xef => 3,
                        _ => 4,
                    };
                    let ch = std::str::from_utf8(rest.get(..n).ok_or(())?).map_err(|_| ())?
                        .chars().next().ok_or(())?;
                    let mut b = [0u16; 2];
                    units.extend_from_slice(ch.encode_utf16(&mut b));
                    self.i += n;
                }
            }
        }
    }
}

/// Python's `json.loads` of `text`; Err: Python raises (the reason is not kept).
#[allow(clippy::result_unit_err)]
pub fn loads(text: &str) -> Result<MV, ()> {
    let mut p = P { s: text.as_bytes(), i: 0 };
    let v = p.value(0)?;
    p.ws();
    if p.i != p.s.len() {
        return Err(());
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_rules() {
        assert_eq!(loads(" 3 ").unwrap(), MV::Int(3));
        assert_eq!(loads("3.0").unwrap(), MV::Float(3.0));
        assert!(matches!(loads("NaN").unwrap(), MV::Float(f) if f.is_nan()));
        assert_eq!(loads("[1, -Infinity]").unwrap(), MV::List(vec![MV::Int(1), MV::Float(f64::NEG_INFINITY)]));
        assert_eq!(loads(r#"{"a": 1, "b": 2, "a": 3}"#).unwrap(),
                   MV::Dict(vec![("a".into(), MV::Int(3)), ("b".into(), MV::Int(2))]));
        assert_eq!(loads(r#""😀""#).unwrap(), MV::Str("\u{1F600}".into()));
        assert!(loads("\"a\tb\"").is_err());
        assert!(loads("01").is_err());
    }
}
