//! numpy basic indexing, reduced to what a storage backend can serve.
//!
//! Backends only ever read contiguous, unit-step spans.  Integer indices and steps are
//! applied to the result afterwards (`stepped`), so every format gets numpy's semantics.
//! `normalise` turns a key (integers, slices with positive steps and one `...`) into
//! the per-axis spans, the axes an integer removes and the steps; `None` / newaxis,
//! negative steps and fancy indexing are refused: they have no meaning at the storage
//! layer.  The messages are numpy's and Python's own.

/// One element of an index key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    /// An integer (negative counts from the end).
    Int(i64),
    /// A slice; `None` bounds and step as in Python.
    Slice { start: Option<i64>, stop: Option<i64>, step: Option<i64> },
    /// `...`: as many full slices as the key leaves out.
    Ellipsis,
    /// Anything else (`None`, a list, a float, ...): refused when its axis is reached,
    /// naming its type (`describe`).
    Unsupported,
    /// A slice whose bounds or step are not integers: refused when its axis is reached.
    BadSlice,
}

impl Key {
    /// `slice(None)`: the whole axis.
    pub const ALL: Key = Key::Slice { start: None, stop: None, step: None };
}

/// What `normalise` gives: per axis the contiguous (start, stop) to read, the axes an
/// integer index removes, and per axis the step to take from the span read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Normalised {
    pub spans: Vec<(usize, usize)>,
    pub squeeze: Vec<usize>,
    pub steps: Vec<usize>,
}

/// Why a key is refused: Python's `IndexError`, `ValueError` (a zero step) or
/// `TypeError` (a slice bound that is no integer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IndexError {
    Index(String),
    Value(String),
    Type(String),
}

impl std::fmt::Display for IndexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IndexError::Index(m) | IndexError::Value(m) | IndexError::Type(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for IndexError {}

/// Python's `slice.indices(length)`: (start, stop, step) clamped to the axis.
pub fn slice_indices(start: Option<i64>, stop: Option<i64>, step: Option<i64>, length: i64)
    -> Result<(i64, i64, i64), IndexError> {
    let step = step.unwrap_or(1);
    if step == 0 {
        return Err(IndexError::Value("slice step cannot be zero".into()));
    }
    let (lower, upper) = if step < 0 { (-1, length - 1) } else { (0, length) };
    let clamp = |v: Option<i64>, default: i64| match v {
        None => default,
        Some(v) if v < 0 => (v.saturating_add(length)).max(lower),
        Some(v) => v.min(upper),
    };
    let start = clamp(start, if step < 0 { upper } else { lower });
    let stop = clamp(stop, if step < 0 { lower } else { upper });
    Ok((start, stop, step))
}

/// numpy basic-index *key* over an array of *shape* -> spans, axes to squeeze, steps.
/// *describe(i)* gives the text of key element *i* for the messages: an integer's
/// `str(k)` (out of bounds), an unsupported element's type name.
pub fn normalise(key: &[Key], shape: &[usize], describe: impl Fn(usize) -> String)
    -> Result<Normalised, IndexError> {
    let ellipses = key.iter().filter(|k| matches!(k, Key::Ellipsis)).count();
    if ellipses > 1 {
        return Err(IndexError::Index("an index can only have a single ellipsis ('...')".into()));
    }
    // positions into the given key, None for a slice the ellipsis or the end adds
    let mut expanded: Vec<Option<usize>> = Vec::with_capacity(shape.len());
    for (i, k) in key.iter().enumerate() {
        if matches!(k, Key::Ellipsis) {
            let fill = (shape.len() as i64 - key.len() as i64 + 1).max(0) as usize;
            expanded.extend(std::iter::repeat_n(None, fill));
        } else {
            expanded.push(Some(i));
        }
    }
    if expanded.len() > shape.len() {
        return Err(IndexError::Index(format!("too many indices: array is {}-D, got {}", shape.len(),
                                             expanded.len())));
    }
    expanded.resize(shape.len(), None);

    let mut out = Normalised { spans: Vec::with_capacity(shape.len()), squeeze: Vec::new(),
                               steps: Vec::with_capacity(shape.len()) };
    for (axis, (at, &size)) in expanded.iter().zip(shape).enumerate() {
        let k = at.map_or(Key::ALL, |i| key[i]);
        let length = size as i64;
        match k {
            Key::Int(v) => {
                let index = if v < 0 { v + length } else { v };
                if !(0..length).contains(&index) {
                    return Err(IndexError::Index(format!(
                        "index {} is out of bounds for axis {axis} with size {size}", describe(at.unwrap()))));
                }
                out.spans.push((index as usize, index as usize + 1));
                out.squeeze.push(axis);
                out.steps.push(1);
            }
            Key::Slice { start, stop, step } => {
                let (start, stop, step) = slice_indices(start, stop, step, length)?;
                if step < 0 {
                    return Err(IndexError::Index("negative steps are not supported".into()));
                }
                out.spans.push((start as usize, start.max(stop) as usize));
                out.steps.push(step as usize);
            }
            Key::Unsupported => {
                return Err(IndexError::Index(format!(
                    "unsupported index type {}; use integers, slices or '...'", describe(at.unwrap()))));
            }
            Key::BadSlice => {
                return Err(IndexError::Type(
                    "slice indices must be integers or None or have an __index__ method".into()));
            }
            Key::Ellipsis => unreachable!("expanded above"),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(key: &[Key], shape: &[usize]) -> Result<Normalised, IndexError> {
        normalise(key, shape, |i| match key[i] { Key::Int(v) => v.to_string(), _ => String::new() })
    }

    fn s(start: Option<i64>, stop: Option<i64>, step: Option<i64>) -> Key { Key::Slice { start, stop, step } }

    #[test]
    fn ints_slices_and_ellipsis() {
        let r = n(&[Key::Int(-1), Key::Ellipsis, s(Some(2), None, Some(3))], &[4, 5, 10]).unwrap();
        assert_eq!(r.spans, vec![(3, 4), (0, 5), (2, 10)]);
        assert_eq!(r.squeeze, vec![0]);
        assert_eq!(r.steps, vec![1, 1, 3]);
        let r = n(&[], &[2, 3]).unwrap();
        assert_eq!(r.spans, vec![(0, 2), (0, 3)]);
        let r = n(&[s(Some(5), Some(2), None)], &[10]).unwrap();
        assert_eq!(r.spans, vec![(5, 5)]);
        let r = n(&[s(Some(-100), Some(100), None)], &[10]).unwrap();
        assert_eq!(r.spans, vec![(0, 10)]);
    }

    #[test]
    fn refusals_say_what_python_says() {
        assert_eq!(n(&[Key::Ellipsis, Key::Ellipsis], &[2]).unwrap_err().to_string(),
                   "an index can only have a single ellipsis ('...')");
        assert_eq!(n(&[Key::Int(0), Key::Int(0)], &[2]).unwrap_err().to_string(),
                   "too many indices: array is 1-D, got 2");
        assert_eq!(n(&[Key::Int(0), Key::Ellipsis, Key::Int(0)], &[2]).unwrap_err().to_string(),
                   "too many indices: array is 1-D, got 2");
        assert_eq!(n(&[Key::Int(0), Key::Int(-4)], &[2, 3]).unwrap_err().to_string(),
                   "index -4 is out of bounds for axis 1 with size 3");
        assert_eq!(n(&[s(None, None, Some(-1))], &[2]).unwrap_err(),
                   IndexError::Index("negative steps are not supported".into()));
        assert_eq!(n(&[s(None, None, Some(0))], &[2]).unwrap_err(),
                   IndexError::Value("slice step cannot be zero".into()));
        // the first axis's refusal wins, as in Python's loop
        assert_eq!(n(&[Key::Int(5), Key::Unsupported], &[2, 2]).unwrap_err().to_string(),
                   "index 5 is out of bounds for axis 0 with size 2");
        assert!(matches!(n(&[Key::BadSlice, Key::Int(9)], &[2, 2]).unwrap_err(), IndexError::Type(_)));
    }

    #[test]
    fn slice_indices_is_pythons() {
        assert_eq!(slice_indices(None, None, Some(-1), 5).unwrap(), (4, -1, -1));
        assert_eq!(slice_indices(Some(-2), None, None, 5).unwrap(), (3, 5, 1));
        assert_eq!(slice_indices(Some(i64::MIN), Some(i64::MAX), None, 5).unwrap(), (0, 5, 1));
        assert_eq!(slice_indices(Some(7), Some(-9), Some(-2), 5).unwrap(), (4, -1, -2));
    }
}
