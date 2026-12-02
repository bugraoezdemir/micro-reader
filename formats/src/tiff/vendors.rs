//! TIFF series of microscope and slide-scanner variants (Workplan MR25, stage 2b),
//! as tifffile finds them: ScanImage, MetaMorph STK, Zeiss LSM, Micro-Manager
//! stacks, Hamamatsu NDPI, Aperio SVS, PerkinElmer QPI and Leica SCN. Only the
//! series' structure (shape, axes, dtype, pages, levels); their metadata is read
//! where the reader needs it.

use std::path::Path;

use roxmltree::Document;

use super::kinds::MmHeader;
use super::page::{page, Page};
use super::series::{squeeze, Series};
use super::structure::{self, Reader, TiffStructure};

fn named(mut s: Series, name: &str) -> Series {
    s.name = name.to_string();
    s
}

fn one(kind: &'static str, p: &Page) -> Series {
    let (shape, axes) = squeeze(&p.shape, p.axes);
    Series { first_only: false, truncated: false, name: String::new(), kind, shape, axes, dtype: p.dtype, pages: vec![Some(p.offset)], frames: Vec::new(),
             levels: Vec::new(), subifd: false, reduced: p.subfiletype & 1 == 1 }
}

fn series(kind: &'static str, pages: Vec<Option<u64>>, shape: Vec<u64>, axes: &str, p: &Page) -> Series {
    let (shape, axes) = squeeze(&shape, axes);
    Series { first_only: false, truncated: false, name: String::new(), kind, shape, axes, dtype: p.dtype, pages, frames: Vec::new(), levels: Vec::new(), subifd: false,
             reduced: p.subfiletype & 1 == 1 }
}

// ---------------------------------------------------------------- ScanImage

/// A value of tifffile's `matlabstr2py`.
#[derive(Debug, Clone, PartialEq)]
enum M {
    Str(String),
    Bool(bool),
    Int(i64),
    Float(f64),
    List(Vec<M>),
}

impl M {
    /// Python's len(): None where len() raises TypeError.
    fn len(&self) -> Option<usize> {
        match self {
            M::Str(s) => Some(s.chars().count()),
            M::List(l) => Some(l.len()),
            _ => None,
        }
    }
}

fn py_float(s: &str) -> Option<f64> {
    let t = s.trim();
    let l = t.to_ascii_lowercase();
    let body = l.trim_start_matches(['+', '-']);
    if matches!(body, "inf" | "infinity" | "nan") || t.chars().all(|c| c.is_ascii_digit() || "+-.eE_".contains(c)) {
        t.replace('_', "").parse::<f64>().ok()
    } else {
        None
    }
}

fn mvalue(s: &str, fail: bool) -> Result<M, ()> {
    let s = s.trim();
    if s.is_empty() {
        return Ok(M::Str(String::new()));
    }
    let c: Vec<char> = s.chars().collect();
    let inner = |c: &[char]| -> String { if c.len() >= 2 { c[1..c.len() - 1].iter().collect() } else { String::new() } };
    if c[0] == '\'' {
        if (fail && c[c.len() - 1] != '\'') || inner(&c).contains('\'') {
            return Err(());
        }
        return Ok(M::Str(inner(&c)));
    }
    if c[0] == '<' {
        if (fail && c[c.len() - 1] != '>') || inner(&c).contains('<') {
            return Err(());
        }
        return Ok(M::Str(s.to_string()));
    }
    if fail && s.chars().any(|x| " ';[]{}".contains(x)) {
        return Err(());
    }
    if c[0] == '@' {
        return Ok(M::Str(s.to_string()));
    }
    match s {
        "true" | "True" => return Ok(M::Bool(true)),
        "false" | "False" => return Ok(M::Bool(false)),
        _ => {}
    }
    for (prefix, fill) in [("zeros(", 0.0), ("ones(", 1.0)] {
        if let Some(rest) = s.strip_prefix(prefix) {
            let dims: Option<Vec<usize>> = rest.get(..rest.len().saturating_sub(1)).unwrap_or("")
                .split(',').map(|x| x.trim().parse().ok()).collect();
            // numpy.zeros(dims).tolist(): nested lists of floats
            fn nest(d: &[usize], fill: f64) -> M {
                match d.split_first() {
                    None => M::Float(fill),
                    Some((&n, rest)) => M::List((0..n).map(|_| nest(rest, fill)).collect()),
                }
            }
            return dims.map(|d| nest(&d, fill)).ok_or(());
        }
    }
    if s.contains('.') || s.contains('e') {
        if let Some(f) = py_float(s) {
            return Ok(M::Float(f));
        }
    }
    if let Ok(i) = s.replace('_', "").parse::<i64>() {
        if !s.starts_with('_') && !s.ends_with('_') {
            return Ok(M::Int(i));
        }
    }
    if let Some(f) = py_float(s) {
        return Ok(M::Float(f));
    }
    if fail {
        return Err(());
    }
    Ok(M::Str(s.to_string()))
}

fn mlex(s: &str) -> Vec<String> {
    let c: Vec<char> = s.chars().collect();
    let n = c.len();
    let mut tokens = vec!["[".to_string()];
    let mut i = 0usize;
    loop {
        while i < n && c[i].is_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let (t, next): (String, usize) = if "{[;]}".contains(c[i]) {
            (c[i].to_string(), i + 1)
        } else if c[i] == '\'' || c[i] == '<' {
            let close = if c[i] == '\'' { '\'' } else { '>' };
            let j = (i + 1..n).find(|&j| c[j] == close).unwrap_or(n);
            (c[i..(j + 1).min(n)].iter().collect(), j + 1)
        } else {
            let mut j = i;
            while j < n && !" {[;]}".contains(c[j]) {
                j += 1;
            }
            (c[i..j].iter().collect(), j)
        };
        match t.as_str() {
            ";" => tokens.extend(["]".to_string(), "[".to_string()]),
            "[" => tokens.extend(["[".to_string(), "[".to_string()]),
            "]" => tokens.extend(["]".to_string(), "]".to_string()]),
            _ => tokens.push(t),
        }
        i = next;
    }
    tokens.push("]".to_string());
    tokens
}

fn mparse(s: &str) -> M {
    let s = s.trim();
    if let Ok(v) = mvalue(s, true) {
        return v;
    }
    let mut levels: Vec<Vec<M>> = vec![Vec::new()];
    for t in mlex(s) {
        match t.as_str() {
            "[" | "{" | "" => levels.push(Vec::new()),
            "]" | "}" => {
                if levels.len() < 2 {
                    break;
                }
                let x = levels.pop().unwrap();
                let to = levels.last_mut().unwrap();
                if x.len() == 1 && matches!(x[0], M::List(_) | M::Str(_)) {
                    to.push(x.into_iter().next().unwrap());
                } else {
                    to.push(M::List(x));
                }
            }
            _ => {
                let v = mvalue(&t, false).unwrap_or(M::Str(t.clone()));
                levels.last_mut().unwrap().push(v);
            }
        }
    }
    let result = levels.swap_remove(0);
    if result.len() == 1 && matches!(result[0], M::List(_) | M::Str(_)) {
        return result.into_iter().next().unwrap();
    }
    M::List(result)
}

/// The keys of ScanImage's non-varying frame data (tifffile's `matlabstr2py` of a
/// multi-line text).
fn matlab_dict(text: &str) -> Option<Vec<(String, M)>> {
    if !text.contains('\r') && !text.contains('\n') {
        return None;
    }
    let mut out: Vec<(String, M)> = Vec::new();
    for line in text.split(['\r', '\n']) {
        let line = line.trim();
        if line.is_empty() || line.starts_with('%') || !line.contains('=') {
            continue;
        }
        let (k, v) = line.split_once('=').unwrap();
        let k = k.trim();
        if k.chars().any(|c| " ';[]{}<>".contains(c)) {
            continue;
        }
        let v = mparse(v);
        match out.iter_mut().find(|(x, _)| x == k) {
            Some(e) => e.1 = v,
            None => out.push((k.to_string(), v)),
        }
    }
    Some(out)
}

fn to_mv(m: &M) -> super::meta::MV {
    use super::meta::MV;
    match m {
        M::Str(s) => MV::Str(s.clone()),
        M::Bool(b) => MV::Bool(*b),
        M::Int(i) => MV::Int(*i),
        M::Float(f) => MV::Float(*f),
        M::List(l) => MV::List(l.iter().map(to_mv).collect()),
    }
}

/// `TiffFile.scanimage_metadata` (a page with ScanImage metadata): the version,
/// the non-varying frame data and the ROI groups of a ScanImage BigTIFF header;
/// empty when the file has no such header.
pub fn scanimage_metadata(r: &Reader) -> super::meta::MV {
    use super::meta::{bytes2str, set, MV};
    let mut out: Vec<(String, MV)> = Vec::new();
    let found = (|| -> Option<(u64, MV, Option<MV>)> {
        let b = r.read_at(0, 32).ok()?;
        if b.len() < 32 || &b[..2] != b"II" || u16::from_le_bytes([b[2], b[3]]) != 43 {
            return None;
        }
        let w = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as u64;
        let (magic, version, size0, size1) = (w(16), w(20), w(24), w(28));
        if magic != 0x07030301 || !matches!(version, 3 | 4) {
            return None;
        }
        let data = r.read_at(32, size0 as usize).ok()?;
        let text = bytes2str(&data[..data.len().saturating_sub(1)]);
        let frame = match matlab_dict(&text) {
            Some(d) => MV::Dict(d.iter().map(|(k, v)| (k.clone(), to_mv(v))).collect()),
            None => to_mv(&mparse(&text)),
        };
        let roi = if size1 > 1 {
            let d = r.read_at(32 + data.len() as u64, size1 as usize).ok()?;
            super::pyjson::loads(&bytes2str(&d)).ok()
        } else {
            Some(MV::Dict(Vec::new()))
        };
        Some((version, frame, roi))
    })();
    if let Some((version, frame, roi)) = found {
        set(&mut out, "version", MV::Int(version as i64));
        set(&mut out, "FrameData", frame);
        if let Some(MV::Dict(d)) = roi {
            for (k, v) in d {
                set(&mut out, &k, v);
            }
        }
    }
    MV::Dict(out)
}

/// ScanImage BigTIFF v3/v4 frame data, the file's header (`read_scanimage_metadata`).
fn scanimage_framedata(r: &Reader) -> Option<Vec<(String, M)>> {
    let b = r.read_at(0, 32).ok()?;
    if b.len() < 32 || &b[..2] != b"II" || u16::from_le_bytes([b[2], b[3]]) != 43 {
        return None;
    }
    let w = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as u64;
    let (magic, version, size0) = (w(16), w(20), w(24));
    if magic != 0x07030301 || !matches!(version, 3 | 4) {
        return None;
    }
    let data = r.read_at(32, size0 as usize).ok()?;
    let data = &data[..data.len().saturating_sub(1)];
    matlab_dict(&String::from_utf8_lossy(data))
}

/// `series_scanimage`: Z, T, C from the frame data, else the pages as a sequence.
pub fn scanimage(r: &Reader, s: &TiffStructure, pages: &[Page]) -> Option<Vec<Series>> {
    let page = pages.first()?;
    let n = s.ifds.len() as u64;
    let fd = scanimage_framedata(r).unwrap_or_default();
    let get = |k: &str| fd.iter().find(|(x, _)| x == k).map(|(_, v)| v.clone());
    let shaped = (|| -> Option<(Vec<u64>, String)> {
        let ch = get("SI.hChannels.channelSave")?;
        let channels = ch.len().unwrap_or(1) as u64;
        let mut slices: Option<u64> = None;
        let frames: u64 = match get("SI.hStackManager.framesPerSlice") {
            Some(M::Int(i)) if i >= 0 => i as u64,
            Some(M::Int(_)) => return None,
            Some(M::Bool(b)) => b as u64,
            Some(M::Float(f)) if f.is_finite() => {
                if f < 0.0 {
                    return None;
                }
                f.trunc() as u64
            }
            Some(M::List(_)) => return None,
            Some(M::Str(t)) if t.trim().parse::<i64>().is_ok() => t.trim().parse::<i64>().ok().filter(|&v| v >= 0)? as u64,
            _ => {
                slices = Some(1);
                if channels == 0 || !n.is_multiple_of(channels) {
                    return None;
                }
                n / channels
            }
        };
        let fc = frames.checked_mul(channels).filter(|&x| x > 0)?;
        let slices = slices.unwrap_or_else(|| (n / fc).max(1));
        let mut shape = vec![slices, frames, channels];
        shape.extend(page.shape.iter().copied());
        Some((shape, format!("ZTC{}", page.axes)))
    })();
    let (shape, axes) = shaped.unwrap_or_else(|| {
        let mut shape = vec![n];
        shape.extend(page.shape.iter().copied());
        (shape, format!("I{}", page.axes))
    });
    Some(vec![series("scanimage", s.ifds.iter().map(|i| Some(i.offset)).collect(), shape, &axes, page)])
}

// ---------------------------------------------------------------- STK

/// `series_stk`: one page holds every plane (UIC2tag counts them); Z when every
/// plane has a Z distance, T when the creation times all differ, else a sequence.
pub fn stk(r: &Reader, s: &TiffStructure, pages: &[Page]) -> Option<Vec<Series>> {
    let page = pages.first()?;
    let ifd = s.ifds.first()?;
    let uic2 = ifd.tags.iter().find(|t| t.code == 33629);
    let planes = uic2.map(|t| t.count).unwrap_or(1);
    let values: Option<Vec<[u64; 6]>> = uic2.and_then(|t| {
        if t.dtype != 5 || !r.header.little {
            return None;
        }
        let b = r.read_at(t.value_offset, 24 * t.count as usize).ok()?;
        if (b.len() as u64) < 24 * t.count {
            return None;
        }
        Some(b.as_chunks::<24>().0.iter().map(|c| {
            let mut v = [0u64; 6];
            for (k, x) in v.iter_mut().enumerate() {
                *x = u32::from_le_bytes([c[4 * k], c[4 * k + 1], c[4 * k + 2], c[4 * k + 3]]) as u64;
            }
            v
        }).collect())
    });
    let axis = match &values {
        // ZDistance = v0 / v1 is not zero (0 / 0 is NaN, which is not zero either)
        Some(v) if planes > 1 && v.iter().all(|x| x[0] != 0 || x[1] == 0) => 'Z',
        Some(v) if planes > 1 && v.windows(2).all(|w| w[0][3] != w[1][3]) => 'T',
        None if planes > 1 => return None,
        _ => 'I',
    };
    let mut shape = vec![planes];
    shape.extend(page.shape.iter().copied());
    let d = super::meta::ascii_tag(r, ifd, 270).unwrap_or_default();
    let name = match super::meta::stk_metadata(r, ifd, &d).as_ref().and_then(|m| m.get("Name")) {
        Some(super::meta::MV::Str(n)) => n.clone(),
        _ => String::new(),
    };
    let mut s = named(series("stk", vec![Some(page.offset)], shape, &format!("{axis}{}", page.axes), page), &name);
    s.truncated = planes > 1;
    Some(vec![s])
}

// ---------------------------------------------------------------- LSM

/// `series_lsm`: the CZ_LSMINFO dimensions in the scan type's axis order; even
/// pages are the images, odd pages their thumbnails.
pub fn lsm(r: &Reader, s: &TiffStructure, pages: &[Page]) -> Option<Vec<Series>> {
    let ifd = s.ifds.first()?;
    let t = ifd.tags.iter().find(|t| t.code == 34412)?;
    if !r.header.little {
        return None;
    }
    let head = r.read_at(t.value_offset, 8).ok()?;
    if head.len() < 8 {
        return None;
    }
    let magic = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
    if !matches!(magic, 50350412 | 67127628) {
        return None;
    }
    let size = (u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as i32).max(0) as u64;
    let b = r.read_at(t.value_offset, size.min(380) as usize).ok()?;
    let i32at = |o: usize| -> Option<i64> {
        (o + 4 <= size.min(380) as usize).then(|| b.get(o..o + 4)).flatten()
            .map(|w| i32::from_le_bytes([w[0], w[1], w[2], w[3]]) as i64)
    };
    let scantype = (90 <= size.min(380) as usize).then(|| u16::from_le_bytes([b[88], b[89]]))?;
    let mut axes: String = match scantype {
        0 => "ZCYX", 1 | 8 => "CZX", 2 | 5 | 10 => "CTX", 3 => "TCYX", 4 | 9 => "TCZX", 6 | 7 => "TZCYX",
        _ => return None,
    }.to_string();
    let p0 = pages.first()?;
    if p0.planarconfig == 1 {
        axes = axes.replace('C', "").replace('X', "XC");
    } else if p0.planarconfig != 2 && p0.samplesperpixel == 1 {
        axes = axes.replace('C', "");
    }
    if i32at(264).unwrap_or(0) > 0 {
        axes.insert(0, 'P');
    }
    if i32at(268).unwrap_or(0) > 0 {
        axes.insert(0, 'M');
    }
    let shape: Vec<u64> = axes.chars().map(|a| {
        let o = match a { 'X' => 8, 'Y' => 12, 'Z' => 16, 'C' => 20, 'T' => 24, 'P' => 264, _ => 268 };
        i32at(o).map(|v| v.max(0) as u64)
    }).collect::<Option<Vec<_>>>()?;
    let even: Vec<Option<u64>> = s.ifds.iter().step_by(2).map(|i| Some(i.offset)).collect();
    let mut out = vec![series("lsm", even, shape.clone(), &axes, p0)];
    let p1 = pages.get(1)?;
    if p1.subfiletype & 1 == 1 {
        let odd: Vec<Option<u64>> = s.ifds.iter().skip(1).step_by(2).map(|i| Some(i.offset)).collect();
        let (mut cp, mut i) = (1u64, 0usize);
        while (cp as usize) < odd.len() && i + 2 < shape.len() {
            cp *= shape[i];
            i += 1;
        }
        let mut sh: Vec<u64> = shape[..i].to_vec();
        sh.extend(p1.shape.iter().copied());
        let ax = format!("{}{}", &axes[..i], p1.axes);
        out.push(series("lsm", odd, sh, &ax, p1));
    }
    Some(out)
}

// ---------------------------------------------------------------- Micro-Manager stacks

/// `series_mmstack`: the IndexMap's channel, slice, frame and position of each
/// page, over the files of a dataset (`<prefix>_MMStack*.tif`).
pub fn mmstack(r: &Reader, path: &Path, mm: &MmHeader, pages: &[Page]) -> Option<Vec<Series>> {
    use super::meta::MV;
    let MV::Dict(summary) = mm.summary.as_ref()? else { return None };
    let get = |k: &str| summary.iter().find(|(x, _)| x == k).map(|(_, v)| v);
    if !mm.index_map || get("MicroManagerVersion").is_none() || get("Frames").is_none() {
        return None;
    }
    let mut index = mm.index.clone();
    index.sort_by_key(|e| e[4]);
    let truthy = |k: &str| get(k).map(|v| match v {
        MV::Bool(b) => *b,
        MV::None => false,
        MV::Int(n) => *n != 0,
        MV::Float(f) => *f != 0.0,
        MV::Str(s) => !s.is_empty(),
        MV::List(a) => !a.is_empty(),
        MV::Dict(o) => !o.is_empty(),
        _ => true,
    }).unwrap_or(true);
    let mut axes = String::from(if truthy("TimeFirst") { "TR" } else { "RT" });
    axes.push_str(if truthy("SlicesFirst") { "ZC" } else { "CZ" });
    let col = |a: char| match a { 'C' => 0, 'Z' => 1, 'T' => 2, _ => 3 };
    let key = |a: char| match a { 'C' => "Channels", 'Z' => "Slices", 'R' => "Positions", _ => "Frames" };
    let imax: Vec<u64> = (0..4).map(|c| index.iter().map(|e| e[c]).max().map(|m| m + 1).unwrap_or(0)).collect();
    let mut dims: Vec<u64> = Vec::new();
    for a in axes.chars() {
        let v = match get(key(a)) {
            None => 1,
            Some(MV::Int(n)) => *n,
            Some(MV::Float(f)) if f.is_finite() => f.trunc() as i64,
            Some(MV::Str(t)) => t.trim().parse::<i64>().ok()?,
            Some(MV::Bool(b)) => *b as i64,
            _ => return None,
        };
        dims.push(imax[col(a)].max(v.max(0) as u64));
    }
    let mut shape = dims;
    let order: Vec<usize> = axes.chars().map(col).collect();
    let size: u64 = shape.iter().product();
    let own = path.file_name()?.to_string_lossy().into_owned();
    let dir = path.parent().unwrap_or(Path::new("."));
    let mut multifile = size > index.len() as u64;
    let mut prefix = String::new();
    if multifile {
        if !own.contains("_MMStack") {
            multifile = false;
        } else if let Some(p) = get("Prefix") {
            prefix = match p { MV::Str(s) => s.clone(), _ => String::new() };
            if !own.starts_with(&prefix) {
                multifile = false;
            }
        } else {
            prefix = own.split("_MMStack").next().unwrap_or("").to_string();
        }
    }
    let mut others: Vec<String> = Vec::new();
    if multifile {
        let want = format!("{}_mmstack", prefix.to_lowercase());
        let mut names: Vec<String> = std::fs::read_dir(dir).ok()?.flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| { let l = n.to_lowercase(); l.starts_with(&want) && l.ends_with(".tif") })
            .collect();
        names.sort();
        if names.len() == 1 {
            multifile = false;
        } else {
            others = names.into_iter().filter(|n| *n != own).collect();
        }
    }
    let keyframe = pages.first()?;
    let mut list: Vec<Option<(String, u64)>>;
    let ravel = |e: &[u64; 5], shape: &[u64]| -> Option<usize> {
        let mut k = 0u64;
        for (d, &c) in order.iter().enumerate() {
            if e[c] >= shape[d] {
                return None;
            }
            k = k * shape[d] + e[c];
        }
        Some(k as usize)
    };
    let add = |list: &mut Vec<Option<(String, u64)>>, name: &str, idx: &[[u64; 5]], key: &Page, flen: u64, shape: &[u64]| -> Option<()> {
        let filesize = flen as i64 - key.databytecounts.first().copied().unwrap_or(0) as i64 - 162;
        for e in idx {
            let k = ravel(e, shape)?;
            let offset = e[4];
            let o = if offset == key.offset || (offset > 0 && offset as i64 <= filesize) { offset } else { 0 };
            list[k] = Some((name.to_string(), o));
        }
        Some(())
    };
    if multifile {
        list = vec![None; size as usize];
        add(&mut list, &own, &index, keyframe, r.len, &shape)?;
        for name in &others {
            // its first page (the key) and IndexMap; its chain is not needed
            let p = dir.join(name);
            let (header, first, m) = structure::open_first(&p).ok()?;
            let r2 = m.reader(header);
            let h = super::kinds::mm_header_with(&r2, true);
            if !h.index_map {
                return None;
            }
            let mut idx = h.index;
            idx.sort_by_key(|e| e[4]);
            let key = page(&r2, &first?, 0, false, false, false);
            add(&mut list, name, &idx, &key, m.len, &shape)?;
        }
    } else if size > index.len() as u64 {
        let min: Vec<u64> = (0..4).map(|c| index.iter().map(|e| e[c]).min().unwrap_or(0)).collect();
        let max: Vec<u64> = (0..4).map(|c| index.iter().map(|e| e[c]).max().unwrap_or(0)).collect();
        for e in index.iter_mut() {
            for c in 0..4 {
                e[c] -= min[c];
            }
        }
        let full: Vec<u64> = (0..4).map(|c| max[c] - min[c] + 1).collect();
        shape = order.iter().map(|&c| full[c]).collect();
        list = vec![None; shape.iter().product::<u64>() as usize];
        add(&mut list, &own, &index, keyframe, r.len, &shape)?;
    } else {
        list = vec![None; size as usize];
        add(&mut list, &own, &index, keyframe, r.len, &shape)?;
    }
    let mut full = shape.clone();
    full.extend(keyframe.shape.iter().copied());
    let fa = format!("{axes}{}", keyframe.axes);
    let mut out = series("mmstack", list.iter().map(|x| x.as_ref().map(|(_, o)| *o)).collect(), full, &fa, keyframe);
    if multifile {
        out.frames = list.into_iter().map(|x| x.map(|(n, _)| (n, 0))).collect();
    }
    Some(vec![out])
}

// ---------------------------------------------------------------- NDPI

/// `series_ndpi`: the generic series, a leading sequence axis named Z (their
/// levels keep the kind generic, as in tifffile).
pub fn ndpi(r: &Reader, st: &TiffStructure, generic: Option<Vec<Series>>) -> Option<Vec<Series>> {
    use super::tags::{value, Numbers, Value};
    let mut list = generic?;
    let find = |off: u64| st.ifds.iter().find(|i| i.offset == off)
        .or_else(|| st.ifds.iter().flat_map(|i| i.subifds.iter()).find(|i| i.offset == off));
    for s in list.iter_mut() {
        s.kind = "ndpi";
        if s.axes.starts_with('I') {
            s.axes.replace_range(..1, "Z");
        }
        let key = s.pages.iter().flatten().next().copied().and_then(find);
        let val = |code: u16| key.and_then(|k| k.tags.iter().find(|t| t.code == code)).and_then(|t| value(r, t).ok());
        if !s.levels.is_empty() {
            s.name = match val(65427) {
                Some(Value::Str(n)) if !n.is_empty() => n,
                _ => "Baseline".into(),
            };
        } else {
            let mag = match val(65421) {
                Some(Value::Numbers { values: Numbers::F(f), .. }) => f.first().copied(),
                Some(Value::Numbers { values: Numbers::I(i), .. }) => i.first().map(|&x| x as f64),
                Some(Value::Numbers { values: Numbers::U(u), .. }) => u.first().map(|&x| x as f64),
                _ => None,
            };
            if mag == Some(-1.0) {
                s.name = "Macro".into();
            } else if mag == Some(-2.0) {
                s.name = "Map".into();
            }
        }
    }
    Some(list)
}

// ---------------------------------------------------------------- SVS

/// `series_svs`: the baseline (Z planes of the first page's shape) with tiled
/// levels, the thumbnail, then the macro and label images.
pub fn svs(pages: &[Page]) -> Option<Vec<Series>> {
    svs_like(pages, "svs")
}

/// `series_svs` with the series of `kind`: Mikroscan, Motic and Huron write Aperio
/// SVS's layout (tifffile's `series_mikroscan`, `series_motic`, `series_huron`).
pub fn svs_like(pages: &[Page], kind: &'static str) -> Option<Vec<Series>> {
    let p0 = pages.first()?;
    if pages.len() == 1 {
        return Some(vec![named(one(kind, p0), "Baseline")]);
    }
    let thumb = named(one(kind, &pages[1]), "Thumbnail");
    let mut levels: Vec<(Vec<u64>, Vec<&Page>)> = vec![(p0.shape.clone(), vec![p0])];
    let mut index = 2;
    while index < pages.len() {
        let p = &pages[index];
        if p.tilewidth == 0 || p.subfiletype & 1 == 1 {
            break;
        }
        match levels.iter_mut().find(|(s, _)| *s == p.shape) {
            Some((_, l)) => l.push(p),
            None => levels.push((p.shape.clone(), vec![p])),
        }
        index += 1;
    }
    let mut z = levels[0].1.len();
    if !levels.iter().all(|(_, l)| l.len() == z) {
        z = 1;
        for (_, l) in levels.iter_mut() {
            l.truncate(1);
        }
    }
    let mk = |shape: &[u64], l: &[&Page]| {
        let mut sh = vec![z as u64];
        sh.extend(shape.iter().copied());
        series(kind, l.iter().map(|p| Some(p.offset)).collect(), sh, &format!("Z{}", l[0].axes), l[0])
    };
    let mut base = named(mk(&levels[0].0, &levels[0].1), "Baseline");
    for (shape, l) in levels.iter().skip(1) {
        base.levels.push(named(mk(shape, l), "Resolution"));
    }
    let mut out = vec![base, thumb];
    for _ in 0..2 {
        if index == pages.len() {
            break;
        }
        let p = &pages[index];
        out.push(named(one(kind, p), if p.subfiletype == 9 { "Macro" } else { "Label" }));
        index += 1;
    }
    Some(out)
}

// ---------------------------------------------------------------- QPI

/// `series_qpi`: the channels of the first page's shape, the thumbnail, levels
/// halving the size, then the macro and label images.
pub fn qpi(pages: &[Page]) -> Option<Vec<Series>> {
    let p0 = pages.first()?;
    let axes = format!("C{}", p0.axes);
    let mut pshape = p0.shape.clone();
    let mut index = 0;
    let take = |pshape: &[u64], index: &mut usize| -> Vec<&Page> {
        let mut l = Vec::new();
        while *index < pages.len() && pages[*index].shape == pshape {
            l.push(&pages[*index]);
            *index += 1;
        }
        l
    };
    let base_pages = take(&pshape, &mut index);
    let n = base_pages.len();
    let mk = |l: &[&Page], pshape: &[u64]| {
        let mut sh = vec![l.len() as u64];
        sh.extend(pshape.iter().copied());
        series("qpi", l.iter().map(|p| Some(p.offset)).collect(), sh, &axes, p0)
    };
    let mut base = named(mk(&base_pages, &pshape), "Baseline");
    let mut out: Vec<Series> = Vec::new();
    let mut rest: Vec<Series> = Vec::new();
    if index < pages.len() {
        rest.push(named(one("qpi", &pages[index]), "Thumbnail"));
        index += 1;
    }
    if p0.tilewidth > 0 {
        while index < pages.len() {
            if pshape.len() < 2 {
                break;
            }
            pshape[0] /= 2;
            pshape[1] /= 2;
            let l = take(&pshape, &mut index);
            if l.len() != n {
                break;
            }
            let mut s = named(mk(&l, &pshape), "Resolution");
            s.dtype = p0.dtype;
            base.levels.push(s);
        }
    }
    if !base.levels.is_empty() && index < pages.len() {
        rest.push(named(one("qpi", &pages[index]), "Macro"));
        index += 1;
        if index < pages.len() {
            rest.push(named(one("qpi", &pages[index]), "Label"));
        }
    }
    out.push(base);
    out.extend(rest);
    Some(out)
}

// ---------------------------------------------------------------- SCN

/// One resolution of an SCN image: (r, highest c, highest z, (c, z) -> IFD index).
type Resolution = (i64, i64, i64, Vec<((i64, i64), usize)>);

/// `series_scn`: per image of each collection, the channels and Z planes of every
/// resolution, from the SCN XML. Err: tifffile raises.
pub fn scn(pages: &[Page]) -> Result<Option<Vec<Series>>, String> {
    let Some(p0) = pages.first() else { return Ok(None) };
    if p0.description.is_empty() {
        return Ok(None);
    }
    let doc = Document::parse_with_options(&p0.description, roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() })
        .map_err(|e| e.to_string())?;
    let ends = |n: &roxmltree::Node, s: &str| n.is_element() && n.tag_name().name().ends_with(s);
    let int = |n: &roxmltree::Node, k: &str, d: i64| -> Result<i64, String> {
        n.attribute(k).map(|v| v.trim().parse::<i64>().map_err(|e| e.to_string())).unwrap_or(Ok(d))
    };
    let mut out = Vec::new();
    for collection in doc.root_element().children().filter(|n| ends(n, "collection")) {
        for image in collection.children().filter(|n| ends(n, "image")) {
            if int(&image, "sizeZ", 1)? > 1 {
                return Err("SCN series: Z-Stacks not supported".into());
            }
            let name = image.attribute("name").unwrap_or("Unknown");
            for pixels in image.children().filter(|n| ends(n, "pixels")) {
                let mut res: Vec<Resolution> = Vec::new();
                for d in pixels.children().filter(|n| ends(n, "dimension")) {
                    let (c, z, r) = (int(&d, "c", 0)?, int(&d, "z", 0)?, int(&d, "r", 0)?);
                    let ifd = d.attribute("ifd").ok_or("SCN dimension without ifd")?.trim().parse::<i64>()
                        .map_err(|e| e.to_string())?;
                    let ifd = usize::try_from(ifd).map_err(|e| e.to_string())?;
                    match res.iter_mut().find(|x| x.0 == r) {
                        Some(l) => {
                            l.1 = l.1.max(c);
                            l.2 = l.2.max(z);
                            match l.3.iter_mut().find(|(k, _)| *k == (c, z)) {
                                Some(e) => e.1 = ifd,
                                None => l.3.push(((c, z), ifd)),
                            }
                        }
                        None => res.push((r, c, z, vec![((c, z), ifd)])),
                    }
                }
                if res.is_empty() {
                    continue;
                }
                res.sort_by_key(|x| x.0);
                let mut levels: Vec<Series> = Vec::new();
                for (_, ch, sz, mut ifds) in res {
                    let (nc, nz) = ((ch + 1) as usize, (sz + 1) as usize);
                    let mut list: Vec<Option<usize>> = vec![None; nc * nz];
                    ifds.sort_by_key(|x| x.0);
                    for ((c, z), ifd) in ifds {
                        if ifd >= pages.len() {
                            return Err("SCN ifd out of range".into());
                        }
                        let k = c as usize * nz + z as usize;
                        if k < list.len() {
                            list[k] = Some(ifd);
                        }
                    }
                    let first = &pages[list[0].ok_or("SCN level without its first plane")?];
                    let mut shape = vec![nc as u64, nz as u64];
                    shape.extend(first.shape.iter().copied());
                    levels.push(named(series("scn", list.iter().map(|x| x.map(|k| pages[k].offset)).collect(), shape,
                                             &format!("CZ{}", first.axes), first), name));
                }
                let mut base = levels.remove(0);
                base.levels = levels;
                out.push(base);
            }
        }
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matlab_values() {
        assert_eq!(mparse("1"), M::Int(1));
        assert_eq!(mparse("[1 2]"), M::List(vec![M::Int(1), M::Int(2)]));
        assert_eq!(mparse("[1;2]").len(), Some(2));
        assert_eq!(mparse("{'stripe' 'stripe'}").len(), Some(2));
        assert_eq!(mparse("'abc'"), M::Str("abc".into()));
        assert_eq!(mparse("true"), M::Bool(true));
        let d = matlab_dict("SI.hChannels.channelSave = [1;2]\nSI.hStackManager.framesPerSlice = 5\n").unwrap();
        assert_eq!(d[0].1.len(), Some(2));
        assert_eq!(d[1].1, M::Int(5));
    }
}

// ---------------------------------------------------------------- Ventana BIF

/// `series_bif`: one series per page, by its description: "Label..." the Overview,
/// "Thumbnail" or "Probability..." the Probability image, one without "level" Unknown;
/// the first level page the Baseline (put first), the other level pages its levels.
pub fn bif(r: &Reader, s: &TiffStructure, pages: &[Page]) -> Option<Vec<Series>> {
    let mut out: Vec<Series> = Vec::new();
    let mut base = false;
    for (ifd, p) in s.ifds.iter().zip(pages) {
        let d = super::page::text(r, ifd, 270);
        if d.starts_with("Label") {
            out.push(named(one("bif", p), "Overview"));
        } else if d == "Thumbnail" || d.starts_with("Probability") {
            out.push(named(one("bif", p), "Probability"));
        } else if !d.contains("level") {
            out.push(named(one("bif", p), "Unknown"));
        } else if !base {
            base = true;
            out.insert(0, named(one("bif", p), "Baseline"));
        } else {
            out[0].levels.push(named(one("bif", p), "Resolution"));
        }
    }
    Some(out)
}

// ---------------------------------------------------------------- Philips

/// A page's size as `series_philips` corrects it (a pyramid level padded to whole
/// tiles: its size from level 0's and the levels' pixel spacings).
#[derive(Debug, Clone, PartialEq)]
pub struct PageFix {
    pub offset: u64,
    pub imagewidth: u64,
    pub imagelength: u64,
    pub shape: Vec<u64>,
    pub shaped: [u64; 5],
}

/// Python's `round(x)` then `a // b` of integers (Err: division by zero, as Python raises).
fn floordiv_round(a: i64, x: f64) -> Result<i64, String> {
    let b = x.round_ties_even();
    if !b.is_finite() {
        return Err("cannot convert to an integer".into());
    }
    let b = b as i64;
    if b == 0 {
        return Err("integer division by zero".into());
    }
    let q = a / b;
    Ok(if a % b != 0 && ((a < 0) != (b < 0)) { q - 1 } else { q })
}

/// The Philips series and the page sizes they correct.
pub type PhilipsSeries = (Vec<Series>, Vec<PageFix>);

/// `series_philips`: level 0 (Baseline) and its levels (the tiled pages, sized by
/// the DICOM_PIXEL_SPACING of the PixelDataRepresentation objects), then the other
/// pages, Macro and Label; with the corrected sizes of the levels' pages. Ok(None):
/// tifffile finds no Philips series (it goes on to the generic one); Err: tifffile
/// raises.
pub fn philips(r: &Reader, s: &TiffStructure, pages: &[Page]) -> Result<Option<PhilipsSeries>, String> {
    use super::meta::py_float;
    let Some(p0) = pages.first() else { return Ok(None) };
    let meta = p0.description.as_str();
    if meta.is_empty() {
        return Ok(None);
    }
    let Ok(doc) = Document::parse(meta) else { return Ok(None) };
    let root = doc.root_element();
    // './/*/DataObject[@ObjectType="PixelDataRepresentation"]/Attribute[@Name="DICOM_PIXEL_SPACING"]'
    let mut spacing: Vec<Vec<f64>> = Vec::new();
    for e in root.descendants().filter(|n| n.is_element() && *n != root) {
        for o in e.children().filter(|n| n.is_element() && n.tag_name().name() == "DataObject"
                                       && n.tag_name().namespace().is_none()
                                       && n.attribute("ObjectType") == Some("PixelDataRepresentation")) {
            for a in o.children().filter(|n| n.is_element() && n.tag_name().name() == "Attribute"
                                          && n.tag_name().namespace().is_none()
                                          && n.attribute("Name") == Some("DICOM_PIXEL_SPACING")) {
                if let Some(text) = a.text() {
                    let v = text.replace('"', "").split_whitespace()
                        .map(|t| py_float(t).ok_or_else(|| format!("could not convert {t:?} to float")))
                        .collect::<Result<Vec<f64>, String>>()?;
                    spacing.push(v);
                }
            }
        }
    }
    if spacing.len() < 2 {
        return Ok(None);
    }
    let mut levels: Vec<&Page> = Vec::new();
    let mut groups: Vec<(&str, Vec<&Page>)> = vec![("Other", Vec::new())];
    for (ifd, p) in s.ifds.iter().zip(pages) {
        // every page's description (a macro or label page may name no Philips software)
        let d = super::page::text(r, ifd, 270);
        let key = if d.starts_with("Macro") {
            "Macro"
        } else if d.starts_with("Label") {
            "Label"
        } else if p.tilewidth == 0 {
            groups[0].1.push(p);
            continue;
        } else {
            levels.push(p);
            continue;
        };
        match groups.iter_mut().find(|(k, _)| *k == key) {
            Some((_, l)) => *l = vec![p],
            None => groups.push((key, vec![p])),
        }
    }
    if levels.len() != spacing.len() {
        return Ok(None);
    }
    let pair = |v: &[f64]| -> Result<(f64, f64), String> {
        match v {
            [h, w] => Ok((*h, *w)),
            _ => Err(format!("{} values to unpack, 2 expected", v.len())),
        }
    };
    let (w0, l0) = (levels[0].imagewidth as i64, levels[0].imagelength as i64);
    let (h0, sw0) = pair(&spacing[0])?;
    let mut fixes = Vec::new();
    let mut fixed: Vec<Page> = vec![levels[0].clone()];
    for (p, v) in levels[1..].iter().zip(&spacing[1..]) {
        let (h, w) = pair(v)?;
        let want_w = floordiv_round(w0, w / sw0)?;
        let want_l = floordiv_round(l0, h / h0)?;
        let (mut iw, mut il) = (p.imagewidth as i64, p.imagelength as i64);
        let (tw, tl) = (p.tilewidth as i64, p.tilelength as i64);
        if iw - tw >= want_w {
            iw -= tw - 1;
        } else if iw >= want_w {
            iw = want_w;
        }
        if il - tl >= want_l {
            il -= tl - 1;
        } else {
            il = want_l;
        }
        if iw < 0 || il < 0 {
            return Err("negative page size".into());
        }
        let (iw, il) = (iw as u64, il as u64);
        let shape = if p.shaped[4] > 1 {
            vec![il, iw, *p.shape.last().unwrap_or(&1)]
        } else if p.shaped[0] > 1 {
            vec![p.shape[0], il, iw]
        } else {
            vec![il, iw]
        };
        let shaped = [p.shaped[0], p.shaped[1], il, iw, p.shaped[4]];
        let mut q = (*p).clone();
        q.imagewidth = iw;
        q.imagelength = il;
        q.shape = shape.clone();
        q.shaped = shaped;
        fixes.push(PageFix { offset: p.offset, imagewidth: iw, imagelength: il, shape, shaped });
        fixed.push(q);
    }
    let mut base = named(one("philips", &fixed[0]), "Baseline");
    for (i, p) in fixed[1..].iter().enumerate() {
        base.levels.push(named(one("philips", p), &format!("Level{}", i + 1)));
    }
    let mut out = vec![base];
    for (key, list) in &groups {
        for p in list {
            out.push(named(one("philips", p), key));
        }
    }
    Ok(Some((out, fixes)))
}
