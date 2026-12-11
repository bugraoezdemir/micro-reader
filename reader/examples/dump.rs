//! A file through micro-reader's Rust API, for comparisons with the Python API
//! (tools/reader_parity.py).  `dump <path> [--mosaic] [--threads N]`, then commands
//! on standard input, one per line:
//!
//! - `list`: one JSON line per image (name, index, axes, samples, dtype, level
//!   shapes, unreadable), then `end`;
//! - `meta <image>`: the image's pixel sizes and channel names as one JSON line;
//! - `file`: everything the file gives as one JSON line (format, path, warnings,
//!   coordinate systems, transformations, plates, tree), for the full comparison (tools/reader_parity.py --all);
//! - `image <image>`: everything one image gives as one JSON line (name, index, axes,
//!   dtype, levels, role, label, attachment, and its whole metadata);
//! - `read <image> <level> <out file> <start> <stop> ...`: the region's bytes written
//!   to the out file (C order over the axes), then `ok <milliseconds>`;
//!
//! - `parts <image>`: the image's parts when it is ragged (`File::parts`) as one JSON
//!   line, each with its metadata's pixel sizes and channel names;
//! - `pread <image> <part> <out file> <start> <stop> ...`: as `read`, of a part (level 0);
//! - `outline` / `summary`: `File::outline()` / `File::summary()` as a JSON string;
//! - `manycheck`: each image read whole and, plane by plane, by `read_many`: "same N";
//! - `checkmembers`: `File::check_members()`: "ok N" (N members checked);
//! - `mwarn <n>`: the warnings of the first n images' metadata, each read twice (the
//!   second read says none), then those of listing the transformations, as JSON;
//! - `canvas <out file> [index=value ...]`: `File::canvas`'s image as one JSON line (its
//!   pixels, when at most 64 MB, written to the out file);
//!
//! An error answers `err <message>`.

use std::io::{BufRead, Write};

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn list(file: &micro_reader::File) -> String {
    let mut out = String::new();
    for im in file.images() {
        let index: Vec<String> = im.index.iter().map(|(k, v)| format!("[{},{v}]", json_str(k))).collect();
        let levels: Vec<String> = im.levels.iter()
            .map(|l| format!("[{}]", l.shape.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(",")))
            .collect();
        out.push_str(&format!(
            "{{\"name\":{},\"index\":[{}],\"axes\":{},\"samples\":{},\"dtype\":{},\"levels\":[{}],\"unreadable\":{}}}\n",
            json_str(&im.name), index.join(","), json_str(&im.axes), im.samples, json_str(im.dtype.name()),
            levels.join(","), im.unreadable.as_deref().map_or("null".into(), json_str)));
    }
    out.push_str("end");
    out
}

/// `[[per image: [[category, text], ...] or "err ..."], twice], transformation warnings]`.
fn metadata_warnings(file: &micro_reader::File, n: usize) -> String {
    let said = |ws: &[micro_reader::Warning]| ws.iter().map(|w| serde_json::json!([w.category.python_name(), w.text]))
        .collect::<Vec<_>>();
    let pass = || (0..n.min(file.images().len())).map(|k| match file.metadata(k) {
        Ok(md) => serde_json::Value::from(said(&md.warnings)),
        Err(e) => serde_json::Value::from(format!("err {}", e.kind.python_name())),
    }).collect::<Vec<_>>();
    let (first, again) = (pass(), pass());
    serde_json::json!([first, again, said(&file.transformation_warnings())]).to_string()
}

fn meta(file: &micro_reader::File, image: usize) -> micro_reader::Result<String> {
    level_meta(file, image, 0)
}

fn level_meta(file: &micro_reader::File, image: usize, level: usize) -> micro_reader::Result<String> {
    let md = file.level_metadata(image, level)?;
    let sizes: Vec<String> = md.pixel_sizes.iter()
        .map(|(a, q)| format!("[{},{:?},{}]", json_str(&a.to_string()), q.value, json_str(q.unit))).collect();
    let names: Vec<String> = md.channels.iter()
        .map(|c| c.name.as_deref().map_or("null".into(), json_str)).collect();
    Ok(format!("{{\"pixel_sizes\":[{}],\"channels\":[{}]}}", sizes.join(","), names.join(",")))
}

fn quantities(q: &[(char, micro_reader::Quantity)]) -> serde_json::Value {
    serde_json::Value::Object(q.iter().map(|(a, v)| (a.to_string(), serde_json::json!([v.value, v.unit]))).collect())
}

fn quantity(q: &Option<micro_reader::Quantity>) -> serde_json::Value {
    q.map_or(serde_json::Value::Null, |v| serde_json::json!([v.value, v.unit]))
}

/// Everything the file gives (`file`): what the Rust API does not give yet is null.
fn describe_file(file: &micro_reader::File) -> String {
    serde_json::json!({
        "format": file.format(),
        "path": file.path().to_string_lossy(),
        "opened": file.opened().to_string_lossy(),
        "backend": file.backend(),
        "warnings": file.warnings().iter().map(|w| [w.category.python_name().to_string(), w.text.clone()]).collect::<Vec<_>>(),
        "coordinate_systems": file.coordinate_systems().iter().map(|s| serde_json::json!({
            "id": s.id, "name": s.name, "estimated": s.estimated,
        })).collect::<Vec<_>>(),
        "transformations": file.coordinate_transformations().iter().map(|t| {
            let end = |e: &micro_reader::Endpoint| match *e {
                micro_reader::Endpoint::System(s) => serde_json::json!(file.coordinate_systems()[s].id),
                micro_reader::Endpoint::Image(k) => serde_json::json!(file.image_key(k).unwrap_or_default()
                    .iter().map(|(n, v)| serde_json::json!([n, v])).collect::<Vec<_>>()),
            };
            let params = match &t.transform {
                micro_reader::Transform::Translation(v) => serde_json::json!({"translation": v}),
                micro_reader::Transform::Affine(rows) => serde_json::json!({"affine": rows}),
            };
            serde_json::json!({"type": t.kind(), "input": end(&t.input), "output": end(&t.output), "params": params})
        }).collect::<Vec<_>>(),
        "plates": file.plates().iter().enumerate().map(|(p, plate)| serde_json::json!({
            "name": plate.name, "row_names": plate.row_names, "column_names": plate.column_names,
            "wells": plate.wells.iter().enumerate().map(|(w, well)| serde_json::json!({
                "name": well.name, "row": well.row, "column": well.column, "fields": fields_of(file, p, w),
            })).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "collection": file.collection().map_or(serde_json::Value::Null, |c| tree(&c)),
    }).to_string()
}

/// A collection as the comparison tool writes Python's: name, kind, index, children
/// (a collection, or {"image": k}).
fn tree(c: &micro_reader::spatial::Collection) -> serde_json::Value {
    use micro_reader::spatial::Child;
    serde_json::json!({
        "name": c.name, "kind": c.kind, "index": c.index,
        "children": c.children.iter().map(|ch| match ch {
            Child::Collection(sub) => tree(sub),
            Child::Image(k) => serde_json::json!({"image": k}),
        }).collect::<Vec<_>>(),
    })
}

/// The fields of well `w` of plate `p` that hold images (distinct "field" values).
fn fields_of(file: &micro_reader::File, p: usize, w: usize) -> usize {
    let mut seen = Vec::new();
    for im in file.images() {
        let get = |n: &str| im.index.iter().find(|(k, _)| *k == n).map(|(_, v)| *v);
        if get("plate").unwrap_or(0) as usize == p && get("well") == Some(w as i64) && get("resolution").unwrap_or(0) == 0 {
            let f = get("field");
            if !seen.contains(&f) {
                seen.push(f);
            }
        }
    }
    seen.len()
}

/// Everything image `k` gives (`image k`), its metadata whole.
fn describe_image(file: &micro_reader::File, k: usize) -> micro_reader::Result<String> {
    let im = file.images().get(k).ok_or_else(|| micro_reader::Error::new(
        micro_reader::ErrorKind::Malformed, format!("no image {k}")))?;
    let md = file.metadata(k)?;
    let channels: Vec<serde_json::Value> = md.channels.iter().map(|c| serde_json::json!({
        "name": c.name, "color": c.color, "emission": quantity(&c.emission), "excitation": quantity(&c.excitation),
    })).collect();
    let index_values = serde_json::Value::Object(md.index_values.iter()
        .map(|(k, v)| (k.to_string(), serde_json::json!([v.value, v.unit]))).collect());
    Ok(serde_json::json!({
        "name": im.name,
        "index": im.index.iter().map(|(k, v)| serde_json::json!([k, v])).collect::<Vec<_>>(),
        "axes": im.axes, "native_axes": im.native_axes, "samples": im.samples, "dtype": im.dtype.name(),
        "levels": im.levels.iter().map(|l| l.shape.clone()).collect::<Vec<_>>(),
        "role": im.role, "own_name": im.own_name, "main_scan": im.main_scan, "label": im.label,
        "attachment": im.attachment,
        "metadata": {
            "pixel_sizes": quantities(&md.pixel_sizes),
            "position": quantities(&md.position),
            "coordinate_system": file.coordinate_system_of(&md).map(|s| s.id.clone()),
            "stage_position": quantities(&md.stage_position),
            "index_values": index_values,
            "channels": channels,
        },
    }).to_string())
}

/// `<axes> <samples> <squeeze>`: native|canonical|letters, keep|channels, no|all|letters.
fn presentation(words: &[&str]) -> Result<micro_reader::present::Presentation, String> {
    use micro_reader::present::{Axes, Presentation, Samples, Squeeze};
    let [axes, samples, squeeze] = words else {
        return Err("<axes> <samples> <squeeze>".into());
    };
    Ok(Presentation {
        axes: match *axes { "native" => Axes::Native, "canonical" => Axes::Canonical, a => Axes::Exact(a.into()) },
        samples: match *samples { "keep" => Samples::Keep, "channels" => Samples::Channels,
                                  s => return Err(format!("samples {s:?}")) },
        squeeze: match *squeeze { "no" => Squeeze::No, "all" => Squeeze::All, s => Squeeze::These(s.into()) },
        lambda: None,
    })
}

/// `view <image> <axes> <samples> <squeeze>`: the view's axes, shapes and metadata.
fn view(file: &micro_reader::File, words: &[&str]) -> Result<String, String> {
    let image: usize = words.first().and_then(|w| w.parse().ok()).ok_or("view <image> <axes> <samples> <squeeze>")?;
    let p = presentation(&words[1..])?;
    let v = file.view(image, &p).map_err(|e| e.message)?;
    let md = file.view_metadata(image, &v).map_err(|e| e.message)?;
    Ok(serde_json::json!({
        "axes": v.axes, "shapes": v.shapes,
        "pixel_sizes": quantities(&md.pixel_sizes),
        "channels": md.channels.iter().map(|c| serde_json::json!([c.name, c.color])).collect::<Vec<_>>(),
        "band_values": if v.lambda_axis {
            file.band_values(image).map_err(|e| e.message)?.iter().map(|q| q.map(|q| (q.value, q.unit))).collect()
        } else { Vec::new() },
    }).to_string())
}

/// `vread <image> <level> <axes> <samples> <squeeze> <out file> <start> <stop> ...`
fn vread(file: &micro_reader::File, words: &[&str]) -> Result<String, String> {
    let num = |s: &str| s.parse::<usize>().map_err(|e| format!("{s:?}: {e}"));
    if words.len() < 6 || !(words.len() - 6).is_multiple_of(2) {
        return Err("vread <image> <level> <axes> <samples> <squeeze> <out file> <start> <stop> ...".into());
    }
    let (image, level, path) = (num(words[0])?, num(words[1])?, words[5]);
    let p = presentation(&words[2..5])?;
    let v = file.view(image, &p).map_err(|e| e.message)?;
    let region: Vec<(usize, usize)> = words[6..].chunks(2).map(|w| Ok((num(w[0])?, num(w[1])?)))
        .collect::<Result<_, String>>()?;
    let data = file.read_view(image, level, &v, &region).map_err(|e| e.message)?;
    std::fs::write(path, &data).map_err(|e| format!("{path}: {e}"))?;
    Ok("ok".into())
}

fn parts(file: &micro_reader::File, image: usize) -> micro_reader::Result<String> {
    let mut out = Vec::new();
    for (k, im) in file.parts(image)?.iter().enumerate() {
        let md = file.part_metadata(image, k)?;
        out.push(serde_json::json!({
            "name": im.name, "index": im.index, "axes": im.axes, "dtype": im.dtype.name(),
            "shape": im.levels[0].shape, "unreadable": im.unreadable,
            "pixel_sizes": md.pixel_sizes.iter().map(|(a, q)| (a.to_string(), q.value, q.unit)).collect::<Vec<_>>(),
            "channels": md.channels.iter().map(|c| c.name.clone()).collect::<Vec<_>>(),
        }));
    }
    Ok(serde_json::Value::from(out).to_string())
}

fn pread(file: &micro_reader::File, words: &[&str]) -> Result<String, String> {
    let num = |s: &str| s.parse::<usize>().map_err(|e| format!("{s:?}: {e}"));
    if words.len() < 3 || !(words.len() - 3).is_multiple_of(2) {
        return Err("pread <image> <part> <out file> <start> <stop> ...".into());
    }
    let (image, part, path) = (num(words[0])?, num(words[1])?, words[2]);
    let region: Vec<(usize, usize)> = words[3..].chunks(2).map(|w| Ok((num(w[0])?, num(w[1])?)))
        .collect::<Result<_, String>>()?;
    let data = file.read_part_vec(image, part, 0, &region).map_err(|e| e.message)?;
    std::fs::write(path, &data).map_err(|e| format!("{path}: {e}"))?;
    Ok("ok".into())
}

/// `manycheck`: every image (at most 64 MB, level 0) read whole by `File::read` and,
/// plane by plane over its first three axes, by `read_many` into one buffer: "same N"
/// (N images compared) or the first image that differs.
fn manycheck(file: &micro_reader::File) -> Result<String, String> {
    let mut n = 0;
    for (k, im) in file.images().iter().enumerate() {
        let shape = &im.levels[0].shape;
        let whole: Vec<(usize, usize)> = shape.iter().map(|&s| (0, s)).collect();
        let bytes = im.region_bytes(&whole);
        if im.unreadable.is_some() || bytes > 64 << 20 || bytes == 0 || shape.len() < 4 {
            continue;
        }
        let one = file.read_vec(k, 0, &whole).map_err(|e| e.message)?;
        let planes: usize = shape[..shape.len() - 2].iter().product();
        let mut many = vec![0u8; bytes];
        let step = bytes / planes;
        let mut requests = Vec::new();
        for (p, out) in many.chunks_mut(step).enumerate() {
            let mut region = Vec::new();
            let mut rest = p;
            for (a, &s) in shape[..shape.len() - 2].iter().enumerate().rev() {
                region.push((a, (rest % s, rest % s + 1)));
                rest /= s;
            }
            region.sort();
            let mut region: Vec<(usize, usize)> = region.into_iter().map(|(_, r)| r).collect();
            region.extend(shape[shape.len() - 2..].iter().map(|&s| (0, s)));
            requests.push(micro_reader::ReadRequest { file, image: k, level: 0, region, out, decoded: 0 });
        }
        micro_reader::read_many(&mut requests, 8).map_err(|e| e.message)?;
        if one != many {
            return Ok(format!("differs {k}"));
        }
        n += 1;
    }
    Ok(format!("same {n}"))
}

fn canvas(file: &micro_reader::File, words: &[&str]) -> Result<String, String> {
    let Some((out, rest)) = words.split_first() else { return Err("canvas <out file> [index=value ...]".into()) };
    let key: Vec<(&str, i64)> = rest.iter().map(|w| w.split_once('=').and_then(|(k, v)| Some((k, v.parse().ok()?)))
        .ok_or_else(|| format!("{w:?}: index=value"))).collect::<Result<_, String>>()?;
    let c = file.canvas(&key).map_err(|e| format!("{}: {}", e.kind.python_name(), e.message))?;
    let im = &c.images()[0];
    let whole: Vec<(usize, usize)> = im.levels[0].shape.iter().map(|&n| (0, n)).collect();
    let small = im.region_bytes(&whole) <= 64 << 20;
    if small {
        let data = c.read_vec(0, 0, &whole).map_err(|e| e.message)?;
        std::fs::write(out, &data).map_err(|e| format!("{out}: {e}"))?;
    }
    let md = c.metadata(0).map_err(|e| e.message)?;
    Ok(serde_json::json!({
        "name": im.name, "index": im.index, "axes": im.axes, "shape": im.levels[0].shape, "dtype": im.dtype.name(),
        "read": small,
        "pixel_sizes": md.pixel_sizes.iter().map(|(a, q)| (a.to_string(), q.value, q.unit)).collect::<Vec<_>>(),
    }).to_string())
}

fn read(file: &micro_reader::File, words: &[&str]) -> Result<String, String> {
    let num = |s: &str| s.parse::<usize>().map_err(|e| format!("{s:?}: {e}"));
    if words.len() < 3 || !(words.len() - 3).is_multiple_of(2) {
        return Err("read <image> <level> <out file> <start> <stop> ...".into());
    }
    let (image, level, path) = (num(words[0])?, num(words[1])?, words[2]);
    let mut region = Vec::new();
    for pair in words[3..].chunks(2) {
        region.push((num(pair[0])?, num(pair[1])?));
    }
    let t = std::time::Instant::now();
    let data = file.read_vec(image, level, &region).map_err(|e| e.message)?;
    let ms = t.elapsed().as_secs_f64() * 1e3;
    std::fs::write(path, &data).map_err(|e| format!("{path}: {e}"))?;
    Ok(format!("ok {ms:.3}"))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else {
        eprintln!("usage: dump <path> [--mosaic] [--threads N] [--rename INDEX=AXES]...");
        std::process::exit(2);
    };
    let mosaic = args.iter().any(|a| a == "--mosaic");
    let threads = args.iter().position(|a| a == "--threads")
        .and_then(|i| args.get(i + 1)).and_then(|n| n.parse().ok());
    // --stream-bytes N: blocks decoding to more than N bytes streamed or decoded by area
    if let Some(n) = args.iter().position(|a| a == "--stream-bytes").and_then(|i| args.get(i + 1)).and_then(|n| n.parse().ok()) {
        micro_reader::memory::set_stream_bytes(Some(n));
    }
    let mut reader = micro_reader::Reader::default();
    if let Some(n) = threads {
        reader = reader.with_threads(n);
    }
    let stdout = std::io::stdout();
    let say = |line: String| {
        let mut out = stdout.lock();
        let _ = writeln!(out, "{line}");
        let _ = out.flush();
    };
    // --rename sequence=tz (repeatable)
    let rename: Vec<(String, String)> = args.iter().enumerate().filter(|(_, a)| *a == "--rename")
        .filter_map(|(i, _)| args.get(i + 1)?.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
        .collect();
    // --single: multifile=False; --independent: independent_files=True; --no-plates: plates=False;
    // --backend NAME
    let multifile = !args.iter().any(|a| a == "--single");
    let plates = !args.iter().any(|a| a == "--no-plates");
    let backend = args.iter().position(|a| a == "--backend").and_then(|i| args.get(i + 1)).cloned();
    let all_resolutions = args.iter().any(|a| a == "--all-levels");
    let independent_files = args.iter().any(|a| a == "--independent");
    let options = micro_reader::OpenOptions { mosaic, rename, multifile, independent_files, plates, backend,
                                              all_resolutions };
    let file = match reader.open_with(path, options) {
        Ok(f) => f,
        Err(e) => {
            say(format!("err {}", e.message.replace('\n', " ")));
            return;
        }
    };
    say("open".into());
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let words: Vec<&str> = line.split_whitespace().collect();
        let answer = match words.first() {
            Some(&"list") => Ok(list(&file)),
            Some(&"meta") => words.get(1).and_then(|w| w.parse().ok())
                .ok_or_else(|| "meta <image>".to_string())
                .and_then(|i| meta(&file, i).map_err(|e| e.message)),
            Some(&"lmeta") => match (words.get(1).and_then(|w| w.parse().ok()), words.get(2).and_then(|w| w.parse().ok())) {
                (Some(i), Some(lv)) => level_meta(&file, i, lv).map_err(|e| e.message),
                _ => Err("lmeta <image> <level>".to_string()),
            },
            Some(&"read") => read(&file, &words[1..]),
            Some(&"pread") => pread(&file, &words[1..]),
            Some(&"manycheck") => manycheck(&file),
            Some(&"canvas") => canvas(&file, &words[1..]),
            Some(&"checkmembers") => file.check_members().map(|n| format!("ok {n}"))
                .map_err(|e| format!("{}: {}", e.kind.python_name(), e.message)),
            Some(&"mwarn") => words.get(1).and_then(|w| w.parse().ok())
                .ok_or_else(|| "mwarn <n>".to_string())
                .map(|n: usize| metadata_warnings(&file, n)),
            Some(&"outline") => file.outline().map(|s| serde_json::Value::from(s).to_string()).map_err(|e| e.message),
            Some(&"summary") => Ok(serde_json::Value::from(file.summary()).to_string()),
            Some(&"parts") => words.get(1).and_then(|w| w.parse().ok())
                .ok_or_else(|| "parts <image>".to_string())
                .and_then(|i| parts(&file, i).map_err(|e| e.message)),
            Some(&"view") => view(&file, &words[1..]),
            Some(&"vread") => vread(&file, &words[1..]),
            Some(&"file") => Ok(describe_file(&file)),
            Some(&"members") => Ok(serde_json::json!({
                "members": file.member_files().iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>(),
                "sides": file.side_files().iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>(),
            }).to_string()),
            Some(&"image") => words.get(1).and_then(|w| w.parse().ok())
                .ok_or_else(|| "image <image>".to_string())
                .and_then(|i| describe_image(&file, i).map_err(|e| e.message)),
            Some(&"quit") => break,
            _ => Err(format!("unknown command {line:?}")),
        };
        match answer {
            Ok(s) => say(s),
            Err(e) => say(format!("err {}", e.replace('\n', " "))),
        }
    }
}
