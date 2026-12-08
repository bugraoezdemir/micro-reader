//! What a [`File`] gives, as JSON values (feature `json`): for programs that hand it on
//! (micro-reader-core's Python module, the comparison program `examples/dump.rs`).
//!
//! A quantity is `[value, unit]`; an axis-keyed list of quantities an object keyed by
//! the axis letter; an index a list of `[name, value]` pairs in index order; a path a
//! string (lossy where it is not Unicode).

use serde_json::{json, Map, Value};

use crate::groups::Grouping;
use crate::present::View;
use crate::spatial::{Child, Collection};
use crate::{Endpoint, File, ImageInfo, Metadata, Quantity, Result, Transform, Transformation};

fn path(p: &std::path::Path) -> Value {
    Value::from(p.to_string_lossy().into_owned())
}

/// `[value, unit]`, or null.
pub fn quantity(q: &Option<Quantity>) -> Value {
    q.map_or(Value::Null, |v| json!([v.value, v.unit]))
}

/// `{axis: [value, unit]}` in the list's order.
pub fn quantities(q: &[(char, Quantity)]) -> Value {
    Value::Object(q.iter().map(|(a, v)| (a.to_string(), json!([v.value, v.unit]))).collect())
}

/// `[[name, value], ...]`.
pub fn index(index: &[(&str, i64)]) -> Value {
    Value::Array(index.iter().map(|(k, v)| json!([k, v])).collect())
}

/// An image as listed: name, index, axes (samples folded into c), native axes, samples,
/// dtype, levels (each `{"shape", "tile"}`), role, own name, main scan, label,
/// attachment, and why it cannot be read (null when it can).
pub fn image_info(im: &ImageInfo) -> Value {
    json!({
        "name": im.name, "index": index(&im.index), "axes": im.axes, "native_axes": im.native_axes,
        "samples": im.samples, "dtype": im.dtype.name(),
        "levels": im.levels.iter().map(|l| json!({"shape": l.shape, "tile": [l.tile.0, l.tile.1]})).collect::<Vec<_>>(),
        "role": im.role, "own_name": im.own_name, "main_scan": im.main_scan, "label": im.label,
        "attachment": im.attachment, "unreadable": im.unreadable,
    })
}

/// Metadata whole: pixel sizes, position, its coordinate system's id (in `file`),
/// stage position, index values, channels (name, color, emission, excitation), and
/// what reading it warned about (`[category, text]`).
pub fn metadata(file: &File, md: &Metadata) -> Value {
    json!({
        "pixel_sizes": quantities(&md.pixel_sizes),
        "position": quantities(&md.position),
        "coordinate_system": file.coordinate_system_of(md).map(|s| s.id.clone()),
        "stage_position": quantities(&md.stage_position),
        "index_values": Value::Object(md.index_values.iter()
            .map(|(k, v)| (k.to_string(), json!([v.value, v.unit]))).collect::<Map<_, _>>()),
        "channels": md.channels.iter().map(|c| json!({
            "name": c.name, "color": c.color, "emission": quantity(&c.emission), "excitation": quantity(&c.excitation),
        })).collect::<Vec<_>>(),
        "warnings": md.warnings.iter().map(|w| json!([w.category.python_name(), w.text])).collect::<Vec<_>>(),
        "extra": Value::Object(md.extra.iter().map(|(k, v)| (k.clone(), model_value(v))).collect::<Map<_, _>>()),
    })
}

/// [`metadata`] of image `image` as `view` presents it: a view with a lambda scan's `l`
/// axis also lists `"band_values"`, the wavelength of each band in band order (null where
/// a band has none), which Python gives as `metadata.index_values["emission"]`.
pub fn view_metadata(file: &File, image: usize, view: &View, md: &Metadata) -> Result<Value> {
    let mut out = metadata(file, md);
    if view.lambda_axis {
        out["band_values"] = Value::Array(file.band_values(image)?.iter().map(quantity).collect());
    }
    Ok(out)
}

/// A format's own metadata value (`model::Value`) as JSON.
fn model_value(v: &micro_reader_formats::model::Value) -> Value {
    use micro_reader_formats::model::Value as V;
    match v {
        V::Text(s) => json!(s),
        V::Int(i) => json!(i),
        V::Float(f) => json!(f),
        V::Bool(b) => json!(b),
        V::List(items) => Value::Array(items.iter().map(model_value).collect()),
    }
}

/// A collection: name, kind, index, children (a collection, or `{"image": k}`).
pub fn collection(c: &Collection) -> Value {
    json!({
        "name": c.name, "kind": c.kind, "index": c.index,
        "children": c.children.iter().map(|ch| match ch {
            Child::Collection(sub) => collection(sub),
            Child::Image(k) => json!({"image": k}),
        }).collect::<Vec<_>>(),
    })
}

/// The file: format, path, opened, backend, warnings, coordinate systems,
/// transformations, plates (their wells), the collection tree (null when it cannot be
/// made), member and side files.
pub fn file(file: &File) -> Value {
    json!({
        "format": file.format(),
        "path": path(file.path()),
        "opened": path(file.opened()),
        "backend": file.backend(),
        // [category, text]: the category as micro-reader's Python warning class
        "warnings": file.warnings().iter().map(|w| json!([w.category.python_name(), w.text])).collect::<Vec<_>>(),
        "coordinate_systems": file.coordinate_systems().iter().map(|s| json!({
            "id": s.id, "name": s.name, "estimated": s.estimated,
        })).collect::<Vec<_>>(),
        "transformations": transformations(file, &file.coordinate_transformations()),
        "plates": file.plates().iter().enumerate().map(|(p, plate)| json!({
            "name": plate.name, "row_names": plate.row_names, "column_names": plate.column_names,
            "acquisitions": plate.acquisitions.iter().map(|a| json!({"id": a.id, "name": a.name})).collect::<Vec<_>>(),
            "wells": plate.wells.iter().enumerate().map(|(w, well)| json!({
                "name": well.name, "row": well.row, "column": well.column,
                // the fields that hold images: [field number, [image, ...]]
                "fields": file.well_fields(p, w),
            })).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "index_range": file.index_range(),
        "collection": file.collection().map_or(Value::Null, |c| collection(&c)),
        "member_files": file.member_files().iter().map(|p| path(p)).collect::<Vec<_>>(),
        "side_files": file.side_files().iter().map(|p| path(p)).collect::<Vec<_>>(),
    })
}

/// Transformations: type, input and output (an image with its key, or a system id),
/// params (translation or affine).
pub fn transformations(file: &File, list: &[Transformation]) -> Value {
    Value::Array(list.iter().map(|t| {
        let end = |e: &Endpoint| match *e {
            Endpoint::System(s) => json!({"system": file.coordinate_systems()[s].id}),
            Endpoint::Image(k) => json!({"image": k, "key": index(&file.image_key(k).unwrap_or_default())}),
        };
        let params = match &t.transform {
            Transform::Translation(v) => json!({"translation": v}),
            Transform::Affine(rows) => json!({"affine": rows}),
        };
        json!({"type": t.kind(), "input": end(&t.input), "output": end(&t.output), "params": params})
    }).collect())
}

/// What the format says of an image level beyond the common model, each key only
/// where the format has it: "origin" [y, x], "zoom", "sample_order" (letters, or null),
/// "palette" ([colours as bytes, bytes per colour], or null).
pub fn image_facts(f: &crate::ImageFacts) -> Value {
    let mut out = Map::new();
    if let Some((y, x)) = f.origin {
        out.insert("origin".into(), json!([y, x]));
    }
    if let Some(z) = f.zoom {
        out.insert("zoom".into(), json!(z));
    }
    if let Some(order) = &f.sample_order {
        out.insert("sample_order".into(),
                   json!(order.as_ref().map(|o| o.iter().map(|c| c.to_string()).collect::<Vec<_>>())));
    }
    if let Some(palette) = &f.palette {
        out.insert("palette".into(), json!(palette.as_ref().map(|(bytes, cols)| json!([bytes, cols]))));
    }
    if let Some(position) = &f.tile_position {
        out.insert("tile_position".into(), json!(position.map(|(a, b, c, d)| json!([a, b, c, d]))));
    }
    if let Some(tiles) = &f.tiles {
        out.insert("tiles".into(), Value::Array(tiles.iter().map(|t| {
            let index: Map<String, Value> = t.index.iter().map(|&(k, v)| (k.to_string(), json!(v))).collect();
            json!([index, t.y, t.x])
        }).collect()));
    }
    Value::Object(out)
}

/// What the format says of the file beyond the common model: "damage" (absent: the
/// format is not checked for damage; {}: a sound file; else the report), "link_files".
pub fn file_facts(f: &crate::FileFacts) -> Value {
    let mut out = Map::new();
    if let Some(damage) = &f.damage {
        out.insert("damage".into(), match damage {
            None => json!({}),
            Some(d) => json!({
                "first_bad_offset": d.first_bad_offset, "misplaced": d.misplaced, "recovered": d.recovered,
                "unrecoverable": d.unrecoverable, "shifts": d.shifts, "series_affected": d.series_affected,
                "series_unreadable": d.series_unreadable,
            }),
        });
    }
    if let Some(links) = &f.link_files {
        out.insert("link_files".into(), links.iter().map(|p| path(p)).collect::<Vec<_>>().into());
    }
    if let Some(c) = &f.companion {
        out.insert("companion".into(), json!(c));
    }
    Value::Object(out)
}

/// Every image as listed ([`image_info`]).
pub fn images(file: &File) -> Value {
    Value::Array(file.images().iter().map(image_info).collect())
}

/// A view: axes, each level's shape, samples, whether samples are folded, bands,
/// whether they lie along `l`, whether the image is as stored, and its band values.
pub fn view(file: &File, image: usize, v: &View) -> Result<Value> {
    Ok(json!({
        "axes": v.axes, "shapes": v.shapes, "samples": v.samples, "fold": v.fold, "bands": v.bands,
        "lambda_axis": v.lambda_axis, "as_stored": v.as_stored,
        // per level: the read unit over `axes` (null: none declared)
        "units": file.view_units(image, v)?,
        "band_values": if v.lambda_axis {
            file.band_values(image)?.iter().map(quantity).collect::<Vec<_>>()
        } else { Vec::new() },
    }))
}

/// A part's view: axes, each level's shape, samples, whether samples are folded,
/// whether it is as stored.
pub fn part_view(v: &View) -> Value {
    json!({"axes": v.axes, "shapes": v.shapes, "samples": v.samples, "fold": v.fold, "as_stored": v.as_stored})
}

/// A grouping: groups (kind, main, expected, format, parts, members, notes), singles,
/// warnings.
pub fn grouping(g: &Grouping) -> Value {
    json!({
        "groups": g.groups.iter().map(|x| json!({
            "kind": x.kind.name(),
            "main": x.main.as_deref().map(path),
            "expected": path(&x.expected),
            "format": x.format,
            "parts": x.parts.iter().map(|p| path(p)).collect::<Vec<_>>(),
            "members": x.members.iter().map(|p| path(p)).collect::<Vec<_>>(),
            "notes": x.notes,
        })).collect::<Vec<_>>(),
        "singles": g.singles.iter().map(|p| path(p)).collect::<Vec<_>>(),
        "warnings": g.warnings,
    })
}
