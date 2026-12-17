//! A CZI file's metadata (Workplan RP1, stage 3), as micro-reader's Python module
//! `_czi_metadata.py` reads it: the XML metadata segment (`ZISRAWMETADATA`) and the
//! `Tags` of a subblock's own metadata.
//!
//! - Pixel sizes: `Metadata/Scaling/Items/Distance` X / Y / Z, in metres in the
//!   file, given in its display unit (`DefaultUnitFormat`) when that names a length,
//!   micrometres otherwise; the time step from `.../T/Positions/Interval/Increment`.
//!   Without it each image measures its step (`Czi::metadata`: issue #40, point 10),
//!   else it takes the interval of the experiment's activated `TimeSeriesSetup`.
//! - Channels: `Information/Image/Dimensions/Channels/Channel` (Name, Color,
//!   wavelengths), colours missing there from `DisplaySetting/Channels`.
//! - Scenes: names, positions (`Positions/Position`, else `CenterPosition`, which a
//!   scene stitched in ZEN keeps: issue #40, point 9) and the wells they lie in; the
//!   plate from the sample holder's template.
//! - Stage position of a subblock's field of view: its `StageXPosition` /
//!   `StageYPosition` tags (micrometres); its focus: `FocusPosition` (issue #40,
//!   point 6); its time: `AcquisitionTime`.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use roxmltree::{Document, Node};

use super::structure::{parse_entry, Key, View, SUBBLOCK_MAGIC};
use crate::model::{Channel, Quantity};
use crate::text::iso_micros;
use crate::units::{color_hex, quantity, to, unit_name};

/// The XML metadata segment's text, or None (no segment, not text).
pub fn xml_text(v: &View) -> Option<String> {
    let head = read(v, 32, 80)?;
    // after major, minor, 2 reserved, 2 GUIDs, file part and the directory position
    let position = i64::from_le_bytes(head[60..68].try_into().ok()?);
    if position <= 0 {
        return None;
    }
    let seg = read(v, position as u64, 40)?;
    if seg.len() < 40 || !seg.starts_with(b"ZISRAWMETADATA") {
        return None;
    }
    let size = i32::from_le_bytes(seg[32..36].try_into().ok()?);
    if size <= 0 {
        return None;
    }
    let mut data = read(v, position as u64 + 32 + 256, size as usize)?;
    while data.last() == Some(&0) {
        data.pop();
    }
    let text = String::from_utf8(data).ok()?;
    Some(text.strip_prefix('\u{feff}').map(str::to_string).unwrap_or(text))
}

fn read(v: &View, offset: u64, n: usize) -> Option<Vec<u8>> {
    let n = n.min(v.len.saturating_sub(offset) as usize);
    let mut buf = vec![0u8; n];
    let mut done = 0;
    while done < n {
        #[cfg(windows)]
        let k = std::os::windows::fs::FileExt::seek_read(v.f, &mut buf[done..], v.base + offset + done as u64).ok()?;
        #[cfg(unix)]
        let k = std::os::unix::fs::FileExt::read_at(v.f, &mut buf[done..], v.base + offset + done as u64).ok()?;
        if k == 0 {
            break;
        }
        done += k;
    }
    buf.truncate(done);
    Some(buf)
}

/// Element children of `node` along a path of tag names (ElementTree's `findall`).
fn findall<'a, 'i>(node: Node<'a, 'i>, path: &str) -> Vec<Node<'a, 'i>> {
    let mut nodes = vec![node];
    for step in path.split('/') {
        nodes = nodes.iter()
            .flat_map(|n| n.children().filter(|c| c.is_element() && c.tag_name().name() == step))
            .collect();
    }
    nodes
}

fn find<'a, 'i>(node: Node<'a, 'i>, path: &str) -> Option<Node<'a, 'i>> {
    findall(node, path).into_iter().next()
}

/// ElementTree's `findtext`: the element's text ("" when it has none), None when absent.
fn findtext<'a>(node: Node<'a, '_>, path: &str) -> Option<&'a str> {
    find(node, path).map(|n| n.text().unwrap_or(""))
}

/// A plate: rows, columns, and per scene (row, column, well name), rows and columns from 0.
pub type PlateLayout = (i64, i64, Vec<(i64, (i64, i64, String))>);

/// The parsed XML metadata. The text is parsed once, on first use, into every fact
/// the file asks of it (its pixel sizes, scenes and plate); a channel list is kept once
/// made. Parsing per question cost a CZI of 500 scenes 17 ms per image (8.4 s).
pub struct Xml {
    text: String,
    facts: OnceLock<Facts>,
    channels: Mutex<HashMap<(usize, usize), Vec<Channel>>>,
}

/// What the XML says, read in one parse (see [`Xml`]).
struct Facts {
    pixel_sizes: Vec<(char, Quantity)>,
    scene_names: Vec<(i64, String)>,
    /// per `Index` attribute as written, the first such scene's `Positions/Position`
    scene_positions: HashMap<String, Vec<(char, Quantity)>>,
    plate_layout: Option<PlateLayout>,
    time_series_interval: Option<Quantity>,
}

impl Xml {
    pub fn read(v: &View) -> Option<Xml> {
        let text = xml_text(v)?;
        // ElementTree refuses what is no XML: so does the parse here
        Document::parse(&text).ok()?;
        Some(Xml { text, facts: OnceLock::new(), channels: Mutex::new(HashMap::new()) })
    }

    fn with<T>(&self, f: impl FnOnce(Node) -> T) -> T {
        let doc = Document::parse(&self.text).expect("parsed once already");
        f(doc.root_element())
    }

    /// The facts, read in one parse the first time they are asked for.
    fn facts(&self) -> &Facts {
        self.facts.get_or_init(|| {
            self.with(|root| Facts {
                pixel_sizes: pixel_sizes_of(root),
                scene_names: scene_names_of(root),
                scene_positions: scene_positions_of(root),
                plate_layout: plate_layout_of(root),
                time_series_interval: time_series_interval_of(root),
            })
        })
    }

    /// Pixel sizes (x, y, z) and the time step (t).
    pub fn pixel_sizes(&self) -> Vec<(char, Quantity)> {
        self.facts().pixel_sizes.clone()
    }

    /// The channels with indices `start` .. `start + n - 1` of the file.
    pub fn channels(&self, start: usize, n: usize) -> Vec<Channel> {
        if let Some(kept) = self.channels.lock().unwrap().get(&(start, n)) {
            return kept.clone();
        }
        let made = self.with(|root| channels_of(Some(root), start, n));
        self.channels.lock().unwrap().insert((start, n), made.clone());
        made
    }

    /// {scene index: name} of the scenes the XML names.
    pub fn scene_names(&self) -> Vec<(i64, String)> {
        self.facts().scene_names.clone()
    }

    /// The interval of the experiment's activated `TimeSeriesSetup` (seconds): the one
    /// set, not the one measured. Every ZEN experiment has one; a file without a time
    /// series has it `IsActivated="false"`, often with 0. `DefaultUnitFormat` is only
    /// the unit ZEN shows it in (`min` for 60).
    pub fn time_series_interval(&self) -> Option<Quantity> {
        self.facts().time_series_interval
    }

    /// The scene's stage position in the XML (micrometres): `Positions/Position`, else
    /// `CenterPosition` ("x,y").
    pub fn scene_position(&self, scene: i64) -> Vec<(char, Quantity)> {
        self.facts().scene_positions.get(&scene.to_string()).cloned().unwrap_or_default()
    }

    /// The plate the file was acquired on: (rows, columns, {scene: (row, column, name)}),
    /// rows and columns from 0; None when it is not a plate.
    pub fn plate_layout(&self) -> Option<PlateLayout> {
        self.facts().plate_layout.clone()
    }
}

/// [`Xml::pixel_sizes`] of the parsed XML at `root`.
fn pixel_sizes_of(root: Node) -> Vec<(char, Quantity)> {
    let mut out: Vec<(char, Quantity)> = Vec::new();
    for d in findall(root, "Metadata/Scaling/Items/Distance") {
        let axis = d.attribute("Id").unwrap_or("").to_lowercase();
        let a = match axis.as_str() {
            "x" => 'x',
            "y" => 'y',
            "z" => 'z',
            _ => continue,
        };
        let Some(q) = quantity(findtext(d, "Value"), Some("meter"), true, None) else { continue };
        let shown = unit_name(findtext(d, "DefaultUnitFormat"));
        let shown_q = match shown {
            Some(u) => to(q, u).unwrap_or(q),
            None => q,
        };
        let Some(q) = crate::units::quantity_of(shown_q.value, Some(shown_q.unit), true, None) else { continue };
        match out.iter_mut().find(|(b, _)| *b == a) {
            Some(slot) => slot.1 = q,
            None => out.push((a, q)),
        }
    }
    let increment = findtext(root, "Metadata/Information/Image/Dimensions/T/Positions/Interval/Increment");
    if let Some(q) = quantity(increment, Some("second"), true, None) {
        out.push(('t', q));
    }
    out
}

/// [`Xml::scene_names`] of the parsed XML at `root`.
fn scene_names_of(root: Node) -> Vec<(i64, String)> {
    let mut out = Vec::new();
    for e in findall(root, "Metadata/Information/Image/Dimensions/S/Scenes/Scene") {
        let Some(index) = e.attribute("Index").and_then(|s| s.trim().parse::<i64>().ok()) else { continue };
        let name = e.attribute("Name").unwrap_or("").trim();
        if !name.is_empty() {
            match out.iter_mut().find(|(k, _)| *k == index) {
                Some(slot) => *slot = (index, name.to_string()),
                None => out.push((index, name.to_string())),
            }
        }
    }
    out
}

/// [`Xml::time_series_interval`] of the parsed XML at `root`.
fn time_series_interval_of(root: Node) -> Option<Quantity> {
    find(root, "Metadata/Experiment")?.descendants()
        .filter(|e| e.is_element() && e.tag_name().name() == "TimeSeriesSetup")
        .filter(|e| e.attribute("IsActivated").map(|v| v.trim().eq_ignore_ascii_case("true")).unwrap_or(false))
        .find_map(|e| quantity(findtext(e, "Interval/TimeSpan/Value"), Some("second"), true, None))
}

/// Every scene's position (see [`Xml::scene_position`]) of the parsed XML at `root`, by
/// its `Index` attribute as written: the first scene of that index that has one.
fn scene_positions_of(root: Node) -> HashMap<String, Vec<(char, Quantity)>> {
    let mut out = HashMap::new();
    for e in findall(root, "Metadata/Information/Image/Dimensions/S/Scenes/Scene") {
        let Some(index) = e.attribute("Index") else { continue };
        if out.contains_key(index) {
            continue;
        }
        if let Some(p) = find(e, "Positions/Position") {
            let mut at = Vec::new();
            for (a, attr) in [('x', "X"), ('y', "Y")] {
                if let Some(q) = quantity(p.attribute(attr), Some("micrometer"), false, None) {
                    at.push((a, q));
                }
            }
            out.insert(index.to_string(), at);
            continue;
        }
        // a scene stitched in ZEN keeps its centre only (issue #40, point 9)
        let text = findtext(e, "CenterPosition").unwrap_or("");
        let parts: Vec<&str> = text.split(',').collect();
        if parts.len() == 2 {
            let at = ['x', 'y'].into_iter().zip(parts)
                .filter_map(|(a, v)| quantity(Some(v.trim()), Some("micrometer"), false, None).map(|q| (a, q)))
                .collect();
            out.insert(index.to_string(), at);
        }
    }
    out
}

/// [`Xml::plate_layout`] of the parsed XML at `root`.
fn plate_layout_of(root: Node) -> Option<PlateLayout> {
    let template = root.descendants().find(|n| n.is_element() && n.tag_name().name() == "Template"
        && n.parent().is_some_and(|p| p.is_element() && p.tag_name().name() == "SampleHolder"))?;
    let int = |t: Option<&str>| -> Option<i64> {
        let t = t.unwrap_or("").trim();
        if t.is_empty() { Some(0) } else { t.parse().ok() }
    };
    let rows = int(findtext(template, "ShapeRows"))?;
    let columns = int(findtext(template, "ShapeColumns"))?;
    if rows < 1 || columns < 1 {
        return None;
    }
    let mut scenes: Vec<(i64, (i64, i64, String))> = Vec::new();
    for e in findall(root, "Metadata/Information/Image/Dimensions/S/Scenes/Scene") {
        let shape = find(e, "Shape")?;
        let index = e.attribute("Index")?.trim().parse::<i64>().ok()?;
        let row = findtext(shape, "RowIndex")?.trim().parse::<i64>().ok()? - 1;
        let column = findtext(shape, "ColumnIndex")?.trim().parse::<i64>().ok()? - 1;
        if !(0 <= row && row < rows && 0 <= column && column < columns) {
            return None;
        }
        let name = shape.attribute("Name").filter(|s| !s.is_empty())
            .or(e.attribute("Name")).unwrap_or("").to_string();
        match scenes.iter_mut().find(|(k, _)| *k == index) {
            Some(slot) => slot.1 = (row, column, name),
            None => scenes.push((index, (row, column, name))),
        }
    }
    if scenes.is_empty() {
        return None;
    }
    Some((rows, columns, scenes))
}

/// `channels(root, c_start, n)`: the colour of a channel the XML gives none is
/// taken from the display settings, by name, by id, then by place.
pub fn channels_of(root: Option<Node>, start: usize, n: usize) -> Vec<Channel> {
    let (found, display) = match root {
        Some(r) => (findall(r, "Metadata/Information/Image/Dimensions/Channels/Channel"),
                    findall(r, "Metadata/DisplaySetting/Channels/Channel")),
        None => (Vec::new(), Vec::new()),
    };
    // display colour by Name attribute, Id attribute (None when absent), then place
    #[derive(PartialEq)]
    enum Key {
        Attr(Option<String>),
        Place(usize),
    }
    let mut display_color: Vec<(Key, Option<String>)> = Vec::new();
    let set = |k: Key, c: Option<String>, list: &mut Vec<(Key, Option<String>)>| {
        if !list.iter().any(|(x, _)| *x == k) {
            list.push((k, c));
        }
    };
    for (k, d) in display.iter().enumerate() {
        let color = color_hex(findtext(*d, "Color"));
        set(Key::Attr(d.attribute("Name").map(str::to_string)), color.clone(), &mut display_color);
        set(Key::Attr(d.attribute("Id").map(str::to_string)), color.clone(), &mut display_color);
        set(Key::Place(k), color, &mut display_color);
    }
    let get = |k: Key| display_color.iter().find(|(x, _)| *x == k).and_then(|(_, c)| c.clone());
    let mut out = Vec::new();
    for k in start..start + n.max(1) {
        let Some(c) = found.get(k) else {
            out.push(Channel::default());
            continue;
        };
        let name = c.attribute("Name").filter(|s| !s.is_empty()).map(str::to_string);
        let mut color = color_hex(findtext(*c, "Color"));
        if color.is_none() {
            color = get(Key::Attr(name.clone())).or_else(|| get(Key::Attr(c.attribute("Id").map(str::to_string))));
            if color.is_none() && display.len() == found.len() {
                color = get(Key::Place(k));
            }
        }
        out.push(Channel {
            name, color,
            emission: quantity(findtext(*c, "EmissionWavelength"), Some("nanometer"), true, None),
            excitation: quantity(findtext(*c, "ExcitationWavelength"), Some("nanometer"), true, None),
            extra: Vec::new(),
        });
    }
    out
}

/// The `Tags` of the subblock segment at `position`, (tag, text) in order, when the
/// entry stored in its header is `key`; None when no subblock starts there or it is
/// another one (a damaged directory: `Czi::tags` then looks where it really is). The
/// entry is checked in the same read that finds the tags, as `checked_data_range` does
/// for the pixels: a large file is only checked on a sample at open.
pub fn subblock_tags(v: &View, position: i64, key: &Key) -> Option<Vec<(String, String)>> {
    if position < 0 {
        return None;
    }
    let head = read(v, position as u64, 32 + 16 + 32 + 20 * 16)?;
    if head.len() < 80 || &head[..16] != SUBBLOCK_MAGIC {
        return None;
    }
    if parse_entry(&head, 32 + 16).ok().map(|(e, _)| e.key).as_ref() != Some(key) {
        return None;
    }
    Some(tags_after(v, position, &head))
}

/// The `Tags` of the subblock segment at `position`, whose header starts `head`.
fn tags_after(v: &View, position: i64, head: &[u8]) -> Vec<(String, String)> {
    let metadata_size = i32::from_le_bytes(head[32..36].try_into().unwrap());
    let ndims = i32::from_le_bytes(head[76..80].try_into().unwrap()) as i64;
    if metadata_size <= 0 {
        return Vec::new();
    }
    let at = position as u64 + 32 + 16 + 240.max(32 + 20 * ndims) as u64;
    let Some(mut data) = read(v, at, metadata_size as usize) else { return Vec::new() };
    while data.last() == Some(&0) {
        data.pop();
    }
    let Ok(text) = String::from_utf8(data) else { return Vec::new() };
    let Ok(doc) = Document::parse(&text) else { return Vec::new() };
    let Some(tags) = find(doc.root_element(), "Tags") else { return Vec::new() };
    tags.children().filter(|c| c.is_element())
        .map(|c| (c.tag_name().name().to_string(), c.text().unwrap_or("").trim().to_string()))
        .collect()
}

/// The time (microseconds since 1970) a subblock's tags record it was taken at:
/// `AcquisitionTime`, the last of a repeated tag.
pub fn time_from_tags(tags: &[(String, String)]) -> Option<i64> {
    tags.iter().rev().find(|(k, _)| k == "AcquisitionTime").and_then(|(_, v)| iso_micros(v))
}

/// The focus (micrometres) a subblock's tags record: `FocusPosition`, the last of a
/// repeated tag.
pub fn focus_from_tags(tags: &[(String, String)]) -> Option<Quantity> {
    let text = tags.iter().rev().find(|(k, _)| k == "FocusPosition").map(|(_, v)| v.as_str());
    quantity(text, Some("micrometer"), false, None)
}

/// The stage position (micrometres) a subblock's tags record for its field's centre.
pub fn position_from_tags(tags: &[(String, String)]) -> Vec<(char, Quantity)> {
    let mut out = Vec::new();
    for (a, tag) in [('x', "StageXPosition"), ('y', "StageYPosition")] {
        // the last of a repeated tag, as a dict built from them keeps it
        let text = tags.iter().rev().find(|(k, _)| k == tag).map(|(_, v)| v.as_str());
        if let Some(q) = quantity(text, Some("micrometer"), false, None) {
            out.push((a, q));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const XML: &str = r#"<ImageDocument><Metadata>
      <Scaling><Items>
        <Distance Id="X"><Value>3.25e-07</Value><DefaultUnitFormat>µm</DefaultUnitFormat></Distance>
        <Distance Id="Y"><Value>3.25e-07</Value></Distance>
      </Items></Scaling>
      <Information><Image><Dimensions>
        <Channels>
          <Channel Id="Channel:0" Name="DAPI"><Color>#FF0000FF</Color></Channel>
          <Channel Id="Channel:1" Name="GFP"/>
        </Channels>
        <S><Scenes>
          <Scene Index="0" Name="A1"><Positions><Position X="10.5" Y="-3"/></Positions></Scene>
          <Scene Index="1" Name="A2"/>
          <Scene Index="1"><Positions><Position X="7" Y="8"/></Positions></Scene>
          <Scene Index="1"><Positions><Position X="99" Y="99"/></Positions></Scene>
          <Scene Index=" 2" Name="B1"><Positions><Position X="1" Y="2"/></Positions></Scene>
          <Scene Index="3" Name="stitched"><CenterPosition>4.5,6</CenterPosition></Scene>
          <Scene Index="4"><CenterPosition>none</CenterPosition></Scene>
        </Scenes></S>
      </Dimensions></Image></Information>
      <Experiment><ExperimentBlocks><AcquisitionBlock>
        <TimeSeriesSetup IsActivated="false"><Interval><TimeSpan><Value>0</Value></TimeSpan></Interval></TimeSeriesSetup>
        <TimeSeriesSetup IsActivated="true"><Interval><TimeSpan><Value>60</Value></TimeSpan></Interval></TimeSeriesSetup>
      </AcquisitionBlock></ExperimentBlocks></Experiment>
      <DisplaySetting><Channels>
        <Channel Name="GFP"><Color>#FF00FF00</Color></Channel>
      </Channels></DisplaySetting>
    </Metadata></ImageDocument>"#;

    fn xml() -> Xml {
        Xml { text: XML.to_string(), facts: OnceLock::new(), channels: Mutex::new(HashMap::new()) }
    }

    /// The answers from one parse are those of parsing the text per question (the
    /// first scene of an index that has a position; an index matched as written).
    #[test]
    fn one_parse_answers_as_a_parse_per_question() {
        let x = xml();
        for _ in 0..2 {
            assert_eq!(x.pixel_sizes(), x.with(pixel_sizes_of));
            assert_eq!(x.scene_names(), x.with(scene_names_of));
            assert_eq!(x.plate_layout(), x.with(plate_layout_of));
            assert_eq!(x.time_series_interval(), x.with(time_series_interval_of));
            for (start, n) in [(0, 2), (1, 1), (0, 3)] {
                // Channel has no PartialEq: compared as written out
                let (got, want) = (x.channels(start, n), x.with(|r| channels_of(Some(r), start, n)));
                assert_eq!(format!("{got:?}"), format!("{want:?}"));
            }
        }
        assert_eq!(x.pixel_sizes().len(), 2);
        let at = |s: i64| x.scene_position(s).iter().map(|(a, q)| (*a, q.value)).collect::<Vec<_>>();
        assert_eq!(at(0), vec![('x', 10.5), ('y', -3.0)]);
        assert_eq!(at(1), vec![('x', 7.0), ('y', 8.0)]);
        assert!(at(2).is_empty());
        // a stitched scene: its centre
        assert_eq!(at(3), vec![('x', 4.5), ('y', 6.0)]);
        assert!(at(4).is_empty());
        assert!(at(5).is_empty());
        assert_eq!(x.time_series_interval().map(|q| q.value), Some(60.0));
    }
}
