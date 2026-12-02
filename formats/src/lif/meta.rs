//! What micro-reader's Leica metadata reads of an image element (backends/
//! _lif_metadata.py, `facts`): the attribute strings as the file writes them, taken
//! with ElementTree's paths (`find`, `findall`, `iter`, `findtext`). The logic that
//! turns them into pixel sizes, channels, positions and coordinate systems is the
//! Python backend's, shared by both routes, so this module only has to take the same
//! strings from the same elements.

/// One `Option<String>` per attribute, None when the element does not have it.
pub type Attrs<const N: usize> = [Option<String>; N];

#[derive(Debug, Clone, PartialEq)]
pub struct Setting {
    /// `ATLCameraSettingDefinition` (else `ATLConfocalSettingDefinition`)
    pub camera: bool,
    pub serial: Option<String>,
    /// StagePosX, StagePosY
    pub stage: Attrs<2>,
    /// Active, LUT, UserDefName, FluoCubeName, ContrastingMethodName, EmissionWavelength
    pub infos: Vec<Attrs<6>>,
    /// Channel, DyeName
    pub bands: Vec<Attrs<2>>,
    /// IsActive, DyeName, Channel, Name
    pub detectors: Vec<Attrs<4>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TileInfo {
    /// SwapXY, FlipX, FlipY
    pub flags: Attrs<3>,
    /// FieldX, FieldY, PosX, PosY of each Tile
    pub tiles: Vec<Attrs<4>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Facts {
    /// DimID, NumberOfElements, Length, Unit, Origin of each DimensionDescription
    pub dims: Vec<Attrs<5>>,
    /// LUTName of each ChannelDescription
    pub luts: Vec<Option<String>>,
    pub setting: Option<Setting>,
    /// the first TileScanInfo attachment
    pub tile_info: Option<TileInfo>,
    /// the Tile entries of every TileScanInfo attachment
    pub all_tiles: Vec<Attrs<4>>,
    pub unique_id: Option<String>,
    /// `findtext("Data/Image/TimeStampList")`: None without the element, "" without text
    pub timestamps: Option<String>,
    /// whether the element has Data/Image/ImageDescription
    pub described: bool,
}

/// One step of an ElementTree path: a tag, and an attribute it must have
/// (`Attachment[@Name='TileScanInfo']`).
fn step(part: &str) -> (&str, Option<(&str, &str)>) {
    if let Some((tag, rest)) = part.split_once("[@") {
        if let Some((k, v)) = rest.strip_suffix("']").and_then(|r| r.split_once("='")) {
            return (tag, Some((k, v)));
        }
    }
    (part, None)
}

fn matches(n: roxmltree::Node, tag: &str, attr: Option<(&str, &str)>) -> bool {
    n.is_element() && n.tag_name().name() == tag && attr.is_none_or(|(k, v)| n.attribute(k) == Some(v))
}

/// ElementTree's `findall(path)`: every element of the path, in document order.
pub fn findall<'a, 'i>(n: roxmltree::Node<'a, 'i>, path: &str) -> Vec<roxmltree::Node<'a, 'i>> {
    let mut cur = vec![n];
    for part in path.split('/') {
        let (tag, attr) = step(part);
        cur = cur.into_iter().flat_map(|c| c.children().filter(move |x| matches(*x, tag, attr))).collect();
        if cur.is_empty() {
            break;
        }
    }
    cur
}

/// ElementTree's `find(path)`: the first element of the path.
pub fn find<'a, 'i>(n: roxmltree::Node<'a, 'i>, path: &str) -> Option<roxmltree::Node<'a, 'i>> {
    findall(n, path).into_iter().next()
}

/// ElementTree's `iter(tag)`: the element and its descendants with that tag.
fn iter<'a, 'i>(n: roxmltree::Node<'a, 'i>, tag: &'a str) -> impl Iterator<Item = roxmltree::Node<'a, 'i>> {
    n.descendants().filter(move |x| x.is_element() && x.tag_name().name() == tag)
}

/// ElementTree's `.text`: the text before the element's first child element (the
/// parser drops comments and processing instructions, so text around them joins).
fn text(n: roxmltree::Node) -> Option<String> {
    let mut out: Option<String> = None;
    for c in n.children() {
        if c.is_element() {
            break;
        }
        if let Some(t) = c.is_text().then(|| c.text()).flatten() {
            out.get_or_insert_with(String::new).push_str(t);
        }
    }
    out
}

fn attrs<const N: usize>(n: roxmltree::Node, keys: [&str; N]) -> Attrs<N> {
    keys.map(|k| n.attribute(k).map(str::to_string))
}

/// `_setting_element`: the image's hardware setting, confocal first.
fn setting_element<'a, 'i>(element: roxmltree::Node<'a, 'i>) -> Option<roxmltree::Node<'a, 'i>> {
    for tag in ["ATLConfocalSettingDefinition", "ATLCameraSettingDefinition"] {
        let found = find(element, &format!("Data/Image/Attachment[@Name='HardwareSetting']/{tag}"))
            .or_else(|| iter(element, tag).next());
        if found.is_some() {
            return found;
        }
    }
    None
}

const TILE_KEYS: [&str; 4] = ["FieldX", "FieldY", "PosX", "PosY"];

/// `facts(element)`.
pub fn facts(element: roxmltree::Node) -> Facts {
    let desc = find(element, "Data/Image/ImageDescription");
    let dims = desc.map(|d| findall(d, "Dimensions/DimensionDescription").into_iter()
        .map(|x| attrs(x, ["DimID", "NumberOfElements", "Length", "Unit", "Origin"])).collect())
        .unwrap_or_default();
    let luts = desc.map(|d| findall(d, "Channels/ChannelDescription").into_iter()
        .map(|c| c.attribute("LUTName").map(str::to_string)).collect())
        .unwrap_or_default();
    let setting = setting_element(element).map(|s| Setting {
        camera: s.tag_name().name() == "ATLCameraSettingDefinition",
        serial: s.attribute("SystemSerialNumber").map(str::to_string),
        stage: attrs(s, ["StagePosX", "StagePosY"]),
        infos: iter(s, "WideFieldChannelInfo").map(|w| attrs(w, ["Active", "LUT", "UserDefName", "FluoCubeName",
                                                                   "ContrastingMethodName", "EmissionWavelength"])).collect(),
        bands: iter(s, "MultiBand").map(|b| attrs(b, ["Channel", "DyeName"])).collect(),
        detectors: iter(s, "Detector").map(|d| attrs(d, ["IsActive", "DyeName", "Channel", "Name"])).collect(),
    });
    let tile_info = find(element, "Data/Image/Attachment[@Name='TileScanInfo']").map(|i| TileInfo {
        flags: attrs(i, ["SwapXY", "FlipX", "FlipY"]),
        tiles: findall(i, "Tile").into_iter().map(|t| attrs(t, TILE_KEYS)).collect(),
    });
    let all_tiles = findall(element, "Data/Image/Attachment[@Name='TileScanInfo']/Tile").into_iter()
        .map(|t| attrs(t, TILE_KEYS)).collect();
    Facts {
        dims, luts, setting, tile_info, all_tiles,
        unique_id: element.attribute("UniqueID").map(str::to_string),
        timestamps: find(element, "Data/Image/TimeStampList").map(|t| text(t).unwrap_or_default()),
        described: desc.is_some(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facts_as_elementtree_takes_them() {
        let xml = r#"<Element Name="a" UniqueID="u1"><Data><Image>
            <ImageDescription><Channels><ChannelDescription LUTName="Green"/></Channels>
            <Dimensions><DimensionDescription DimID="1" NumberOfElements="4" Length="3e-6" Unit="m"/></Dimensions>
            </ImageDescription>
            <Attachment Name="HardwareSetting"><ATLConfocalSettingDefinition SystemSerialNumber="S1" StagePosX="0.01">
              <Detector IsActive="1" Name="HyD 1" Channel="1"/></ATLConfocalSettingDefinition></Attachment>
            <Attachment Name="TileScanInfo" FlipX="0"><Tile FieldX="0" PosX="1"/></Attachment>
            <TimeStampList>1D2 <!-- c --> 1D3</TimeStampList>
        </Image></Data></Element>"#;
        let doc = roxmltree::Document::parse(xml).unwrap();
        let f = facts(doc.root_element());
        assert_eq!(f.dims[0][0].as_deref(), Some("1"));
        assert_eq!(f.luts, vec![Some("Green".to_string())]);
        let s = f.setting.unwrap();
        assert!(!s.camera);
        assert_eq!(s.stage[0].as_deref(), Some("0.01"));
        assert_eq!(s.detectors.len(), 1);
        assert_eq!(f.tile_info.unwrap().tiles.len(), 1);
        assert_eq!(f.timestamps.as_deref(), Some("1D2  1D3"));
        assert!(f.described);
    }
}
