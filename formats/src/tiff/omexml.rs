//! What micro-reader reads of an OME-XML document for its image metadata
//! (Workplan MR25, stage 4; the OME-XML parser RP5's plates will share): per
//! `Image`, the pages its `TiffData` elements place, its annotation references and
//! the parts of `Pixels` the metadata comes from (pixel sizes and time increment,
//! channels, the first plane's position and each timepoint's, the planes' time stamps); and the Modulo
//! descriptions of the `XMLAnnotation` elements.
//!
//! As micro-reader's Python reader (backends/_tiff_metadata.py, on ElementTree)
//! reads them, with Python's `int()` for the indices. Where that reader would raise
//! (an index `int()` refuses), `summary` returns an error, and the Python reader
//! reads the document itself, so its result (or error) stays the same.

use roxmltree::{Document, Node};

use super::meta::py_int;

/// The attributes micro-reader reads of each element, by element.
const PIXELS_ATTRS: [&str; 8] = ["PhysicalSizeX", "PhysicalSizeXUnit", "PhysicalSizeY", "PhysicalSizeYUnit",
                                 "PhysicalSizeZ", "PhysicalSizeZUnit", "TimeIncrement", "TimeIncrementUnit"];
const CHANNEL_ATTRS: [&str; 6] = ["Name", "Color", "EmissionWavelength", "EmissionWavelengthUnit",
                                  "ExcitationWavelength", "ExcitationWavelengthUnit"];
const PLANE_ATTRS: [&str; 4] = ["PositionX", "PositionXUnit", "PositionY", "PositionYUnit"];
const ALONG_ATTRS: [&str; 4] = ["Type", "Start", "Step", "Unit"];
const IMAGE_ATTRS: [&str; 2] = ["ID", "Name"];

/// Attribute name -> value, for the names asked for that the element has.
pub type Attrs = Vec<(&'static str, String)>;

fn attrs(n: &Node, names: &[&'static str]) -> Attrs {
    names.iter().filter_map(|&k| n.attribute(k).map(|v| (k, v.to_string()))).collect()
}

fn local<'a>(n: &Node<'a, '_>) -> &'a str {
    n.tag_name().name()
}

fn children<'a, 'input>(n: &Node<'a, 'input>, name: &'static str) -> impl Iterator<Item = Node<'a, 'input>> {
    n.children().filter(move |c| c.is_element() && local(c) == name)
}

/// `int(element.get(name, 0))`: Err when Python's int() refuses the value.
fn index(n: &Node, name: &str) -> Result<i64, String> {
    match n.attribute(name) {
        None => Ok(0),
        Some(v) => py_int(v).ok_or_else(|| format!("{name}={v:?} is not an integer")),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct OmePixels {
    pub attrs: Attrs,
    pub channels: Vec<Attrs>,
    /// the first plane by (TheT, TheZ, TheC), the first of equals: its position
    pub first_plane: Option<Attrs>,
    /// (TheT, its first plane by (TheZ, TheC), the first of equals: its position), by
    /// TheT; only when the planes list more than one TheT
    pub timepoints: Vec<(i64, Attrs)>,
    /// (TheT, DeltaT, DeltaTUnit) of the planes at TheZ = TheC = 0 with a DeltaT, in order
    pub stamps: Vec<(i64, String, Option<String>)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OmeImage {
    /// its ID and Name
    pub attrs: Attrs,
    /// (FileName of the TiffData's UUID, None without one) -> the IFDs where its
    /// TiffData elements start, in document order; groups in first-seen order
    pub starts: Vec<(Option<String>, Vec<i64>)>,
    /// the IDs of its AnnotationRef children (None: no ID)
    pub refs: Vec<Option<String>>,
    pub pixels: Option<OmePixels>,
    /// the position of the plate's WellSample whose ImageRef names this Image (Harmony's
    /// stitched images: their only position), None when no WellSample names it
    pub well_sample: Option<Attrs>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OmeSummary {
    /// the root's Image children, in order
    pub images: Vec<OmeImage>,
    /// XMLAnnotation ID -> the attributes of its ModuloAlong* elements (a later
    /// annotation with the same ID replaces an earlier one)
    pub annotations: Vec<(Option<String>, Vec<Attrs>)>,
}

/// The summary of `xml`. Err: the XML does not parse here, or the Python reader
/// would raise on it; that reader then reads it.
pub fn summary(xml: &str) -> Result<OmeSummary, String> {
    let doc = Document::parse(xml).map_err(|e| e.to_string())?;
    let root = doc.root_element();
    // Image ID -> its WellSample's position (the first WellSample naming it)
    let mut well_samples: std::collections::HashMap<&str, Attrs> = std::collections::HashMap::new();
    for ws in root.descendants().filter(|n| n.is_element() && local(n) == "WellSample") {
        if let Some(id) = children(&ws, "ImageRef").next().and_then(|r| r.attribute("ID")) {
            well_samples.entry(id).or_insert_with(|| attrs(&ws, &PLANE_ATTRS));
        }
    }
    let mut images = Vec::new();
    for element in root.children().filter(|n| n.is_element() && local(n) == "Image") {
        let mut starts: Vec<(Option<String>, Vec<i64>)> = Vec::new();
        let pixels_el = children(&element, "Pixels").next();
        if let Some(p) = pixels_el {
            for data in children(&p, "TiffData") {
                let name = children(&data, "UUID").next().and_then(|u| u.attribute("FileName")).map(str::to_string);
                let ifd = index(&data, "IFD")?;
                match starts.iter_mut().find(|(n, _)| *n == name) {
                    Some((_, list)) => list.push(ifd),
                    None => starts.push((name, vec![ifd])),
                }
            }
        }
        let refs = element.children().filter(|n| n.is_element() && local(n) == "AnnotationRef")
            .map(|n| n.attribute("ID").map(str::to_string)).collect();
        let pixels = match pixels_el {
            None => None,
            Some(p) => {
                let channels = children(&p, "Channel").map(|c| attrs(&c, &CHANNEL_ATTRS)).collect();
                let mut first: Option<((i64, i64, i64), Node)> = None;
                let mut per_t: std::collections::BTreeMap<i64, ((i64, i64), Node)> = std::collections::BTreeMap::new();
                let mut stamps = Vec::new();
                for plane in children(&p, "Plane") {
                    let key = (index(&plane, "TheT")?, index(&plane, "TheZ")?, index(&plane, "TheC")?);
                    if first.as_ref().is_none_or(|(k, _)| key < *k) {
                        first = Some((key, plane));
                    }
                    let at = (key.1, key.2);
                    match per_t.get(&key.0) {
                        Some((k, _)) if *k <= at => {}
                        _ => { per_t.insert(key.0, (at, plane)); }
                    }
                    if key.1 == 0 && key.2 == 0 {
                        if let Some(dt) = plane.attribute("DeltaT").filter(|v| !v.is_empty()) {
                            stamps.push((key.0, dt.to_string(), plane.attribute("DeltaTUnit").map(str::to_string)));
                        }
                    }
                }
                Some(OmePixels {
                    attrs: attrs(&p, &PIXELS_ATTRS), channels,
                    first_plane: first.map(|(_, n)| attrs(&n, &PLANE_ATTRS)), stamps,
                    timepoints: if per_t.len() < 2 { Vec::new() } else {
                        per_t.into_iter().map(|(t, (_, n))| (t, attrs(&n, &PLANE_ATTRS))).collect()
                    },
                })
            }
        };
        let well_sample = element.attribute("ID").and_then(|id| well_samples.get(id)).cloned();
        images.push(OmeImage { attrs: attrs(&element, &IMAGE_ATTRS), starts, refs, pixels, well_sample });
    }
    let mut annotations: Vec<(Option<String>, Vec<Attrs>)> = Vec::new();
    for a in root.descendants().filter(|n| n.is_element() && local(n) == "XMLAnnotation") {
        let id = a.attribute("ID").map(str::to_string);
        let along = a.descendants().filter(|n| n.is_element() && local(n).starts_with("ModuloAlong"))
            .map(|n| attrs(&n, &ALONG_ATTRS)).collect();
        match annotations.iter_mut().find(|(k, _)| *k == id) {
            Some((_, v)) => *v = along,
            None => annotations.push((id, along)),
        }
    }
    Ok(OmeSummary { images, annotations })
}

#[cfg(test)]
mod tests {
    use super::*;

    const XML: &str = r#"<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
      <Image ID="Image:0" Name="a">
        <AnnotationRef ID="Annotation:0"/>
        <Pixels DimensionOrder="XYZCT" PhysicalSizeX="0.5" PhysicalSizeXUnit="nm" SizeT="2" SizeZ="2" SizeC="1" SizeX="4" SizeY="4" Type="uint8">
          <Channel ID="Channel:0:0" Name="DAPI" Color="-1"/>
          <TiffData IFD="0" PlaneCount="2"><UUID FileName="a.ome.tif">urn:uuid:1</UUID></TiffData>
          <TiffData IFD=" 2 "/>
          <Plane TheT="1" TheZ="0" TheC="0" DeltaT="2.5" PositionX="7"/>
          <Plane TheT="0" TheZ="1" TheC="0" DeltaT="1"/>
          <Plane TheT="0" TheZ="0" TheC="0" DeltaT="0.5" DeltaTUnit="s" PositionX="3"/>
        </Pixels>
      </Image>
      <StructuredAnnotations>
        <XMLAnnotation ID="Annotation:0"><Value><Modulo><ModuloAlongC Type="lambda" Start="500" Step="10" Unit="nm"/></Modulo></Value></XMLAnnotation>
      </StructuredAnnotations>
    </OME>"#;

    #[test]
    fn reads_what_the_metadata_needs() {
        let s = summary(XML).unwrap();
        let im = &s.images[0];
        assert_eq!(im.starts, vec![(Some("a.ome.tif".into()), vec![0]), (None, vec![2])]);
        assert_eq!(im.refs, vec![Some("Annotation:0".to_string())]);
        let p = im.pixels.as_ref().unwrap();
        assert_eq!(p.attrs, vec![("PhysicalSizeX", "0.5".into()), ("PhysicalSizeXUnit", "nm".into())]);
        assert_eq!(p.first_plane, Some(vec![("PositionX", "3".to_string())]));
        assert_eq!(p.timepoints, vec![(0, vec![("PositionX", "3".to_string())]), (1, vec![("PositionX", "7".to_string())])]);
        assert_eq!(p.stamps, vec![(1, "2.5".into(), None), (0, "0.5".into(), Some("s".into()))]);
        assert_eq!(s.annotations[0].1[0][0], ("Type", "lambda".to_string()));
        assert_eq!(im.well_sample, None);
    }

    #[test]
    fn reads_the_well_sample_that_names_an_image() {
        let xml = XML.replace("<StructuredAnnotations>", r#"<Plate ID="Plate:0"><Well ID="Well:0" Row="5" Column="4">
            <WellSample ID="WellSample:0:2" Index="2" PositionX="1281.693" PositionXUnit="µm" PositionY="0" PositionYUnit="µm">
            <ImageRef ID="Image:0"/></WellSample></Well></Plate><StructuredAnnotations>"#);
        let s = summary(&xml).unwrap();
        assert_eq!(s.images[0].well_sample, Some(vec![("PositionX", "1281.693".to_string()), ("PositionXUnit", "µm".into()),
                                                      ("PositionY", "0".into()), ("PositionYUnit", "µm".into())]));
    }

    #[test]
    fn refuses_what_python_refuses() {
        assert!(summary(&XML.replace(r#"IFD=" 2 ""#, r#"IFD="2.0""#)).is_err());
        assert!(summary("<OME").is_err());
    }
}
