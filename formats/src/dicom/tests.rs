//! Unit tests on files built byte by byte. The real-file comparison with pydicom is
//! micro-reader's `tools/dicom_parity.py`.

use crate::dicom::frames::FrameIndex;
use crate::dicom::parse::*;
use crate::dicom::value::{convert, Converted};
use crate::dicom::*;

const LE: bool = true;

fn tag_bytes(tag: u32, little: bool) -> Vec<u8> {
    let (g, e) = ((tag >> 16) as u16, (tag & 0xFFFF) as u16);
    if little { [g.to_le_bytes(), e.to_le_bytes()].concat() } else { [g.to_be_bytes(), e.to_be_bytes()].concat() }
}

fn u32b(v: u32, little: bool) -> [u8; 4] {
    if little { v.to_le_bytes() } else { v.to_be_bytes() }
}

/// An explicit VR element.
fn ex(tag: u32, vr: &str, value: &[u8], little: bool) -> Vec<u8> {
    let mut v = tag_bytes(tag, little);
    v.extend(vr.as_bytes());
    let vrr = Vr::parse(vr).unwrap();
    if vrr.long_length() {
        v.extend([0, 0]);
        v.extend(u32b(value.len() as u32, little));
    } else {
        let l = value.len() as u16;
        v.extend(if little { l.to_le_bytes() } else { l.to_be_bytes() });
    }
    v.extend(value);
    v
}

/// An explicit VR sequence of undefined length with undefined-length items.
fn ex_seq_undef(tag: u32, items: &[Vec<u8>], little: bool) -> Vec<u8> {
    let mut v = tag_bytes(tag, little);
    v.extend(b"SQ\0\0");
    v.extend(u32b(UNDEFINED, little));
    for it in items {
        v.extend(tag_bytes(ITEM, little));
        v.extend(u32b(UNDEFINED, little));
        v.extend(it);
        v.extend(tag_bytes(ITEM_DELIMITATION, little));
        v.extend(u32b(0, little));
    }
    v.extend(tag_bytes(SEQUENCE_DELIMITATION, little));
    v.extend(u32b(0, little));
    v
}

/// An implicit VR element.
fn im(tag: u32, value: &[u8]) -> Vec<u8> {
    let mut v = tag_bytes(tag, LE);
    v.extend(u32b(value.len() as u32, LE));
    v.extend(value);
    v
}

fn pad(s: &str) -> Vec<u8> {
    let mut b = s.as_bytes().to_vec();
    if b.len() % 2 == 1 {
        b.push(b' ');
    }
    b
}

fn uid(s: &str) -> Vec<u8> {
    let mut b = s.as_bytes().to_vec();
    if b.len() % 2 == 1 {
        b.push(0);
    }
    b
}

fn file(ts: &str, body: &[u8]) -> Vec<u8> {
    let mut meta = Vec::new();
    meta.extend(ex(0x0002_0001, "OB", &[0, 1], LE));
    meta.extend(ex(0x0002_0002, "UI", &uid("1.2.840.10008.5.1.4.1.1.77.1.6"), LE));
    meta.extend(ex(0x0002_0010, "UI", &uid(ts), LE));
    let mut v = vec![0u8; 128];
    v.extend(b"DICM");
    v.extend(ex(0x0002_0000, "UL", &(meta.len() as u32).to_le_bytes(), LE));
    v.extend(meta);
    v.extend(body);
    v
}

fn text(f: &DicomFile, tag: u32) -> Vec<String> {
    let el = f.get(tag).unwrap();
    match convert(el.vr, &f.value_bytes(el).unwrap(), f.encoding.little) {
        Converted::Text(t) => t,
        other => panic!("{other:?}"),
    }
}

fn parse(b: Vec<u8>) -> DicomFile {
    parse_bytes(b, &Options::default()).unwrap()
}

#[test]
fn explicit_le_with_preamble_and_meta() {
    let mut body = ex(0x0008_0060, "CS", &pad("SM"), LE);
    body.extend(ex(0x0028_0010, "US", &512u16.to_le_bytes(), LE));
    body.extend(ex(0x0020_0013, "IS", &pad("7"), LE));
    body.extend(ex(0x0028_0030, "DS", &pad("0.00025\\0.00025"), LE));
    let f = parse(file(EXPLICIT_LE, &body));
    assert!(f.preamble && !f.deflated);
    assert_eq!(f.transfer_syntax, EXPLICIT_LE);
    assert_eq!(f.encoding, Encoding::EXPLICIT_LE);
    assert_eq!(text(&f, 0x0008_0060), vec!["SM"]);
    let el = f.get(0x0028_0010).unwrap();
    assert_eq!(convert(el.vr, &f.value_bytes(el).unwrap(), true), Converted::UInt(vec![512]));
    let el = f.get(0x0020_0013).unwrap();
    assert_eq!(convert(el.vr, &f.value_bytes(el).unwrap(), true), Converted::Int(vec![7]));
    let el = f.get(0x0028_0030).unwrap();
    assert_eq!(convert(el.vr, &f.value_bytes(el).unwrap(), true), Converted::Float(vec![0.00025, 0.00025]));
    assert_eq!(dict::keyword(0x0028_0030), "PixelSpacing");
    assert_eq!(dict::tag_of("PixelSpacing"), Some(0x0028_0030));
    assert!(f.warnings.is_empty(), "{:?}", f.warnings);
}

#[test]
fn implicit_le_sequences_defined_and_undefined() {
    // (0040,0555) AcquisitionContextSequence: defined length, item of defined length
    let inner = im(0x0040_A160, &pad("H&E"));
    let mut item = tag_bytes(ITEM, LE);
    item.extend(u32b(inner.len() as u32, LE));
    item.extend(&inner);
    let mut body = im(0x0008_0060, &pad("SM"));
    body.extend(im(0x0040_0555, &item));
    // (0048,0105) OpticalPathSequence: undefined length, undefined items, nested
    let nested = {
        let mut n = tag_bytes(0x0022_0019, LE); // LensesCodeSequence
        n.extend(u32b(UNDEFINED, LE));
        n.extend(tag_bytes(ITEM, LE));
        n.extend(u32b(UNDEFINED, LE));
        n.extend(im(0x0008_0100, &pad("A-0011")));
        n.extend(tag_bytes(ITEM_DELIMITATION, LE));
        n.extend(u32b(0, LE));
        n.extend(tag_bytes(SEQUENCE_DELIMITATION, LE));
        n.extend(u32b(0, LE));
        n
    };
    let mut seq = tag_bytes(0x0048_0105, LE);
    seq.extend(u32b(UNDEFINED, LE));
    for id in ["0", "1"] {
        seq.extend(tag_bytes(ITEM, LE));
        seq.extend(u32b(UNDEFINED, LE));
        seq.extend(im(0x0048_0106, &pad(id)));
        seq.extend(&nested);
        seq.extend(tag_bytes(ITEM_DELIMITATION, LE));
        seq.extend(u32b(0, LE));
    }
    seq.extend(tag_bytes(SEQUENCE_DELIMITATION, LE));
    seq.extend(u32b(0, LE));
    body.extend(seq);
    body.extend(im(0x0028_0010, &256u16.to_le_bytes()));
    let f = parse(file(IMPLICIT_LE, &body));
    assert_eq!(f.encoding, Encoding::IMPLICIT_LE);
    let Value::Sequence(items) = &f.get(0x0040_0555).unwrap().value else { panic!() };
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].elements[0].tag, 0x0040_A160);
    let Value::Sequence(ops) = &f.get(0x0048_0105).unwrap().value else { panic!() };
    assert_eq!(ops.len(), 2);
    assert_eq!(ops[1].elements[0].value_text(), "1");
    let Value::Sequence(lenses) = &ops[1].elements[1].value else { panic!() };
    assert_eq!(lenses[0].elements[0].value_text(), "A-0011");
    // the element after the sequences is still found
    assert!(f.get(0x0028_0010).is_some());
}

#[test]
fn explicit_big_endian() {
    let mut body = ex(0x0008_0060, "CS", &pad("MR"), false);
    body.extend(ex(0x0028_0010, "US", &300u16.to_be_bytes(), false));
    body.extend(ex_seq_undef(0x0008_1140, &[ex(0x0008_1150, "UI", &uid("1.2.3"), false)], false));
    let f = parse(file(EXPLICIT_BE, &body));
    assert_eq!(f.encoding, Encoding::EXPLICIT_BE);
    let el = f.get(0x0028_0010).unwrap();
    assert_eq!(convert(el.vr, &f.value_bytes(el).unwrap(), false), Converted::UInt(vec![300]));
    let Value::Sequence(items) = &f.get(0x0008_1140).unwrap().value else { panic!() };
    assert_eq!(items[0].elements[0].value_text(), "1.2.3");
}

#[test]
fn deflated_data_set() {
    let mut body = ex(0x0008_0060, "CS", &pad("SM"), LE);
    body.extend(ex(0x0010_0010, "PN", &pad("Doe^Jane"), LE));
    body.extend(ex(0x7FE0_0010, "OB", &[1, 2, 3, 4], LE));
    let deflated = miniz_oxide::deflate::compress_to_vec(&body, 6);
    let f = parse(file(DEFLATED_LE, &deflated));
    assert!(f.deflated && f.memory.is_some());
    assert_eq!(text(&f, 0x0008_0060), vec!["SM"]);
    let ix = f.frame_index().unwrap_err(); // no Rows: native frames need them
    assert_eq!(ix.kind, ErrorKind::Malformed);
}

#[test]
fn no_preamble_no_meta_implicit() {
    let mut body = im(0x0008_0016, &uid("1.2.840.10008.5.1.4.1.1.4"));
    body.extend(im(0x0008_0060, &pad("MR")));
    let f = parse(body);
    assert!(!f.preamble && f.meta.is_empty());
    assert_eq!(f.transfer_syntax, IMPLICIT_LE);
    assert_eq!(text(&f, 0x0008_0060), vec!["MR"]);
    assert!(!f.warnings.is_empty());
}

#[test]
fn not_dicom() {
    let e = parse_bytes(b"\x89PNG\r\n\x1a\n0000000000".to_vec(), &Options::default()).unwrap_err();
    assert_eq!(e.kind, ErrorKind::NOT_DICOM);
}

#[test]
fn explicit_declared_but_implicit_written() {
    let body = im(0x0008_0060, &pad("SM"));
    let f = parse(file(EXPLICIT_LE, &body));
    assert_eq!(f.encoding, Encoding::IMPLICIT_LE);
    assert!(f.warnings.iter().any(|w| w.contains("implicit")), "{:?}", f.warnings);
    assert_eq!(text(&f, 0x0008_0060), vec!["SM"]);
}

#[test]
fn un_of_undefined_length_is_an_implicit_sequence() {
    let mut body = ex(0x0008_0060, "CS", &pad("SM"), LE);
    let mut un = tag_bytes(0x0009_1010, LE); // private
    un.extend(b"UN\0\0");
    un.extend(u32b(UNDEFINED, LE));
    un.extend(tag_bytes(ITEM, LE));
    un.extend(u32b(UNDEFINED, LE));
    un.extend(im(0x0008_0100, &pad("X")));
    un.extend(tag_bytes(ITEM_DELIMITATION, LE));
    un.extend(u32b(0, LE));
    un.extend(tag_bytes(SEQUENCE_DELIMITATION, LE));
    un.extend(u32b(0, LE));
    body.extend(un);
    body.extend(ex(0x0028_0010, "US", &1u16.to_le_bytes(), LE));
    let f = parse(file(EXPLICIT_LE, &body));
    let Value::Sequence(items) = &f.get(0x0009_1010).unwrap().value else { panic!() };
    assert_eq!(items[0].elements[0].value_text(), "X");
    assert!(f.get(0x0028_0010).is_some());
    assert!(deid::is_identifying(0x0009_1010)); // private: listed by the profile
}

fn encapsulated(bot: &[u32], fragments: &[&[u8]], frames: u32, eot: Option<&[u64]>) -> Vec<u8> {
    let mut body = ex(0x0028_0008, "IS", &pad(&frames.to_string()), LE);
    if let Some(e) = eot {
        let b: Vec<u8> = e.iter().flat_map(|x| x.to_le_bytes()).collect();
        body.extend(ex(EXTENDED_OFFSET_TABLE_TAG, "OV", &b, LE));
    }
    body.extend(tag_bytes(PIXEL_DATA, LE));
    body.extend(b"OB\0\0");
    body.extend(u32b(UNDEFINED, LE));
    let bb: Vec<u8> = bot.iter().flat_map(|x| x.to_le_bytes()).collect();
    body.extend(tag_bytes(ITEM, LE));
    body.extend(u32b(bb.len() as u32, LE));
    body.extend(bb);
    for f in fragments {
        body.extend(tag_bytes(ITEM, LE));
        body.extend(u32b(f.len() as u32, LE));
        body.extend(*f);
    }
    body.extend(tag_bytes(SEQUENCE_DELIMITATION, LE));
    body.extend(u32b(0, LE));
    file("1.2.840.10008.1.2.4.50", &body)
}

const EXTENDED_OFFSET_TABLE_TAG: u32 = 0x7FE0_0001;

fn frames_of(f: &DicomFile, ix: &FrameIndex) -> Vec<Vec<u8>> {
    (0..ix.frames.len()).map(|k| f.frame_bytes(ix, k).unwrap()).collect()
}

#[test]
fn fragments_one_per_frame_without_offset_table() {
    let f = parse(encapsulated(&[], &[b"\xFF\xD8aa", b"\xFF\xD8bb", b"\xFF\xD8cc"], 3, None));
    let ix = f.frame_index().unwrap();
    assert_eq!(ix.method, "one fragment per frame");
    assert!(ix.contiguous());
    assert_eq!(frames_of(&f, &ix), vec![b"\xFF\xD8aa".to_vec(), b"\xFF\xD8bb".to_vec(), b"\xFF\xD8cc".to_vec()]);
}

#[test]
fn basic_offset_table_with_split_frames() {
    // frame 0 = fragments 0+1, frame 1 = fragment 2; offsets count item tags (8 bytes each)
    let frs: [&[u8]; 3] = [b"\xFF\xD8a1", b"a2", b"\xFF\xD8bb"];
    let bot = [0u32, (8 + 4) + (8 + 2)];
    let f = parse(encapsulated(&bot, &frs, 2, None));
    let ix = f.frame_index().unwrap();
    assert_eq!(ix.method, "basic offset table");
    assert!(!ix.contiguous());
    assert_eq!(frames_of(&f, &ix), vec![b"\xFF\xD8a1a2".to_vec(), b"\xFF\xD8bb".to_vec()]);
}

#[test]
fn codestream_starts_without_offset_table() {
    let frs: [&[u8]; 4] = [b"\xFF\xD8a1", b"a2", b"\xFF\xD8b1", b"b2"];
    let f = parse(encapsulated(&[], &frs, 2, None));
    let ix = f.frame_index().unwrap();
    assert_eq!(ix.method, "codestream starts");
    assert_eq!(frames_of(&f, &ix), vec![b"\xFF\xD8a1a2".to_vec(), b"\xFF\xD8b1b2".to_vec()]);
}

#[test]
fn extended_offset_table() {
    let frs: [&[u8]; 2] = [b"\xFF\xD8aaaa", b"\xFF\xD8bb"];
    let f = parse(encapsulated(&[], &frs, 2, Some(&[0, 8 + 6])));
    let ix = f.frame_index().unwrap();
    assert_eq!(ix.method, "extended offset table");
    assert_eq!(frames_of(&f, &ix)[1], b"\xFF\xD8bb".to_vec());
}

#[test]
fn offset_table_inside_a_fragment_is_an_error() {
    let frs: [&[u8]; 2] = [b"\xFF\xD8aaaa", b"\xFF\xD8bb"];
    let f = parse(encapsulated(&[], &frs, 2, Some(&[0, 5])));
    let e = f.frame_index().unwrap_err();
    assert_eq!(e.kind, ErrorKind::Malformed);
    assert!(e.to_string().contains("not the start of a fragment"), "{e}");
}

#[test]
fn native_frames() {
    let mut body = ex(0x0028_0002, "US", &1u16.to_le_bytes(), LE);
    body.extend(ex(0x0028_0008, "IS", &pad("3"), LE));
    body.extend(ex(0x0028_0010, "US", &2u16.to_le_bytes(), LE));
    body.extend(ex(0x0028_0011, "US", &2u16.to_le_bytes(), LE));
    body.extend(ex(0x0028_0100, "US", &16u16.to_le_bytes(), LE));
    let px: Vec<u8> = (0..24u8).collect();
    body.extend(ex(PIXEL_DATA, "OW", &px, LE));
    let f = parse(file(EXPLICIT_LE, &body));
    assert!(matches!(f.get(PIXEL_DATA).unwrap().value, Value::Deferred));
    let ix = f.frame_index().unwrap();
    assert_eq!(ix.method, "native");
    assert_eq!(frames_of(&f, &ix)[2], (16..24u8).collect::<Vec<_>>());
}

#[test]
fn truncated_inside_a_sequence_names_the_place() {
    let items = [ex(0x0048_0106, "SH", &pad("0"), LE), ex(0x0048_0106, "SH", &pad("1"), LE)];
    let mut body = ex_seq_undef(0x0048_0105, &items, LE);
    body.truncate(body.len() - 20);
    let e = parse_bytes(file(EXPLICIT_LE, &body), &Options::default()).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Truncated, "{e}");
    let s = e.to_string();
    assert!(s.contains("OpticalPathSequence") && s.contains("[1]"), "{s}");
    assert!(e.offset.is_some());
}

#[test]
fn item_running_past_its_length_is_malformed() {
    let inner = ex(0x0048_0106, "SH", &pad("0"), LE);
    let mut v = tag_bytes(0x0048_0105, LE);
    v.extend(b"SQ\0\0");
    let mut item = tag_bytes(ITEM, LE);
    item.extend(u32b(4, LE)); // shorter than the element in it
    item.extend(&inner);
    v.extend(u32b(item.len() as u32, LE));
    v.extend(item);
    let e = parse_bytes(file(EXPLICIT_LE, &v), &Options::default()).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Malformed, "{e}");
}

#[test]
fn large_values_are_deferred_and_read_back() {
    let big = vec![7u8; 64];
    let body = ex(0x0028_2000, "OB", &big, LE); // ICCProfile
    let f = parse_bytes(file(EXPLICIT_LE, &body), &Options { max_value: 16, stop_before_pixels: false }).unwrap();
    let el = f.get(0x0028_2000).unwrap();
    assert!(matches!(el.value, Value::Deferred));
    assert_eq!(f.value_bytes(el).unwrap().as_ref(), big.as_slice());
}

#[test]
fn tables() {
    assert_eq!(uid_name("1.2.840.10008.1.2.4.50").split(':').next(), Some("JPEG Baseline (Process 1)"));
    assert_eq!(dict::implicit_vr(0x7FE0_0010), Vr::OW);
    assert_eq!(dict::implicit_vr(0x0009_0010), Vr::LO);
    assert_eq!(dict::keyword(0x6002_3000), "OverlayData");
    assert!(deid::is_identifying(0x0010_0010)); // PatientName
    assert!(deid::is_identifying(0x0040_0512)); // ContainerIdentifier
    assert!(deid::is_identifying(0x0040_0610)); // SpecimenPreparationSequence
    assert!(!deid::is_identifying(0x0020_000E)); // SeriesInstanceUID: Retain UIDs
    assert!(!deid::is_identifying(0x0048_0107)); // OpticalPathDescription
    assert!(!deid::is_identifying(0x0008_0070)); // Manufacturer
}

impl Element {
    fn value_text(&self) -> String {
        match &self.value {
            Value::Bytes(b) => match convert(self.vr, b, true) {
                Converted::Text(t) => t.join("\\"),
                other => format!("{other:?}"),
            },
            _ => String::new(),
        }
    }
}

#[test]
fn truncated_pixel_data_keeps_the_metadata() {
    let mut body = ex(0x0028_0010, "US", &4u16.to_le_bytes(), LE);
    body.extend(ex(0x0028_0011, "US", &4u16.to_le_bytes(), LE));
    body.extend(ex(0x0028_0100, "US", &16u16.to_le_bytes(), LE));
    body.extend(ex(PIXEL_DATA, "OW", &[0u8; 32], LE));
    body.truncate(body.len() - 10);
    let f = parse(file(EXPLICIT_LE, &body));
    assert!(f.warnings.iter().any(|w| w.contains("truncated: 22 of 32")), "{:?}", f.warnings);
    assert_eq!(f.frame_index().unwrap_err().kind, ErrorKind::Malformed);
}

#[test]
fn missing_delimiters_at_the_end_of_the_file() {
    let items = [ex(0x0048_0106, "SH", &pad("0"), LE)];
    let mut body = ex(0x0008_0060, "CS", &pad("SM"), LE);
    body.extend(ex_seq_undef(0x0048_0105, &items, LE));
    body.truncate(body.len() - 16); // the item and sequence delimiters
    let f = parse(file(EXPLICIT_LE, &body));
    let Value::Sequence(it) = &f.get(0x0048_0105).unwrap().value else { panic!() };
    assert_eq!(it.len(), 1);
    assert_eq!(f.warnings.len(), 2, "{:?}", f.warnings);
}

#[test]
fn native_ybr_full_422_has_two_samples_per_pixel() {
    let mut body = ex(0x0028_0002, "US", &3u16.to_le_bytes(), LE);
    body.extend(ex(0x0028_0004, "CS", &pad("YBR_FULL_422"), LE));
    body.extend(ex(0x0028_0010, "US", &2u16.to_le_bytes(), LE));
    body.extend(ex(0x0028_0011, "US", &2u16.to_le_bytes(), LE));
    body.extend(ex(0x0028_0100, "US", &8u16.to_le_bytes(), LE));
    body.extend(ex(PIXEL_DATA, "OB", &[1u8; 8], LE));
    let f = parse(file(EXPLICIT_LE, &body));
    assert_eq!(f.frame_index().unwrap().frames[0], vec![(f.get(PIXEL_DATA).unwrap().offset, 8)]);
}

#[test]
fn from_a_file_fragments_then_more_elements() {
    // read through the file path (buffered reads, positioned fragment headers, seeks):
    // an element after the pixel data must still be found
    let frs: [&[u8]; 3] = [b"\xFF\xD8a", b"\xFF\xD8bb", b"\xFF\xD8ccc"];
    let mut bytes = encapsulated(&[], &frs, 3, None);
    bytes.extend(ex(0xFFFC_FFFC, "OB", &[0u8; 6], LE)); // DataSetTrailingPadding
    let path = std::env::temp_dir().join(format!("mrd_test_{}.dcm", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let f = parse_file(&path, &Options::default()).unwrap();
    assert!(f.get(0xFFFC_FFFC).is_some());
    let ix = f.frame_index().unwrap();
    assert_eq!(frames_of(&f, &ix)[2], b"\xFF\xD8ccc".to_vec());
    let el = f.get(0x0028_0008).unwrap();
    assert_eq!(convert(el.vr, &f.value_bytes(el).unwrap(), true), Converted::Int(vec![3]));
    std::fs::remove_file(&path).ok();
}
