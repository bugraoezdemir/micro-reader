//! A format from outside micro-reader (as microgate's OME-Zarr will be): implemented in
//! another crate (this test is one), opened with `Reader::open_format`, read with
//! `File::read` and `File::read_with_threads`.

use micro_reader::engine::Engine;
use micro_reader::{DType, FormatFile, ImageInfo, LevelInfo, Metadata, ReadContext, Reader, Result, Warning};

/// One uint16 image of 1 x 2 x 3 x 5 x 7 (t c z y x), value = its flat index, and a
/// second level of half the plane.
struct Ramp;

const SHAPE: [usize; 5] = [1, 2, 3, 5, 7];

fn info(level_shapes: &[[usize; 5]]) -> ImageInfo {
    ImageInfo {
        name: String::new(),
        index: vec![("series", 0)],
        axes: "tczyx".into(),
        native_axes: "tczyx".into(),
        samples: 1,
        dtype: DType::U16,
        levels: level_shapes.iter().map(|s| LevelInfo { shape: s.to_vec(), tile: (0, 0) }).collect(),
        own_name: Some("ramp".into()),
        main_scan: false,
        role: None,
        label: None,
        attachment: false,
        unreadable: None,
    }
}

fn levels() -> Vec<[usize; 5]> {
    vec![SHAPE, [1, 2, 3, 3, 4]]
}

impl FormatFile for Ramp {
    fn format(&self) -> &str {
        "ramp"
    }
    fn images(&self) -> Vec<ImageInfo> {
        vec![info(&levels())]
    }
    fn warnings(&self) -> Vec<Warning> {
        Vec::new()
    }
    fn metadata(&self, _image: usize) -> Result<Metadata> {
        Ok(Metadata::default())
    }
    fn read(&self, _cx: &ReadContext<'_>, _image: usize, level: usize, region: &[(usize, usize)],
            out: &mut [u8]) -> Result<()> {
        let shape = levels()[level];
        let mut k = 0;
        for t in region[0].0..region[0].1 {
            for c in region[1].0..region[1].1 {
                for z in region[2].0..region[2].1 {
                    for y in region[3].0..region[3].1 {
                        for x in region[4].0..region[4].1 {
                            let flat = (((t * shape[1] + c) * shape[2] + z) * shape[3] + y) * shape[4] + x;
                            out[k..k + 2].copy_from_slice(&(flat as u16).to_ne_bytes());
                            k += 2;
                        }
                    }
                }
            }
        }
        Ok(())
    }
    fn close(&self, _engine: &Engine) {}
}

fn values(bytes: &[u8]) -> Vec<u16> {
    bytes.as_chunks::<2>().0.iter().map(|c| u16::from_ne_bytes(*c)).collect()
}

#[test]
fn an_outside_format_opens_and_reads() {
    let file = Reader::default().open_format("somewhere/ramp.test", Box::new(Ramp), "ramp").unwrap();
    assert_eq!(file.backend(), "ramp");
    assert_eq!(file.format(), "ramp");
    let images = file.images();
    assert_eq!(images.len(), 1);
    // named by micro-reader's naming rule, from the format's own name
    assert_eq!(images[0].name, "ramp");
    assert_eq!(images[0].levels.len(), 2);

    let region = [(0, 1), (1, 2), (0, 3), (1, 4), (2, 6)];
    let mut out = vec![0u8; images[0].region_bytes(&region)];
    file.read(0, 0, &region, &mut out).unwrap();
    let mut want = Vec::new();
    for z in 0..3 {
        for y in 1..4 {
            for x in 2..6 {
                want.push((((3 + z) * 5 + y) * 7 + x) as u16);
            }
        }
    }
    assert_eq!(values(&out), want);

    // a lower level, and an out-of-range region refused before the format reads
    let mut small = vec![0u8; 2 * 3 * 3 * 4 * 2];
    file.read(0, 1, &[(0, 1), (0, 2), (0, 3), (0, 3), (0, 4)], &mut small).unwrap();
    assert_eq!(values(&small)[..4], [0, 1, 2, 3]);
    assert!(file.read(0, 0, &[(0, 1), (0, 2), (0, 3), (0, 6), (0, 7)], &mut vec![0u8; 2 * 3 * 6 * 7 * 2]).is_err());
}

#[test]
fn read_with_threads_gives_what_read_gives() {
    let reader = Reader::default().with_threads(4);
    let file = reader.open_format("ramp.test", Box::new(Ramp), "ramp").unwrap();
    let region = [(0, 1), (0, 2), (0, 3), (0, 5), (0, 7)];
    let n = file.images()[0].region_bytes(&region);
    let mut a = vec![0u8; n];
    file.read(0, 0, &region, &mut a).unwrap();
    for threads in [0, 1, 3] {
        let mut b = vec![0u8; n];
        file.read_with_threads(0, 0, &region, &mut b, threads).unwrap();
        assert_eq!(a, b, "threads {threads}");
    }
}

#[test]
fn an_outside_format_has_micro_readers_presentations() {
    // what microgate's memory budget reads: the read unit per level through a view
    let file = Reader::default().open_format("ramp.test", Box::new(Ramp), "ramp").unwrap();
    let view = file.view(0, &Default::default()).unwrap();
    assert_eq!(view.shapes[0], SHAPE.to_vec());
    // a format that declares no read unit gives none
    assert_eq!(file.view_units(0, &view).unwrap(), vec![None, None]);
}
