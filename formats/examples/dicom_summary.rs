//! Prints what each path opens as a DICOM whole-slide model:
//! `cargo run --release --example dicom_summary -- <folder or file> ...`
use std::path::Path;
use std::time::Instant;

use micro_reader_formats::dicom::slide;
use micro_reader_formats::model::Naming;

fn main() {
    for arg in std::env::args().skip(1) {
        let t = Instant::now();
        match slide::open(Path::new(&arg)) {
            Err(e) => println!("{arg}: ERROR {e}"),
            Ok(m) => {
                println!("{arg}: {} images, {} files, {} systems, {:.0} ms", m.images.len(), m.files.len(),
                         m.systems.len(), t.elapsed().as_secs_f64() * 1e3);
                for w in &m.warnings {
                    println!("  WARNING {w}");
                }
                for (k, im) in m.images.iter().enumerate() {
                    let name = match &im.naming { Naming::MainScan => "<main scan>".to_string(), Naming::Own(s) => s.clone() };
                    let shapes: Vec<String> = im.levels.iter()
                        .map(|l| format!("{:?} {}/{} {:?}", l.shape, l.grid().map_or(0, |g| g.stored()), l.grid().map_or(0, |g| g.segments.len()),
                                         l.codecs.iter().map(|c| format!("{}:{}", c.kind, c.colour)).collect::<Vec<_>>()))
                        .collect();
                    let ch: Vec<String> = im.metadata.channels.iter().map(|c| c.name.clone().unwrap_or_default()).collect();
                    println!("  [{k}] {name} {} {} levels={} channels={ch:?} px={:?} edges={:?} pos={:?}",
                             im.axes, im.dtype.name(), im.levels.len(),
                             im.metadata.pixel_sizes.iter().map(|(a, q)| format!("{a}={:.6}", q.value)).collect::<Vec<_>>(),
                             im.edges.iter().map(|e| (e.system, e.matrix[0][0], e.matrix[0][1], e.matrix[1][0], e.matrix[1][1])).collect::<Vec<_>>(),
                             im.metadata.position);
                    for s in &shapes {
                        println!("      {s}");
                    }
                }
            }
        }
    }
}
