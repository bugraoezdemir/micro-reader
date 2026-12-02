//! Levels, tiles and associated images of MIRAX slides (development aid).
use micro_reader_formats::mrxs;

fn main() {
    for p in std::env::args().skip(1) {
        match mrxs::open(std::path::Path::new(&p)) {
            Ok(s) => {
                println!("{p}: {} files, filters {:?}, fill {:?}", s.files.len(), s.filters, s.fill);
                for (k, l) in s.levels.iter().enumerate() {
                    println!("  level {k}: {} x {} ds {} tiles {} {}", l.width, l.height, l.downsample, l.tiles.len(), l.codec);
                }
                for a in &s.associated {
                    println!("  {}: {} x {}", a.name, a.cols, a.rows);
                }
            }
            Err(e) => println!("{p}: error {e}"),
        }
    }
}
