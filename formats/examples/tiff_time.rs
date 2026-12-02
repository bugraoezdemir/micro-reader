//! Times what the Python model's construction does, step by step, on one file.
use micro_reader_formats::tiff::{kinds, page::page, series, structure};
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).expect("a TIFF path");
    let p = std::path::PathBuf::from(&path);
    for _ in 0..3 {
        let t = Instant::now();
        let (st, m) = structure::open_mapped(&p).unwrap();
        let t1 = t.elapsed();
        let r = m.reader(st.header);
        let t = Instant::now();
        let flags = series::file_flags(&r, &st);
        let t2 = t.elapsed();
        let t = Instant::now();
        let pages: Vec<_> = st.ifds.iter().enumerate().map(|(k, i)| page(&r, i, k, flags.0, flags.1, flags.2)).collect();
        let t3 = t.elapsed();
        let t = Instant::now();
        let mm = st.ifds.first().filter(|i| i.tags.iter().any(|t| t.code == 51123)).map(|_| kinds::mm_header(&r));
        let t4 = t.elapsed();
        let t = Instant::now();
        let ks = series::kinds_with(&r, &st, &p, &pages, mm.as_ref());
        let t5 = t.elapsed();
        let t = Instant::now();
        let (kind, found) = series::series_with(&r, &st, &p, &pages, mm.as_ref(), flags, &[]);
        let t6 = t.elapsed();
        println!("{} ifds: open {:?} flags {:?} pages {:?} mm {:?} kinds {:?} {:?} | series {:?} {} {}",
                 st.ifds.len(), t1, t2, t3, t4, t5, ks, t6, kind, found.map(|f| f.len()).unwrap_or(0));
    }
}
