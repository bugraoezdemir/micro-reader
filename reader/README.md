# micro-reader (Rust crate)

micro-reader's read engine and its Rust API, in pure Rust. Rust programs such as micro-glancer use it to read microscopy files without Python. micro-reader-core builds it into the Python module `micro_reader_core`, so the Python package and Rust programs read with the same engine.

The crate holds:

- the read engine (`engine`, `files`, `cache` and the decoders around it), which reads, decodes and places the pieces of a read plan on its own threads;
- the Rust API: `Reader`, `File`, `ImageInfo` and the trait `FormatFile`, with one implementation per format over that format's model in micro-reader-formats.

The Rust API lists a file's images as micro-reader's Python API does with its defaults: axes `tczyx`, the samples of an RGB image folded into the channels, every tile its own image (or, with `OpenOptions { mosaic: true, .. }`, the tiles placed as one image), and a plate read as one. A read fills a region, a start and stop per axis, in C order and native byte order.

```rust
let file = micro_reader::open("slide.czi")?;
for (i, image) in file.images().iter().enumerate() {
    println!("{} {:?} {}", image.name, image.levels[0].shape, image.dtype.name());
    let shape = &image.levels[0].shape;
    let region: Vec<(usize, usize)> = shape.iter().map(|&n| (0, n.min(1))).collect();
    let bytes = file.read_vec(i, 0, &region)?;
}
```

## Formats

Every format micro-reader's Python API reads:

- CZI. An image whose channels have different pixel types reads as one array in the type that holds every channel's values, as in Python.
- The TIFF family: plain TIFF and BigTIFF, OME-TIFF (a file of a multi-file OME-TIFF set opens the set's main file), ImageJ hyperstacks, pyramidal slides (SVS, NDPI, ...), LSM, FluoView TIFF and the other TIFF flavours micro-reader's TIFF model reads. With `plates` (the default), an OME-TIFF whose OME-XML places its images in a plate reads as that plate.
- OME companion files (`.companion.ome`), plates among them: their member TIFFs stacked, a missing plane read as 0.
- Micro-Manager image-per-file acquisitions (a position's `metadata.txt`) and MetaMorph `.nd` sets: one image per stage position, its plane files stacked.
- Trestle slides.
- ND2: versions 2 and 3, NIS-Elements well-plate runs and legacy ND2 (JPEG 2000).
- Leica: LIF, LOF, LIFEXT and the XML sets XLEF, XLIF and XLCF with the frame files they reference.
- Olympus: OIR (with its continuation files), OIF with its storage folder, OIB, and VSI with its ETS files (a bare ETS file opens too).
- HDF5: Imaris, BigDataViewer (its XML and HDF5 files; with `mosaic`, a setup's tiles placed as one image), ilastik, Luxendo experiments (a folder, or any of its files), Fiji HDF5, and CellH5. An image is listed over t, c, z, y, x whatever its datasets' own axis order.
- DICOM whole-slide images: a series (any of its instances), or a folder of instances.
- High-content screening plates: Harmony, Columbus, CV7000 and CV8000, InCell, MetaXpress, Flex, ImageXpress HCS.ai (`.jdce`), Cellomics and scanR. One image per field, with the index `plate`, `acquisition`, `well` and `field`.
- Single-file formats: MRC, DeltaVision, NIfTI and Analyze, ICS / IDS, NRRD (an axis it does not name is the index `sequence`), KLB, ECAT 7, AmiraMesh (a field per image, its components as channels), OBF / MSR (a stack per image), Gatan DM3 / DM4, and the raster formats JPEG, PNG, BMP, GIF (its frames along t), PNM, PCX and TGA.
- Lifetime and camera files: Becker & Hickl SDT and PicoQuant PTU (one image per histogram bin, index `lifetime`, its delay in the metadata's index values) and Hamamatsu DCIMG (one image per frame, index `sequence`).
- Slides: MIRAX (`.mrxs`, brightfield and fluorescence; what no tile covers is the slide's background colour), Hamamatsu VMS and NDPIS (a member `.ndpi` per channel), each with its associated images (macro, label, thumbnail) as attachments.
- FluoView tiling sets (`.omp2info`): one image per tile file, or with `mosaic` a group's tiles placed as one image.

Rules that hold for every format, as in micro-reader's Python API:

- A file that is a part of a composite (a member of an OME-TIFF set, a frame file of a Leica set) opens the composite's main file. When the main file is missing, a part that is an image of its own is read with a warning, and any other part is refused.
- When any image of a file is a pyramid, every image's index holds `resolution`.
- The bands of a lambda (spectral) scan, which a format reads as one image per emission wavelength, are one image: the bands lie along c, a channel's bands next to each other, and each channel is named after its wavelength.
- A file that says nothing of its channels has that many unnamed channels. RGB samples folded into the channels are named after their stored channel ("TL R", "TL G", "TL B") and tinted red, green and blue.

The only folders that open are a Luxendo experiment and a folder of DICOM whole-slide instances. A PNG or JPEG decodes whole, also when it is larger than memory allows; the Python API reads such a picture by rows. The image names are provisional: micro-reader's Python API finishes them (`_naming.py`), and the Rust API does not do that yet. The CZI canvas (all series placed together) is not in the Rust API yet.

## Tests

`cargo test` runs the unit tests. `tools/reader_parity.py` in the repository compares the Rust API with the Python API on real files: the image list, every level's shape, and the pixels; with `--meta`, the pixel sizes and channel names too. It uses the example program `examples/dump.rs`, which is built by `cargo build --release --example dump`.
