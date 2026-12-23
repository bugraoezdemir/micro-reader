# Changelog

## 0.8.0 (2026-12-23)

Released with micro-reader-core 0.2.3; micro-reader-codecs is unchanged (0.0.8). Requires
micro-reader-core `>=0.2.3,<0.3` (was `>=0.2.2,<0.3`): `Image.plane_positions()` and
`micro_reader_core.open_hdf5_files()` are new there. A minor release, because of the
breaking changes below: a Luxendo stack is now a `series` (it was a `tile`), and a CZI tile
whose stage moved between timepoints now reads at another size (see Changed).

### Breaking changes

- **A Luxendo stack is a `series`, and its grid tiles are `tile`s** (micro-reader issue
  #40, point 1; decision ZS-6). A Luxendo experiment saved as a grid names its folders
  `stack_0-x00-y00_…`, `stack_0-x01-y00_…`: one stack, several grid positions. Before,
  each grid position was read as the same stack again, and the experiment was refused
  with "channel 0 twice". Now the grid positions of a stack are its tiles, numbered row
  by row, and the stacks are series. A Luxendo image of several stacks used to index
  them by `tile`; it now indexes them by `series`, so `select={"tile": 1}` becomes
  `select={"series": 1}`. `tiles="mosaic"` is refused for a grid for now.
- **A Luxendo stack file's place comes only from its own metadata.** The stack, grid
  position, channel, objective, camera and time point of every `.lux.h5` file are read
  from the JSON the microscope writes into it (`processingInformation`), never from
  folder or file names. Before, the time point was the number in the file name
  (`Cam_left_00003.lux.h5`), files were grouped by their folder, and a field the JSON
  lacked was filled in from the folder name. Now:
  - Every file's JSON is read when the experiment opens, in parallel on the Rust route.
  - A file whose JSON does not give its stack, channel, camera or time point is
    refused.
  - Of two files whose JSON give the same place, the one whose JSON stamps its
    acquisition later is read (`processingInformation.acquisition[0].time_stamps[0]`),
    and one `CompositeWarning` counts the files left out. This is a stack acquired again,
    which Luxendo saves beside the first as `<name>_R_<n>.lux.h5`, each take stamped
    later (on a MuVi SPIM, about two minutes apart). Without a time stamp on each file,
    or with the same one, the files are refused; names never decide it.
  - A file a link file names but raw/ lacks is left out and counted in a
    `MissingImagesWarning`, because there is no JSON to place it. Before, it was read
    as zeros at the place its name gave.
  - A time point and channel the other files say should be there, but no file gives,
    still reads as zeros.

### New

- **Luxendo stacks are placed** (micro-reader issue #40, point 2). A stack's place is its
  JSON's whole `affine_to_sample`, every entry composed in order: the centring, the voxel
  scale with the stage's translation (x negative for the mirrored second camera of a MuVi
  SPIM), and the stage's rotation (45 or 90 degrees on a MuVi SPIM). It maps the stack
  into Luxendo's sample frame, a coordinate system `sample`. A stack the affine only
  scales and shifts has `metadata.position` there (its first pixel's centre, in
  micrometres); a turned or mirrored one has an affine edge into `sample` in
  `coordinate_transformations` instead, as every stack of a MuVi SPIM does. On the files
  of issue #40 the edges equal the affines of the experiment's own `bdv.xml` (to float32
  rounding). A `.lux.h5` opened alone (`multifile=False`) is placed the same way. Before,
  Luxendo files had no position.

- **Stage coordinates kept as recorded for VSI, Viventis and Harmony stitched images**
  (issue #40, point 9), in `Metadata.stage_position`: they have no position and no
  coordinate system, because the formats don't say which point of the image they give.
  - VSI: the stack's `RWC_FRAME_ORIGIN` (x, y), and z where a frame records the stage z
    (tag 2014 in its frame properties, `VALUE` in `UNITS`): the first frame's that does.
    cellSens records it for multi-tile acquisitions; slideio gives it only in its raw
    metadata, unnamed.
  - Viventis: the position's x, y and z from the acquisition's
    `Settings/STAGE_PositionSettings.json`, found by the name before `_Settings` in the
    image's `Name` in the companion OME-XML (`Position 2_Settings 2`), not in the folder
    name, so a renamed folder keeps its position. The folder only locates the Settings
    file.
  - An OME-TIFF image with no position of its own (a Harmony stitched image): its
    `WellSample`'s x and y.

- **CZI: the time step, the stitched scene's position and the focus as z** (issue #40,
  points 10, 9 and 6), where micro-reader had none.
  - Time step: a tile scan records no `Dimensions/T/.../Increment`; the step is
    measured instead, the `AcquisitionTime` of the image's first subblock at its first
    and at its last timepoint apart over the steps between them. Without those times,
    the interval the experiment set, of its activated `TimeSeriesSetup` (in seconds,
    though ZEN shows 60 as 1 min); a setup that is not activated (every ZEN file has
    one) gives none. `Increment`, which ZEN's stitching writes, still comes first.
  - A scene stitched in ZEN has no stage tags; its `Scene/CenterPosition` places it,
    as the centre of the whole scene, after `Positions/Position`. On the data of issue
    #40 that is the centre of the two tiles of the tile scan it was stitched from.
  - z: the focus of the image's first plane, on every placed image: the `FocusPosition`
    of its first subblock, less one z step per plane that subblock lies below the first
    (a stitched scene can lack its first plane). An unplaced image gets no z.

- **`Image.plane_positions()`: where each plane lies, for a file that records a position
  per plane** (issue #40, point 6). It gives a `PlanePositions`: one read-only float64
  array over the image's plane axes, each of size 1 where the positions do not change
  along it, then x, y and z, with their units and coordinate system. It is read only
  when asked, and kept; `metadata.position` stays the first plane's. `None` when no
  timepoint lies elsewhere than the first, and for every format but CZI, Harmony, Columbus,
  OME-TIFF and OME companion sets so far.
  - CZI: each timepoint's position, from the stage tags and the focus of the first
    subblock of its first plane (one small read per timepoint). On the tile scan of issue
    #40, tile 0 lies 0.5 µm further left at its second timepoint.
  - Harmony and Columbus: each timepoint's field position, from the index's
    `PositionX` / `PositionY` of its first plane and `PositionZ` of its plane (c 0, z 0),
    relative to the well centre as `metadata.position`. The autofocus can move z from one
    timepoint to the next.
  - OME-TIFF and OME companion sets: each timepoint's x and y, from `PositionX` /
    `PositionY` of its first `Plane` (lowest `TheZ`, then `TheC`), moved to the first pixel
    as `metadata.position` is. `PositionZ` stays out, as it does of `metadata.position`. A
    member file opened on its own takes its timepoints from its own planes.

### Changed

- **CZI: a tile whose stage moved between timepoints keeps its size** (issue #40, point 6).
  An image whose every plane is one subblock (a camera frame), at different places in the
  file's pixel coordinates, reads each plane in its own box, as large as the largest. Before,
  one box around all planes grew by the stage's moves and filled the rest with 0: tile 0
  of the tile scan of issue #40 was 1024 × 1026, and is now 1024 × 1024, as Bio-Formats
  reads it. Its `origin`, `read_region` and `metadata.position` are the first plane's;
  `plane_positions()` gives the others. A scene read as a mosaic keeps ZEN's one canvas,
  and so do images with resolution levels.

### Fixed

- **Luxendo: the time step from the stacks' time stamps on real files.** The microscope
  writes them in `processingInformation.acquisition`, where the reader did not look: it
  read only a top-level `acquisition`, which the experiments of issue #40 and later MuVi
  SPIM ones do not have, so they got no time step from their stamps. Both places are
  read now, `processingInformation` first.

- **Concurrent reads under a small decoding budget no longer hang** (micro-glancer on a
  Columbus plate, 2026-12-15). The read engine reserved memory for a whole batch on the
  calling thread, then waited for its thread pool. While a thread waits there, rayon
  may run other parallel work on it, and that work may wait for a part running on
  another thread. That part could in turn be waiting for the room the first thread's
  reservation kept, so neither ever went on. Under microgate's budget, decoding gets 64 MB
  when the read units are small, and one batch reserved up to 37 MB of it. Now each job
  reserves only what it decodes, and only while it decodes it: a segment and its
  compressed bytes, or a raw read buffer. Nothing is held while a thread waits for
  other threads. The limit is kept as before. The Python route (`MICRO_READER_ROUTE=python`)
  still reserves per batch.
- **Harmony and Columbus pixel sizes are calibrated by the channel's `OrientationMatrix`**
  (issue #40, point 7). The index gives each channel a matrix
  `[[sx,0,0,tx],[0,sy,0,ty],[0,0,sz,tz]]`, and Harmony's stitched images scale the
  `ImageResolutionX/Y` and the `PositionZ` step by its x, y and z scales. On the data of
  issue #40 that is 1.186753 µm × 0.997233 = 1.183469 µm in x and y, and a 5 µm step ×
  1.33 = 6.65 µm in z, as in Harmony's stitched OME-TIFF; before, micro-reader gave
  1.186753 µm and 5 µm. A field's first pixel moves with its pixel size: its x and y are
  its centre minus half the field at the calibrated size. Its z stays the first plane's
  `PositionZ`. An index without a matrix, or with one that is not 3 × 3 or larger, keeps
  the sizes it gives.
- **`set_open_hdf5_files` bounds every HDF5 file the process keeps open** (issue #40,
  point 3). It bounded the read engine's files only: the HDF5 model kept the files it
  parsed open as well, up to 64 whatever the setting. A Luxendo experiment of 12 files
  held all 12 after `open`, and 16-18 while reading at a limit of 4. The model now closes
  its files once the file is open and once a read is planned (what it read from them
  stays), so between reads only the engine's files are open, at most the limit; and it
  parses at most that many at once. `File._open_members()` counts both. On that
  experiment at a limit of 4: no file open after `open`, 4 at most while reading.
  - The Python route (`MICRO_READER_FILE=python`) keeps the same number: it kept 64
    whatever `set_open_hdf5_files` said. Its HDF5 reader also opened each file once per
    thread that read it. It now reads at an offset (`os.pread`) through one handle every
    thread shares, as the read engine does. Windows has no such reads, so there each
    reading thread keeps its own handle, as in the read engine. On an experiment of 12
    uncompressed files read on 8 threads at a limit of 4: 4 handles between reads, and at
    most one per file a read uses while it runs (12 and 32 before).
  - `micro_reader_core.open_hdf5_files()` gives the setting.
- **A forked child reads** (issue #40, point 4). A child of `multiprocessing`'s "fork"
  (Linux's default before Python 3.14) hung on its first read once the parent had read on
  its decoding threads: it had the parent's thread pools, but not their threads. The read
  engine makes a child its own pools (the parent's are left alone), KLB decodes on them
  rather than on rayon's global pool, which a child cannot make again, and the Python
  route's decode pool is made anew in the child (it hung there too, as on a KLB file). The
  child can read a `File` the parent opened, or open its own, with any number of decode
  threads. On the Python route a child also read a file its parent had read through the
  parent's handle, whose file position the two processes share: when both read, each
  moved the other's position, and a read got another place's bytes or ended early
  (`CorruptFileError`). A child now opens its own handles.
  - Fork while no read is running in the parent. A child forked during a read gets that
    read's locks and memory reservation, but not the thread that would release them, so
    its own reads can wait forever (the usage examples say so).

### Faster

- **A large CZI opens without reading every subblock header.** The check that each
  directory entry points at its subblock (the repair of damaged files, MR28) read
  every subblock's header before `open` returned, one after the other: 4 ms each on
  NFS, 81 minutes for a 586 GB tile scan of 1.16 million subblocks. It opens in 15 s
  now, its images listed.
  - A file of more than 1024 full-resolution subblocks is checked at open on 64 of
    them: the first and last by position, the others spread between them. A file
    damaged there is recovered at open as before.
  - Every subblock is checked when it is read, in the same read that finds its pixels:
    the entry stored in its header must be the directory's. On the first that is not,
    the file's directory is recovered as at open, and the read goes on where the
    subblock really is, with the same `DamagedFileWarning`, said once, and
    `File.damage` filled in.
  - A subblock's tags (its stage position, focus and acquisition time, read for
    `metadata`) are checked the same way, in the same read that finds them: an image
    whose first subblock lies where the directory points at another subblock takes
    its position and time step from its own subblock, not from that other one, and
    the warning is given when its metadata is read.
  - What a damaged file found only when read keeps: its resolution levels and a
    mosaic's levels in the summary, which a file found damaged at open does not list.
    A pyramid subblock that is not where its entry says is an error.
  - Smaller files are checked whole at open, as before.

- **CZI metadata is read from one parse of the file's XML**: each image's metadata
  parsed the whole XML two to four times (pixel sizes, channels, the scene's position,
  the time series' interval), so a file of many scenes spent most of its time there.
  The XML is now parsed once, on first use, and its pixel sizes, scenes and plate
  kept; a channel list is kept once made. The full-plate CZI of 1,200 images: every
  image's metadata in 0.05 s instead of 38 s; a CZI of 500 scenes in 0.02 s instead of
  8.3 s; 151 CZIs, 13,701 images: 0.8 s instead of 85 s. The metadata is unchanged
  (compared image by image on all 151).
- **Reads of a set of many files run in parallel** (a plate of one file per field, as
  Columbus, InCell or MetaXpress write them). Each read that opened a file copied the
  list of all the set's files and opened the file inside the set's lock, and each file
  closed (the set keeps only a few open) made the decode cache look through every
  segment it held, inside the cache's lock. Reads of different files waited for one
  another at about 1 ms each. Now a read looks up only its file and opens it outside
  the lock, and the cache forgets a file's segments only. On the Columbus plate of
  10,640 files, one channel of a field on 16 threads: 0.19 ms instead of 1.0-1.6 ms
  per field, close to opening, reading and decoding the file alone (0.13-0.16 ms).
  micro-glancer shows the whole plate sharp in 15-18 s instead of 24-31 s.
- **A large Harmony export opens in a quarter of the time, at half the memory.** An
  export of 776 161 planes (a 594 MB `Index.xml`, every plane in one `Images` folder on
  NFS) opened in 91-97 s at 13.5 GB; it now opens in 21 s at 7.1 GB, with the same
  images and metadata (`reader/examples/dump.rs`, every image and the file).
  - Within one `open`, each folder is listed once (`text::listing`, `ListingScope`, as
    `HeadScope` keeps the heads): the Leica and Harmony owner rules and the plate's
    check of its planes listed `Images` three times, 30-40 s each while it was written.
  - The check of a plate's planes reads the file types of a large folder on several
    threads (as many as the reader reads with, at most 32): an NFSv3 listing gives none,
    so each entry asks the server, 47 s for that folder one after the other.
  - The index's values are borrowed from the parsed XML instead of copied, a channel's
    `Maps` values are looked up instead of copied into each of its planes, and fields and
    planes are found through hash maps.

- **`group_files` and opening a folder list each folder once too** (`ListingScope`).
  - `group_files` keeps one scope for the whole call: its walk, the owner rules' name
    checks and the opens of the index files it finds share each folder's listing.
    Before, a Harmony export's `Images` folder was listed by the walk and again by each
    index file opened over it.
  - The walk takes an entry's type from the listing and follows only links to what they
    point to: it asked the server for every file (a `stat` each, 776 161 for that
    export).
  - Opening a folder lists it once for its own files and for the owner rules and the
    format's checks that follow; a CV7000 plate finds its correction files in the
    listing its plane check made.

## 0.7.2 (2026-12-14)

Released with micro-reader-core 0.2.2; micro-reader-codecs is unchanged (0.0.8). Requires
micro-reader-core `>=0.2.2,<0.3` (was `>=0.2.1,<0.3`): the fixes below are in the Rust reader.

### New

- **A folder holding a measurement and the datasets derived from it opens the
  measurement** (Bugra 2026-12-11). OME companions that share one UUID describe one
  acquisition. The one that lists a file of its own under that UUID is the main data and
  opens. The others, derived from it, are set aside, and a `CompositeWarning` names
  them. A Yokogawa CQ1 folder now opens `MeasurementResult.ome.xml`; its
  `MeasurementResultMIP` and `MeasurementResultSum` projections open on their own.
  Before, the folder was refused as holding several datasets. `_parts.main_data` and
  `_parts.derived_sets` (in Rust `folders::main_data` and `folders::derived_sets`) give
  the split and the derived datasets, so a viewer can list them.
- **A third check that a TIFF belongs to its companion's set**: the TIFF's own UUID
  equals the companion's own UUID. CQ1's projection TIFFs embed their companion's XML
  and carry its UUID, while the companion lists them under fresh UUIDs; they were
  refused as "not in its set" and now open. The two earlier checks are unchanged.

### Fixed

- **An OME-TIFF holding its own plate opens without reading the whole file** (issue #40).
  Since 0.6.0 the companion parser in Rust read the whole file to look at its first 4
  bytes. With `plates=True`, the default, a Harmony stitched image of 8.2 GB was read
  entirely in 78 s, at 8.2 GB of memory. Now opening reads its headers: 1 MB for a file of
  583 MB, as with `plates=False`.
- **Such a plate keeps the resolution levels the file stores** (issue #40). When every
  plane its OME-XML lists is in the file itself (Harmony's stitched images, tifffile's
  one-file plates), the plate's fields are now the TIFF reader's own images, with their
  SubIFD levels. Before, they were read as a companion and had one level. Pixels and
  metadata are those of `plates=False`. With `axes="native"`, a field now has the TIFF's
  own axes, as with `plates=False`, instead of `tczyx`. A plate whose planes are in other
  files (CQ1's `MeasurementResult.ome.tif`) is still read as a companion, with one level.
- **A renamed OME-TIFF opens by its own UUID** (issue #40). An OME-TIFF that names itself
  under the name it was written with, under its own UUID, failed with "none of its
  images has any of its files" once renamed. When the file named is not there and the
  UUID is the file's own, its planes are now read from the file itself, as Bio-Formats
  matches files. A file of that name that is there is still read.
- **Reads on a caller's thread pool no longer hang under a small memory limit.** The
  read engine reserves a batch's memory and then waits for its own thread pool. A thread
  of a caller's rayon pool (dyna's, through microgate) runs the caller's other reads
  while it waits, and those reserved again on the same thread. With the budget full of
  such batches, every thread waited for room only it could give back. micro-glancer hung
  this way after a DICOM set the limit to 64 MB (found 2026-12-14). Now a thread that
  already holds part of the budget does not wait for more: it takes the room, even above
  the limit. A thread holding nothing still waits. The Python route's budget
  (`_memory.reserve`) follows the same rule. Tests: `reader/tests/nested_reserve.rs`
  (the rule, and the two-pool pattern that hung) and
  `test_a_thread_that_holds_part_of_the_budget_does_not_wait_for_more`.

### Faster

- **Plates of many fields open fast.** The file list of a TIFF set was searched linearly
  for every plane, and reading one image of a plate, a companion set, a Micro-Manager or
  MetaMorph set or a DICOM series rebuilt the facts of every image first. Both are gone.
  The Columbus plate of 10,640 fields opens in 0.83 s instead of 14 s, and microgate's
  first read no longer costs 23 s.

## 0.7.1 (2026-12-11)

Released with micro-reader-core 0.2.1; micro-reader-codecs is unchanged (0.0.8). Requires
micro-reader-core `>=0.2.1,<0.3` (was `>=0.2.0,<0.3`): `open`'s new `independent_files` is
micro-reader-core's.

### New

- **`open(path, independent_files=True)` reads a file of a set as an image of its own**
  (Workplan MR72). You get the file's own pixels and only the metadata that describes
  them, never the whole set. This is for joining files yourself, as eubi-bridge's
  aggregative conversion does.
  - An OME-TIFF member gets the set's metadata cut down to its own planes.
  - A MetaMorph or Micro-Manager plane gets only the metadata in the file itself. Until
    now these always opened the whole set, even with `multifile=False`.
  - A `CompositeWarning` names the set whenever the file belongs to one.
  - Refused: folders; a set's index files (companions, `.nd`, `metadata.txt`, plate
    indices); parts that are no image of their own; TIFFs whose images continue in
    other files.
  - The option is a stopgap until each multi-file format has its own policy.

  In Rust, `OpenOptions` has a new field `independent_files`.

- **A MetaSeries or Micro-Manager plane TIFF read on its own keeps what it records of
  itself.** This applies with `independent_files`, and also when the set's file is not
  next to it.
  - A MetaSeries TIFF (a member of a MetaMorph `.nd` set) names its channel after its
    `_IllumSetting_`, as the MetaMorph set names a wavelength that has no `WaveName`.
  - A Micro-Manager plane names its channel after the `Channel` in its own metadata
    (the ImageJ `Info` JSON, else tag 51123). It also takes its x / y pixel size from
    its `PixelSizeUm` when the file gives no other one; 0 means "no calibration" and
    gives none.
  - Only one-channel images are named this way, and only where the file's other
    metadata names nothing. OME-TIFF and NDTiff files are left as they were.

- **Reader crate: formats from outside micro-reader, and threads per read.**
  `Reader::open_format(path, format, backend)` opens a file read by a `FormatFile`
  implemented in another crate (microgate's OME-Zarr through ome-zarr-pyramid, Workplan
  MR70); its images are named and checked as any other file's. `File::read_with_threads`
  reads with a thread count for that read only, for callers that plan their own threads
  (dyna's engine through microgate). Rust API only; nothing changes in Python.

### Fixed

- **On the Rust route, an OME-TIFF member opened with `multifile=False` listed too many
  channels.** A member holding channel 1 of 3 named two channels: every channel from
  its first one on. It now names only its own, as the Python route always did.
- **On the Rust route, reads with `samples="keep"` were several times slower than
  reads with the samples as channels** (#37). They copied one value at a time to put the
  samples back together after each pixel, and through a buffer of their own. They now
  interleave whole rows on the read's threads, straight into the result. On
  CMU-1-Small-Region.svs, a 1024 × 1024 read went from 18 ms to 3.2 ms, against 3.0 ms
  with the samples as channels. This also speeds up `image.source`, which keeps the samples.
  The pixels are the same as before.

### Notes

- **JPEG 2000 tiles with YCbCr colour give the same pixels on every machine; tifffile on
  ARM differs from them on a few values.** This concerns Aperio TIFF compression 33003,
  for example. micro-reader converts YCbCr to RGB with OpenJPEG's formula as written,
  green being `Y - int(0.344 × Cb + 0.714 × Cr)`, computed with two roundings on every
  machine. imagecodecs (and with it tifffile) is compiled on ARM (Apple silicon, Linux
  aarch64) so that the sum is one fused multiply-add, which rounds once. For 14 of the
  65,536 (Cb, Cr) pairs, `int()` then lands one step apart. So on ARM, tifffile gives
  green 1 off from micro-reader on those values: on JP2K-33003-1.svs, 116 of 827 million
  values at full resolution. On x86 the two agree on every pixel. micro-reader keeps one
  answer for every machine, so that the same file gives the same pixels everywhere. A new
  test checks every (Cb, Cr) pair against imagecodecs on the machine running it, and
  expects exactly these 14 differences on ARM.

## 0.7.0 (2026-12-08)

Requires micro-reader-core `>=0.2.0,<0.3` (was `>=0.1.0,<0.2`): `File`, `Image`, the data
classes, the exceptions and the settings functions are micro-reader-core's classes now (see
Breaking changes). micro-reader-codecs stays `>=0.0.7,<0.1`; its 0.0.8 changes nothing in
Python (its stream decoder became usable from Rust, for the reader crate). Released with
micro-reader-core 0.2.0 and micro-reader-codecs 0.0.8.

### New

- **A Rust API, in the new Rust crate `micro-reader` (`reader/`).** Rust programs such
  as micro-glancer can now read files without Python. The read engine moved from
  micro-reader-core into this crate, and micro-reader-core now builds the crate into
  the Python module, so Python and Rust read with the same engine. The Rust API lists
  images as the Python API does with its defaults: axes `tczyx`, RGB samples folded
  into the channels, tiles separate or placed as one, and a plate read as one.
  - **Formats:** CZI; the TIFF family (OME-TIFF and its multi-file sets, ImageJ,
    LSM, FluoView, the TIFF slides, and OME-TIFF plates whose OME-XML places the
    images); OME companion files; ND2; Leica (LIF, LOF, LIFEXT, XLEF, XLIF, XLCF);
    Micro-Manager image-per-file acquisitions; MetaMorph `.nd` sets; Trestle; OIR;
    OIF and OIB; VSI and ETS; the HDF5 family (Imaris, BigDataViewer with its mosaics,
    ilastik, Luxendo experiments, Fiji HDF5) and CellH5; DICOM whole-slide images; the
    plates of Harmony, Columbus, CV7000 / CV8000, InCell, MetaXpress, Flex, ImageXpress
    HCS.ai (JDCE), Cellomics and scanR; and the single-file and slide formats: MRC,
    DeltaVision, NIfTI and Analyze, ICS / IDS, NRRD, KLB, ECAT 7, AmiraMesh, OBF / MSR,
    Becker & Hickl SDT, Hamamatsu DCIMG, Gatan DM3 / DM4, PicoQuant PTU, the raster
    formats (JPEG, PNG, BMP, GIF, PNM, PCX, TGA), MIRAX, Hamamatsu VMS and NDPIS, and
    FluoView tiling sets (`.omp2info`, tiles separate or placed). Every format micro-
    reader's Python API reads is now behind the Rust API.
  - **Folders:** a Luxendo experiment and a folder of DICOM whole-slide instances open
    as the Python API opens them; other folders return an error.
  - **As in Python:** a part of a composite opens its main file; `resolution` is in
    every index when any image is a pyramid; the bands of a lambda scan are one image,
    along c, each channel named after its wavelength (decision MR-5); a file that says
    nothing of its channels has that many unnamed ones; folded RGB channels are named
    and tinted ("<name> R", "G", "B") as the Python API names them.
  - **Pixel types:** int8, uint64, int64 and float16 join the types every format
    can give, so Leica's float16 FLIM images read.
  - **Checked:** `tools/reader_parity.py` compares the Rust API with the Python API
    on the sample folders, in image count, index, axes, pixel type, level shapes and
    the pixels (whole levels up to 64 MB, else 512 x 512 windows). Every file both
    open is identical:
    - CZI: 149 files, tiles separate and placed;
    - TIFF family: 2,996 files, the composites among them read since by their own
      formats;
    - OME companion files: 203 files from 7 sources, plates among them; OME-TIFF
      plates: 5 CQ1 files from 2 sources;
    - ND2: 518 files;
    - Leica: 206 files, tiles separate and placed;
    - Micro-Manager: 189 files from 3 sources;
    - MetaMorph: 210 files from 3 sources;
    - Trestle: 1 file from 1 source, against the current Python API (the older
      reference has no Trestle reader);
    - OIR: 71 files from 9 sources; OIF and OIB: 97 files from 6 sources; VSI and
      ETS: 33 files (125 images) from 6 sources;
    - HDF5, against the Python API reading with h5py alone: 87 files from the
      BigDataViewer, ilastik, Imaris multi-file, Luxendo and Fiji HDF5 samples, 22
      Imaris files from 4 sources, 12 BigDataViewer datasets as mosaics; CellH5: 2
      files from 2 sources;
    - DICOM whole-slide images: 254 files; on 20 more, both APIs give the same error
      on one damaged overview frame;
    - plates: 193 index files of Harmony, Columbus, CV7000 / CV8000, InCell,
      MetaXpress, Flex and JDCE; 4 Cellomics files from 2 sources; 3 scanR plates from
      3 sources, the older plates among them;
    - MRC: 5 files; DeltaVision: 16; NIfTI and Analyze: 29 (one more, of complex
      values, refused by both); ICS: 4 (one more refused by both); NRRD: 5; KLB: 3;
      ECAT 7: 4 (two gzipped files refused by both); AmiraMesh: 4; OBF / MSR: 11
      files, 48 images; SDT: 11; DCIMG: 76 files, up to 20 frames each; Gatan: 97
      files (37 more, of complex or RGB pixels, refused by both); PTU: 300 files, 3
      bins each; raster: 215 JPEG, PNG and BMP files (a CMYK JPEG refused by both)
      and 15 GIF, PNM, PCX, TGA, PNG and BMP files written for the check; MIRAX: 7
      slides, brightfield and fluorescence; VMS: 1 slide; NDPIS: 1 set; `.omp2info`:
      1 set, tiles separate and placed. These against the current Python API;
    - with `--meta`, the metadata too: pixel sizes and channel names agree on every
      format above that was checked with it.
  - **Shared with Python:** KLB's block reads (decode, cache, placing) moved from
    micro-reader-core's binding into the crate (`klb::KlbReader`), and a MIRAX region's
    read plan into micro-reader-formats (`mrxs::region_plan`); the Python module
    wraps them, so both APIs read these formats one way.
  - **Not yet:** the image names are the provisional ones that the Python API
    finishes (`_naming.py`); the CZI canvas is missing; the metadata gives pixel sizes,
    positions, channels and index values, but not yet the coordinate systems; a large
    PNG or JPEG decodes whole (the Python API reads one by rows); the parity check
    compares pixel sizes and channel names, not positions or wavelengths. VMS, NDPIS,
    `.omp2info`, Trestle and CellH5 were checked on fewer than three files from two
    sources.
- **`tools/reader_parity.py`:** float images that hold NaN compare equal where both
  APIs give NaN.
- **`import micro_reader` checks the micro-reader-core beside it.** pip installs the
  matching core, but an install that skips its dependency check (`--no-deps`, a pinned
  core in a requirements file, conda and pip mixed) can leave an older or newer one.
  micro-reader 0.7.0 on micro-reader-core 0.1.0 used to fail with "cannot import name
  'INDEX_NAMES'"; a core that had every name was used unnoticed. The import now stops
  with an `ImportError` that names both versions and the fix
  (`pip install 'micro-reader-core>=0.2.0,<0.3'`), on both routes.

### Breaking changes

micro-reader's classes are now Rust classes, defined in micro-reader-core, on both routes.
This release therefore takes a new minor version.

- **The data classes are no longer Python dataclasses.** `Metadata`, `Channel`,
  `Quantity`, `ReadStats`, `FileGroup`, `Grouping`, `Axis`, `CoordinateSystem`,
  `Transformation`, `Collection`, `Plate`, `Well`, `Field` and `Acquisition` keep their
  fields, constructors, equality, hashing, `repr` and pickling. A pickled or copied
  `Plate`, `Well` or `Field` has no `parent`, as one made with its constructor. However,
  `dataclasses.replace`, `dataclasses.asdict` and `dataclasses.fields` no longer work on
  them. Use `obj.__replace__(field=value)` instead of `dataclasses.replace` (on Python
  3.13 and later, `copy.replace(obj, field=value)` works too). They also have no
  `__dict__` any more, so `vars(obj)` fails; weak references to them still work.
- **`Quantity` is no longer a tuple.** It still unpacks (`value, unit = q`), indexes
  (`q[0]`), has a length of 2 and compares equal to `(value, unit)`. However,
  `isinstance(q, tuple)` is now False, and `json.dumps` no longer accepts a `Quantity`:
  write `[q.value, q.unit]` instead.
- **`Image.index` is a plain dict.** The `ImageIndex` class is gone, and so is its
  check that refused the old index name `"scene"` when it was stored on or read from an
  index. `File.select(scene=...)` still raises a `KeyError` that names `"series"`.
- **The exceptions and warnings are Rust classes.** Their names, base classes and
  messages are unchanged, and `except micro_reader.MicroReaderError` still catches every
  error of micro-reader.
- **`File` and `Image` are Rust classes by default.** So are `open`, `group_files`,
  `read_many` and the settings functions. A program cannot subclass them or replace their
  methods. The Python wrapper `micro_reader._rust_file` is removed. Setting
  `MICRO_READER_FILE=python` keeps the Python `File` and `Image` (`micro_reader._base`)
  for a few releases, for programs that build their own images; please report a file
  that reads differently, or slower, on the default.
  - **An `Image` takes no attributes of the caller's own.** `image.note = 1` raises
    `AttributeError`, and an image has no `__dict__`. A `File` still takes them
    (`f.note = 1`, `del f.note`), and `vars(f)` lists its attributes. Neither class has
    an instance `__dict__` slot: on Python 3.11, such a slot crashed the garbage collector.
  - **The route switches of 0.6.0 need `MICRO_READER_FILE=python` now.** The Rust
    classes read every format in Rust, so `MICRO_READER_ROUTE=python` and
    `MICRO_READER_<FORMAT>=python` (for example `MICRO_READER_CZI=python`) change
    nothing on their own. Set `MICRO_READER_FILE=python` as well to read a format with
    its Python reader.
  - **Measured:** on 493 files of 40 format families (EL10 cluster node, real data), the
    Rust classes open files in 0.71 of the Python classes' time (median), read in 0.97,
    and read small windows in 0.25 (16 x 16) and 0.61 (256 x 256), with identical pixels,
    no file refused by one route only, and nothing left alive after `close()`. What was
    still slower: whole raster pictures by 1 to 2 ms, a 256 MB `.omp2info` read by 15%,
    and the one VMS slide by 25%.
  - **Faster reads in the crate (the default route and the Rust API):** the shared
    placing step copies whole runs, reads straight into the output where it can, and no
    longer zeroes the whole output before every read of the single-file formats; one
    channel of an RGB image reads only that channel's samples (DICOM, VSI, the raster
    formats, NIfTI); PTU gathers its counts in the output's order; AmiraMesh, DCIMG, ECAT
    and NRRD read whole planes or slabs straight into the output. Before these, the
    crate read AmiraMesh blocks 73 times slower than the Python route, PTU 4.7 times and
    DCIMG 2.2 times.

### Fixed

- **Members of an OME-TIFF set opened alone no longer hold a copy of the companion's
  metadata each.** `open(member, multifile=False)` on a `BinaryOnly` stub shares the one
  parse of its companion, as before, but each open member also summarised the whole
  companion XML again and kept that summary. The summary is now worked out once per
  parse and shared. On a set of 4,000 stub TIFFs with a 671 KB companion, as eubi-bridge
  joins them, an open member held 433 KB and took 27 ms to open; it now holds 19 KB and
  opening 1,024 of them takes 1.7 s instead of 27 s. A join that keeps 1,024 members open
  needed about 430 MB more than it planned for. This was in 0.6.0 too, on both routes.
  A new test, `tests/test_open_member_memory.py`, guards against the kind of bug: for
  OME-TIFF companion sets, CellVoyager CV7000 and Harmony plates, an open member of a set
  32 times larger may hold at most twice what one of the small set holds. It measures the
  process's own memory, so Rust's allocations count; the test extra needs `psutil` for it.

## 0.6.0 (2026-12-02)

Requires micro-reader-codecs `>=0.0.7,<0.1` (was `>=0.0.6`) and micro-reader-core
`>=0.1.0,<0.2` (was `>=0.0.1,<0.1`). Released with micro-reader-codecs 0.0.7 and
micro-reader-core 0.1.0.

Every format is now parsed and read in Rust, by micro-reader-core, by default. A speed
session on 354 files of 26 format families found every family's reads at or below the
earlier Python readers' time, with identical pixels (see Changed). The Python readers stay
for a few releases: `MICRO_READER_ROUTE=python` uses them for every format and
`MICRO_READER_<FORMAT>=python` for one. Please report a file that reads differently, or
slower, on the default route. New formats, read in Rust only: DICOM whole-slide images,
3DHISTECH MIRAX, Hamamatsu VMS and DCIMG, CellH5, PicoQuant PTU, NRRD, Gatan DM3 / DM4,
NIfTI and Analyze 7.5, ECAT 7, AmiraMesh, Abberior OBF, Becker & Hickl SDT, and GIF, PNM,
PCX and TGA.

### New

- **Hamamatsu DCIMG (.dcimg)**, read in Rust only. The new module `dcimg` of
  micro-reader-formats follows lens-biophotonics' dcimg (MIT), and the new backend
  `dcimg` wraps it. The format is not published.
  - **Images:** one per frame (index `sequence`: the file does not say whether frames
    are time points or planes), uint8 or uint16; the old (version 7) and new layouts,
    padded rows, frame footers.
  - **The first 4 pixels:** many cameras overwrite the first 4 pixels of one line of
    each frame with a time stamp and keep the values elsewhere in the file. They are put
    back, as the reference does. The line comes from the sensor crop record. That record
    is not always at the place the reference reads it, so it is found by its frame size:
    the OME samples hold it at bytes 680 and 688, where the reference's 712 would leave
    the time stamp in place. Without a crop record the pixels are read as stored, with a
    warning.
  - **Checked** on the five OME sample sets (old and new layout). In the fixed lines no
    time stamp is left, and the restored pixels match their neighbours. Written files of
    both layouts read back identical. The reference was not run (not installed).
- **Becker & Hickl SDT (.sdt)**, read in Rust only. The new module `sdt` of
  micro-reader-formats follows the layout of Christoph Gohlke's sdtfile (BSD-3), and the
  new backend `sdt` wraps it.
  - **Images:** one per histogram bin (index `lifetime`, the bin's time in
    `metadata.index_values`), as for PTU. The image blocks are along c when they share
    one shape, else each block is its own series.
  - **Data:** u16, u32 and f64 counts, raw or ZIP (deflate). A block is decoded as a
    stream, so bins are read in groups of up to 256 MB. All 4096 bins of the OME sample
    (two 2 GB blocks in a 30 MB file) take about a minute.
  - **Left out, with a warning:** blocks that are no image of histograms (single decays,
    FCS, MCS) and LZ4 blocks.
  - **Checked** on the OME sample: its first pixels equal a decode of the same ZIP member
    with Python's own zlib. Written files read back identical (raw and ZIP, both block
    header revisions). sdtfile itself was not run, because it is not installed.
- **Abberior / Imspector OBF (.obf)**, read in Rust only. The new module `obf` of
  micro-reader-formats follows the layout of Bio-Formats' OBFReader (BSD), and the new
  backend `obf` wraps it.
  - **Images:** one per stack, named by the stack; the axes from the dimension labels
    (X, Y, Z, T, C) in the stored order, e.g. `tzyx`. Stacks micro-reader does not read
    are left out with a warning: lifetime histograms (SPCM), and labels it does not know.
  - **Data:** raw and zlib, contiguous (stack versions up to 5) and chunked (version 6),
    entered at the nearest flush point for a read. Samples an acquisition stopped before
    writing read as 0, with a `MissingImagesWarning`.
  - **Pixel size:** length / size in each dimension's SI unit (metres, seconds).
  - **Checked** on the OME samples. Raw stacks are identical to their bytes, and zlib
    stacks to a whole-stream zlib decode. The chunked v6 files are identical to the v4
    files of the same data. Written files read back identical: raw and zlib, chunked,
    flush points, short writes.
  - **Not read:** the older Imspector `.msr` format (`CDataStack`, the OME sample
    zenodo-10476252), and the OME-XML in the file's metadata (its keys are listed).
- **AmiraMesh / Avizo lattices (.am)**, read in Rust only: the new module `amira` of
  micro-reader-formats reads the text header and the data sections; the new backend
  `amira` wraps it.
  - **Images:** one per `Lattice` field, its components along c; surfaces and other
    AmiraMesh objects are refused.
  - **Encodings:** raw in either byte order, HxZip (also with the size 0 Avizo writes),
    HxByteRLE and ASCII. A compressed field is decoded whole on its first read and kept.
  - **Pixel size:** the top-level `BoundingBox` of a uniform lattice ((max - min) /
    (n - 1)), in the unit of `Units { Coordinates }`. Without a unit there is no pixel
    size: none is assumed.
  - **Checked** on the three OME sample sets. Amira's and MIB's exports of BF_Check.tif
    are identical to that TIFF, and the electron tomogram gets 25.72 Å, as its embedded
    MRC header says. Written files of every type and encoding read back identical.
- **GIF, PNM, PCX and TGA**, read in Rust only: the module `raster` of
  micro-reader-formats reads their headers (new module `raster::more`), the new module
  `raster` of micro-reader-codecs decodes them, and the backend `raster` reads them
  whatever `MICRO_READER_RASTER` says.
  - **GIF:** every frame along t, drawn on the logical screen as GIF specifies
    (position, transparency, disposal). One palette for every frame: its indices (or
    greys). Frames with palettes of their own: each frame's palette applied, greys when
    every palette is grey, else R G B. Restore-to-previous on the first frame restores
    the empty screen, as GIF says; Pillow keeps the frame's pixels there.
  - **PNM:** `P1` to `P6`, binary and ASCII; the stored values (`maxval` is a fact).
    PBM bits as stored: 1 is black.
  - **PCX:** 1, 2, 4 and 8 bits on one plane, 16 colours on four planes, 24 bits.
  - **TGA:** colour-mapped, true-colour and grey, raw or run-length encoded, any
    orientation. Read by a valid header with TGA 2.0's signature or a TGA extension.
  - **Checked against Pillow** on files Pillow writes of every mode (GIF animations
    with partial, transparent and disposed frames among them): every value is
    identical. Not checked: 15 and 16-bit TGA colours (Pillow does not write them).
- **Zeiss SEM TIFFs (Bio-Formats' LEO files): their pixel size.** Tag 34118 is parsed in
  Rust (`tiff::meta::zeiss_sem`), on both TIFF routes; the pixel size is its
  `Image Pixel Size` (the stored image's), else the field width over the image width.
  `File.format` is `zeiss-sem`. Checked on the five OME samples against tifffile's
  parse: the pixels were already read; the pixel sizes are new. The "wrong scale bar"
  sample of Bio-Formats PR 4353 gets 1.595 µm, the image's, not the scan's 3.19 µm.
- **ECAT 7 (.v, CTI / Siemens PET image files)**, read in Rust only: the new module
  `ecat` of micro-reader-formats reads the main header, the matrix directory and the frame
  subheaders, and reads the voxels; the new backend `ecat` wraps it.
  - **Axes:** t (one matrix per frame), z, y, x; every frame must have the same size and
    data type.
  - **Values:** the stored ones, in the stored voxel order. Each frame's scale factor, the
    calibration factor, the data units and the patient orientation are kept as facts and
    not applied.
  - **Pixel size:** the voxel size (cm, given in µm); t when the frames start at an even
    step.
  - **Data types:** bytes, VAX and Sun integers, IEEE floats. VAX integers are read little
    endian, the VAX's own order; nibabel reads them big endian, so the two disagree on
    such files (none among the samples).
  - **Checked against nibabel** on the OME sample and on written files of every data type
    with a chained matrix directory: every value is identical.
  - **Not read:** VAX floats, gated files, several bed positions, and the non-image file
    types (sinograms, attenuation and normalisation files) are refused with a message.
- **NIfTI (.nii, .nii.gz, .hdr + .img) and Analyze 7.5** (Workplan MR46), read in Rust
  only: the new module `nifti` of micro-reader-formats reads the header and the data, and
  the new backend `nifti` wraps it.
  - **Headers:** NIfTI-1 and NIfTI-2 in either byte order, single files and pairs, gzip;
    Analyze 7.5 `.hdr` files without the NIfTI magic.
  - **Axes:** x, y, z, t from `dim`; the fifth dimension (components) is c; RGB and RGBA
    voxels are colour samples.
  - **Values:** the stored ones. `scl_slope` and `scl_inter` are kept in the original
    metadata and not applied.
  - **Pixel size:** `pixdim` in the unit of `xyzt_units`.
  - **Checked against nibabel** on the nine NIH test files from the OME downloads, and on
    written files of every kind: every value is identical.
- **Gatan Digital Micrograph (.dm3, .dm4)** (Workplan MR45), read in Rust only: the new
  module `gatan` of micro-reader-formats parses the tag tree and plans the reads; the read
  engine reads the pixels.
  - **Images:** each image of `ImageList` except Digital Micrograph's thumbnail. The third
    axis is z or t by its calibration's unit; otherwise it is the `sequence` index.
  - **Metadata:** the pixel size per axis from `Calibrations` (µm, nm, Å and so on;
    reciprocal units are left out). Every tag is kept in the original metadata.
  - **Checked against ncempy** on the 18 OME samples (image.sc 36590: the SEM montages
    Bio-Formats 6.4 could not read, and 10000 x 10000 scans): every pixel and pixel size is
    identical, and reads take 40% of ncempy's time.
  - **Not read:** complex and RGB images.
- **NRRD (.nrrd, .nhdr)** (Workplan MR44), read in Rust only: the new module `nrrd` of
  micro-reader-formats parses the header and reads the data, and the new backend `nrrd`
  wraps it.
  - **Data:** attached or detached (one data file, a `LIST` or a `%d` pattern of files);
    raw, gzip, text and hex encodings; `line skip` and `byte skip` (-1: the file's last
    bytes); either byte order. bzip2 is refused.
  - **Axes:** spatial axes (by `kinds`, else by a space direction that is not `none`, a
    spacing or an axis minimum that is not NaN) are x, y, z; `time` is t; the first other
    axis is c, or the colour samples when it is the fastest axis and its kind a colour. A
    file that marks no axis has x, y, z first, and a further axis is the `sequence` index.
  - **Pixel size:** the space directions' lengths, else the spacings, in the header's units.
  - **Checked against pynrrd** on the six OME samples (tensor volumes, a gzip-attached file,
    a diffusion series): every value is identical.
- **PicoQuant PTU (.ptu)** (FLIM photon records; Workplan MR43), read in Rust only: the
  new module `ptu` of micro-reader-formats counts the photon records into an image
  histogram, and the new backend `ptu` wraps it.
  - **Images:** one per delay-time bin (index `lifetime`, the delay in
    `metadata.index_values`), axes `tczyx`, uint16 photon counts. Bins run up to the largest
    delay time a photon has; channels run from the first to the last with photons; incomplete
    first and last frames are left out. These are ptufile's rules.
  - **Records:** T3 records of PicoHarp, HydraHarp (v1, v2), TimeHarp 260 and MultiHarp;
    line and frame markers, bidirectional and sinusoidal scans, z-stacks.
  - **Metadata:** the pixel size (`ImgHdr_PixResol`; z from `ImgHdr_PixResolZ`), and the
    time step when there are several frames.
  - **Checked against ptufile** (the reference) on 300 sample files (Leica Stellaris and
    PicoQuant SymPhoTime): every count is identical. The whole histogram takes about the
    same time as ptufile's (42 s against 50 s for the 300 files, on a busy machine).
  - **Not read:** T2 records, point and line measurements, and images without line markers.
- **Hamamatsu VMS slides (.vms)** (Workplan MR41), read in Rust only: the new module `vms` of
  micro-reader-formats and the new backend `vms`.
  - **Images:** the scan, its levels the grid of JPEG files and the map file, then the macro
    image. OpenSlide also offers the grid decoded at 1/2, 1/4 and 1/8 scale; those are not
    stored, and are left out.
  - **Tiles:** each JPEG is cut at its restart markers (one restart interval by one MCU
    row) and decoded alone with its header patched to the tile, as for NDPI. The tiles'
    starts come from the optimisation file where the restart marker is where it says, else
    from scanning the row, once.
  - **Pixel size:** `PhysicalWidth` / `PhysicalHeight` (nm) over the scan's size.
  - **Checked against OpenSlide** on its CMU-1 test slide: identical pixels in every region
    compared, the same size, pixel size and macro image, and the map is OpenSlide's level 3.
    Regions read again are twice as fast as OpenSlide.
  - **Not yet:** the slide's JPEG files are not parts of it (opened alone, each is a plain
    JPEG); VMU (uncompressed) slides.
- **CellH5 (.ch5)** (CellCognition's HDF5 layout; Workplan MR40), read in Rust only: the
  new module `cellh5` of micro-reader-formats reads it with the crate's own HDF5 reader (no
  h5py), and the new backend `cellh5` wraps it.
  - **Images:** one per position (`sample / plate / experiment / position / image/channel`),
    axes `ctzyx`, named "<plate> <well> <position>".
  - **Metadata:** channel names and colours and the voxel size from
    `/definition/image/channel`; the time step from the frames' stamps, only when they rise
    from every frame to the next (the IDR sample stamps when its frames were written: 93
    frames in 4 s).
  - **Reads:** planned in Rust; the chunks are decoded by the read engine's new "hdf5"
    codec. On the IDR sample (idr0013) every pixel is identical to h5py, and the whole image
    reads in a quarter of h5py's time.
  - **Not read:** segmentation (`image/region`), objects and features.
- **3DHISTECH MIRAX slides (.mrxs)** (Workplan MR34; eubi issue #72), read in Rust only:
  the new module `mrxs` of micro-reader-formats parses `Slidedat.ini`, `Index.dat` and the
  position map and places the tiles, and the new backend `mrxs` wraps it as DICOM's does.
  Bio-Formats does not read MIRAX.
  - **What opens:** the `.mrxs`, its folder, or any file in the folder: the slide.
  - **Images:** the scan as a pyramid of its zoom levels, then the macro, label and thumbnail
    images (named by their role, as OpenSlide names them).
  - **Brightfield and fluorescence:** brightfield slides are RGB. Fluorescence slides have one
    channel per filter, named and coloured from Slidedat.ini; the filters are the components
    of the stored images (`STORING_CHANNEL_NUMBER` 0, 1, 2: blue, green, red). OpenSlide shows
    those components as an RGB picture.
  - **Geometry as OpenSlide's:** the level sizes, the camera positions from the position map
    (also deflate-compressed, slide version 2.2), the overlaps and the drawing order (later
    tiles cover earlier ones). Where no camera image lies, a brightfield scan has the slide's
    fill colour and a fluorescence scan 0.
  - **Checked against OpenSlide** on its five public test slides (CMU-1 and two of its quick
    saves, two fluorescence slides; `tools/mrxs_parity.py`): the first level is identical
    pixel for pixel, as are all associated images. At the other levels OpenSlide resamples
    tiles placed between pixels and micro-reader places them at the nearest pixel, so a few
    pixels differ by a few levels (median 2-4).
  - **Speed:** 1024 x 1024 regions of the first level of CMU-1 read in about two thirds of
    OpenSlide's time.
  - **Not read yet:** slides of BMP images (refused by name).
- **DICOM whole-slide images** (VL Whole Slide Microscopy Image; Workplan WP18, DCM4).
  `micro_reader.open` reads them, and they are the first format micro-reader reads through its
  Rust model (Workplan WP20, decision MR-11): micro-reader-core builds the images, levels,
  metadata and positions, and plans every read for the engine. The new backend `dicom` only
  wraps that model.
  - **What opens:** a folder opens every whole-slide series in it and one level down. A DICOMDIR
    opens the whole series of every instance it lists. One instance opens its series
    (decision DCM-7).
  - **Images:** each series gives its main pyramid, then an extended-focus pyramid named
    "extended focus" (DCM-5), then its label, overview, macro, thumbnail and map images, named
    by their role. Channels and focal planes stored in separate instances are joined, and so are
    the parts of a concatenation. TILED_FULL and TILED_SPARSE frames are both read, and a tile
    that is not stored reads as 0.
  - **Decoding:** JPEG (baseline, extended, lossless), JPEG 2000 and uncompressed frames, on the
    engine. JPEG-LS, RLE and HTJ2K are refused by name (DCM-4, DCM5).
  - **Coordinates:** there is one slide coordinate system per Frame of Reference. An image that
    is turned or mirrored on the slide, as every sample is, gets an affine edge into it in
    `File.coordinate_transformations`, in millimetres (DCM-6). The first pixel's recorded slide
    position is `metadata.stage_position`, because the corner-or-centre convention is not
    verified yet.
  - **Metadata:** pixel sizes, channel names and illumination wavelengths are read. The UIDs,
    transfer syntaxes and the specimen-label flags of DCM-9 go in the image's `_extra`, and the
    role goes in `_role`, until image roles are public (MR2). Nothing the de-identification
    profile lists is read, except UIDs (DCM-8).
  - **Checked against pydicom** (with Pillow decoding) on every whole-slide sample: 27 folders,
    88 images, 736 frames on 249 of 255 levels. 83 images are identical. JPEG 2000 stored as
    YCbCr is within 1, and the four 4:2:0 JPEG map images are within 3 (a difference between
    the two JPEG decoders). One damaged overview is refused, and pydicom cannot decode it either.
  - **Not yet:** reading several images in one engine call (`read_many`) copies each DICOM
    image's read; the other DICOM images (CT, MR and the rest) come with DCM7.
- **micro-reader-core: a DICOM parser** (Workplan WP18, DCM3). It is the first module of
  the new Rust crate `micro-reader-formats` (`formats/`): micro-reader's format parsers
  in pure Rust, one module per format, shared with micro-glancer (decision MR-12).
  In Python it is `micro_reader_core.DicomFile`.
  - **What it reads:** a file's structure, without reading pixels. That covers every
    transfer syntax's element encoding (implicit and explicit VR little endian,
    explicit VR big endian, and deflated data sets), sequences of any depth with
    defined or undefined length, and encapsulated pixel data.
  - **Frames:** it gives each frame's byte ranges for read plans, from the Extended
    Offset Table, the Basic Offset Table, or the fragments themselves.
  - **Values:** Python receives only the elements it asks for, as plain values.
  - **Identifying attributes:** the attributes the DICOM basic de-identification
    profile lists (PS3.15 E.1-1, less what its Retain UIDs Option keeps) are refused
    and left out of `elements()`. This is decision DCM-8.
  - **Tables:** the data dictionary, the UID registry and the de-identification
    table are generated from the 2026e edition of the standard.
  - **Checked against pydicom:** on all 839 sample files, 837 match pydicom exactly,
    in structure, raw element bytes, converted values and frame bytes. The other two
    are rejected on purpose: one has a stray byte before its first element, and in
    the other a value is cut short inside a nested sequence. The parser names the
    place.
  - **Speed:** the 839 files parse in 0.6 s, against pydicom's 1.9 s for a lazy
    read. A whole-slide base level with 8,004 tiles is indexed in 30 ms.
- **CZI is read through its Rust model** (Workplan RP1, the second format after DICOM).
  micro-reader-core builds the images, mosaics, pyramid levels, channel parts, plates and
  metadata, and plans every read for the engine. The `czi` backend wraps that model.
  - **Structure:** Rust reads the header, the subblock directory, the attachment directory,
    and recovers damaged files whose directory and data disagree
    (`micro_reader_core.czi_structure`).
  - **Checked against the Python reader** on all 151 CZI sample files, with tiles separate and
    as a mosaic: all 302 are identical. The check covers images, names, index values, every
    pyramid level with its zoom and origin, parts, plates, damage, metadata, and the pixels of
    every level. The whole check took 478 s on the Rust model and 563 s on the Python reader.
  - **Chunked subblocks and large subblocks on the engine too** (Workplan MR56). The engine
    decodes CZI's chunked compression (7) itself, with a new `chunked-czi` codec: zstd or LZ4
    chunks with hi-lo packing. A compressed subblock is now decoded whole when it fits the
    memory budget, as TIFF segments are. Only a subblock larger than the whole budget, or
    JPEG XR when the engine is built without jxrlib, still sends the file to the Python
    reader. None of the 151 samples does.
  - **The Python reader stays available:** set `MICRO_READER_CZI=python` to use it. It is the
    reference the checks compare against.
- **micro-reader-core: the TIFF port's first stages** (Workplan MR25). Rust reads a TIFF
  file's structure, its pages and its series as tifffile does: classic TIFF, BigTIFF and NDPI.
  The series kinds covered are uniform, generic, ImageJ, shaped, NDTiff, OME (also across
  several files), ScanImage, STK, LSM, Micro-Manager stacks, NDPI, SVS, QPI and SCN.
  - **Checked against tifffile** on 1304 sampled TIFF files (5 per folder). The structure and
    the series are identical on all of them except 18 that both refuse. The pages differ only
    on NDPI's JPEG restart markers, which are not ported yet.
  - **Also ported and checked against tifffile:** every tag value, NDPI's JPEG restart markers
    as tiles, the series names, and the file metadata micro-reader reads. That metadata covers
    ImageJ (the description and the IJMetadata tags), MetaMorph STK (the UIC tags), Zeiss LSM
    (CZ_LSMINFO and its channel colours, wavelengths, time stamps and positions), the
    Micro-Manager header, ScanImage's frame data and ROI groups, and MetaSeries.
  - **The Rust route** (`MICRO_READER_TIFF=rust`, the default since this release) reads TIFF
    through the Rust model. A stand-in for
    tifffile's objects lets micro-reader's TIFF code plan and decode as before. Files whose
    parse warns and kinds not ported yet still open with tifffile. Segments that only
    tifffile's decoders read are decoded with tifffile's decoder for the same page. The whole
    test suite passes in this mode.
  - **Faster than tifffile** when opening a file and reading its metadata. On 620 sampled
    files Rust mode takes 2.71 s against 3.73 s, and every series kind is faster: Zeiss LSM
    takes 0.13 of tifffile's time, ScanImage 0.35, NDPI 0.37 and Micro-Manager stacks 0.50.
    Nothing is computed before it is needed. A file that only points to its set's metadata
    file no longer computes its own series. The OME-XML that micro-reader's metadata reads
    is now parsed in Rust. The members of OME and plate file sets open through the Rust
    model too.
  - **Ventana BIF and Philips TIFF** series are ported, including Philips' corrected sizes of
    its padded pyramid levels.
  - **Checked against tifffile on all 70,061 TIFF files of the samples**: the pages, tag
    values, series and file metadata are identical, except 73 files that both refuse. The
    IJMetadata and Micro-Manager tags are also identical, on the 189 and 122 files that have
    them. A page without tags now reads as tifffile reads it (no shape, no data).
  - **TIFF stays on tifffile by default** until the port matches it on the real-data matrix
    (decision V-3).
  - **MD Gel files with scaled values read as the measured ones** (decision MR-18; they read
    as meaningless numbers before): MDFileTag 2 (square roots) and 128 (divided by a scale)
    give float32, the stored values squared times ScalePixel or times ScalePixel, as
    tifffile's transform computes them, with a `StoredValuesWarning`; on both routes, on
    the Rust route decoded by the read engine (`Codec(scaled=...)`).
  - **The images and their reads are made in Rust too** (Workplan MR56, first stage): on the
    `MICRO_READER_TIFF=rust` route the new module `tiff::model` decides which series are
    images, makes the images and plans every read for the engine, and the new
    `backends/_tiff_model.py` only wraps them.
    - **Decided in Rust:** an ImageJ acquisition that stopped early, LSM previews left out,
      and the whole-slide rules. The slide rules are the series kept and their names, Leica
      SCN macros, and the tile placement of Ventana DP 200 and iScan BIF scans. The axes and
      indices are decided there too, with `rename`, as are the pyramids, Micro-Manager
      position labels and missing positions, ScanImage frames as time, the truncation
      checks and every refusal and warning of opening.
    - **Planned in Rust:** strips and tiles, uncompressed strip runs, separate sample planes,
      series stored as one block, pages in other files (Micro-Manager, NDTiff, OME sets),
      missing pages and segments read as the no-data value, and BIF's composed levels.
      `read_many` puts the rows of many images in one engine call.
    - **The read engine decodes what fell back** (MR56 stage 3): LZMA / xz segments (new
      `decode::lzma` in micro-reader-codecs on lzma-rs, pure Rust, MIT), packed samples (1 to
      32 bits, unpacked as micro-reader's TIFF reader unpacks them: whole bytes of a
      little-endian file assembled little-endian, anything else as one bit stream), and
      FillOrder 2 (the stored bits reversed). A segment is decoded whole when it fits the
      memory budget (a quarter of the RAM by default), holding its share while it decodes.
      Of the 70,068 TIFF-family sample files, every one micro-reader reads is now read on the
      model; the others are not TIFF files (macOS `._` files) or damaged, and both routes
      refuse them.
    - **File sets read through Rust** (MR56 stage 4): a file set's members open as plain
      pages on the model (`tiff.open_pages` / `pages_file`), and the new `tiff::fileset`
      plane set (`micro_reader_core.PlaneSet`) opens members on demand, checks every page
      (and, for an OME companion, each member's UUIDs and page sizes, with the same
      errors), and plans every read of a set's image -- companions, MetaMorph `.nd`,
      Micro-Manager image-per-file, Flex and the plates whose planes are TIFF files
      (Harmony, CellVoyager, InCell, MetaXpress, ScanR, JDCE) -- as one engine call across
      its members, `read_many` included. A member the engine cannot decode sends its set
      back to the Python path. `File.check_members` asks the plane set too, so no member
      opens in Python for the check.
    - **OME companions are made in Rust** (new module `companion_files`,
      `micro_reader_core.CompanionFiles`): a companion's images, plates and metadata (the
      members' own metadata filling what the companion lacks), a member opened alone (its
      block of the companion), the `BinaryOnly` stub followed to its metadata file, an
      OME-TIFF whose XML lists planes in other files, the OME plate check and the older
      ScanR plate, all with the Python path's warnings and errors. A companion is parsed
      once per process, as before.
    - **Every series kind of tifffile in Rust** (MR56 stage 5, new module `tiff::rare`):
      Olympus FluoView and SIS, NIH Image, MD Gel, EER, Argos AVS, Trestle, Mikroscan,
      Motic, Huron, Indica Labs, GeoTIFF and FLIMage, as tifffile 2026.11.26 builds them; no
      file opens with tifffile for its kind any more. The kinds are recognised by
      tifffile's own tests now (Mikroscan, Motic, Trestle, Huron, AVS, EER and MD Gel were
      recognised by other ones: the OpenSlide Trestle slide read as a generic TIFF). EER is
      decoded by the read engine on the model, its frames along t. Where tifffile raises
      on a file's series, the older route reads it, so the error is the same.
    - **The TIFF owner rules in Rust** (`tiff::owners`; `owner_part("tiff", ...)`,
      `tiff_may_own`, `tiff_may_index`, `tiff_worth_opening`): NDTiff datasets and
      Micro-Manager stacks, and which OME-TIFFs `group_files` opens as indexes.
    - **The Rust route needs no tifffile** (MR56 stage 6): it opens and reads every file
      without it, with every format's switch on (the suite passes with tifffile blocked
      for micro-reader, `MICRO_READER_TEST_NO_TIFFFILE=1`). Without tifffile, a compression
      only tifffile decodes is refused by name when read (`pip install tifffile
      imagecodecs`), a file the Rust parser refuses gets the parser's reason, and series
      tifffile would raise on are refused naming their metadata. OIF / OIB planes stored
      compressed are decoded in Rust (`OifModel.decode_plane`). The route of a switch that
      is not set comes from one table, `micro_reader._routes.DEFAULTS` (TIFF: Python until
      the speed session).
    - **Still on the older route:** tifffile's own codecs (CCITT, LERC, JPEG XR in TIFF and
      others; no sample uses them), a segment larger than the whole memory budget, and
      series tifffile raises on. The MetaMorph and Micro-Manager
      members' tags come from the Rust parser on this route; reading what they mean in
      Rust is those formats' own ports (`MICRO_READER_METAMORPH` /
      `MICRO_READER_MICROMANAGER`).
    - **The metadata is read in Rust too** (MR56 stage 2, new module `tiff::metadata`), with
      the rules and order of `_tiff_metadata`: OME-XML (sizes, the planes' time stamps over a
      declared increment with the same warning, channels, the first plane's stage position,
      Modulo lambda and lifetime values), Zeiss LSM, ImageJ, MetaMorph STK, MetaSeries,
      NDTiff, the slide formats (SVS, SCN, BIF, QPTIFF and Philips, positions on the slide),
      Zeiss SEM, and the resolution tags (centimetres only), ScanImage's frame rate and an
      Imaris export's z step. Companion files read their members' own metadata from it.
    - **Checked:** the whole suite passes on this route, and the new tests/test_tiff_model.py
      compares both routes on files of every layout tifffile writes. On the real TIFF samples
      the images, names, indices, levels, metadata and pixels are identical on both routes.
- **micro-reader-core: ND2 read in Rust by default** (Workplan RP2). Rust reads an ND2
  file's structure: the chunk map, Nikon's CLX-lite metadata (or XML in version 2 files),
  the attributes and the experiment loops. A frame's data range is read from its chunk
  header when first needed, as the Python parser does.
  - **The metadata is computed in Rust too:** pixel sizes, channels with their names,
    colours and wavelengths, the position of the first pixel, the XY points and their names,
    the stored order of RGB samples, and the frame interval from the frames' stamps. Where
    the Python code would raise on a value of an unexpected type, Rust leaves the value to
    it, so the error stays the same.
  - **Checked against the Python parser:** the structure and metadata of all 512 version 2
    and 3 sample files are identical (`tools/nd2_parity.py`, `tools/nd2_meta_parity.py`). End
    to end (`micro_reader.open` both ways, images, metadata and pixels), the 127 single files
    and all 391 plate files are identical, opened alone and as plates (point plates and
    NIS-Elements well-plate runs).
  - **Rust is the default.** `MICRO_READER_ND2=python` keeps the Python parser, which stays
    the reference in tests (`tests/test_nd2_rust_metadata.py`). Well-plate runs use the
    same parser as single files.
  - **Speed:** opening a file and reading every image's metadata takes 0.76 s on Rust
    against 1.12 s on Python over the 512 files. Two quadratic searches (the chunk map and the
    frame list, by name) are gone, which helps files of many frames; the same fix went into
    the Leica block list. An uncompressed frame of several channels is now read once for all
    of them, not once per channel.
  - **The whole model in Rust now** (Workplan MR56, decision MR-17). The new module
    `nd2::model` of micro-reader-formats builds what backends/nd2.py and _nd2_run.py built
    in Python:
    - the checks of opening and their warnings;
    - the images, with their names and labels and RGB samples in R, G, B order;
    - the plate of a file whose XY points are named after wells;
    - NIS-Elements well-plate runs: the run's files, its fields and its layout, taken from
      the job definition or else guessed, with the same warnings and refusals;
    - each image's metadata and every read plan.

    The new backend module `_nd2_model.py` only wraps them. On this route no ND2 frame is
    read by Python any more:
    - **Padded rows:** rows padded to a size that is not a whole number of pixels (21
      samples) are read by the engine. Its codecs take a stored row size, `row_bytes`.
    - **Legacy ND2:** the version 1 and 2 files (JPEG 2000 box files) are read by the new
      module `nd2::legacy`: the box map, Nikon's old XML dialect, the experiment loops and
      their sizes from the text description, and the metadata.
    - **Large legacy frames:** a frame too large to decode whole is decoded by area. The
      engine's JPEG 2000 codec has an `area` mode that decodes only each read's rectangle,
      in bands within the memory budget.
    - **Name tests in Rust:** `sniff` and `may_index` (the well-plate run file name) run in
      Rust on this route.
  - **What changes:** a metadata value of an unexpected type raised Python's `TypeError`.
    The file's metadata is now refused by name with `CorruptFileError` ("its metadata
    cannot be read (...)"). A lossy file is refused at opening, as before.
  - **Checked:** all 512 version 2 and 3 samples, alone and with `plates=True`, and the 3
    well-plate runs give 639 comparisons, all identical: images, names, labels, indices,
    plates, coordinate systems, warnings, metadata and pixels (`tools/nd2_model_parity.py`).
    The 6 legacy samples are identical too.
  - **The hybrid module:** `backends/_nd2_rust.py` (Python's parser class fed by Rust) and
    `tools/nd2_meta_parity.py` are no longer used.
- **micro-reader-core engine: one channel of interleaved samples** is copied with a strided
  pass per sample instead of one copy call per pixel.
- **micro-reader-core: Leica files read in Rust by default** (Workplan RP3). Rust reads a
  Leica file's structure (`micro_reader_core.lif_structure`, `LifModel`).
  - **What it covers:** the LIF, LOF and LIFEXT containers with their XML and memory blocks,
    XLIF frame files, and XLEF and XLCF references (URL-quoted, in any letter case, with cycles
    refused). For every image element it gives the memory block and the layout of its samples.
  - **No XML parsed in Python any more:** what the metadata reads of each image element (the
    dimensions, the channels' lookup tables, the hardware setting with its detectors or
    widefield channels, the stage position, the tile scan, the run's UniqueID and time stamps)
    comes from the Rust parse as the same raw values ElementTree gives. One logic in
    `_lif_metadata` turns them into pixel sizes, channels, positions and coordinate systems on
    both routes, so they cannot drift apart.
  - **Checked against the Python reader** on all 207 Leica sample files: the structure, each
    image's facts and layout (`tools/lif_facts_parity.py`), and everything `micro_reader.open`
    gives, tiles separate and as mosaics, are identical; all 207 files are also identical end
    to end with their pixels. Memory blocks in files are read through plans made in Rust and run
    on the engine, as long as their samples lie on whole pixels; XLIF frame files go through the
    Python code.
  - **The whole model in Rust now** (Workplan MR56, decision MR-17). The new module `lif::model`
    of micro-reader-formats builds what backends/lif.py and _lif_metadata.py built in Python:
    - the images, with their indices for tiles, rotations and lambda scans, and their names;
    - the canvas of a tile scan (`tiles="mosaic"`);
    - each image's metadata: pixel sizes, channel names from the hardware setting, LUT
      colours, wavelengths, and stage and tile positions;
    - the coordinate system of each series, one stage frame per session.

    The new backend module `_lif_model.py` only wraps them. No Leica pixel is read by Python
    any more:
    - **XLIF frame files:** LOF frames are read in place by the engine. TIFF frames are decoded
      through the TIFF model and the engine. JPEG, PNG and BMP frames are decoded by a new
      Rust picture decoder (`picture.rs` in core). Decoded frames stay in a 128 MB cache.
    - **Other layouts:** rows padded to a size that is not a whole number of pixels go to the
      engine (`row_bytes`). Layouts the engine cannot express, and reads with the engine
      switched off, are read in Rust without the engine (`LeicaFiles.read`).
    - **Name tests in Rust:** `owner`, `may_own`, `may_index` and `sniff` run in Rust on this
      route (new module `lif::owners`).
  - **Checked:** all 207 Leica samples, tiles separate and as mosaics, give 414 comparisons,
    all identical: images, names, indices, mosaic tiles, metadata, coordinate systems, member
    files, warnings and pixels (`tools/lif_model_parity.py`). They are identical with the
    engine off too. The owner rules give the same answer on all 565 Leica-named files, and
    `sniff` on 23,667 files of every format.
  - **Rust is the default.** `MICRO_READER_LIF=python` keeps the Python reader, which stays the
    reference in tests (`tests/test_lif_rust_facts.py`). `backends/_lif_rust.py` (Python's
    reader fed by Rust) is no longer used.
  - **Speed:** opening a file and reading every image's metadata takes 0.80 s on Rust against
    2.31 s on Python over 203 files, and no file is slower. Before, the Rust route parsed every
    image element again in Python and was slower than Python on large files.
- **Plate formats on Rust** (Workplan RP5; decision MR-17: the whole model in Rust,
  so Rust programs such as micro-glancer can use it). A new `plates` module of
  micro-reader-formats holds what the plate formats share -- the layout and its warning,
  which planes of each field have a file and the one warning naming what is missing,
  ragged fields (channels with different z) -- and one module per format. Each reads its
  index files, lays out the plate, keeps the fields with files and makes each field's
  metadata (pixel sizes, z and t steps, channels, the first pixel relative to its well's
  centre) in Rust; the plane TIFFs are read on the TIFF route as before. Every switch is
  checked against the Python reader on the real plates:
  - **Harmony and Columbus** (`MICRO_READER_HARMONY=rust`): 10 of 10 readable index files
    identical (2 more refused alike).
  - **IN Cell** (`MICRO_READER_INCELL=rust`): 17 of 17.
  - **Cellomics** (`MICRO_READER_CELLOMICS=rust`; the `.C01` planes inflated in Rust): 2 of 2.
  - **MetaXpress** (`MICRO_READER_METAXPRESS=rust`): 26 of 26.
  - **ImageXpress HCS.ai** (`MICRO_READER_JDCE=rust`): 11 of 11.
  - **CellVoyager CV7000 / CV8000** (`MICRO_READER_CV7000=rust`; timelines merged as
    Bio-Formats merges them): 20 of 20 readable measurements (2 more refused alike).
  - **Opera Flex** (`MICRO_READER_FLEX=rust`; the FlexXML read on the Rust TIFF parser):
    13 of 13, in a sixth of the time.
  - **OME companion files and OME-TIFF file sets** (`MICRO_READER_COMPANION=rust`): the
    companion's (or the OME-TIFF's own) OME-XML, its member files and their UUIDs, the
    planes of each image and a companion's plate are read in Rust; the image metadata is
    made by the same OME-XML code as on the TIFF route. Companion files and scanR
    descriptors: 9 of 9 identical on the Rust route (2 more read alike on the TIFF route, 1
    refused alike); member TIFFs and plate TIFFs: 28 of 28 on the Rust route (742 more alike
    on the TIFF route).
  - **Olympus scanR** (`MICRO_READER_SCANR=rust`): the descriptor, the plate's plan from its
    companion's file names, and for older plates the whole plate from the descriptor, the
    data file names and the acquisition log. Each folder is listed once, as on the Python
    route. 3 of 3 plates identical.
- **The other formats on Rust** (Workplan RP6; decision MR-17: the whole model in
  Rust, the Python backend only wraps it):
  - **MRC** (`MICRO_READER_MRC=rust`) and **DeltaVision** (`MICRO_READER_DV=rust`): the
    header, the image in its stored axes, the pixel sizes and (DeltaVision) the time step,
    the wavelengths and the channel names from the softWoRx logs are made in Rust, and the
    pixels are read there by one section reader both share (rows bottom-up, the same
    three ways of reading, so the read counts are the same). DeltaVision 16 of 16 files
    identical to the Python route, MRC 4 of 4, and the 6.9 GB MRC sample on 15 sampled
    regions.
  - **KLB** (`MICRO_READER_KLB=rust`): the header, the block table, the pixel sizes and
    the blocks each read touches in Rust, and each block read and inflated there (bzip2
    and zlib from micro-reader-codecs, without Python's lock). A block of another size
    than its shape is refused with the Python route's message. 3 of 3 files identical.
  - **JPEG, PNG and BMP** (`MICRO_READER_RASTER=rust`): each picture's header (size,
    samples, type, palette or grey lookup table, BMP offset, compression, row order and
    bit fields; a JPEG or PNG inside a BMP) in Rust, refused with the Python route's
    messages. 30 of 30 sample pictures identical. The pixels of a whole picture are now
    decoded in Rust too (Workplan MR56; core `picture.rs`, `raster_decode`), the same
    decoder the Leica XLIF frames use. 49 of 49 sample pictures identical. An interlaced
    PNG of packed samples or palette indices now reads even without the native codecs.
    Pictures too large to keep decoded are still read by rows in Python (PNG streams, JPEG
    restart markers).
  - **MetaMorph `.nd` sets** (`MICRO_READER_METAMORPH=rust`): the `.nd` keys, the set they
    describe with its refusals, the naming rule, which file is which stage position,
    timepoint and wavelength, the warning for planes several files fit, and the fields
    kept. 4 of 4 sets identical.
  - **Micro-Manager image-per-file acquisitions** (`MICRO_READER_MICROMANAGER=rust`): the
    metadata.txt files (the Summary whole, each plane's entry read for the keys used),
    which position folders belong to the acquisition, each position's planes, the sizes
    and the fields kept. 8 of 8 metadata files identical; the 35 MB sample opens in 0.27 s
    against 0.47 s.
  - **BigDataViewer / BigStitcher XML** (`MICRO_READER_BDV=rust`): the SpimData XML -- base
    path, HDF5 and partition files, view setups, attribute names, time points, missing
    views and each view's transforms -- in Rust, each refusal raised when its part is
    asked for, as before; the HDF5 side is read as before. 13 of 13 datasets identical (5
    non-HDF5 loaders refused alike).
- **The RP6 Rust routes read in Rust too** (follow-ups, same switches):
  - KLB: the whole read -- the blocks a read touches decoded in parallel without Python's
    lock, kept in a block cache of the Python reader's size, put into place.
  - ICS / IDS: uncompressed pixels read by the section reader MRC uses, with the Python
    reader's read pattern and counts (gzip pixels stream as before, decoded by
    micro-reader-codecs).
  - BMP pixels decoded in Rust (micro-reader-codecs `decode::bmp`: palette bits, RLE8 /
    RLE4, 24 bits, bit fields scaled as before).
  - MetaMorph and Micro-Manager take what the member TIFFs record (focus and stage
    positions, illumination names, acquisition times; Micro-Manager's plane metadata) from
    the Rust TIFF parser; no member file is opened for it.
  - The owner rules -- which file opens which set -- of DeltaVision, ICS, MetaMorph,
    Micro-Manager and BigDataViewer in Rust: the same answer as the Python rules for every
    file and folder of the samples (2910 checks, 416 parts).
  - BigDataViewer with `MICRO_READER_HDF5=rust` as well reads entirely on Rust: 13 of 13
    datasets identical.
- **MetaMorph and Micro-Manager wholly in Rust** on their Rust routes (Workplan MR56;
  `MICRO_READER_METAMORPH=rust`, `MICRO_READER_MICROMANAGER=rust`). The Rust models
  (`metamorph::model`, `micromanager::model`; core `MetamorphFiles`, `MicromanagerFiles`)
  now build the images too, and make every metadata choice. The Python backends only wrap
  what they return. The Python route stays the reference.
  - MetaMorph: one image per stage position. A set whose wavelengths have different z is
    ragged, its parts placed by the members' own focus positions (STK `AbsoluteZ`,
    MetaSeries `z-position`). The metadata: x / y pixel sizes from the first member's
    own metadata, the stage coordinates and illumination names from its MetaSeries
    `PlaneInfo`, the z step from `ZStepSize` (else the focus step), the time step from
    the `acquisition-time-local` stamps, with the same warnings when the `.nd` file and
    the members disagree.
  - Micro-Manager: one image per position. The metadata: pixel size, z step, the time
    step (the planes' `ElapsedTime-ms` before the Summary's interval), the stage
    coordinates, channel names and colours, with the same warnings. The first plane
    TIFF's own Micro-Manager metadata (the ImageJ `Info`, else tag 51123) is read in Rust.
  - Each set's member files are opened, checked and planned by the set's Rust plane set.
    A MetaMorph member is one stack of planes (`fileset::At::Stack`), so its reads and
    `check_members` run in Rust too, on either MetaMorph route, whenever the TIFF route is
    Rust and the read engine is on.
  - JSON numbers are now read to the nearest double, as Python's `json` reads them
    (serde_json's `float_roundtrip`). Before, one Micro-Manager stage z came out one
    digit off in the last place.
  - Checked against the Python route (`tools/metamorph_mm_parity.py`: images, parts,
    names, metadata, every warning, pixel digests, `check_members`, side files). All 10
    sample sets are identical, and so are 22 sets written by the tests' writers in
    other shapes: ragged MetaSeries and STK sets, disagreeing z steps and channel names,
    stage positions, time steps, missing files, colours, 1.4 / 2.0 / 2.0.0 layouts.
  - Removed from core, as nothing uses them any more: `metamorph_set`,
    `micromanager_acquisition`, `mm_plane_tags` and `metaseries_pages`.
- **ICS gzip pixels read in Rust** on the ICS Rust route (`MICRO_READER_ICS=rust`;
  Workplan MR56). The deflate stream is inflated in Rust (new `formats::inflate`: a port
  of micro-reader-codecs' streaming inflater and of `_stream`'s pool). Decoders keep their
  place between reads and share a checkpoint index (every 1/128 of the stream, at least
  1 MB, at most 128), so a jump back resumes near its target. The pixels go through the
  same section reader as uncompressed pixels (`mrc::Sections::read_via`), with the same
  read pattern, counts and messages. Before, the Python wrapper streamed them.
  `tools/ics_gzip_parity.py` compares the whole image and 24 random regions in random
  order, pixels and read counts. All 5 sample files are identical, and so are gzip copies
  of three of them, the largest 1.27 GB decoded (348 MB compressed), at the same speed as
  the Python route.
- **Every backend's own rules in Rust** (Workplan MR19 / MR56): the sniffs, the
  `group_files` name tests (`may_index`, `may_own`) and the owner rules. The new module
  `formats::rules` holds the 74 rules that were still Python only, across 31 backends,
  among them the owner rules of VSI, Flex, MIRAX, OIR, OIF, Harmony, ScanR, Cellomics,
  JDCE, MetaXpress, InCell and CV7000. The Columbus owner rule (it follows the measurement
  index's `Native XML` reference) is in `plates::columbus`.
  - In Python, `backends._rules.rule` decorates each of these functions. On the format's
    Rust route the function asks micro-reader-core; on the Python route it runs as
    before, and stays the reference (`__wrapped__`). Formats read only in Rust (DICOM,
    MIRAX, VMS, PTU, NRRD) ask Rust whenever micro-reader-core is there.
  - `may_own` answers in Rust without the folder listing: it says which names in the
    folder would make the file a part, and Python checks them against the listing
    `group_files` already caches.
  - Checked with `tools/rules_parity.py` on every file (97,949) and folder of the samples:
    7,563,034 answers, including parts, warnings and errors, all identical, with "yes"
    answers for every rule but Luxendo's sniff (always no).
  - `group_files` on the plates folder takes 10 s instead of 17.5 s with every switch
    on Rust.
  - Found while checking, older than these changes: on the TIFF Python route a
    multi-file OME-TIFF (the CQ1 sample's `MeasurementResultMIP.ome.tif`, 309 images in
    309 files) reports no member files, so `group_files` lists its 308 other files as
    single images. The TIFF Rust route reports them and groups the set. The pixels are
    identical on both routes.
- **The import test** (Workplan MR56, "Done when"; `tests/test_rust_only.py`):
  - No micro_reader module imports tifffile or h5py at module level.
  - With every switch on Rust, files of 20 formats written by the tests' own writers are
    opened, read and grouped with micro_reader unable to import tifffile or h5py. Not
    one call into ElementTree, struct, zlib, gzip, h5py or tifffile may come from
    micro_reader's code (`tests/_rust_only_driver.py`, in a process of its own).
  - Calls made while a module is imported (the reference route's `struct.Struct`
    constants) are not counted, but the reads of those Struct objects are.
  - With one switch left on Python, the test names that format's parsing calls.
  - What the trace of the real samples (1,994 files, every switch on Rust) still found
    is now Rust too:
    - TIFF's last-page check (`_check_complete`) asks the Rust parser
      (`TiffModel.last_next`) instead of reading the file with `struct`;
    - the restart index of a JPEG too large to decode whole (raster, CZI) is built and
      cut in Rust (`formats::jpeg_restarts`, core `JpegRestarts`). The new
      `tools/jpeg_restarts_parity.py` finds every index field, band and codestream
      identical on the 12 sample JPEGs and on 80 generated ones (64 of them cut);
    - the raster Rust route reads the header in Rust before any Python kind test.
  - `_routes.DEFAULTS` now holds CZI's Rust default too (`czi.py` already defaulted to
    Rust on its own). Before, the parts that ask the route table, the JPEG restart index
    and CZI's sniff, used Python by default while CZI itself read on Rust.
- **The Rust routes' slow spots found by the speed session (Workplan MR48) fixed** (the
  pixels the same; every route checked against the Python route on the samples):
  - scanR plates with an OME companion: the companion's member files and its plate were
    found by searching lists (a plate of 2304 fields opened in 3.3 s): 0.29 s, as Python.
  - Plates whose files are checked one by one (every plate format, Micro-Manager): each
    folder is listed once instead of asking the file system per file, which on Windows
    costs a hundred microseconds each: a CV8000 plate of 6912 planes opens in 0.28 s
    (Python 0.6 s, before 1.1 s).
  - HDF5 chunks whose rows are short (channels last, as ilastik writes them): planned as
    the pixels' samples, or the trailing axes folded together, so the engine gets a row
    per pixel row rather than per value; the chunk index made in Rust. ilastik files read
    as fast as through h5py or faster (before up to 20 times slower).
  - TIFF series of thousands of small pages (ScanImage): a page's description and
    JPEG tables no longer make its whole tag list; its first read 1.4 times the Python
    route's instead of 5 times (later reads the same).
  - cellSens VSI: a region is filled first only when tiles are missing (it was always
    filled): reads as fast as the Python route.
- **HDF5 on the Rust route (`MICRO_READER_HDF5=rust`): small chunks no longer cost a
  Python step each.** Every chunk a read covers, compressed or not, is planned at once (in
  numpy) and read and decoded by the read engine in one call; before, an uncompressed chunk
  was a Python read and copy of its own (about 45 µs), and a BigDataViewer file of 32 x 32
  chunks read 6 times slower than through h5py. Now the Rust route reads the BigDataViewer
  samples 1.5 to 4 times faster than h5py (e.g. 1.5 s against 2.2 s, 6.8 s against 18.2 s),
  the pixels identical. The same reader serves Luxendo, Imaris, ilastik and plain HDF5.
- **A plate or file set whose files are all missing warns before it is refused** on the
  Rust routes, as on the Python route (the missing-images warning was lost with the error).
- **micro-reader-codecs: a bzip2 decoder** (`decode::bzip2`, `decode::bzip2_to_vec`), for
  KLB blocks: one stream or several concatenated, as Python's `bz2.decompress` reads them.
  The `bzip2` crate on its pure-Rust backend (libbz2-rs-sys), so there is no C to build;
  its licence ships in `THIRD_PARTY_LICENSES.txt` of both wheels. Also
  `decode::zlib_to_vec`, a zlib stream decoded whole when it does not fit its buffer.
  - **Hamamatsu NDPIS** (`MICRO_READER_NDPIS=rust`): the set file, its members, their
    channel names and wavelengths (read on the Rust TIFF parser) and the colour band of each
    channel in Rust. The one local set is identical.
  - **ICS / IDS** (`MICRO_READER_ICS=rust`): the header (with or without its separator
    line), the layout and pixel type with every refusal, where the pixels are (`.ids`,
    `.ids.gz`, after `end`, or `source file`), a gzip member's deflate stream, and the
    pixel sizes and Huygens wavelengths in Rust; the pixels are read as before. 3 of 3
    readable files identical (1 refused alike), and the 6.6 GB Huygens result on 15 sampled
    regions.
- **A file refused on a Rust route is refused with the Python route's message.** Before,
  the Rust error's kind came first ("malformed: '…' is truncated", "unsupported: '…'") on
  the RP4 to RP6 routes; the class was already right.
- **Olympus / Evident formats on Rust** (Workplan RP4). On each Rust route the
  whole image model is made in Rust (decision MR-17), so Rust programs such as
  micro-glancer can use it; the Python backend only wraps it. The Rust routes become the
  default after one speed session for all ports (decision MR-16, task MR48).
  - **OIR** (`MICRO_READER_OIR=rust`): planes from their UIDs, the frame, the channel
    order, the refusals and the facts the metadata is made from (`OirModel`); reads planned
    in Rust and run on the engine's raw codec. All 71 readable OIR files of the collection
    are identical on the two routes (images, metadata, pixels).
  - **FluoView tiling sets (.omp2info)**, on the same switch: the index, the tile files
    found and their grid positions (`omp2info_set`). Both samples give the same set.
  - **VSI and ETS** (`MICRO_READER_VSI=rust`): the `.vsi`'s metadata tree, its volumes
    paired with the ETS files of its image folder, the dimension slots, the image names and
    the metadata facts (`VsiModel`); the ETS tiles (raw, JPEG, lossless JPEG, JPEG 2000,
    PNG) read on the engine. The macro picture is read as before. All 33 VSI and ETS files
    are identical on the two routes.
  - **OIF and OIB** (`MICRO_READER_OIF=rust`): the settings, the OIB's compound file (a new
    compound-file reader in Rust: every stream as runs in the file, the small ones in the
    mini stream too), the sizes, plane names, lambda bands, plane TIFF layouts and the
    metadata facts (`OifModel`), with numbers read in any locale (`0,207.0` is 0.207);
    planes read on the engine, a plane not stored raw by tifffile as before. All 97 OIB and
    OIF files are identical on the two routes.
- **micro-reader-core: an HDF5 parser in Rust, first stage** (Workplan MR5).
  `micro_reader_core.hdf5_structure` walks a file's groups and gives every dataset with its
  shape, element type, layout, filter pipeline and chunks.
  - **What it reads:** superblocks 0 and 2, object headers 1 and 2 with their continuations,
    symbol-table groups, compact links and dense links (v2 B-tree and fractal heap), and the
    version 1 B-tree chunk index. A survey of the sample files found these are the parts of
    HDF5 they use.
  - **Attributes:** compact and dense ones are read too, including large Imaris attributes
    stored as huge heap objects, and variable-length strings from the global heap.
  - **Checked against h5py** on all 119 HDF5 sample files (Imaris, BigDataViewer, ilastik,
    Luxendo, Fiji): every dataset, every chunk and every attribute is identical. The check
    takes 3.8 s against h5py's 13.6 s.
  - **Reading through it** (`MICRO_READER_HDF5=rust`, the default since this release): a stand-in for h5py's
    reading API (`backends/_h5_rust.py`) on `micro_reader_core.H5Model`, which reads one
    object at a time: links (hard, soft, external), attributes, datasets with their whole
    element type, layout, filters, fill value and chunk index. The five HDF5 backends
    (Imaris, BigDataViewer, ilastik, Luxendo, Fiji) take it through `_hdf5.h5py_module()`
    unchanged. Values follow h5py's rules (numpy scalars, `numpy.bytes_` for fixed strings,
    `str` for variable-length strings in attributes and `bytes` in datasets, bool enums,
    creation order where a group or object tracks it). What it does not model (null
    dataspaces, references, variable-length sequences, virtual datasets, steps and lists in
    selections, chunk indexes of layout version 4) is handed to h5py for that object.
  - **Checked against h5py** (`tools/h5_parity.py --data`) on all 121 HDF5 sample files:
    every object, key, link, attribute (value, type, dtype and bytes), dataset property, chunk
    and data region is identical, except two Imaris files whose LZ4 chunks h5py cannot read
    without its plugin and the stand-in decodes (56 s against h5py's 213 s with the data).
    End to end (`micro_reader.open` both ways), all 117 HDF5 and BigDataViewer files that
    open are identical.
  - **HDF5 chunks on the read engine:** a new engine codec, "hdf5", runs the filter pipeline
    in Rust (deflate, shuffle, Fletcher-32, LZ4, LZF, zstd and scaleoffset for integers;
    `core/src/hdf5_filters.rs`). An N-dimensional chunk is one segment, placed plane by plane.
    All 117,294 chunks checked decode to the same bytes as the Python pipeline
    (`tools/h5_chunk_parity.py`). On the Rust route every chunk the engine decodes goes to it.
  - **The models in Rust, without h5py** (Workplan MR5 / MR56, decision MR-17). On the
    Rust route, the `hdf5`, `ilastik`, `ims` and `luxendo` backends now open files on a model
    built entirely in Rust. The new backend module `_h5_model.py` only wraps it. Neither h5py
    nor the stand-in is used. The new parts of micro-reader-formats:
    - `hdf5::tree` navigates the files: paths, soft and external links, h5py's iteration
      orders, attribute values and chunk maps. At most 64 files stay open at once.
    - `hdf5::plan` plans every read for the engine: contiguous and chunked datasets, fill
      values for chunks never written, channels-last axes as a pixel's samples.
    - `hdf5::models` tells the layouts apart and builds the Luxendo file, Fiji HDF5 and
      ilastik models.
    - `hdf5::imaris` builds Imaris files: cropped to `ImageSize`, multi-file sets with
      missing parts, the extent, time points and channels, and the refusal of HDF5 files of
      no known layout.
    - `hdf5::luxendo` builds Luxendo experiments: link files, identity from the JSON or the
      names, and each file checked against its place when first read.
  - **A filter the engine does not decode** (Blosc, szip, bitshuffle and others) is refused
    by name, pointing to hdf5plugin, as on the h5py route.
  - **Checked:** all 121 HDF5 sample files with resolutions "base" and "all" give 242
    comparisons, all identical: backend, format, images, names, metadata, warnings, pixels,
    and the refusals' messages (`tools/hdf5_model_parity.py`). The HDF5 test files pass on
    this route (367 tests).
  - **BigDataViewer on the model too:** the `bdv` backend opens datasets on the Rust model
    on this route (`hdf5::bigdataviewer`, on top of the XML of `bdv`). Rust builds the
    images (setups grouped by tile, angle and illumination, channels stacked, stored levels,
    `dataType` and the original format's int16), the placements (positions in `global`,
    edges into `global` and `global-registered`), the mosaics of `tiles="mosaic"` and the
    summary's mosaic hint. Placements are worked out when first asked for, so a malformed
    registration is refused then, as before. Python only draws a mosaic from its tile
    images, as every mosaic is drawn.
    - **Checked:** all 28 BigDataViewer sample files (the XMLs and the HDF5 files beside
      them), with tiles
      "separate" and "mosaic" and resolutions "base" and "all", give 112 comparisons, all
      identical: images, names, metadata, members, coordinate systems and transformations,
      the summary, warnings, pixels and refusals (`tools/bdv_model_parity.py`).
  - **The rules in Rust too** (`hdf5::rules`): which layout an HDF5 file has (`_hdf5.kind`,
    cached per file as before), the sniffs of the `bdv`, `ilastik`, `hdf5` and `ims`
    backends, and the Imaris and Luxendo owner rules and name tests (`ims.owner`,
    `ims.may_own`, `luxendo.owner`, `luxendo.may_own`, `luxendo.sniff_folder`). On this
    route nothing about HDF5 runs on h5py any more.
    - **Checked:** every file and folder of the sample collection (97,949 files, 26,234
      folders) gives the same answer on both routes for every rule, warnings included, with
      answers of yes for every rule among them (`tools/hdf5_rules_parity.py`). With h5py
      blocked from importing, all 139 HDF5 and BigDataViewer sample files open, read,
      give their metadata and edges and group as before; the 22 refused are refused for
      what they hold, as on the Python route.
  - **Left:** h5py as a test-only dependency, and making this route the default once
    the speed against h5py is measured.
  - **Not yet the default:** the read benchmarks ran beside a learning run that kept every
    CPU busy, so the speed against h5py is not measured yet.
- **micro-reader-core: the OIR port's first stage** (Workplan RP4). Rust reads an OIR file's
  block index as `micro_reader_core.oir_scan`, and finds its continuation files with
  `oir_continuations`.
  - **What it gives:** each plane's pixel blocks by their UID, the frame properties, the
    lsmimage XML and the channels' lookup-table colours.
  - **Checked against the Python reader** on all 72 OIR sample files and their continuation
    files: all identical, in 1.3 s against 8.8 s. OIR is still read by the Python backend.
  - **ETS:** the tile files of cellSens VSI, read as `micro_reader_core.ets_file` (header,
    background, pyramid, every tile's offset and size). All 24 sample ETS files are
    identical to the Python reader.
- **micro-reader-codecs:** JPEG 2000 frames whose three components are Y, Cb and Cr without a
  colour transform the codestream would name are converted to RGB on request (the engine's
  "ycbcr" colour for `jpeg2k`), as Aperio's subsampled YCbCr already was.

### Changed

- **Every format is read in Rust by default** (Workplan MR48, 2026-12-02). TIFF (and
  through it OME-TIFF, the slides, MetaMorph and Micro-Manager, the plates' planes), the
  HDF5 family (Imaris, ilastik, Luxendo, Fiji HDF5, BigDataViewer), OIR, OIF / OIB, VSI,
  MRC, DV, KLB, ICS, JPEG / PNG / BMP, NDPIS, the OME companion and the plates (Harmony,
  Columbus, CV7000, InCell, MetaXpress, ScanR, Cellomics, JDCE, Flex) join ND2, Leica and
  CZI. The speed session on the EMBL cluster (354 files, 26 families) found every family's
  reads at or below the Python route's time, pixels identical on every file, nothing left
  open after close.
  - `MICRO_READER_ROUTE=python` reads every format on the Python route, and
    `MICRO_READER_<FORMAT>=python` (`TIFF`, `HDF5`, `OIR`, ... : `micro_reader._routes.FORMATS`)
    one format, which wins over `MICRO_READER_ROUTE`; for a few minor releases (MR47). Please
    report a file that reads differently, or slower, on the Rust route.
  - Without native code (`MICRO_READER_NO_NATIVE=1`) or with the read engine off
    (`MICRO_READER_ENGINE=0`) a switch that is not set means the Python route.
  - Every switch is now read through `_routes`, which `DEFAULTS` decides; CI runs the
    tests on both routes.

### Fixed

- **Leica XLEF / XLCF files written on Windows open on Linux and macOS.** Their references
  to parts (`..%5Cseries001.lof`, URL-quoted backslashes, often in another letter case than
  the file) were looked up level by level, and `..` was looked up as a name, so they were not
  found on a case-sensitive file system. `..` and `.` are now steps, on both routes.
- **A plate plane that is not a TIFF is refused naming it** on the Rust route too, as the
  Python route does (`'<file>': not a TIFF file: header=b'...'`); before, the Rust route
  said only "not a TIFF file: not a TIFF file".
- **MedScan Trestle slides are placed right.** Their tiles overlap their neighbours (by the
  `OverlapsXY` of the image description), and tifffile, which reports them as if they
  touched, gave a torn image of the wrong size (CMU-1: 46592 x 33792 instead of 40000 x
  27712, no pixel as OpenSlide's). A new backend, `trestle`, reads them in Rust: each level's
  tiles advance by the tile size less the overlap, later tiles on top, and the level's size
  has the overlaps taken off, as OpenSlide reads them. On OpenSlide's CMU-1 every level
  compared is identical pixel for pixel, as are the level sizes, the pixel size
  (XResolution, which Trestle writes as µm per pixel) and the macro image (`<name>.Full`).
  Where no tile lies, the slide's `Background Color`.
- **The decode pool follows the CPUs the process may use.** Its default size was
  `os.cpu_count()`, the whole machine's. A Slurm job of 16 CPUs on a 256-CPU cluster node
  decoded with 256 threads, and its reads were up to 7 times slower. The default is now the
  process's CPUs: `os.process_cpu_count()` on Python 3.13, the affinity mask on Linux, else
  `os.cpu_count()` (`_pool.usable_cpus()`). `MICRO_READER_DECODE_THREADS` and
  `set_decode_threads()` still set it.
- **Rust route read speed** (found by the cluster speed session of 2026-12-01):
  - OIF keeps its plane files open (up to 64, least recently used closed first) instead of
    opening one per read; `close()` releases them. On NFS this took a read of an OIF
    series from 3.9 to 1.3 times the Python reader's time.
  - Leica XLEF / XLIF frames:
    - TIFF frames are decoded on the decode pool's threads, as on the Python route, not on
      one thread.
    - Rows are copied into the output in runs, the bounds checked once per run, instead
      of value by value. Warm reads of cached frames were 5 to 40 times slower than the
      Python reader's; they are now level with it.
    - The first sample of an RGB frame decoded for a one-channel image is taken out in
      one pass; a 1600 x 1200 frame took 50 ms, from an allocation per pixel.
  - KLB opens its file once and its decoding threads share the handle (positional reads),
    instead of opening it again for every block: on NFS that cost 0.3-0.5 ms per block.
    `close()` releases it.
  - JPEG / PNG / BMP pictures (`MICRO_READER_RASTER=rust`) are decoded straight into the
    output array, without a buffer of their own and a copy, and the check for a JPEG cut
    short only searches the bytes after its last end-of-image marker. A 5.5 MB JPEG read
    1.38 times the Python reader's time; it is now level.
  - Big-endian values are swapped as words (`swap_units`, in the formats crate), which the
    compiler vectorises, instead of byte by byte: in the read engine (big-endian TIFF
    planes such as Micro-Manager's, 6.2 -> 3.5 ms for an 8 MB plane, the Python reader
    4.8 ms) and in MRC / ICS, NIfTI, NRRD, ECAT and AmiraMesh.
- **`micro_reader.open` reads a file's head once.** The part check and the format check
  read it each before (two opens of the file); now they share one read, and the first
  256 KB stay at hand for the file's reader while `open` runs (`_parts.head_scope`,
  `known_head`). The Rust models of MRC, DV and KLB parse their headers (DV's extended
  header, KLB's block table) from it instead of opening the file again (`MrcModel`,
  `DvModel`, `KlbModel` take `head` and `size`; `micro_reader_formats::prefix`). On a
  network file system each stat, open and close asks the server: single-file opens on the
  Rust route were about 1 ms slower than on the Python route there.

## 0.5.2 (2026-11-30)

Requires micro-reader-codecs `>=0.0.6,<0.1` (was `>=0.0.4`) and the same micro-reader-core
(`>=0.0.1,<0.1`). Released with micro-reader-codecs 0.0.6 and micro-reader-core 0.0.2.

### Fixed

- micro-reader-codecs 0.0.5 could not be imported on 64-bit ARM Linux (aarch64: ARM servers,
  Docker and Linux VMs on Apple silicon): `undefined symbol: jpeg_destroy_decompress`.
  micro-reader then fell back to its reference decoders without saying so, which are slower
  and, where imagecodecs is not installed, not there for every codec. The codecs' build named
  libjpeg-turbo before the C shim that calls it, and the GNU linker of that platform resolves
  static libraries in that order; the other platforms' linkers do not, so their wheels were
  whole. micro-reader-codecs 0.0.6 links them in the right order, and CI now installs and
  imports every wheel on its own platform before it can be published. micro-reader-core 0.0.2
  is the same code as 0.0.1, rebuilt with the codecs it links (its 0.0.1 wheels were whole).
- An OME companion's image without a `Name` is named after the companion without its whole
  suffix: `set.companion.ome` gives `set`, not `set.companion`. The same holds for the
  file's collection root (`File.collection.name`). ome_zarr_pyramid's `file_stem` follows
  the same rule.

## 0.5.1 (2026-11-27)

Requires the same micro-reader-core (`>=0.0.1,<0.1`) and micro-reader-codecs (`>=0.0.4,<0.1`)
as 0.5.0; neither is released again.

### New

- The file summary (`print(f)`) points to `tiles="mosaic"` on every series that is read
  as separate tiles and whose tiles `tiles="mosaic"` can place on one canvas: Zeiss CZI,
  Leica LIF and XLEF tile scans with stage positions, FluoView tiling sets and
  BigDataViewer tiles that are not turned or apart along z. Where the mosaic has more
  resolution levels than a tile, as on a Zeiss slide scan, the hint names them, for
  example `(tiles="mosaic": its tiles as one image, with its 8 stored levels)`. Separate
  tiles stay the default, because they are what the file stores. The hint uses only what
  opening read, and it never points at an option that would then raise.

### Changed

- A stepped read with a step of 4 or more (`image[::64]`, `image[:, ::8]`) reads only the
  positions it keeps, one at a time, from images whose pixels are stored uncompressed (MRC,
  DeltaVision, LIF, uncompressed ICS and TIFF), and from compressed images when the step is at
  least twice their tile or strip, so that whole tiles are skipped. Before, it read runs of positions and thinned
  them, so `[::64]` of a 6.9 GB MRC read the whole file (4.7 s); now it reads the 1/64 it
  keeps (0.15 s). Smaller steps, and compressed images whose tiles are not declared (CZI,
  VSI), keep the runs, which measured faster there.

### Fixed

- RGB ND2 files had red and blue swapped. Nikon colour cameras store each pixel's samples as
  blue, green, red, and the file says so in its camera metadata. micro-reader passed the
  samples on as stored but named them red, green, blue, so `"<name> R"` held the blue
  sample. The ND2 reader now reads the order the file declares and returns the samples as
  red, green, blue on every read path, as it already did for CZI and VSI. This is a visible
  change for every RGB ND2 file: outputs written with earlier releases keep red and blue
  swapped, and a channel-colour override set to work around it now swaps them again. The
  nd2 package and Bio-Formats pass the samples on as stored, so their pixels differ from
  micro-reader's by the order of the samples. `image.sample_order` gives the stored order
  (`("B", "G", "R")` for Nikon colour cameras). An RGB ND2 file that does not state its
  order is read as stored, with a warning: this includes every legacy ND2 file (versions 1
  and 2).
- A one-file OME-TIFF plate whose `TiffData` elements name no file, as tifffile writes
  them, opened as plain series with `plates=True`. Such planes are the file's own, as the
  OME-TIFF specification says, and the file now opens as a plate. A companion file
  (`.companion.ome`) still has to name the file of every plane.
- A TIFF with two or more axes that it does not name (a 4-D array written by tifffile
  without axes reads as `QQYX`) can now be read with its axes: `rename` takes one letter
  per unnamed axis, outer first, so `rename={"sequence": "tz"}` reads the first as t and
  the second as z. The file does not say what these axes are, so micro-reader does not
  guess: a single letter, as in `rename={"sequence": "z"}`, is refused, and the message
  lists the axes with their sizes. Before, that refusal did not say the rename caused
  it, so a caller could not tell that opening the file without the rename would work,
  and eubi-bridge sent such files to its older readers. The refusal now starts with
  `rename:`, as the other refusals of a rename do. Opened without `rename`, the file
  gives one image per plane, as before.

### Deprecated

- `Image.pyramid` is deprecated and warns. Its name reads as "the whole pyramid", but it
  returns one image, the level-0 image of the pyramid. Use `image.resolutions[0]`
  instead, or `image.level == 0` to check for level 0. `Image.is_pyramid` (deprecated
  since 0.4.0) now gives one warning instead of two. Both will be removed in a later
  minor release.

## 0.5.0 (2026-11-17)

Requires micro-reader-core 0.0.1 (new, `>=0.0.1,<0.1`), the native read engine, and
micro-reader-codecs `>=0.0.4,<0.1`; micro-reader-codecs 0.0.5 is released with it (the same
decoders, now also usable as a Rust library by micro-reader-core). Both are installed
automatically. `MICRO_READER_ENGINE=0` reads on the Python path instead, as before.

### New

- A native read engine, micro-reader-core 0.0.1 (a Rust package). TIFF images, file sets of
  TIFF planes and MetaMorph planes are read through it. It reads and decodes the strips and
  tiles of a region on its own threads, without holding Python's GIL, and writes them
  straight into the output array. On real slide files (NDPI, SVS, BIF), a large region reads
  2 to 6.7 times faster than with 0.4.5 and needs about half the peak memory, because tiles
  are decoded straight into the result. It keeps its own file handles and a cache of decoded
  segments. `set_cache_limit` covers that cache and the other caches together: whichever
  side is reading can always take at least half of the limit. Pieces the engine does not take yet (LZMA,
  packed bit depths, FillOrder 2, codecs that only tifffile decodes, and segments read as a
  stream) are read on the Python path as before. So is a read that comes down to a single
  uncompressed strip or tile, which costs less there than a call to the engine. When the
  axes you read in differ from the file's, as with RGB samples shown as channels, the engine
  writes each sample straight to its place in the result instead of the result being
  reordered afterwards on one thread: an 8192 x 8192 RGB JPEG plane reads about 4 times
  faster with 16 threads than without this. The environment variable
  `MICRO_READER_ENGINE=0` switches the engine off, and so does `MICRO_READER_NO_NATIVE=1`.
- CZI files are read through the engine too: uncompressed tiles, zstd (both codes, hi-lo
  packing included), LZW, JPEG, lossless JPEG, JPEG XR and JPEG XL. Overlapping mosaic
  tiles are composed as before, each pixel from the last tile that covers it. A JPEG XR
  slide's plane is read on all decode threads at once: on two slide scans, 3 to 5 times
  faster than before with 8 threads, and 3.5 to 7.6 times with 16. Chunked subblocks, and compressed tiles too large to
  decode whole, are read on the Python path.
- `micro_reader.read_many(requests)`, also available as `Image.read_many`, reads the regions
  of many images in one go, each into an array you give. When one region spans many files,
  as in a z stack stored as one file per plane, the strips and tiles of all of them are read
  and decoded together in one engine call, without one Python call per file. dyna-zarr's
  concatenation uses it when its parts are micro-reader images. On a well of 768 one-plane
  TIFFs (2048 x 2048) converted by eubi-bridge with 8 threads, the conversion took
  6.9-8.8 s instead of 10.3 s, with identical output. Images whose reads cannot be planned
  this way are read one by one, with the same result.

## 0.4.5 (2026-11-16)

Requires micro-reader-codecs 0.0.4 (`>=0.0.4,<0.1`), unchanged from 0.4.3.

### Fixed

- TIFF: a Predictor tag on uncompressed data is ignored, as libtiff ignores it. micro-reader
  applied it when a tifffile older than 2026.11.12 was installed and ignored it with
  2026.11.12 or later, so the pixels of such a file depended on the tifffile version. They
  are now the stored values with any tifffile. Olympus OIF planes follow the same rule.
- TIFF: a PlanarConfiguration other than 1 or 2 (TIFF defines no other value) raises
  `UnsupportedFormatError` when the file is opened. Such a file used to open and then fail
  with an `IndexError` on the first read.
## 0.4.4 (2026-11-14)

Requires micro-reader-codecs 0.0.4 (`>=0.0.4,<0.1`), unchanged from 0.4.3.

### Fixed

- TIFF: with tifffile 2026.11.12 or later, an ImageJ stack whose acquisition stopped early
  (the metadata names more planes than the file holds, e.g. a ScanImage stack with 3 of 24
  frames) opened as separate one-plane images, without its z, channel and time axes and
  without a warning. tifffile now drops such a series and lists the bare pages. micro-reader
  rebuilds the series its metadata names, so the file reads the same with any tifffile: one
  image with the planes it holds, the missing ones read as zeros, with a
  `MissingImagesWarning`. Only ImageJ's own plane order with greyscale or RGB pages is
  rebuilt; any other layout stays as tifffile lists it.

## 0.4.3 (2026-11-12), with micro-reader-codecs 0.0.4

Requires micro-reader-codecs 0.0.4 (`>=0.0.4,<0.1`).

### Faster

- CZI: a small region over several compressed tiles (a viewer's 512 x 512 region of a
  slide scan touches 1-4) decodes those tiles in parallel, then composes them; they were
  decoded one after another. Random 512 x 512 regions of a Zeiss JPEG XR scan: 41 ms ->
  21 ms. Reads larger than half the decode cache stay band by band.
- Zeiss JPEG XR slide scans: a tile is decoded straight into micro-reader's buffer in the
  B, G, R order the CZI stores, with no colour conversion and no copies afterwards (jxrlib
  turned it into R, G, B and micro-reader turned it back). A 512 x 512 region inside a
  1600 x 1200 tile: 39 ms -> 31 ms on one thread. Pixels unchanged
  (every CZI of the real-data run compares as before).
- micro-reader-codecs 0.0.4 builds jxrlib with `NDEBUG`, as CMake release builds (libCZI's,
  imagecodecs') do: its bit reader checked assertions on every symbol it read. About 6 % less
  CPU per JPEG XR tile.
- micro-reader-codecs 0.0.4: `jpegxr_decode_into(data, out, bgr=True)` keeps 8-bit
  B, G, R(, A) codestreams as stored; it returns the order written as a sixth value. With
  micro-reader-codecs 0.0.3 micro-reader still works, swapping the channels itself.

### Documentation

- README: a benchmark table (Performance): region and large-read times and peak memory for
  slides, CZI, Micro-Manager, ND2, Imaris and a 384-well plate.

## 0.4.2 (2026-11-12), with micro-reader-codecs 0.0.3

Requires micro-reader-codecs 0.0.3 (`>=0.0.3,<0.1`). imagecodecs (the `[codecs]` extra) is
needed only for LERC, CCITT fax, float24 and a few rarer TIFF codecs now.

### Changed (breaking, in a patch release)

micro-reader is alpha: this patch breaks two CZI calls, against the stack's rule that a
breaking change takes a minor version. They are changed before more people use them, so that
every coordinate pair follows the image's axes (`t c z y x`, NumPy order).

- `image.origin` is `(y, x)`. CZI images and `f.canvas()` gave `(x, y)`, libCZI's order:
  code that unpacks `x0, y0 = image.origin` now gets them swapped; write `y0, x0 = ...`.
  Mosaics from other formats (`tiles="mosaic"` on Leica, FluoView `.omp2info`,
  BigDataViewer) already gave `(y, x)`; their value is `(0, 0)`, as their tiles are placed
  from the canvas corner (the corner's stage position is `metadata.position`).
- `image.read_region` (CZI) takes keywords only: `read_region(y=, x=, height=, width=,
  **planes)`. It took `(x, y, width, height)` by position; a positional call now raises
  `TypeError` naming the change, rather than reading a rectangle with y and x swapped. Calls
  that already used keywords work unchanged.

### New

- micro-reader-codecs links libjpeg-turbo 3.2.1, with its SIMD, and Microsoft's jxrlib: the
  libraries imagecodecs uses, called the same way, so the pixels are imagecodecs' (tests/
  test_c_decoders.py; real slides compared below) and so is the speed.
  - **NDPI** slides read without imagecodecs (a plain `pip install micro-reader` refused them)
    and natively, stripe by stripe: identical pixels to tifffile + imagecodecs on six NDPI
    slides, at 0.89-1.42x their speed over two runs (as fast or faster on most).
  - **JPEG XR** (Zeiss Axioscan / ZEN slide scans) reads without imagecodecs: identical pixels
    to imagecodecs on five Zeiss scans (one of 1500 tiles); a tile decodes at 0.90-0.95x
    imagecodecs' speed (jxrlib compiled as one unit, and on Windows with whole-program
    optimisation, as imagecodecs' is), whole reads within run-to-run noise of it. The
    message when no JPEG XR decoder is installed names both ways out.
  - **Every other JPEG** decodes with libjpeg-turbo too: 12-bit lossy JPEG (it went to
    imagecodecs), progressive JPEG (it could differ by a few grey levels) and lossless JPEG.
    What libjpeg-turbo declines (4 components) or warns about (damaged data it would repair)
    goes to the decoders as before.
- Building micro-reader-codecs from source needs CMake, and NASM on x86 for the SIMD (without
  NASM it builds with a warning and decodes JPEG several times slower).

### Fixed

- OIR: a region narrower than the frame was read with one read per row (260,000 reads for one
  large region); rows close enough together are now read in one span (512 reads).

## 0.4.1 (2026-11-10)

### New

- BigDataViewer / BigStitcher tiles open as one image with `tiles="mosaic"` (they were
  refused): every level of each angle's and illumination's tiles on one canvas, at their
  nominal positions (the acquisition grid or tile configuration, not a stitching result),
  rounded to whole pixels; the later tile supplies the pixel where tiles overlap, nothing is
  blended. The image is placed at the canvas corner in `global`. Tiles that cannot be placed
  so (a turned, sheared or mirrored view, tiles apart along z, different pixel sizes) are
  still refused, naming why. On BigStitcher's grid-3d sample, 6 tiles of 512 x 512 make one
  1434 x 973 image.

## 0.4.0 (2026-11-07)

### New

- KLB (Keller Lab Block) files open (backends/klb.py), with no Java and no dependency: every
  time point and channel, bzip2, zlib or stored, decoding only the blocks a read touches, in
  parallel. On the three samples held the pixels equal a separate decode of the file's blocks,
  and all 10 time points of `test.klb` read (Bio-Formats reports one). A 1 in the header is
  its default, no measurement: on t, on z beside a set x or y, and on x, y and z together.
- ND2 version 2 files open: the chunked layout with its metadata in XML, which
  `Ver2.x` files have (13 of the 83 ND2 samples we hold). Pixels equal the `nd2` package's,
  and sizes, on all but one, which that package misreads.
- Luxendo / Bruker light-sheet experiments (backends/luxendo.py): the experiment folder
  (`raw/` with one folder of `.lux.h5` stacks per stack, channel and objective) opens as
  one image per stack, objective and camera, `t` the time points, `c` the channels by
  Luxendo channel number, named by their description; the time step from the stacks'
  time stamps. Any part opens it: the folder, `raw/`, a channel folder, a `.lux.h5` or
  its `.json`, and the link files next to `raw/` (`main_raw.lux.h5`, `imaris.ims`,
  `ims/stacks/*.ims`, `bdv.xml` + `bdv.h5`). The pixels always come from `raw/`; the
  link files say which files should exist, and one they name that `raw/` lacks reads as
  zeros with one `MissingImagesWarning` (BioImage Archive S-BIAD3686: every `bdv.xml`
  without its `bdv.h5`, passed over with a `CompositeWarning`). Each stack is checked
  against its place when first read (`CorruptFileError` naming it). Several stacks or
  cameras: index `tile` / `view`. At most 64 stack files are kept open.
- A folder whose chosen file fails to open (an index file is chosen over images) names
  the folder's other images in the error.
- A folder that holds no image itself opens the one dataset in its sub-folders
  (decision MR-6): a downloaded sample folder over its export, down to 6 levels, each
  sub-folder taken as `open` takes it (a format's root, else its index file, else its
  images). On the real-data collection 32 sample folders open that did not (38 of 54
  plate samples failed), none differently, none newly failing. Several datasets: the
  error lists them (relative paths). With `plates=True` a folder of one NIS-Elements
  well-plate run is one dataset, and without it the error says that `plates=True`
  reads the run as a plate.
- A folder warns about `.ptu`, `.phu` and `.sptw` files beside the images it opens
  (a `CompositeWarning` naming them). An orphan softWoRx log names the deconvolved image
  beside it, and a companion with none of its files names a companion in the folder above.
- Clearer refusals: an OME-Zarr store (or a file in one) names ome_zarr_pyramid, which
  reads it; `.ptu`, `.phu` and `.sptw` files name their format (PicoQuant) instead of
  "no micro-reader backend recognises".
- `Quantity.to(unit)` takes the spellings files use (`"um"`, `"ms"`, `"nm"`) as well as
  OME-Zarr's names, so values that formats record in different units compare
  (`pixel_sizes["t"].to("s")`; decision MR-3: each value keeps the file's unit). A
  length converted to a time, or an unknown unit, raises `ValueError`; before, a length
  "converted" to seconds returned a number and `"um"` raised a bare `KeyError`.

### Changed

- `Image.name` follows one rule for every format and entry point (decision MR-2;
  README "Image names"): a plate's image is `"well B2 field 0"`; otherwise the
  format's own name (Leica element, OME `Image Name`, Imaris, slide roles), else a label
  the file records (CZI scene, ND2 point, Micro-Manager / MetaMorph position), else the
  index values that tell the file's images apart (`"series 2"`), else, for one image,
  the dataset's main file without its extension; duplicates get what differs appended.
  Before, each backend had its own rule (`"file.czi series 0"`, `"file.nd2 position 0"`,
  `"series0"`, the file name with its extension), a LIF lambda scan gave 29 images
  named `Series001`, and the same dataset was named differently through different
  files. Checked on the real-data collection: every entry point of a dataset gives the
  same names. eubi-bridge writes the name as the OME `Image Name` and ome_zarr_pyramid
  as the pyramid's name; output paths do not depend on it.
- `open` gives every image in the canonical order `t c z y x` (then `s`) by default
  (decision MR-4): axes the file lacks are added with size 1, the others reordered. Before,
  each image came in its backend's order: ICS `ctzyx`, Micro-Manager OME-TIFF `tzcyx`,
  ilastik `txyc` (x before y), a 2-D TIFF `yx`. `axes="native"` (or `axes=None`) keeps
  that order. An image already in the order asked for stays the backend's own object (no
  wrapper); reads take the same time (a 100 MB ImageJ movie: 14 ms either way).
  eubi-bridge asks for the order it reads in itself and sees no change.
- A `.lux.h5` or an `imaris.ims` in a Luxendo experiment folder opens the experiment
  (`backend` `"luxendo"`), not the one stack (`"hdf5"`) or the Imaris file (`"ims"`);
  `open(..., multifile=False)` reads them alone as before.
- A plate's plane file opens the plate in every format (CellVoyager, Harmony, Columbus,
  JDCE, IN Cell and IN Carta, MetaXpress did not; Cellomics, Flex, scanR and companions
  did), and `multifile=False` reads that file alone. A file named like a plane with no
  index near it is still a TIFF. 91 planes of the real-data plates checked.
- A slide's main scan is named after its file, not `Baseline` (tifffile's word for it),
  and its associated images are lower case everywhere (`macro`, `map`; NDPI gave `Macro`,
  `Map`). `images` stays in file order: which image is the scan is for image roles.
- Leica: `FrameProperties` and `IOManagerConfiguation` files are parts of their
  experiment, and a `.lifext` and an `.xml` of a `.lif` are parts of the `.lif`
  (`multifile=False` reads a `.lifext` itself). `group_files` over the Leica samples gives
  22 groups that all open, against 57 of which 39 failed; no dataset is lost.
- A file its set does not list (a plate's calibration image) raises
  `UnsupportedFormatError`, not `CorruptFileError`: nothing is wrong with the file.
- `File.path` and messages spell a path one way (`os.path.normpath` of what was opened).
- A lambda scan is one image in every format (decision MR-5): its bands along `c`, a
  detector's bands together, each channel with its `emission_wavelength` and its wavelength
  in its name; with `axes="native"`, or axes naming `l`, a real axis `l` and the wavelengths
  in `metadata.index_values["emission"]`. Before, LIF, OIR, OIB and OME-TIFF gave one image
  per band (29 images named `Series001`, index `emission`) and an LSM 30 channels without
  wavelengths; LSM channels now carry theirs. Excitation scans stay an index. Reads go band
  by band through the backends' own reads.
- `open(plates=True)` and `group_files(plates=True)` are the default: a CZI, ND2, OME-TIFF
  or companion acquired on a plate reads as a plate (`well` and `field` indices,
  `"well B2 field 0"` names, the plate's image order), and one `.nd2` of a NIS-Elements run
  opens the run. `plates=False` gives the old reading by series. A file that is no plate
  does not change.
- A Leica element's `.lof` and `.xlif` open their experiment, as a plate's plane opens its
  plate: the same image, name, coordinate system and time step from each (a `.lof` beside its
  `.xlef` gave `Series001` and another system). `multifile=False` reads the file alone.
- ScanImage: the frames of a recording of one slice are `t`, with the time step from the
  frame rate (tifffile calls them `z` when fast z is on: 1000 frames of a plane read as a
  z stack).
- Channels with nothing to say say nothing: several channels all `#FFFFFF` (Imaris,
  Micro-Manager defaults) have no colour, BigDataViewer channels whose name is their id and
  VSI channels named like their image have no name. One white channel, or white among other
  colours, stays.
- `Image.is_pyramid` is deprecated (a `DeprecationWarning`): it means level 0, also for an
  image with no lower levels, and is too close to `is_pyramidal`, which says whether lower
  levels are stored. Use `image.level == 0`.
- `select` raises `ValueError` for a plate, acquisition, well, row or column name no plate
  has, naming the names there are (`select(well="Z99")` returned `[]`, decided
  2026-10-30); a name the layout has whose wells hold no images still selects nothing.
  ome_zarr_pyramid 0.6.0's `select` raises the same.

### Fixed

- A stepped read (`image[::4, ::4]`, `image[::16]`) holds its result and one piece of at most
  64 MB (`STEPPED_READ_BYTES`), not the whole span it covers, in every format: the span was read
  whole and then thinned, so `image[:, ::16, ::16]` of a 6.8 GB MRC held 6.6 GB (also in 0.3.x);
  it now peaks at 98 MB, the result 27 MB. Large spans are read in runs of planes or rows that
  fit, each thinned, so a compressed tile is decoded once as before; where one step spans more
  than a piece (`[::16]` of large planes), only the planes kept are read. Small stepped reads
  stay one read. Against the old single read (which held the whole span), a 302 MB plane read
  with steps took 1.2 to 1.7 times as long compressed (0.18 s against 0.11 s) and up to 2.7
  times uncompressed (0.08 s against 0.03 s); `[:, ::4, ::4]` of the 6.8 GB MRC takes 4 s, the
  first version of this fix 7 s. Reading only the selected rows of an uncompressed file is a
  faster way still, for a later release.
- A CZI cut short before its subblock directory says it is truncated and to copy it again,
  not only "no ZISRAWDIRECTORY at byte N". `set_memory_limit` refuses a negative budget and
  `set_decode_threads` fewer than 1 thread (they were taken in silence). A Harmony or
  Columbus plate refused while it opens (a page of another size than the index says) closes
  the member TIFFs it had opened (they stayed open, with ResourceWarnings).
- An ND2 with damaged metadata raises `CorruptFileError` ("damaged ND2 metadata ..."), not the
  decoder's own `UnicodeDecodeError`. The reference pages give `open()`'s and
  `group_files()`'s defaults as they are (`plates=True`, `axes="canonical"`), the image name
  rule of this release, and the README's "Ambiguous dimensions" outputs as 0.4.0 prints them.
- A plate in one OME-TIFF no longer takes minutes to describe: each image's metadata parsed
  the whole file's OME-XML (0.65 s per image, 25 minutes for 2304 images; now 0.4 s for all).
- An OME-TIFF a plate's OME-XML cannot be read as a plate from (CQ1's `MeasurementResultMIP`)
  opens by its series, also now that plates are the default.
- An OME companion's time step comes from its planes' `DeltaT` where `TimeIncrement` is
  absent (Bruker time series).
- ND2 time steps are the mean interval of the frames' own stamps, read from the first and last
  frame; without stamps, the file's measured `dAvgPeriodDiff`, then the requested period. They
  agree with the `nd2` package's frame times on all 42 time series compared. A camera slower than
  the loop gave rates up to twice too fast, old NIS files record a wrong `dAvgPeriodDiff` (14 s
  for frames 30 s apart), and two files gave no step at all. Time loops whose valid periods
  differ warn: one step does not describe them.
- `is_ragged` is False for images whose parts differ only in pixel type or wavelength.
- BigDataViewer voxel sizes in the unit `pixel` are kept, as relative sizes in that unit.
- Imaris TIFF exports give their z step (`Dz`).
- FileConverter's `.h5` copy of an Imaris `.ims` belongs to its set: one group, not two.
- `rename=` of the wrong type raises a `TypeError` naming the form.
- Legacy ND2 files give the z step and time interval of their experiment loops.
- `np.asarray(image)` gives the pixels (it wrapped the Image in a 0-d object array), and
  `len(image)` works.
- ScanImage: pages that do not fill the file's shape warn, instead of being dropped in silence.
- Leica settings files in nested collections belong to their experiment.
- CellVoyager: one `Ch` used by several actions with other filters gives each its own
  name and wavelengths.
- Leica histogram series no longer report their bins as pixel sizes (3921 um per pixel:
  1 m over the axis is a normalised axis, as 1 m per pixel already was for phasor plots).
- Two channels of one name folded with their RGB samples stay apart (`"BF 0 R"`, `"BF 1 R"`;
  an RGB ND2 of two `Brightfield` channels gave the same names twice).
- HDF5 without `axistags`: the refusal says why (a dataset does not say what its axes are,
  and micro-reader does not guess them) and that h5py reads it.
- Imaris files whose text attributes are arrays of 1-byte integers (Luxendo writes
  them so) lost their metadata: channel names read as the first character's code
  (`"99"`) and the pixel sizes were missing (the unit read as `"117"`).
- Plain TIFFs: the resolution tags give a pixel size only with an explicit centimetre
  `ResolutionUnit`. Inches (TIFF's default when the tag is absent) were a screen or print
  density on every real file: a CellVoyager plane opened alone gave 903 111 µm per pixel
  (0.028 / inch), IDR CellVoyager and Prairie View planes 265 µm and 353 µm (96 and
  72 dpi). Every microscope calibration in the real-data collection uses centimetres.
- Zeiss LSM files with one z plane gave a z pixel size of 1e-13 µm (`VoxelSizeZ` is
  1e-19 m on all of them); an Imaris file with one plane gave 0.001 µm (its made-up z
  extent). Neither reports a z step now.
- ImageJ TIFFs reported a frame interval for stacks without frames (`finterval=1` on a
  z stack); the interval is read only with `frames` > 1.
- A BigDataViewer dataset opened through its `.h5` was named in lower case
  (`hisyfp-spim.xml angle 0`, also `File.path` and the tree's root): on Windows the XML
  found from the file's lower-cased stem kept those letters. Files a format's rule
  finds are now spelled as the folder spells them.
- `group_files` gave each file of a multi-file OME-TIFF set as an image of its own (a
  4-D set of 86 files: 86 singles), although opening any of them opens the whole set:
  the set is one `index` group now, its first file the main. Only an OME-TIFF whose
  OME-XML names another file is opened for this (its first page read first), after
  every other index file, so one file alone stays a plain path and grouping a folder
  costs one open per set. A `BinaryOnly` stub belongs to the file it points to.
- `select`, `Plate.well_index` and `Plate.rows` / `.columns` compare well, row and column
  names as vendors spell them (MetaXpress and Cellomics `A01`, Harmony and NGFF `A1`):
  without letter case and without the leading zeros of the number, so `well="B02"` is
  `"B2"` and `column_name="05"` is `"5"`; before, they selected nothing. `rows["B":"D"]`
  takes a slice of names, both ends included (it raised a bare `TypeError`).
  ome_zarr_pyramid 0.6.0 compares them the same way.
- A truncated OIR file raised `UnsupportedFormatError` ("OIR file without image data");
  it is a `CorruptFileError` naming the size its header gives, as for the other formats.
- A Micro-Manager 2.0 set names its positions by their labels (`2-Pos000_000`): 2.0 writes
  `Label`, micro-reader looked for `label` and fell back to `Pos0`, `Pos1`; the positions of
  an MMStack OME-TIFF were `series 0`, `series 1`.
- Time steps come from the planes' own time stamps where a format records them, as for ND2:
  a MetaMorph `.nd` set from its planes' `acquisition-time-local` (it had no time step; the
  `.nd` says "1 min", the planes 60.4 s), Micro-Manager from the frames' `ElapsedTime-ms`
  first and the Summary's `Interval_ms` second (a set without the interval had none). When
  the stamps and the declared interval differ by more than 5%, the stamps are used and one
  warning names both. Imaris warns when its time points are unevenly spaced (the largest gap
  over 1.1 times the smallest); the step stays their mean.
- A truncated JPEG (one cut short by an interrupted copy) is refused with `CorruptFileError`;
  before, its lost rows were read as fill with no error. Data after the end-of-image marker
  still reads.
- A TIFF named like a plane of an index-based plate (Harmony, CellVoyager, ...) that the index
  does not list opens as itself; before, `open()` opened the whole plate from it and the file
  itself was never read.
- A squeezed view lists the pixel sizes of its own axes only: `axes="yx"` of a z-stack gave a
  z size the view has no axis for. A view of all five axes keeps the sizes the file gives,
  size-1 axes included, and invents none.
- BigDataViewer images take the name their view setups give in the XML (`Angle 45`,
  `Fused`), when the setups of an image all give the same one and it is not just the setup's
  id; they were named `view 0`, `view 1`. BigStitcher datasets, which name setups by id, keep
  `tile 0`, `tile 1`.
- An Imaris image whose stored name is a path (the acquisition machine's file,
  `D:\FusionImages\...\x.ims`) takes its file's name instead.
- OME-TIFF and OME companion files take their time step from the planes' own times
  (`Plane@DeltaT`), as the other formats do: a Micro-Manager MMStack file that declares
  1 ms ("as fast as possible") for frames 1.12 s apart reads 1118 ms, with one warning
  naming both; files with times but no `TimeIncrement` had no time step at all.
- Olympus OIR lambda scans: each band's excitation is the laser the acquisition let through
  (405 nm), not the last laser its channel lists (640 nm, longer than the emission).
- `select(well=...)` with a well of the plate's layout that holds no images selects
  nothing, as rows and columns do; it raised `ValueError`. A well outside the layout is
  still refused.
- `Quantity.to` takes the quantity's own unit by the same spellings as the target
  (`Quantity(60000, "ms").to("s")` failed), and its error names the real reason (an
  unknown unit, or a time and a length).
- The README and the guides described `plates=True` as an opt-in: it is the default since
  0.4.0, and `plates=False` reads a plate by its series. The opening guide's CZI plate example
  opened with `plates=False` and then read `f.plates`. The axes guides printed the axes of
  0.3.x (`axes="canonical"` is the default; `axes=None` gives the file's own).

## 0.3.0 (2026-10-28): select by well name, row and column

A minor release: `select` takes new arguments, and refuses a plate, well, field or
acquisition object it used to match nothing with. Ships together with ome_zarr_pyramid
0.5.0, whose `PyramidCollection.select` takes the same arguments and gives the same
images. eubi-bridge 0.3.2 and earlier bound micro-reader below 0.3 and keep 0.2.x;
eubi-bridge calls `select` with single index values only. Two changes break: `Plate.rows` /
`Plate.columns` (the names) are `Plate.row_names` / `Plate.column_names` now, and `open`
turns RGB samples into channels by default (see Changed); eubi-bridge 0.3.3 adapts to the
second before widening its bound to `<0.4`.

### New

- `File.select(well="C3")`: a well by name, in each plate (`well=` still takes a
  well's place in `plates[p].wells`).
- `File.select(row=..., column=...)`: a plate's wells by row and column, as 0-based
  numbers (as `Well.row` / `Well.column`: `column=2` is the column named "3") or names
  (`row="C"`, `column="3"`). They are another address of the well, so they do not go
  with `well=` (TypeError).
- Any index value may be a list, tuple, range or set, meaning any of them:
  `select(illumination=[2, 3])`, `select(row=["B", "C"], column=range(2, 5))`;
  `Field.select` too.
- `File.select` takes each place of a plate by position and by name, a keyword each:
  `plate` / `plate_name`, `acquisition` / `acquisition_name`, `well` / `well_name`, `row` /
  `row_name`, `column` / `column_name` (the columns of ome-zarr-pyramid's table). A name
  given to a position keyword is its name (`well="C3"`, `plate="Plate 1"`); a number given
  to a name keyword raises `TypeError` naming the position keyword.
- `select` and `Field.select` take slices of positions, as ranges: `well=slice(0, 12)`,
  `row=slice(2, None)` (open-ended: row C onward), `column=slice(0, None, 2)`. A slice
  selected nothing, silently; a negative bound or a step below 1 raises `ValueError`, a
  slice on a name keyword `TypeError`.

### New (CQ1, Cellomics, ImageXpress HCS.ai)

- An OME-TIFF whose OME-XML describes a plate and whose planes name their files (Yokogawa
  CQ1's `MeasurementResult.ome.tif`, and its member TIFFs) reads as a plate with
  `plates=True`, through the companion reader.
- Thermo Fisher Cellomics `.C01` plates (backends/cellomics.py): any `.C01` file, the
  folder, the database or a log opens the plate; the layout is guessed (the format is only
  in the Access database), at least 96 wells.
- Molecular Devices ImageXpress HCS.ai exports (`.jdce` + `image_metadata_*.csv`,
  backends/jdce.py): projections, z-stacks and stitched montages, each image set a plate;
  field positions relative to the well's centre.

### Fixed

- A multi-file OME-TIFF whose image starts at IFD 0 of a member file took the metadata of
  the image at IFD 0 of the opened file (CQ1: every field the title image's -- no channel
  names, no pixel sizes): images are matched by file and IFD.
- `group_files` counted a set's opened file among its own members when its path was spelled
  differently (relative): the set then had no group of its own.
- VSI: a tile an ETS file does not store (outside a slide's scanned area) read as 0, black
  around the tissue of a VS200 H&E slide. It reads as the ETS header's background value
  now, one per component, as Bio-Formats fills it (`0xDCDCDC`: light grey). Checked on the
  9 VSI samples held: every image and pyramid level gives Bio-Formats' pixels, except lossy
  JPEG 2000 tiles, where Bio-Formats' decoder rounds up to 1 apart from OpenJPEG's
  (micro-reader decodes as OpenJPEG).
- CellVoyager: a ragged field (a 3-D action next to 2-D ones) took its z position from the
  first channel's plane, not from its slice 0. On JUMP's CV8000 Cell Painting plates (five
  2-D fluorescence channels at z -9 um, then a 3-plane brightfield at -17 / -9 / -1 um) the
  whole field sat one z step (8 um) too high. z is now the first plane of the channel with
  the most planes, and each part keeps its own. Checked on JUMP plate 1053601756 (CV8000,
  2304 fields) and BIA S-BIAD3934 (CV7000, 960 fields): every plane of 40 random fields
  equals its TIFF, and every position equals its record.
- NIS-Elements runs: a field whose channels come from files of their own said it was ragged
  (`is_ragged` True, `parts` the per-file images), because it kept its files where ragged
  images keep their parts. Its parts are now just the field.
- Older scanR plates: opening one listed the plate folder and the data folder twice each.
  Each is listed once now (real-data matrix, G4).
- MetaXpress / ImageXpress exports: the copies of a plate's `.HTD` in its `TimePoint_` folders
  were plates of their own for `group_files`, and opening one failed (a time series: none of
  its fields' files are beside it); a single-timepoint export with a `TimePoint_1` folder gave
  the plate twice. Every copy is now a part of the outermost `.HTD`, which it opens. The
  projection TIFFs in `ZStep_0` (not read) are parts of the plate too, so they are no longer
  images of their own (a folder conversion converted each one). Checked on zenodo 12724928
  (21 plates in 3 exports) and 23468516.

### New (scanR, ND2 plates)

- Olympus / Evident scanR plates (`experiment_descriptor.xml` with `data/metadata.ome.xml`),
  which opened as an OME companion without a plate: wells and fields from the data files'
  names, the layout from the descriptor. The descriptor, the folders, the `.dat` files,
  the companion and (with `multifile=True`) any data TIFF open the plate.
- Older scanR plates (2007 to about 2015, no `data/metadata.ome.xml`), which were refused:
  the plate from the descriptor and the data files' names (`--W00002--P00001--...` without
  a well name in scanR 2007), the layout from the plate format or the custom format,
  channel names from the descriptor, the pixel size, and stage positions from
  `AcquisitionLog.dat` when it has them. The layout is checked against the well table's
  names (refused when they disagree) and the format's description (a
  `PlateLayoutWarning`); a guessed layout warns too. 12-bit values stored with the top
  bit set are read without it, with the new `StoredValuesWarning` (Bio-Formats keeps the
  low 12 bits of every scanR pixel, which would cut 16-bit data); other plates as stored.
  A descriptor with Latin-1 bytes and no encoding named (`[µm]`) failed as not readable
  XML; it is read as Latin-1.
- ND2 with `plates=True`: a file whose XY points are named after wells as NIS-Elements
  names them (`A10_0000`, `B02_0003`, `E8.1`) reads as a plate (fields in acquisition
  order). Other point names (`P1`, `A1`) keep the positions as they are. The layout is the
  well plate of the NIS-Elements job that acquired the file (its job definition chunk),
  else the smallest standard plate holding the wells, with a `PlateLayoutWarning`.
- NIS-Elements well-plate runs with `plates=True`: a folder of ND2 files, one per well
  (`WellB05_ChannelDIA_Seq0000.nd2`) or per point
  (`WellA01_PointA01_0003_ChannelFITC BP_Seq0003.nd2`), reads as one plate from any of its
  files; each well's points are its fields, channels in files of their own are stacked.
  `multifile=False` or `plates=False` read the one file, as before. A run micro-reader
  cannot place (two files of one channel in a field, a file of several XY positions, RGB
  files) is refused, naming `multifile=False`. At most 32 of its files stay open; the
  others open again when read.
- `group_files(paths, plates=False)`: with `plates=True`, sets that are plates only then (a
  NIS-Elements run folder) are one group.
- A member that points to a metadata file which is itself a part of a composite (scanR's
  companion) opens the composite.

### New (Columbus)

- PerkinElmer Columbus exports, which were not recognised: `ImageIndex.ColumbusIDX.xml`
  is read as a Harmony index (`File.backend` / `format` `"columbus"`), including planes
  stored as pages of multi-page TIFFs (`URL BufferNo`). `MeasurementIndex.ColumbusIDX.xml`,
  the CSV index and the export's folders open the same plate.

### New (Opera Flex)

- PerkinElmer Opera Flex plates (`.flex`), which were refused: any `.flex` file, or its
  folder, opens the folder's `.flex` files as plates (one per barcode; `multifile=False`:
  the one file). Wells from `WellCoordinate`, fields from `Sublayout`, axes `t c z y x`
  from `Timepoint`, exposure and camera, and `Stack`; pixel sizes, z step, channel names
  and positions relative to the well's centre. A field whose planes do not fill its grid,
  and scaled intensities (`ImageFactor`), are refused. `group_files` gives a Flex folder
  as one group (an index file's members are no longer opened again).

### New (OME companion files)

- OME companion plates: `open(path, plates=True)` reads a companion with `Plate` /
  `Well` / `WellSample` as a plate. `File.plates` describes it and the images in its
  wells are indexed `plate` / `acquisition` / `well` / `field` instead of `series`. A
  well's fields are its WellSamples in `Index` order (per `PlateAcquisition`). The layout
  is the Plate's `Rows` x `Columns`, else the smallest that holds every well listed. Plates
  and wells are those that hold images, and an image in no well keeps `series`. Without
  `plates=True` nothing changes.
- RGB images in a companion (`SamplesPerPixel` 3: one Channel standing for SizeC 3, as
  OME-TIFF writes it) read as `t c z y x s`, c = SizeC / SamplesPerPixel, as an RGB
  OME-TIFF opens; they were refused. A member opened alone (`multifile=False`) too.
  Channels of different SamplesPerPixel in one image stay refused
  (`UnsupportedFormatError`); a member whose pages hold other samples than listed is a
  `CorruptFileError`.
- A companion whose images miss member files gives one `MissingImagesWarning` for the
  set (was one per image), counting files, not planes.

### Changed

- **`open` turns RGB samples into channels by default** (`samples="channels"`, was
  `"keep"`): an RGB image has `c` 3 instead of an `s` axis, and its metadata lists one
  channel per sample, "<name> R" / "G" / "B" ("A"), coloured red / green / blue (white for
  A), wavelengths kept -- the names eubi-bridge gives; a single unnamed channel gives three
  unnamed, coloured ones; other sample counts are numbered and uncoloured. A file listing
  one channel per sample already keeps its own. Only images with samples are wrapped (their
  `.source` is the stored image); others are unchanged. `samples="keep"` gives the old
  behaviour; `Image.as_axes` still keeps `s` by default. eubi-bridge 0.3.3 must read the
  channel names of the stored image (`image.source.metadata`) where it folds samples
  itself, before widening its bound to `<0.4`.

- A `Plate`, `Well`, `Field` or `Acquisition` object given as an index value raises
  `TypeError` (it selected nothing): `select(well=plate.wells[2])` names
  `well=plate.well_index(...)` and `well="C3"`. Row, column and well names on a file
  opened without `plates=True` raise `ValueError` naming it.
- **Breaking:** `Plate.rows` and `Plate.columns` slice the plate (below); the row and
  column names they held are `Plate.row_names` and `Plate.column_names`. Update
  `plate.rows[well.row]` to `plate.row_names[well.row]`; `len(plate.rows)` still works.
  The `Plate(...)` fields are named `row_names` / `column_names` too.

### New (containment, decision C-19)

- Every level knows what it is and what holds it: `.kind` (`"file"`, `"plate"`,
  `"well"`, `"field"`) and `.parent` (a field's well, a well's plate, a plate's file).
- Accessors go down only, by level: a file holds `.plates`, a plate `.wells`, a well
  `.fields`, a field `.images`; another level's accessor (`well.plates`, `f.wells`) raises
  `AttributeError` naming what the object holds and `.parent`.
- `plate.rows[...]` / `plate.columns[...]` give a part of the plate, still a plate: an
  index, a slice (negative bounds from the layout's end), a name or a list of them, in
  either order (`plate.rows[2:5].columns[3:7]`), as `select(row=..., column=...)`.
  Positions are the whole layout's; `well_index` answers with the index the images carry;
  `is_part` says whether a plate is a part.

## 0.2.1 (2026-10-23): plates and composites from more real files

A patch release: what 0.2.0 read keeps its pixels and positions; files it refused or
misread now open. Found on the 2026-10-22 round of new samples (three full plates and
30 new sample sets; `C:\Users\oezdemir\Desktop\data\microscopy\catalogue.csv`).

### Fixed

- CZI scenes of large compressed tiles (JPEG XR slide scans, JPEG, zstd) are read much faster:
  a scene was read in row bands of about 8 MB, shorter than one tile, so every band decoded the
  tiles it crossed again (237 decodes for 25 tiles in one 10240 x 10240 read; now 43). A band is
  now at least one tile tall. A 50821 x 56323 RGB slide scan (iCAIRD, 8.6 GB) converts to
  OME-Zarr in 96 s instead of 588 s, with identical pixels.
- MetaMorph `.nd` sets whose wave names hold a `_`: MetaMorph writes it as `-` in the
  file names (`WaveName` `iSIM1_DAPI` -> `_w1iSIM1-DAPI`); both spellings are looked
  for. Such a set stopped with "none of the fields it lists has any of its files"
  (Zenodo 7963332).
- Micro-Manager 2.0.0 image-per-file acquisitions, whose `metadata.txt` names each plane
  with its position folder (`Pos0/img_...`) and keys its coordinates `FrameIndex` /
  `ChannelIndex` / `SliceIndex`: the folder was joined twice and every plane was
  "missing" (Zenodo 6659532). The channel names of a set read through an axes wrapper
  (`open(..., axes=...)`) no longer fail.
- OME companion files whose bytes are not in the encoding their XML declaration says
  (Prairie View / Bruker: Windows `µ` bytes under UTF-8) are read as cp1252 (else
  latin-1) with a `CompanionWarning` instead of failing; the Bruker T-series of Zenodo
  15224926 opens as one 30000-frame image, and its members open the whole set.
- CellVoyager CV7000 / CV8000 measurements whose files use another XML namespace prefix
  than `bts:` (or none) were not recognised; elements and attributes are matched by
  namespace, numbers with a decimal comma are read. A plane listed twice is read from the
  first record whose file exists (a metadata-only record never shadows a real one). A
  measurement of several timelines (`TimelineIndex`) is read, the timelines merged as
  Bio-Formats merges them: each timeline's timepoints counted from its own first, a
  plane a second timeline images again with the same channel and timepoint a channel of
  its own, named after its timeline (checked against Bio-Formats' expected results for
  all 14 synthetic packages of Zenodo 21334895); it was refused.
- Harmony: the analysis folders `Evaluation1`, `Evaluation2`, ... of a measurement are
  parts of its index (`group_files` lists them with the measurement; a converter given the
  folder no longer takes their XML files as inputs), and a plate whose index gives no
  `Name` nor `PlateID` is named after its measurement folder.
- Olympus OIB / OIF: a time series whose T axis has `Interval` 0 (frames as fast as the
  scan allows: a RICS series, Zenodo 11075037) gets its time step from the axis span
  (`EndPosition` - `StartPosition` over n - 1), as Bio-Formats computes it; a Z or T axis
  of one element gives no step.

### Added

- MetaXpress / ImageXpress z-series: a plate whose HTD gives `ZSteps` is read with its
  z planes from the `ZStep_1` .. `ZStep_<n>` folders (per time point when there are
  several); `ZStep_0`, the projection written when `ZProjection` is TRUE, is left out.
  The copies of the HTD in those folders are parts of the plate's: `group_files` lists
  one plate, and opening a copy opens the plate. The z step itself is not read (the HTD
  gives none). Such plates were refused (Zenodo 23468516, 12724928).
- Leica LIF / XLEF tile scans read with `tiles="mosaic"`: one image per scan, each tile
  at its stage position (`TileScanInfo` PosX / PosY, along the image's axes) on one
  canvas, nominal like the CZI and Olympus mosaics -- nothing registered, the later
  tile supplying an overlap's pixels. LAS's own merged images are registered and differ
  (checked on Intro.lif: same corner and orientation). They were refused; a scan whose
  tiles have no position (SwapXY / FlipX / FlipY set) still is.
- Olympus OIB / OIF lambda (spectral) scans: axis `L` gives one image per emission
  band (index `emission`, its wavelength in `metadata.index_values` from the axis' start
  and step), as for OIR. They were refused (Zenodo 14925254).
- Leica LIF / XLEF channel names and widefield emission wavelengths, from the image's
  hardware setting: confocal, the active detectors' dyes (`DyeName`, LAS's `Leica/`
  prefix dropped) else the detector's name (`HyD S 2`); widefield, the user's channel
  name (`UserDefName`) else the filter cube, with `EmissionWavelength`. Only when the
  setting describes exactly the image's channels, as before.

## 0.2.0 (2026-10-22): coordinate systems, transformations and the file's tree

A minor release under the release policy: positions some users already have change (the
QPTIFF overview and label pictures, the ND2 y step, a Leica SCN macro picture), so it is
not a patch. eubi-bridge 0.3.0 and 0.3.1 bound micro-reader below 0.2 and keep 0.1.0;
eubi-bridge 0.3.2 is the first that reads 0.2.0 (it writes each image's coordinate system).
The new attributes are additive: code that reads only `metadata.position` keeps working.

### Added

- **Coordinate systems.** A position now says which space it is in. `File.coordinate_systems` lists the shared coordinate systems of a file (`CoordinateSystem(id, name, axes, estimated)`), declared when the file opens, without reading any image's metadata. `Metadata.coordinate_system` is the id of the system `metadata.position` is in: set exactly when the position is not empty, None for an image without a position. `Metadata.unplaced()` drops both. Ids are made of `[a-zA-Z0-9_-]` only: other characters become `_`, and an id never holds `.` or `--`.
- **Systems per format.**

  | Format | System |
  | --- | --- |
  | CZI | `stage`, one per file. Label and slide-preview pictures have no position. |
  | ND2 | `stage`, for files calibrated with a camera-to-stage matrix |
  | OME-TIFF, OME companion sets | `stage` |
  | Imaris | `stage` |
  | Leica LIF | `stage` when all placed elements come from one session (one microscope, one LAS X run, no break over 2 hours); a file of several sessions gets one system per session, `stage-r0`, `stage-r1`, ... in series order; an element that records too little to tie it to a session gets `stage-s<series>` |
  | Harmony, CellVoyager plates | one per well: `well-B2`; `well-p<plate>-B2` with several plates. Positions are relative to the well centre. |
  | SVS, SCN, QPTIFF slides | `slide` |
  | FluoView tiling sets (`.omp2info`) | `stage`, all groups |
  | BigDataViewer / BigStitcher | `global`, for images whose view transforms are plain (diagonal, positive) |

  Every other format gives no position and declares no system.
- **Transformations.** `File.coordinate_transformations` holds the edges that are not plain positions (`Transformation(type, input, output, params, name)`). BigDataViewer fills it: an image whose nominal view transform turns, shears or mirrors it gets an affine edge into `global` instead of a position, and a registration (stitching, ICP, bead registration) becomes an edge into `global-registered`, a system marked `estimated=True`.
- **The file's tree.** `File.collection` is a `Collection(name, kind, index, children)`: plate > well > field, and series outside plates. A field or series holding one image is that image; tiles, views and resolution levels make no collection of their own. It is built from the current images, so it follows `open(axes=...)`, and it reads no image metadata. The root is named after the file without its extension (`cells.ome.tif` and `cells.ome.zarr` give `cells`; a folder keeps its name), a plate without a name is `plate<n>`; ome_zarr_pyramid builds the same tree.
- `Axis`, `CoordinateSystem`, `Transformation`, `Collection` and `InvariantError` are exported from `micro_reader`.

### Fixes

- QPTIFF overview and label pictures were placed by their corner, about 31 mm off: their position tags are centres, and are now read as such.
- A BigDataViewer image is placed only when all its views (every time point and channel) share one placement; before, only the first view was read.
- A Leica SCN macro picture is placed on the slide, in the same frame as the scan.
- An ND2 position steps along y by the y pixel size (it used x's; the same value in every file seen so far).

### Known limits

- Leica positions are unchanged and can be tens of micrometres off (field centre versus first pixel); a check is planned.
- The FluoView tiling grid step comes from one public sample and is 2-6 px short per tile on it.

## 0.1.0 (2026-10-21)

### Breaking changes

- **The image index `scene` is now called `series`.** Every image index key, `File.select(series=...)`, `File.index_range`, `File.outline()` (`series 0: ...`), image names (`file.czi series 0 tile 3`), `Image.__repr__`, `as_axes` and every backend that builds an index (BDV, OME companion, CZI, HDF5, ilastik, Imaris, Leica, MetaMorph, Micro-Manager, ND2, NDPIS, OIR, omp2info, TIFF, VSI) use the new name. Plates are unchanged: their images are indexed by `plate`, `acquisition`, `well` and `field`, with no `series`. The old name is never reused: storing it, or reading it from an image's index, raises (see "Guards").
- `File.select(scene=...)` raises a `KeyError` that names `series`.
- A damaged CZI's `File.damage` keys `scenes_affected` / `scenes_unreadable` are now `series_affected` / `series_unreadable`, and the damaged-file warning says "series".
- `micro_reader.INDEX_NAMES` and the plate containment order (`_plate.CONTAINMENT`) say `series`.
- File.collection (the coordinate systems of plan 9.7) is not in this release.

### Fixes

- The CZI label and slide preview pictures (attachments listed as further series) no longer get a stage position (`metadata.position` is `{}`). Their inner CZIs' stage tags are in a frame not verified against the slide's: some were 46-105 mm away from the slide. They get one back once that frame is verified (plan 4.18).

### Guards

- **The index guard.** `Image.index` is an `ImageIndex`, a `dict` subclass. Storing the key `scene` raises a `KeyError` (`index["scene"] = ...`, `update`, `|=`, `setdefault`, `ImageIndex(...)`, `ImageIndex.fromkeys`), and so do `index["scene"]`, `index.get("scene")`, `"scene" in index`, `index.pop("scene")` and `del index["scene"]`, which on a plain dict would answer quietly. The message is "the image index 'scene' is now called 'series' (micro-reader 0.1.0); use 'series'". `copy()`, `|` (either side), `copy.deepcopy` and pickling keep the type, so indices sent to worker processes stay guarded. Copies made with `dict(index)` or `{**index}`, `keys()`, `items()`, JSON and `==` are not guarded: packages that read micro-reader rename in the same release instead.
  - Cost: none measurable. `File.index_range` and `File.select` read the indices through `dict`'s own methods, and are faster than in 0.0.4 (100,000 images: `index_range` 20 ms against 64 ms, `select` 9 ms against 25 ms); building an `ImageIndex` costs about 0.3 microseconds per image.
  - Removal: when no supported eubi-bridge release needs it and at least three micro-reader minor releases have passed (release policy rule 4), checked by the release version matrix; not before.

- **The import guard against old eubi** (plan 8.28). eubi-bridge 0.1.3 to 0.2.x and eubi-bridge-lite below 0.3.0 still read `scene`: beside micro-reader 0.1.0, full eubi-bridge would switch silently to its older readers, and eubi-bridge-lite would fail every file with a wrong message. So `import micro_reader` refuses to load next to them. It raises an `ImportError` that names the installed eubi version and the two ways out: upgrade eubi (`pip install -U 'eubi-bridge>=0.3.0'`, or the same for `eubi-bridge-lite`), or keep that eubi with the micro-reader it was built for (`pip install 'micro-reader<0.1'`). eubi-bridge 0.1.2 and older never use micro-reader and are not refused; development builds of 0.3.0 (`0.3.0.dev0`, `0.3.0rc1`) are not refused either. The check reads the versions of the installed packages (`importlib.metadata`); it never imports eubi, and a refused import loads nothing else. An editable install of eubi is checked like any other: its recorded version can be out of date, so the message then says to reinstall it. An eubi whose version cannot be read (not a PEP 440 version, or none recorded) is not checked: the import goes on with one warning that names the version, or says that none is recorded.
  - Escape: the environment variable `MICRO_READER_SKIP_EUBI_CHECK=1` skips the check, with one warning per process. Only the value `1` skips it; any other value keeps the check. It is meant for work on an eubi checkout; the release version matrix strips it from every run.
  - Cost: about 1 ms per import when no eubi is installed (a listing of the folders on `sys.path`); with an eubi installed, the version lookup adds about 35 ms (measured: 140 ms -> 175 ms for the whole `import micro_reader`), next to eubi's own much longer import.
  - Removal: when every eubi-bridge / eubi-bridge-lite line below 0.3.0 has left the support window, checked by the release version matrix; not before.

### Supported consumers

- eubi-bridge and eubi-bridge-lite 0.3.0 (the first releases that read `series`).
- Older eubi-bridge / eubi-bridge-lite releases read `scene`: they keep micro-reader below 0.1 (`pip install 'micro-reader<0.1'`; the pin releases 0.1.7 and 0.2.1 require it).
