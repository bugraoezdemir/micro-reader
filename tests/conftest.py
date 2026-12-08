"""Session-wide checks shared by every test module."""
import builtins
import os
import weakref

import pytest

#: backends whose images carry a position without a coordinate system today:
#: the spatial check below tolerates that for them (plan I3 cannot hold before
#: a backend declares its systems).  Each backend task of plan 9.7 removes its
#: backend's name (``File.backend``) once the backend declares the file's
#: systems and sets ``metadata.coordinate_system`` beside every position; the
#: check is strict for every backend not listed.  Companion sets opened
#: through a member are the "tiff" backend.
POSITIONS_WITHOUT_A_SYSTEM = {"ndpis"}


def strict_placement(f) -> bool:
    """Whether a position without a system fails the run for file *f*."""
    return f.backend not in POSITIONS_WITHOUT_A_SYSTEM


@pytest.fixture(autouse=True, scope="session")
def backends_in_their_own_axes():
    """The backends' tests check each backend's own axes, shapes and internals
    (its contract): ``micro_reader.open`` defaults to ``axes="native"`` in this
    session.  ``open``'s real default since 0.4.0 is ``"canonical"`` (decision
    MR-4), tested in test_axes.py through ``micro_reader._registry.open``."""
    import micro_reader
    real_open = micro_reader.open

    def native_open(*args, **kwargs):
        kwargs.setdefault("axes", "native")
        return real_open(*args, **kwargs)

    micro_reader.open = native_open
    try:
        yield
    finally:
        micro_reader.open = real_open


@pytest.fixture(autouse=True)
def crate_tuning_back_to_defaults():
    """The Rust route's read tuning (the crate's read gap and memory sizes, which tests
    set through ``_route``) back to the defaults after every test."""
    yield
    import micro_reader
    if micro_reader.FILE_ROUTE == "rust":
        import micro_reader_core
        micro_reader_core.set_read_gap(None)
        micro_reader_core.reset_memory_tuning()


@pytest.fixture(autouse=True, scope="session")
def every_index_is_a_dict():
    """Every image ``micro_reader.open`` gives out in the whole session -- its
    images, their resolution levels and parts, also with ``axes=``,
    ``samples=`` and ``resolutions="all"`` -- has a plain dict as its index
    (plan 3.24, decided 2026-12-04)."""
    import micro_reader

    real_open = micro_reader.open
    bad, checked = [], [0]

    def checking_open(*args, **kwargs):
        f = real_open(*args, **kwargs)
        for image in list(f.images) + f._every_image():
            checked[0] += 1
            if type(image.index) is not dict:
                bad.append(f"{f.path}: {image.name!r} has a {type(image.index).__name__}")
        return f

    micro_reader.open = checking_open
    try:
        yield
    finally:
        micro_reader.open = real_open
    assert not bad, "images whose index is no dict:\n" + "\n".join(bad[:20])


def _hook_metadata(Image, wrapper, observer):
    """Run *wrapper* as ``Image.metadata`` (the Python route's Image), or call
    *observer(image, metadata)* on each image's first metadata read (the Rust route: its
    Image is a Rust class, whose properties cannot be replaced;
    ``micro_reader_core._observe_metadata``). Returns what undoes it."""
    import micro_reader
    if micro_reader.FILE_ROUTE != "rust":
        real = Image.metadata
        Image.metadata = property(wrapper)

        def undo():
            Image.metadata = real
        return undo
    import micro_reader_core
    micro_reader_core._observe_metadata(observer)
    return lambda: micro_reader_core._unobserve_metadata(observer)


@pytest.fixture(autouse=True, scope="session")
def every_file_keeps_the_spatial_invariants():
    """Every file ``micro_reader.open`` gives out in the whole session keeps
    the spatial model's invariants (plan 3.22, ``micro_reader._spatial``):

    - declaring ``coordinate_systems``, ``coordinate_transformations`` and
      ``collection`` at open reads no image's metadata (a count of first
      metadata reads stays put: the backend hook may use the indices, the
      plates and the file's header, never ``_read_metadata``);
    - the tree (``collection``) agrees with the indices and holds exactly
      the full-resolution objects of ``images`` (I7, ``check_tree``);
    - I1 and I5 hold for what the file declares (checked inside the
      properties: a violation raises at open);
    - every image metadata read later in the session (levels and parts too)
      keeps I2 and I3: ``coordinate_system`` is a declared, non-estimated
      system, and set exactly when ``position`` is not empty.  For the
      backends in ``POSITIONS_WITHOUT_A_SYSTEM`` a position without a system
      is tolerated until their 9.7 task lands (and removes them from it).
      Images whose metadata is already there when ``open`` returns (a backend
      that fills ``_metadata`` while opening, e.g. mrc) are checked at open.

    Failures are collected and reported once, at the end of the session."""
    import micro_reader
    from micro_reader import Image                  # the route's: the crate's wrapper on Rust
    from micro_reader._errors import InvariantError
    from micro_reader._spatial import check_placement, check_tree

    real_open, real_metadata = micro_reader.open, Image.metadata
    bad, reads = [], [0]
    declared = weakref.WeakKeyDictionary()      # native image -> (path, strict, systems)

    def check(image, meta, info):
        path, strict, systems = info
        try:
            check_placement(meta, systems, where=f"{path}: {image.name!r}",
                            require_system=strict)
        except InvariantError as exc:
            bad.append(str(exc))

    def counting_metadata(self):
        first = self._metadata is None
        meta = real_metadata.fget(self)
        if first:
            observed(self, meta)
        return meta

    def observed(image, meta):
        reads[0] += 1
        info = declared.get(image)
        if info is not None:
            check(image, meta, info)

    def checking_open(*args, **kwargs):
        f = real_open(*args, **kwargs)
        before = reads[0]
        systems = f.coordinate_systems                  # I1, I5: raise at open
        f.coordinate_transformations
        tree = f.collection
        if reads[0] != before:
            bad.append(f"{f.path}: declaring the coordinate systems or the tree read the "
                       f"metadata of {reads[0] - before} image(s) (plan 4.2: a backend "
                       "declares them from what opening already read)")
        try:
            check_tree(tree, f.images, where=f.path)    # I7: tree and index agree (3.8)
        except InvariantError as exc:
            bad.append(str(exc))
        for image in f._every_image():
            declared[image] = info = (f.path, strict_placement(f), systems)
            if image._metadata is not None:             # read while opening: no first read
                check(image, image._metadata, info)     # comes later, so check it now
        return f

    undo = _hook_metadata(Image, counting_metadata, observed)
    micro_reader.open = checking_open
    try:
        yield
    finally:
        micro_reader.open = real_open
        undo()
    assert not bad, "spatial invariants broken:\n" + "\n".join(bad[:20])


#: the formats micro-reader places nowhere (plan 4.12): no position they
#: record is verified, so none is given (MetaMorph's and Micro-Manager's
#: ``stage_position`` stays as recorded, 3.27).  Keyed by (``File.backend``,
#: ``File.format``).  A file of one of these declares no coordinate system and
#: no transformation, and every image it gives out has ``position == {}`` and
#: ``coordinate_system`` None.  A task that places one of them -- after
#: checking its positions on real files -- removes the format's pair.
UNPLACED_FORMATS = {
    # the plan's list (4.12)
    ("metamorph", "metamorph"), ("incell", "incell"), ("oif", "oif"), ("oif", "oib"),
    ("nd2", "nd2-legacy"), ("oir", "oir"), ("vsi", "vsi"), ("vsi", "ets"),
    ("tiff", "bif"), ("tiff", "philips"), ("dv", "dv"), ("mrc", "mrc"),
    ("tiff", "tiff"), ("tiff", "bigtiff"),
    ("hdf5", "luxendo"), ("hdf5", "fiji-hdf5"), ("ilastik", "ilastik"),
    ("metaxpress", "metaxpress"),
    # no position either, and no row of 4.3-4.11 places them
    ("ics", "ics"), ("micromanager", "micromanager-files"),
    ("raster", "png"), ("raster", "jpeg"), ("raster", "bmp"),
    ("tiff", "imagej"), ("tiff", "lsm"), ("tiff", "stk"), ("tiff", "eer"), ("tiff", "ndpi"),
    ("tiff", "ndtiff"), ("tiff", "micromanager"), ("tiff", "scanimage"),
}


@pytest.fixture(autouse=True, scope="session")
def unplaced_formats_stay_unplaced():
    """Every file ``micro_reader.open`` gives out in the whole session in one
    of ``UNPLACED_FORMATS`` (plan 4.12) declares no coordinate system and no
    transformation, and every image metadata read from it later (levels and
    parts too) has ``position == {}`` and ``coordinate_system`` None.  A
    position appearing for one of these formats fails the run until a task
    has checked it and removed the format's pair.  Failures are collected and
    reported once, at the end of the session."""
    import micro_reader
    from micro_reader import Image                  # the route's: the crate's wrapper on Rust

    real_open, real_metadata = micro_reader.open, Image.metadata
    bad = []
    unplaced = weakref.WeakKeyDictionary()      # native image -> (path, (backend, format))

    def checking_metadata(self):
        first = self._metadata is None
        meta = real_metadata.fget(self)
        if first:
            observed(self, meta)
        return meta

    def observed(image, meta):
        if image in unplaced:
            path, pair = unplaced[image]
            if meta.position or meta.coordinate_system is not None:
                bad.append(f"{path}: {image.name!r} ({pair[0]}, {pair[1]}) has position "
                           f"{sorted(meta.position)} in {meta.coordinate_system!r} (plan 4.12: "
                           "this format is placed nowhere; verify its positions, then remove "
                           "it from UNPLACED_FORMATS)")

    def checking_open(*args, **kwargs):
        f = real_open(*args, **kwargs)
        pair = (f.backend, f.format)
        if pair in UNPLACED_FORMATS:
            if f.coordinate_systems or f.coordinate_transformations:
                bad.append(f"{f.path}: ({pair[0]}, {pair[1]}) declares "
                           f"{[s.id for s in f.coordinate_systems]} and "
                           f"{len(f.coordinate_transformations)} transformation(s) (plan 4.12: "
                           "this format is placed nowhere)")
            for image in f._every_image():
                unplaced[image] = (f.path, pair)
        return f

    undo = _hook_metadata(Image, checking_metadata, observed)
    micro_reader.open = checking_open
    try:
        yield
    finally:
        micro_reader.open = real_open
        undo()
    assert not bad, "unplaced formats placed:\n" + "\n".join(bad[:20])


def _block_tifffile_for_micro_reader():
    """MICRO_READER_TEST_NO_TIFFFILE=1 (Workplan MR56 stage 6): micro-reader's own modules
    cannot import tifffile while MICRO_READER_TIFF=rust (the tests still write their files
    with it, and compare with the Python route), so a run on the Rust route shows every
    place that still needs it."""
    real = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        importer = (globals or {}).get("__name__", "")
        if level == 0 and (name == "tifffile" or name.startswith("tifffile."))                 and importer.startswith("micro_reader") and os.environ.get("MICRO_READER_TIFF", os.environ.get("MICRO_READER_ROUTE", "rust")) == "rust":
            raise ImportError(f"tifffile blocked for {importer} (MICRO_READER_TEST_NO_TIFFFILE)")
        return real(name, globals, locals, fromlist, level)
    builtins.__import__ = guarded


if os.environ.get("MICRO_READER_TEST_NO_TIFFFILE") == "1":
    _block_tifffile_for_micro_reader()


#: tests that need micro-reader-core's read engine: the Rust models' tests, the formats read
#: only in Rust, and the checks that Rust is the default route. Without native code
#: (MICRO_READER_NO_NATIVE=1, CI's reference-decoder run) or with the engine off
#: (MICRO_READER_ENGINE=0) every switch not set means the Python route (micro_reader._routes)
ENGINE_MODULES = {"test_tiff_model", "test_tiff_kinds", "test_fileset_rust", "test_gatan", "test_mrxs",
                  "test_cellh5", "test_vms", "test_trestle", "test_dicom_slide"}
ENGINE_TESTS = {"test_rust_is_the_default_and_python_the_reference"}


def pytest_collection_modifyitems(config, items):
    if not (os.environ.get("MICRO_READER_NO_NATIVE") or os.environ.get("MICRO_READER_ENGINE") == "0"):
        return
    skip = pytest.mark.skip(reason="needs micro-reader-core's read engine (no native code / engine off)")
    for item in items:
        module = item.module.__name__.rsplit(".", 1)[-1] if item.module is not None else ""
        if module in ENGINE_MODULES or item.originalname in ENGINE_TESTS:
            item.add_marker(skip)
