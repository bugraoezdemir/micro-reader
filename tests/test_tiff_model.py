"""The TIFF images and read plans on the Rust model (backends/_tiff_model.py on
micro-reader-core's TiffModel.images / plan; Workplan MR25, MR56) against the Python
route (tifffile), on files tifffile writes in many layouts: strips and tiles, samples
interleaved and planar, predictors, compressions, BigTIFF, multi-page stacks, ImageJ
hyperstacks, OME pyramids, rename, missing planes and segments, read_many. Layouts the
read engine does not decode yet must fall back to the older route, with the same
result.

On the Rust route (``MICRO_READER_FILE=rust``) the same files are read by the reader
crate's ``File`` and compared with the Python route's tifffile reader
(``micro_reader._registry.open`` with ``MICRO_READER_TIFF=python``), the reference here:
the crate against tifffile."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

import micro_reader                                                  # noqa: E402
from micro_reader.backends import _tiff_rust                         # noqa: E402
from _route import RUST, python_route_only                           # noqa: E402

pytestmark = pytest.mark.skipif(not _tiff_rust.available() or not hasattr(_tiff_rust._core.TiffModel, "images"),
                                reason="micro-reader-core without TiffModel.images")
RNG = np.random.default_rng(42)


def _opener(route):
    """``micro_reader.open``; on the Rust route the reference (*route* "python") is the
    Python route's tifffile reader, *route* "rust" the crate."""
    if RUST and route == "python":
        from micro_reader._registry import open as python_open

        def native_open(*args, **kwargs):          # as conftest's micro_reader.open
            kwargs.setdefault("axes", "native")
            return python_open(*args, **kwargs)
        return native_open
    return micro_reader.open


#: the class of a file the crate reads: the Python route's TIFF model, or the Rust route's File
ON_THE_MODEL = "File" if RUST else "ModelFile"


def _open(path, route, monkeypatch, **kw):
    monkeypatch.setenv("MICRO_READER_TIFF", route)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        f = _opener(route)(str(path), **kw)
    return f, [(type(x.message).__name__, str(x.message)) for x in w]


def _describe(f):
    return [(im.name, dict(im.index), im.axes, im.shape, str(im.dtype), [lv.shape for lv in im.resolutions],
             im.read_unit, im.metadata) for im in f.images]


def same(path, monkeypatch, model=True, **kw):
    """The file read on both routes: same images, warnings and pixels; on the model (or not)."""
    a, wa = _open(path, "python", monkeypatch, **kw)
    b, wb = _open(path, "rust", monkeypatch, **kw)
    with a, b:
        assert type(b).__name__ == (ON_THE_MODEL if model else "_TiffFile"), type(b).__name__
        assert (a.backend, a.format) == (b.backend, b.format)
        assert _describe(a) == _describe(b)
        assert wa == wb
        for x, y in zip(a.images, b.images):
            for lx, ly in zip(x.resolutions, y.resolutions):
                np.testing.assert_array_equal(np.asarray(ly[...]), np.asarray(lx[...]))
                # a region off the segments' grid
                key = tuple(slice(n // 3, n - n // 4) if n > 2 else slice(None) for n in lx.shape)
                np.testing.assert_array_equal(np.asarray(ly[key]), np.asarray(lx[key]))
    return b


CASES = {
    "strips": dict(data=RNG.integers(0, 65535, (37, 51), dtype="u2"), rowsperstrip=7),
    "one strip": dict(data=RNG.integers(0, 255, (20, 30), dtype="u1")),
    "tiles zlib predictor": dict(data=RNG.integers(0, 4000, (70, 90), dtype="u2"), tile=(32, 32),
                                 compression="zlib", predictor=True),
    "lzw float predictor": dict(data=RNG.random((40, 33), dtype="f4"), compression="lzw", predictor=3, rowsperstrip=9),
    "packbits": dict(data=RNG.integers(0, 3, (25, 40), dtype="u1"), compression="packbits"),
    "zstd tiles": dict(data=RNG.integers(-500, 500, (64, 80), dtype="i2"), tile=(16, 32), compression="zstd"),
    "rgb contig": dict(data=RNG.integers(0, 255, (30, 40, 3), dtype="u1"), photometric="rgb", rowsperstrip=4),
    "rgb planar": dict(data=RNG.integers(0, 255, (3, 30, 40), dtype="u1"), photometric="rgb", planarconfig="separate",
                       rowsperstrip=5),
    "big endian": dict(data=RNG.integers(0, 65535, (21, 17), dtype="u2"), byteorder=">"),
    "bigtiff": dict(data=RNG.integers(0, 255, (5, 30, 20), dtype="u1"), bigtiff=True),
    "stack": dict(data=RNG.integers(0, 255, (6, 25, 35), dtype="u1"), rowsperstrip=10),
    "jpeg rgb": dict(data=np.repeat(RNG.integers(0, 255, (64, 64, 1), dtype="u1"), 3, axis=2), photometric="rgb",
                     compression="jpeg", tile=(32, 32)),
    "float64": dict(data=RNG.random((12, 19)), compression="zlib"),
}


@pytest.mark.parametrize("name", list(CASES))
def test_layouts(tmp_path, monkeypatch, name):
    kw = dict(CASES[name])
    data = kw.pop("data")
    path = tmp_path / "x.tif"
    try:
        tifffile.imwrite(path, data, **kw)
    except (KeyError, ImportError) as exc:     # tifffile writes this codec with imagecodecs only
        pytest.skip(f"tifffile cannot write {name!r} here: {exc}")
    same(path, monkeypatch)


def test_imagej_hyperstack(tmp_path, monkeypatch):
    path = tmp_path / "ij.tif"
    data = RNG.integers(0, 65535, (3, 4, 2, 20, 24), dtype="u2")            # TZCYX
    tifffile.imwrite(path, data, imagej=True, metadata={"axes": "TZCYX"})
    same(path, monkeypatch)


def test_ome_pyramid_and_resolutions(tmp_path, monkeypatch):
    path = tmp_path / "p.ome.tif"
    base = RNG.integers(0, 60000, (2, 64, 96), dtype="u2")
    with tifffile.TiffWriter(path) as tw:
        tw.write(base, subifds=2, tile=(32, 32), compression="zlib", metadata={"axes": "CYX"})
        tw.write(base[:, ::2, ::2], subfiletype=1, tile=(32, 32), compression="zlib")
        tw.write(base[:, ::4, ::4], subfiletype=1, tile=(16, 16), compression="zlib")
    same(path, monkeypatch)
    f = same(path, monkeypatch, resolutions="all")
    assert [im.index.get("resolution") for im in f.images] == [0, 1, 2]


def test_rename_and_its_refusal(tmp_path, monkeypatch):
    path = tmp_path / "q.tif"
    tifffile.imwrite(path, RNG.integers(0, 255, (3, 4, 10, 12), dtype="u1"), metadata={"axes": "QQYX"})
    same(path, monkeypatch, rename={"sequence": "tz"})
    for route in ("python", "rust"):
        monkeypatch.setenv("MICRO_READER_TIFF", route)
        with pytest.raises(micro_reader.UnsupportedFormatError) as e:
            _opener(route)(str(path), rename={"sequence": "t"})
        assert str(e.value).startswith("rename: ")
        if route == "python":
            first = str(e.value)
        else:
            assert str(e.value) == first


def test_refusals_are_the_same(tmp_path, monkeypatch):
    # a one-page file whose description names an index axis inside the page
    path = tmp_path / "s.tif"
    tifffile.imwrite(path, RNG.integers(0, 255, (4, 10, 12), dtype="u1"), metadata={"axes": "QYX"})
    found = []
    for route in ("python", "rust"):
        monkeypatch.setenv("MICRO_READER_TIFF", route)
        with pytest.raises(micro_reader.UnsupportedFormatError) as e:
            _opener(route)(str(path))
        found.append(str(e.value))
    assert found[0] == found[1]


def test_sparse_tiles_read_as_nodata(tmp_path, monkeypatch):
    path = tmp_path / "sparse.tif"
    data = RNG.integers(1, 255, (64, 64), dtype="u1")
    tifffile.imwrite(path, data, tile=(32, 32), compression="zlib")
    # the third tile's offset and byte count made 0: not stored
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        offsets, counts = page.tags["TileOffsets"], page.tags["TileByteCounts"]
        o_at, c_at, n = offsets.valueoffset, counts.valueoffset, len(page.dataoffsets)
        fmt = tif.byteorder + ("I" if offsets.dtype == 4 else "Q")
    import struct
    with open(path, "r+b") as fh:
        size = struct.calcsize(fmt)
        fh.seek(o_at + 2 * size)
        fh.write(struct.pack(fmt, 0))
        fh.seek(c_at + 2 * size)
        fh.write(struct.pack(fmt, 0))
    assert n == 4
    same(path, monkeypatch)


def test_lzma_and_one_bit_on_the_engine(tmp_path, monkeypatch):
    path = tmp_path / "lzma.tif"
    tifffile.imwrite(path, RNG.integers(0, 255, (20, 30), dtype="u1"), compression="lzma", rowsperstrip=6)
    same(path, monkeypatch)
    path = tmp_path / "bits.tif"
    tifffile.imwrite(path, RNG.integers(0, 2, (20, 30)).astype(bool))
    same(path, monkeypatch)


@pytest.mark.parametrize("bits, dtype", [(1, "u1"), (4, "u1"), (12, "u2"), (14, "u2"), (24, "u4"), (16, "u2")])
@pytest.mark.parametrize("byteorder", ["<", ">"])
@pytest.mark.parametrize("compression, fillorder", [(1, 1), (8, 1), (1, 2), (8, 2)])
def test_packed_depths_and_fill_order_on_the_engine(tmp_path, monkeypatch, bits, dtype, byteorder,
                                                     compression, fillorder):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from _tiff_writer import write_tiff
    if bits == 16 and fillorder == 1:
        pytest.skip("whole samples: not packed")
    pytest.importorskip("imagecodecs")             # tifffile unpacks the reference with it
    data = np.random.default_rng(bits).integers(0, 1 << bits, (23, 17), dtype=np.uint64).astype(dtype)
    path = tmp_path / f"p{bits}.tif"
    write_tiff(str(path), data, bits, byteorder=byteorder, rows_per_strip=5, compression=compression,
               fillorder=fillorder)
    same(path, monkeypatch)


def test_read_many_on_the_engine(tmp_path, monkeypatch):
    paths = []
    for k in range(3):
        p = tmp_path / f"m{k}.tif"
        tifffile.imwrite(p, RNG.integers(0, 4000, (40, 50), dtype="u2"), tile=(16, 16), compression="zlib")
        paths.append(p)
    monkeypatch.setenv("MICRO_READER_TIFF", "rust")
    files = [micro_reader.open(str(p)) for p in paths]
    try:
        out = np.zeros((3, 20, 30), "u2")
        micro_reader.read_many([(f.images[0], (slice(5, 25), slice(10, 40)), out[k])
                                for k, f in enumerate(files)])
        for k, p in enumerate(paths):
            np.testing.assert_array_equal(out[k], tifffile.imread(p)[5:25, 10:40])
    finally:
        for f in files:
            f.close()


def test_truncated_file_is_corrupt_on_both(tmp_path, monkeypatch):
    path = tmp_path / "cut.tif"
    tifffile.imwrite(path, RNG.integers(0, 255, (4, 64, 64), dtype="u1"))
    data = path.read_bytes()
    path.write_bytes(data[:len(data) - 3000])
    for route in ("python", "rust"):
        monkeypatch.setenv("MICRO_READER_TIFF", route)
        with pytest.raises(micro_reader.CorruptFileError):
            with _opener(route)(str(path)) as f:
                for im in f.images:
                    np.asarray(im[...])


# -- metadata (tiff::metadata in Rust against _tiff_metadata) -------------------------

def test_imagej_calibration(tmp_path, monkeypatch):
    path = tmp_path / "cal.tif"
    data = RNG.integers(0, 255, (3, 4, 20, 24), dtype="u1")
    tifffile.imwrite(path, data, imagej=True, resolution=(1 / 0.25, 1 / 0.25),
                     metadata={"axes": "TZYX", "unit": "um", "spacing": 2.5, "finterval": 0.5})
    f = same(path, monkeypatch)
    m = f.images[0].metadata
    assert (m.pixel_sizes["x"].value, m.pixel_sizes["z"].value, m.pixel_sizes["t"].value) == (0.25, 2.5, 0.5)


def test_resolution_tags_in_centimetres_only(tmp_path, monkeypatch):
    path = tmp_path / "cm.tif"
    tifffile.imwrite(path, RNG.integers(0, 255, (10, 12), dtype="u1"), resolution=(20000, 40000),
                     resolutionunit="CENTIMETER")
    m = same(path, monkeypatch).images[0].metadata
    assert (m.pixel_sizes["x"].value, m.pixel_sizes["y"].value) == pytest.approx((0.5, 0.25))
    path = tmp_path / "inch.tif"
    tifffile.imwrite(path, RNG.integers(0, 255, (10, 12), dtype="u1"), resolution=(72, 72), resolutionunit="INCH")
    assert not same(path, monkeypatch).images[0].metadata.pixel_sizes


def _ome_with_stamps(path, increment):
    data = RNG.integers(0, 255, (3, 2, 16, 20), dtype="u1")                 # TCYX
    planes = {"PositionX": [100.0] * 6, "PositionXUnit": ["µm"] * 6, "PositionY": [-50.0] * 6,
              "PositionYUnit": ["µm"] * 6, "DeltaT": [0, 0, 2.0, 2.0, 4.0, 4.0], "DeltaTUnit": ["s"] * 6}
    tifffile.imwrite(path, data, ome=True, metadata={
        "axes": "TCYX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5, "PhysicalSizeXUnit": "µm",
        "PhysicalSizeYUnit": "µm", "TimeIncrement": increment, "TimeIncrementUnit": "s",
        "Channel": {"Name": ["DAPI", "GFP"], "EmissionWavelength": [460, 510]}, "Plane": planes})


@pytest.mark.parametrize("increment", [2.0, 1.0])
def test_ome_metadata_and_its_warning(tmp_path, monkeypatch, increment):
    path = tmp_path / "s.ome.tif"
    _ome_with_stamps(path, increment)
    found = []
    for route in ("python", "rust"):
        monkeypatch.setenv("MICRO_READER_TIFF", route)
        with _opener(route)(str(path)) as f:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                m = f.images[0].metadata
            found.append((m, [str(x.message) for x in w], type(f).__name__))
    (a, wa, _), (b, wb, kind) = found
    assert kind == ON_THE_MODEL
    assert a == b and wa == wb
    assert b.pixel_sizes["t"].value == 2.0 and [c.name for c in b.channels] == ["DAPI", "GFP"]
    assert b.position["x"].value == 100.0 - (20 / 2 - 0.5) * 0.5
    assert bool(wb) is (increment != 2.0)


def test_an_ome_tiff_whose_stage_moves_has_plane_positions(tmp_path, monkeypatch):
    """Issue #40, point 6: each timepoint's position, from its first Plane (PositionX / Y,
    the field's centre, moved to the first pixel), the same on both routes; None when no
    timepoint lies elsewhere."""
    data = RNG.integers(0, 255, (3, 2, 16, 20), dtype="u1")                 # TCYX

    def write(path, xs, ys):
        planes = {"PositionX": xs, "PositionXUnit": ["µm"] * 6, "PositionY": ys, "PositionYUnit": ["µm"] * 6}
        tifffile.imwrite(path, data, ome=True, metadata={
            "axes": "TCYX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5, "PhysicalSizeXUnit": "µm",
            "PhysicalSizeYUnit": "µm", "Plane": planes})
    moving, still = tmp_path / "moving.ome.tif", tmp_path / "still.ome.tif"
    write(moving, [100.0, 100.0, 102.0, 102.0, 105.0, 105.0], [-50.0] * 4 + [-49.0] * 2)
    write(still, [100.0] * 6, [-50.0] * 6)
    x0, y0 = 100.0 - (20 / 2 - 0.5) * 0.5, -50.0 - (16 / 2 - 0.5) * 0.5
    for route in ("python", "rust"):
        f, _ = _open(moving, route, monkeypatch)
        with f:
            p = f.images[0].plane_positions()
            assert (p.axes, p.coordinates, p.coordinate_system) == ("tcz", "xy", "stage")
            assert p.values.shape == (3, 1, 1, 2)
            np.testing.assert_allclose(p.values[:, 0, 0], [[x0, y0], [x0 + 2, y0], [x0 + 5, y0 + 1]])
            assert p.at(t=2)["x"].value == pytest.approx(x0 + 5)
            assert p.at(t=0) == f.images[0].metadata.position
        f, _ = _open(still, route, monkeypatch)
        with f:
            assert f.images[0].plane_positions() is None


def test_the_rust_route_needs_no_tifffile(tmp_path, monkeypatch):
    """Workplan MR56 stage 6: with tifffile not installed (None in sys.modules), files open
    and read on the Rust model; a compression only tifffile decodes is refused by name on
    reading, a file the Rust parser refuses with its own reason."""
    import sys
    data = RNG.integers(0, 4000, (3, 40, 50), dtype="u2")
    plain = tmp_path / "plain.tif"
    tifffile.imwrite(plain, data, tile=(16, 16), compression="zlib", photometric="minisblack")
    try:
        lerc = tmp_path / "lerc.tif"
        tifffile.imwrite(lerc, data[0].astype("f4"), compression="lerc", tile=(16, 16))
    except Exception:                                   # noqa: BLE001 - no LERC encoder
        lerc = None
    junk = tmp_path / "junk.tif"
    junk.write_bytes(b"II*\x00" + b"\xff" * 12)
    monkeypatch.setenv("MICRO_READER_TIFF", "rust")
    monkeypatch.setitem(sys.modules, "tifffile", None)
    with micro_reader.open(str(plain)) as f:
        assert type(f).__name__ == ON_THE_MODEL
        got = np.stack([np.asarray(im[...]).reshape(data.shape[1:]) for im in f.images])
        np.testing.assert_array_equal(got, data)
    if lerc is not None:
        # the Python model refuses on reading, naming what would decode it; the crate on
        # opening, naming the compression
        with pytest.raises(micro_reader.UnsupportedFormatError,
                           match="34887" if RUST else "tifffile and imagecodecs"):
            with micro_reader.open(str(lerc)) as f:
                f.images[0][...]
    with pytest.raises(micro_reader.CorruptFileError):
        micro_reader.open(str(junk))


@python_route_only("no per-format switch: the crate reads every format")
def test_the_default_route_is_one_line(tmp_path, monkeypatch):
    """micro_reader._routes.DEFAULTS decides the route of a switch that is not set
    (Workplan MR56 stage 6, MR47): TIFF moves to Rust there, after the speed session."""
    from micro_reader import _routes
    path = tmp_path / "x.tif"
    tifffile.imwrite(path, RNG.integers(0, 255, (20, 30), dtype="u1"))
    monkeypatch.delenv("MICRO_READER_TIFF", raising=False)
    monkeypatch.delenv("MICRO_READER_ROUTE", raising=False)
    with micro_reader.open(str(path)) as f:
        assert type(f).__name__ == ("ModelFile" if _routes.DEFAULTS["TIFF"] == "rust" else "_TiffFile")
    monkeypatch.setitem(_routes.DEFAULTS, "TIFF", "rust")
    with micro_reader.open(str(path)) as f:
        assert type(f).__name__ == "ModelFile"
    monkeypatch.setenv("MICRO_READER_TIFF", "python")        # the switch still wins
    with micro_reader.open(str(path)) as f:
        assert type(f).__name__ == "_TiffFile"
