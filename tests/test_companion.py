"""OME companion files (backends/companion.py, docs/COMPANION.md, CO-1):
synthetic sets of a companion plus small OME-TIFF members, one plane per file
or one multi-page file per timepoint."""
from __future__ import annotations

import os
import subprocess
import sys
import types
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import micro_reader
from micro_reader.backends import companion
from _route import RUST, python_route_only


def _native(*args, **kwargs):
    """``micro_reader.open`` with RGB samples kept as an ``s`` axis: these tests
    check the backend's own layout (open's default folds them into channels)."""
    return micro_reader.open(*args, **{"samples": "keep", **kwargs})

tifffile = pytest.importorskip("tifffile")
RNG = np.random.default_rng(7)
NS = "http://www.openmicroscopy.org/Schemas/OME/2016-06"
Y, X = 20, 24
COLOURS = [16711935, -16776961]                 # OME RGBA: green, red


def _stub(own, points_to, metadata_file="set.companion.ome"):
    """A member's OME-XML: its own UUID and a BinaryOnly stub (None: no stub)."""
    stub = (f'<BinaryOnly MetadataFile="{metadata_file}" UUID="{points_to}"/>'
            if points_to else "")
    own = f' UUID="{own}"' if own else ""
    return f'<OME xmlns="{NS}"{own}>{stub}</OME>'


def _write(folder, *, T=2, C=2, Z=3, order="XYZCT", layout="planes", images=1, own="listed",
           points_to="this", list_uuids=True, physical_z=True, positions_z=None, skip=(),
           name="set.companion.ome", absolute=False, member_shape=None, time=True,
           channel_info=True, metadata_file="set.companion.ome", dpi96=False,
           positions_xy=None, image_name=None):
    """A companion set in *folder*. *layout*: "planes" (one file per plane) or
    "stacks" (one file per timepoint, its planes in DimensionOrder; T must be
    slowest). *time* / *channel_info*: the companion gives a TimeIncrement /
    channel names and colours. *metadata_file*: what members' stubs point to;
    *dpi96*: members carry 96 dpi resolution tags. *own*: each member's own
    UUID "listed" (as in the companion),
    "other", "companion" (the companion's own) or None; *points_to*: its stub points to "this" companion,
    "other", or None (no stub). *skip*: (image, file number) not written.
    *positions_xy*: {t: (x, y)} in um, the PositionX / Y of every plane of that
    timepoint (the field's centre), each image 1000 um further in x; every
    plane gets a Plane element, the other timepoints' without a position.
    *image_name*: the Image's Name (default ``series <n>``).
    -> (companion path, {(image, t, c, z): plane})."""
    os.makedirs(folder, exist_ok=True)
    this = "urn:uuid:companion-0"
    dims = order[2:].lower()
    sizes = {"t": T, "c": C, "z": Z}

    def place(i):
        at = {}
        for a in dims:
            at[a] = i % sizes[a]
            i //= sizes[a]
        return at["t"], at["c"], at["z"]

    n = T * C * Z
    data, xml_images = {}, []
    for im in range(images):
        if layout == "planes":
            groups = [[i] for i in range(n)]
        else:
            per = C * Z
            groups = [list(range(t * per, (t + 1) * per)) for t in range(T)]
        tiffdata = []
        for g, flats in enumerate(groups):
            fname = f"img{im}_part{g:03d}.tif"
            listed = f"urn:uuid:member-{im}-{g}"
            mine = {"listed": listed, "other": f"urn:uuid:else-{im}-{g}", "companion": this, None: None}[own]
            target = {"this": this, "other": "urn:uuid:another-companion", None: None}[points_to]
            desc = _stub(mine, target, metadata_file) if (mine or target) else None
            pages = []
            for i in flats:
                a = RNG.integers(1, 60000, member_shape or (Y, X)).astype("u2")
                data[(im, *place(i))] = a
                pages.append(a)
            if (im, g) not in skip:
                with tifffile.TiffWriter(os.path.join(folder, fname)) as w:
                    for k, a in enumerate(pages):
                        w.write(a, description=desc if k == 0 else None, metadata=None,
                                compression="zlib", tile=(16, 16), contiguous=False,
                                resolution=(96, 96) if dpi96 else None,
                                resolutionunit="INCH" if dpi96 else None)
            t, c, z = place(flats[0])
            # an absolute path from the acquisition computer, which does not exist here
            path = (os.path.join(os.path.abspath(os.sep), "acquisition-pc-x7", fname)
                    if absolute else fname)
            uuid = listed if list_uuids else ""
            tiffdata.append(f'<TiffData FirstT="{t}" FirstC="{c}" FirstZ="{z}" IFD="0" '
                            f'PlaneCount="{len(flats)}"><UUID FileName="{path}">{uuid}</UUID>'
                            f'</TiffData>')
        info = (lambda c: f' Name="ch{c}" Color="{COLOURS[c % 2]}"') if channel_info else             (lambda c: "")
        chans = "".join(f'<Channel ID="Channel:{im}:{c}"{info(c)} SamplesPerPixel="1"/>'
                        for c in range(C))
        planes = ""
        if positions_z is not None:
            planes = "".join(f'<Plane TheT="0" TheC="0" TheZ="{z}" PositionZ="{p}" '
                             f'PositionZUnit="µm"/>' for z, p in enumerate(positions_z))
        if positions_xy is not None:
            def at(t):
                if t not in positions_xy:
                    return ""
                x, y = positions_xy[t]
                return (f' PositionX="{x + 1000 * im}" PositionXUnit="µm" PositionY="{y}" '
                        f'PositionYUnit="µm"')
            planes = "".join(f'<Plane TheT="{t}" TheC="{c}" TheZ="{z}"{at(t)}/>'
                             for t in range(T) for c in range(C) for z in range(Z))
        pz = ' PhysicalSizeZ="2.5" PhysicalSizeZUnit="µm"' if physical_z else ""
        tinc = ' TimeIncrement="60" TimeIncrementUnit="s"' if time else ""
        xml_images.append(
            f'<Image ID="Image:{im}" Name="{image_name or f"series {im}"}"><Pixels ID="Pixels:{im}" '
            f'DimensionOrder="{order}" Type="uint16" SizeX="{X}" SizeY="{Y}" SizeZ="{Z}" '
            f'SizeC="{C}" SizeT="{T}" PhysicalSizeX="0.5" PhysicalSizeY="0.5"{pz} '
            f'{tinc}>{chans}{"".join(tiffdata)}{planes}'
            f'</Pixels></Image>')
    xml = (f'<?xml version="1.0" encoding="UTF-8"?><OME xmlns="{NS}" UUID="{this}">'
           f'{"".join(xml_images)}</OME>')
    path = os.path.join(folder, name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(xml)
    return path, data


def _check(image, data, im=0):
    T, C, Z = image.shape[:3]
    got = image[...]
    for t in range(T):
        for c in range(C):
            for z in range(Z):
                np.testing.assert_array_equal(got[t, c, z], data[(im, t, c, z)])


@pytest.mark.parametrize("layout", ["planes", "stacks"])
@pytest.mark.parametrize("order", ["XYZCT", "XYCZT"])
def test_a_set_reads_as_one_image_with_its_metadata(tmp_path, layout, order):
    path, data = _write(str(tmp_path), layout=layout, order=order)
    with _native(path) as f:
        assert (f.backend, f.format) == ("companion", "ome-companion")
        assert f.indices == [{"series": 0}]
        im = f.images[0]
        assert im.axes == "tczyx" and im.shape == (2, 2, 3, Y, X) and im.dtype == np.uint16
        assert im.name == "series 0"
        _check(im, data)
        # a region across planes and members, against the planes themselves
        part = im[1, :, 1:3, 3:17, 5:21]
        for c in range(2):
            for z in (1, 2):
                np.testing.assert_array_equal(part[c, z - 1], data[(0, 1, c, z)][3:17, 5:21])
        m = im.metadata
        q = micro_reader.Quantity
        assert m.pixel_sizes == {"x": q(0.5, "micrometer"), "y": q(0.5, "micrometer"),
                                 "z": q(2.5, "micrometer"), "t": q(60.0, "second")}
        assert [(c.name, c.color) for c in m.channels] == [("ch0", "#00FF00"), ("ch1", "#FF0000")]


def test_two_images_in_one_companion(tmp_path):
    path, data = _write(str(tmp_path), images=2, layout="stacks")
    with _native(path) as f:
        assert f.indices == [{"series": 0}, {"series": 1}]
        assert [im.name for im in f.images] == ["series 0", "series 1"]
        _check(f.images[1], data, im=1)


def test_a_companion_named_ome_xml_is_recognised(tmp_path):
    path, data = _write(str(tmp_path), name="meta.ome.xml")
    with _native(path) as f:
        assert f.backend == "companion"
        _check(f.images[0], data)


def test_missing_members_read_as_zeros_and_an_image_without_files_is_left_out(tmp_path):
    path, data = _write(str(tmp_path), images=2, layout="stacks",
                        skip={(0, 1), (1, 0), (1, 1)})
    with pytest.warns(micro_reader.MissingImagesWarning):
        f = _native(path)
    with f:
        assert f.indices == [{"series": 0}]               # image 1 has none of its files
        got = f.images[0][...]
        np.testing.assert_array_equal(got[0, 1, 2], data[(0, 0, 1, 2)])
        assert not got[1].any()                          # timepoint 1's file is missing


# -- matching: a member belongs when either UUID check passes -----------------

@pytest.mark.parametrize("own, points_to", [
    ("listed", None),          # its own UUID is the companion's entry
    ("other", "this"),         # Viventis: another UUID, but its stub points here
    ("listed", "other"),       # the entry matches; the stub's other target is outvoted
    (None, None),              # no UUIDs: the file name decides
    ("companion", None),       # Yokogawa CQ1 projections: the companion's own UUID
    ("companion", "other"),    # ... which outvotes a stub's other target too
])
def test_a_member_that_passes_a_check_belongs(tmp_path, own, points_to):
    path, data = _write(str(tmp_path), own=own, points_to=points_to)
    with _native(path) as f:
        _check(f.images[0], data)


@pytest.mark.parametrize("own, points_to", [("other", None), ("other", "other"),
                                            (None, "other")])
def test_a_member_that_fails_and_passes_no_check_is_an_error(tmp_path, own, points_to):
    path, _data = _write(str(tmp_path), own=own, points_to=points_to)
    with pytest.raises(micro_reader.CorruptFileError, match="is not part of the set"):
        _native(path)


def test_without_uuids_in_the_companion_the_name_decides(tmp_path):
    path, data = _write(str(tmp_path), own="other", points_to=None, list_uuids=False)
    with _native(path) as f:
        _check(f.images[0], data)


def test_a_member_of_another_size_is_an_error(tmp_path):
    path, _data = _write(str(tmp_path), member_shape=(Y, X + 1))
    with pytest.raises(micro_reader.CorruptFileError, match="expects"):
        _native(path)


def test_an_absolute_path_that_does_not_exist_falls_back_to_the_folder(tmp_path):
    path, data = _write(str(tmp_path), absolute=True)
    with pytest.warns(micro_reader.CompanionWarning, match="absolute"):
        f = _native(path)
    with f:
        _check(f.images[0], data)


# -- the z step ---------------------------------------------------------------

def test_without_physical_size_z_the_even_position_z_steps_give_it(tmp_path):
    path, _data = _write(str(tmp_path), physical_z=False, positions_z=[10.0, 13.0, 16.0])
    with _native(path) as f, pytest.warns(micro_reader.CompanionWarning,
                                                    match="PositionZ"):
        sizes = f.images[0].metadata.pixel_sizes
    assert sizes["z"] == micro_reader.Quantity(3.0, "micrometer")


def test_uneven_positions_give_no_z_and_members_without_metadata_neither(tmp_path):
    path, _data = _write(str(tmp_path), physical_z=False, positions_z=[10.0, 13.0, 19.0])
    with _native(path) as f, warnings.catch_warnings():
        warnings.simplefilter("error")                   # nothing taken from elsewhere
        assert "z" not in f.images[0].metadata.pixel_sizes


def test_the_members_own_metadata_fills_a_missing_z(tmp_path):
    path, _data = _write(str(tmp_path), physical_z=False, layout="stacks", C=1,
                         own=None, points_to=None)
    for t in range(2):                                   # members with ImageJ z spacing
        member = os.path.join(str(tmp_path), f"img0_part{t:03d}.tif")
        stack = tifffile.imread(member)
        tifffile.imwrite(member, stack, imagej=True, metadata={"spacing": 1.5, "unit": "um"})
    with _native(path) as f, pytest.warns(micro_reader.CompanionWarning,
                                                    match="member file"):
        sizes = f.images[0].metadata.pixel_sizes
    assert sizes["z"] == micro_reader.Quantity(1.5, "micrometer")
    assert sizes["x"] == micro_reader.Quantity(0.5, "micrometer")    # the companion wins


# -- refused ------------------------------------------------------------------

@pytest.mark.parametrize("edit, error", [
    # channels of different samples per pixel in one image
    (lambda x: x.replace('SamplesPerPixel="1"', 'SamplesPerPixel="3"', 1),
     micro_reader.UnsupportedFormatError),
    # SizeC 2 cannot be channels of 3 samples
    (lambda x: x.replace('SamplesPerPixel="1"', 'SamplesPerPixel="3"'),
     micro_reader.CorruptFileError),
    (lambda x: x.replace("</Pixels>", '<BinData Length="0"/></Pixels>'),
     micro_reader.UnsupportedFormatError),
    (lambda x: x.replace('<UUID FileName="img0_part000.tif">urn:uuid:member-0-0</UUID>', ""),
     micro_reader.CorruptFileError),
    (lambda x: x.replace('FirstZ="1"', 'FirstZ="0"', 1), micro_reader.CorruptFileError),
])
def test_what_it_cannot_read_is_refused(tmp_path, edit, error):
    path, _data = _write(str(tmp_path))
    text = open(path, encoding="utf-8").read()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(edit(text))
    with pytest.raises(error):
        _native(path)


# -- a companion whose bytes are not in the encoding it declares ------------------

def _rewrite_bytes(path, edit):
    """The companion at *path* with its bytes changed by *edit*."""
    with open(path, "rb") as fh:
        raw = fh.read()
    with open(path, "wb") as fh:
        fh.write(edit(raw))


def _mis_encoded(raw: bytes, byte: bytes = b"\xb5") -> bytes:
    """*raw* as Prairie View writes it: a UTF-8 BOM, the UTF-8 declaration
    kept, every ``µ`` as the one Windows *byte*."""
    return b"\xef\xbb\xbf" + raw.replace("µ".encode("utf-8"), byte)


def test_a_companion_with_windows_bytes_under_a_utf8_declaration_is_read(tmp_path):
    """Prairie View writes ``µ`` as the one byte 0xB5 into every unit attribute
    of a companion that declares UTF-8 (Bruker, zenodo 15224926): it is read as
    cp1252 with one CompanionWarning naming the file and the encoding, and the
    set reads as it would with proper UTF-8, its members too."""
    path, data = _write(str(tmp_path), positions_z=[1.0, 3.5, 6.0])
    _rewrite_bytes(path, _mis_encoded)
    assert b"\xb5" in open(path, "rb").read() and b"\xc2\xb5" not in open(path, "rb").read()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _native(path) as f:
            (im,) = f.images
            assert im.shape == (2, 2, 3, Y, X)
            _check(im, data)
            z = im.metadata.pixel_sizes["z"]
            assert (z.value, z.unit) == (2.5, "micrometer")      # the µm unit was read
        with _native(_member(str(tmp_path), 2)) as f:  # a member opens the whole
            assert f.backend == "companion" and f.images[0].shape == (2, 2, 3, Y, X)
        with _native(_member(str(tmp_path), 2), multifile=False) as f:
            assert f.images[0].metadata.pixel_sizes["z"].unit == "micrometer"
    told = [w for w in caught if issubclass(w.category, micro_reader.CompanionWarning)]
    assert len(told) == 1                           # parsed once, warned once
    message = str(told[0].message)
    assert repr(path) in message and "'utf-8'" in message and "'cp1252'" in message


def test_a_byte_cp1252_does_not_have_falls_back_to_latin_1(tmp_path):
    path, _data = _write(str(tmp_path))
    _rewrite_bytes(path, lambda raw: _mis_encoded(raw, b"\x81"))   # undefined in cp1252
    with pytest.warns(micro_reader.CompanionWarning, match="read as 'latin-1'"):
        with _native(path) as f:
            (im,) = f.images
            assert im.shape == (2, 2, 3, Y, X)
            assert im.metadata.pixel_sizes["x"].value == 0.5    # "\x81m" is no unit: no z


@pytest.mark.parametrize("edit", [
    lambda raw: _mis_encoded(raw).replace(b"</OME>", b""),     # bad bytes and broken XML
    lambda raw: raw.replace(b"</OME>", b""),                    # fine bytes, broken XML
    lambda raw: b"<OME \xb5 this is not XML at all",             # sniffed, not parsed
], ids=["bad-bytes-broken-xml", "broken-xml", "no-xml"])
def test_what_is_no_xml_in_any_encoding_stays_an_error(tmp_path, edit):
    path, _data = _write(str(tmp_path))
    _rewrite_bytes(path, edit)
    with pytest.raises(micro_reader.CorruptFileError, match="not readable XML"):
        _native(path)


# -- caching and member files ---------------------------------------------------

def test_a_companion_is_parsed_once_while_it_does_not_change(tmp_path, monkeypatch):
    path, _data = _write(str(tmp_path))
    if companion._rust_companion() is not None:
        # the Rust route (Workplan MR56 stage 4) parses in Rust, with its own cache
        from micro_reader.backends import _tiff_rust
        before = _tiff_rust._core.companion_parses()
        for _ in range(3):
            _native(path).close()
        assert _tiff_rust._core.companion_parses() - before == 1
        stat = os.stat(path)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
        _native(path).close()
        assert _tiff_rust._core.companion_parses() - before == 2
        return
    parsed = []
    real = companion._core_class()                     # Core, or RustCore on the Rust route
    monkeypatch.setattr(companion, "_core_class", lambda: lambda p, *a: parsed.append(p) or real(p, *a))
    companion._cores.clear()
    for _ in range(3):
        _native(path).close()
    assert len(parsed) == 1
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    _native(path).close()
    assert len(parsed) == 2


def test_few_members_stay_open_and_threads_read_safely(tmp_path, monkeypatch):
    monkeypatch.setattr(companion, "OPEN_MEMBERS", 2)
    path, data = _write(str(tmp_path), T=3, C=2, Z=4)
    with _native(path) as f:
        im = f.images[0]

        def region(y0):
            got = im[:, :, :, y0:y0 + 5, :]
            for (_i, t, c, z), plane in data.items():
                np.testing.assert_array_equal(got[t, c, z], plane[y0:y0 + 5])
            return True

        with ThreadPoolExecutor(8) as pool:
            assert all(pool.map(region, [0, 5, 10, 15] * 3))
        if not RUST:            # the crate's plane set bounds its open members itself
            assert len(f._members._open) <= 2


# -- CO-2, multifile=False: one member file, its metadata from its companion -------

def _member(folder, number=0):
    return os.path.join(folder, f"img0_part{number:03d}.tif")


def test_a_plane_opened_alone_takes_its_metadata_from_the_companion(tmp_path):
    path, data = _write(str(tmp_path), dpi96=True)       # its 96 dpi is no pixel size
    with _native(_member(str(tmp_path), 4), multifile=False) as f:
        assert f.backend == "tiff" and f.companion == path
        im = f.images[0]
        # plane 4 in XYZCT order: z 1, c 1, t 0; t, c and z are explicit, so kept
        assert im.axes == "tczyx" and im.shape == (1, 1, 1, Y, X)
        np.testing.assert_array_equal(im[0, 0, 0], data[(0, 0, 1, 1)])
        m = im.metadata
        q = micro_reader.Quantity
        assert m.pixel_sizes == {"x": q(0.5, "micrometer"), "y": q(0.5, "micrometer"),
                                 "z": q(2.5, "micrometer"), "t": q(60.0, "second")}
        assert [(c.name, c.color) for c in m.channels] == [("ch1", "#FF0000")]


def test_only_axes_the_companion_says_something_about_are_added(tmp_path):
    path, _data = _write(str(tmp_path), physical_z=False, time=False)
    with _native(_member(str(tmp_path)), multifile=False) as f:
        assert f.images[0].axes == "cyx"                 # channel information only
    path, _data = _write(str(tmp_path / "bare"), physical_z=False, time=False,
                         channel_info=False)
    with _native(_member(str(tmp_path / "bare")), multifile=False) as f:
        im = f.images[0]
        assert im.axes == "yx" and im.metadata.pixel_sizes["x"].value == 0.5


def test_a_multi_page_member_opens_as_its_block_of_the_image(tmp_path):
    path, data = _write(str(tmp_path), layout="stacks")  # one file per t: 2 c x 3 z pages
    with _native(_member(str(tmp_path), 1), multifile=False) as f:
        im = f.images[0]
        assert im.axes == "tczyx" and im.shape == (1, 2, 3, Y, X)
        got = im[...]
        for c in range(2):
            for z in range(3):
                np.testing.assert_array_equal(got[0, c, z], data[(0, 1, c, z)])
        assert [c.name for c in im.metadata.channels] == ["ch0", "ch1"]


def test_without_its_companion_a_stub_opens_plainly_with_a_loud_warning(tmp_path):
    path, data = _write(str(tmp_path), dpi96=True)
    os.remove(path)
    with pytest.warns(micro_reader.CompanionWarning, match="is not there"):
        f = _native(_member(str(tmp_path)), multifile=False)
    with f:
        im = f.images[0]
        assert im.axes == "yx" and im.metadata.pixel_sizes == {}   # never the 96 dpi
        np.testing.assert_array_equal(im[...], data[(0, 0, 0, 0)])


@pytest.mark.parametrize("own, points_to, recognised", [
    ("other", "this", True),           # Viventis
    ("listed", None, None),            # no stub: not a pointer, opens as it is
    ("other", "other", False),         # neither check passes
])
def test_a_member_is_recognised_when_a_check_passes(tmp_path, own, points_to, recognised):
    path, _data = _write(str(tmp_path), own=own, points_to=points_to)
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        f = _native(_member(str(tmp_path)), multifile=False)
    with f:
        assert (getattr(f, "companion", None) == path) is bool(recognised)
        refused = [w for w in told if issubclass(w.category, micro_reader.CompanionWarning)]
        assert bool(refused) is (recognised is False)


def test_a_stub_may_point_to_an_ome_tiff(tmp_path):
    """The full OME-XML in another member's first page (no .companion.ome):
    a stub pointing to that OME-TIFF takes its metadata from it."""
    path, data = _write(str(tmp_path), metadata_file="img0_part000.tif")
    xml = open(path, encoding="utf-8").read()
    os.remove(path)
    tifffile.imwrite(_member(str(tmp_path), 0), data[(0, 0, 0, 0)],
                     description=xml.encode("utf-8"), metadata=None)   # the master: XML + plane 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", micro_reader.CompanionWarning)
        f = _native(_member(str(tmp_path), 1), multifile=False)
    with f:
        assert os.path.samefile(f.companion, _member(str(tmp_path), 0))
        im = f.images[0]
        assert im.metadata.pixel_sizes["x"].value == pytest.approx(0.5)
        np.testing.assert_array_equal(np.asarray(im[...]).reshape(Y, X), data[(0, 0, 0, 1)])


def _xml_in_every_file(folder, T=3):
    """A multi-file OME-TIFF: one file per timepoint, the full OME-XML in
    every file's first page, no companion.  -> (paths, data)."""
    path, data = _write(folder, layout="stacks", T=T)
    xml = open(path, encoding="utf-8").read().encode("utf-8")
    os.remove(path)
    paths = [_member(folder, g) for g in range(T)]
    for p in paths:
        with tifffile.TiffFile(p) as tif:
            pages = [page.asarray() for page in tif.pages]
        with tifffile.TiffWriter(p) as w:
            for k, a in enumerate(pages):
                w.write(a, description=xml if k == 0 else None, metadata=None)
    return paths, data


def test_multifile_false_opens_one_file_of_a_multi_file_ome_tiff(tmp_path):
    paths, data = _xml_in_every_file(str(tmp_path))
    with _native(paths[1]) as f:                       # default: the whole set
        assert f.images[0].shape[0] == 3
    with _native(paths[1], multifile=False) as f:      # only its own timepoint
        (im,) = f.images
        assert im.shape[:3] == (1, 2, 3)
        got = im[...]
        for c in range(2):
            for z in range(3):
                np.testing.assert_array_equal(got[0, c, z], data[(0, 1, c, z)])
        assert im.metadata.pixel_sizes["x"].value == pytest.approx(0.5)
        assert [ch.name for ch in im.metadata.channels] == ["ch0", "ch1"]


@python_route_only("the Micro-Manager flags are faked through tifffile here; the crate reads "
                   "real Micro-Manager headers (test_micromanager)")
def test_multifile_false_leaves_micro_manager_stacks_whole(tmp_path, monkeypatch):
    """Micro-Manager splits its files by size, mid-timepoint (61 / 2 planes
    of one timepoint on the OME 4.7 GB sample): a file is no block of the
    image, so multifile=False opens the whole stack, as by default."""
    paths, _data = _xml_in_every_file(str(tmp_path))
    # tifffile takes the file's flags from its first page (patched here: tifffile's path)
    monkeypatch.setenv("MICRO_READER_TIFF", "python")
    monkeypatch.setattr(tifffile.TiffPage, "is_micromanager", property(lambda self: True))
    with _native(paths[1], multifile=False) as f:
        assert f.images[0].shape[0] == 3


def test_multifile_false_leaves_single_file_ome_tiffs_and_others_alone(tmp_path):
    single = str(tmp_path / "single.ome.tif")
    tifffile.imwrite(single, np.zeros((2, Y, X), "u2"), metadata={"axes": "ZYX"})
    plain = str(tmp_path / "plain.tif")
    tifffile.imwrite(plain, np.zeros((Y, X), "u2"))
    for p in (single, plain):
        with _native(p) as a, _native(p, multifile=False) as b:
            assert [im.shape for im in a.images] == [im.shape for im in b.images]


def test_a_renamed_member_is_found_by_its_uuid(tmp_path):
    path, data = _write(str(tmp_path), own="listed", points_to="this")
    renamed = os.path.join(str(tmp_path), "renamed.tif")
    os.rename(_member(str(tmp_path)), renamed)
    with _native(renamed, multifile=False) as f:
        assert f.companion == path
        np.testing.assert_array_equal(f.images[0][0, 0, 0], data[(0, 0, 0, 0)])


def test_an_absolute_pointer_that_does_not_exist_falls_back_to_the_folder(tmp_path):
    gone = os.path.join(os.path.abspath(os.sep), "acquisition-pc-x7", "set.companion.ome")
    path, _data = _write(str(tmp_path), metadata_file=gone)
    with pytest.warns(micro_reader.CompanionWarning, match="does not exist"):
        f = _native(_member(str(tmp_path)), multifile=False)
    with f:
        assert f.companion == path


def test_a_companion_that_does_not_fit_the_file_is_not_used(tmp_path):
    _path, _data = _write(str(tmp_path), member_shape=(Y, X + 1))
    with pytest.warns(micro_reader.CompanionWarning, match="another size"):
        f = _native(_member(str(tmp_path)), multifile=False)
    with f:
        assert f.images[0].axes == "yx" and f.images[0].metadata.pixel_sizes == {}


def test_pages_that_are_not_one_block_are_refused(tmp_path):
    path, _data = _write(str(tmp_path), layout="stacks", C=1)    # pages z 0, 1, 2
    text = open(path, encoding="utf-8").read()
    # file 0 holds z 0 and z 2 of t 0, file 1 the rest
    text = text.replace(
        '<TiffData FirstT="0" FirstC="0" FirstZ="0" IFD="0" PlaneCount="3">'
        '<UUID FileName="img0_part000.tif">urn:uuid:member-0-0</UUID></TiffData>',
        '<TiffData FirstT="0" FirstC="0" FirstZ="0" IFD="0" PlaneCount="1">'
        '<UUID FileName="img0_part000.tif">urn:uuid:member-0-0</UUID></TiffData>'
        '<TiffData FirstT="0" FirstC="0" FirstZ="2" IFD="2" PlaneCount="1">'
        '<UUID FileName="img0_part000.tif">urn:uuid:member-0-0</UUID></TiffData>'
        '<TiffData FirstT="0" FirstC="0" FirstZ="1" IFD="0" PlaneCount="1">'
        '<UUID FileName="img0_part001.tif">urn:uuid:member-0-1</UUID></TiffData>')
    text = text.replace('FirstT="1" FirstC="0" FirstZ="0" IFD="0" PlaneCount="3"',
                        'FirstT="1" FirstC="0" FirstZ="0" IFD="1" PlaneCount="2"')
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    companion._cores.clear()
    with pytest.raises(micro_reader.UnsupportedFormatError, match="not one block"):
        _native(_member(str(tmp_path)), multifile=False)


# -- multifile=True (the default): a member opens its whole set ---------------------
# (docs/COMPANION.md, "DECIDED: multifile chooses between CO-1 and CO-2")

@pytest.mark.parametrize("own, points_to", [("listed", "this"), ("other", "this")])
def test_a_member_opens_the_whole_set_as_its_companion_would(tmp_path, own, points_to):
    path, data = _write(str(tmp_path), own=own, points_to=points_to, dpi96=True)
    member = _member(str(tmp_path), 4)
    with _native(member) as f, _native(path) as g:
        assert f.backend == "companion" and f.path == path and f.opened == member
        (im,) = f.images
        assert im.shape == g.images[0].shape == (2, 2, 3, Y, X)
        _check(im, data)
        # the companion's metadata wins (it is opened as the companion)
        assert im.metadata.pixel_sizes == g.images[0].metadata.pixel_sizes
        assert [c.name for c in im.metadata.channels] == ["ch0", "ch1"]


def _master_set(folder, compressed_members=False):
    """A set whose full OME-XML is in the first member (no .companion.ome), the
    others BinaryOnly stubs pointing to it; every file one uncompressed strip
    unless *compressed_members*.  -> (master path, data)."""
    path, data = _write(folder, metadata_file="img0_part000.tif")
    xml = open(path, encoding="utf-8").read()
    os.remove(path)
    for g in range(12):
        p = _member(folder, g)
        with tifffile.TiffFile(p) as tif:
            plane, desc = tif.pages[0].asarray(), tif.pages[0].description
        if g == 0:
            tifffile.imwrite(p, plane, description=xml.encode("utf-8"), metadata=None)
        elif not compressed_members:
            tifffile.imwrite(p, plane, description=desc.encode("utf-8"), metadata=None)
    return _member(folder, 0), data


def test_a_member_pointing_to_an_ome_tiff_opens_that_files_set(tmp_path):
    master, data = _master_set(str(tmp_path))
    with _native(_member(str(tmp_path), 1)) as f:
        assert os.path.samefile(f.path, master) and f.backend == "tiff"
        assert f.images[0].shape[:3] == (2, 2, 3)
        _check(f.images[0], data)


def test_a_set_whose_files_are_stored_differently_is_refused_not_misread(tmp_path):
    """Real-data round: pages of a multi-file OME-TIFF are decoded as its first
    page is; members stored otherwise (here tiled zlib after an uncompressed
    master) read as wrong pixels before, and are refused now."""
    master, data = _master_set(str(tmp_path), compressed_members=True)
    with _native(master) as f:
        np.testing.assert_array_equal(f.images[0][0, 0, 0], data[(0, 0, 0, 0)])
        with pytest.raises(micro_reader.UnsupportedFormatError, match="stored differently"):
            f.images[0][0, 0, 1]


@pytest.mark.parametrize("break_it, why", [
    ("remove", "is not there"),
    ("garble", "cannot be read"),
    ("other set", "describes another set"),
    ("size", "another size"),
])
def test_a_metadata_file_that_cannot_be_followed_is_an_error(tmp_path, break_it, why):
    kw = {"own": "other", "points_to": "other"} if break_it == "other set" else \
         {"member_shape": (Y, X + 1)} if break_it == "size" else {}
    path, _data = _write(str(tmp_path), **kw)
    if break_it == "remove":
        os.remove(path)
    elif break_it == "garble":
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("<OME")
    companion._cores.clear()
    with pytest.raises(micro_reader.CorruptFileError, match=f"{why}.*multifile=False"):
        _native(_member(str(tmp_path)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", micro_reader.CompanionWarning)
        with _native(_member(str(tmp_path)), multifile=False) as f:   # the file alone
            assert f.images[0].axes == "yx"


def test_a_missing_member_warns_and_the_rest_reads(tmp_path):
    """Missing MEMBERS are no error (a subset, as for every file set): only a
    metadata file that cannot be followed is."""
    path, data = _write(str(tmp_path), skip={(0, 7)})
    with pytest.warns(micro_reader.MissingImagesWarning):
        f = _native(_member(str(tmp_path), 4))
    with f:
        assert f.path == path
        got = f.images[0][...]
        np.testing.assert_array_equal(got[0, 0, 1], data[(0, 0, 0, 1)])


def test_a_member_without_a_stub_opens_as_it_is(tmp_path):
    path, _data = _write(str(tmp_path), own="listed", points_to=None)
    with _native(_member(str(tmp_path))) as f:
        assert f.backend == "tiff" and f.path == _member(str(tmp_path))


# -- the stage system (plan 4.6) ---------------------------------------------------

def _first_pixel(centre):
    """PositionX / Y (the field's centre, um) -> the first pixel's centre."""
    x, y = centre
    return pytest.approx(x - (X / 2 - 0.5) * 0.5), pytest.approx(y - (Y / 2 - 0.5) * 0.5)


def test_a_sets_positions_are_in_its_one_stage_system(tmp_path, monkeypatch):
    """Every image of a companion set is placed in ``stage``; declaring it
    reads no image's metadata; PositionZ is no part of the position."""
    from micro_reader._spatial import check_invariants
    reads = []
    real = companion._CompanionImage._read_metadata
    monkeypatch.setattr(companion._CompanionImage, "_read_metadata",
                        lambda self: reads.append(self) or real(self))
    path, _data = _write(str(tmp_path), images=2, positions_xy={0: (100.0, 50.0)},
                         positions_z=[10.0, 13.0, 16.0])
    with _native(path) as f:
        assert [s.id for s in f.coordinate_systems] == ["stage"]
        assert f.coordinate_systems[0].axes is None and not f.coordinate_systems[0].estimated
        assert reads == []
        for k, im in enumerate(f.images):
            m = im.metadata
            assert m.coordinate_system == "stage" and set(m.position) == {"x", "y"}
            x, y = _first_pixel((100.0 + 1000 * k, 50.0))
            assert (m.position["x"].value, m.position["y"].value) == (x, y)
            assert m.position["x"].unit == "micrometer"
        check_invariants(f)


def test_a_set_whose_stage_moves_between_timepoints_has_plane_positions(tmp_path):
    """Issue #40, point 6: each timepoint's position, from its first plane, in the stage
    system; None when no timepoint lies elsewhere, and for a member opened on its own
    (one timepoint here), whose position is its own plane's."""
    moves = {0: (100.0, 50.0), 1: (103.0, 50.0), 2: (103.0, 54.0)}
    path, _data = _write(str(tmp_path / "moving"), T=3, positions_xy=moves)
    x0, y0 = 100.0 - (X / 2 - 0.5) * 0.5, 50.0 - (Y / 2 - 0.5) * 0.5
    with _native(path) as f:
        p = f.images[0].plane_positions()
        assert (p.axes, p.coordinates, p.coordinate_system) == ("tcz", "xy", "stage")
        np.testing.assert_allclose(p.values[:, 0, 0], [[x0, y0], [x0 + 3, y0], [x0 + 3, y0 + 4]])
        assert p.at(t=0) == f.images[0].metadata.position
    # planes are files, t slowest (XYZCT, 2 channels x 3 z): file 6 is t 1, c 0, z 0
    with _native(_member(str(tmp_path / "moving"), 6), multifile=False) as f:
        assert f.images[0].metadata.position["x"].value == pytest.approx(x0 + 3)
        assert f.images[0].plane_positions() is None
    path, _data = _write(str(tmp_path / "still"), T=3, positions_xy={t: (100.0, 50.0) for t in range(3)})
    with _native(path) as f:
        assert f.images[0].plane_positions() is None


def test_a_set_without_positions_is_unplaced(tmp_path):
    from micro_reader._spatial import check_invariants
    path, _data = _write(str(tmp_path))
    with _native(path) as f:
        assert [s.id for s in f.coordinate_systems] == ["stage"]
        m = f.images[0].metadata
        assert m.position == {} and m.coordinate_system is None
        check_invariants(f)


def test_a_member_opened_alone_is_placed_by_its_own_first_plane(tmp_path):
    """CO-2: the block a member holds is placed by its first plane, in
    ``stage``; a block whose first plane has no position is unplaced."""
    from micro_reader._spatial import check_invariants
    path, _data = _write(str(tmp_path), T=3, layout="stacks",
                         positions_xy={0: (100.0, 50.0), 1: (130.0, 50.0)})
    for number, centre in ((1, (130.0, 50.0)), (2, None)):
        with _native(_member(str(tmp_path), number), multifile=False) as f:
            assert (f.backend, f.format) == ("tiff", "ome-tiff")
            assert [s.id for s in f.coordinate_systems] == ["stage"]
            m = f.images[0].metadata
            if centre is None:
                assert m.position == {} and m.coordinate_system is None
            else:
                assert m.coordinate_system == "stage"
                assert (m.position["x"].value, m.position["y"].value) == _first_pixel(centre)
            check_invariants(f)
    with _native(_member(str(tmp_path), 1)) as f:      # the whole set
        assert f.backend == "companion"
        assert f.images[0].metadata.coordinate_system == "stage"


# -- plates (plates=True) ----------------------------------------------------------

def _plate(wells, rows=None, columns=None, runs=None):
    """A Plate element: *wells* {(row, column): [(Index, image number), ...]}
    in that order; *runs*: one list of WellSample IDs per PlateAcquisition."""
    size = "".join(f' {k}="{v}"' for k, v in (("Rows", rows), ("Columns", columns)) if v)
    xml = [f'<Plate ID="Plate:0" Name="screen"{size}>']
    for (r, c), samples in wells.items():
        xml.append(f'<Well ID="Well:{r}:{c}" Row="{r}" Column="{c}">')
        xml += [f'<WellSample ID="WellSample:{r}:{c}:{k}" Index="{index}">'
                f'<ImageRef ID="Image:{image}"/></WellSample>'
                for k, (index, image) in enumerate(samples)]
        xml.append("</Well>")
    for a, refs in enumerate(runs or []):
        xml.append(f'<PlateAcquisition ID="PlateAcquisition:{a}" Name="run {a}">'
                   + "".join(f'<WellSampleRef ID="{ref}"/>' for ref in refs)
                   + "</PlateAcquisition>")
    return "".join(xml) + "</Plate>"


def _with_plate(path, plate):
    text = open(path, encoding="utf-8").read()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text.replace('<Image ID="Image:0"', plate + '<Image ID="Image:0"', 1))


def _place(well, field, acquisition=0):
    return {"plate": 0, "acquisition": acquisition, "well": well, "field": field}


def test_a_companion_plate_reads_as_one_with_plates_true(tmp_path):
    path, data = _write(str(tmp_path), T=1, C=2, Z=1, images=4)
    # B2 holds two fields, listed out of Index order (Index counts across the
    # plate: the field is the place in the well); image 3 is in no well
    _with_plate(path, _plate({(0, 2): [(0, 0)], (1, 1): [(5, 2), (2, 1)]}, rows=8, columns=12))
    with _native(path, plates=True) as f:
        (plate,) = f.plates
        assert plate.name == "screen" and (len(plate.row_names), len(plate.column_names)) == (8, 12)
        assert [w.name for w in plate.wells] == ["A3", "B2"]
        b2 = plate.wells[1]
        assert [field.index for field in b2.fields] == [0, 1]
        assert [field.image.name for field in b2.fields] == ["well B2 field 0", "well B2 field 1"]
        _check(b2.fields[1].image, data, im=2)
        assert [im.index for im in f.images] == [_place(0, 0), _place(1, 0), _place(1, 1),
                                                 {"series": 3}]     # in no well: beside
        assert [im.name for im in f.select(well_name="B2", field=1)] == ["well B2 field 1"]
    with _native(path, plates=False) as f:    # plates=False: by series
        assert f.plates == [] and [im.index for im in f.images] == [{"series": n}
                                                                     for n in range(4)]


def test_the_layout_holds_every_listed_well_and_missing_files_warn_once(tmp_path):
    path, _data = _write(str(tmp_path), T=1, C=1, Z=1, images=3, skip=[(1, 0), (2, 0)])
    _with_plate(path, _plate({(0, 0): [(0, 0)], (2, 3): [(1, 1)], (1, 0): [(2, 2)]}))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _native(path, plates=True) as f:
            (plate,) = f.plates
            # no Rows / Columns: the smallest layout holding C4, not only the wells with files
            assert (plate.row_names, plate.column_names) == (("A", "B", "C"), ("1", "2", "3", "4"))
            assert [w.name for w in plate.wells] == ["A1"] and len(f.images) == 1
    told = [str(w.message) for w in caught
            if issubclass(w.category, micro_reader.MissingImagesWarning)]
    assert len(told) == 1, told                         # one for the set, not one per image
    assert "2 image files are missing" in told[0] and "2 fields have no files" in told[0]


def test_plate_acquisitions_number_the_fields_of_each_run(tmp_path):
    path, _data = _write(str(tmp_path), T=1, C=1, Z=1, images=3)
    _with_plate(path, _plate({(0, 0): [(0, 0), (1, 1), (2, 2)]},
                             runs=[["WellSample:0:0:0", "WellSample:0:0:2"], ["WellSample:0:0:1"]]))
    with _native(path, plates=True) as f:
        assert [(a.id, a.name) for a in f.plates[0].acquisitions] == [(0, "run 0"), (1, "run 1")]
        assert [im.index for im in f.images] == [_place(0, 0), _place(0, 1), _place(0, 0, 1)]
        assert [im.name for im in f.select(acquisition=1)] == ["well A1 field 0, acquisition 1"]


def test_acquisitions_without_images_are_left_out_and_numbered_anew(tmp_path):
    """CQ1 lists one PlateAcquisition per planned well; with only some wells'
    files, the plate keeps the acquisitions that hold images, numbered from 0."""
    path, _data = _write(str(tmp_path), T=1, C=1, Z=1, images=3, skip=[(0, 0)])
    _with_plate(path, _plate({(0, 0): [(0, 0)], (0, 1): [(1, 1)], (0, 2): [(2, 2)]},
                             runs=[["WellSample:0:0:0"], ["WellSample:0:1:0"], ["WellSample:0:2:0"]]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", micro_reader.MissingImagesWarning)
        with micro_reader.open(path, plates=True) as f:
            assert [(a.id, a.name) for a in f.plates[0].acquisitions] == [(0, "run 1"), (1, "run 2")]
            assert [im.index["acquisition"] for im in f.images] == [0, 1]


@pytest.mark.parametrize("wells, runs, why", [
    ({(0, 0): [(0, 0)], (0, 1): [(1, 0)]}, None, "in two WellSamples"),
    ({(0, 0): [(0, 7)]}, None, "which the companion does not list"),
    ({(0, 0): [(0, 0), (1, 1)]}, [["WellSample:0:0:0"], []], "in none of the plate's 2"),
])
def test_a_plate_that_contradicts_itself_is_refused(tmp_path, wells, runs, why):
    path, _data = _write(str(tmp_path), T=1, C=1, Z=1, images=2)
    _with_plate(path, _plate(wells, runs=runs))
    with pytest.raises(micro_reader.CorruptFileError, match=why):
        _native(path, plates=True)


# -- RGB -------------------------------------------------------------------------

def _rgb_set(folder, T=2, C=2, Z=3):
    """An RGB companion set: one image of C channels of 3 samples (SizeC 3*C,
    one Channel each, as OME-TIFF writes it), one member per timepoint holding
    its C*Z pages in XYZCT order, each with a stub pointing to the companion.
    -> (companion path, member paths, {(t, c, z): (Y, X, 3) plane})."""
    this, data, members, tiffdata = "urn:uuid:rgb-set", {}, [], []
    for t in range(T):
        name = f"rgb_t{t}.ome.tif"
        with tifffile.TiffWriter(os.path.join(folder, name)) as w:
            for k, (c, z) in enumerate((c, z) for c in range(C) for z in range(Z)):
                a = data[(t, c, z)] = RNG.integers(0, 255, (Y, X, 3)).astype("u1")
                w.write(a, photometric="rgb", metadata=None,
                        description=_stub(f"urn:uuid:rgb-{t}", this, "rgb.companion.ome")
                        if k == 0 else None)
        members.append(os.path.join(folder, name))
        tiffdata.append(f'<TiffData FirstT="{t}" FirstC="0" FirstZ="0" IFD="0" '
                        f'PlaneCount="{C * Z}"><UUID FileName="{name}">urn:uuid:rgb-{t}</UUID>'
                        f'</TiffData>')
    chans = "".join(f'<Channel ID="Channel:0:{c}" Name="ch{c}" SamplesPerPixel="3"/>'
                    for c in range(C))
    xml = (f'<OME xmlns="{NS}" UUID="{this}"><Image ID="Image:0" Name="rgb"><Pixels ID="Pixels:0" '
           f'DimensionOrder="XYZCT" Type="uint8" SizeX="{X}" SizeY="{Y}" SizeZ="{Z}" '
           f'SizeC="{3 * C}" SizeT="{T}" PhysicalSizeX="0.5" PhysicalSizeY="0.5">{chans}'
           f'{"".join(tiffdata)}</Pixels></Image></OME>')
    path = os.path.join(folder, "rgb.companion.ome")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(xml)
    return path, members, data


def test_rgb_members_read_with_a_sample_axis(tmp_path):
    path, members, data = _rgb_set(str(tmp_path))
    with _native(path) as f:
        (im,) = f.images
        assert (im.axes, im.shape, im.dtype) == ("tczyxs", (2, 2, 3, Y, X, 3), np.uint8)
        assert [c.name for c in im.metadata.channels] == ["ch0", "ch1"]
        got = im[...]
        for (t, c, z), plane in data.items():
            np.testing.assert_array_equal(got[t, c, z], plane)
        np.testing.assert_array_equal(im[1, 1, 2, 3:9, 4:7, 1:], data[(1, 1, 2)][3:9, 4:7, 1:])
    with _native(members[1], multifile=False) as f:       # one member: its block
        (im,) = f.images
        assert (im.axes, im.shape) == ("czyxs", (2, 3, Y, X, 3))
        np.testing.assert_array_equal(im[1, 2], data[(1, 1, 2)])
        assert [c.name for c in im.metadata.channels] == ["ch0", "ch1"]


def test_a_member_with_other_samples_than_the_companion_says_is_an_error(tmp_path):
    path, members, _data = _rgb_set(str(tmp_path))
    with tifffile.TiffWriter(members[1]) as w:          # grey pages where RGB is listed
        for k in range(6):
            w.write(np.zeros((Y, X), "u1"), metadata=None,
                    description=_stub("urn:uuid:rgb-1", "urn:uuid:rgb-set", "rgb.companion.ome")
                    if k == 0 else None)
    with _native(path) as f:
        f.images[0][0]                                  # the other member reads
        with pytest.raises(micro_reader.CorruptFileError, match="not one plane of 3 samples"):
            f.images[0][1]


DATA = os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy"))
BRUKER = os.path.join(DATA, "formats", "companion", "zenodo-15224926-bruker")


def test_the_bruker_prairie_view_t_series_reads_as_one_time_series():
    """Zenodo 15224926 (Bruker, CC BY 4.0): a Prairie View T-series, a
    companion declaring UTF-8 with Windows ``µ`` bytes in 30,000 Plane units,
    8 OME-TIFF members of 4089 pages (the last 1377) and Prairie's own .xml /
    .env side files.  It opens as one image t=30000 (c=1, z=1, 112 x 128
    uint16) with one CompanionWarning; a member opens the whole set, alone it
    is its block of 4089 timepoints; the side files are no images."""
    companion_path = os.path.join(BRUKER, "TSeries-02282025-1111-071.companion.ome")
    if not os.path.exists(companion_path):
        pytest.skip(f"sample not found: {companion_path} (set MICROSCOPY_DATA)")
    stem = os.path.join(BRUKER, "TSeries-02282025-1111-071")
    first_member, last_member = f"{stem}_Cycle00001_Ch2_000001.ome.tif", f"{stem}_Cycle00001_Ch2_000008.ome.tif"
    companion._cores.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _native(companion_path) as f:
            assert f.backend == "companion" and len(f.images) == 1
            (im,) = f.images
            assert (im.axes, im.shape, im.dtype) == ("tczyx", (30000, 1, 1, 112, 128), np.uint16)
            meta = im.metadata
            assert meta.pixel_sizes["x"].value == meta.pixel_sizes["y"].value == 2.1484375
            assert meta.pixel_sizes["x"].unit == "micrometer"      # µm read, not "?m"
            assert [c.name for c in meta.channels] == ["Ch2"]
            assert meta.coordinate_system == "stage" and set(meta.position) == {"x", "y"}
            first, last = im[0, 0, 0], im[29999, 0, 0]
            with tifffile.TiffFile(first_member) as tif:
                np.testing.assert_array_equal(first, tif.pages[0].asarray())
            with tifffile.TiffFile(last_member) as tif:
                assert len(tif.pages) == 1377
                np.testing.assert_array_equal(last, tif.pages[1376].asarray())
            assert first.max() > 0 and last.max() > 0
    told = [w for w in caught if issubclass(w.category, micro_reader.CompanionWarning)]
    assert len(told) == 1 and "'cp1252'" in str(told[0].message)
    with _native(first_member) as f:                    # any part opens the whole
        assert f.backend == "companion" and f.images[0].shape == (30000, 1, 1, 112, 128)
    with _native(last_member, multifile=False) as f:
        assert f.backend == "tiff" and f.images[0].shape == (1377, 1, 1, 112, 128)
        assert f.images[0].metadata.pixel_sizes["x"].unit == "micrometer"
    for side in (f"{stem}.xml", f"{stem}.env"):
        with open(side, "rb") as fh:
            assert not companion.sniff(fh.read(4096), side)
        with pytest.raises(micro_reader.UnsupportedFormatError):
            _native(side)


def test_companion_sets_and_ome_tiffs_are_checked_strictly():
    """Plan 4.6 landed: the session check no longer tolerates a position
    without a system for companion sets or OME-TIFFs (members too)."""
    import conftest
    assert "companion" not in conftest.POSITIONS_WITHOUT_A_SYSTEM
    assert "tiff" not in conftest.POSITIONS_WITHOUT_A_SYSTEM
    f = types.SimpleNamespace(backend="tiff", format="ome-tiff")
    assert conftest.strict_placement(f)
    assert conftest.strict_placement(types.SimpleNamespace(backend="companion",
                                                           format="ome-companion"))


PLATES = os.path.join(DATA, "plates", "companion")


def test_the_ome_sample_plate_reads_as_a_plate():
    """OME's sample HCS companion (CC BY 4.0): one plate, wells A2, B1, B3 with
    a field each and C2 with two; no Rows / Columns (the layout is 3 x 3) and
    a WellSample Index counting 1 to 5 across the plate.  A member, a
    BinaryOnly stub, opens the plate too."""
    folder = os.path.join(PLATES, "ome-plate-companion")
    path = os.path.join(folder, "hcs.companion.ome")
    if not os.path.exists(path):
        pytest.skip(f"sample not found: {path} (set MICROSCOPY_DATA)")
    with _native(path, plates=True) as f:
        (plate,) = f.plates
        assert plate.name == "Sample HCS OME-TIFF"
        assert (plate.row_names, plate.column_names) == (("A", "B", "C"), ("1", "2", "3"))
        assert [w.name for w in plate.wells] == ["A2", "B1", "B3", "C2"]
        assert [len(w.fields) for w in plate.wells] == [1, 1, 1, 2]
        second = plate.wells[3].fields[1].image
        assert (second.axes, second.shape) == ("tczyx", (1, 1, 1, 96, 96))
        with tifffile.TiffFile(os.path.join(folder, "well-C2-2.ome.tiff")) as tif:
            np.testing.assert_array_equal(second[0, 0, 0], tif.pages[0].asarray())
    with _native(os.path.join(folder, "well-B1.ome.tiff"), plates=True) as f:
        assert f.backend == "companion" and [w.name for w in f.plates[0].wells][1] == "B1"


def test_idr0092_an_rgb_plate_of_which_one_well_is_here():
    """IDR idr0092 Plate1 (CC BY 4.0), 24 wells of one RGB image each (SizeC
    3 as one Channel of 3 samples; t 5 files of 25 z pages); only well A01's
    five files are downloaded.  The plate keeps its 4 x 6 layout, holds well
    A1, and one warning says the other 23 images' 115 files are missing."""
    folder = os.path.join(PLATES, "idr0092")
    path = os.path.join(folder, "Plate1.companion.ome")
    if not os.path.exists(path):
        pytest.skip(f"sample not found: {path} (set MICROSCOPY_DATA)")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _native(path, plates=True) as f:
            (plate,) = f.plates
            assert (len(plate.row_names), len(plate.column_names)) == (4, 6)
            assert [w.name for w in plate.wells] == ["A1"]
            im = plate.wells[0].fields[0].image
            assert (im.axes, im.shape, im.dtype) == ("tczyxs", (5, 1, 25, 1552, 2080, 3),
                                                     np.uint8)
            assert len(im.metadata.channels) == 1
            with tifffile.TiffFile(os.path.join(folder, "Plate1_A01_48h.tiff")) as tif:
                np.testing.assert_array_equal(im[2, 0, 7], tif.pages[7].asarray())
    told = [str(w.message) for w in caught
            if issubclass(w.category, micro_reader.MissingImagesWarning)]
    assert len(told) == 1 and "115 image files are missing" in told[0]
    assert "23 fields have no files" in told[0]


# -- an OME-TIFF master with a plate (Yokogawa CQ1's MeasurementResult.ome.tif) -----

def _plate_master(folder):
    """A master OME-TIFF holding a title image (its own IFD 0) and the OME-XML
    of a plate whose two fields are in member files, each from IFD 0, with
    BinaryOnly stubs pointing to the master -- as CQ1 writes it.
    -> (master path, member paths, {field: (2, Y, X) planes})."""
    master_uuid, data, members, images = "urn:uuid:cq1-master", {}, [], []
    for f in range(2):
        name = f"W0102F{f + 1:04d}.tif"
        planes = data[f] = RNG.integers(0, 60000, (2, Y, X)).astype("u2")
        stub = (f'<OME xmlns="{NS}" UUID="urn:uuid:member-{f}"><BinaryOnly '
                f'MetadataFile="result.ome.tif" UUID="{master_uuid}"/></OME>')
        with tifffile.TiffWriter(os.path.join(folder, name)) as w:
            for c in range(2):
                w.write(planes[c], metadata=None, description=stub if c == 0 else None)
        members.append(os.path.join(folder, name))
        chans = "".join(f'<Channel ID="Channel:{f + 1}:{c}" Name="ch{c}" SamplesPerPixel="1"/>'
                        for c in range(2))
        images.append(
            f'<Image ID="Image:{f + 1}" Name="W102,F{f + 1}"><Pixels ID="Pixels:{f + 1}" '
            f'DimensionOrder="XYZCT" Type="uint16" SizeX="{X}" SizeY="{Y}" SizeZ="1" SizeC="2" '
            f'SizeT="1" PhysicalSizeX="0.32" PhysicalSizeY="0.32">{chans}'
            f'<TiffData FirstC="0" IFD="0" PlaneCount="2"><UUID FileName="{name}">'
            f"urn:uuid:member-{f}</UUID></TiffData></Pixels></Image>")
    title = (f'<Image ID="Image:0" Name="TitleImage"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" '
             f'Type="uint16" SizeX="{X}" SizeY="{Y}" SizeZ="1" SizeC="1" SizeT="1">'
             f'<Channel ID="Channel:0:0" SamplesPerPixel="1"/><TiffData IFD="0" PlaneCount="1">'
             f'<UUID FileName="result.ome.tif">{master_uuid}</UUID></TiffData></Pixels></Image>')
    plate = ('<Plate ID="Plate:0" Name="Microplate" Rows="16" Columns="24"><Well ID="Well:0" '
             'Row="4" Column="5">' + "".join(
                 f'<WellSample ID="WellSample:{f}" Index="{f + 1}"><ImageRef ID="Image:{f + 1}"/>'
                 f"</WellSample>" for f in range(2)) + "</Well></Plate>")
    xml = f'<OME xmlns="{NS}" UUID="{master_uuid}">{plate}{title}{"".join(images)}</OME>'
    master = os.path.join(folder, "result.ome.tif")
    tifffile.imwrite(master, np.zeros((Y, X), "u2"), description=xml.encode("utf-8"), metadata=None)
    return master, members, data


def test_each_series_of_a_multi_file_ome_tiff_gets_its_own_image_metadata(tmp_path):
    """A field starting at IFD 0 of its member is not the title image starting
    at IFD 0 of the master: the OME Image is found by file and IFD (the fields
    took the title image's metadata: no channel names, no pixel sizes)."""
    master, _members, data = _plate_master(str(tmp_path))
    with micro_reader.open(master, plates=False) as f:
        names = [im.name for im in f.images]
        assert names == ["TitleImage", "W102,F1", "W102,F2"]
        field = f.images[2]
        assert [c.name for c in field.metadata.channels] == ["ch0", "ch1"]
        assert field.metadata.pixel_sizes["x"].value == pytest.approx(0.32)
        assert f.plates == []                                   # no plates=True: as before


def test_an_ome_tiff_plate_opens_as_a_plate_from_the_master_or_a_member(tmp_path):
    master, members, data = _plate_master(str(tmp_path))
    for path in (master, members[1]):
        with micro_reader.open(path, plates=True) as f:
            assert (f.backend, f.format) == ("tiff", "ome-tiff")
            (plate,) = f.plates
            assert (len(plate.row_names), len(plate.column_names)) == (16, 24)
            (well,) = plate.wells
            assert well.name == "E6" and [x.index for x in well.fields] == [0, 1]
            np.testing.assert_array_equal(well.fields[1].image[0, :, 0], data[1])
            assert [im.index for im in f.images][-1] == {"series": 0}   # the title image beside


def _one_file_plate(path, fields=2, uuid_child=False):
    """A one-file OME-TIFF plate as tifffile writes one: each Image's TiffData gives
    IFD and PlaneCount and names no file (*uuid_child*: a UUID without FileName);
    two fields of well B3 on a 96-well plate, one field per IFD."""
    data = [np.full((Y, X), 100 * (f + 1), "u2") + np.arange(X, dtype="u2") for f in range(fields)]
    own = "urn:uuid:one-file-plate"
    tiffdata = (lambda f: f'<TiffData IFD="{f}" PlaneCount="1"><UUID>{own}</UUID></TiffData>'
                if uuid_child else f'<TiffData IFD="{f}" PlaneCount="1"/>')
    images = "".join(
        f'<Image ID="Image:{f}" Name="B3 field {f}"><Pixels ID="Pixels:{f}" '
        f'DimensionOrder="XYZCT" Type="uint16" SizeX="{X}" SizeY="{Y}" SizeZ="1" SizeC="1" '
        f'SizeT="1"><Channel ID="Channel:{f}:0" SamplesPerPixel="1"/>{tiffdata(f)}'
        f'</Pixels></Image>' for f in range(fields))
    samples = "".join(f'<WellSample ID="WellSample:{f}" Index="{f}"><ImageRef ID="Image:{f}"/>'
                      f'</WellSample>' for f in range(fields))
    xml = (f'<OME xmlns="{NS}" UUID="{own}"><Plate ID="Plate:0" Name="one file" Rows="8" '
           f'Columns="12"><Well ID="Well:0" Row="1" Column="2">{samples}</Well></Plate>'
           f'{images}</OME>')
    with tifffile.TiffWriter(path) as tw:
        for f, plane in enumerate(data):
            tw.write(plane, description=xml.encode("utf-8") if f == 0 else None, metadata=None)
    return data


@pytest.mark.parametrize("uuid_child", [False, True], ids=["no-uuid", "uuid-without-name"])
def test_a_one_file_ome_tiff_plate_whose_planes_name_no_file_is_a_plate(tmp_path, uuid_child):
    """Planes that name no file are the file's own (OME-TIFF specification; tifffile
    writes them so): plates=True reads the plate (Workplan MR33). Before, the file read
    as plain series."""
    path = str(tmp_path / "plate.ome.tif")
    data = _one_file_plate(path, uuid_child=uuid_child)
    with micro_reader.open(path, plates=True) as f:
        assert (f.backend, f.format) == ("tiff", "ome-tiff")
        (plate,) = f.plates
        assert plate.name == "one file"
        assert (len(plate.row_names), len(plate.column_names)) == (8, 12)
        (well,) = plate.wells
        assert well.name == "B3" and [x.index for x in well.fields] == [0, 1]
        for field, want in zip(well.fields, data):
            # the TIFF's own images (issue #40): its own axes, "yx" for one plane
            np.testing.assert_array_equal(np.asarray(field.image[...]).reshape(Y, X), want)


def _stitched(path, planes=3, uuid="urn:uuid:stitched", written_as=None, size=(2 * Y, 2 * X),
              position=None):
    """A one-file OME-TIFF plate as Harmony writes a stitched image (issue #40): one
    image of well G5 with a ``<Plate>``, every TiffData naming the file itself
    (*written_as*: the name it was written under) with the root's UUID, and a level of
    half size in each page's SubIFD; *position*: the WellSample's (x, y) in um, its only
    position (no Plane has one). -> (full planes, half planes)."""
    name = written_as or os.path.basename(path)
    at = "" if position is None else (f' PositionX="{position[0]}" PositionXUnit="µm" '
                                      f'PositionY="{position[1]}" PositionYUnit="µm"')
    full = [RNG.integers(0, 4000, size).astype("u2") for _ in range(planes)]
    half = [p[::2, ::2].copy() for p in full]
    tiffdata = "".join(f'<TiffData IFD="{z}" FirstZ="{z}" PlaneCount="1"><UUID FileName="{name}">{uuid}'
                       f'</UUID></TiffData>' for z in range(planes))
    xml = (f'<OME xmlns="{NS}" UUID="{uuid}"><Plate ID="Plate:0" Name="stitched" Rows="8" Columns="12">'
           f'<Well ID="Well:0" Row="6" Column="4"><WellSample ID="WellSample:0:1" Index="1"{at}>'
           f'<ImageRef ID="Image:0"/></WellSample></Well></Plate><Image ID="Image:0"><Pixels ID="Pixels:0" '
           f'DimensionOrder="XYZCT" Type="uint16" SizeX="{size[1]}" SizeY="{size[0]}" SizeZ="{planes}" SizeC="1" '
           f'SizeT="1" PhysicalSizeX="0.5" PhysicalSizeY="0.5"><Channel ID="Channel:0:0" '
           f'SamplesPerPixel="1"/>{tiffdata}</Pixels></Image></OME>')
    with tifffile.TiffWriter(path, bigtiff=True) as tw:
        for z in range(planes):
            tw.write(full[z], subifds=1, description=xml.encode("utf-8") if z == 0 else None, metadata=None,
                     photometric="minisblack")
            tw.write(half[z], subfiletype=1, metadata=None, photometric="minisblack")
    return full, half


def _stitched_well(f):
    (plate,) = f.plates
    (well,) = plate.wells
    assert (plate.name, well.name) == ("stitched", "G5")
    (field,) = well.fields
    return field.image


def test_a_one_file_ome_tiff_plate_keeps_the_levels_it_stores(tmp_path):
    """Issue #40: Harmony's stitched OME-TIFF holds a plate and its lower resolutions in
    SubIFDs. Read as a companion, the plate had one level; it now has the TIFF's own
    images, every level, with the same pixels and metadata as plates=False."""
    path = str(tmp_path / "G5_F1.ome.tiff")
    full, half = _stitched(path)
    with micro_reader.open(path, plates=True) as f, micro_reader.open(path, plates=False) as g:
        image, alone = _stitched_well(f), g.images[0]
        assert (f.backend, f.format) == ("tiff", "ome-tiff")
        assert [lv.shape for lv in image.resolutions] == [lv.shape for lv in alone.resolutions]
        assert len(image.resolutions) == 2
        assert image.index == {"plate": 0, "acquisition": 0, "well": 0, "field": 0, "resolution": 0}
        assert image.resolutions[1].index["resolution"] == 1
        assert image.metadata.pixel_sizes == alone.metadata.pixel_sizes
        np.testing.assert_array_equal(np.asarray(image[...]).reshape(-1, 2 * Y, 2 * X), np.stack(full))
        np.testing.assert_array_equal(np.asarray(image.resolutions[1][...]).reshape(-1, Y, X), np.stack(half))


@pytest.mark.parametrize("plates", [True, False])
def test_a_stitched_image_keeps_its_well_sample_position_as_recorded(tmp_path, plates):
    """Issue #40, point 9: a stitched Harmony image's only position is its WellSample's
    (1281.693 um for the second field of a well): kept as ``stage_position``, as
    recorded, not a position (which point of the image, and y's direction, are not
    stated); with or without plates. A WellSample without one gives none."""
    path = str(tmp_path / "G5_F2.ome.tiff")
    _stitched(path, position=(1281.693, 0))
    with micro_reader.open(path, plates=plates) as f:
        image = _stitched_well(f) if plates else f.images[0]
        for level in image.resolutions:
            md = level.metadata
            assert md.position == {} and md.coordinate_system is None
            assert md.stage_position == {"x": micro_reader.Quantity(1281.693, "micrometer"),
                                         "y": micro_reader.Quantity(0.0, "micrometer")}
    bare = str(tmp_path / "G5_F1.ome.tiff")
    _stitched(bare)
    with micro_reader.open(bare, plates=plates) as f:
        assert (_stitched_well(f) if plates else f.images[0]).metadata.stage_position == {}


def test_a_viventis_position_keeps_its_stage_position_as_recorded(tmp_path):
    """Issue #40, point 9: Viventis records each position's stage coordinates only in
    the acquisition's Settings/STAGE_PositionSettings.json, by the name before
    ``_Settings`` of the companion's Image Name (``Position 2_Settings 2``, as on a
    ViventisTraining acquisition: Position 2 at -10802.158, -400.101, -1017.977 um).
    Kept as ``stage_position``, as recorded (centre or corner is not stated). The name
    comes from the OME-XML, never the folder: a renamed folder keeps its position, and a
    folder named like a position whose image is not gets none. A name the file does not
    list, or no file, gives none."""
    acquisition = tmp_path / "20250506_111154_Training"
    (acquisition / "Settings").mkdir(parents=True)
    (acquisition / "Settings" / "STAGE_PositionSettings.json").write_text(
        '[{"PositionX": -6151.224, "PositionY": -249.994, "PositionZ": -818.075, "SkipPosition": false, '
        '"Name": "Position 1"}, {"PositionX": -10802.158, "PositionY": -400.101, "PositionZ": -1017.977, '
        '"SkipPosition": false, "Name": "Position 2"}]', encoding="utf-8")
    um = "micrometer"
    two = {"x": (-10802.158, um), "y": (-400.101, um), "z": (-1017.977, um)}
    for folder, name, want in (("Position 2_Settings 2", "Position 2_Settings 2", two),
                               ("renamed by hand", "Position 2_Settings 2", two),
                               ("Position 1_Settings 1", "Position 7_Settings 1", {}),
                               ("Position 2_Settings 2b", None, {})):     # Name "series 0"
        path, _ = _write(str(acquisition / folder), image_name=name)
        with _native(path) as f:
            md = f.images[0].metadata
            assert md.position == {} and md.coordinate_system is None
            assert {a: (q.value, q.unit) for a, q in md.stage_position.items()} == want, folder
    path, _ = _write(str(tmp_path / "elsewhere" / "Position 1_Settings 1"),
                     image_name="Position 1_Settings 1")
    with _native(path) as f:
        assert f.images[0].metadata.stage_position == {}


def test_a_renamed_one_file_plate_opens_by_its_own_uuid(tmp_path):
    """Issue #40: a stitched OME-TIFF renamed after writing names itself under its old
    name, with its own UUID: that UUID says the planes are its own (as Bio-Formats
    matches files). It opened with 'none of its images has any of its files'."""
    path = str(tmp_path / "renamed.ome.tiff")
    full, _half = _stitched(path, written_as="written.ome.tiff")
    with micro_reader.open(path, plates=True) as f:
        image = _stitched_well(f)
        assert len(image.resolutions) == 2
        np.testing.assert_array_equal(np.asarray(image[...]).reshape(-1, 2 * Y, 2 * X), np.stack(full))
    with micro_reader.open(path, multifile=False) as f:
        np.testing.assert_array_equal(np.asarray(f.images[0][...]).reshape(-1, 2 * Y, 2 * X), np.stack(full))


def test_a_file_its_xml_names_is_read_when_it_is_there(tmp_path):
    """The own-UUID rule applies only to a name that is not there: CQ1 writes its
    projections with the main data's OME-XML, UUID and all, naming the main data's
    file. When the file named is there, its planes are read, as before issue #40."""
    main = str(tmp_path / "written.ome.tiff")
    named, _half = _stitched(main)
    copy = str(tmp_path / "projection.ome.tiff")
    _stitched(copy, written_as="written.ome.tiff")                      # other pixels
    with micro_reader.open(copy, plates=True) as f:
        image = _stitched_well(f)
        np.testing.assert_array_equal(np.asarray(image[...]).reshape(-1, 2 * Y, 2 * X), np.stack(named))


_READS = r'''
import sys, psutil, micro_reader
p = psutil.Process()
counted = (lambda: p.io_counters().read_bytes) if sys.platform == "win32" else (lambda: p.io_counters().read_chars)
with micro_reader.open(sys.argv[1], plates=False) as f:         # what the first open loads
    f.images[0].metadata
before = counted()
with micro_reader.open(sys.argv[1], plates=True) as f:
    assert f.plates and len(f.images[0].resolutions) == 2
print(counted() - before)
'''


@pytest.mark.skipif(sys.platform == "darwin", reason="psutil has no I/O counters on macOS")
def test_opening_a_one_file_ome_tiff_plate_reads_only_its_headers(tmp_path):
    """Issue #40: opening the plate of a one-file OME-TIFF read the whole file (8.2 GB
    for a Harmony stitched image; the companion parser read it all to look at its first 4
    bytes). Measured in a fresh process: well under the file's size. Few, large planes:
    reading the headers costs a buffer per IFD, and Python 3.14's default buffer is 128 KiB
    (8 KiB before), so a file of many small planes reads a large share of itself in headers
    alone (48 planes of 512 x 512: 19 of 31 MB on the Python route)."""
    pytest.importorskip("psutil")
    path = str(tmp_path / "G5_F1.ome.tiff")
    _stitched(path, planes=8, size=(2048, 2048))                        # 80 MB, 16 IFDs
    size = os.path.getsize(path)
    out = subprocess.run([sys.executable, "-c", _READS, path], capture_output=True, text=True, check=True)
    assert int(out.stdout.split()[-1]) < size // 10, (out.stdout, size)


def test_a_one_file_ome_tiff_plate_without_plates_reads_as_series(tmp_path):
    path = str(tmp_path / "plate.ome.tif")
    data = _one_file_plate(path)
    with micro_reader.open(path, plates=False) as f:
        assert f.plates == [] and len(f.images) == 2
        np.testing.assert_array_equal(np.asarray(f.images[1][...]).reshape(Y, X), data[1])


def test_a_companion_file_whose_planes_name_no_file_is_still_refused(tmp_path):
    """A companion file holds no pixels: a TiffData there must name its file."""
    path = str(tmp_path / "set.companion.ome")
    xml = (f'<OME xmlns="{NS}"><Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" '
           f'Type="uint16" SizeX="{X}" SizeY="{Y}" SizeZ="1" SizeC="1" SizeT="1">'
           f'<Channel ID="Channel:0:0" SamplesPerPixel="1"/><TiffData IFD="0" PlaneCount="1"/>'
           f'</Pixels></Image></OME>')
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(xml)
    with pytest.raises(micro_reader.MicroReaderError, match="names no file"):
        micro_reader.open(path)


def test_cq1_measurement_result_is_a_plate():
    """Zenodo 5727645 (Yokogawa CQ1, CC BY 4.0): MeasurementResult.ome.tif holds
    a title image and the OME-XML of a 16 x 24 plate; well W102 (E6), fields 1
    and 2 (2 channels x 9 z, one TIFF per plane) are here, the other 78 images'
    files are not.  The data TIFFs point to the master."""
    folder = os.path.join(DATA, "plates", "cq1", "zenodo-5727645", "20211124T154319_test20x")
    if not os.path.exists(folder):
        pytest.skip(f"sample not found: {folder} (set MICROSCOPY_DATA)")
    for path in (os.path.join(folder, "MeasurementResult.ome.tif"),
                 os.path.join(folder, "MeasurementResult.ome.xml"),
                 os.path.join(folder, "Image", "W0102F0001T0001Z001C1.tif")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", micro_reader.MissingImagesWarning)
            with micro_reader.open(path, plates=True) as f:
                (plate,) = f.plates
                assert (plate.name, len(plate.row_names), len(plate.column_names)) == ("Microplate", 16, 24)
                (well,) = plate.wells
                assert well.name == "E6" and len(well.fields) == 2
                im = well.fields[1].image
                assert im.shape == (1, 2, 9, 2160, 2560)
                assert [c.name for c in im.metadata.channels] == ["Channel 1", "Channel 2"]
                with tifffile.TiffFile(os.path.join(folder, "Image",
                                                    "W0102F0002T0001Z005C2.tif")) as tif:
                    np.testing.assert_array_equal(im[0, 1, 4], tif.pages[0].asarray())
