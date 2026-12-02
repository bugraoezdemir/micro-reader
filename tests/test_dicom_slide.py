"""DICOM whole-slide images through micro_reader.open (Workplan WP18, DCM4).

The model is built in Rust (micro-reader-formats, dicom::slide) and reads run on
the engine; these tests build small uncompressed slides and check what the Python
API gives: the images of a series, levels, channels, pixels tile by tile, tiles not
stored, what one instance opens, metadata and coordinates, the identifying rule.
The comparison with pydicom on the real DCM1 samples is tools/dicom_pixels.py
(local only: some samples must not be redistributed).
"""
import os
import struct

import numpy as np
import pytest

core = pytest.importorskip("micro_reader_core")
if not hasattr(core, "dicom_open"):
    pytest.skip("this micro_reader_core has no DICOM slide model", allow_module_level=True)

import micro_reader                                      # noqa: E402
from micro_reader import UnsupportedFormatError          # noqa: E402

WSI = b"1.2.840.10008.5.1.4.1.1.77.1.6"
EXPLICIT = b"1.2.840.10008.1.2.1"
LONG = {b"OB", b"OD", b"OF", b"OL", b"OV", b"OW", b"SQ", b"SV", b"UC", b"UN", b"UR", b"UT", b"UV"}
UNDEFINED = 0xFFFFFFFF


def tag(t):
    return struct.pack("<HH", t >> 16, t & 0xFFFF)


def el(t, vr, value):
    if isinstance(value, str):
        value = value.encode()
    if len(value) % 2:
        value += b"\0" if vr in (b"UI", b"OB") else b" "
    if vr in LONG:
        return t, tag(t) + vr + b"\0\0" + struct.pack("<I", len(value)) + value
    return t, tag(t) + vr + struct.pack("<H", len(value)) + value


def seq(t, items):
    out = tag(t) + b"SQ\0\0" + struct.pack("<I", UNDEFINED)
    for item in items:
        body = b"".join(b for _, b in sorted(item))
        out += tag(0xFFFEE000) + struct.pack("<I", UNDEFINED) + body + tag(0xFFFEE00D) + b"\0\0\0\0"
    return t, out + tag(0xFFFEE0DD) + b"\0\0\0\0"


def us(t, v):
    return el(t, b"US", struct.pack("<H", v))


def ul(t, v):
    return el(t, b"UL", struct.pack("<I", v))


def write(path, elements):
    meta = [el(0x00020001, b"OB", b"\0\1"), el(0x00020002, b"UI", WSI), el(0x00020010, b"UI", EXPLICIT)]
    meta_bytes = b"".join(b for _, b in meta)
    group = el(0x00020000, b"UL", struct.pack("<I", len(meta_bytes)))[1]
    body = b"".join(b for _, b in sorted(elements))
    path.write_bytes(b"\0" * 128 + b"DICM" + group + meta_bytes + body)
    return str(path)


def slide_pixels(paths, rows, cols, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(1, 255, size=(paths, 1, rows, cols), dtype=np.uint8)


def instance(path, *, sop, series=b"1.2.3.4", number, image_type="ORIGINAL\\PRIMARY\\VOLUME\\NONE",
             pixels, tile, spacing, sparse_missing=None, label_text=None):
    """One uncompressed MONOCHROME2 instance holding *pixels* (paths, 1, rows, cols)."""
    paths, _, rows, cols = pixels.shape
    tr, tc = tile
    down, across = -(-rows // tr), -(-cols // tc)
    frames, positions = [], []
    for p in range(paths):
        for r in range(down):
            for c in range(across):
                if sparse_missing is not None and (p, r, c) == sparse_missing:
                    continue
                frame = np.zeros((tr, tc), np.uint8)          # edge tiles are padded
                block = pixels[p, 0, r * tr:(r + 1) * tr, c * tc:(c + 1) * tc]
                frame[:block.shape[0], :block.shape[1]] = block
                frames.append(frame.tobytes())
                positions.append((p, r, c))
    els = [
        el(0x00080008, b"CS", image_type), el(0x00080016, b"UI", WSI), el(0x00080018, b"UI", sop),
        el(0x00080060, b"CS", "SM"), el(0x0020000D, b"UI", b"1.2.3"), el(0x0020000E, b"UI", series),
        el(0x00200011, b"IS", "1"), el(0x00200013, b"IS", str(number)), el(0x00200052, b"UI", b"1.2.3.9"),
        el(0x00209311, b"CS", "TILED_SPARSE" if sparse_missing else "TILED_FULL"),
        us(0x00280002, 1), el(0x00280004, b"CS", "MONOCHROME2"), el(0x00280008, b"IS", str(len(frames))),
        us(0x00280010, tr), us(0x00280011, tc), us(0x00280100, 8), us(0x00280101, 8), us(0x00280102, 7),
        us(0x00280103, 0), ul(0x00480006, cols), ul(0x00480007, rows),
        seq(0x00480008, [[el(0x0040072A, b"DS", "20.5"), el(0x0040073A, b"DS", "40.25")]]),
        el(0x00480102, b"DS", "0\\-1\\0\\-1\\0\\0"),
        el(0x00480302, b"UL", struct.pack("<I", paths)),
        seq(0x00480105, [[el(0x00480106, b"SH", str(p)), el(0x00480107, b"ST", f"dye {p}"),
                          el(0x00220055, b"FL", struct.pack("<f", 488.0 + 100 * p))] for p in range(paths)]),
        seq(0x52009229, [[seq(0x00289110, [[el(0x00280030, b"DS", f"{spacing}\\{spacing}")]])]]),
        el(0x00400512, b"LO", label_text or "S19-12345"),         # ContainerIdentifier: identifying
        el(0x7FE00010, b"OB", b"".join(frames)),
    ]
    if sparse_missing is not None:
        els.append(seq(0x52009230, [[seq(0x0048021A, [[el(0x0048021E, b"SL", struct.pack("<i", c * tc + 1)),
                                                       el(0x0048021F, b"SL", struct.pack("<i", r * tr + 1))]]),
                                     seq(0x00480207, [[el(0x00480106, b"SH", str(p))]])]
                                    for p, r, c in positions]))
    return write(path, els)


@pytest.fixture
def slide(tmp_path):
    folder = tmp_path / "case-7"
    folder.mkdir()
    base = slide_pixels(2, 20, 30, 1)
    low = slide_pixels(2, 10, 15, 2)
    label = slide_pixels(1, 6, 8, 3)
    files = [
        instance(folder / "a_base.dcm", sop=b"1.2.3.4.1", number=1, pixels=base, tile=(8, 8), spacing=0.00025),
        instance(folder / "b_low.dcm", sop=b"1.2.3.4.2", number=2, pixels=low, tile=(8, 8), spacing=0.0005),
        instance(folder / "c_label.dcm", sop=b"1.2.3.4.3", number=3, pixels=label, tile=(6, 8), spacing=0.1,
                 image_type="ORIGINAL\\PRIMARY\\LABEL\\NONE"),
    ]
    (folder / "README.txt").write_text("not DICOM")
    return folder, files, base, low, label


def test_folder_opens_its_series(slide):
    folder, files, base, low, label = slide
    with micro_reader.open(str(folder), axes="native", samples="keep") as f:
        assert f.backend == "dicom" and f.format == "dicom-wsi"
        assert [im.name for im in f.images] == ["case-7", "label"]
        main = f.images[0]
        assert main.axes == "czyx" and main.shape == (2, 1, 20, 30)
        assert [lv.shape for lv in main.resolutions] == [(2, 1, 20, 30), (2, 1, 10, 15)]
        assert np.array_equal(main[...], base)
        assert np.array_equal(main.resolutions[1][...], low)
        assert np.array_equal(main[1, 0, 5:17, 3:29], base[1, 0, 5:17, 3:29])     # across tiles
        assert np.array_equal(f.images[1][...], label)
        assert f.images[1]._role == "label" and main._role is None


def test_one_instance_opens_the_series(slide):
    folder, files, base, *_ = slide
    with micro_reader.open(files[1], axes="native") as f:
        assert len(f.images) == 2 and f.images[0].shape == (2, 1, 20, 30)
        assert os.path.normcase(f.path) == os.path.normcase(str(folder))
        assert f.images[0].name == "case-7"


def test_metadata_and_coordinates(slide):
    folder, *_ = slide
    with micro_reader.open(str(folder), axes="native") as f:
        md = f.images[0].metadata
        assert md.pixel_sizes["x"].value == pytest.approx(0.00025) and md.pixel_sizes["x"].unit == "millimeter"
        assert [c.name for c in md.channels] == ["dye 0", "dye 1"]
        assert md.channels[1].excitation_wavelength.value == pytest.approx(588.0)
        assert md.stage_position["x"].value == pytest.approx(20.5)
        # turned on the slide: no position, an affine edge into the slide system
        assert md.position == {} and md.coordinate_system is None
        assert [s.id for s in f.coordinate_systems] == ["slide"]
        (edge,) = [e for e in f.coordinate_transformations if e.output == "slide" and e.input[0][1] == 0]
        assert edge.type == "affine"
        rows = edge.params["affine"]
        xi, yi = f.images[0].axes.index("x"), f.images[0].axes.index("y")
        assert rows[xi][yi] == -1.0 and rows[yi][xi] == -1.0 and rows[xi][-1] == pytest.approx(20.5)


def test_identifying_attributes_stay_out(slide):
    folder, *_ = slide
    with micro_reader.open(str(folder)) as f:
        extra = f.images[0].source._extra if hasattr(f.images[0], "source") else f.images[0]._extra
        assert "S19-12345" not in repr(extra)
        assert extra["series_uid"] == "1.2.3.4"                # UIDs stay (Retain UIDs Option)
        assert extra["sop_instance_uids"] == ["1.2.3.4.1", "1.2.3.4.2"]


def test_a_tile_not_stored_reads_as_zero(tmp_path):
    folder = tmp_path / "sparse"
    folder.mkdir()
    base = slide_pixels(1, 16, 16, 4)
    instance(folder / "s.dcm", sop=b"1.2.3.4.9", number=1, pixels=base, tile=(8, 8), spacing=0.001,
             sparse_missing=(0, 1, 0))
    with micro_reader.open(str(folder), axes="native") as f:
        got = f.images[0][...]
    expected = base.copy()
    expected[0, 0, 8:16, 0:8] = 0
    assert np.array_equal(got, expected)


def test_group_files_lists_one_series(slide):
    folder, files, *_ = slide
    g = micro_reader.group_files(str(folder))
    (group,) = [x for x in g.groups if x.format == "dicom"]
    assert os.path.normcase(group.main) == os.path.normcase(files[0])
    assert sorted(map(os.path.normcase, group.parts)) == sorted(map(os.path.normcase, files[1:]))


def test_other_dicom_is_refused_by_name(tmp_path):
    p = tmp_path / "ct.dcm"
    meta = [el(0x00020001, b"OB", b"\0\1"), el(0x00020002, b"UI", b"1.2.840.10008.5.1.4.1.1.2"),
            el(0x00020010, b"UI", EXPLICIT)]
    mb = b"".join(b for _, b in meta)
    p.write_bytes(b"\0" * 128 + b"DICM" + el(0x00020000, b"UL", struct.pack("<I", len(mb)))[1] + mb
                  + el(0x00080016, b"UI", b"1.2.840.10008.5.1.4.1.1.2")[1])
    with pytest.raises(UnsupportedFormatError, match="DCM7"):
        micro_reader.open(str(p))
