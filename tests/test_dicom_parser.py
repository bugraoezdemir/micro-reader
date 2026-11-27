"""The DICOM parser of micro-reader-core (Workplan WP18, DCM3): `DicomFile`.

The parser is the `dicom` module of the Rust crate micro-reader-formats (`formats/`),
whose structure rules have unit tests of their own (`cargo test`). These tests
check what Python sees:
- values as plain Python;
- identifying attributes refused (decision DCM-8);
- frames as byte ranges for read plans;
- typed errors that name the place.

The comparison with pydicom on real files runs when pydicom is installed and
MICRO_READER_DICOM_SAMPLES names a folder of DICOM files (`tools/dicom_parity.py`,
the DCM1 samples). It is local only: those samples include files that must not be
redistributed.
"""
import os
import pathlib
import struct
import sys

import pytest

core = pytest.importorskip("micro_reader_core")
if not hasattr(core, "DicomFile"):
    pytest.skip("this micro_reader_core has no DICOM parser", allow_module_level=True)

ROOT = pathlib.Path(__file__).resolve().parents[1]
UNDEFINED = 0xFFFFFFFF
LONG = {b"OB", b"OD", b"OF", b"OL", b"OV", b"OW", b"SQ", b"SV", b"UC", b"UN", b"UR", b"UT", b"UV"}


def tag(t):
    return struct.pack("<HH", t >> 16, t & 0xFFFF)


def el(t, vr, value):
    if len(value) % 2:
        value += b"\0" if vr == b"UI" else b" "
    if vr in LONG:
        return tag(t) + vr + b"\0\0" + struct.pack("<I", len(value)) + value
    return tag(t) + vr + struct.pack("<H", len(value)) + value


def seq(t, items):
    out = tag(t) + b"SQ\0\0" + struct.pack("<I", UNDEFINED)
    for it in items:
        out += tag(0xFFFEE000) + struct.pack("<I", UNDEFINED) + it + tag(0xFFFEE00D) + b"\0\0\0\0"
    return out + tag(0xFFFEE0DD) + b"\0\0\0\0"


def encapsulated(fragments):
    out = tag(0x7FE00010) + b"OB\0\0" + struct.pack("<I", UNDEFINED)
    out += tag(0xFFFEE000) + struct.pack("<I", 0)                # empty basic offset table
    for f in fragments:
        out += tag(0xFFFEE000) + struct.pack("<I", len(f)) + f
    return out + tag(0xFFFEE0DD) + b"\0\0\0\0"


def dicom_file(path, body, ts=b"1.2.840.10008.1.2.4.50"):
    meta = el(0x00020001, b"OB", b"\0\1") + el(0x00020010, b"UI", ts)
    data = b"\0" * 128 + b"DICM" + el(0x00020000, b"UL", struct.pack("<I", len(meta))) + meta + body
    path.write_bytes(data)
    return str(path)


@pytest.fixture
def slide(tmp_path):
    body = (el(0x00080016, b"UI", b"1.2.840.10008.5.1.4.1.1.77.1.6")
            + el(0x00080060, b"CS", b"SM")
            + el(0x00100010, b"PN", b"Doe^Jane")                      # identifying
            + el(0x00200013, b"IS", b"3")
            + el(0x00280008, b"IS", b"2")
            + el(0x00280010, b"US", struct.pack("<H", 256))
            + el(0x00280030, b"DS", b"0.00025\\0.00025")
            + el(0x00400512, b"LO", b"S19-12345")                     # slide label: identifying
            + seq(0x00480105, [el(0x00480106, b"SH", b"1") + el(0x00480107, b"ST", b"DAPI"),
                               el(0x00480106, b"SH", b"2")])
            + encapsulated([b"\xff\xd8frame0", b"\xff\xd8f1"]))
    return dicom_file(tmp_path / "slide.dcm", body)


def test_values_as_plain_python(slide):
    f = core.DicomFile(slide)
    assert f.transfer_syntax == "1.2.840.10008.1.2.4.50"
    assert f.transfer_syntax_name.startswith("JPEG Baseline (Process 1)")
    assert f.explicit_vr and f.little_endian and f.encapsulated and f.preamble
    assert f.get("Modality") == "SM"
    assert f.get("Rows") == 256
    assert f.get("InstanceNumber") == 3
    assert f.get("PixelSpacing") == [0.00025, 0.00025]
    assert f.get(0x00280010) == f.get((0x0028, 0x0010)) == 256
    assert f.get("Columns", "absent") == "absent"
    assert f.vr("PixelSpacing") == "DS"
    assert "Rows" in f and "Columns" not in f
    assert f.get("OpticalPathSequence") == [
        {"OpticalPathIdentifier": "1", "OpticalPathDescription": "DAPI"},
        {"OpticalPathIdentifier": "2"}]
    assert f.warnings == []


def test_identifying_attributes_never_reach_metadata(slide):
    f = core.DicomFile(slide)
    for key in ("PatientName", "ContainerIdentifier"):
        assert core.dicom_is_identifying(core.dicom_tag(key))
        with pytest.raises(ValueError, match="identifying attribute"):
            f.get(key)
    elements = f.elements()
    assert "PatientName" not in elements and "ContainerIdentifier" not in elements
    assert elements["Modality"] == "SM" and "PixelData" not in elements
    # the reader's own use (grouping files, tests) may read them
    assert f.get("PatientName", identifying=True) == "Doe^Jane"
    # UIDs stay: the profile's Retain UIDs Option (DCM-8)
    assert not core.dicom_is_identifying(core.dicom_tag("SeriesInstanceUID"))
    assert "2026" in core.DICOM_DEID_EDITION or "PS3.15" in core.DICOM_DEID_EDITION


def test_frames_for_read_plans(slide):
    f = core.DicomFile(slide)
    assert f.number_of_frames == 2
    assert f.frame_method == "one fragment per frame"
    offsets, lengths = f.frame_offsets()
    data = pathlib.Path(slide).read_bytes()
    assert [data[o:o + n] for o, n in zip(offsets, lengths)] == [b"\xff\xd8frame0", b"\xff\xd8f1"]
    assert f.frame_bytes(1) == b"\xff\xd8f1"
    assert f.frames() == [[(offsets[0], lengths[0])], [(offsets[1], lengths[1])]]


def test_errors_name_the_place(tmp_path):
    body = seq(0x00480105, [el(0x00480106, b"SH", b"0"), el(0x00480106, b"SH", b"1")])
    path = dicom_file(tmp_path / "cut.dcm", body[:-20], ts=b"1.2.840.10008.1.2.1")
    with pytest.raises(core.DicomParseError) as e:
        core.DicomFile(path)
    assert e.value.kind == "truncated"
    assert e.value.path == ["OpticalPathSequence", "[1]"]
    assert isinstance(e.value.offset, int)
    assert "OpticalPathSequence > [1]" in str(e.value)
    (tmp_path / "x.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 200)
    with pytest.raises(core.DicomParseError, match="not a DICOM file"):
        core.DicomFile(str(tmp_path / "x.png"))


def test_dictionary():
    assert core.dicom_keyword(0x00280030) == "PixelSpacing"
    assert core.dicom_tag("TotalPixelMatrixColumns") == 0x00480006
    assert core.dicom_uid_name("1.2.840.10008.5.1.4.1.1.77.1.6") == "VL Whole Slide Microscopy Image Storage"
    assert "PS3.6" in core.DICOM_DICT_EDITION


SAMPLES = os.environ.get("MICRO_READER_DICOM_SAMPLES", "")


@pytest.mark.skipif(not SAMPLES or not os.path.isdir(SAMPLES), reason="MICRO_READER_DICOM_SAMPLES not set")
def test_same_as_pydicom_on_real_files():
    pytest.importorskip("pydicom")
    sys.path.insert(0, str(ROOT / "tools"))
    import dicom_parity
    bad = []
    for d, _, names in os.walk(SAMPLES):
        for n in names:
            if n.lower().endswith(dicom_parity.SKIP_SUFFIX):
                continue
            row = dicom_parity.check(os.path.join(d, n), 3)
            if row["status"] not in ("same", "both fail", "both reject", "pydicom fails", "refused (expected)"):
                bad.append((os.path.relpath(os.path.join(d, n), SAMPLES), row["status"],
                            row["diffs"] or row["ours_error"]))
    assert not bad, bad[:10]
