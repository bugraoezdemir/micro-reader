"""Andor SIF (backends/sif.py on the Rust module sif): files written here (frames, binned and
stacked subimages, both flag forms, data after the frames) read back exactly; the refusals;
the sif_parser test files against their references (sif_parser's stored arrays, Andor's own
.asc / .csv exports), when present."""
from __future__ import annotations

import glob
import os

import numpy as np
import pytest

import micro_reader                                                # noqa: E402
from micro_reader import CorruptFileError                          # noqa: E402
from micro_reader.backends import sif as sif_backend               # noqa: E402

pytestmark = pytest.mark.skipif(not sif_backend._CORE, reason="micro-reader-core without SifModel")

MAGIC = b"Andor Technology Multi-Channel File\n"


def write_sif(path, frames, subs=((1, 8, 16, 1, 1, 1),), flag=b"0\n", version=65567, axes=("Wavelength", "Counts", "Pixel number")):
    """A SIF file of `frames` (t, y, x float32); `subs` are (x0, y1, x1, y0, ybin, xbin) areas."""
    frames = np.asarray(frames, np.float32)
    t, h, w = frames.shape
    b = bytearray(MAGIC + b"65538 1\n")
    b += f"{version} 0 0 1 1540956289 -60 ".encode() + b"\x00 \x00 \x00 \x02 \x00 "
    b += b"0 0.1 0.117 0.117 500 " + b"\x00 " + b"58.6 3.3e-08 0 1 20 0 0 0\nDU888_BV\n1024 255\n7\nraw.sif\n"
    b += b"65538 0\n13\n13\n"
    for s in axes:
        b += f"{len(s)}\n{s}".encode()
    b += f"65541 1 {h} {w} 1 {t} {len(subs)} {t * h * w} {h * w}\n".encode()
    for s in subs:
        b += ("65538 " + " ".join(str(v) for v in s) + " 0\n").encode()
    for k in range(t):
        b += f"         {k * 1000}\n".encode()
    b += flag + frames.astype("<f4").tobytes() + b"a background that is not read"
    with open(path, "wb") as fh:
        fh.write(bytes(b))


def test_frames_read_back_exactly(tmp_path):
    rng = np.random.default_rng(2)
    data = rng.normal(500, 40, (3, 8, 16)).astype(np.float32)
    p = str(tmp_path / "kinetic.sif")
    write_sif(p, data, flag=b"1\n 11\n 12\n 13\n")
    with micro_reader.open(p) as f:
        assert (f.backend, f.format) == ("sif", "andor-sif")
        im = f.images[0]
        assert (im.axes, im.shape, im.dtype) == ("tczyx", (3, 1, 1, 8, 16), np.float32)
        np.testing.assert_array_equal(im.read()[:, 0, 0], data)
        np.testing.assert_array_equal(im[1:3, 0, 0, 2:5, 3:9], data[1:3, 2:5, 3:9])
        assert im.metadata.pixel_sizes == {}
        x = im._extra
        assert (x["frame_axis"], x["data_type"], x["accumulated_cycles"], x["exposure_time"]) == ("Wavelength", "Counts", 500, 0.1)
        assert x["timestamps"] == [0, 1000, 2000]


def test_binning_and_stacked_tracks(tmp_path):
    data = np.arange(2 * 5 * 6, dtype=np.float32).reshape(2, 5, 6)
    p = str(tmp_path / "tracks.sif")
    # two tracks of width 6: rows 1..4 unbinned (4 rows) and 7..8 binned by 2 (1 row)
    write_sif(p, data, subs=((1, 4, 6, 1, 1, 1), (1, 8, 6, 7, 2, 1)), flag=b"", version=65559)
    with micro_reader.open(p) as f:
        im = f.images[0]
        assert im.shape == (2, 1, 1, 5, 6)
        np.testing.assert_array_equal(im.read()[:, 0, 0], data)
        assert [s["binning"] for s in im._extra["subimages"]] == [(1, 1), (1, 2)]


def test_a_short_file_and_a_missing_structure_are_refused(tmp_path):
    p = str(tmp_path / "short.sif")
    write_sif(p, np.zeros((2, 8, 16), np.float32))
    data = open(p, "rb").read()
    open(p, "wb").write(data[:len(data) - 600])          # into the frames (1024 bytes)
    with pytest.raises(CorruptFileError, match="short.sif"):
        micro_reader.open(p)
    q = str(tmp_path / "bare.sif")
    open(q, "wb").write(MAGIC + b"65538 1\n65567 0 0 1\n" + b"\x00" * 64)
    with pytest.raises(CorruptFileError, match="no image structure"):
        micro_reader.open(q)


ROOT = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                    "formats", "sif", "github-sif-parser")
needs_samples = pytest.mark.skipif(not os.path.isdir(ROOT), reason="sif_parser test files not present")


def _sif(*p):
    with micro_reader.open(os.path.join(ROOT, *p)) as f:
        return f.images[0].read()[:, 0, 0]


def _asc(*p):
    rows = []
    for line in open(os.path.join(ROOT, *p)).read().strip().splitlines():
        try:
            rows.append([float(v) for v in line.split()])
        except ValueError:                            # Andor appends the settings as text
            break
    return np.array([r for r in rows if r])


@needs_samples
def test_every_sample_opens():
    for p in sorted(glob.glob(os.path.join(ROOT, "**", "*.sif"), recursive=True)):
        with micro_reader.open(p) as f:
            assert f.backend == "sif" and f.images[0].read().size


@needs_samples
def test_samples_equal_sif_parsers_arrays():
    a = _sif("public_testdata", "image.sif")
    np.testing.assert_array_equal(a, np.load(os.path.join(ROOT, "public_testdata", "image.npz"))["arr_0"])
    np.testing.assert_array_equal(a, np.load(os.path.join(ROOT, "examples", "image.npy")))
    np.testing.assert_array_equal(_sif("public_testdata", "ThAr_0.035s.sif"),
                                  np.load(os.path.join(ROOT, "public_testdata", "ThAr_0.035s.npz"))["arr_0"])


@needs_samples
def test_samples_equal_andors_exports():
    # a 10-frame image: one row per x and frame, the frame's 101 rows in columns
    t = _asc("examples_with_calibration", "nd_lum_image_no_glue.asc")
    a = _sif("examples_with_calibration", "nd_lum_image_no_glue.sif")
    np.testing.assert_array_equal(t[:, 1:].reshape(10, 1024, 101).transpose(0, 2, 1), a)
    # spectra: Andor writes six significant digits
    for asc, sif in ((("examples_with_calibration", "raman1.asc"), ("examples_with_calibration", "raman1.sif")),
                     (("echelle", "boron_0.asc"), ("echelle", "boron_0.05_1us_750ns_5.sif"))):
        np.testing.assert_allclose(_sif(*sif).ravel(), _asc(*asc)[:, 1], rtol=5e-6, atol=0.5)
    csv = np.loadtxt(os.path.join(ROOT, "public_testdata", "cli", "reference", "cli-0.csv"), delimiter=",", skiprows=1)
    np.testing.assert_array_equal(_sif("public_testdata", "cli", "cli-0.sif").ravel(), csv[:, 1])


DATA = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")), "formats", "sif")


@pytest.mark.skipif(not os.path.isdir(os.path.join(DATA, "juliaio-andorsif")), reason="AndorSIF.jl test files not present")
def test_andorsif_jl_expected_values():
    """The values AndorSIF.jl's own tests expect (Julia indexes x first, from 1)."""
    with micro_reader.open(os.path.join(DATA, "juliaio-andorsif", "1d_testfile.sif")) as f:
        a = f.images[0].read().ravel()
    assert list(a[:2]) == [789, 783] and list(a[-2:]) == [765, 768] and a.size == 512
    with micro_reader.open(os.path.join(DATA, "juliaio-andorsif", "test_multiframe.sif")) as f:
        m = f.images[0].read()[:, 0, 0]                            # t, y, x
    assert m.shape == (10, 51, 121) and 0 <= m.min() and m.max() < 1024
    np.testing.assert_array_equal(m[0, :2, :2].T, [[494, 503], [483, 500]])
    np.testing.assert_array_equal(m[-1, -2:, -2:].T, [[518, 500], [524, 502]])


@pytest.mark.skipif(not os.path.isdir(os.path.join(DATA, "lightingghost-sifreader")), reason="sifreader test files not present")
@pytest.mark.parametrize("name", ["test_image", "test_sequence", "test_spectrum"])
def test_sifreaders_files_equal_andors_exports(name):
    """Andor's .asc export: per x, its axis value and the column's values; a sequence's
    frames follow one another as blocks of lines."""
    rows = []
    for line in open(os.path.join(DATA, "lightingghost-sifreader", f"{name}.asc")).read().strip().splitlines():
        try:
            rows.append([float(v) for v in line.split()])
        except ValueError:
            break
    t = np.array([r for r in rows if r])[:, 1:]                    # (frames x x) lines of y values
    with micro_reader.open(os.path.join(DATA, "lightingghost-sifreader", f"{name}.sif")) as f:
        a = f.images[0].read()[:, 0, 0]                            # t, y, x
    n, h, w = a.shape
    assert t.shape == (n * w, h)
    np.testing.assert_array_equal(t.reshape(n, w, h).transpose(0, 2, 1), a)


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(DATA, "*", "**", "*.sif"), recursive=True)) or [None],
                         ids=lambda p: os.path.basename(p) if p else "none")
def test_every_source_opens(path):
    if path is None:
        pytest.skip("no SIF samples")
    with micro_reader.open(path) as f:
        assert f.backend == "sif" and np.isfinite(f.images[0].read()).all()
