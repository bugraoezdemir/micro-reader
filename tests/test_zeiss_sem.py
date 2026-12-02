"""Zeiss SEM TIFFs (SmartSEM's tag 34118; Bio-Formats' "LEO" reader): the pixel size
parsed in Rust (tiff::meta::zeiss_sem), on both TIFF routes; written files and the OME
samples, whose pixels match tifffile's."""
from __future__ import annotations

import glob
import os

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

import micro_reader                                                # noqa: E402

core = pytest.importorskip("micro_reader_core")
pytestmark = pytest.mark.skipif(not hasattr(core, "zeiss_sem"), reason="micro-reader-core without zeiss_sem")

ROUTES = ["rust", "python"]


def _sem_tag(entries, numbers=("0", "0", "1.116500e-08")):
    lines = list(numbers) + [str(len(entries))]
    for key, line in entries:
        lines += [key, line]
    return ("\r\n".join(lines) + "\r\n").encode("latin-1")


def _write(path, entries, shape=(6, 8)):
    data = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    tifffile.imwrite(path, data, extratags=[(34118, 2, None, _sem_tag(entries), False)])
    return data


@pytest.fixture(params=ROUTES)
def route(request, monkeypatch):
    monkeypatch.setenv("MICRO_READER_TIFF", request.param)
    return request.param


def test_image_pixel_size_not_the_scans(tmp_path, route):
    path = str(tmp_path / "a.tif")
    data = _write(path, [("AP_PIXEL_SIZE", "Pixel Size = 11.16 nm"),
                         ("AP_IMAGE_PIXEL_SIZE", "Image Pixel Size = 3.722 nm"),
                         ("AP_WIDTH", "Width = 11.43 \xb5m"), ("DP_RECIPE", "Recipe = Idle")])
    with micro_reader.open(path) as f:
        assert f.backend == "tiff" and f.format == "zeiss-sem"
        im = f.images[0]
        np.testing.assert_array_equal(np.asarray(im[:]).reshape(data.shape), data)
        assert im.metadata.pixel_sizes == {"x": micro_reader.Quantity(3.722, "nanometer"),
                                           "y": micro_reader.Quantity(3.722, "nanometer")}


def test_width_when_no_image_pixel_size(tmp_path, route):
    path = str(tmp_path / "w.tif")
    _write(path, [("AP_WIDTH", "Width = 3.2 mm")], shape=(4, 16))
    with micro_reader.open(path) as f:
        q = f.images[0].metadata.pixel_sizes["x"]
        assert q.unit == "millimeter" and q.value == pytest.approx(0.2)   # mm is kept


def test_no_size_in_the_tag(tmp_path, route):
    path = str(tmp_path / "n.tif")
    _write(path, [("DP_RECIPE", "Recipe = Idle"), ("AP_MAG", "Mag = 10.00 K X")])
    with micro_reader.open(path) as f:
        assert f.format == "zeiss-sem"
        assert "x" not in f.images[0].metadata.pixel_sizes


def test_entries_match_tifffile_split(tmp_path):
    path = str(tmp_path / "e.tif")
    entries = [("AP_IMAGE_PIXEL_SIZE", "Image Pixel Size = 27.62 nm"), ("AP_MAG", "Mag = 2.02 K X"),
               ("SV_TIME", "Time :09:12:46"), ("DP_RECIPE", "Recipe = Idle")]
    _write(path, entries)
    got, size = core.zeiss_sem(path)
    with tifffile.TiffFile(path) as t:
        ref = t.sem_metadata
    assert size == (27.62, "nanometer")
    for key, label, value, unit in got:
        name, v, *u = ref[key.lower()]
        assert label == name
        assert (unit or "") == (u[0] if u else "")
        assert str(v) == value or float(v) == float(value)


SAMPLES = sorted(glob.glob(os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                                        "formats", "zeiss-sem", "**", "*.tif"), recursive=True))


@pytest.mark.parametrize("path", SAMPLES or [None])
def test_samples(path, route):
    if path is None:
        pytest.skip("no Zeiss SEM samples")
    with tifffile.TiffFile(path) as t:
        ref = t.pages[0].asarray()
        label, value, unit = t.sem_metadata["ap_image_pixel_size"]
    with micro_reader.open(path) as f:
        assert f.format == "zeiss-sem"
        im = f.images[0]
        np.testing.assert_array_equal(np.asarray(im[:]).reshape(ref.shape), ref)
        q = im.metadata.pixel_sizes["x"]
        assert q.value == pytest.approx(value)
        assert q.unit == {"nm": "nanometer"}.get(unit, "micrometer")
