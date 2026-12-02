"""The rarer TIFF series kinds on the Rust model (Workplan MR56 stage 5) against the
Python route (tifffile 2026.11.26's series): FluoView, Olympus SIS, NIH Image, MD Gel,
EER, Argos AVS, Trestle, Mikroscan, Motic, Huron, Indica Labs, GeoTIFF and FLIMage, on
files written so tifffile recognises each (tests/_tiff_kinds.py, tests/_eer.py): the
same images, metadata, warnings and pixels, or the same refusal."""
from __future__ import annotations

import os
import sys

import pytest

tifffile = pytest.importorskip("tifffile")

import micro_reader                                                  # noqa: E402
from micro_reader.backends import _tiff_rust                         # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _tiff_kinds as K                                              # noqa: E402
from test_tiff_model import _open, same                              # noqa: E402

pytestmark = pytest.mark.skipif(not _tiff_rust.available() or not hasattr(_tiff_rust._core.TiffModel, "images"),
                                reason="micro-reader-core without TiffModel.images")
# tifffile before 2026.11 has no Mikroscan, Motic or Trestle kinds (and other rules)
NEW_TIFFFILE = tuple(int(x) for x in tifffile.__version__.split(".")[:2]) >= (2026, 11)

WRITERS = {
    "fluoview": lambda d: K.fluoview(d),
    "fluoview, unused dimensions of size 0": lambda d: K.fluoview(d, unused=0),
    "sis": lambda d: K.sis(d),
    "sis without INI": lambda d: K.sis(d, ini=False),
    "sis INI only": lambda d: K.sis(d, structure=False),
    "nih": lambda d: K.nih(d),
    "mdgel, plain values": lambda d: K.mdgel(d, filetag=1),
    "avs": lambda d: K.avs(d),
    "trestle": lambda d: K.trestle(d),
    "mikroscan": lambda d: K.svs_like(d, "mikroscan"),
    "motic, two planes": lambda d: K.svs_like(d, "motic", z=2),
    "huron": lambda d: K.svs_like(d, "huron", label=False),
    "indica": lambda d: K.indica(d),
    "indica, one channel": lambda d: K.indica(d, channels=1),
    "geotiff": lambda d: K.geotiff(d),
    "geotiff, invalid keys": lambda d: K.geotiff(d, valid=False),
    "flimage, sizes not fitting the page": lambda d: K.flimage(d, consistent=False),
}


@pytest.mark.skipif(not NEW_TIFFFILE, reason="the kinds of tifffile 2026.11")
@pytest.mark.parametrize("name", list(WRITERS))
def test_kind_reads_the_same(tmp_path, monkeypatch, name):
    path = WRITERS[name](str(tmp_path))
    with tifffile.TiffFile(path) as tif:
        kind = tif.series[0].kind
    found = same(path, monkeypatch, backend="tiff")
    assert found.images
    assert _tiff_rust.RustTiffFile(path)._model.series()[0] in (kind, "generic")


@pytest.mark.skipif(not NEW_TIFFFILE, reason="the kinds of tifffile 2026.11")
@pytest.mark.parametrize("fmt", ["Linear", "ChYX_Time", "ChTime_YX"])
def test_flimage_refused_alike(tmp_path, monkeypatch, fmt):
    """A FLIMage page is the linearised block: its series' axes do not end in the
    page's, which both routes refuse with the same words."""
    path = K.flimage(str(tmp_path), fmt=fmt)
    found = []
    for route in ("python", "rust"):
        with pytest.raises(micro_reader.UnsupportedFormatError) as e:
            _open(path, route, monkeypatch, backend="tiff")
        found.append(str(e.value))
    assert found[0] == found[1] and "trailing axes" in found[0]


@pytest.mark.parametrize("filetag, second, kw", [
    (2, False, {}), (128, False, {}), (2, True, {}), (2, False, dict(compression="zlib", predictor=True)),
    (128, False, dict(tile=(16, 16), byteorder=">")),
])
def test_mdgel_scaled_values_are_the_measured_ones(tmp_path, monkeypatch, filetag, second, kw):
    """MD Gel's square-root and linear scaling (MDFileTag 2, 128; Workplan MR-18): float32
    measured values, as tifffile's transform gives them, with a StoredValuesWarning, the
    same on both routes (the Rust route on the model)."""
    import numpy as np
    path = K.mdgel(str(tmp_path), filetag=filetag, second=second, **kw)
    with tifffile.TiffFile(path) as tif:
        truth = tif.series[0].asarray()
    assert truth.dtype == np.float32
    same(path, monkeypatch, backend="tiff")
    f, w = _open(path, "rust", monkeypatch, backend="tiff")
    with f:
        np.testing.assert_array_equal(np.asarray(f.images[0][...]).reshape(truth.shape), truth)
    assert [k for k, _ in w] == ["StoredValuesWarning"] and f"MDFileTag {filetag}" in w[0][1]


@pytest.mark.parametrize("name, bits", [("eer_65001_skip7", 1), ("eer_65002_v2_tags", 8)])
def test_eer_on_the_model(tmp_path, monkeypatch, name, bits):
    from test_tiff_codecs import _eer_movie
    path, _truth = _eer_movie(tmp_path, name, bits)
    same(path, monkeypatch)


def test_series_tifffile_raises_on_are_refused_without_it(tmp_path, monkeypatch):
    """A FluoView file without its MM_Header: tifffile raises on its series, so the Rust
    model leaves them to tifffile; without tifffile (Workplan MR56 stage 6) the file is
    refused, naming the metadata."""
    path = K.fluoview(str(tmp_path), header=False)
    monkeypatch.setenv("MICRO_READER_TIFF", "rust")
    monkeypatch.setitem(sys.modules, "tifffile", None)
    with pytest.raises(micro_reader.CorruptFileError, match="fluoview metadata cannot be read"):
        micro_reader.open(path, backend="tiff")
