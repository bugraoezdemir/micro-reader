"""Zeiss / Xradia XRM, TXRM, TXM (backends/xrm.py on the Rust module xrm): compound files
written here (projections across ImageData storages, non-square images, uint16 and float32,
a volume, stream names in another case) read back exactly; the refusals; dxchange's test
files and a Zenodo micro-CT scan, when present, against dxchange's expected values."""
from __future__ import annotations

import os
import struct
import sys

import numpy as np
import pytest

import micro_reader                                                # noqa: E402
from micro_reader import CorruptFileError, UnsupportedFormatError  # noqa: E402
from micro_reader.backends import xrm as xrm_backend               # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from _cfb_writer import write_cfb                                  # noqa: E402

pytestmark = pytest.mark.skipif(not xrm_backend._CORE, reason="micro-reader-core without XrmModel")


def write_xrm(path, images, pixel_size=0.5, data_type=None, info="ImageInfo", reference=False):
    """`images` (n, h, w) uint16 or float32, as ImageData{ceil(k / 100)}/Image{k}."""
    images = np.asarray(images)
    n, h, w = images.shape
    code = data_type if data_type is not None else {np.dtype("uint16"): 5, np.dtype("float32"): 10}[images.dtype]
    streams = {f"{info}/NoOfImages": struct.pack("<I", n), f"{info}/ImageWidth": struct.pack("<I", w),
               f"{info}/ImageHeight": struct.pack("<I", h), f"{info}/DataType": struct.pack("<I", code),
               f"{info}/PixelSize": struct.pack("<f", pixel_size),
               f"{info}/Angles": struct.pack(f"<{n}f", *np.linspace(-60, 60, n)),
               f"{info}/XPosition": struct.pack(f"<{n}f", *np.arange(n) + 0.5)}
    for k in range(n):
        streams[f"ImageData{k // 100 + 1}/Image{k + 1}"] = images[k].astype(images.dtype.newbyteorder("<")).tobytes()
    if reference:
        streams["referencedata/image"] = np.ones((h, w), "<u2").tobytes()
    write_cfb(path, streams)


def test_projections_across_storages_read_back_exactly(tmp_path):
    rng = np.random.default_rng(6)
    data = rng.integers(0, 60000, (150, 6, 11)).astype(np.uint16)     # 6 rows of 11
    p = str(tmp_path / "scan.txrm")
    write_xrm(p, data, reference=True)
    with micro_reader.open(p) as f:
        assert (f.backend, f.format, len(f.images)) == ("xrm", "zeiss-xrm", 150)
        im = f.images[120]
        assert (im.shape, im.dtype, im.index) == ((1, 1, 1, 6, 11), np.uint16, {"series": 0, "sequence": 120})
        np.testing.assert_array_equal(im.read()[0, 0, 0], data[120])
        np.testing.assert_array_equal(f.images[99][0, 0, 0, 2:5, 3:9], data[99, 2:5, 3:9])
        assert im._extra["angle"] == pytest.approx(np.linspace(-60, 60, 150)[120])
        assert im._extra["x_position"] == 120.5 and im._extra["has_reference"]
        assert im.metadata.pixel_sizes["x"].value == 0.5 and "z" not in im.metadata.pixel_sizes


def test_a_volume_and_names_in_another_case(tmp_path):
    data = np.arange(4 * 3 * 5, dtype=np.float32).reshape(4, 3, 5) / 7
    p = str(tmp_path / "recon.txm")
    write_xrm(p, data, pixel_size=2.0, info="imageinfo")
    with micro_reader.open(p) as f:
        assert len(f.images) == 1
        im = f.images[0]
        assert (im.shape, im.dtype) == ((1, 1, 4, 3, 5), np.float32)
        np.testing.assert_array_equal(im.read()[0, 0], data)
        np.testing.assert_array_equal(im[0, 0, 1:3, :, 2:4], data[1:3, :, 2:4])
        assert {a: q.value for a, q in im.metadata.pixel_sizes.items()} == {"x": 2.0, "y": 2.0, "z": 2.0}


def test_refusals(tmp_path):
    p = str(tmp_path / "type.xrm")
    write_xrm(p, np.zeros((1, 4, 4), np.uint16), data_type=3)
    with pytest.raises(UnsupportedFormatError, match="data type 3"):
        micro_reader.open(p)
    q = str(tmp_path / "missing.xrm")
    write_cfb(q, {"ImageInfo/NoOfImages": struct.pack("<I", 2), "ImageInfo/ImageWidth": struct.pack("<I", 4),
                  "ImageInfo/ImageHeight": struct.pack("<I", 4), "ImageInfo/DataType": struct.pack("<I", 5),
                  "ImageData1/Image1": bytes(32)})
    with pytest.raises(CorruptFileError, match="no stream ImageData1/Image2"):
        micro_reader.open(q)


ROOT = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")), "formats", "xrm")
needs_samples = pytest.mark.skipif(not os.path.isdir(os.path.join(ROOT, "github-dxchange")), reason="XRM samples not present")


@needs_samples
def test_dxchanges_expected_values():
    with micro_reader.open(os.path.join(ROOT, "github-dxchange", "test_chip00.xrm")) as f:
        im = f.images[0]
        assert im.shape == (1, 1, 1, 512, 512)
        x = im._extra
        assert (x["angle"], x["x_position"], x["y_position"]) == (-0.06000000238418579, 715.3599853515625, -3761.9892578125)
    with micro_reader.open(os.path.join(ROOT, "github-dxchange", "txrm_test_chip_tomo.txrm")) as f:
        assert len(f.images) == 7 and f.images[0].shape[3:] == (256, 256)
        assert all(im.read().max() > 0 for im in f.images)


@needs_samples
def test_the_micro_ct_scans_voxel_size():
    p = os.path.join(ROOT, "zenodo-3924659", "ds-uct-006_serjania_corrugata_40um_1600p_Drift.txrm")
    if not os.path.exists(p):
        pytest.skip("the Zenodo scan is not present")
    with micro_reader.open(p) as f:
        assert len(f.images) == 11
        assert f.images[0].metadata.pixel_sizes["x"].value == pytest.approx(40.0, abs=0.01)   # "Voxel size: 40 µm"
