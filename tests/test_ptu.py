"""PicoQuant PTU (backends/ptu.py on the Rust module ptu): photon records counted into
an image histogram as ptufile counts them. Files written with ptufile's writer check
the round trip and, for bidirectional and sinusoidal scans, the counts against
ptufile's own decoding; the PTU samples, when present, are checked against ptufile."""
from __future__ import annotations

import glob
import os

import numpy as np
import pytest

ptufile = pytest.importorskip("ptufile")

import micro_reader                                                # noqa: E402
from micro_reader.backends import ptu as ptu_backend              # noqa: E402

pytestmark = pytest.mark.skipif(not ptu_backend._CORE, reason="micro-reader-core without PtuModel")


def _histogram(shape, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.poisson(0.6, shape).astype(np.uint16)
    data[(0,) * (len(shape) - 1) + (-1,)] += 1                  # the last bin has a photon
    return data


def _ours(path):
    """(t, z, y, x, c, h) counts as read through micro_reader."""
    with micro_reader.open(path) as f:
        assert f.backend == "ptu"
        bins = [np.asarray(im[:]) for im in f.images]            # each t c z y x
    return np.stack(bins, -1).transpose(0, 2, 3, 4, 1, 5)


@pytest.mark.parametrize("record_type", ["PicoHarpT3", "GenericT3", "HydraHarp2T3"])
def test_round_trip(tmp_path, record_type):
    data = _histogram((3, 16, 20, 2, 40))
    path = str(tmp_path / "s.ptu")
    ptufile.imwrite(path, data, 25e-9, 2.5e-10, record_type=getattr(ptufile.PtuRecordType, record_type),
                    pixel_resolution=0.25)
    np.testing.assert_array_equal(_ours(path)[:, 0], data)
    with micro_reader.open(path) as f:
        im = f.images[7]
        assert im.index == {"series": 0, "lifetime": 7}
        assert im.metadata.index_values["lifetime"].value == pytest.approx(7 * 0.25)   # ns
        assert im.metadata.pixel_sizes["x"].value == pytest.approx(0.25)


def test_trims_channels_and_bins(tmp_path):
    data = _histogram((1, 8, 8, 4, 30))
    data[..., 0, :] = 0                                          # channel 0 empty
    data[..., 3, :] = 0                                          # channel 3 empty
    data[..., 24:] = 0                                           # bins from 24 empty
    data[0, 0, 0, 1, 23] += 1
    path = str(tmp_path / "t.ptu")
    ptufile.imwrite(path, data, 25e-9, 2.5e-10)
    ours = _ours(path)
    assert ours.shape == (1, 1, 8, 8, 2, 24)
    np.testing.assert_array_equal(ours[:, 0], data[..., 1:3, :24])


@pytest.mark.parametrize("tags", [{"ImgHdr_BiDirect": True}, {"ImgHdr_SinCorrection": 80}])
def test_scan_modes_match_ptufile(tmp_path, tags):
    data = _histogram((2, 12, 32, 1, 16), seed=1)
    path = str(tmp_path / "b.ptu")
    ptufile.imwrite(path, data, 25e-9, 2.5e-10, tags=tags)
    with ptufile.PtuFile(path) as p:
        ref = p.decode_image()
    np.testing.assert_array_equal(_ours(path)[:, 0], ref)


def test_t2_refused(tmp_path):
    data = _histogram((1, 4, 4, 1, 8))
    path = str(tmp_path / "s.ptu")
    ptufile.imwrite(path, data, 25e-9, 2.5e-10)
    b = bytearray(open(path, "rb").read())
    k = b.index(b"Measurement_Mode")
    b[k + 40:k + 48] = (2).to_bytes(8, "little")                 # T2
    open(path, "wb").write(bytes(b))
    with pytest.raises(micro_reader.UnsupportedFormatError, match="not T3"):
        micro_reader.open(path)


SAMPLES = sorted(glob.glob(os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                                        "formats", "ptu-flim", "**", "*.ptu"), recursive=True))[:3]


@pytest.mark.parametrize("path", SAMPLES or [None])
def test_samples_match_ptufile(path):
    if path is None:
        pytest.skip("no PTU samples")
    with ptufile.PtuFile(path) as p:
        ref = p.decode_image()
    with micro_reader.open(path) as f:
        assert len(f.images) == ref.shape[-1]
        for k in (0, ref.shape[-1] // 3, ref.shape[-1] - 1):
            ours = np.asarray(f.images[k][:])                    # t c z y x
            np.testing.assert_array_equal(ours[:, :, 0].transpose(0, 2, 3, 1), ref[..., k])
