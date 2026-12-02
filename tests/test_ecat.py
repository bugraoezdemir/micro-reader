"""ECAT 7 (backends/ecat.py on the Rust module ecat): files written here (several frames,
each data type, a chained matrix directory) read back against nibabel's raw frames; the
refusals; the OME sample, when present."""
from __future__ import annotations

import glob
import os
import struct

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")

import micro_reader                                                # noqa: E402
from micro_reader.backends import ecat as ecat_backend            # noqa: E402

pytestmark = pytest.mark.skipif(not ecat_backend._CORE, reason="micro-reader-core without EcatModel")

BLOCK = 512
#: ECAT data type -> numpy dtype as stored
TYPES = {1: "u1", 2: "<i2", 3: "<i4", 5: ">f4", 6: ">i2", 7: ">i4"}


def _matrix_id(frame, plane=1, gate=1, bed=0):
    return frame | ((plane & 0xFF) << 16) | ((plane & 0x300) << 1) | (gate << 24) | (bed << 12)


def write_ecat(path, frames, *, data_type=6, voxel_cm=(0.2, 0.2, 0.3), file_type=7,
               starts_ms=None, gates=1, per_dir_block=31, num_bed_pos=0, patient_orientation=0):
    """An ECAT 7 file holding *frames* (each z, y, x) as matrices 1..n; the matrix
    directory chained over blocks of *per_dir_block* entries."""
    n = len(frames)
    starts_ms = starts_ms if starts_ms is not None else [1000 * k for k in range(n)]
    main = bytearray(BLOCK)
    main[0:14] = b"MATRIX72v\x00\x00\x00\x00\x00"
    struct.pack_into(">h", main, 46, 72)                      # sw_version
    struct.pack_into(">h", main, 50, file_type)
    struct.pack_into(">f", main, 144, 1.5)                    # ecat_calibration_factor
    main[296:296 + 9] = b"a phantom"
    struct.pack_into(">hhhh", main, 352, frames[0].shape[0], n, gates, num_bed_pos)
    main[466:466 + 6] = b"Bq/cc\x00"
    struct.pack_into(">h", main, 330, patient_orientation)
    dir_blocks = [list(range(k, min(k + per_dir_block, n))) for k in range(0, n, per_dir_block)]
    next_free = 2 + len(dir_blocks)                          # 1-based: block 1 main, 2.. directory
    entries, bodies = [], []
    for k, data in enumerate(frames):
        raw = np.ascontiguousarray(data, dtype=TYPES[data_type]).tobytes()
        nblocks = -(-len(raw) // BLOCK)
        first, last = next_free, next_free + nblocks
        sub = bytearray(BLOCK)
        z, y, x = data.shape
        struct.pack_into(">hhhhh", sub, 0, data_type, 3, x, y, z)
        struct.pack_into(">f", sub, 26, 0.5 + k)              # scale_factor
        struct.pack_into(">fff", sub, 34, *voxel_cm)
        struct.pack_into(">II", sub, 46, 1000, starts_ms[k])  # frame_duration, frame_start_time
        entries.append((_matrix_id(k + 1, gate=1 if gates == 1 else 1 + k % gates), first, last, 1))
        bodies.append(bytes(sub) + raw + b"\x00" * (nblocks * BLOCK - len(raw)))
        next_free = last + 1
    dirs = []
    for d, ks in enumerate(dir_blocks):
        b = bytearray(BLOCK)
        nxt = 3 + d if d + 1 < len(dir_blocks) else 2
        struct.pack_into(">iiii", b, 0, 31 - len(ks), nxt, 2 + d - 1 if d else 0, len(ks))
        for j, k in enumerate(ks):
            struct.pack_into(">iiii", b, 16 + 16 * j, *entries[k])
        dirs.append(bytes(b))
    with open(path, "wb") as f:
        f.write(bytes(main) + b"".join(dirs) + b"".join(bodies))
    return path


def _nib_frames(path):
    """nibabel's unscaled frames as stored, each z y x: nibabel flips them by the
    header's patient_orientation (0, 2, 4, 6: y and z; 1, 3, 5, 7: all three), which
    the flips here undo; micro-reader gives the stored order (a fact, not applied)."""
    img = nib.ecat.load(path)
    sub = img.get_subheaders()
    code = int(img.header["patient_orientation"])
    flip = (1, 2) if code in (0, 2, 4, 6) else (0, 1, 2) if code in (1, 3, 5, 7) else ()
    out = []
    for k in range(len(img.get_mlist())):
        raw = sub.raw_data_from_fileobj(k)
        out.append(np.transpose(np.flip(raw, flip) if flip else raw, (2, 1, 0)))
    return out


@pytest.mark.parametrize("data_type", [1, 2, 3, 5, 6, 7])
def test_round_trip(tmp_path, data_type):
    rng = np.random.default_rng(data_type)
    frames = [rng.integers(0, 120, (4, 9, 11)).astype(TYPES[data_type]) for _ in range(3)]
    path = write_ecat(str(tmp_path / "a.v"), frames, data_type=data_type)
    ref = _nib_frames(path)
    if data_type in (2, 3):
        # VAX integers are little endian; nibabel reads them big endian like the rest
        # of the file (a known disagreement): its bytes, read in the other order
        ref = [r.view(r.dtype.newbyteorder()) for r in ref]
    for a, b in zip(ref, frames):                             # the writer agrees with nibabel
        np.testing.assert_array_equal(a, b)
    with micro_reader.open(path) as f:
        assert f.backend == "ecat" and f.format == "ecat7"
        im = f.images[0]
        assert im.axes == "tczyx" and im.shape == (3, 1, 4, 9, 11)
        assert im.dtype == np.dtype(TYPES[data_type]).newbyteorder("=")
        full = np.asarray(im[:])
        for t in range(3):
            np.testing.assert_array_equal(full[t, 0], ref[t])
        np.testing.assert_array_equal(np.asarray(im[1:3, :, 1:3, 2:7, 3:9]),
                                      np.stack(ref)[1:3, None, 1:3, 2:7, 3:9])
        assert im._extra["patient_orientation"] == 0 and im._extra["data_units"] == "Bq/cc"
        sizes = im.metadata.pixel_sizes
        assert sizes["x"] == micro_reader.Quantity(2000.0, "micrometer")
        assert sizes["z"] == micro_reader.Quantity(3000.0, "micrometer")
        assert sizes["t"] == micro_reader.Quantity(1.0, "second")


def test_chained_directory_and_uneven_starts(tmp_path):
    rng = np.random.default_rng(7)
    frames = [rng.integers(-50, 50, (2, 5, 6)).astype(">i2") for _ in range(5)]
    path = write_ecat(str(tmp_path / "chain.v"), frames, per_dir_block=2, starts_ms=[0, 10, 30, 60, 100])
    assert len(nib.ecat.load(path).get_mlist()) == 5
    with micro_reader.open(path) as f:
        im = f.images[0]
        assert im.shape == (5, 1, 2, 5, 6)
        np.testing.assert_array_equal(np.asarray(im[:])[:, 0], np.stack(frames))
        assert "t" not in im.metadata.pixel_sizes             # frames not at an even step


def test_one_plane_has_no_z_size(tmp_path):
    path = write_ecat(str(tmp_path / "p.v"), [np.ones((1, 3, 4), ">i2")])
    with micro_reader.open(path) as f:
        assert set(f.images[0].metadata.pixel_sizes) == {"x", "y"}


@pytest.mark.parametrize("kwargs, words", [
    (dict(file_type=3), "not an image volume"),
    (dict(data_type=4), "VAX floats"),
    (dict(gates=2), "gated or multi-bed"),
    (dict(num_bed_pos=1), "gated or multi-bed"),
])
def test_refusals(tmp_path, kwargs, words):
    dt = kwargs.get("data_type")
    frames = [np.zeros((1, 2, 2), ">f4" if dt == 4 else ">i2") for _ in range(2)]
    if dt == 4:
        TYPES[4] = ">f4"
    try:
        path = write_ecat(str(tmp_path / "r.v"), frames, **kwargs)
    finally:
        TYPES.pop(4, None)
    with pytest.raises(micro_reader.UnsupportedFormatError, match=words):
        micro_reader.open(path)


def test_truncated_is_corrupt(tmp_path):
    path = write_ecat(str(tmp_path / "t.v"), [np.ones((2, 16, 16), ">i2")])
    with open(path, "r+b") as f:
        f.truncate(os.path.getsize(path) - BLOCK)
    with pytest.raises(micro_reader.CorruptFileError, match="needs"):
        micro_reader.open(path)


SAMPLES = sorted(glob.glob(os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                                        "formats", "**", "*.v"), recursive=True))


@pytest.mark.parametrize("path", SAMPLES or [None])
def test_samples_match_nibabel(path):
    if path is None:
        pytest.skip("no ECAT 7 samples")
    ref = _nib_frames(path)
    with micro_reader.open(path) as f:
        assert f.backend == "ecat"
        data = np.asarray(f.images[0][:])
        for t, r in enumerate(ref):
            np.testing.assert_array_equal(data[t, 0], r)
