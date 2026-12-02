"""SPIDER (backends/spider.py on the Rust module spider): images, volumes and stacks written
here in both byte orders read back exactly; the refusals; Pillow's test image and an EMPIAR
particle stack, when present, against Pillow."""
from __future__ import annotations

import os

import numpy as np
import pytest

import micro_reader                                                # noqa: E402
from micro_reader import UnsupportedFormatError                    # noqa: E402
from micro_reader.backends import spider as spider_backend         # noqa: E402

pytestmark = pytest.mark.skipif(not spider_backend._CORE, reason="micro-reader-core without SpiderModel")


def header(nx, words, order):
    """A SPIDER header for rows of `nx` values; `words` {position (from 1): value}."""
    lenbyt = 4 * nx
    labrec = -(-1024 // lenbyt)
    h = np.zeros(labrec * lenbyt // 4, np.float32)
    h[12], h[21], h[22] = labrec, labrec * lenbyt, lenbyt
    for k, v in words.items():
        h[k - 1] = v
    return h.astype(order + "f4").tobytes()


def write_simple(path, data, order=">", pixel=0.0):
    z, y, x = data.shape
    with open(path, "wb") as fh:
        fh.write(header(x, {1: z, 2: y, 5: 1 if z == 1 else 3, 12: x, 38: pixel}, order) + data.astype(order + "f4").tobytes())


def write_stack(path, images, order="<"):
    n, z, y, x = images.shape
    form = 1 if z == 1 else 3
    body = header(x, {1: z, 2: y, 5: form, 12: x, 24: 2, 26: n}, order)
    for k, im in enumerate(images):
        body += header(x, {1: z, 2: y, 5: form, 6: 1, 7: im.max(), 8: im.min(), 9: im.mean(), 12: x, 27: k + 1}, order)
        body += im.astype(order + "f4").tobytes()
    with open(path, "wb") as fh:
        fh.write(body)


@pytest.mark.parametrize("order", [">", "<"])
def test_a_volume_and_a_stack(tmp_path, order):
    rng = np.random.default_rng(10)
    vol = rng.normal(0, 1, (3, 5, 7)).astype(np.float32)
    p = str(tmp_path / "vol.spi")
    write_simple(p, vol, order, pixel=1.35)
    with micro_reader.open(p) as f:
        im = f.images[0]
        assert (f.backend, f.format, len(f.images), im.shape) == ("spider", "spider", 1, (1, 1, 3, 5, 7))
        np.testing.assert_array_equal(im.read()[0, 0], vol)
        np.testing.assert_array_equal(np.asarray(im[0, 0, 1:3, 2:4, 1:6]), vol[1:3, 2:4, 1:6])
        q = im.metadata.pixel_sizes["z"]
        assert (q.value, q.unit) == (pytest.approx(1.35), "angstrom")
    stack = rng.normal(5, 2, (4, 1, 6, 6)).astype(np.float32)
    s = str(tmp_path / "parts.stk")
    write_stack(s, stack, order)
    with micro_reader.open(s) as f:
        assert len(f.images) == 4 and f.images[2].index == {"series": 0, "sequence": 2}
        for k, im in enumerate(f.images):
            np.testing.assert_array_equal(im.read()[0, 0], stack[k])
            lo, hi, mean, _ = im._extra["stats"]
            assert (lo, hi, im._extra["number"]) == (stack[k].min(), stack[k].max(), k + 1)


def test_fourier_data_and_indexed_stacks_are_refused(tmp_path):
    p = str(tmp_path / "f.spi")
    with open(p, "wb") as fh:
        fh.write(header(8, {1: 1, 2: 8, 5: -11, 12: 8}, ">") + bytes(4 * 64))
    with pytest.raises(UnsupportedFormatError, match="Fourier"):
        micro_reader.open(p)
    q = str(tmp_path / "i.stk")
    with open(q, "wb") as fh:
        fh.write(header(8, {1: 1, 2: 8, 5: 1, 12: 8, 24: -5}, ">") + bytes(4 * 64))
    with pytest.raises(UnsupportedFormatError, match="indexed"):
        micro_reader.open(q)


ROOT = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")), "formats", "spider")


@pytest.mark.skipif(not os.path.isdir(ROOT), reason="SPIDER samples not present")
def test_samples_equal_pillow():
    Image = pytest.importorskip("PIL.Image")
    for p in (os.path.join(ROOT, "github-pillow", "hopper.spider"), os.path.join(ROOT, "empiar-10007", "data002.dat")):
        if not os.path.exists(p):
            continue
        with micro_reader.open(p) as f:
            n = len(f.images)
            for k in sorted({0, n // 2, n - 1}):
                with Image.open(p) as one:                 # Pillow resets n_frames after a seek
                    if n > 1:
                        one.seek(k)
                    np.testing.assert_array_equal(f.images[k].read()[0, 0, 0], np.asarray(one, dtype=np.float32))
