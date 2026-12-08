"""PNM, TGA, PCX and GIF (backends/raster.py on micro-reader-formats' raster::more and
micro-reader-codecs' raster; read in Rust only): files Pillow writes read back against
Pillow; ASCII PNM, PBM bits, TGA orientations, GIF frames (partial, transparent,
disposed, with palettes of their own); sniffing and refusals."""
from __future__ import annotations

import numpy as np
import pytest

PIL = pytest.importorskip("PIL")
from PIL import GifImagePlugin, Image                            # noqa: E402

import micro_reader                                              # noqa: E402
from _route import RUST                                           # noqa: E402
from micro_reader.backends import raster                         # noqa: E402

pytestmark = pytest.mark.skipif(raster._core() is None, reason="micro-reader-core without raster_pixels")

RNG = np.random.default_rng(0)


def _arr(shape, hi=256, dtype=np.uint8):
    return RNG.integers(0, hi, shape).astype(dtype)


def _read(path):
    """micro-reader's pixels as (y, x[, s]) or (t, y, x[, s]), the image, the file."""
    with micro_reader.open(str(path)) as f:
        im = f.images[0]
        got = np.asarray(im[:])
        if "c" in im.axes:
            got = np.moveaxis(got, im.axes.index("c"), -1)
        return got, im, f.format


def _facts(im):
    """The Python raster reader's decode facts (through an axes view, its source's);
    None on the Rust route, whose reader keeps them in the crate (the pixels show them)."""
    if RUST:
        return None
    return getattr(im, "source", im)._info.extra


def _as_rgb(got, im):
    """micro-reader's frame(s) as R G B: palette indices through ``im.palette``, greys
    repeated."""
    pal = getattr(im, "palette", None)
    if pal is not None:
        return raster.apply_palette(got, pal)[..., :3]
    if got.shape[-1] == 3 and got.ndim >= 3 and "c" in im.axes:
        return got
    return np.repeat(got[..., None], 3, axis=-1)


IMAGES = {
    "L": Image.fromarray(_arr((17, 23)), "L"),
    "RGB": Image.fromarray(_arr((17, 23, 3)), "RGB"),
    "RGBA": Image.fromarray(_arr((17, 23, 4)), "RGBA"),
    "1": Image.fromarray(_arr((17, 23), 2).astype(bool)).convert("1"),
    "I;16": Image.fromarray(_arr((17, 23), 65536, np.uint16)),
}
_p = Image.fromarray(_arr((17, 23), 12), "L").convert("P")
_p.putpalette(list(_arr((12 * 3,))))
IMAGES["P"] = _p


@pytest.mark.parametrize("mode, ext, kw", [
    ("L", "pgm", {}), ("RGB", "ppm", {}), ("I;16", "pgm", {}), ("1", "pbm", {}),
    ("L", "tga", {}), ("RGB", "tga", {}), ("RGBA", "tga", {}), ("P", "tga", {}),
    ("L", "tga", {"compression": "tga_rle"}), ("RGB", "tga", {"compression": "tga_rle"}),
    ("RGBA", "tga", {"compression": "tga_rle"}), ("P", "tga", {"compression": "tga_rle"}),
    ("RGB", "tga", {"orientation": 1}),
    ("L", "pcx", {}), ("RGB", "pcx", {}), ("P", "pcx", {}), ("1", "pcx", {}),
])
def test_against_pillow(tmp_path, mode, ext, kw):
    img = IMAGES[mode]
    path = tmp_path / f"a.{ext}"
    img.save(path, **kw)
    got, im, fmt = _read(path)
    assert fmt == {"pgm": "pnm", "ppm": "pnm", "pbm": "pnm"}.get(ext, ext)
    ref = np.array(Image.open(path))
    if mode == "1":
        # PBM: 1 is black (as stored); PCX: 1 is the second palette colour (white)
        ref = (~ref).astype(np.uint8) if ext == "pbm" else ref.astype(np.uint8)
    if mode == "P" and im.palette is not None:
        np.testing.assert_array_equal(im.palette[:12, :3], np.array(_p.getpalette()[:36]).reshape(12, 3))
    np.testing.assert_array_equal(got, ref)


def test_ascii_pnm(tmp_path):
    (tmp_path / "a.pbm").write_bytes(b"P1\n# bits\n3 2\n1 0 1\n001\n")
    (tmp_path / "b.pgm").write_bytes(b"P2 3 1 1000\n0 999 1000\n")
    (tmp_path / "c.ppm").write_bytes(b"P3\n1 2\n255\n1 2 3  4 5 6\n")
    got, im, fmt = _read(tmp_path / "a.pbm")
    assert fmt == "pnm" and got.tolist() == [[1, 0, 1], [0, 0, 1]]
    got, im, _ = _read(tmp_path / "b.pgm")
    assert got.dtype == np.uint16 and got.tolist() == [[0, 999, 1000]]
    assert RUST or _facts(im)["maxval"] == 1000          # a fact, not applied (the values show it)
    got, _, _ = _read(tmp_path / "c.ppm")
    assert got.tolist() == [[[1, 2, 3]], [[4, 5, 6]]]


def test_truncated_pnm_is_corrupt(tmp_path):
    (tmp_path / "t.pgm").write_bytes(b"P5 4 4 255\n" + bytes(10))
    with pytest.raises(micro_reader.CorruptFileError, match="ends early"):
        _read(tmp_path / "t.pgm")


def test_tga_needs_a_footer_or_its_name(tmp_path):
    IMAGES["RGB"].save(tmp_path / "a.tga")
    data = (tmp_path / "a.tga").read_bytes()
    assert data.endswith(b"TRUEVISION-XFILE.\x00")         # Pillow writes TGA 2.0
    (tmp_path / "noext").write_bytes(data)
    assert _read(tmp_path / "noext")[2] == "tga"
    (tmp_path / "v1").write_bytes(data[:-26])                # no footer, no name: not a TGA
    with pytest.raises(micro_reader.UnsupportedFormatError):
        _read(tmp_path / "v1")
    (tmp_path / "v1.tga").write_bytes(data[:-26])
    assert _read(tmp_path / "v1.tga")[2] == "tga"


def _pillow_frames(path):
    """Pillow's frames as R G B, every frame drawn on the screen."""
    old = GifImagePlugin.LOADING_STRATEGY
    GifImagePlugin.LOADING_STRATEGY = GifImagePlugin.LoadingStrategy.RGB_ALWAYS
    try:
        img = Image.open(path)
        out = []
        for k in range(img.n_frames):
            img.seek(k)
            out.append(np.array(img.convert("RGB")))
        return np.stack(out)
    finally:
        GifImagePlugin.LOADING_STRATEGY = old


def _moving_squares(n=5):
    base, frames = np.zeros((20, 30), np.uint8), []
    for k in range(n):
        base = base.copy()
        base[2 + k:8 + k, 3 + 2 * k:9 + 2 * k] = k + 1
        frames.append(Image.fromarray(base * 40, "L"))
    return frames


@pytest.mark.parametrize("name, frames, kw, palettes", [
    ("partial", _moving_squares(), dict(optimize=True, disposal=1), "applied (greys)"),
    ("disposed", _moving_squares(), dict(optimize=False, disposal=2, transparency=0), "one"),
    # restore-to-previous on frames after the first (on the first frame Pillow keeps its
    # pixels; GIF says to restore what was there before it, the empty screen, as here)
    ("restored", _moving_squares(), dict(optimize=False, disposal=[1, 3, 3, 3, 1], transparency=0), "one"),
    ("colour", [Image.fromarray(_arr((20, 30, 3), 4) * 60, "RGB").quantize(8) for _ in range(3)], {}, "applied (R G B)"),
    ("single", [IMAGES["P"]], {}, "one"),
    ("interlaced", [IMAGES["L"]], dict(interlace=True), "one"),
])
def test_gif_frames_against_pillow(tmp_path, name, frames, kw, palettes):
    path = tmp_path / f"{name}.gif"
    frames[0].save(path, save_all=len(frames) > 1, append_images=frames[1:], **kw)
    got, im, fmt = _read(path)
    assert fmt == "gif"
    ref = _pillow_frames(path)
    if len(ref) > 1:
        assert im.axes.startswith("t") and im.shape[0] == len(ref)
    else:
        got = got[None]
    if palettes is not None and not RUST:
        assert _facts(im)["palettes"] == palettes
    np.testing.assert_array_equal(_as_rgb(got, im), ref)


def test_sniffing_is_by_content(tmp_path):
    IMAGES["L"].save(tmp_path / "a.gif")
    IMAGES["L"].save(tmp_path / "b.pcx")
    IMAGES["L"].save(tmp_path / "c.pgm")
    for name, kind in [("a.gif", "gif"), ("b.pcx", "pcx"), ("c.pgm", "pnm")]:
        (tmp_path / f"renamed_{kind}.bin").write_bytes((tmp_path / name).read_bytes())
        assert _read(tmp_path / f"renamed_{kind}.bin")[2] == kind


def test_the_other_kinds_are_unchanged(tmp_path):
    IMAGES["RGB"].save(tmp_path / "a.png")
    got, im, fmt = _read(tmp_path / "a.png")
    assert fmt == "png" and "t" not in im.axes
