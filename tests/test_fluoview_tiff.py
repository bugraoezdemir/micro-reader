"""TIFFs with Olympus FluoView's MM_Header (tag 34361; here written by Andor iQ, which uses
it too), when present: their structure (t, c, z from the header's dimensions) and pixel sizes
(the X / Y dimensions' resolutions) against tifffile's reading of the same header."""
from __future__ import annotations

import glob
import os

import pytest

import micro_reader                                                # noqa: E402

tifffile = pytest.importorskip("tifffile")

ROOT = os.path.join(os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy")),
                    "formats", "fluoview-tiff")
FILES = sorted(glob.glob(os.path.join(ROOT, "*", "*.tif")))


@pytest.mark.skipif(not FILES, reason="FluoView-header TIFF samples not present")
@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_structure_and_pixel_sizes(path):
    with tifffile.TiffFile(path) as t:
        assert t.is_fluoview
        series = t.series[0]
        dims = {str(d[0]).strip().lower(): d for d in t.fluoview_metadata["Dimensions"]}
        want_shape = dict(zip(series.axes.lower(), series.shape))
    with micro_reader.open(path) as f:
        im = f.images[0]
        assert f.backend == "tiff" and len(f.images) == 1
        got = dict(zip(im.axes, im.shape))
        for axis, n in want_shape.items():
            assert got[axis] == n, (axis, got, want_shape)
        sizes = im.metadata.pixel_sizes
        for axis in ("x", "y"):
            assert sizes[axis].unit == "micrometer" and sizes[axis].value == pytest.approx(dims[axis][3])
