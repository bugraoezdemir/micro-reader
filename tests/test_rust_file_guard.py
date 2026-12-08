"""On the Rust route (``MICRO_READER_FILE=rust``) micro-reader is Rust (Workplan MR38,
the full port of 2026-12-04): File, Image, open, group_files, read_many, the settings,
the data classes, the errors and numpy's index rules all come from micro-reader-core.
Importing micro_reader, opening files, reading their metadata and pixels, their outline,
selection, collection and coordinate systems, grouping a folder and ``read_many`` load no
Python module of micro_reader but the package itself, its version and the import guard.

Run in a process of its own (the route is chosen when micro_reader is imported). Any
other ``micro_reader`` module -- ``_metadata``, ``_spatial``, ``_plate``, ``_types``,
``_errors``, ``_index``, ``_base``, ``_registry``, ``_groups``, a backend -- fails the
test.
"""
import json
import os
import subprocess
import sys

import pytest

try:
    import micro_reader_core as _core
except ImportError:                     # not installed: there is no Rust route
    _core = None

#: the modules the Rust route may load: the package, its version and the two import guards
#: (which refuse an old eubi-bridge, and a micro-reader-core of another line, before anything
#: else loads)
ALLOWED = {"micro_reader", "micro_reader._version", "micro_reader._eubi_guard",
           "micro_reader._core_guard"}

DRIVER = r'''
import json, os, sys, tempfile
import numpy as np
import tifffile

folder = tempfile.mkdtemp()
plain = os.path.join(folder, "plain.tif")
tifffile.imwrite(plain, np.arange(3 * 64 * 48, dtype=np.uint16).reshape(3, 64, 48))
ome = os.path.join(folder, "rgb.ome.tif")
tifffile.imwrite(ome, np.zeros((2, 32, 40, 3), np.uint8), photometric="rgb",
                 metadata={"axes": "ZYXS"})
pyramid = os.path.join(folder, "pyramid.ome.tif")
with tifffile.TiffWriter(pyramid) as w:
    data = np.arange(256 * 256, dtype=np.uint8).reshape(256, 256)
    w.write(data, subifds=1, tile=(64, 64), metadata={"axes": "YX"})
    w.write(data[::2, ::2], subfiletype=1, tile=(64, 64))

import micro_reader
assert micro_reader.FILE_ROUTE == "rust", micro_reader.FILE_ROUTE
for path in (plain, ome, pyramid):
    for resolutions in ("base", "all"):
        with micro_reader.open(path, resolutions=resolutions) as f:
            repr(f), f.outline(), f.index_range, f.indices, f.collection
            f.coordinate_systems, f.coordinate_transformations
            f.select(series=0)
            for im in f.images:
                im.metadata
                im[(0,) * (im.ndim - 2)]
                im[..., ::2, ::3]
                [lv.metadata for lv in im.resolutions]
                im.parts, im.as_axes("native").metadata, im.squeeze()
                out = np.empty(im.shape[-2:], im.dtype)
                micro_reader.read_many([(im, (0,) * (im.ndim - 2), out)])
    with micro_reader.open(path, axes="native", samples="keep") as f:
        f.images[0][...]
micro_reader.group_files(folder)
print(json.dumps(sorted(m for m in sys.modules if m == "micro_reader" or m.startswith("micro_reader."))))
'''


@pytest.mark.skipif(_core is None or not hasattr(_core, "reader_open"),
                    reason="micro-reader-core without the reader crate (reader_open)")
def test_rust_route_loads_no_python_reader_module():
    pytest.importorskip("tifffile")             # the driver writes its files with it
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python", "src")
    env = dict(os.environ, MICRO_READER_FILE="rust",
               PYTHONPATH=os.pathsep.join([src] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    run = subprocess.run([sys.executable, "-c", DRIVER], env=env, capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.abspath(__file__)), timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    loaded = set(json.loads(run.stdout.strip().splitlines()[-1]))
    assert not loaded - ALLOWED, f"the Rust route loaded {sorted(loaded - ALLOWED)}"
