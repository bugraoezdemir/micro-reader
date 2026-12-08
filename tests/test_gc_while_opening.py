"""Opening a file while the garbage collector runs on almost every allocation.

On Python 3.11, a File or Image with an instance ``__dict__`` slot crashed the collector
(an access violation in "Garbage-collecting") during ``open``: CPython 3.11 makes such a
dict inside ``object.__new__``, and a collection could run there. Neither class has the
slot now; File keeps its attributes in a dict of its own. The test runs in a fresh
process, so a crash fails it instead of ending the whole run.
"""
import subprocess
import sys

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

_SCRIPT = r"""
import gc, sys
import micro_reader
path = sys.argv[1]
micro_reader.open(path).close()   # the imports and caches first
gc.collect()
gc.set_threshold(1, 1, 1)
held = []
for i in range(6):
    f = micro_reader.open(path)
    f.note = [i, {"file": f}]     # a cycle through the file's own attributes
    for image in f.images:
        image.shape
    held.append(f)
assert held[-1].note[0] == 5 and "note" in vars(held[-1])
for f in held:
    f.close()
del held, f
gc.collect()
print("ok")
"""


def test_opening_survives_a_collection_at_every_allocation(tmp_path):
    path = str(tmp_path / "series.ome.tif")
    with tifffile.TiffWriter(path, ome=True) as tw:
        for k in range(24):
            tw.write(np.full((8, 8), k, "u2"), metadata={"axes": "YX"})
    run = subprocess.run([sys.executable, "-X", "faulthandler", "-c", _SCRIPT, path],
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().endswith("ok")


def test_a_file_keeps_attributes_and_an_image_refuses_them(tmp_path):
    import micro_reader
    path = str(tmp_path / "one.ome.tif")
    tifffile.imwrite(path, np.zeros((8, 8), "u2"), ome=True)
    with micro_reader.open(path) as f:
        assert vars(f)["path"] == f.path and "images" in dir(f)
        f.note = 1
        assert f.note == 1 and vars(f)["note"] == 1
        del f.note
        assert not hasattr(f, "note")
        with pytest.raises(AttributeError):
            del f.note
        if micro_reader.FILE_ROUTE == "rust":
            with pytest.raises(AttributeError):
                f.images[0].note = 1
