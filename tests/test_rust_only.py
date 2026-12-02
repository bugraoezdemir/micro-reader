"""The Python backends only bind the Rust models (Workplan MR56, "Done when"): with every
format switch on Rust, no backend parses, plans or decides with a parsing library.

- No micro_reader module imports tifffile or h5py at module level: they are reached only
  by the Python route, the reference the tests compare against.
- Files of every format the tests can write, opened with every switch on Rust (their
  metadata, a block of pixels, their folder grouped), make no call into ElementTree,
  struct, zlib, gzip, h5py or tifffile from micro_reader's code; micro_reader cannot
  import tifffile or h5py there at all (tests/_rust_only_driver.py, run in a process of
  its own so the tracing is in place before micro_reader is imported).
"""
import ast
import json
import os
import subprocess
import sys

import pytest

PACKAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python", "src", "micro_reader")
DRIVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_rust_only_driver.py")
#: the formats the driver writes (a writer missing its library is left out, said below)
FORMATS = {"tiff", "czi", "dm", "ilastik", "luxendo", "fiji-hdf5", "bdv", "ims", "ics", "lif", "nd2", "ndtiff",
           "oif", "oir", "raster", "vsi", "metamorph", "stk", "micromanager", "ndpis"}


def _module_level_imports(path):
    tree = ast.parse(open(path, encoding="utf-8").read(), path)
    for node in tree.body:                             # module level only, not in functions
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module
        elif isinstance(node, ast.Try):                # try: import x / except ImportError
            for inner in node.body:
                if isinstance(inner, ast.Import):
                    yield from (a.name for a in inner.names)
                elif isinstance(inner, ast.ImportFrom) and inner.level == 0 and inner.module:
                    yield inner.module


def test_no_module_imports_tifffile_or_h5py_at_module_level():
    found = []
    for dp, _dn, fn in os.walk(PACKAGE):
        for f in fn:
            if f.endswith(".py"):
                path = os.path.join(dp, f)
                for name in _module_level_imports(path):
                    if name.split(".")[0] in ("tifffile", "h5py"):
                        found.append(f"{os.path.relpath(path, PACKAGE)}: {name}")
    assert not found, found


def test_the_rust_routes_parse_nothing_in_python():
    pytest.importorskip("micro_reader_core")
    env = {k: v for k, v in os.environ.items() if not k.startswith("MICRO_READER_")}
    run = subprocess.run([sys.executable, DRIVER], capture_output=True, text=True, env=env, timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    out = json.loads(run.stdout.strip().splitlines()[-1])
    unwritten = [(n, e) for n, e in out["failed"] if e.startswith("write: ") and "ModuleNotFoundError" in e]
    unread = [(n, e) for n, e in out["failed"] if (n, e) not in unwritten]
    assert not unread, unread
    assert not out["hits"], out["hits"]
    # every format the tests can write here was read (a missing writer library is said)
    assert set(out["written"]) | {n for n, _e in unwritten} == FORMATS, out
    if unwritten:
        pytest.skip(f"not written here (writer libraries missing): {unwritten}")
