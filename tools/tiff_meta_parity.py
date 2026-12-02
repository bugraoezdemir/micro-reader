"""The TIFF port's stage 3b against tifffile (Workplan MR25, V-3 = a): file metadata.

    python -I tools/tiff_meta_parity.py [--per-folder N] <folder or file> [...]

Per file, every `TiffFile.<kind>_metadata` the Rust port reads (micro_reader_core.
tiff_metadata) against tifffile's: the same keys in the same order, the same values
(arrays by shape, kind and values; NaN equal to NaN).
"""
import collections
import datetime
import logging
import os
import sys
import warnings

import micro_reader_core as core
import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiff_parity import files                       # noqa: E402

logging.getLogger("tifffile").setLevel(logging.CRITICAL)
warnings.simplefilter("ignore")
KINDS = ("stk", "imagej", "lsm", "micromanager", "scanimage", "metaseries")
#: sub-records not ported yet, left out of the comparison
SKIP = {"lsm": ("ScanInformation", "EventList", "InputLut", "OutputLut")}


def plain(v):
    """tifffile's value in the binding's terms."""
    if isinstance(v, np.ndarray):
        kind = v.dtype.kind
        if kind == "M":
            vals = [None if x is None else x for x in v.astype("datetime64[us]").tolist()]
        else:
            vals = [plain(x) for x in v.reshape(-1).tolist()]
        kind = {"b": "u", "c": "f"}.get(kind, kind)
        return ("__ndarray__", kind, list(v.shape), vals)
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(plain(x) for x in v)
    if isinstance(v, np.generic):
        return v.item()
    return v


def norm(v):
    """The binding's value with arrays' values in their kind (u and i as int)."""
    if isinstance(v, tuple) and v[:1] == ("__ndarray__",):
        _, kind, shape, vals = v
        return ("__ndarray__", {"i": "u"}.get(kind, kind), list(shape), [norm(x) for x in vals])
    if isinstance(v, dict):
        return {k: norm(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(norm(x) for x in v)
    return v


def same(a, b, where, out):
    if isinstance(a, tuple) and a[:1] == ("__ndarray__",):
        a = ("__ndarray__", {"i": "u"}.get(a[1], a[1]), a[2], a[3])
    if isinstance(a, float) and isinstance(b, float):
        if not (a == b or (a != a and b != b)):
            out.append(f"{where}: {a!r} vs {b!r}")
        return
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            out.append(f"{where}: keys {list(a)[:12]} vs {list(b)[:12]}")
        for k in a:
            if k in b:
                same(a[k], b[k], f"{where}.{k}", out)
        return
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            out.append(f"{where}: {repr(a)[:90]} vs {repr(b)[:90]}")
            return
        for k, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{k}]", out)
        return
    if type(a) is not type(b) or a != b:
        out.append(f"{where}: {repr(a)[:90]} vs {repr(b)[:90]}")


def compare(path):
    def get(tif, k):
        try:
            return plain(getattr(tif, f"{k}_metadata"))
        except Exception:                                   # noqa: BLE001 - tifffile raises: None
            return None
    try:
        with tifffile.TiffFile(path) as tif:
            py = {k: get(tif, k) for k in KINDS}
            for k, keys in SKIP.items():
                if isinstance(py.get(k), dict):
                    py[k] = {a: b for a, b in py[k].items() if a not in keys}
    except Exception as exc:                                # noqa: BLE001
        return "tifffile fails", [str(exc)[:100]]
    try:
        rs = {k: norm(v) for k, v in core.tiff_metadata(path).items() if k in KINDS}
    except Exception as exc:                                # noqa: BLE001
        return "rust fails", [str(exc)[:100]]
    diffs = []
    for k in KINDS:
        same(py[k], rs.get(k), k, diffs)
    found = [k for k in KINDS if py[k] is not None]
    return ("same " + "+".join(found) if not diffs else "differs"), diffs


if __name__ == "__main__":
    args = sys.argv[1:]
    per = int(args[args.index("--per-folder") + 1]) if "--per-folder" in args else 0
    counts = collections.Counter()
    for path in files(args, per):
        status, diffs = compare(path)
        counts[status] += 1
        if not status.startswith("same"):
            print(f"{status}: {path}", flush=True)
            for d in diffs[:6]:
                print(f"    {d}", flush=True)
    print(dict(counts))
