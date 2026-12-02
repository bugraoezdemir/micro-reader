"""The TIFF port's stage 2b against tifffile (Workplan MR25, V-3 = a): the series.

    python -I tools/tiff_series_parity.py [--per-folder N] <folder or file> [...]

Per file: the kind of series tifffile reads (the first series' kind) against the
Rust dispatch; for the kinds the port has (uniform, generic), every series: kind,
shape, axes, dtype, the IFD offsets of its pages, and its levels. Prints what
differs and a summary per kind.
"""
import collections
import logging
import os
import sys

import micro_reader_core as core
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiff_parity import files                       # noqa: E402

logging.getLogger("tifffile").setLevel(logging.CRITICAL)
PORTED = ("uniform", "generic", "imagej", "shaped", "ndtiff", "ome", "scanimage", "stk", "lsm", "mmstack",
          "ndpi", "svs", "qpi", "scn", "bif", "philips")


def describe(s):
    pages = [p.offset if p is not None else None for p in s.pages]
    d = {"kind": s.kind, "name": s.name, "shape": [int(x) for x in s.shape], "axes": s.axes, "dtype": str(s.dtype),
         "pages": pages, "levels": [describe(level) for level in s.levels[1:]]}
    if s.kind in ("ome", "mmstack"):
        d["files"] = [None if p is None else os.path.basename(p.parent.filehandle.name) for p in s.pages]
    if s.kind == "ndtiff":
        d["frames"] = [None if p is None else (os.path.basename(p.parent.filehandle.name), int(p.dataoffsets[0]))
                       for p in s.pages]
    return d


def rust(d, path):
    out = {"kind": d["kind"], "name": d["name"], "shape": list(d["shape"]), "axes": d["axes"], "dtype": d["dtype"],
           "pages": list(d["pages"]), "levels": [rust(level, path) for level in d["levels"]]}
    if d["kind"] in ("ome", "mmstack"):
        own = os.path.basename(path)
        out["files"] = ([None if f is None else os.path.basename(f[0]) for f in d["frames"]] if d["frames"]
                        else [None if p is None else own for p in d["pages"]])
    if d["kind"] == "ndtiff":
        out["frames"] = [None if f is None else tuple(f) for f in d["frames"]]
    return out


def compare(path):
    try:
        with tifffile.TiffFile(path) as tif:
            py = [describe(s) for s in tif.series]
    except Exception as exc:                            # noqa: BLE001
        py = f"{type(exc).__name__}: {exc}"
    try:
        kind, rs = core.tiff_series(path)
    except Exception as exc:                            # noqa: BLE001
        kind, rs = f"error: {exc}", None
    if isinstance(py, str):
        return "tifffile fails", kind, [py[:120]]
    pk = py[0]["kind"] if py else None
    if pk != kind:
        return "kind differs", kind, [f"tifffile {pk} vs rust {kind}"]
    if kind not in PORTED:
        return "not ported", kind, []
    rs = [rust(d, path) for d in (rs or [])]
    diffs = []
    if len(py) != len(rs):
        diffs.append(f"{len(py)} series vs {len(rs)}")
    for k, (a, b) in enumerate(zip(py, rs)):
        for key in a:
            if a[key] != b[key]:
                va, vb = a[key], b[key]
                if key in ("pages", "frames", "files"):
                    va, vb = f"{len(va)} pages", f"{len(vb)} pages"
                diffs.append(f"series {k}: {key} {va} vs {vb}")
    return ("same" if not diffs else "differs"), kind, diffs


if __name__ == "__main__":
    per = int(sys.argv[sys.argv.index("--per-folder") + 1]) if "--per-folder" in sys.argv else 0
    counts = collections.Counter()
    for path in files(sys.argv[1:], per):
        status, kind, diffs = compare(path)
        counts[(status, kind)] += 1
        if status in ("differs", "kind differs"):
            print(f"{status} [{kind}]: {path}", flush=True)
            for d in diffs[:5]:
                print(f"    {d}", flush=True)
    for (status, kind), n in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"{n:6} {status:14} {kind}")
