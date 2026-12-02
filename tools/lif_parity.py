"""The Leica port's stage 1 against the Python reader (Workplan RP3, V-3 = a).

    python -I tools/lif_parity.py <folder or file> [...]

Per Leica file (LIF, LOF, LIFEXT, XLIF, XLEF, XLCF): the images found (with the
files referenced), each one's name, memory block (file, offset and size, or the
frames of an XLIF) and sample layout, from micro_reader_core.lif_structure (Rust)
and backends/lif.py's ``_LifFile._collect`` and ``_Layout`` (Python). Prints what
differs and a summary with both readers' times.
"""
import collections
import os
import sys
import time
import warnings

import micro_reader_core as core
from micro_reader import _parts
from micro_reader.backends import lif

SUFFIXES = (".lif", ".lof", ".lifext", ".xlif", ".xlef", ".xlcf")


def norm(p):
    return os.path.normcase(os.path.abspath(p))


def python_side(path):
    f = lif._LifFile.__new__(lif._LifFile)
    f.path, f._handles, f._tiffs, f._lofs, f._sources, f.format = path, _parts.Handles(), [], {}, [], None
    try:
        entries = f._collect(path, frozenset())
        out = []
        for name, element, block, where in entries:
            if isinstance(block, lif._FileBlock):
                b = ("file", norm(block.handles.path), block.offset, block.size)
            else:
                b = ("frames", [(norm(p), o, n) for p, o, n in block.frames], block.size)
            try:
                lay = lif._Layout(element, where, block.by_tags)
                layout = {"dtype": lay.dtype.str if lay.dtype.itemsize > 1 else lay.dtype.str[1:],
                          "size": dict(lay.size), "stride": dict(lay.stride), "samples": lay.samples,
                          "sample_offsets": list(lay.sample_offsets),
                          "channel_offsets": list(lay.channel_offsets), "extent": lay.extent()}
            except Exception as exc:                        # noqa: BLE001
                layout = ("error", type(exc).__name__)
            out.append({"name": name, "where": where, "block": b, "layout": layout})
        return {"format": f.format, "sources": [norm(p) for p in f._sources], "entries": out}
    finally:
        f._close_files()


def rust_side(path):
    d = core.lif_structure(path)
    out = []
    for e in d["entries"]:
        b = e["block"]
        b = ("file", norm(b[1]), b[2], b[3]) if b[0] == "file" else ("frames", [(norm(p), o, n) for p, o, n in b[1]], b[2])
        lay = e["layout"]
        if isinstance(lay, tuple):
            lay = ("error", {"unsupported": "UnsupportedFormatError", "malformed": "CorruptFileError"}.get(lay[1], lay[1]))
        out.append({"name": e["name"], "where": e["where"], "block": b, "layout": lay})
    return {"format": d["format"], "sources": [norm(p) for p in d["sources"]], "entries": out}


def compare(path):
    t = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            py = python_side(path)
    except Exception as exc:                                # noqa: BLE001
        py = f"{type(exc).__name__}: {exc}"
    tp = time.perf_counter() - t
    t = time.perf_counter()
    try:
        rs = rust_side(path)
    except Exception as exc:                                # noqa: BLE001
        rs = f"{type(exc).__name__}: {exc}"
    tr = time.perf_counter() - t
    if isinstance(py, str) or isinstance(rs, str):
        if isinstance(py, str) and isinstance(rs, str):
            return "both refuse", [f"python: {py[:110]}", f"rust: {rs[:110]}"], tp, tr
        return "one refuses", [f"python: {str(py)[:110]}", f"rust: {str(rs)[:110]}"], tp, tr
    diffs = []
    for k in ("format", "sources"):
        if py[k] != rs[k]:
            diffs.append(f"{k}: {str(py[k])[:100]} vs {str(rs[k])[:100]}")
    if len(py["entries"]) != len(rs["entries"]):
        diffs.append(f"{len(py['entries'])} images vs {len(rs['entries'])}")
    for k, (a, b) in enumerate(zip(py["entries"], rs["entries"])):
        for key in a:
            if a[key] != b[key]:
                diffs.append(f"image {k} {key}: {str(a[key])[:110]} vs {str(b[key])[:110]}")
    return ("same" if not diffs else "differs"), diffs, tp, tr


def files(args):
    for a in args:
        if os.path.isdir(a):
            for root, _, names in os.walk(a):
                for n in sorted(names):
                    if n.lower().endswith(SUFFIXES) and not lif._settings_file(n):
                        yield os.path.join(root, n)
        else:
            yield a


if __name__ == "__main__":
    counts = collections.Counter()
    tp_all = tr_all = 0.0
    for path in files(sys.argv[1:]):
        status, diffs, tp, tr = compare(path)
        counts[status] += 1
        tp_all += tp
        tr_all += tr
        if status != "same":
            print(f"{status}: {path}", flush=True)
            for d in diffs[:5]:
                print(f"    {d}", flush=True)
    print(f"{sum(counts.values())} files: {dict(counts)}; Python {tp_all:.1f} s, Rust {tr_all:.1f} s")
