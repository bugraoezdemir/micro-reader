"""The VSI port's ETS reader against the Python one (Workplan RP4, V-3 = a).

    python -I tools/ets_parity.py <folder or file> [...]

Per ETS file: backends/_ets.py's EtsFile (header fields, background, pyramid,
dtype, every tile's offset and size, the largest coordinates, levels) against
micro_reader_core.ets_file. Prints what differs and a summary.
"""
import collections
import os
import sys
import time

import micro_reader_core as core
from micro_reader.backends import _ets


def python_side(path):
    e = _ets.EtsFile(path)
    try:
        return {"version": e.version, "ndim": e.ndim, "components": e.components, "color_space": e.color_space,
                "compression": e.compression, "quality": e.quality, "tile": tuple(e.tile),
                "background": list(e.background), "pyramid": e.pyramid, "dtype": e.dtype.str.lstrip("|"),
                "tiles": {tuple(k): tuple(v) for k, v in e.tiles.items()}, "top": list(e.top),
                "levels": e.levels, "extra_dims": e.extra_dims}
    finally:
        e.close()


def rust_side(path):
    d = core.ets_file(path)
    d["tile"] = tuple(d["tile"])
    d["tiles"] = {tuple(k): tuple(v) for k, v in d["tiles"].items()}
    d["dtype"] = d["dtype"].lstrip("|")
    return d


def compare(path):
    t = time.perf_counter()
    try:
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
            return "both refuse", [], tp, tr
        return "one refuses", [f"python: {str(py)[:100]}", f"rust: {str(rs)[:100]}"], tp, tr
    diffs = [f"{k}: {str(py[k])[:80]} vs {str(rs.get(k))[:80]}" for k in py if py[k] != rs.get(k)]
    return ("same" if not diffs else "differs"), diffs, tp, tr


def files(args):
    for a in args:
        if os.path.isdir(a):
            for root, _, names in os.walk(a):
                for n in sorted(names):
                    if n.lower().endswith(".ets"):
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
