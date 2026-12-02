"""The OIR port's stage 1 against the Python reader (Workplan RP4, V-3 = a).

    python -I tools/oir_parity.py <folder or file> [...]

Per OIR file and each of its continuation files: backends/oir.py's `_scan` (pixel
block pairs, frame-properties XML, lsmimage XML, lookup-table colours) and
`_continuations` against micro_reader_core.oir_scan and oir_continuations. Prints
what differs and a summary with both readers' times.
"""
import collections
import os
import sys
import time
import warnings

import micro_reader_core as core
from micro_reader.backends import oir


def norm(p):
    return os.path.normcase(os.path.abspath(p))


def compare(path):
    diffs = []
    t = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            conts = oir._continuations(path)
        py = [oir._scan(p, k) for k, p in enumerate([path] + conts)]
        py = [(list(a), list(b), list(c), dict(d)) for a, b, c, d in py]
    except Exception as exc:                                # noqa: BLE001
        py, conts = f"{type(exc).__name__}: {exc}", None
    tp = time.perf_counter() - t
    t = time.perf_counter()
    try:
        rc, _missing = core.oir_continuations(path)
        rs = [core.oir_scan(p, k) for k, p in enumerate([path] + rc)]
        rs = [(list(a), list(b), list(c), {g: tuple(v) for g, v in d}) for a, b, c, d in rs]
    except Exception as exc:                                # noqa: BLE001
        rs, rc = f"{type(exc).__name__}: {exc}", None
    tr = time.perf_counter() - t
    if isinstance(py, str) or isinstance(rs, str):
        if isinstance(py, str) and isinstance(rs, str):
            return "both refuse", [], tp, tr
        return "one refuses", [f"python: {str(py)[:100]}", f"rust: {str(rs)[:100]}"], tp, tr
    if [norm(p) for p in conts] != [norm(p) for p in rc]:
        diffs.append(f"continuations: {conts} vs {rc}")
    for k, (a, b) in enumerate(zip(py, rs)):
        for name, x, y in zip(("pairs", "frames", "lsm", "luts"), a, b):
            if x != y:
                diffs.append(f"file {k} {name}: {len(x)} vs {len(y)}" if len(x) != len(y) else f"file {k} {name} differ")
    return ("same" if not diffs else "differs"), diffs, tp, tr


def files(args):
    for a in args:
        if os.path.isdir(a):
            for root, _, names in os.walk(a):
                for n in sorted(names):
                    if n.lower().endswith(".oir"):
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
