"""The ND2 port's metadata against the Python backend (Workplan RP2, V-3 = a).

    python -I tools/nd2_meta_parity.py <folder or file> [...]

Per ND2 file (version 2 and 3) and XY position: the image metadata (pixel sizes,
channels, position, coordinate system, warnings), whether the file is placed, the
XY points' names, the stored RGB sample order and the frame interval, from
backends/_nd2_rust.py (Rust) and backends/nd2.py with _nd2_metadata.py (Python).
Prints what differs, where the Rust side declined (the Python code then runs), and
a summary with both sides' times.
"""
import collections
import os
import sys
import time
import warnings

from micro_reader.backends import _nd2_rust as R
from micro_reader.backends import nd2 as N
from micro_reader.backends import _nd2_legacy as L


def side(cls, image_cls, path, declined):
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            p = cls(path)
        except Exception as exc:                       # noqa: BLE001 - compared as text
            return ("error", type(exc).__name__, str(exc)), time.perf_counter() - t0
        out = {"order": p.sample_order, "placed": p.placed(), "names": p.point_names(),
               "steps": [p.time_step(k) for k in range(p.size("P"))], "images": []}
        if cls is R.RustNd2Parser:
            if p._model.placed() is None or p._model.point_names() is None:
                declined.append(path)
        for k in range(p.size("P")):
            im = image_cls(p, k)
            if cls is R.RustNd2Parser:
                shape = dict(zip(im.axes, im.shape))
                if p._model.metadata(k, shape.get("c", 1), shape["y"], shape["x"], p.time_step(k)) is None:
                    declined.append(path)
            try:
                out["images"].append(repr(im._read_metadata()))
            except Exception as exc:                   # noqa: BLE001
                out["images"].append(("error", type(exc).__name__, str(exc)))
        p.handles.close()
    out["warnings"] = sorted({str(w.message) for w in caught})
    return out, time.perf_counter() - t0


def main(paths):
    files = []
    for root in paths:
        if os.path.isfile(root):
            files.append(root)
        for d, _, names in os.walk(root):
            files += [os.path.join(d, n) for n in names if n.lower().endswith(".nd2")]
    count = collections.Counter()
    times = [0.0, 0.0]
    declined = []
    for path in sorted(files):
        with open(path, "rb") as fh:
            if L.is_legacy(fh.read(12)):
                count["legacy"] += 1
                continue
        py, tp = side(N.Nd2Parser, N._Nd2Image, path, [])
        rs, tr = side(R.RustNd2Parser, R.RustNd2Image, path, declined)
        times[0] += tp
        times[1] += tr
        if py == rs:
            count["identical"] += 1
        else:
            count["differ"] += 1
            print("DIFFER", path)
            if isinstance(py, dict) and isinstance(rs, dict):
                for k in py:
                    if py[k] != rs[k]:
                        print("  ", k, "\n     py:", str(py[k])[:600], "\n     rs:", str(rs[k])[:600])
            else:
                print("   py:", str(py)[:300], "\n   rs:", str(rs)[:300])
    print(dict(count), "declined (Python ran):", len(set(declined)),
          f"python {times[0]:.2f} s, rust {times[1]:.2f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
