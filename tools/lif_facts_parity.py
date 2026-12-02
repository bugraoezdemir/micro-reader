"""The Leica port's stage 3 against the Python reader (Workplan RP3, V-3 = a).

    python -I tools/lif_facts_parity.py <folder or file> [...]

Per Leica file (LIF, LOF, LIFEXT, XLIF, XLEF, XLCF) and image: what the metadata reads
of the image's XML element (``_lif_metadata.facts``, taken with ElementTree on the
Python route and by ``micro_reader_core.LifModel.facts`` on the Rust route) and the
sample layout (``_Layout``: dtype, sizes, strides, samples, offsets). Prints what
differs and a summary with both routes' open times.
"""
import collections
import os
import sys
import time
import warnings

import micro_reader

EXT = (".lif", ".lof", ".lifext", ".xlif", ".xlef", ".xlcf")


def layout(lay):
    return (str(lay.dtype), dict(lay.size), dict(lay.stride), lay.samples, list(lay.sample_offsets),
            list(lay.channel_offsets), list(lay.axes))


def side(path, mode):
    os.environ["MICRO_READER_LIF"] = mode
    t = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            with micro_reader.open(path, plates=False) as f:
                out = []
                for im in f.images:
                    src = getattr(im, "source", im)
                    parts = [t[0] for t in getattr(src, "_tiles", [])] or [src]
                    for p in parts:
                        out.append((p.name, p._facts.get(), layout(p._layout)))
        except Exception as exc:                        # noqa: BLE001 - compared as text
            out = f"{type(exc).__name__}: {exc}"
    return out, time.perf_counter() - t


def main(paths):
    files = []
    for root in paths:
        if os.path.isfile(root):
            files.append(root)
        for d, _, names in os.walk(root):
            files += [os.path.join(d, n) for n in names if n.lower().endswith(EXT)]
    count = collections.Counter()
    times = [0.0, 0.0]
    for path in sorted(files):
        py, tp = side(path, "python")
        rs, tr = side(path, "rust")
        times[0] += tp
        times[1] += tr
        if py == rs:
            count["identical"] += 1
            continue
        count["differ"] += 1
        print("DIFFER", path)
        if isinstance(py, list) and isinstance(rs, list) and len(py) == len(rs):
            for a, b in zip(py, rs):
                if a != b:
                    for k in range(3):
                        if a[k] != b[k]:
                            print("   py:", str(a[k])[:500], "\n   rs:", str(b[k])[:500])
                    break
        else:
            print("   py:", str(py)[:300], "\n   rs:", str(rs)[:300])
    print(dict(count), f"python {times[0]:.2f} s, rust {times[1]:.2f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
