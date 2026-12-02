"""The CZI port's model against micro-reader's Python reader (Workplan RP1, V-3 = a).

    python -I tools/czi_model_parity.py [--quick] <folder or file> [...]

For every CZI, with tiles="separate" and tiles="mosaic" (plates=True): the images
as each reader gives them (kind, index, name, own name, label, axes, shape, dtype,
levels with shape, zoom and origin, parts), the plate, the damage report,
metadata (pixel sizes, position, coordinate system, channels) and pixels: per
image and level, the whole level when it is small, else a few regions (corner,
middle, a tile edge) of the first and last plane. Prints what differs and a summary
with both readers' times. --quick: level 0 and the last level only.
"""
import os
import sys
import time
import warnings

import numpy as np

from micro_reader.backends import _czi_rust, czi

WHOLE_BYTES = 64 << 20
QUICK = "--quick" in sys.argv


def describe(image):
    out = {
        "kind": type(image).__name__.replace("_Rust", "_"),
        "index": dict(image.index), "name": image.name,
        "own": getattr(image, "_own_name", None), "label": getattr(image, "_label", None),
        "axes": image.axes, "shape": tuple(image.shape), "dtype": str(image.dtype),
        "attachment": bool(getattr(image, "_attachment", False)),
        "levels": [(tuple(lv.shape), getattr(lv, "zoom", None), getattr(lv, "_xy", None), dict(lv.index))
                   for lv in image.resolutions],
        "parts": [(tuple(p.shape), str(p.dtype), dict(p.index), getattr(p, "_channel_ids", None))
                  for p in image.parts] if image.is_ragged or len(image.parts) > 1 else [],
    }
    if out["kind"] == "_CziImage":
        out["kind"] = "image"
    return out


def metadata(image):
    m = image.metadata
    return {"pixel_sizes": m.pixel_sizes, "position": m.position, "system": m.coordinate_system,
            "channels": m.channels}


def regions(level):
    """The regions of *level* compared: (plane index, y slice, x slice)."""
    shape = level.shape
    ny, nx = shape[3], shape[4]
    planes = [(0, 0, 0), (shape[0] - 1, shape[1] - 1, shape[2] - 1)]
    if level.nbytes <= WHOLE_BYTES:
        return [None]
    out = []
    for p in planes:
        for (y0, x0) in [(0, 0), (ny // 2 - 256, nx // 2 - 256), (max(0, ny - 300), max(0, nx - 300))]:
            y0, x0 = max(0, y0), max(0, x0)
            out.append((p, slice(y0, min(ny, y0 + 512)), slice(x0, min(nx, x0 + 512))))
    return out


def read(level, r):
    if r is None:
        return level[...]
    (t, c, z), ys, xs = r
    return level[t, c, z, ys, xs]


def compare(path, tiles):
    diffs = []
    times = [0.0, 0.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = time.perf_counter()
        try:
            old = czi._CziFile(path, tiles, "base", True)
            old_err = None
        except Exception as exc:                        # noqa: BLE001 - compared
            old, old_err = None, f"{type(exc).__name__}: {exc}"
        times[0] += time.perf_counter() - t
        t = time.perf_counter()
        try:
            model = _czi_rust.open_model(path, tiles, True)
            if model is None:
                return "python only", [], times
            new = _czi_rust._RustCziFile(path, model, "base", True)
            new_err = None
        except Exception as exc:                        # noqa: BLE001
            new, new_err = None, f"{type(exc).__name__}: {exc}"
        times[1] += time.perf_counter() - t
    if old_err or new_err:
        if old_err and new_err and type(old_err) is type(new_err):
            return "both refuse", [old_err[:150], new_err[:150]], times
        return "one refuses", [f"python: {old_err}", f"rust: {new_err}"], times
    try:
        if len(old.images) != len(new.images):
            diffs.append(f"{len(old.images)} images vs {len(new.images)}")
        if (old.damage or {}) != (new.damage or {}):
            od = {k: v for k, v in (old.damage or {}).items() if k != "unresolved_keys"}
            if od != (new.damage or {}):
                diffs.append(f"damage {od} vs {new.damage}")
        op = [(p.row_names, p.column_names, [(w.row, w.column, w.name) for w in p.wells]) for p in old.plates]
        np_ = [(p.row_names, p.column_names, [(w.row, w.column, w.name) for w in p.wells]) for p in new.plates]
        if op != np_:
            diffs.append(f"plates {op} vs {np_}")
        for a, b in zip(old.images, new.images):
            da, db = describe(a), describe(b)
            for k in da:
                if da[k] != db[k]:
                    diffs.append(f"{a.name}: {k} {da[k]} vs {db[k]}")
            for part_a, part_b in zip(a.parts, b.parts):
                ma, mb = metadata(part_a), metadata(part_b)
                for k in ma:
                    if ma[k] != mb[k]:
                        diffs.append(f"{a.name} part: {k} {ma[k]} vs {mb[k]}")
            levels = list(zip(a.resolutions, b.resolutions))
            if QUICK and len(levels) > 2:
                levels = [levels[0], levels[-1]]
            for la, lb in levels:
                for r in regions(la):
                    t = time.perf_counter()
                    pa = read(la, r)
                    times[0] += time.perf_counter() - t
                    t = time.perf_counter()
                    pb = read(lb, r)
                    times[1] += time.perf_counter() - t
                    if pa.shape != pb.shape or not np.array_equal(pa, pb):
                        where = "whole level" if r is None else f"plane {r[0]} y {r[1].start}:{r[1].stop} x {r[2].start}:{r[2].stop}"
                        n = int((pa != pb).sum()) if pa.shape == pb.shape else -1
                        diffs.append(f"{a.name} level {la.level}: pixels differ ({where}; {n} values)")
            if len(diffs) > 8:
                break
    finally:
        old.close()
        new.close()
    return ("same" if not diffs else "differs"), diffs, times


def files(args):
    for a in args:
        if os.path.isdir(a):
            for root, _, names in os.walk(a):
                for n in sorted(names):
                    if n.lower().endswith(".czi"):
                        yield os.path.join(root, n)
        elif not a.startswith("--"):
            yield a


if __name__ == "__main__":
    counts, total = {}, [0.0, 0.0]
    for path in files(sys.argv[1:]):
        for tiles in ("separate", "mosaic"):
            status, diffs, times = compare(path, tiles)
            counts[status] = counts.get(status, 0) + 1
            total[0] += times[0]
            total[1] += times[1]
            if status not in ("same",):
                print(f"{status} [{tiles}]: {path}", flush=True)
                for d in diffs[:8]:
                    print(f"    {d}", flush=True)
    print(f"{sum(counts.values())} file x tiles: {counts}; Python {total[0]:.1f} s, Rust {total[1]:.1f} s")
