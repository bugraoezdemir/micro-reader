"""The speed session (Workplan MR48): every route switch, the Python route against the
Rust route, on the local real-data samples.

    python -I tools/route_speed.py --plan                  # the files, the runs, an estimate
    python -I tools/route_speed.py --calibrate             # one file per family, one round: the estimate measured
    python -I tools/route_speed.py [--out DIR] [--only FAMILY,...] [--budget-mb 256] [--rounds 2] [--per-family 30]

Each file is opened twice per round, each time in a fresh process: with every switch on
Python (``MICRO_READER_<FMT>=python``: today's default stack, the Python readers of CZI,
ND2 and LIF included) and with every switch on Rust (the stack the speed session decides
on). Per run: the open time; the memory the open file takes (RSS after open minus RSS
after the import); whether the file and its images are freed after close (weak
references); and region reads up to a budget per file -- full-plane slabs and
16 x 512 x 512 blocks at the start, middle and end of each image (a small image read
whole) -- with their time and a checksum of the pixels, compared between the routes.
Two rounds, the routes' order swapped in the second, so each route runs once with the
file cached by the other; the faster of each route's two counts.

Results: ``<out>/runs.jsonl`` (one line per run; a run already there is not repeated:
an interrupted night resumes) and ``<out>/summary.md`` (per family: medians of the
Rust / Python ratios, the leaks, the checksum differences).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

#: the samples: MICROSCOPY_DATA when set (the cluster: the /g share, or a node-local copy)
DATA = os.environ.get("MICROSCOPY_DATA") or os.path.expanduser("~/Desktop/data/microscopy")
HERE = os.path.dirname(os.path.abspath(__file__))

#: every switch the routes flip (formats whose Rust route is the default included)
SWITCHES = ("OIR", "VSI", "OIF", "HARMONY", "INCELL", "CELLOMICS", "METAXPRESS", "JDCE", "CV7000", "FLEX",
            "COMPANION", "SCANR", "MRC", "DV", "KLB", "NDPIS", "ICS", "RASTER", "METAMORPH", "MICROMANAGER",
            "BDV", "HDF5", "TIFF", "CZI", "ND2", "LIF")


def _tiff_suffixes():
    sys.path.insert(0, HERE)
    from tiff_parity import SUFFIXES
    return SUFFIXES


#: the families: their sample folders, which files open them, how many per folder
FAMILIES = [
    ("tiff", ["formats/tiff", "formats/lsm"], {"ext": "TIFF"}, 3),
    ("czi", ["formats/czi", "plates/czi"], {"ext": (".czi",)}, 3),
    ("nd2", ["formats/nd2", "plates/nd2"], {"ext": (".nd2",)}, 3),
    ("lif", ["formats/lif"], {"ext": (".lif", ".lof", ".xlef", ".xlif")}, 3),
    ("oir", ["formats/oir"], {"ext": (".oir",)}, 3),
    ("vsi", ["formats/vsi"], {"ext": (".vsi",)}, 3),
    ("oif", ["formats/oib-oif"], {"ext": (".oif", ".oib")}, 3),
    ("harmony", ["plates/harmony", "plates/columbus"], {"ext": (".xml",), "head": b"EvaluationInputData"}, 2),
    ("incell", ["plates/incell"], {"ext": (".xdce",)}, 2),
    ("cellomics", ["plates/cellomics"], {"ext": (".c01",)}, 1),
    ("metaxpress", ["plates/metaxpress"], {"ext": (".htd",)}, 2),
    ("jdce", ["plates/imagexpress-jdce"], {"ext": (".jdce",)}, 2),
    ("cv7000", ["plates/cv7000"], {"ext": (".wpi", ".mlf", ".mrf"), "head": b"yokogawa.co.jp/BTS"}, 1),
    ("flex", ["plates/flex"], {"ext": (".flex",)}, 1),
    ("companion", ["formats/companion", "plates/companion", "plates/ome-tiff"],
     {"ext": (".companion.ome", ".ome", ".ome.xml"), "head": b"<OME"}, 2),
    ("scanr", ["plates/scanr"], {"name": "experiment_descriptor.xml"}, 1),
    ("mrc", ["formats/mrc"], {"ext": (".mrc", ".map")}, 3),
    ("dv", ["formats/dv"], {"ext": (".dv", ".r3d", ".r3d_d3d")}, 3),
    ("klb", ["formats/klb"], {"ext": (".klb",)}, 3),
    ("ndpis", ["formats/tiff/slides"], {"ext": (".ndpis",)}, 2),
    ("ics", ["formats/ics"], {"ext": (".ics",)}, 2),
    ("raster", ["formats/raster", "formats/lif"], {"ext": (".png", ".jpg", ".jpeg", ".bmp")}, 2),
    ("metamorph", ["formats/metamorph"], {"ext": (".nd",)}, 2),
    ("micromanager", ["formats/tiff/micromanager"], {"name": "metadata.txt"}, 1),
    ("bdv", ["formats/h5/bdv", "formats/h5/luxendo"], {"ext": (".xml",), "head": b"<SpimData"}, 2),
    ("hdf5", ["formats/h5", "formats/ims"], {"ext": (".h5", ".hdf5", ".ims")}, 2),
]


def candidates(family) -> list:
    """The family's sample files, in folder order, at most its number per folder."""
    name, roots, rule, per_folder = family
    exts = _tiff_suffixes() if rule.get("ext") == "TIFF" else rule.get("ext")
    out = []
    for root in roots:
        top = os.path.join(DATA, root)
        for folder, dirs, files in os.walk(top):
            dirs.sort()
            chosen = []
            for f in sorted(files):
                lower = f.lower()
                if "name" in rule and lower != rule["name"]:
                    continue
                if exts and not lower.endswith(exts):
                    continue
                if "head" in rule:
                    try:
                        with open(os.path.join(folder, f), "rb") as fh:
                            if rule["head"] not in fh.read(4096):
                                continue
                    except OSError:
                        continue
                chosen.append(os.path.join(folder, f))
            out.extend(chosen[:per_folder])
    return out


def environment(route: str) -> dict:
    env = dict(os.environ)
    for s in SWITCHES:
        env[f"MICRO_READER_{s}"] = route
    return env


#: the child: one file on one route
CHILD = r'''
import gc, hashlib, json, os, sys, time, warnings, weakref
warnings.simplefilter("ignore")
import numpy as np, psutil
proc = psutil.Process()
path, budget, family = sys.argv[1], int(sys.argv[2]), sys.argv[3]
t0 = time.perf_counter()
import micro_reader
t_import = time.perf_counter() - t0
rss0 = proc.memory_info().rss
out = {"import_s": t_import}
try:
    t = time.perf_counter()
    f = micro_reader.open(path)
    out["open_s"] = time.perf_counter() - t
    out["rss_open_mb"] = (proc.memory_info().rss - rss0) / 2**20
    out["backend"] = f.backend
    out["images"] = len(f.images)
    sys.path.insert(0, sys.argv[4])
    try:
        import tiff_model_parity as tmp
        tmp.ENV = "MICRO_READER_" + family.upper()
        out["on_rust"] = bool(tmp.on_rust(f))
    except Exception:
        out["on_rust"] = None
    h = hashlib.sha1()
    left, read_bytes, t_read, regions = budget, 0, 0.0, 0
    for im in f.images:
        if left <= 0:
            break
        shape, item = tuple(im.shape), im.dtype.itemsize
        total = int(np.prod(shape, dtype=np.int64)) * item
        keys = []
        if total <= min(left, 64 << 20):
            keys.append(tuple(slice(None) for _ in shape))
        else:
            ax = im.axes
            yi, xi = ax.index("y") if "y" in ax else len(shape) - 2, ax.index("x") if "x" in ax else len(shape) - 1
            plane = shape[yi] * shape[xi] * item
            lead = [k for k in range(len(shape)) if k not in (yi, xi) and ax[k] != "s"]
            # a slab: full planes along the last lead axis, up to half the budget left
            slab = [0] * len(shape)
            key = [slice(0, 1) for _ in shape]
            key[yi], key[xi] = slice(None), slice(None)
            for k in range(len(shape)):
                if ax[k] == "s":
                    key[k] = slice(None)
            if lead:
                n = max(1, min(shape[lead[-1]], (left // 2) // max(plane, 1)))
                key[lead[-1]] = slice(0, n)
            if plane <= left // 2 or not lead:
                if plane <= left:
                    keys.append(tuple(key))
            # blocks of 16 x 512 x 512 at the start, middle and end
            for where in (0.0, 0.5, 1.0):
                key = []
                for k, n in enumerate(shape):
                    size = 512 if k in (yi, xi) else (16 if lead and k == lead[-1] else 1)
                    if ax[k] == "s":
                        key.append(slice(None)); continue
                    size = min(size, n)
                    start = int(round((n - size) * where))
                    key.append(slice(start, start + size))
                keys.append(tuple(key))
        for key in keys:
            n_bytes = int(np.prod([len(range(*s.indices(n))) for s, n in zip(key, shape)], dtype=np.int64)) * item
            if n_bytes > left:
                continue
            t = time.perf_counter()
            a = np.ascontiguousarray(im[key])
            t_read += time.perf_counter() - t
            h.update(a.tobytes()); read_bytes += a.nbytes; left -= a.nbytes; regions += 1
    out.update(read_s=t_read, read_mb=read_bytes / 2**20, regions=regions, digest=h.hexdigest())
    out["rss_peak_mb"] = (proc.memory_info().peak_wset if hasattr(proc.memory_info(), "peak_wset") else proc.memory_info().rss) / 2**20
    refs = [weakref.ref(f)] + [weakref.ref(im) for im in f.images]
    f.close(); del f, im
    gc.collect()
    out["alive_after_close"] = sum(r() is not None for r in refs)
except Exception as exc:
    out["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
print("RESULT " + json.dumps(out))
'''


def run_one(path: str, family: str, route: str, budget: int, timeout: int) -> dict:
    t = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, "-I", "-c", CHILD, path, str(budget), family, HERE],
                           env=environment(route), capture_output=True, text=True, timeout=timeout)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        res = json.loads(line[7:]) if line else {"error": (p.stderr or "no result")[-300:]}
    except subprocess.TimeoutExpired:
        res = {"error": f"timeout after {timeout} s"}
    res["wall_s"] = time.perf_counter() - t
    return res


#: files per family at most: picked evenly across its folders (a family of hundreds --
#: LIF's XLIF members, MetaXpress' time points -- would take the night alone)
PER_FAMILY = 30


def plan(families, cap: int = PER_FAMILY) -> list:
    out = []
    for fam in families:
        paths = candidates(fam)
        if cap and len(paths) > cap:
            step = len(paths) / cap
            paths = [paths[int(k * step)] for k in range(cap)]
        out.extend((fam[0], path) for path in paths)
    return out


def summary(rows: list) -> str:
    by = {}
    for r in rows:
        by.setdefault((r["family"], r["path"]), {}).setdefault(r["route"], []).append(r)
    fams = {}
    for (fam, path), routes in by.items():
        if not {"python", "rust"} <= set(routes):
            continue
        ok = {k: [x for x in v if "error" not in x] for k, v in routes.items()}
        entry = fams.setdefault(fam, {"files": 0, "open": [], "read": [], "rss": [], "leak": 0, "digest": 0,
                                      "errors": 0, "fallback": 0})
        entry["files"] += 1
        if not ok["python"] or not ok["rust"]:
            entry["errors"] += 1
            continue
        best = {k: (min(x["open_s"] for x in v), min(x["read_s"] for x in v), max(x["rss_open_mb"] for x in v))
                for k, v in ok.items()}
        if best["python"][0] > 0:
            entry["open"].append(best["rust"][0] / best["python"][0])
        if best["python"][1] > 0.005:
            entry["read"].append(best["rust"][1] / best["python"][1])
        entry["rss"].append(best["rust"][2] - best["python"][2])
        entry["leak"] += any(x.get("alive_after_close") for x in ok["rust"])
        entry["digest"] += ok["python"][0]["digest"] != ok["rust"][0]["digest"]
        entry["fallback"] += ok["rust"][0].get("on_rust") is False
    lines = ["| family | files | open Rust/Python | read Rust/Python | RSS Rust-Python (MB) | leaks (Rust) | checksum differs | errors | not on Rust |",
             "|---|---|---|---|---|---|---|---|---|"]
    med = lambda v: f"{statistics.median(v):.2f}" if v else "-"   # noqa: E731
    for fam, e in sorted(fams.items()):
        lines.append(f"| {fam} | {e['files']} | {med(e['open'])} | {med(e['read'])} | {med(e['rss'])} | {e['leak']} | "
                     f"{e['digest']} | {e['errors']} | {e['fallback']} |")
    return "\n".join(lines) + "\n\nRatios below 1: the Rust route is faster. Medians over the family's files.\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--budget-mb", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--per-family", type=int, default=PER_FAMILY)
    ap.add_argument("--out", default=os.path.expanduser(f"~/.eubi-matrix/route_speed_{time.strftime('%Y_%m_%d')}"))
    a = ap.parse_args()
    families = [f for f in FAMILIES if not a.only or f[0] in a.only.split(",")]
    files = plan(families, a.per_family)
    if a.plan:
        per = {}
        for fam, path in files:
            per.setdefault(fam, []).append(path)
        for fam, paths in per.items():
            print(f"{fam:13s} {len(paths):4d} files")
        print(f"{len(files)} files, {len(files) * 2 * a.rounds} runs")
        return
    if a.calibrate:
        per = {}
        for fam, path in files:
            per.setdefault(fam, []).append(path)
        chosen = []
        for fam, paths in per.items():           # up to 4 per family, spread over its list
            k = min(4, len(paths))
            chosen.extend((fam, paths[int(i * len(paths) / k)]) for i in range(k))
        t = time.perf_counter()
        walls = {}
        for fam, path in chosen:
            for route in ("python", "rust"):
                r = run_one(path, fam, route, a.budget_mb << 20, a.timeout)
                walls.setdefault(fam, []).append(r["wall_s"])
                print(f"{fam:13s} {route:6s} {r['wall_s']:7.1f} s  open {r.get('open_s', 0):6.2f} s  "
                      f"read {r.get('read_mb', 0):7.1f} MB in {r.get('read_s', 0):6.2f} s  "
                      f"{os.path.basename(path)[:40]}  {r.get('error', '')[:60]}", flush=True)
        n = {}
        for fam, _ in files:
            n[fam] = n.get(fam, 0) + 1
        estimate = sum(statistics.mean(walls[f]) * n[f] * 2 * a.rounds for f in walls)
        print(f"calibration took {time.perf_counter() - t:.0f} s; estimate for {len(files)} files x 2 routes x "
              f"{a.rounds} rounds: {estimate / 3600:.1f} h (this machine as it is now)")
        return
    os.makedirs(a.out, exist_ok=True)
    log = os.path.join(a.out, "runs.jsonl")
    done = set()
    rows = []
    if os.path.exists(log):
        for line in open(log, encoding="utf-8"):
            r = json.loads(line)
            rows.append(r)
            done.add((r["path"], r["route"], r["round"]))
    t0 = time.perf_counter()
    for k, (fam, path) in enumerate(files):
        for rnd in range(a.rounds):
            order = ("python", "rust") if rnd % 2 == 0 else ("rust", "python")
            for route in order:
                if (path, route, rnd) in done:
                    continue
                r = run_one(path, fam, route, a.budget_mb << 20, a.timeout)
                r.update(family=fam, path=path, route=route, round=rnd)
                rows.append(r)
                with open(log, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r) + "\n")
        print(f"[{k + 1}/{len(files)}] {fam:12s} {os.path.relpath(path, DATA)[:70]}  "
              f"({(time.perf_counter() - t0) / 60:.0f} min)", flush=True)
    text = summary(rows)
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
