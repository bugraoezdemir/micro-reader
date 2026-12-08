"""Which of micro-reader's Python code runs on the Rust route (the full Rust port, step 1).

For every source folder of the sample tree (``<root>/formats/<format>/<source>`` and
``<root>/plates/<kind>/<source>``) the files are grouped as micro-reader groups them
(``group_files``), up to ``--per`` groups are opened with the default options (the Rust
route for every ported format) and everything ``File`` and ``Image`` give is asked for:
images, names, index, axes, shapes, levels, metadata (positions and coordinate systems
included), the file's coordinate systems and transformations, its outline, and a small
read of the first and last level. Every Python function of the ``micro_reader`` package
that runs meanwhile is recorded (``sys.monitoring``, first call per code object per
dataset), by the backend that opened the dataset.

    python -I tools/python_on_rust_route.py --root DATA --out OUT.json [--per 3] [--only czi,nd2]
    python -I tools/python_on_rust_route.py --report OUT.json

One subprocess per format folder (``--one``), with a time limit, so a slow or hanging
dataset costs only its folder. The report lists, per module, the formats that ran it
and the lines of its functions that ran.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import warnings

TOOL = 4                                        # a free sys.monitoring tool id
LIMIT_S = 900


def option(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        value = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return value
    return default


def package_root():
    import micro_reader
    return os.path.dirname(os.path.abspath(micro_reader.__file__))


class Recorder:
    """The micro_reader code objects that start, once each until ``restart``."""

    def __init__(self, root):
        self.root = os.path.normcase(root)
        self.seen = {}
        mon = sys.monitoring
        mon.use_tool_id(TOOL, "python-on-rust-route")
        mon.register_callback(TOOL, mon.events.PY_START, self.start)
        mon.set_events(TOOL, mon.events.PY_START)

    def start(self, code, offset):
        name = os.path.normcase(code.co_filename)
        if name.startswith(self.root):
            rel = os.path.relpath(name, self.root).replace(os.sep, "/")
            lines = [ln for _, _, ln in code.co_lines() if ln is not None]
            span = (max(lines) - min(lines) + 1) if lines else 0
            self.seen[(rel, code.co_qualname)] = span
        return sys.monitoring.DISABLE

    def take(self):
        got, self.seen = self.seen, {}
        sys.monitoring.restart_events()
        return got


def exercise(f, out):
    """Everything a File and its Images give, as eubi and micro-glancer ask for it."""
    import numpy as np
    out["format"] = getattr(f, "format", None)
    out["backend"] = getattr(f, "backend", None)
    images = list(f.images)
    out["images"] = len(images)
    for name in ("coordinate_systems", "coordinate_transformations", "collection", "warnings"):
        try:
            v = getattr(f, name)
            out.setdefault("file", {})[name] = len(v) if hasattr(v, "__len__") else str(type(v).__name__)
        except Exception as e:                                       # noqa: BLE001 - recorded
            out.setdefault("file", {})[name] = f"{type(e).__name__}: {e}"[:200]
    try:
        f.outline()
    except Exception as e:                                           # noqa: BLE001
        out["outline"] = f"{type(e).__name__}: {e}"[:200]
    for im in images[:4]:
        try:
            md = im.metadata
            _ = (im.name, dict(im.index), im.axes, im.shape, im.dtype, md.pixel_sizes, md.channels, md.position,
                 md.coordinate_system, md.stage_position, getattr(im, "role", None))
            levels = list(im.resolutions)
            for lv in (levels[0], levels[-1]):
                key = tuple(slice(0, 1) if a not in "yx" else slice(0, min(64, n)) for a, n in zip(im.axes, lv.shape))
                np.asarray(lv[key])
        except Exception as e:                                       # noqa: BLE001
            out.setdefault("errors", []).append(f"{type(e).__name__}: {e}"[:200])


def one(folder, per, record):
    """Every source folder under *folder* (a format's folder): its groups opened, functions recorded."""
    import micro_reader
    results = []
    sources = sorted(os.path.join(folder, d) for d in os.listdir(folder)
                     if os.path.isdir(os.path.join(folder, d)) and not d.startswith((".", "_")))
    for src in sources or [folder]:
        t0 = time.perf_counter()
        entry = {"source": src, "datasets": []}
        try:
            files = []
            for dirpath, dirnames, filenames in os.walk(src):
                dirnames[:] = [d for d in dirnames if not d.startswith((".", "_"))]
                files += [os.path.join(dirpath, n) for n in filenames if not n.lower().endswith((".md", ".txt", ".csv", ".json", ".zip", ".py"))]
                if len(files) > 20000:
                    break
            groups = micro_reader.group_files(files[:20000])
            entry["grouping"] = {k: v for k, v in record.take().items()}
            mains = ([g.main for g in groups.groups if g.main] + [str(s) for s in groups.singles])[:per]
        except Exception as e:                                       # noqa: BLE001
            entry["error"] = f"grouping: {type(e).__name__}: {e}"[:300]
            mains = []
            record.take()
        for main in mains:
            ds = {"path": main}
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with micro_reader.open(main) as f:
                        exercise(f, ds)
            except Exception as e:                                   # noqa: BLE001
                ds["error"] = f"{type(e).__name__}: {e}"[:300]
            ds["functions"] = record.take()
            entry["datasets"].append(ds)
        entry["seconds"] = round(time.perf_counter() - t0, 1)
        results.append(entry)
    return results


def as_json(results):
    for entry in results:
        entry["grouping"] = [[m, q, n] for (m, q), n in entry.get("grouping", {}).items()]
        for ds in entry["datasets"]:
            ds["functions"] = [[m, q, n] for (m, q), n in ds["functions"].items()]
    return results


def report(path):
    data = json.load(open(path, encoding="utf-8"))
    by_module = {}                         # module -> {function: lines}, formats
    formats_of = {}
    opened, failed = 0, 0
    for folder, results in data["folders"].items():
        if isinstance(results, str):
            print(f"{folder}: {results}")
            continue
        for entry in results:
            for m, q, n in entry.get("grouping", []):
                by_module.setdefault(m, {})[q] = n
                formats_of.setdefault(m, set()).add("(grouping)")
            for ds in entry["datasets"]:
                fmt = ds.get("backend") or ds.get("format") or "?"
                if "error" in ds:
                    failed += 1
                else:
                    opened += 1
                for m, q, n in ds["functions"]:
                    by_module.setdefault(m, {})[q] = n
                    formats_of.setdefault(m, set()).add(fmt)
    print(f"{opened} datasets opened, {failed} refused or failed\n")
    print(f"{'module':40s} {'functions':>9s} {'lines':>6s}  formats")
    total = 0
    for m in sorted(by_module, key=lambda m: -sum(by_module[m].values())):
        lines = sum(by_module[m].values())
        total += lines
        fm = sorted(formats_of[m])
        print(f"{m:40s} {len(by_module[m]):9d} {lines:6d}  {', '.join(fm[:12])}{' ...' if len(fm) > 12 else ''}")
    print(f"\n{len(by_module)} modules, {total} lines in functions that ran")


def main():
    if "--report" in sys.argv:
        return report(option("--report"))
    per = int(option("--per", "3"))
    if "--one" in sys.argv:
        folder, out = option("--one"), option("--out")
        record = Recorder(package_root())
        results = one(folder, per, record)
        json.dump(as_json(results), open(out, "w", encoding="utf-8"))
        return
    root, out = option("--root"), option("--out")
    only = set(filter(None, (option("--only", "") or "").split(",")))
    folders = []
    for top in ("formats", "plates"):
        base = os.path.join(root, top)
        folders += [os.path.join(base, d) for d in sorted(os.listdir(base))
                    if os.path.isdir(os.path.join(base, d)) and not d.startswith((".", "_"))
                    and (not only or d in only)]
    data = {"root": root, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "folders": {}}
    if os.path.exists(out):
        data = json.load(open(out, encoding="utf-8"))           # resume: folders done stay
    for folder in folders:
        key = os.path.relpath(folder, root).replace(os.sep, "/")
        if key in data["folders"]:
            continue
        part = out + ".part"
        t0 = time.perf_counter()
        try:
            subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--one", folder, "--out", part,
                            "--per", str(per)], timeout=LIMIT_S, check=True, capture_output=True)
            data["folders"][key] = json.load(open(part, encoding="utf-8"))
        except subprocess.TimeoutExpired:
            data["folders"][key] = f"timed out after {LIMIT_S} s"
        except subprocess.CalledProcessError as e:
            data["folders"][key] = f"crashed: {e.stderr.decode(errors='replace')[-400:]}"
        print(f"{key}: {time.perf_counter() - t0:.0f} s", flush=True)
        json.dump(data, open(out, "w", encoding="utf-8"))
    print("done")


if __name__ == "__main__":
    main()
