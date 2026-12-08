"""micro-reader's Rust API against its Python API, file by file (Workplan V12 / MR38).

The Rust side is the reader crate's example program (``reader/examples/dump.rs``,
built with ``cargo build --release --example dump`` in ``reader/``); the Python side
is ``micro_reader.open`` with the same options. Compared per file: the image list
(count, index, axes, samples, dtype, every level's shape) and pixels: whole levels
up to WHOLE_BYTES, else 512 x 512 windows at three places of the first and last
plane, as tools/czi_model_parity.py picks them. Names are reported apart: the Rust
model's names are the provisional ones micro-reader's ``_naming.py`` finishes (MR-2).

    python tools/reader_parity.py [--mosaic] [--meta] [--dump PATH] [--max-images N] [--ext .czi,.tif]
                                  FILE_OR_FOLDER ...

``--ext``: the file name endings a folder is searched for (default ``.czi``). ``--meta``:
compare the metadata too: pixel sizes and channel names (folded RGB channels' included).
``--all``: compare everything ``File`` and ``Image`` give (the full Rust port, step 2):
the file's format, warnings, coordinate systems, transformations, plates and tree, and
per image its name, role, label and whole metadata (positions and the system they are
in, stage positions, index values, every channel field). Each difference is counted by
category ("names", "coordinate systems", ...) so the totals say what is left to port;
``--json PATH`` writes every difference with its file; ``--list PATH``: the files to compare, one per line.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np

import micro_reader

WHOLE_BYTES = 64 << 20
HERE = os.path.dirname(os.path.abspath(__file__))
DUMP = os.environ.get("READER_PARITY_DUMP") or os.path.join(
    HERE, "..", "reader", "target", "release", "examples", "dump.exe" if os.name == "nt" else "dump")
EXTENSIONS = (".czi",)


def option(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        value = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return value
    return default


class Dump:
    """The Rust side: one dump process per file."""

    def __init__(self, exe, path, mosaic):
        # READER_PARITY_DUMP_ARGS: more dump arguments ("--stream-bytes 1": every ND2 frame
        # and CZI subblock read through the streamed and area reads)
        args = [exe, path] + (["--mosaic"] if mosaic else []) + os.environ.get("READER_PARITY_DUMP_ARGS", "").split()
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                     encoding="utf-8")
        self.opened = self.proc.stdout.readline().strip()

    def ask(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        return self.proc.stdout.readline().rstrip("\n")

    def images(self):
        self.proc.stdin.write("list\n")
        self.proc.stdin.flush()
        out = []
        while True:
            line = self.proc.stdout.readline().strip()
            if line == "end" or not line:
                return out
            out.append(json.loads(line))

    def close(self):
        try:
            self.proc.stdin.write("quit\n")
            self.proc.stdin.flush()
        except OSError:
            pass
        self.proc.wait(timeout=60)


def regions(shape, nbytes):
    """(start, stop) per axis of the regions compared on a level of *shape* (t, c, z, y, x)."""
    whole = [(0, n) for n in shape]
    if nbytes <= WHOLE_BYTES:
        return [whole]
    ny, nx = shape[3], shape[4]
    out = []
    for p in [(0, 0, 0), (shape[0] - 1, shape[1] - 1, shape[2] - 1)]:
        for y0, x0 in [(0, 0), (ny // 2 - 256, nx // 2 - 256), (ny - 300, nx - 300)]:
            y0, x0 = max(0, y0), max(0, x0)
            out.append([(p[0], p[0] + 1), (p[1], p[1] + 1), (p[2], p[2] + 1),
                        (y0, min(ny, y0 + 512)), (x0, min(nx, x0 + 512))])
    return out


#: per opened Python file (by id): what its opening warned about
OPEN_WARNINGS: dict = {}


def python_read(level, region):
    return np.ascontiguousarray(level[tuple(slice(a, b) for a, b in region)])


def compare(path, exe, mosaic, max_images, tmp):
    """(verdict, differences, counts) for one file."""
    tiles = "mosaic" if mosaic else "separate"
    counts = {"images": 0, "levels": 0, "regions": 0, "names differ": 0, "unreadable": 0,
              "rust s": 0.0, "python s": 0.0}
    # what opening warns about is the file's warnings (the Rust API keeps them on the File)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        try:
            py = micro_reader.open(path, tiles=tiles)
            py_err = None
        except Exception as exc:                        # noqa: BLE001 - compared
            py, py_err = None, f"{type(exc).__name__}: {exc}"
    if py is not None:
        OPEN_WARNINGS[id(py)] = [str(w.message) for w in said
                                 if not issubclass(w.category, (DeprecationWarning, PendingDeprecationWarning))]
    rust = Dump(exe, path, mosaic)
    try:
        if rust.opened.startswith("err"):
            if py_err:
                return "both refuse", [py_err[:150], rust.opened[:150]], counts
            return "rust refuses", [rust.opened[:300]], counts
        if py_err:
            return "python refuses", [py_err[:300]], counts
        diffs = []
        rimages = rust.images()
        pimages = py.images
        if len(rimages) != len(pimages):
            diffs.append(f"{len(pimages)} images in Python, {len(rimages)} in Rust")
        pick = list(range(min(len(rimages), len(pimages))))
        if max_images and len(pick) > max_images:
            pick = pick[:max_images - 1] + [pick[-1]]
        for i in pick:
            r, p = rimages[i], pimages[i]
            counts["images"] += 1
            name = p.name
            if r["name"] != p.name:
                counts["names differ"] += 1
            if dict((k, v) for k, v in r["index"]) != dict(p.index):
                diffs.append(f"{name}: index {dict(p.index)} vs {r['index']}")
            if META and not ALL:
                diffs.extend(meta_diffs(rust, i, p, name, counts))
            p_axes = p.axes[:-1] if p.axes.endswith("s") else p.axes
            if r["axes"] != p_axes:
                diffs.append(f"{name}: axes {p.axes} vs {r['axes']}")
                continue
            if r["unreadable"]:
                counts["unreadable"] += 1
                diffs.append(f"{name}: unreadable in Rust: {r['unreadable']}"[:200])
                continue
            if r["dtype"] != str(p.dtype):
                diffs.append(f"{name}: dtype {p.dtype} vs {r['dtype']}")
                continue
            levels = list(p.resolutions)
            if len(levels) != len(r["levels"]):
                diffs.append(f"{name}: {len(levels)} levels vs {len(r['levels'])}")
            for k, (plevel, rshape) in enumerate(zip(levels, r["levels"])):
                pshape = tuple(plevel.shape)
                want = tuple(rshape)
                if pshape != want:
                    diffs.append(f"{name} level {k}: shape {pshape} vs {want}")
                    continue
                counts["levels"] += 1
                for reg in regions(rshape, plevel.nbytes):
                    out = os.path.join(tmp, "region.bin")
                    words = " ".join(f"{a} {b}" for a, b in reg)
                    t = time.perf_counter()
                    answer = rust.ask(f"read {i} {k} {out} {words}")
                    counts["rust s"] += time.perf_counter() - t
                    t = time.perf_counter()
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            ref = python_read(plevel, reg)
                    except Exception as exc:            # noqa: BLE001
                        ref = exc
                    counts["python s"] += time.perf_counter() - t
                    counts["regions"] += 1
                    if not answer.startswith("ok"):
                        diffs.append(f"{name} level {k} {reg}: rust {answer[:200]}"
                                     + (f"; python {type(ref).__name__}" if isinstance(ref, Exception) else ""))
                        continue
                    if isinstance(ref, Exception):
                        diffs.append(f"{name} level {k} {reg}: python {type(ref).__name__}: {ref}"[:300])
                        continue
                    got = np.fromfile(out, dtype=ref.dtype).reshape(ref.shape)
                    # NaN is a value like any other here (float images hold it)
                    if not np.array_equal(got, ref, equal_nan=ref.dtype.kind in "fc"):
                        bad = int(np.count_nonzero((got != ref) & ~(np.isnan(got) & np.isnan(ref))
                                                   if ref.dtype.kind in "fc" else got != ref))
                        diffs.append(f"{name} level {k} {reg}: {bad} of {ref.size} samples differ")
        if ALL:
            diffs.extend(all_diffs(rust, py, pick))
        return ("identical" if not diffs else "differs"), diffs, counts
    finally:
        rust.close()
        if py is not None:
            py.close()


#: datasets given by --list: opened as they are, a folder too (a plate, a DICOM series)
LISTED: set = set()


def files(args, extensions):
    for a in args:
        if os.path.isdir(a) and a not in LISTED:
            for root, _, names in os.walk(a):
                for n in sorted(names):
                    if n.lower().endswith(extensions):
                        yield os.path.join(root, n)
        else:
            yield a


#: --meta: compare the metadata too (pixel sizes and channel names)
META = False


def meta_diffs(rust, i, p, name, counts) -> list:
    """What differs between the Rust API's metadata of image *i* and the Python API's."""
    answer = rust.ask(f"meta {i}")
    if not answer.startswith("{"):
        return [f"{name}: metadata: rust {answer[:200]}"]
    r = json.loads(answer)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        md = p.metadata
    counts["metadata"] = counts.get("metadata", 0) + 1
    out = []
    rs = {a: (v, u) for a, v, u in r["pixel_sizes"]}
    ps = {a: (q.value, q.unit) for a, q in md.pixel_sizes.items()}
    if set(rs) != set(ps) or any(rs[a][1] != ps[a][1] or abs(rs[a][0] - ps[a][0]) > 1e-9 * max(1.0, abs(ps[a][0]))
                                 for a in rs):
        out.append(f"{name}: pixel sizes {ps} vs {rs}")
    if "s" not in p.axes:
        pn = [c.name for c in md.channels]
        if pn != r["channels"]:
            out.append(f"{name}: channel names {pn} vs {r['channels']}"[:300])
    return out


#: --all: compare everything File and Image give
ALL = False
#: differences by category (--all), and per file for --json
CATEGORIES: dict = {}
RECORD: list = []


def q(v):
    """A Quantity as [value, unit] (None stays None)."""
    return None if v is None else [float(v.value), v.unit]


def py_file(f) -> dict:
    """Everything the Python File gives, in dump's `file` form."""
    systems = [{"id": s.id, "name": s.name, "estimated": s.estimated} for s in f.coordinate_systems]
    edges = [{"type": e.type, "input": e.input if isinstance(e.input, str) else [list(p) for p in e.input],
              "output": e.output if isinstance(e.output, str) else [list(p) for p in e.output],
              "params": e.params} for e in f.coordinate_transformations]
    plates = [{"name": p.name, "row_names": list(p.row_names), "column_names": list(p.column_names),
               "wells": [{"name": w.name, "row": w.row, "column": w.column, "fields": len(w.fields)} for w in p.wells]}
              for p in f.plates]

    def tree(node):
        from micro_reader._spatial import Collection
        kids = [tree(c) if isinstance(c, Collection) else {"image": f.images.index(c)} for c in node.children]
        return {"name": node.name, "kind": node.kind, "index": node.index, "children": kids}
    return {"format": f.format, "backend": f.backend, "path": f.path, "warnings": OPEN_WARNINGS.get(id(f), []) + [str(w) for w in getattr(f, "warnings", [])],
            "coordinate_systems": systems, "transformations": edges, "plates": plates,
            "collection": tree(f.collection)}


def py_image(f, k) -> dict:
    im = f.images[k]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        md = im.metadata
    src = getattr(im, "source", im)
    return {"name": im.name, "index": [[a, v] for a, v in dict(im.index).items()],
            "role": getattr(src, "_role", None),
            "metadata": {
                "pixel_sizes": {a: q(v) for a, v in md.pixel_sizes.items()},
                "position": {a: q(v) for a, v in md.position.items()},
                "coordinate_system": md.coordinate_system,
                "stage_position": {a: q(v) for a, v in md.stage_position.items()},
                "index_values": {a: q(v) for a, v in md.index_values.items()},
                "channels": [{"name": c.name, "color": c.color, "emission": q(c.emission_wavelength),
                              "excitation": q(c.excitation_wavelength)} for c in md.channels]}}


def close(a, b) -> bool:
    """Equal, floats to 1e-9 relative."""
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)))
        except (TypeError, ValueError):
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(close(a[k], b[k]) for k in a)
    return a == b


def differ(category, name, py, rust, out):
    """One category compared: None on the Rust side = not given by the Rust API yet."""
    if rust is None and py not in (None, [], {}, ()):
        CATEGORIES[category + " (missing in Rust)"] = CATEGORIES.get(category + " (missing in Rust)", 0) + 1
        out.append(f"{name}: {category}: missing in Rust (Python: {json.dumps(py, default=str)[:120]})")
    elif rust is not None and not close(py, rust):
        CATEGORIES[category] = CATEGORIES.get(category, 0) + 1
        out.append(f"{name}: {category}: {json.dumps(py, default=str)[:140]} vs {json.dumps(rust, default=str)[:140]}")


def all_diffs(rust, py, pick) -> list:
    """Everything compared (--all)."""
    out = []
    r = json.loads(rust.ask("file"))
    p = py_file(py)
    for key in ("format", "warnings", "coordinate_systems", "transformations", "plates", "collection"):
        differ(f"file {key.replace('_', ' ')}", "file", p[key], r[key], out)
    for i in pick:
        answer = rust.ask(f"image {i}")
        if not answer.startswith("{"):
            out.append(f"image {i}: rust {answer[:200]}")
            continue
        ri, pi = json.loads(answer), py_image(py, i)
        name = pi["name"]
        differ("names", name, pi["name"], ri["name"], out)
        differ("roles", name, pi["role"], ri["role"], out)
        for key, label in (("pixel_sizes", "pixel sizes"), ("position", "positions"),
                           ("coordinate_system", "coordinate system of the position"),
                           ("stage_position", "stage positions"), ("index_values", "index values"),
                           ("channels", "channels")):
            differ(label, name, pi["metadata"][key], ri["metadata"][key], out)
    return out


def main():
    global META, ALL
    mosaic = "--mosaic" in sys.argv
    if mosaic:
        sys.argv.remove("--mosaic")
    META = "--meta" in sys.argv
    if META:
        sys.argv.remove("--meta")
    ALL = "--all" in sys.argv
    if ALL:
        sys.argv.remove("--all")
    record = option("--json")
    listed = option("--list")             # a file of paths, one per line
    if listed:
        LISTED.update(line.strip() for line in open(listed, encoding="utf-8") if line.strip())
        sys.argv.extend(sorted(LISTED))
    exe = option("--dump", DUMP)
    max_images = int(option("--max-images", "6"))
    extensions = tuple(e.strip().lower() for e in option("--ext", ",".join(EXTENSIONS)).split(","))
    totals, verdicts = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for path in files(sys.argv[1:], extensions):
            t = time.perf_counter()
            verdict, diffs, counts = compare(path, exe, mosaic, max_images, tmp)
            verdicts[verdict] = verdicts.get(verdict, 0) + 1
            for k, v in counts.items():
                totals[k] = totals.get(k, 0) + v
            print(f"{verdict:15s} {time.perf_counter() - t:6.1f}s {path}", flush=True)
            for d in diffs[:8]:
                print(f"    {d}", flush=True)
            RECORD.append({"path": path, "verdict": verdict, "diffs": diffs})
    print("verdicts:", verdicts)
    print("totals:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in totals.items()})
    if ALL:
        print("differences by category (files x images):")
        for k, v in sorted(CATEGORIES.items(), key=lambda kv: -kv[1]):
            print(f"    {v:6d}  {k}")
    if record:
        json.dump({"categories": CATEGORIES, "files": RECORD}, open(record, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
