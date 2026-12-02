"""The HDF5 parser's stage 3a against h5py (Workplan MR5, V-3 = a).

    python -I tools/hdf5_parity.py <folder or file> [...]

Per HDF5 file (.ims, .h5, .hdf5): every dataset h5py's visititems finds, with its
shape, element type, layout, chunk shape, filter pipeline and each chunk (offset,
byte address, size, filter mask) or its contiguous address and size, against
micro_reader_core.hdf5_structure (Rust). Files the Rust parser refuses by name
(dense groups, ...) are counted apart. Prints what differs and a summary.
"""
import collections
import os
import sys
import time

import h5py
import micro_reader_core as core
import numpy as np

SUFFIXES = (".ims", ".h5", ".hdf5", ".hdf", ".he5")
LAYOUTS = {0: "compact", 1: "contiguous", 2: "chunked", 3: "virtual"}


def kind(dt):
    if dt.names:
        return "compound"
    if dt.kind == "O":
        return "vlen-str" if h5py.check_string_dtype(dt) else "vlen"
    if dt.subdtype is not None:
        return "array"
    if h5py.check_enum_dtype(dt) is not None or dt.kind == "b":
        return "enum"
    return dt.str


def attr_value(obj, name):
    """(kind, shape, bytes) of an attribute as h5py reads it, in the Rust side's terms."""
    aid = obj.attrs.get_id(name)
    dt = aid.dtype
    shape = aid.shape
    if aid.get_space().get_simple_extent_type() == h5py.h5s.NULL:
        return kind(dt), None, b""
    v = obj.attrs[name]
    if dt.kind == "O":
        vals = np.asarray(v, dtype=object).reshape(-1)
        return kind(dt), list(shape), [x.encode() if isinstance(x, str) else bytes(x) for x in vals]
    return kind(dt), list(shape), np.ascontiguousarray(v).tobytes()


def attrs_of(obj):
    out = {}
    for name in obj.attrs:
        try:
            out[name] = attr_value(obj, name)
        except Exception as exc:                            # noqa: BLE001
            out[name] = ("error", type(exc).__name__)
    return out


def python_side(path):
    out = {}
    with h5py.File(path, "r") as f:
        out["/ attributes"] = {"/": attrs_of(f)}
        f.visititems(lambda name, obj: out["/ attributes"].__setitem__(name, attrs_of(obj))
                     if isinstance(obj, (h5py.Group, h5py.Dataset)) else None)
        def visit(name, obj):
            if not isinstance(obj, h5py.Dataset):
                return
            plist = obj.id.get_create_plist()
            layout = LAYOUTS.get(plist.get_layout())
            d = {"shape": list(obj.shape), "dtype": kind(obj.dtype), "layout": layout,
                 "filters": [(plist.get_filter(i)[0], plist.get_filter(i)[1], list(plist.get_filter(i)[2]))
                             for i in range(plist.get_nfilters())] if layout == "chunked" else []}
            if layout == "chunked":
                d["chunk"] = list(obj.chunks)
                chunks = []
                obj.id.chunk_iter(lambda s: chunks.append((list(s.chunk_offset), s.byte_offset, s.size, s.filter_mask)))
                d["chunks"] = sorted(chunks)
            elif layout == "contiguous":
                d["address"] = obj.id.get_offset()
                d["size"] = obj.id.get_storage_size()
            out[name] = d
        f.visititems(visit)
    return out


def rust_side(path):
    s = core.hdf5_structure(path)
    out = {"/ attributes": {p: {n: (dt, None if shape is None else list(shape), v if isinstance(v, bytes) else list(v))
                                for n, (dt, shape, v) in a.items()} for p, a in s["attributes"].items()}}
    for d in s["datasets"]:
        x = {"shape": list(d["shape"]), "dtype": d["dtype"], "layout": d["layout"],
             "filters": [(i, fl, list(v)) for i, fl, v in d["filters"]] if d["layout"] == "chunked" else []}
        if d["layout"] == "chunked":
            x["chunk"] = list(d["chunk"])
            x["chunks"] = sorted((list(o), a, n, m) for o, a, n, m in d["chunks"])
        elif d["layout"] == "contiguous":
            x["address"] = d["address"]
            x["size"] = d["size"] if d["address"] is not None else 0
        out[d["path"]] = x
    return out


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
    if isinstance(rs, str) and "unsupported" in rs and not isinstance(py, str):
        return "rust refuses by name", [rs[:120]], tp, tr
    if isinstance(py, str) or isinstance(rs, str):
        if isinstance(py, str) and isinstance(rs, str):
            return "both refuse", [], tp, tr
        return "one refuses", [f"h5py: {str(py)[:100]}", f"rust: {str(rs)[:100]}"], tp, tr
    diffs = []
    pa, ra = py.pop("/ attributes"), rs.pop("/ attributes")
    for obj in sorted(set(pa) | set(ra)):
        a, b = pa.get(obj, {}), ra.get(obj, {})
        if set(a) != set(b):
            diffs.append(f"attributes of {obj}: only h5py {sorted(set(a) - set(b))[:3]}, only rust {sorted(set(b) - set(a))[:3]}")
            continue
        for n in a:
            x, y = a[n], b[n]
            if x[0] == "error":
                continue
            # an enum (h5py's bool) is compared by its bytes
            same = x[1:] == y[1:] and (x[0] == y[0] or "enum" in (x[0], y[0]) or x[0] == "compound")
            if not same:
                diffs.append(f"attribute {obj}/{n}: {str(x)[:70]} vs {str(y)[:70]}")
    if set(py) != set(rs):
        diffs.append(f"datasets: only h5py {sorted(set(py) - set(rs))[:3]}, only rust {sorted(set(rs) - set(py))[:3]}")
    for name in sorted(set(py) & set(rs)):
        for k in py[name]:
            if py[name][k] != rs[name].get(k):
                a, b = py[name][k], rs[name].get(k)
                if k == "chunks":
                    a, b = f"{len(a)} chunks", f"{len(b)} chunks" if b is not None else None
                diffs.append(f"{name} {k}: {str(a)[:80]} vs {str(b)[:80]}")
    return ("same" if not diffs else "differs"), diffs, tp, tr


def files(args):
    for a in args:
        if os.path.isdir(a):
            for root, _, names in os.walk(a):
                for n in sorted(names):
                    if n.lower().endswith(SUFFIXES):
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
    print(f"{sum(counts.values())} files: {dict(counts)}; h5py {tp_all:.1f} s, Rust {tr_all:.1f} s")
