"""The h5py stand-in on the Rust HDF5 parser (backends/_h5_rust.py, Workplan MR5) against
h5py, object by object (decision V-3 = a).

    python -I tools/h5_parity.py [--data] <folder or file> [...]

Per HDF5 file (.ims, .h5, .hdf5, .hdf, .he5, .lux.h5): the objects ``visititems``
finds, in order; per group its keys in iteration order and each link's kind; per
object its attributes in order, each value with its type, dtype, shape and bytes; per
dataset its shape, dtype, chunks, fill value, filters, contiguous offset, storage size
and chunks (offset, byte offset, size, mask). --data also compares the data: whole up
to 8 MB, else regions at the start, middle and end. Prints what differs and a summary.
"""
import collections
import os
import sys
import time
import warnings

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python", "src"))
from micro_reader.backends import _h5_rust as R          # noqa: E402

SUFFIXES = (".ims", ".h5", ".hdf5", ".hdf", ".he5")
DATA = "--data" in sys.argv
WHOLE = 8 << 20


def value(v):
    """A value as comparable data: its type, and its dtype, shape and bytes or itself."""
    if isinstance(v, np.ndarray):
        if v.dtype.kind == "O":
            return ("ndarray-O", str(v.dtype), v.shape, [value(x) for x in v.ravel().tolist()])
        return ("ndarray", v.dtype.str, str(v.dtype), v.shape, v.tobytes())
    if isinstance(v, np.generic):
        return (type(v).__name__, v.dtype.str, np.asarray(v).tobytes())
    return (type(v).__name__, repr(v))


def attrs(obj):
    out = []
    for k in obj.attrs:
        try:
            out.append((k, value(obj.attrs[k])))
        except Exception as exc:                            # noqa: BLE001
            out.append((k, ("error", type(exc).__name__)))
    return out


def link_kind(group, name):
    link = group.get(name, getlink=True)
    for cls in ("ExternalLink", "SoftLink", "HardLink"):
        if type(link).__name__.endswith(cls):
            return (cls, getattr(link, "filename", None), getattr(link, "path", None))
    return (type(link).__name__,)


def regions(shape, chunks):
    if not shape:
        return [()]
    out = [tuple(slice(0, min(n, 4)) for n in shape)]
    out.append(tuple(slice(n // 2, min(n, n // 2 + 3)) for n in shape))
    out.append(tuple(slice(max(0, n - 3), n) for n in shape))
    if chunks:
        out.append(tuple(slice(0, min(n, c + 1)) for n, c in zip(shape, chunks)))
    out.append(tuple(0 for _ in shape[:-1]) + (slice(None),) if len(shape) > 1 else (0,))
    return out


def dataset(ds):
    d = {"shape": ds.shape, "dtype": (str(ds.dtype), ds.dtype.str, repr(ds.dtype.metadata)),
         "chunks": ds.chunks, "fill": value(ds.fillvalue)}
    plist = ds.id.get_create_plist()
    d["filters"] = [plist.get_filter(i)[:3] for i in range(plist.get_nfilters())]
    d["external"] = plist.get_external_count()
    d["offset"] = ds.id.get_offset()
    d["storage"] = ds.id.get_storage_size()
    if ds.chunks:
        chunks = []
        ds.id.chunk_iter(lambda s: chunks.append((tuple(s.chunk_offset), s.byte_offset, s.size, s.filter_mask)))
        d["chunk_list"] = sorted(chunks)
    if DATA and ds.shape is not None:
        data = []
        sels = [()] if ds.size * ds.dtype.itemsize <= WHOLE else regions(ds.shape, ds.chunks)
        for sel in sels:
            try:
                data.append(value(ds[sel]))
            except Exception as exc:                        # noqa: BLE001
                data.append(("error", type(exc).__name__, str(exc)[:80]))
        d["data"] = data
    return d


def describe(f):
    out = {"/": {"keys": list(f.keys()), "links": [link_kind(f, k) for k in f.keys()], "attrs": attrs(f)}}
    order = []

    def visit(name, obj):
        order.append(name)
        d = {"kind": "group" if isinstance(obj, (h5py.Group, R.Group)) else
             "dataset" if isinstance(obj, (h5py.Dataset, R.Dataset)) else type(obj).__name__,
             "attrs": attrs(obj), "name": obj.name}
        if d["kind"] == "group":
            d["keys"] = list(obj.keys())
            d["links"] = [link_kind(obj, k) for k in obj.keys()]
        elif d["kind"] == "dataset":
            d.update(dataset(obj))
        out[name] = d
    f.visititems(visit)
    out["order"] = order
    return out


def side(opener, path):
    t = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with opener(path, "r") as f:
                d = describe(f)
                d["standin"] = type(f).__module__
    except Exception as exc:                                # noqa: BLE001
        d = f"{type(exc).__name__}: {str(exc)[:120]}"
    return d, time.perf_counter() - t


def main(paths):
    files = []
    for root in paths:
        if os.path.isfile(root):
            files.append(root)
        for d, _, names in os.walk(root):
            files += [os.path.join(d, n) for n in names if n.lower().endswith(SUFFIXES)]
    count = collections.Counter()
    times = [0.0, 0.0]
    for path in sorted(files):
        py, tp = side(h5py.File, path)
        rs, tr = side(R.File, path)
        times[0] += tp
        times[1] += tr
        if isinstance(rs, dict) and "h5py" in rs.get("standin", ""):
            count["opened with h5py"] += 1
        if isinstance(py, dict):
            py.pop("standin", None)
        if isinstance(rs, dict):
            rs.pop("standin", None)
        if py == rs:
            count["identical"] += 1
            continue
        count["differ"] += 1
        print("DIFFER", path, flush=True)
        if isinstance(py, dict) and isinstance(rs, dict):
            shown = 0
            for k in py:
                if py.get(k) != rs.get(k) and shown < 3:
                    shown += 1
                    a, b = py.get(k), rs.get(k)
                    if isinstance(a, dict) and isinstance(b, dict):
                        for kk in a:
                            if a.get(kk) != b.get(kk):
                                print(f"   {k} {kk}\n     py: {str(a.get(kk))[:300]}\n     rs: {str(b.get(kk))[:300]}")
                    else:
                        print(f"   {k}\n     py: {str(a)[:300]}\n     rs: {str(b)[:300]}")
        else:
            print("   py:", str(py)[:300], "\n   rs:", str(rs)[:300])
    print(dict(count), f"h5py {times[0]:.1f} s, stand-in {times[1]:.1f} s")


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if a != "--data"])
