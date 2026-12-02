"""HDF5 real-data parity (Workplan MR5 / MR56, decision V-3): the h5py route
(MICRO_READER_HDF5=python, the reference) against the Rust model (micro_reader_core.H5Files)
on every HDF5 file of MICROSCOPY_DATA (.h5, .hdf5, .ims, ...), with resolutions "base" and
"all": backend, format, images, names, axes, shapes, dtypes, indices, read units, metadata,
warnings and pixels (sha1 of blocks; whole images up to 64 MB). Refusals compare by message.

    python tools/hdf5_model_parity.py
"""
import hashlib, os, sys, time, warnings, collections
import numpy as np
import micro_reader
ROOT = os.environ.get("MICROSCOPY_DATA", r"C:\Users\oezdemir\Desktop\data\microscopy")
EXT = (".h5", ".hdf5", ".ims", ".he5", ".hdf")
BUDGET = 64 << 20
def blocks(im):
    shape = im.shape
    if int(np.prod(shape, dtype=np.int64)) * im.dtype.itemsize <= BUDGET:
        return [tuple(slice(0, n) for n in shape)]
    keys = []
    lead = len(shape) - 2
    keys.append(tuple(slice(0, 1) for _ in range(lead)) + tuple(slice(0, n) for n in shape[lead:]))
    keys.append(tuple(slice(n - 1, n) for n in shape[:lead]) + (slice(3, min(shape[lead], 77)), slice(5, min(shape[lead + 1], 101))))
    return keys
def side(route, path, **kw):
    os.environ["MICRO_READER_HDF5"] = route
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with micro_reader.open(path, **kw) as f:
                out = {"backend": f.backend, "format": f.format, "images": []}
                for im in f.images:
                    levels = im.resolutions or [im]
                    for lv in levels:
                        e = [lv.name, getattr(lv, "_own_name", None), lv.axes, tuple(lv.shape), str(lv.dtype), lv.index, lv.read_unit]
                        try: e.append(repr(lv.metadata))
                        except Exception as exc: e.append("md " + type(exc).__name__ + str(exc)[:150])
                        h = hashlib.sha1()
                        try:
                            for key in blocks(lv):
                                a = np.ascontiguousarray(lv[key]); h.update(str(a.shape).encode()); h.update(a.tobytes())
                            e.append(h.hexdigest())
                        except Exception as exc: e.append("read " + type(exc).__name__ + str(exc)[:150])
                        out["images"].append(e)
        except Exception as exc:
            out = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    out["warnings"] = sorted({f"{type(w.message).__name__}: {str(w.message)[:200]}" for w in caught})
    return out
files = [os.path.join(dp, f) for dp, dn, fn in os.walk(ROOT) for f in sorted(fn) if f.lower().endswith(EXT) and not f.startswith("._")]
c = collections.Counter(); t0 = time.time()
for p in files:
    for kw in ({}, {"resolutions": "all"}):
        a, b = side("python", p, **kw), side("rust", p, **kw)
        c[("same" if a == b else "DIFFER", a.get("backend"), a.get("format"))] += 1
        if a != b:
            print("DIFFER", p, kw)
            for k in sorted(set(a) | set(b)):
                if a.get(k) != b.get(k):
                    av, bv = a.get(k), b.get(k)
                    if isinstance(av, list) and isinstance(bv, list) and len(av) == len(bv):
                        for x, y in zip(av, bv):
                            if x != y: print("   ", k, "\n     py:", str(x)[:400], "\n     rs:", str(y)[:400]); break
                    else: print("   ", k, "\n     py:", str(av)[:400], "\n     rs:", str(bv)[:400])
for k, v in sorted(c.items(), key=str): print(v, k)
print(f"{len(files)} files, {time.time()-t0:.0f} s")
