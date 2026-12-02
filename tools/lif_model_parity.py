"""Leica real-data parity (Workplan RP3 / MR56, decision V-3): the Python reader
(MICRO_READER_LIF=python, the reference) against the Rust model (micro_reader_core.LeicaFiles)
on every LIF, LOF, LIFEXT, XLIF, XLEF and XLCF file of MICROSCOPY_DATA, tiles separate and
as mosaics: images, names, indices, mosaic tiles, metadata, coordinate systems, member
files, warnings and pixels (sha1 of blocks; whole images up to 64 MB).

    python tools/lif_model_parity.py
"""
import hashlib, os, sys, time, warnings
import numpy as np
import micro_reader
ROOT = os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy"))
EXTS = (".lif", ".lof", ".xlef", ".xlcf", ".xlif", ".lifext")
BUDGET = 64 << 20

def blocks(im):
    shape = im.shape
    if int(np.prod(shape, dtype=np.int64)) * im.dtype.itemsize <= BUDGET:
        return [tuple(slice(0, n) for n in shape)]
    keys = [tuple(slice(0, 1) for _ in shape[:-3 if len(shape) == 6 else -2]) + tuple(slice(0, n) for n in shape[-3 if len(shape) == 6 else -2:])]
    keys.append(tuple(slice(n - 1, n) for n in shape[:3]) + (slice(3, min(shape[3], 77)), slice(5, min(shape[4], 101))) + tuple(slice(0, n) for n in shape[5:]))
    return keys

def side(route, path, tiles):
    os.environ["MICRO_READER_LIF"] = route
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with micro_reader.open(path, tiles=tiles) as f:
                out = {"format": f.format, "systems": [s.id for s in f.coordinate_systems], "images": [],
                       "members": sorted(f._member_files())}
                for im in f.images:
                    src = getattr(im, "source", im)
                    e = [im.name, getattr(src, "_own_name", None), im.axes, tuple(im.shape), str(im.dtype), im.index,
                         [(t[0].index, t[1], t[2]) for t in getattr(src, "_tiles", [])]]
                    try:
                        e.append(repr(im.metadata))
                    except Exception as exc:
                        e.append("metadata: " + type(exc).__name__ + str(exc)[:200])
                    h = hashlib.sha1()
                    try:
                        for key in blocks(im):
                            a = np.ascontiguousarray(im[key]); h.update(str(a.shape).encode()); h.update(a.tobytes())
                        e.append(h.hexdigest())
                    except Exception as exc:
                        e.append("read: " + type(exc).__name__ + str(exc)[:200])
                    out["images"].append(e)
        except Exception as exc:
            out = {"error": f"{type(exc).__name__}: {exc}"}
    out["warnings"] = sorted({f"{type(w.message).__name__}: {w.message}" for w in caught})
    return out

files = []
for dp, dn, fn in os.walk(ROOT):
    for n in sorted(fn):
        if n.lower().endswith(EXTS):
            files.append(os.path.join(dp, n))
same = differ = errs = 0
t0 = time.time()
for p in files:
    for tiles in ("separate", "mosaic"):
        a = side("python", p, tiles); b = side("rust", p, tiles)
        if "error" in a: errs += 1
        if a == b: same += 1
        else:
            differ += 1
            print("DIFFER", p, tiles)
            for k in sorted(set(a) | set(b)):
                if a.get(k) != b.get(k):
                    av, bv = a.get(k), b.get(k)
                    if isinstance(av, list) and isinstance(bv, list) and len(av) == len(bv):
                        for x, y in zip(av, bv):
                            if x != y: print("   ", k, "\n     py:", str(x)[:500], "\n     rs:", str(y)[:500]); break
                    else:
                        print("   ", k, "\n     py:", str(av)[:500], "\n     rs:", str(bv)[:500])
print(f"{len(files)} files x 2: {same} same, {differ} differ ({errs} refused by Python), {time.time()-t0:.0f} s")
