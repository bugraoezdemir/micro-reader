"""BigDataViewer real-data parity (Workplan MR5 / MR56): the h5py route
(MICRO_READER_HDF5=python, the reference) against the Rust model (micro_reader_core.H5Files,
backend "bdv") on every BigDataViewer XML of MICROSCOPY_DATA and the HDF5 files they name,
with tiles "separate" and "mosaic" and resolutions "base" and "all": backend, format,
images, names, axes, shapes, dtypes, indices, read units, members, metadata, coordinate
systems and transformations, the mosaic hint of the summary, warnings and pixels (sha1 of
blocks; whole images up to 64 MB). Refusals compare by message.

    python tools/bdv_model_parity.py
"""
import collections
import hashlib
import os
import time
import warnings

import numpy as np

import micro_reader

ROOT = os.environ.get("MICROSCOPY_DATA", r"C:\Users\oezdemir\Desktop\data\microscopy")
BUDGET = 64 << 20


def blocks(im):
    shape = im.shape
    if int(np.prod(shape, dtype=np.int64)) * im.dtype.itemsize <= BUDGET:
        return [tuple(slice(0, n) for n in shape)]
    lead = len(shape) - 2
    return [tuple(slice(0, 1) for _ in range(lead)) + tuple(slice(0, n) for n in shape[lead:]),
            tuple(slice(n - 1, n) for n in shape[:lead]) + (slice(3, min(shape[lead], 77)), slice(5, min(shape[lead + 1], 101)))]


def side(route, path, **kw):
    os.environ["MICRO_READER_HDF5"] = route
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with micro_reader.open(path, **kw) as f:
                out = {"backend": f.backend, "format": f.format, "images": [], "summary": repr(f)}
                try:
                    out["systems"] = [(s.id, s.estimated) for s in f.coordinate_systems]
                    out["edges"] = [(e.type, e.input, e.output, repr(e.parameters)) for e in f.coordinate_transformations]
                except Exception as exc:
                    out["systems"] = "declare " + type(exc).__name__ + str(exc)[:150]
                for im in f.images:
                    for lv in im.resolutions or [im]:
                        e = [lv.name, getattr(lv, "_own_name", None), lv.axes, tuple(lv.shape), str(lv.dtype), lv.index,
                             lv.read_unit, sorted(lv._member_paths()) if hasattr(lv, "_member_paths") else None]
                        try:
                            e.append(repr(lv.metadata))
                        except Exception as exc:
                            e.append("md " + type(exc).__name__ + str(exc)[:150])
                        h = hashlib.sha1()
                        try:
                            for key in blocks(lv):
                                a = np.ascontiguousarray(lv[key])
                                h.update(str(a.shape).encode())
                                h.update(a.tobytes())
                            e.append(h.hexdigest())
                        except Exception as exc:
                            e.append("read " + type(exc).__name__ + str(exc)[:150])
                        out["images"].append(e)
        except Exception as exc:
            out = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    out["warnings"] = sorted({f"{type(w.message).__name__}: {str(w.message)[:200]}" for w in caught})
    return out


def datasets():
    xmls = []
    for dp, _dn, fn in os.walk(ROOT):
        for f in sorted(fn):
            low = f.lower()
            if low.endswith(".xml") and not low.endswith(".settings.xml") and not f.startswith("._"):
                p = os.path.join(dp, f)
                try:
                    with open(p, "rb") as fh:
                        if b"<SpimData" in fh.read(1 << 16):        # other loaders: refusals compared
                            xmls.append(p)
                except OSError:
                    pass
    h5s = sorted({os.path.join(os.path.dirname(x), n) for x in xmls for n in os.listdir(os.path.dirname(x))
                  if n.lower().endswith(".h5") and not n.startswith("._")})
    return xmls + h5s


def main():
    files = datasets()
    c = collections.Counter()
    t0 = time.time()
    for p in files:
        for kw in ({}, {"resolutions": "all"}, {"tiles": "mosaic"}, {"tiles": "mosaic", "resolutions": "all"}):
            a, b = side("python", p, **kw), side("rust", p, **kw)
            c[("same" if a == b else "DIFFER", a.get("backend"), a.get("format"))] += 1
            if a != b:
                print("DIFFER", p, kw)
                for k in sorted(set(a) | set(b)):
                    if a.get(k) != b.get(k):
                        av, bv = a.get(k), b.get(k)
                        if isinstance(av, list) and isinstance(bv, list) and len(av) == len(bv):
                            for x, y in zip(av, bv):
                                if x != y:
                                    print("   ", k, "\n     py:", str(x)[:400], "\n     rs:", str(y)[:400])
                                    break
                        else:
                            print("   ", k, "\n     py:", str(av)[:400], "\n     rs:", str(bv)[:400])
    for k, v in sorted(c.items(), key=str):
        print(v, k)
    print(f"{len(files)} files, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
