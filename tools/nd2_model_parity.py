"""ND2 real-data parity (Workplan RP2 / MR56, decision V-3): the Python route
(MICRO_READER_ND2=python, the reference) against the Rust model (micro_reader_core.Nd2Files),
file by file: images, names, labels, axes, shapes, indices, read units, sample order, plates,
coordinate systems, warnings, metadata and pixels (sha1 of blocks; whole images up to 64 MB).
Version 2 / 3 files alone and with plates=True (a well-plate run once per folder).

    python tools/nd2_model_parity.py [folder ...]     # default: the ND2 folders of
                                                       # MICROSCOPY_DATA
"""
import hashlib
import os
import sys
import time
import warnings

import numpy as np

import micro_reader

ROOT = os.environ.get("MICROSCOPY_DATA", os.path.expanduser("~/Desktop/data/microscopy"))
MAGIC = bytes.fromhex("dacebe0a")
PIXEL_BUDGET = 64 << 20        # bytes of pixels hashed per image at most


def blocks(image):
    """Keys of the blocks hashed: the whole image when small, else the first and last
    frame of every channel, plus a corner rectangle."""
    shape = image.shape
    nbytes = int(np.prod(shape, dtype=np.int64)) * image.dtype.itemsize
    if nbytes <= PIXEL_BUDGET:
        return [tuple(slice(0, n) for n in shape)]
    t, c, z = shape[:3]
    keys = []
    for ti in sorted({0, t - 1}):
        for zi in sorted({0, z - 1}):
            keys.append((ti, slice(0, c), zi) + tuple(slice(0, n) for n in shape[3:]))
    keys.append((0, slice(0, c), 0, slice(3, min(shape[3], 77)), slice(5, min(shape[4], 101)))
                + tuple(slice(0, n) for n in shape[5:]))
    return keys


def side(route, path, plates):
    os.environ["MICRO_READER_ND2"] = route
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with micro_reader.open(path, plates=plates) as f:
                out = {"format": f.format, "systems": [s.id for s in f.coordinate_systems],
                       "plates": repr(f.plates), "images": []}
                for im in f.images:
                    e = [im.name, getattr(im, "_label", None), im.axes, tuple(im.shape), str(im.dtype),
                         im.index, im.read_unit, getattr(im, "sample_order", None)]
                    try:
                        e.append(repr(im.metadata))
                    except Exception as exc:          # noqa: BLE001
                        e.append("metadata: " + type(exc).__name__)
                    h = hashlib.sha1()
                    for key in blocks(im):
                        a = np.ascontiguousarray(im[key])
                        h.update(str(a.shape).encode())
                        h.update(a.tobytes())
                    e.append(h.hexdigest())
                    e.append(sorted(im._member_paths()) if getattr(im, "_member_paths", None) else None)
                    out["images"].append(e)
        except Exception as exc:                      # noqa: BLE001
            out = {"error": f"{type(exc).__name__}: {exc}"}
    out["warnings"] = sorted({f"{type(w.message).__name__}: {w.message}" for w in caught})
    return out


def main():
    where = sys.argv[1:] or [os.path.join(ROOT, "formats", "nd2"), os.path.join(ROOT, "own"),
                             os.path.join(ROOT, "plates", "nd2")]
    files = []
    for top in where:
        for dp, dn, fn in os.walk(top):
            for name in sorted(fn):
                if name.lower().endswith(".nd2"):
                    p = os.path.join(dp, name)
                    with open(p, "rb") as fh:
                        if fh.read(4) == MAGIC:
                            files.append(p)
    same = differ = 0
    runs_done = set()
    t0 = time.time()
    for p in files:
        cases = [False]
        from micro_reader.backends._nd2_run import RUN_FILE
        folder = os.path.dirname(p)
        if RUN_FILE.match(os.path.basename(p)):
            if folder not in runs_done:
                runs_done.add(folder)
                cases.append(True)
        else:
            cases.append(True)
        for plates in cases:
            a = side("python", p, plates)
            b = side("rust", p, plates)
            if a == b:
                same += 1
            else:
                differ += 1
                print("DIFFER", p, "plates" if plates else "")
                for k in sorted(set(a) | set(b)):
                    if a.get(k) != b.get(k):
                        print("  ", k, "\n     py:", str(a.get(k))[:600], "\n     rs:", str(b.get(k))[:600])
    print(f"{len(files)} files ({len(runs_done)} runs): {same} same, {differ} differ, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
