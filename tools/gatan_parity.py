"""Gatan DM parity: micro-reader's gatan backend against ncempy (the reference) on every
.dm3 / .dm4 under the given folders: the images (thumbnail left out), their pixels and
pixel sizes.

    python -I tools/gatan_parity.py <folder> [<folder> ...]
"""
from __future__ import annotations

import glob
import os
import sys
import time

import numpy as np
from ncempy.io import dm

import micro_reader


def main(argv):
    files = sorted({f for d in argv for pat in ("*.dm3", "*.dm4")
                    for f in glob.glob(os.path.join(d, "**", pat), recursive=True)})
    same = differ = 0
    t_ours = t_ref = 0.0
    for f in files:
        name = os.path.basename(f)
        t0 = time.perf_counter()
        with dm.fileDM(f) as d:
            refs = []
            for k in range(d.numObjects):
                if d.thumbnail and k == 0:
                    continue
                ds = d.getDataset(k - (1 if d.thumbnail else 0))
                refs.append((ds["data"], ds["pixelSize"], ds["pixelUnit"]))
        t_ref += time.perf_counter() - t0
        t0 = time.perf_counter()
        with micro_reader.open(f) as m:
            ours = [(np.asarray(im[:]), im.metadata.pixel_sizes) for im in m.images if getattr(im, "_role", None) != "thumbnail"]
        t_ours += time.perf_counter() - t0
        bad = []
        if len(ours) != len(refs):
            bad.append(f"{len(ours)} images, ncempy {len(refs)}")
        for (a, sizes), (r, px, units) in zip(ours, refs):
            a = a.reshape(r.shape) if a.size == r.size else a
            if a.shape != r.shape or not np.array_equal(a, r):
                bad.append(f"pixels differ ({a.shape} vs {r.shape})")
            if "x" in sizes and abs(sizes["x"].value - float(px[-1])) > 1e-6 * abs(float(px[-1])):
                bad.append(f"pixel size {sizes['x']} vs {px[-1]} {units[-1]}")
        if bad:
            differ += 1
            print(f"DIFFER {name}: {'; '.join(bad)}")
        else:
            same += 1
    print(f"{same} identical, {differ} differ, of {len(files)}; read {t_ours:.1f} s against ncempy's {t_ref:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
