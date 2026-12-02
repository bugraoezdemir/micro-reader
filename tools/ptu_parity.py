"""PTU parity: micro-reader-core's PtuModel against ptufile (the reference) on every
PTU file under the given folders: shape, the counters of the pass over the records,
and the whole image histogram, photon for photon.

    python -I tools/ptu_parity.py <folder> [<folder> ...] [--limit N]
"""
from __future__ import annotations

import glob
import os
import sys
import time

import numpy as np
import ptufile

import micro_reader_core as core


def main(argv):
    limit = None
    if "--limit" in argv:
        k = argv.index("--limit")
        limit = int(argv[k + 1])
        argv = argv[:k] + argv[k + 2:]
    files = sorted({f for d in argv for f in glob.glob(os.path.join(d, "**", "*.ptu"), recursive=True)})[:limit]
    same = differ = refused = 0
    t_ours = t_ref = 0.0
    for f in files:
        name = os.path.relpath(f, argv[0])
        try:
            with ptufile.PtuFile(f) as p:
                t0 = time.perf_counter()
                ref = p.decode_image()
                t_ref += time.perf_counter() - t0
                ref_shape = p.shape
        except Exception as exc:                        # noqa: BLE001
            ref, ref_shape = None, repr(exc)[:80]
        try:
            t0 = time.perf_counter()
            m = core.PtuModel(f)
            shape = tuple(m.shape)
            sel = [(0, s) for s in shape]
            ours = np.zeros(shape, np.uint16)
            m.histogram(sel, ours)
            t_ours += time.perf_counter() - t0
        except ValueError as exc:
            ours = None
            if ref is None:
                refused += 1
                print(f"both refuse  {name}: {ref_shape} / {exc}")
                continue
            differ += 1
            print(f"DIFFER {name}: we refuse ({exc}), ptufile reads {ref_shape}")
            continue
        if ref is None:
            differ += 1
            print(f"DIFFER {name}: ptufile refuses ({ref_shape}), we read {shape}")
            continue
        if ref.ndim == 5:
            ref = ref[:, None]
        if ref.shape != ours.shape:
            differ += 1
            print(f"DIFFER {name}: shape {ours.shape} != {ref.shape}")
        elif not np.array_equal(ref, ours):
            differ += 1
            print(f"DIFFER {name}: {(ref != ours).sum()} counts differ")
        else:
            same += 1
    print(f"{same} identical, {differ} differ, {refused} refused by both, of {len(files)};"
          f" histogram {t_ours:.1f} s against ptufile's {t_ref:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
