"""ICS read parity (Workplan MR56: gzip pixels inflated in Rust): the Python route
(``MICRO_READER_ICS=python``, ``_stream``; the reference) against the Rust route on every
ICS file of MICROSCOPY_DATA (or the paths given): the whole image, then random regions in
random order (backward jumps resume from checkpoints), each block's pixels and read count.

    python tools/ics_gzip_parity.py [path ...]
"""
import glob
import os
import sys

import numpy as np

import micro_reader

ROOT = os.environ.get("MICROSCOPY_DATA", r"C:\Users\oezdemir\Desktop\data\microscopy")


def blocks(shape, rng, n=24):
    out = [tuple(slice(0, s) for s in shape)]
    for _ in range(n):
        b = []
        for k, s in enumerate(shape):
            if k < len(shape) - 2 and rng.random() < 0.5:
                a = int(rng.integers(0, s))
                b.append(slice(a, a + 1))
            else:
                a, c = sorted(int(v) for v in rng.integers(0, s + 1, 2))
                a = min(a, s - 1)
                b.append(slice(a, max(c, a + 1)))
        out.append(tuple(b))
    return out


def run(route, path, regions):
    os.environ["MICRO_READER_ICS"] = route
    with micro_reader.open(path) as f:
        image = getattr(f.images[0], "source", f.images[0])   # behind an axes wrapper
        gz = image._deflate is not None
        got = []
        for b in regions:
            data, n = image._read_block(b)
            got.append((data.copy(), int(n)))
        return gz, f.images[0].metadata, got


def main():
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, "**", "*.ics"), recursive=True))
    same = 0
    for path in paths:
        refused = []
        for route in ("python", "rust"):
            os.environ["MICRO_READER_ICS"] = route
            try:
                with micro_reader.open(path) as f:
                    shape = getattr(f.images[0], "source", f.images[0]).shape
            except Exception as exc:                    # noqa: BLE001 - compared
                refused.append(f"{type(exc).__name__}: {exc}")
        if refused:
            ok = len(refused) == 2 and refused[0] == refused[1]
            same += ok
            print("same  " if ok else "DIFFER", "refused", refused[0][:90], path)
            continue
        regions = blocks(shape, np.random.default_rng(len(path)))
        gz, ma, a = run("python", path, regions)
        _, mb, b = run("rust", path, regions)
        ok = ma == mb and all(x[1] == y[1] and np.array_equal(x[0], y[0]) for x, y in zip(a, b))
        same += ok
        print("same  " if ok else "DIFFER", "gzip" if gz else "raw ", shape, path)
    print(f"{same} of {len(paths)} same")


if __name__ == "__main__":
    main()
