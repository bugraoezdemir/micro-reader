"""The read engine's HDF5 filter pipeline (micro_reader_core.hdf5_decode,
core/src/hdf5_filters.rs) against backends/_hdf5.py ``Layout.decode``, chunk by chunk
(Workplan MR5).

    python -I tools/h5_chunk_parity.py [--max N] <folder or file> [...]

Every chunk of every chunked dataset Layout.native decodes (at most N per dataset,
default all): the stored bytes decoded both ways must be the same bytes, or both
refuse. Prints what differs, the filter pipelines seen, and both decoders' times.
"""
import collections
import os
import sys
import time

import numpy as np

import micro_reader_core as core
from micro_reader.backends import _hdf5, _h5_rust

SUFFIXES = (".ims", ".h5", ".hdf5", ".hdf", ".he5")
MAX = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None


def main(paths):
    files = []
    for root in paths:
        if os.path.isfile(root):
            files.append(root)
        for d, _, names in os.walk(root):
            files += [os.path.join(d, n) for n in names if n.lower().endswith(SUFFIXES)]
    count = collections.Counter()
    pipelines = collections.Counter()
    times = [0.0, 0.0]
    for path in sorted(files):
        try:
            f = _h5_rust.File(path, "r")
        except OSError:
            continue
        if not isinstance(f, _h5_rust._Group):
            f.close()
            continue
        datasets = []
        f.visititems(lambda n, o: datasets.append(o) if isinstance(o, _h5_rust._Dataset) and o.chunks else None)
        with open(path, "rb") as fh:
            for ds in datasets:
                layout = _hdf5.Layout(ds)
                if not layout.native or layout.dtype.itemsize not in (1, 2, 4, 8):
                    count["not native"] += 1
                    continue
                pipelines[tuple(layout.filters)] += 1
                filters = [(int(i), [int(v) for v in p]) for i, p in zip(layout.filters, layout.parameters)]
                for k, (origin, address, size, mask) in enumerate(ds._chunks()):
                    if MAX is not None and k >= MAX:
                        break
                    fh.seek(address)
                    data = fh.read(size)
                    t = time.perf_counter()
                    try:
                        py = layout.decode(data, mask, origin).tobytes()
                    except Exception as exc:                # noqa: BLE001
                        py = ("error", type(exc).__name__)
                    times[0] += time.perf_counter() - t
                    t = time.perf_counter()
                    try:
                        rs = core.hdf5_decode(filters, data, mask, layout.dtype.itemsize, layout.chunk_nbytes)
                    except ValueError:
                        rs = ("error", "CorruptFileError")
                    times[1] += time.perf_counter() - t
                    if py == rs or (isinstance(py, tuple) and isinstance(rs, tuple)):
                        count["same"] += 1
                    else:
                        count["differ"] += 1
                        if count["differ"] <= 10:
                            print("DIFFER", path, ds.name, origin, layout.filters, str(py)[:80], str(rs)[:80])
        f.close()
    print(dict(count), dict(pipelines), f"python {times[0]:.2f} s, rust {times[1]:.2f} s")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--max" in args:
        k = args.index("--max")
        del args[k:k + 2]
    main(args)
