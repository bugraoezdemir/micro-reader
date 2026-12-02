"""The TIFF port's stage 3a against tifffile (Workplan MR25, V-3 = a): tag values.

    python -I tools/tiff_tag_parity.py [--per-folder N] [--pages N] <folder or file> [...]

Per file, for the first pages of the IFD chain (default 4) and their SubIFDs, every
tag's value from the Rust port against tifffile's `TiffTag.value`, except the tags
with readers of their own (UIC, CZ_LSMINFO, ...), which the metadata stage checks.
"""
import collections
import logging
import os
import sys
import warnings

import micro_reader_core as core
import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiff_parity import files                       # noqa: E402

logging.getLogger("tifffile").setLevel(logging.CRITICAL)
warnings.simplefilter("ignore")


def plain(v):
    if isinstance(v, np.ndarray):
        return ("array", v.tolist())
    if isinstance(v, tuple):
        return tuple(int(x) if isinstance(x, (int, np.integer)) else x for x in v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return v


def theirs(path, n):
    out = []
    with tifffile.TiffFile(path) as tif:
        tif.pages.useframes = False
        for k, page in enumerate(tif.pages):
            if k >= n:
                break
            pages = [page]
            for off in (page.subifds or ()):
                if off < 8:
                    continue
                try:
                    tif.filehandle.seek(off)
                    pages.append(tifffile.TiffPage(tif, (page.index, len(pages) - 1)))
                except Exception:                          # noqa: BLE001
                    pass
            for p in pages:
                tags = []
                for t in p.tags:
                    if t.code in tifffile.TIFF.TAG_READERS:
                        tags.append((t.code, ("reader",)))
                        continue
                    try:
                        tags.append((t.code, plain(t.value)))
                    except Exception as exc:                # noqa: BLE001
                        tags.append((t.code, ("error", type(exc).__name__)))
                out.append(tags)
    return out


def mine(path, n):
    out = []
    for tags in core.tiff_tags(path, n):
        row = []
        for code, v in tags:
            if isinstance(v, list):
                v = ("array", v)
            elif isinstance(v, tuple) and v[:1] == ("error",):
                v = ("error", "TiffFileError")
            row.append((code, v))
        out.append(row)
    return out


def same(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (a != a and b != b)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b if not isinstance(a, bool) else a == b


def compare(path, n):
    try:
        py = theirs(path, n)
    except Exception as exc:                                # noqa: BLE001
        return "tifffile fails", [str(exc)[:100]]
    try:
        rs = mine(path, n)
    except Exception as exc:                                # noqa: BLE001
        return "rust fails", [str(exc)[:100]]
    diffs = []
    if len(py) != len(rs):
        diffs.append(f"{len(py)} pages vs {len(rs)}")
    for k, (a, b) in enumerate(zip(py, rs)):
        if [c for c, _ in a] != [c for c, _ in b]:
            diffs.append(f"page {k}: tag codes differ")
            continue
        for (code, va), (_, vb) in zip(a, b):
            if not same(va, vb):
                diffs.append(f"page {k} tag {code}: {repr(va)[:80]} vs {repr(vb)[:80]}")
    return ("same" if not diffs else "differs"), diffs


if __name__ == "__main__":
    args = sys.argv[1:]
    per = int(args[args.index("--per-folder") + 1]) if "--per-folder" in args else 0
    n = int(args[args.index("--pages") + 1]) if "--pages" in args else 4
    counts = collections.Counter()
    for path in files(args, per):
        status, diffs = compare(path, n)
        counts[status] += 1
        if status != "same":
            print(f"{status}: {path}", flush=True)
            for d in diffs[:4]:
                print(f"    {d}", flush=True)
    print(dict(counts))
