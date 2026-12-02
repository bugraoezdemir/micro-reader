"""The TIFF port's stage 2a against tifffile (Workplan MR25, V-3 = a): every page.

    python -I tools/tiff_page_parity.py [--per-folder N] <folder or file> [...]

Per page of the IFD chain and per SubIFD: dtype, shape, axes, shaped, the layout
(rows per strip, tile size), compression, photometric, planar configuration,
predictor, sample format, bits per sample, fill order, extra samples, subfile type,
and every data offset and byte count, from micro_reader_core.tiff_pages (Rust) and
tifffile's TiffPage. Prints what differs per file and a summary.
"""
import logging
import os
import sys
import time

import micro_reader_core as core
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiff_parity import SUFFIXES, files              # noqa: E402

logging.getLogger("tifffile").setLevel(logging.CRITICAL)
ATTRS = ("dtype", "shape", "axes", "shaped", "rowsperstrip", "tilewidth", "tilelength", "tiledepth",
         "compression", "photometric", "planarconfig", "predictor", "sampleformat", "samplesperpixel",
         "fillorder", "imagedepth", "subfiletype", "bitspersample", "extrasamples", "dataoffsets",
         "databytecounts", "jpegheader")


def norm(page):
    out = {}
    for a in ATTRS:
        v = getattr(page, a)
        if a == "jpegheader":
            v = None if v is None else bytes(v)
        elif a == "dtype":
            v = None if v is None else str(v)
        elif a in ("shape", "shaped", "extrasamples", "dataoffsets", "databytecounts"):
            v = [int(x) for x in v]
        elif a == "bitspersample":
            v = [int(x) for x in v] if isinstance(v, tuple) else [int(v)]
        else:
            v = int(v) if not isinstance(v, str) else v
        out[a] = v
    return out


def python_side(path):
    out = []
    with tifffile.TiffFile(path) as tif:
        tif.pages.useframes = False
        tif.pages.cache = False
        for k, page in enumerate(tif.pages):
            out.append(norm(page))
            for j, off in enumerate(page.subifds or ()):
                tif.filehandle.seek(off)
                try:
                    out.append(norm(tifffile.TiffPage(tif, index=(k, j))))
                except Exception:                       # noqa: BLE001
                    continue
    return out


def compare(path):
    t = time.perf_counter()
    try:
        py, perr = python_side(path), None
    except Exception as exc:                            # noqa: BLE001
        py, perr = None, f"{type(exc).__name__}: {exc}"
    tp = time.perf_counter() - t
    t = time.perf_counter()
    try:
        rs, rerr = core.tiff_pages(path), None
    except Exception as exc:                            # noqa: BLE001
        rs, rerr = None, f"{type(exc).__name__}: {exc}"
    tr = time.perf_counter() - t
    if perr or rerr:
        return ("both refuse" if perr and rerr else "one refuses"), [f"tifffile: {perr}", f"rust: {rerr}"], tp, tr
    diffs = []
    if len(py) != len(rs):
        diffs.append(f"{len(py)} pages vs {len(rs)}")
    for k, (a, b) in enumerate(zip(py, rs)):
        for attr in ATTRS:
            if a[attr] != b[attr]:
                va, vb = a[attr], b[attr]
                if isinstance(va, list) and len(va) > 6:
                    va, vb = f"{len(va)} values {va[:3]}...", f"{len(vb)} values {vb[:3]}..."
                diffs.append(f"page {b['at']}: {attr} {va} vs {vb}")
        if len(diffs) > 6:
            break
    return ("same" if not diffs else "differs"), diffs, tp, tr


if __name__ == "__main__":
    per = int(sys.argv[sys.argv.index("--per-folder") + 1]) if "--per-folder" in sys.argv else 0
    counts, tp_all, tr_all = {}, 0.0, 0.0
    for path in files(sys.argv[1:], per):
        status, diffs, tp, tr = compare(path)
        counts[status] = counts.get(status, 0) + 1
        tp_all += tp
        tr_all += tr
        if status != "same":
            print(f"{status}: {path}", flush=True)
            for d in diffs[:6]:
                print(f"    {d}", flush=True)
    print(f"{sum(counts.values())} files: {counts}; tifffile {tp_all:.1f} s, Rust {tr_all:.1f} s")
