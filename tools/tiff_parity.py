"""The TIFF port's stage 1 against tifffile (Workplan MR25, V-3 = a).

    python -I tools/tiff_parity.py [--per-folder N] <folder or file> [...]

For every TIFF-family file (.tif .tiff .svs .ndpi .scn .bif .qptiff .lsm .stk .btf
.tf8 .tf2 .gel), every IFD of the chain and every SubIFD: its offset, and per tag
the code, data type, count, value offset and, for integer tags, the values, from
micro_reader_core.tiff_structure (Rust) and from tifffile (TiffPage.tags).
--per-folder N: at most N files of each folder (plate folders hold thousands of
planes of one layout). Prints the files that differ and a summary with both times.
"""
import logging
import os
import sys
import time

import micro_reader_core as core
import tifffile

SUFFIXES = (".tif", ".tiff", ".svs", ".ndpi", ".scn", ".bif", ".qptiff", ".lsm", ".stk", ".btf",
            ".tf8", ".tf2", ".gel")
logging.getLogger("tifffile").setLevel(logging.CRITICAL)


def page_tags(page):
    tags, values = [], {}
    for tag in page.tags.values():
        tags.append((tag.code, int(tag.dtype), tag.count, tag.valueoffset))
        if int(tag.dtype) in (1, 3, 4, 13, 16, 18) and tag.count <= 1 << 20:    # unsigned (stored values)
            v = tag.value
            if isinstance(v, (bytes, bytearray)):
                v = list(v)
            elif isinstance(v, (tuple, list)):
                v = [int(x) for x in v] if all(isinstance(x, int) for x in v) else None
            elif isinstance(v, int):
                v = [int(v)]
            else:
                v = None
            if v is not None:
                values[tag.code] = v
    return tags, values


def python_side(path):
    out = []
    with tifffile.TiffFile(path) as tif:
        tif.pages.useframes = False
        tif.pages.cache = False
        for page in tif.pages:
            tags, values = page_tags(page)
            subs = []
            for off in (page.subifds or ()):
                tif.filehandle.seek(off)
                try:
                    sub = tifffile.TiffPage(tif, index=0)
                except Exception:                       # noqa: BLE001 - as the Rust side
                    continue
                st, sv = page_tags(sub)
                subs.append((off, st, sv))
            out.append((page.offset, tags, values, subs))
        kind = (tif.tiff.byteorder == "<", tif.tiff.version == 43, tif.is_ndpi)
    return kind, out


def compare(path):
    t = time.perf_counter()
    try:
        kind, py = python_side(path)
        perr = None
    except Exception as exc:                            # noqa: BLE001 - compared
        perr = f"{type(exc).__name__}: {exc}"
    tp = time.perf_counter() - t
    t = time.perf_counter()
    try:
        rs = core.tiff_structure(path)
        rerr = None
    except Exception as exc:                            # noqa: BLE001
        rerr = f"{type(exc).__name__}: {exc}"
    tr = time.perf_counter() - t
    if perr or rerr:
        if perr and rerr:
            return "both refuse", [perr[:100], rerr[:100]], tp, tr
        return "one refuses", [f"tifffile: {perr}", f"rust: {rerr}"], tp, tr
    diffs = []
    if kind != (rs["little"], rs["big"], rs["ndpi"]):
        diffs.append(f"kind {kind} vs {(rs['little'], rs['big'], rs['ndpi'])}")
    if len(py) != len(rs["ifds"]):
        diffs.append(f"{len(py)} pages vs {len(rs['ifds'])} IFDs ({rs['warnings']})")
    for k, ((off, tags, values, subs), r) in enumerate(zip(py, rs["ifds"])):
        if off != r["offset"]:
            diffs.append(f"page {k}: offset {off} vs {r['offset']}")
        rt = [tuple(x) for x in r["tags"]]
        if sorted(tags) != sorted(rt):
            missing = sorted(set(tags) - set(rt))[:3]
            extra = sorted(set(rt) - set(tags))[:3]
            diffs.append(f"page {k}: tags differ: tifffile only {missing}, rust only {extra}")
        for code, v in values.items():
            if r["values"].get(code) != v:
                diffs.append(f"page {k}: tag {code} values differ")
                break
        if len(subs) != len(r["subifds"]):
            diffs.append(f"page {k}: {len(subs)} SubIFDs vs {len(r['subifds'])}")
        for (soff, st, sv), sr in zip(subs, r["subifds"]):
            if soff != sr["offset"] or sorted(st) != sorted(tuple(x) for x in sr["tags"]):
                diffs.append(f"page {k}: SubIFD @{soff} differs")
        if len(diffs) > 6:
            break
    return ("same" if not diffs else "differs"), diffs, tp, tr


def files(args, per_folder):
    for a in args:
        if os.path.isdir(a):
            for root, _, names in os.walk(a):
                chosen = [n for n in sorted(names) if n.lower().endswith(SUFFIXES)]
                if per_folder:
                    chosen = chosen[:per_folder]
                for n in chosen:
                    yield os.path.join(root, n)
        elif not a.startswith("--") and not a.isdigit():
            yield a


if __name__ == "__main__":
    per = 0
    if "--per-folder" in sys.argv:
        per = int(sys.argv[sys.argv.index("--per-folder") + 1])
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
