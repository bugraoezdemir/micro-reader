"""The CZI port's stage 1 against micro-reader's Python parser (Workplan RP1, V-3 = a).

    python -I tools/czi_parity.py <folder or file> [...]

For every CZI file: the subblock directory (every entry, field by field), the
check and recovery of damaged files, and the attachment directory, from
micro_reader_core.czi_structure (Rust) and from backends/czi.py's _directory,
_check (the sampled check of large files, then _recover) and _attachments. Prints
one line per file that differs, and a summary
with both parsers' times.
"""
import builtins
import os
import sys
import time

import micro_reader_core as core
from micro_reader.backends import czi

FIELDS = ("x", "y", "width", "height", "stored_width", "stored_height", "series", "mosaic",
          "order", "position", "compression", "pixel_type", "level0")


def python_side(path):
    with builtins.open(path, "rb") as fh:
        entries = czi._directory(fh)
        level0 = [e for e in entries if e.level0] or entries
        damage = czi._check(fh, path, level0)
        if damage:
            for e in level0:
                if e.key in damage["unresolved_keys"]:
                    e.position = -1
        attachments = czi._attachments(fh)
    return entries, damage, attachments


def compare(path):
    t = time.perf_counter()
    try:
        py = python_side(path)
        py_err = None
    except Exception as exc:                            # noqa: BLE001 - compared
        py, py_err = None, f"{type(exc).__name__}: {exc}"
    tp = time.perf_counter() - t
    t = time.perf_counter()
    try:
        rs = core.czi_structure(path)
        rs_err = None
    except Exception as exc:                            # noqa: BLE001
        rs, rs_err = None, f"{type(exc).__name__}: {exc}"
    tr = time.perf_counter() - t
    if py_err or rs_err:
        if py_err and rs_err:
            return "both fail", [f"python: {py_err[:120]}", f"rust: {rs_err[:120]}"], tp, tr
        return "one fails", [f"python: {py_err}", f"rust: {rs_err}"], tp, tr
    entries, damage, attachments = py
    diffs = []
    if len(entries) != len(rs["entries"]):
        diffs.append(f"{len(entries)} entries vs {len(rs['entries'])}")
    for e, r in zip(entries, rs["entries"]):
        for f in FIELDS:
            if getattr(e, f) != r[f]:
                diffs.append(f"entry {e.order}: {f} {getattr(e, f)!r} vs {r[f]!r}")
        if dict(e.plane) != dict(r["plane"]):
            diffs.append(f"entry {e.order}: plane {e.plane} vs {r['plane']}")
        if tuple(e.key) != tuple(r["key"]):
            diffs.append(f"entry {e.order}: key {e.key} vs {r['key']}")
        if len(diffs) > 5:
            break
    rd = rs["damage"]
    if bool(damage) != bool(rd):
        diffs.append(f"damage {bool(damage)} vs {bool(rd)}")
    elif damage:
        for k in ("first_bad_offset", "misplaced", "recovered", "unrecoverable", "shifts",
                  "series_affected", "series_unreadable"):
            if damage[k] != rd[k]:
                diffs.append(f"damage {k}: {damage[k]} vs {rd[k]}")
    if [tuple(a) for a in attachments] != [tuple(a[:2]) + (a[2], a[3]) for a in rs["attachments"]]:
        diffs.append(f"attachments {attachments} vs {rs['attachments']}")
    return ("same" if not diffs else "differs"), diffs, tp, tr


def files(args):
    for a in args:
        if os.path.isdir(a):
            for root, _, names in os.walk(a):
                for n in sorted(names):
                    if n.lower().endswith(".czi"):
                        yield os.path.join(root, n)
        else:
            yield a


if __name__ == "__main__":
    counts, tp_all, tr_all, entries = {}, 0.0, 0.0, 0
    for path in files(sys.argv[1:]):
        status, diffs, tp, tr = compare(path)
        counts[status] = counts.get(status, 0) + 1
        tp_all += tp
        tr_all += tr
        if status != "same":
            print(f"{status}: {path}")
            for d in diffs[:6]:
                print(f"    {d}")
    print(f"{sum(counts.values())} files: {counts}; Python {tp_all:.2f} s, Rust {tr_all:.2f} s")
