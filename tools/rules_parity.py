"""Rules parity (Workplan MR19 / MR56): every backend rule moved to Rust by
``backends._rules.rule`` -- sniffs, ``may_index``, ``may_own`` and owner rules -- on the
Python route (the function itself, ``__wrapped__``: the reference) against the Rust route
(every switch ``rust``), for every file and folder of MICROSCOPY_DATA (or the folder
given): the answer, the part, the warnings and the errors.

    python tools/rules_parity.py [folder]
"""
import collections
import os
import sys
import time
import warnings

from micro_reader import _groups, _parts, _registry
from micro_reader.backends import _rules

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("MICROSCOPY_DATA", r"C:\Users\oezdemir\Desktop\data\microscopy")
for switch in {s for s in _rules.SWITCHES.values() if s}:
    os.environ[f"MICRO_READER_{switch}"] = "rust"

RULES = [(b, fn, getattr(b, fn)) for b in _registry.BACKENDS for fn in ("sniff", "may_index", "may_own", "owner")
         if hasattr(getattr(b, fn, None), "__wrapped__")]


def answer(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = call()
            if isinstance(out, _parts.Part):
                out = (out.main, out.expected, out.standalone, out.member, out.hint)
        except Exception as exc:                        # noqa: BLE001 - compared
            out = f"{type(exc).__name__}: {exc}"
    return out, sorted(f"{type(w.message).__name__}: {w.message}" for w in caught)


def main():
    t0 = time.time()
    count = collections.Counter()
    shown = 0
    folders = _groups._Folders()
    for dp, dn, fn in os.walk(ROOT):
        folder = os.path.abspath(dp)
        entries = [(os.path.join(dp, d), d, True) for d in sorted(dn)] + [(os.path.join(dp, f), f, False) for f in sorted(fn)]
        for path, name, is_dir in entries:
            head = None
            if not is_dir:
                try:
                    head = _parts.read_head(path)
                except OSError:
                    head = b""
            for b, kind, f in RULES:
                if is_dir and kind != "owner":
                    continue
                if kind == "sniff":
                    args = (head, path)
                elif kind == "may_index":
                    args = (name,)
                elif kind == "may_own":
                    args = (folder, name, folders)
                else:
                    args = (path, head)
                a, r = answer(lambda: f.__wrapped__(*args)), answer(lambda: f(*args))
                key = f"{b.NAME}.{kind}"
                if a == r:
                    count[(key, "same")] += 1
                    count[(key, "yes")] += bool(a[0])
                else:
                    count[(key, "DIFFER")] += 1
                    if shown < 40:
                        shown += 1
                        print("DIFFER", key, path, "\n   py:", a, "\n   rs:", r)
    keys = sorted({k for k, _ in count})
    for k in keys:
        print(f"{k:24s} same {count[(k, 'same')]:7d}  yes {count[(k, 'yes')]:6d}  DIFFER {count[(k, 'DIFFER')]}")
    print(f"{sum(v for (k, s), v in count.items() if s == 'same')} same, "
          f"{sum(v for (k, s), v in count.items() if s == 'DIFFER')} differ, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
