"""Columbus owner-rule parity (Workplan MR56 / MR19): ``columbus.owner`` on the Python
route (the reference) against the Rust rule (``MICRO_READER_HARMONY=rust``) for every
file and folder of MICROSCOPY_DATA (or the folder given): the part and the warnings.

    python tools/columbus_owner_parity.py [folder]
"""
import os
import sys
import warnings

from micro_reader import _parts
from micro_reader.backends import columbus

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("MICROSCOPY_DATA", r"C:\Users\oezdemir\Desktop\data\microscopy")


def answer(route, path, head):
    os.environ["MICRO_READER_HARMONY"] = route
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            p = columbus.owner(path, head)
            out = None if p is None else (p.main, p.expected, p.standalone, p.member, p.hint)
        except Exception as exc:                        # noqa: BLE001 - compared
            out = f"{type(exc).__name__}: {exc}"
    return out, [str(x.message) for x in w]


same = differ = parts = 0
for dp, dn, fn in os.walk(ROOT):
    for name, is_dir in [(d, True) for d in dn] + [(f, False) for f in fn]:
        path = os.path.join(dp, name)
        head = None if is_dir else (_parts.read_head(path) or b"")
        a, b = answer("python", path, head), answer("rust", path, head)
        if a == b:
            same += 1
            parts += a[0] is not None
        else:
            differ += 1
            if differ <= 20:
                print("DIFFER", path, "\n   py:", a, "\n   rs:", b)
print(f"{same} same ({parts} parts), {differ} differ")
