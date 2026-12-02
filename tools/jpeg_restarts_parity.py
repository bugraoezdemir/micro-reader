"""JPEG restart-index parity (Workplan MR56): ``_jpeg_restarts.RestartIndex.build`` in
Python (the reference) against Rust (``rust=True``) on every JPEG of MICROSCOPY_DATA (or
the folder given): whether it can be cut, the index's fields, the bands, and every band's
codestream, byte for byte.

    python tools/jpeg_restarts_parity.py [folder]
"""
import os
import sys

from micro_reader._jpeg_restarts import RestartIndex

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("MICROSCOPY_DATA", r"C:\Users\oezdemir\Desktop\data\microscopy")
same = differ = cut = 0
for dp, _dn, fn in os.walk(ROOT):
    for f in fn:
        if not f.lower().endswith((".jpg", ".jpeg", ".jpe", ".jfif")):
            continue
        path = os.path.join(dp, f)
        if os.path.getsize(path) > 1 << 30:
            continue
        data = open(path, "rb").read()
        try:
            a = RestartIndex.build(data)
        except Exception as exc:                       # noqa: BLE001 - the reference raised
            a = f"{type(exc).__name__}"
        b = RestartIndex.build(data, rust=True)
        if isinstance(a, str) or a is None or b is None:
            ok = (a is None or isinstance(a, str)) and b is None
        else:
            ok = all(getattr(a, k) == getattr(b, k) for k in ("height", "width", "mcu_rows", "mcu_height", "group"))
            ok = ok and a.smallest_band(3 * a.width) == b.smallest_band(3 * a.width)
            read = lambda s, e: data[s:e]                # noqa: E731
            for groups in (1, 3):
                bands_a, bands_b = list(a.bands(0, a.height, groups)), list(b.bands(0, a.height, groups))
                ok = ok and bands_a == [tuple(x) for x in bands_b]
                for g0, g1 in bands_a:
                    ca, cb = a.codestream(read, g0, g1), b.codestream(read, g0, g1)
                    ok = ok and (ca[0], ca[1], ca[2]) == (bytes(cb[0]), cb[1], cb[2])
            cut += 1
        same += ok
        differ += not ok
        if not ok:
            print("DIFFER", path, a, b)
print(f"{same} same ({cut} cut at restart markers), {differ} differ")
