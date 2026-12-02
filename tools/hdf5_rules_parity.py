"""HDF5 rules parity (Workplan MR5 / MR19 / MR56): the Python rules (MICRO_READER_HDF5=python,
h5py for the layout; the reference) against the Rust ones (micro_reader_core) on every file
and folder of MICROSCOPY_DATA: the sniffs of bdv, ilastik, hdf5 and ims, the layout
(``_hdf5.kind``) of HDF5 files, ``ims.may_own`` / ``luxendo.may_own``, ``ims.owner`` /
``luxendo.owner`` (parts and warnings) and ``luxendo.sniff_folder``.

    python tools/hdf5_rules_parity.py
"""
import collections
import os
import time
import warnings

from micro_reader import _groups, _parts
from micro_reader.backends import _hdf5, bdv, hdf5, ilastik, ims, luxendo

ROOT = os.environ.get("MICROSCOPY_DATA", r"C:\Users\oezdemir\Desktop\data\microscopy")
SNIFFS = {"bdv": bdv.sniff, "ilastik": ilastik.sniff, "hdf5": hdf5.sniff, "ims": ims.sniff}
OWNERS = {"ims": ims.owner, "luxendo": luxendo.owner}


def answer(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = call()
            if isinstance(out, _parts.Part):
                out = (out.main, out.expected, out.standalone, out.member, out.hint)
        except Exception as exc:
            out = f"{type(exc).__name__}: {exc}"
    return out, sorted(f"{type(w.message).__name__}: {w.message}" for w in caught)


def rules(route, path, head, folder, name, folders, is_dir):
    os.environ["MICRO_READER_HDF5"] = route
    out = {}
    if is_dir:
        out["sniff_folder"] = answer(lambda: luxendo.sniff_folder(path))
        out["luxendo.owner"] = answer(lambda: luxendo.owner(path, None))
        return out
    for k, f in SNIFFS.items():
        out["sniff " + k] = answer(lambda f=f: f(head, path))
    if _hdf5.is_hdf5(head):
        out["kind"] = answer(lambda: _hdf5.kind(path))
    out["ims.may_own"] = answer(lambda: ims.may_own(folder, name, folders))
    out["luxendo.may_own"] = answer(lambda: luxendo.may_own(folder, name, folders))
    for k, f in OWNERS.items():
        out[k + ".owner"] = answer(lambda f=f: f(path, head))
    return out


def main():
    c = collections.Counter()
    t0 = time.time()
    shown = 0
    folders = _groups._Folders()
    for dp, dn, fn in os.walk(ROOT):
        entries = [(os.path.join(dp, d), d, True) for d in sorted(dn)] + \
                  [(os.path.join(dp, f), f, False) for f in sorted(fn)]
        for path, name, is_dir in entries:
            head = None if is_dir else (_parts.read_head(path) or b"")
            folder = os.path.abspath(dp)
            a = rules("python", path, head, folder, name, folders, is_dir)
            b = rules("rust", path, head, folder, name, folders, is_dir)
            for k in a:
                same = a[k] == b.get(k)
                c[(k, "same" if same else "DIFFER")] += 1
                if not same and shown < 40:
                    shown += 1
                    print("DIFFER", k, path, "\n   py:", a[k], "\n   rs:", b.get(k))
    for k, v in sorted(c.items()):
        print(v, k)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
