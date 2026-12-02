"""MetaMorph and Micro-Manager model parity (Workplan MR56): the Python backends
(``MICRO_READER_METAMORPH=python``, ``MICRO_READER_MICROMANAGER=python``, TIFF members by
tifffile; the reference) against the Rust models (``=rust``, TIFF members on the Rust
route: images, parts, metadata and reads made in Rust) on every ``.nd`` set and
Micro-Manager ``metadata.txt`` of MICROSCOPY_DATA: the images (names, indexes, shapes,
types, parts, naming), their metadata, every warning, the pixels (a digest per image
and part), ``check_members`` and the side files.

    python tools/metamorph_mm_parity.py
"""
import hashlib
import os
import time
import warnings

import micro_reader
from micro_reader import _parts

ROOT = os.environ.get("MICROSCOPY_DATA", r"C:\Users\oezdemir\Desktop\data\microscopy")
ROUTES = {"python": {"MICRO_READER_METAMORPH": "python", "MICRO_READER_MICROMANAGER": "python",
                     "MICRO_READER_TIFF": "python"},
          "rust": {"MICRO_READER_METAMORPH": "rust", "MICRO_READER_MICROMANAGER": "rust",
                   "MICRO_READER_TIFF": "rust"}}


def sets():
    for dp, _dn, fn in os.walk(ROOT):
        for f in sorted(fn):
            path = os.path.join(dp, f)
            if f.lower().endswith(".nd") or f.lower() == "metadata.txt":
                head = _parts.read_head(path) or b""
                if f.lower().endswith(".nd") or b"Summary" in head[:4096]:
                    yield path


def caught(call):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            out = call()
        except Exception as exc:                        # noqa: BLE001 - compared, not hidden
            out = f"{type(exc).__name__}: {exc}"
    return out, [f"{type(x.message).__name__}: {x.message}" for x in w]


def image_facts(image):
    md, said = caught(lambda: image.metadata)
    pixels, read_said = caught(lambda: hashlib.sha1(image.read().tobytes()).hexdigest())
    return {"name": image.name, "index": dict(image.index), "axes": image.axes, "shape": tuple(image.shape),
            "dtype": str(image.dtype), "read_unit": image.read_unit, "own_name": getattr(image, "_own_name", None),
            "label": getattr(image, "_label", None), "metadata": md, "metadata warnings": said,
            "pixels": pixels, "read warnings": read_said}


def facts(path):
    def run():
        f = micro_reader.open(path)
        try:
            out = {"backend": f.backend, "format": f.format, "images": []}
            for image in f.images:
                one = image_facts(image)
                one["parts"] = [image_facts(p) for p in image.parts] if image.is_ragged else []
                out["images"].append(one)
            out["side files"] = sorted(f._side_files())
            out["check_members"] = caught(f.check_members)
            return out
        finally:
            f.close()
    return caught(run)


def on(route, path):
    saved = {k: os.environ.get(k) for k in ROUTES[route]}
    os.environ.update(ROUTES[route])
    try:
        return facts(path)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main():
    t0 = time.time()
    same = differ = 0
    for path in sets():
        a, b = on("python", path), on("rust", path)
        if a == b:
            same += 1
            out = a[0]
            n = len(out["images"]) if isinstance(out, dict) else out
            print("same  ", path, n)
        else:
            differ += 1
            print("DIFFER", path)
            if a[1] != b[1]:
                print("   warnings py:", a[1], "\n   warnings rs:", b[1])
            fa, fb = a[0], b[0]
            if isinstance(fa, dict) and isinstance(fb, dict):
                for k in fa:
                    if k != "images" and fa[k] != fb.get(k):
                        print("  ", k, "\n     py:", fa[k], "\n     rs:", fb.get(k))
                for ia, ib in zip(fa["images"], fb["images"]):
                    for k in ia:
                        if ia[k] != ib.get(k):
                            print("  ", ia["name"], k, "\n     py:", ia[k], "\n     rs:", ib.get(k))
                if len(fa["images"]) != len(fb["images"]):
                    print("   images:", len(fa["images"]), len(fb["images"]))
            else:
                print("   py:", fa, "\n   rs:", fb)
    print(f"{same} same, {differ} differ, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
