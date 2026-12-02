"""The TIFF port read end to end against tifffile (Workplan MR25, V-3 = a).

    python -I tools/tiff_model_parity.py [--per-folder N] [--quick] [--no-plates] [--env NAME] [--ext .a,.b] <folder or file> [...]

Every TIFF-family file opened with micro_reader.open twice: on tifffile
(MICRO_READER_TIFF=python) and on the Rust model (MICRO_READER_TIFF=rust, files
it does not serve yet fall back to tifffile and are counted apart). Compared: the
backend, format, the images (name, index, axes, shape, dtype, their resolution
levels), the metadata (pixel sizes, position, coordinate system, channels) and the
pixels (a small level whole, else regions at the corner, middle and end of the
first and last plane; --quick: level 0 only; --no-plates: opened with plates=False).
Prints what differs and a summary.
"""
import collections
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiff_parity import files                       # noqa: E402

import micro_reader                                  # noqa: E402
from micro_reader import _routes                     # noqa: E402

WHOLE_BYTES = 32 << 20
QUICK = "--quick" in sys.argv
#: --no-plates: open with plates=False (default True: point plates, well-plate runs)
NO_PLATES = "--no-plates" in sys.argv
#: the switch compared (--env NAME): MICRO_READER_TIFF, MICRO_READER_ND2, ...
ENV = sys.argv[sys.argv.index("--env") + 1] if "--env" in sys.argv else "MICRO_READER_TIFF"
#: the files compared (--ext .nd2,.xyz); default: the TIFF family
EXTS = tuple(sys.argv[sys.argv.index("--ext") + 1].split(",")) if "--ext" in sys.argv else None


#: modules of the Rust models (ND2, Leica, CZI, the HDF5 family, TIFF); MetaMorph / Micro-Manager: _NDModelImage /
#: _MMModelImage (their plain _NDImage / _MMImage are the Python route, or a fallback to it)
RUST_MODULES = ("_nd2_model", "_lif_model", "_czi_rust", "_h5_model", "_tiff_model")


def on_rust(f) -> bool:
    """Whether *f* was read on a Rust model (not a fallback to the Python reader)."""
    if type(getattr(f, "_tif", None)).__name__ == "RustTiffFile":
        return True
    nd2 = getattr(f, "_nd2", None)
    if type(nd2).__name__ == "RustNd2Parser":
        return nd2.engine_ready()
    if _routes.rust(ENV.removeprefix("MICRO_READER_")) and ENV == "MICRO_READER_HDF5":
        return True                     # every HDF5 file goes through the stand-in
    # the formats whose whole model is in Rust (their File / Image classes live in these modules)
    if type(f).__module__.rsplit(".", 1)[-1] in RUST_MODULES:
        return True
    first = f.images[0] if f.images else None
    candidates = []
    for image in f.images:
        image = getattr(image, "source", image)                  # an AxesImage's own image
        candidates += [image] + list(getattr(image, "_parts", None) or [])   # a LambdaStack's bands
    for image in candidates:
        name = type(image).__name__
        if type(image).__module__.rsplit(".", 1)[-1] in RUST_MODULES or name in ("_NDModelImage", "_MMModelImage", "_RustCompanionImage"):
            return True
        if name in ("RustOirImage", "RustVsiImage", "RustOifImage", "RustHarmonyImage", "RustCellomicsImage", "RustJdceImage", "RustCVImage", "RustFlexImage", "RustMrcImage", "RustDvImage", "RustKlbImage", "RustIcsImage") or (
                (name, ENV) in (("_InCellImage", "MICRO_READER_INCELL"), ("_MetaXpressImage", "MICRO_READER_METAXPRESS"),
                                ("_CompanionImage", "MICRO_READER_COMPANION"), ("_MemberImage", "MICRO_READER_COMPANION"),
                                ("_OldScanrImage", "MICRO_READER_SCANR"),
                                ("_NdpisImage", "MICRO_READER_NDPIS"),
                                ("_RasterImage", "MICRO_READER_RASTER"),
                                ("_BdvImage", "MICRO_READER_BDV"), ("_BdvMosaic", "MICRO_READER_BDV"))
                and _routes.rust(ENV.removeprefix("MICRO_READER_"))):
            return True
    return type(f).__name__ == "RustLifFile"


def regions(level):
    shape = level.shape
    if level.nbytes <= WHOLE_BYTES:
        return [Ellipsis]
    lead = shape[:-2]
    ny, nx = shape[-2], shape[-1]
    out = []
    for plane in (tuple(0 for _ in lead), tuple(n - 1 for n in lead)):
        for y0, x0 in ((0, 0), (ny // 2 - 128, nx // 2 - 128), (ny - 256, nx - 256)):
            y0, x0 = max(0, y0), max(0, x0)
            out.append(plane + (slice(y0, min(ny, y0 + 256)), slice(x0, min(nx, x0 + 256))))
    return out


def describe(f):
    images = []
    for im in f.images:
        m = im.metadata
        images.append({
            "name": im.name, "index": dict(im.index), "axes": im.axes, "shape": tuple(im.shape),
            "dtype": str(im.dtype),
            "levels": [tuple(lv.shape) for lv in im.resolutions],
            "metadata": (repr(m.pixel_sizes), repr(m.position), repr(m.coordinate_system), repr(m.channels)),
        })
    return {"backend": getattr(f, "backend", None), "format": getattr(f, "format", None), "images": images}


def pixels(f):
    """(shape, dtype, sha1 of the bytes) of every block read: a plate of thousands of
    planes does not fit in memory twice (a 960-plane CV7000 plate held 27 GB)."""
    import hashlib
    out = []
    for im in f.images:
        levels = im.resolutions[:1] if QUICK else im.resolutions
        for lv in levels:
            for r in regions(lv):
                a = np.ascontiguousarray(lv[r])
                out.append((a.shape, str(a.dtype), hashlib.sha1(a.view(np.uint8).reshape(-1)).hexdigest()))
    return out


def run(path, mode):
    os.environ[ENV] = mode
    t = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with micro_reader.open(path, **({"plates": False} if NO_PLATES else {})) as f:
                rust = on_rust(f)
                d = describe(f)
                px = pixels(f)
        return d, px, rust, time.perf_counter() - t
    except Exception as exc:                                # noqa: BLE001
        return f"{type(exc).__name__}: {str(exc)[:140]}", None, False, time.perf_counter() - t


def compare(path):
    a, pa, _, ta = run(path, "python")
    b, pb, rust, tb = run(path, "rust")
    if isinstance(a, str) or isinstance(b, str):
        if a == b:
            return "both refuse", [], rust, ta, tb
        return "differs", [f"tifffile: {a if isinstance(a, str) else 'opens'}",
                           f"rust: {b if isinstance(b, str) else 'opens'}"], rust, ta, tb
    diffs = []
    for k in ("backend", "format"):
        if a[k] != b[k]:
            diffs.append(f"{k}: {a[k]} vs {b[k]}")
    if len(a["images"]) != len(b["images"]):
        diffs.append(f"{len(a['images'])} images vs {len(b['images'])}")
    for k, (x, y) in enumerate(zip(a["images"], b["images"])):
        for key in x:
            if x[key] != y[key]:
                diffs.append(f"image {k} {key}: {str(x[key])[:100]} vs {str(y[key])[:100]}")
    if not diffs:
        if len(pa) != len(pb):
            diffs.append(f"{len(pa)} pixel blocks vs {len(pb)}")
        for k, (x, y) in enumerate(zip(pa, pb)):
            if x != y:
                diffs.append(f"pixels block {k} differ ({x[0]} {x[1]} vs {y[0]} {y[1]})")
                break
    return ("same" if not diffs else "differs"), diffs, rust, ta, tb


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a not in ("--quick", "--no-plates")]
    for flag in ("--env", "--ext"):
        if flag in args:
            k = args.index(flag)
            del args[k:k + 2]
    per = int(args[args.index("--per-folder") + 1]) if "--per-folder" in args else 0
    if EXTS:
        import tiff_parity
        tiff_parity.SUFFIXES = EXTS
        files = tiff_parity.files
    counts = collections.Counter()
    times = [0.0, 0.0]
    for path in files(args, per):
        status, diffs, rust, ta, tb = compare(path)
        counts[(status, "rust" if rust else "fallback")] += 1
        if rust:
            times[0] += ta
            times[1] += tb
        if status == "differs":
            print(f"differs [{'rust' if rust else 'fallback'}]: {path}", flush=True)
            for d in diffs[:5]:
                print(f"    {d}", flush=True)
    for (status, how), n in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"{n:6} {status:12} {how}")
    print(f"files read on the Rust model: tifffile {times[0]:.1f} s, Rust {times[1]:.1f} s")
