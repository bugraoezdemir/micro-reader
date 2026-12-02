"""The ND2 port's stage 1 against the Python parser (Workplan RP2, V-3 = a).

    python -I tools/nd2_parity.py <folder or file> [...]

Per ND2 file (version 2 and 3): the version, the chunk map, the picture metadata
and the experiment as decoded, the attributes, the loops and the frame chunks, from
micro_reader_core.nd2_structure (Rust) and backends/_nd2_structure.py with
backends/nd2.py's Nd2Parser (Python). Legacy (JPEG 2000) ND2 files are counted
apart. Prints what differs and a summary with both parsers' times.
"""
import builtins
import collections
import os
import sys
import time

import micro_reader_core as core
from micro_reader.backends import _nd2_structure as S


def python_side(path):
    with builtins.open(path, "rb") as fh:
        ver = S.version(fh.read(S.START_CHUNK.size))
        if ver < (2, 0):
            return "legacy"
        cmap = S.chunkmap(fh)
        two = ver < (3, 0)
        decode = S.decode_xml if two else S.decode_clx_lite

        def decoded(name):
            if two:
                name = name.replace(b"LV", b"")
            if name not in cmap:
                return {}
            return decode(S.read_chunk(fh, cmap[name][0]))

        picture = decoded(b"ImageMetadataSeqLV|0!")
        experiment = decoded(b"ImageMetadataLV!")
        if two:
            calibration = decoded(b"ImageCalibrationLV|0!")
            picture.update(dCalibration=calibration.get("dCalibration"),
                           bCalibrated=calibration.get("bValid", False))
            planes = picture.get("sPicturePlanes") or {}
            planes.setdefault("sPlaneNew", planes.get("sPlane") or {})
        attrs = S.attributes(decoded(b"ImageAttributesLV!"), picture)
        loops = S.experiment(experiment)
    return {
        "version": ver,
        "chunks": [(k, v[0], v[1]) for k, v in cmap.items()],
        "picture": picture.get("SLxPictureMetadata", picture),
        "experiment": experiment,
        "attributes": {"height": attrs.height, "width": attrs.width, "width_bytes": attrs.width_bytes,
                       "components": attrs.components, "channels": attrs.channels,
                       "bits_in_memory": attrs.bits_in_memory, "sequence_count": attrs.sequence_count,
                       "compression": attrs.compression},
        "loops": [(lp.kind, lp.count, lp.level) for lp in loops],
        "frames": {int(name[13:-1]): off for name, (off, _) in cmap.items() if name.startswith(b"ImageDataSeq|")},
    }


def same(a, b, where, out):
    if isinstance(a, float) and isinstance(b, float):
        if not (a == b or (a != a and b != b)):
            out.append(f"{where}: {a!r} vs {b!r}")
        return
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            out.append(f"{where}: keys {list(a)[:8]} vs {list(b)[:8]}")
        for k in a:
            if k in b:
                same(a[k], b[k], f"{where}.{k}", out)
        return
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{where}: {len(a)} items vs {len(b)}")
            return
        for k, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{k}]", out)
        return
    if type(a) is not type(b) or a != b:
        out.append(f"{where}: {repr(a)[:80]} vs {repr(b)[:80]}")


def compare(path):
    t = time.perf_counter()
    try:
        py = python_side(path)
    except Exception as exc:                                # noqa: BLE001
        py = f"{type(exc).__name__}: {exc}"
    tp = time.perf_counter() - t
    t = time.perf_counter()
    try:
        rs = core.nd2_structure(path)
    except Exception as exc:                                # noqa: BLE001
        rs = f"{type(exc).__name__}: {exc}"
    tr = time.perf_counter() - t
    if py == "legacy":
        return "legacy", [], tp, tr
    if isinstance(py, str) or isinstance(rs, str):
        if isinstance(py, str) and isinstance(rs, str):
            return "both refuse", [f"python: {py[:100]}", f"rust: {rs[:100]}"], tp, tr
        return "one refuses", [f"python: {str(py)[:100]}", f"rust: {str(rs)[:100]}"], tp, tr
    diffs = []
    for k in py:
        same(py[k], rs[k] if not isinstance(rs[k], tuple) or k != "version" else tuple(rs[k]), k, diffs)
    return ("same" if not diffs else "differs"), diffs, tp, tr


def files(args):
    for a in args:
        if os.path.isdir(a):
            for root, _, names in os.walk(a):
                for n in sorted(names):
                    if n.lower().endswith(".nd2"):
                        yield os.path.join(root, n)
        else:
            yield a


if __name__ == "__main__":
    counts = collections.Counter()
    tp_all = tr_all = 0.0
    for path in files(sys.argv[1:]):
        status, diffs, tp, tr = compare(path)
        counts[status] += 1
        tp_all += tp
        tr_all += tr
        if status not in ("same", "legacy"):
            print(f"{status}: {path}", flush=True)
            for d in diffs[:6]:
                print(f"    {d}", flush=True)
    print(f"{sum(counts.values())} files: {dict(counts)}; Python {tp_all:.1f} s, Rust {tr_all:.1f} s")
