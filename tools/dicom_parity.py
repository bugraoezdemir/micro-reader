"""Compare micro-reader-core's DICOM parser with pydicom on real files (Workplan DCM3).

    python -I tools/dicom_parity.py <root> [--out report.csv] [--frames N]

For every file under <root> that pydicom reads (force=True), it checks:
- **Structure:** the same top-level tags, file meta included; the same transfer syntax.
- **Raw values:** every top-level element's bytes, as pydicom's raw elements hold them
  (pydicom reads lazily: values are converted only when asked).
- **Converted values,** recursively through sequences: text, numbers, tags and bytes,
  compared as Python values. An "US or SS" element compares modulo 2**16.
- **Frames:** pydicom's frame count, and the bytes of N frames (first, middle, last),
  taken by pydicom's own `get_frame` from the encapsulated stream, or as slices of
  native pixel data.

pydicom is a test-only reference (decision DCM-2 = a); it is never a dependency of
micro-reader. Identifying attributes are compared too (`identifying=True`), which is
the internal use DCM-8 allows; nothing is printed of their values, only their tags.
"""
import argparse
import csv
import math
import os
import sys
import time

import micro_reader_core as mrc
import pydicom
from pydicom import encaps
from pydicom.dataelem import RawDataElement
from pydicom.multival import MultiValue
from pydicom.valuerep import PersonName

# Files where refusing is the intended answer; pydicom reads them partly.
EXPECTED_REFUSALS = {
    "MR_truncated.dcm": "the pixel data is cut short: its frame is refused, the metadata reads",
    "rtplan_truncated.dcm": "a value cut short inside BeamSequence > ControlPointSequence: a typed error naming the place",
}

SKIP_SUFFIX = (".txt", ".md", ".csv", ".json", ".icc", ".dump", ".gz", ".jpeg", ".jpg", ".png", ".py",
               ".zip", ".xml", ".html", ".pdf")


def name(tag):
    kw = mrc.dicom_keyword(tag)
    return kw or f"({tag >> 16:04X},{tag & 0xFFFF:04X})"


def norm_pd(v):
    """A pydicom value as plain Python."""
    if isinstance(v, pydicom.Sequence):
        return [{name(int(e.tag)): norm_pd(e.value) for e in item} for item in v]
    if isinstance(v, (bytes, bytearray)):
        return bytes(v)
    if isinstance(v, MultiValue) or isinstance(v, list):
        return [norm_pd(x) for x in v]
    if isinstance(v, PersonName):
        return str(v)
    if isinstance(v, pydicom.tag.BaseTag):
        return int(v)
    if isinstance(v, float):
        return float(v)
    if isinstance(v, int):
        return int(v)
    if v is None:
        return ""
    return str(v)


def same(a, b, path, diffs, vr=""):
    """Compare our value a with pydicom's b; append differences."""
    if isinstance(b, list) and not isinstance(a, list) and len(b) == 1:
        b = b[0]
    if isinstance(a, list) and not isinstance(b, list) and len(a) == 1:
        a = a[0]
    if isinstance(a, list) and isinstance(b, list):
        if a and isinstance(a[0], dict) or b and isinstance(b[0], dict):
            if len(a) != len(b):
                diffs.append(f"{path}: {len(a)} items, pydicom {len(b)}")
                return
            for i, (x, y) in enumerate(zip(a, b)):
                keys = set(x) | set(y)
                for k in sorted(keys):
                    if k not in x or k not in y:
                        diffs.append(f"{path}[{i}].{k}: only in {'pydicom' if k in y else 'ours'}")
                        continue
                    same(x[k], y[k], f"{path}[{i}].{k}", diffs)
            return
        if len(a) != len(b):
            if all(isinstance(s, str) for s in a + b) and "\\".join(a).strip() == "\\".join(b).strip():
                return
            diffs.append(f"{path}: {len(a)} values, pydicom {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]", diffs, vr)
        return
    if isinstance(a, float) or isinstance(b, float):
        try:
            if math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=0.0) or (math.isnan(float(a)) and math.isnan(float(b))):
                return
        except (TypeError, ValueError):
            pass
        diffs.append(f"{path}: {a!r} vs pydicom {b!r}")
        return
    if isinstance(a, int) and isinstance(b, int):
        if a == b or (a - b) % 65536 == 0:
            return
        diffs.append(f"{path}: {a!r} vs pydicom {b!r}")
        return
    if a is None and b in ("", b"", None, []):
        return
    if isinstance(a, str) or isinstance(b, str):
        sa = a.strip() if isinstance(a, str) else a
        sb = b.strip() if isinstance(b, str) else b
        if sa == sb or (sa in ("", None) and sb in ("", None, [])):
            return
        if isinstance(sa, str) and isinstance(sb, (int, float)):
            try:
                if float(sa) == float(sb):
                    return
            except ValueError:
                pass
        diffs.append(f"{path}: {a!r} vs pydicom {b!r}")
        return
    if a != b:
        if isinstance(a, bytes) and isinstance(b, bytes):
            diffs.append(f"{path}: {len(a)} bytes vs pydicom {len(b)} bytes, differ")
        else:
            diffs.append(f"{path}: {type(a).__name__} {a!r:.60} vs pydicom {type(b).__name__} {b!r:.60}")


def frame_checks(path, f, ds, nsample, diffs):
    if "PixelData" not in ds:
        return "no pixel data"
    if not f.encapsulated and ("Rows" not in ds or "BitsAllocated" not in ds):
        return "native pixel data without Rows / Bits Allocated: no frames for either"
    try:
        n = int(ds.get("NumberOfFrames", 1) or 1)
    except (TypeError, ValueError):
        n = f.number_of_frames  # pydicom keeps an invalid IS as text
    ours = f.frames()
    if f.encapsulated:
        off, _ = f.value_position(0x7FE00010)
        eot = None
        if "ExtendedOffsetTable" in ds:
            eot = (ds.ExtendedOffsetTable, ds.ExtendedOffsetTableLengths)
        want = sorted({0, n // 2, n - 1})[:nsample]
        with open(path, "rb") as fh:
            for k in want:
                fh.seek(off)
                ref = encaps.get_frame(fh, k, extended_offsets=eot, number_of_frames=n)
                mine = f.frame_bytes(k)
                if bytes(ref) != mine:
                    diffs.append(f"frame {k}: {len(mine)} bytes vs pydicom {len(ref)} bytes, differ")
        if len(ours) != n:
            diffs.append(f"{len(ours)} frames vs NumberOfFrames {n}")
        return f"{n} encapsulated ({f.frame_method})"
    px = ds.PixelData
    if len(ours) != n:
        diffs.append(f"{len(ours)} frames vs NumberOfFrames {n}")
    flen = len(f.frame_bytes(0))
    for k in sorted({0, n // 2, n - 1})[:nsample]:
        if px[k * flen:(k + 1) * flen] != f.frame_bytes(k):
            diffs.append(f"frame {k}: native bytes differ")
    return f"{n} native"


def check(path, nsample):
    t0 = time.perf_counter()
    try:
        ds = pydicom.dcmread(path, force=True, defer_size="256 KB")
        _ = ds.get("SOPClassUID")
        has_data = len(ds) > 0
    except Exception as e:  # noqa: BLE001
        ds, has_data, pd_err = None, False, f"{type(e).__name__}: {e}"
    else:
        pd_err = ""
    t1 = time.perf_counter()
    try:
        f = mrc.DicomFile(path)
        ours_err = ""
    except Exception as e:  # noqa: BLE001
        f, ours_err = None, f"{type(e).__name__}: {e}"
    t2 = time.perf_counter()
    row = dict(path=path, pydicom_s=round(t1 - t0, 4), ours_s=round(t2 - t1, 4), elements=0, diffs="",
               frames="", ours_error=ours_err, pydicom_error=pd_err, warnings="")
    if ds is None or not has_data:
        row["status"] = "both fail" if f is None else "pydicom fails"
        return row
    if f is None:
        # pydicom 'reads' bytes that are no DICOM as one unknown element holding the file
        junk = len(ds) <= 1 and all(e.VR == "UN" for e in ds) and "not a DICOM file" in ours_err
        expected = os.path.basename(path) in EXPECTED_REFUSALS
        row["status"] = "both reject" if junk else ("refused (expected)" if expected else "OURS FAIL")
        return row
    diffs = []
    row["warnings"] = "; ".join(f.warnings)
    ts_pd = str(getattr(ds.file_meta, "TransferSyntaxUID", "") or "") if hasattr(ds, "file_meta") else ""
    if ts_pd and ts_pd != f.transfer_syntax:
        diffs.append(f"transfer syntax {f.transfer_syntax} vs pydicom {ts_pd}")
    pd_tags = [int(e.tag) for e in getattr(ds, "file_meta", [])] + [int(t) for t in ds.keys()]
    our_tags = f.tags()
    if sorted(pd_tags) != sorted(our_tags):
        only_pd = sorted(set(pd_tags) - set(our_tags))
        only_us = sorted(set(our_tags) - set(pd_tags))
        diffs.append(f"tags only in pydicom {[name(t) for t in only_pd][:6]}, only ours {[name(t) for t in only_us][:6]}")
    for src in (getattr(ds, "file_meta", None), ds):
        if src is None:
            continue
        for tag in list(src.keys()):
            tag = int(tag)
            if tag == 0x7FE00010 or tag not in our_tags:
                continue
            row["elements"] += 1
            raw = src.get_item(tag)
            if isinstance(raw, RawDataElement) and raw.value is not None and not isinstance(raw.value, pydicom.Sequence):
                mine = f.raw(tag, identifying=True)
                if mine is not None and bytes(raw.value) != mine:
                    diffs.append(f"{name(tag)}: raw {len(mine)} bytes vs pydicom {len(raw.value)}")
                    continue
            try:
                ref = norm_pd(src[tag].value)
            except Exception as e:  # noqa: BLE001  pydicom cannot convert: raw bytes compared above
                continue
            same(f.get(tag, identifying=True), ref, name(tag), diffs, str(src[tag].VR))
    try:
        row["frames"] = frame_checks(path, f, ds, nsample, diffs)
    except mrc.DicomParseError as e:
        if e.kind == "unsupported":
            row["frames"] = f"refused by name: {e}"  # e.g. bit-packed 1-bit frames (segmentations)
        else:
            diffs.append(f"frames: {e}")
    except Exception as e:  # noqa: BLE001
        diffs.append(f"frames: {type(e).__name__}: {e}")
    if diffs and os.path.basename(path) in EXPECTED_REFUSALS and all("frame" in d for d in diffs):
        row["frames"] = "refused by name (expected): " + EXPECTED_REFUSALS[os.path.basename(path)]
        diffs = []
    row["diffs"] = " | ".join(diffs[:8]) + (f" | ... {len(diffs) - 8} more" if len(diffs) > 8 else "")
    row["status"] = "differ" if diffs else "same"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="")
    ap.add_argument("--frames", type=int, default=3)
    a = ap.parse_args()
    paths = []
    for d, _, ns in os.walk(a.root):
        for n in sorted(ns):
            if not n.lower().endswith(SKIP_SUFFIX) and n not in ("LICENSE", "COPYING", "README"):
                paths.append(os.path.join(d, n))
    rows = []
    for i, p in enumerate(sorted(paths)):
        r = check(p, a.frames)
        r["path"] = os.path.relpath(p, a.root)
        rows.append(r)
        if r["status"] not in ("same", "both fail"):
            print(f"[{r['status']}] {r['path']}: {r['diffs'] or r['ours_error'] or r['pydicom_error']}"[:400], flush=True)
    from collections import Counter
    c = Counter(r["status"] for r in rows)
    po, pp = sum(r["ours_s"] for r in rows), sum(r["pydicom_s"] for r in rows)
    print(f"{len(rows)} files: {dict(c)}; elements compared {sum(r['elements'] for r in rows)}; "
          f"parse time ours {po:.1f} s, pydicom {pp:.1f} s (lazy)")
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    sys.exit(1 if c.get("differ") or c.get("OURS FAIL") else 0)


if __name__ == "__main__":
    main()
