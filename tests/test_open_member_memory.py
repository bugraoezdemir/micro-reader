"""What an open member of a multi-file set holds does not grow with the set.

A program that joins thousands of one-plane files keeps many of them open at once, each
opened alone (``multifile=False``): eubi-bridge keeps up to 1,024 open. The files of a
set share what is parsed once (an OME-TIFF companion, a plate's index, an acquisition's
metadata); what each open file keeps of its own must stay the size of that file's part,
not of the whole set. Before 2026-12-07 each member of an OME-TIFF set opened alone kept
a summary of the whole companion XML of its own: 433 KB per open member of a 4,000-file
set, about 430 MB over a join's plan.

The check, per layout: an open member of a set 32 times larger holds at most twice what
one of the small set holds, plus a little. Measured in a fresh process, as its own memory
(private bytes on Windows, USS elsewhere) over a few hundred open files, so it sees Rust's
allocations as well as Python's, and no heap left over by other tests. A ratio between two sets, not a size in KB, so the
platform's allocator does not move it. ``multifile=True`` is not checked: a member
opened that way is the whole set by design. Nor are Micro-Manager and MetaMorph sets:
``multifile`` does not apply to them, so each of their files opens as the whole set (the
test checks that every member it measures opens as its own part). Members open with the
options eubi-bridge's join uses (``JOIN``).
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("psutil")
pytest.importorskip("tifffile")

#: the two set sizes, in files, and how many members are held open for a measurement
SMALL, LARGE, OPENS = 24, 768, 384
#: what an open member of the large set may hold beyond twice the small set's, in bytes
SLACK = 8 << 10
#: how eubi-bridge's join opens each file (eubi_bridge.core.micro_source._open_for_join)
JOIN = dict(tiles="separate", multifile=False, samples="keep", axes="canonical", plates=False)


#: Runs in a fresh interpreter (argv: a JSON file with the paths, OPENS, JOIN): a process that
#: has run other tests has free heap left over, which new allocations fill without the
#: process's memory growing, so a measurement there can read near 0 (the full suite, 2026-12-08:
#: 0.7 KB for a CV7000 member that holds about 10 KB). Prints the planes the last file opened
#: alone holds and the bytes one open member holds.
_MEASURE = r'''
import gc, json, sys
import psutil
import micro_reader

def held():
    gc.collect()
    p = psutil.Process()
    if sys.platform == "win32":
        return p.memory_info().private
    try:
        return p.memory_full_info().uss
    except (psutil.AccessDenied, AttributeError):
        return p.memory_info().rss

def planes(f):
    total = 0
    for image in f.images:
        n = 1
        for size in image.shape[:-2]:
            n *= size
        total += n
    return total

args = json.load(open(sys.argv[1], encoding="utf-8"))
paths, opens, join = args["paths"], args["opens"], args["join"]
with micro_reader.open(paths[-1], **join) as one:
    alone = planes(one)
with micro_reader.open(paths[0], **join) as warm:   # the set's shared parse
    warm.images[0].metadata
    warm.images[0].read()
before = held()
kept = []
for i in range(opens):
    f = micro_reader.open(paths[i % len(paths)], **join)
    kept.append(f)
    f.images[0].metadata
per_member = (held() - before) / opens
for f in kept:
    f.close()
print(json.dumps({"alone": alone, "per_member": per_member}))
'''


def _per_member(paths, where) -> float:
    """Bytes one open member holds: OPENS members opened alone (the set's files in turn),
    each with its metadata worked out, all held open at once; measured in a fresh process
    with this one's environment (so the same route)."""
    args = os.path.join(where, "measure.json")
    with open(args, "w", encoding="utf-8") as fh:
        json.dump({"paths": paths, "opens": OPENS, "join": JOIN}, fh)
    r = subprocess.run([sys.executable, "-c", _MEASURE, args], capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["alone"] < len(paths) / 4, (
        f"{paths[-1]} opened alone holds {got['alone']} planes of a {len(paths)}-file set: "
        f"it opens as the whole set, so this check does not measure a member")
    return got["per_member"]


# -- the layouts: (folder, about n files) -> the member files --------------------------

def _ome_tiff_companion(folder, n):
    """BinaryOnly stubs and one .companion.ome listing every plane (eubi's join)."""
    import test_companion
    t = max(1, n // 4)
    test_companion._write(folder, T=t, C=2, Z=2, layout="planes",
                          positions_xy={k: (10.0 * k, 5.0) for k in range(t)})
    return sorted(glob.glob(os.path.join(folder, "*.tif")))


def _cv7000(folder, n):
    """CellVoyager CV7000: a plate's measurement files and one TIFF per plane."""
    import test_cv7000
    test_cv7000._write(folder, wells=((2, 2),), fields=2, times=max(1, n // 4))
    return sorted(p for p in glob.glob(os.path.join(folder, "**", "*.tif"), recursive=True))


def _harmony(folder, n):
    """Harmony: Index.idx.xml for the plate and one TIFF per plane."""
    import test_harmony
    test_harmony._write_harmony(folder, wells=((1, 1),), fields=2, channels=2,
                                timepoints=max(1, n // 4))
    return sorted(glob.glob(os.path.join(folder, "**", "*.tif*"), recursive=True))


LAYOUTS = {"ome-tiff companion": _ome_tiff_companion, "cv7000": _cv7000, "harmony": _harmony}


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_an_open_member_holds_its_own_part_not_the_sets(layout, tmp_path):
    make = LAYOUTS[layout]
    small = make(str(tmp_path / "small"), SMALL)
    large = make(str(tmp_path / "large"), LARGE)
    assert len(small) >= SMALL // 2 and len(large) >= LARGE // 2, (len(small), len(large))
    cost_small = _per_member(small, str(tmp_path / "small"))
    cost_large = _per_member(large, str(tmp_path / "large"))
    assert cost_large <= 2 * max(cost_small, 0) + SLACK, (
        f"{layout}: an open member of a {len(large)}-file set holds {cost_large / 1024:.1f} KB, "
        f"one of a {len(small)}-file set {cost_small / 1024:.1f} KB: each open member keeps "
        f"something the size of the whole set")
