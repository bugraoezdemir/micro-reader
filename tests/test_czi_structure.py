"""The CZI port, stage 1 (Workplan RP1): the Rust structure parser
(micro_reader_core.czi_structure) gives what micro-reader's Python parser gives,
entry by entry, on every synthetic CZI of test_czi.py and on damaged copies of
them (decision V-3 = a: the Python parser is the reference until the port replaces
it). On real files: tools/czi_parity.py.
"""
import os
import sys

import pytest

core = pytest.importorskip("micro_reader_core")
if not hasattr(core, "czi_structure"):
    pytest.skip("this micro_reader_core has no CZI parser", allow_module_level=True)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import czi_parity                                       # noqa: E402
from test_czi import CASES, _insert_bytes, _write      # noqa: E402
from micro_reader.backends.czi import _directory       # noqa: E402


@pytest.mark.parametrize("name", sorted(CASES))
def test_same_structure_as_the_python_parser(tmp_path, name):
    path, _, _ = _write(tmp_path, name)
    status, diffs, _, _ = czi_parity.compare(path)
    assert status == "same", diffs


def test_same_recovery_of_a_damaged_file(tmp_path):
    path, _, _ = _write(tmp_path, "scenes")
    with open(path, "rb") as fh:
        entries = _directory(fh)
    _insert_bytes(path, min(e.position for e in entries if e.series == 1), 4096 + 13)
    status, diffs, _, _ = czi_parity.compare(path)
    assert status == "same", diffs
    damage = core.czi_structure(path)["damage"]
    assert damage["shifts"] == [4096 + 13] and damage["recovered"] == damage["misplaced"] > 0


def test_same_report_of_a_subblock_that_cannot_be_found(tmp_path):
    path, _, _ = _write(tmp_path, "scenes")
    with open(path, "rb") as fh:
        entries = _directory(fh)
    victim = max((e for e in entries if e.series == 1), key=lambda e: e.position)
    with open(path, "r+b") as fh:
        fh.seek(victim.position)
        fh.write(b"\x00" * 64)
    status, diffs, _, _ = czi_parity.compare(path)
    assert status == "same", diffs
    s = core.czi_structure(path)
    assert s["damage"]["unrecoverable"] == 1
    assert [e["position"] for e in s["entries"] if e["order"] == victim.order] == [-1]


def test_not_a_czi_file(tmp_path):
    p = tmp_path / "x.czi"
    p.write_bytes(b"\0" * 200)
    with pytest.raises(ValueError, match="not a CZI file"):
        core.czi_structure(str(p))
