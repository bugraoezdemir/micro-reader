"""_parts.resolve: Leica references written on Windows ("..\\series001.lof", URL-quoted, in
another letter case than the file) found on a case-sensitive file system too. On Linux they
were not: the level-by-level lookup looked ".." up as a name (2026-12-01, both routes)."""
import os

import pytest

from micro_reader import CorruptFileError, _parts


@pytest.fixture
def case_sensitive(monkeypatch):
    """``os.path.exists`` as on Linux: the name's letter case must match."""
    real = os.path.exists

    def exists(p):
        if not real(p):
            return False
        head, name = os.path.split(os.path.normpath(p))
        return name in (os.curdir, os.pardir) or name in os.listdir(head or os.curdir)

    monkeypatch.setattr(_parts.os.path, "exists", exists)


def _tree(tmp_path):
    meta = tmp_path / "Series001" / "Metadata"
    meta.mkdir(parents=True)
    (tmp_path / "Series001.lof").write_bytes(b"x")
    return meta, tmp_path / "Series001.lof"


@pytest.mark.parametrize("ref", ["..%5C..%5Cseries001.lof", "..\\..\\SERIES001.LOF",
                                 "../.././series001.lof"])
def test_a_reference_up_and_in_another_case(tmp_path, case_sensitive, ref):
    meta, want = _tree(tmp_path)
    assert os.path.samefile(_parts.resolve(str(meta), ref, "Series001.xlif"), want)


def test_a_missing_reference_is_refused(tmp_path, case_sensitive):
    meta, _ = _tree(tmp_path)
    with pytest.raises(CorruptFileError, match="referenced file"):
        _parts.resolve(str(meta), "..%5C..%5Cmissing.lof", "Series001.xlif")
