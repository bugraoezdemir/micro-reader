"""The import guard for the micro-reader-core beside micro-reader (_core_guard.py)."""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys

import pytest

import micro_reader
import micro_reader_core
from micro_reader import _core_guard

if sys.version_info >= (3, 11):
    import tomllib
else:                                       # pragma: no cover - micro-reader needs 3.11
    tomllib = None

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_the_bounds_are_pyprojects():
    """CORE_MIN and CORE_BELOW are the micro-reader-core requirement of python/pyproject.toml."""
    with open(ROOT / "python" / "pyproject.toml", "rb") as f:
        deps = tomllib.load(f)["project"]["dependencies"]
    core = [d for d in deps if re.match(r"micro-reader-core\b", d)]
    assert core == [f"micro-reader-core>={_core_guard.CORE_MIN},<{_core_guard.CORE_BELOW}"], core


def test_the_requirement_stops_before_cores_next_minor():
    """micro-reader accepts its own core's minor line only (core 0.2.x: <0.3): a core of the next minor carries
    another micro-reader minor's behaviour, which the default Rust route would give this micro-reader. release.yml
    also checks that a new micro-reader minor comes with a new core minor (Bugra, 2026-12-23)."""
    with open(ROOT / "core" / "Cargo.toml", "rb") as f:
        major, minor = (int(x) for x in tomllib.load(f)["package"]["version"].split(".")[:2])
    assert _core_guard.CORE_BELOW == f"{major}.{minor + 1}", \
        f"core is {major}.{minor}.x: the requirement must stop at <{major}.{minor + 1}, not <{_core_guard.CORE_BELOW}"
    assert tuple(int(x) for x in _core_guard.CORE_MIN.split(".")[:2]) == (major, minor), \
        f"CORE_MIN {_core_guard.CORE_MIN} is not on core's minor line {major}.{minor}"


def test_the_installed_core_passes():
    assert _core_guard.refusal(micro_reader_core.__version__) is None


@pytest.mark.parametrize("version", ["0.2.3", "0.2.4", "0.2.99", "0.2.3.post1"])
def test_versions_in_the_range_pass(version):
    assert _core_guard.refusal(version) is None


@pytest.mark.parametrize("version", ["0.1.0", "0.0.2", "0.2.0", "0.2.1", "0.2.2", "0.2.3.dev0", "0.2.3rc1",
                                     "0.3.0", "0.3.0.dev0", "1.0", "not-a-version", None])
def test_versions_outside_the_range_are_refused_with_the_fix(version):
    message = _core_guard.refusal(version)
    assert message is not None
    assert f"micro-reader {micro_reader.__version__}" in message
    assert (version if version is not None else "with no version") in message
    assert f"pip install 'micro-reader-core>={_core_guard.CORE_MIN},<{_core_guard.CORE_BELOW}'" in message


def test_import_refuses_an_old_core(tmp_path):
    """A micro_reader_core 0.1.0 first on the path: ``import micro_reader`` raises the guard's
    ImportError, not a missing-name error from the first name 0.1.0 lacks."""
    fake = tmp_path / "micro_reader_core"
    fake.mkdir()
    (fake / "__init__.py").write_text('__version__ = "0.1.0"\n', encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    r = subprocess.run([sys.executable, "-c", "import micro_reader"], capture_output=True,
                       text=True, env=env, timeout=120)
    assert r.returncode != 0
    assert "ImportError" in r.stderr
    assert "needs micro-reader-core >=" in r.stderr and "micro-reader-core 0.1.0 is installed" in r.stderr, \
        r.stderr[-800:]
