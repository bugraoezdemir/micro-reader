"""micro_reader._routes: which route a format's switch that is not set means (Workplan MR48:
Rust for every ported format since 2026-12-02; the Python route behind
``MICRO_READER_<FORMAT>=python``, MR47)."""
import pytest

from micro_reader import _routes


@pytest.fixture
def clean(monkeypatch):
    for fmt in _routes.FORMATS:
        monkeypatch.delenv(f"MICRO_READER_{fmt}", raising=False)
    monkeypatch.delenv("MICRO_READER_NO_NATIVE", raising=False)
    monkeypatch.delenv("MICRO_READER_ENGINE", raising=False)
    monkeypatch.delenv("MICRO_READER_ROUTE", raising=False)
    return monkeypatch


def test_every_ported_format_defaults_to_rust(clean):
    assert all(_routes.rust(fmt) for fmt in _routes.FORMATS)
    assert _routes.route("SOMETHING_NOT_PORTED") == "python"


def test_a_switch_wins(clean):
    clean.setenv("MICRO_READER_TIFF", "python")
    assert not _routes.rust("TIFF") and _routes.rust("HDF5")


@pytest.mark.parametrize("var, value", [("MICRO_READER_NO_NATIVE", "1"), ("MICRO_READER_ENGINE", "0")])
def test_without_the_engine_an_unset_switch_means_python(clean, var, value):
    """The Rust models read through micro-reader-core's engine; a switch set still wins."""
    clean.setenv(var, value)
    assert not any(_routes.rust(fmt) for fmt in _routes.FORMATS)
    clean.setenv("MICRO_READER_CZI", "rust")
    assert _routes.rust("CZI")


def test_one_switch_for_every_format(clean):
    """MICRO_READER_ROUTE=python: the whole Python route (MR47); a format's own switch wins."""
    clean.setenv("MICRO_READER_ROUTE", "python")
    assert not any(_routes.rust(fmt) for fmt in _routes.FORMATS)
    clean.setenv("MICRO_READER_LIF", "rust")
    assert _routes.rust("LIF") and not _routes.rust("TIFF")
    clean.setenv("MICRO_READER_ROUTE", "rust")
    clean.setenv("MICRO_READER_NO_NATIVE", "1")
    assert _routes.rust("TIFF")                # asked for, even without the engine
