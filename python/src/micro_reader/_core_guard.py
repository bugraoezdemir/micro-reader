"""The import guard for the micro-reader-core beside this micro-reader.

micro-reader's classes come from micro-reader-core, and each micro-reader needs the core line it
was built with (pyproject.toml: ``micro-reader-core>=0.2.1,<0.3``). pip keeps the two in step,
but an install that skips the dependency check (``--no-deps``, a pinned core in a requirements
file, conda and pip mixed, an editable checkout beside an older core) can pair them wrongly: the
import then failed on some missing name (2026-12-08, the version matrix: "cannot import name
'INDEX_NAMES'"), or, with a core that has every name, ran on the wrong core unnoticed (a cluster
build the day before). So ``import micro_reader`` checks the core's version first and refuses
with an ``ImportError`` that names both versions and the fix.

``CORE_MIN`` and ``CORE_BELOW`` are pyproject.toml's bounds; tests/test_core_guard.py keeps them
equal.
"""
from ._eubi_guard import version_key
from ._version import __version__

#: the micro-reader-core versions this micro-reader works with: CORE_MIN <= version < CORE_BELOW
CORE_MIN = "0.2.1"
CORE_BELOW = "0.3"

_FIX = f"pip install 'micro-reader-core>={CORE_MIN},<{CORE_BELOW}'"


def refusal(core_version):
    """The ImportError message for an installed micro-reader-core *core_version*, or None when
    this micro-reader works with it. An unreadable version is refused too."""
    key = version_key(core_version) if isinstance(core_version, str) else None
    if key is not None and version_key(CORE_MIN) <= key < version_key(CORE_BELOW + ".dev0"):
        return None
    shown = core_version if isinstance(core_version, str) else "with no version"
    return (f"micro-reader {__version__} needs micro-reader-core >={CORE_MIN},<{CORE_BELOW}, but "
            f"micro-reader-core {shown} is installed (an install that skipped pip's dependency "
            f"check, such as --no-deps, can pair them like this). Fix: {_FIX}, or install the "
            f"micro-reader that goes with this core.")


def check():
    """Raise ImportError when micro-reader-core is missing or outside CORE_MIN..CORE_BELOW."""
    try:
        import micro_reader_core
    except ImportError as e:
        raise ImportError(f"micro-reader {__version__} needs micro-reader-core >={CORE_MIN},<{CORE_BELOW}, "
                          f"which is not installed or does not load ({e}). Fix: {_FIX}.",
                          name="micro_reader") from e
    message = refusal(getattr(micro_reader_core, "__version__", None))
    if message is not None:
        raise ImportError(message, name="micro_reader")
