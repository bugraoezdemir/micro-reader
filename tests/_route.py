"""The route this session reads on (``micro_reader.FILE_ROUTE``) and the checks that
differ by route.

Some tests reach into the Python route's own internals: the codec a TIFF image decodes
with (``Image._codec``), the Python read engine, a reader's private caches and handles,
the reference decoders used without native code. The Rust route has none of these in
Python: File, Image and open are Rust classes and functions (micro-reader-core), and
test_rust_file_guard checks that it imports no Python reader and no tifffile. On the Rust
route such a check holds by construction (every image is decoded by the crate) or has no
counterpart (a Python cache); the pixels are checked on both routes.

``python_route_only`` marks a test that checks nothing but a Python internal; its reason
says what the Rust route checks instead. A behaviour the Rust route lacks is not marked
here: it stays a failing test (or a route-aware assertion of the refusal) and a known gap.
"""
import pytest

import micro_reader

RUST = micro_reader.FILE_ROUTE == "rust"


def default_open(*args, **kwargs):
    """``open`` of this session's route with its real defaults (``axes="canonical"``):
    conftest makes ``micro_reader.open`` default to ``axes="native"``. The Rust route's
    is the crate's (``micro_reader_core.open``), the Python route's ``_registry.open``; a test
    that imports ``_registry.open`` itself reads on the Python layer on either route."""
    if RUST:
        from micro_reader_core import open as route_open
    else:
        from micro_reader._registry import open as route_open
    return route_open(*args, **kwargs)


def python_route_only(reason):
    """Skip on the Rust route: the test checks a Python internal only (``reason``: what
    stands for it on the Rust route)."""
    return pytest.mark.skipif(RUST, reason=f"a Python-route internal; on the Rust route: {reason}")


def decoded_by_micro_reader(image, codec=None):
    """Whether micro-reader decodes ``image`` itself (``codec``: with that codec) rather
    than handing it to tifffile. Always so on the Rust route: the crate decodes every
    image it opens and refuses the rest (UnsupportedFormatError)."""
    if RUST:
        return True
    while not hasattr(image, "_codec") and getattr(image, "source", None) is not None:
        image = image.source
    return image._codec is not None if codec is None else image._codec == codec


def separate_reads(monkeypatch, module, n=0, name="SEPARATE_READ_BYTES"):
    """Bytes a read skips between rows at most (0: one read per row): the Python reader's
    *module* constant, and on the Rust route the crate's read gap (conftest sets it back
    after the test)."""
    monkeypatch.setattr(module, name, n)
    if RUST:
        import micro_reader_core
        micro_reader_core.set_read_gap(n)


def limit_open_members(request, monkeypatch, n, module, name, setter):
    """At most `n` member files kept open: the Python route's `module.name`, the crate's
    process setting `micro_reader_core.<setter>` on the Rust route (set back after the
    test)."""
    if RUST:
        import micro_reader_core
        getattr(micro_reader_core, setter)(n)
        request.addfinalizer(lambda: getattr(micro_reader_core, setter)(None))
    else:
        monkeypatch.setattr(module, name, n)


def open_members(f, python):
    """The member files `f` keeps open now: `python(f)` on the Python route, the crate's
    count (`File::open_members`) on the Rust route."""
    return f._open_members() if RUST else python(f)
