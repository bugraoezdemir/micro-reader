"""Read counters and file groups for the Python reader (``_base``): the core's classes
(micro-reader-core), which the Rust route takes directly, and ``replace``."""
from __future__ import annotations

# the classes are Rust's (micro-reader-core, api_values.rs), one set for both routes
from micro_reader_core import FileGroup, Grouping, ReadStats  # noqa: F401

def replace(obj, /, **changes):
    """*obj* with *changes* (``dataclasses.replace`` for micro-reader's own classes, which are
    Rust's and give ``__replace__``; a Python dataclass too)."""
    own = getattr(type(obj), "__replace__", None)
    if own is not None:
        return own(obj, **changes)
    import dataclasses
    return dataclasses.replace(obj, **changes)
