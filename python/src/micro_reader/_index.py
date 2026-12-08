"""numpy basic indexing, reduced to what a storage backend can serve: the reader crate's
``index::normalise`` (micro-reader-core, ``api_index.rs``), one rule for both routes.

Backends only ever read contiguous, unit-step spans.  Integer indices and steps are
applied to the result in memory afterwards, so every backend gets numpy semantics.
``normalise_index(key, shape)`` -> (per-axis (start, stop), axes to squeeze, steps)."""
from micro_reader_core import normalise_index  # noqa: F401
