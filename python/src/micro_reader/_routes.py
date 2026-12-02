"""Which route reads a format: the Rust model, or the Python one before it.

Every format ported to Rust has a switch, ``MICRO_READER_<FORMAT>=rust`` or ``=python``
(Workplan MR47: the Python route stays behind it for a few minor releases as a safeguard).
``DEFAULTS`` holds what a switch that is not set means. Every ported format is read in
Rust by default since the speed session (Workplan MR48, 2026-12-02: every family's reads
at or below the Python route's, pixels identical); ND2, Leica and CZI were first, with
decision V-3 (2026-11-28). ``MICRO_READER_ROUTE=python`` reads every format on the Python
route, ``MICRO_READER_<FORMAT>=python`` one format (it wins over ``MICRO_READER_ROUTE``).
"""
from __future__ import annotations

import os

#: the formats read in Rust, each with its switch (``MICRO_READER_<FORMAT>``)
FORMATS = (
    "TIFF", "ND2", "LIF", "CZI", "HDF5", "BDV", "OIR", "OIF", "VSI", "MRC", "DV", "KLB",
    "ICS", "RASTER", "NDPIS", "METAMORPH", "MICROMANAGER", "COMPANION", "HARMONY", "INCELL",
    "CELLOMICS", "METAXPRESS", "JDCE", "CV7000", "FLEX", "SCANR",
)

#: format -> the route when its switch is not set
DEFAULTS = {fmt: "rust" for fmt in FORMATS}


def route(fmt: str) -> str:
    """"rust" or "python": the route of format *fmt* (``MICRO_READER_<FMT>``). With
    ``MICRO_READER_NO_NATIVE=1`` (no native code at all: the reference decoders, no read
    engine) or ``MICRO_READER_ENGINE=0`` (the engine off) a switch that is not set means
    the Python route: the Rust models read through the engine."""
    switch = os.environ.get(f"MICRO_READER_{fmt}")
    if switch is not None:
        return switch
    every = os.environ.get("MICRO_READER_ROUTE")      # one switch for every format (MR47)
    if every in ("python", "rust") and fmt in DEFAULTS:
        return every
    if os.environ.get("MICRO_READER_NO_NATIVE") or os.environ.get("MICRO_READER_ENGINE") == "0":
        return "python"
    return DEFAULTS.get(fmt, "python")


def rust(fmt: str) -> bool:
    """Whether format *fmt* is read on the Rust route."""
    return route(fmt) == "rust"
