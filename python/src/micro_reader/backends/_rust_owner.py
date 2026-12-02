"""The owner rules of composite formats on Rust (Workplan RP6, decision MR-17):
``micro_reader_core.owner_part`` says which main file a part belongs to, as the format's
Python ``owner`` does; the switch of the format (``MICRO_READER_<FMT>=rust``) picks it.
"""
from __future__ import annotations

import os
import warnings

from .. import _parts
from .._errors import CompositeWarning, MicroReaderError

#: what the Rust owner rules warn, by kind
WARNINGS = {"composite": CompositeWarning}
#: an owner the Rust route does not give: run the Python rule
PYTHON = object()


def owner(kind: str, switch: str, path: str, head):
    """The format's ``Part`` for *path* on the Rust route, None when it is no part, or
    ``PYTHON`` when the switch is off (or micro-reader-core is missing)."""
    from .. import _routes
    if not _routes.rust(switch.removeprefix("MICRO_READER_")):
        return PYTHON
    try:
        import micro_reader_core as core
    except ImportError:
        return PYTHON
    if not hasattr(core, "owner_part"):
        return PYTHON
    answer = core.owner_part(kind, path, None if head is None else bytes(head))
    for k, text in answer["warnings"]:
        warnings.warn(WARNINGS.get(k, UserWarning)(text), stacklevel=4)
    if answer["error"] is not None:
        raise MicroReaderError(answer["error"])
    part = answer["part"]
    return None if part is None else _parts.Part(*part)
