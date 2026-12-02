"""The exception of a Rust model's refusal (Workplan WP20 ports).

micro-reader-core raises ``ValueError`` with the Rust error's text, which starts with its
kind ("malformed: ", "truncated: ", "unsupported: "); an unsupported file's text is marked
once more ("unsupported: unsupported: ..."). The Python readers' messages carry no kind
word, so the Rust routes' messages are made the same: the kind decides the class, and is
taken off the text.
"""
from __future__ import annotations

import warnings

from .._errors import (CompositeWarning, CorruptFileError, MissingImagesWarning, PlateLayoutWarning,
                       UnsupportedFormatError)

#: the warnings an error may carry (micro_reader_formats::error::Error::warnings), by kind
WARNINGS = {"missing": MissingImagesWarning, "composite": CompositeWarning, "layout": PlateLayoutWarning}
#: the kind words of micro_reader_formats::error::ErrorKind::word
KINDS = ("malformed: ", "truncated: ", "unsupported: ")
MARK = "unsupported: "


def error(exc: Exception) -> Exception:
    """``UnsupportedFormatError`` or ``CorruptFileError`` with the message alone, after
    the warnings due before it (the exception's ``warnings``: what the Python reader warns
    before it raises)."""
    for kind, message in getattr(exc, "warnings", ()) or ():
        warnings.warn(WARNINGS.get(kind, UserWarning)(message), stacklevel=3)
    text = str(exc)
    unsupported = text.startswith(MARK)
    if unsupported:
        text = text[len(MARK):]
    for kind in KINDS:
        if text.startswith(kind):
            text = text[len(kind):]
            break
    return (UnsupportedFormatError if unsupported else CorruptFileError)(text)
