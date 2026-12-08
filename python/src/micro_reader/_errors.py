"""Exceptions and warnings: defined in Rust (micro-reader-core, ``api_errors.rs``) with
``micro_reader`` as their module, so they pickle across processes. Only ``OpenInstead`` is
Python: the Python route's internal signal, never raised to a caller."""
from micro_reader_core import (CompanionWarning, CompositeWarning, CorruptFileError,  # noqa: F401
                               DamagedFileWarning, InvariantError, MemoryLimitError, MicroReaderError,
                               MissingImagesWarning, NotInItsSet, PlateLayoutWarning, SkewedGridWarning,
                               StoredValuesWarning, UnsupportedFormatError)


class OpenInstead(Exception):
    """Internal, not an error (the Python route only): a backend found that *path* is a member
    of a set and that the set's metadata file (``.path``) is what opens it (``open``'s
    ``multifile=True``); the registry opens that file with the same options."""

    def __init__(self, path: str):
        super().__init__(path)
        self.path = path
