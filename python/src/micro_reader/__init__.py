"""micro-reader: read exactly the rectangle you ask for.

>>> import micro_reader
>>> with micro_reader.open("image.mrc") as f:
...     block = f.images[0].read(z=0, y=slice(0, 512))
"""
from . import _eubi_guard  # first: refuses old eubi before any backend loads (plan 8.28)
_eubi_guard.check()
from . import _core_guard  # then: the micro-reader-core beside it is the line it was built with
_core_guard.check()
from ._version import __version__

# micro-reader's classes, exceptions and warnings are Rust's (micro-reader-core): one set
# for both routes
from micro_reader_core import (INDEX_NAMES, PLATE_INDICES, SAMPLED_INDICES, Acquisition, Axis, Channel,
                               Collection, CompanionWarning, CompositeWarning, CoordinateSystem,
                               CorruptFileError, DamagedFileWarning, Field, FileGroup, Grouping,
                               InvariantError, MemoryLimitError, Metadata, MicroReaderError,
                               MissingImagesWarning, NotInItsSet, Plate, PlateLayoutWarning, PlanePositions, Quantity,
                               ReadStats, SkewedGridWarning, StoredValuesWarning, Transformation,
                               UnsupportedFormatError, Well)

import os as _os

#: which reader gives File and Image: "rust", the reader crate (micro-reader-core: File,
#: Image, open and the rest are Rust; Python only imports them), or "python", the Python
#: reader (``_base``, ``_registry`` and the backends). ``MICRO_READER_FILE`` chooses; Rust
#: is the default since 2026-12-07 (Workplan MR38: on 493 files of 40 format families the
#: Rust route opened in 0.71 of the Python route's time, read in 0.97, and read 16 x 16
#: windows in 0.25, with identical pixels). ``MICRO_READER_FILE=python`` keeps the Python
#: route for a few releases.
FILE_ROUTE = "python" if _os.environ.get("MICRO_READER_FILE", "rust").lower() == "python" else "rust"

if FILE_ROUTE == "rust":
    from micro_reader_core import File, Image, group_files, open, read_many  # noqa: A004
    # the process-wide settings are the crate's (micro_reader::settings, ::memory)
    from micro_reader_core import (cache_limit, cached_bytes, decode_threads, memory_limit, set_cache_limit,
                                   set_decode_threads, set_memory_limit)
    from micro_reader_core import READER_BACKENDS as _READER_BACKENDS
    #: the format readers, in the order they are tried (their names)
    BACKENDS = list(_READER_BACKENDS)
    del _READER_BACKENDS
else:
    from ._memory import memory_limit, set_memory_limit
    from ._io import cache_limit, cached_bytes, set_cache_limit
    from ._pool import decode_threads, set_decode_threads
    from ._base import File, Image
    from ._registry import BACKENDS, open  # noqa: A004 - the public entry point
    from ._groups import group_files
    from ._many import read_many
del _os

__all__ = [
    "open", "read_many", "group_files", "FileGroup", "Grouping", "File", "Image", "INDEX_NAMES", "PLATE_INDICES", "SAMPLED_INDICES", "ReadStats",
    "BACKENDS", "Metadata", "PlanePositions", "Channel", "Quantity", "Plate", "Well", "Field", "Acquisition",
    "Axis", "CoordinateSystem", "Transformation", "Collection",
    "decode_threads", "set_decode_threads", "memory_limit", "set_memory_limit",
    "cache_limit", "set_cache_limit", "cached_bytes",
    "MicroReaderError", "UnsupportedFormatError", "CorruptFileError", "InvariantError",
    "MemoryLimitError", "DamagedFileWarning",
    "MissingImagesWarning", "CompanionWarning", "CompositeWarning", "PlateLayoutWarning",
    "SkewedGridWarning", "StoredValuesWarning", "FILE_ROUTE", "__version__",
]
