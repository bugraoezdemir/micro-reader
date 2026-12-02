"""MRC and DeltaVision on the Rust model (Workplan RP6, decision MR-17):
``micro_reader_core.MrcModel`` / ``DvModel`` read the header, make the image and its
metadata (DeltaVision: the softWoRx logs too, when the metadata is asked for) and read
the pixels; this module only wraps them. The rules are the Python backends' (``mrc``,
``dv``) docstrings. The default since the speed session (decision MR-16, task MR48):
``MICRO_READER_MRC=rust``, ``MICRO_READER_DV=rust``.
"""
from __future__ import annotations

import os
import warnings

import numpy as np

from .._base import Image
from .._errors import CompositeWarning, SkewedGridWarning
from .._metadata import Channel, Metadata, Quantity
from . import _rust_error

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python reader
    _core = None


def available(name: str) -> bool:
    return _core is not None and hasattr(_core, name)


def _quantity(v):
    return None if v is None else Quantity(float(v[0]), v[1])


def _model(cls, path: str):
    from .. import _parts
    known = _parts.known_head(path)      # the file's head and size, read by micro_reader.open
    try:
        if known is not None:
            return cls(path, known[0], known[1])     # no stat, open or close of the file again
        os.path.getsize(path)                          # a missing file: FileNotFoundError, as before
        return cls(path)
    except ValueError as exc:
        raise _rust_error.error(exc) from None


class _RustRawImage(Image):
    """An uncompressed image the model reads: any rectangle exactly."""

    exact_reads = True

    def __init__(self, path: str, model, image: dict):
        super().__init__(0, image["axes"], tuple(int(n) for n in image["shape"]),
                         np.dtype(image["dtype"]), name=os.path.basename(path))
        self._path, self._model = path, model
        self._closed = False

    def _read_block(self, block):
        if self._closed:
            raise ValueError(f"this {self._kind} image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        try:
            # the Python reader's tuning (tests set them on the mrc module)
            from . import mrc
            read = self._model.read(tuple((s.start, s.stop) for s in block), out.reshape(-1).view(np.uint8),
                                    mrc.CHUNK_BYTES, mrc.SEPARATE_READ_BYTES)
        except ValueError as exc:
            raise _rust_error.error(exc) from None
        return out, int(read)

    def close(self) -> None:
        self._closed = True


class RustMrcImage(_RustRawImage):
    _kind = "MRC"

    def __init__(self, path: str, model, image: dict):
        super().__init__(path, model, image)
        sizes = {a: _quantity(v) for a, v in image["sizes"].items()}
        self._metadata = Metadata(pixel_sizes=sizes, channels=(Channel(),))


class RustDvImage(_RustRawImage):
    _kind = "MRC"                   # the Python route reads its sections through the MRC image

    def _read_metadata(self):
        m = self._model.metadata()
        for text in m["warnings"]:
            warnings.warn(CompositeWarning(text), stacklevel=4)
        channels = tuple(Channel(name=name, emission_wavelength=_quantity(em),
                                 excitation_wavelength=_quantity(ex))
                         for name, em, ex in m["channels"])
        return Metadata(pixel_sizes={a: _quantity(v) for a, v in m["sizes"].items()},
                        channels=channels)


def open_mrc(path: str):
    """``mrc.open`` on the Rust model."""
    from .mrc import _MrcFile
    model = _model(_core.MrcModel, path)
    image = model.image()
    if image["skewed"]:
        warnings.warn(SkewedGridWarning(image["skewed"]), stacklevel=4)
    return _MrcFile(path, [RustMrcImage(path, model, image)])


def open_dv(path: str):
    """``dv.open`` on the Rust model."""
    from .dv import _DvFile
    model = _model(_core.DvModel, path)
    return _DvFile(path, [RustDvImage(path, model, model.image())])
