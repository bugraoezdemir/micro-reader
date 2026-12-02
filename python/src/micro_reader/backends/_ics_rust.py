"""ICS / IDS on the Rust model (Workplan RP6, decision MR-17): ``micro_reader_core.ics_image``
reads the header, the layout, where the pixels are (and a gzip member's deflate stream),
makes the metadata and reads the pixels (the section reader MRC uses, with the Python
reader's read pattern and counts; gzip pixels from the stream inflated in Rust, whose
decoders keep their place and share checkpoints, as ``_stream`` does). The default since the
speed session (decision MR-16, task MR48): ``MICRO_READER_ICS=rust``.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np

from .._base import Image
from .._metadata import Channel, Metadata, Quantity
from . import ics
from . import _rust_error

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: the Python reader
    _core = None


def available() -> bool:
    return _core is not None and hasattr(_core, "IcsModel")


def _quantity(v):
    return None if v is None else Quantity(float(v[0]), v[1])


class RustIcsImage(ics._IcsImage):
    """The whole ICS image from the Rust model: its dimensions in the file's order,
    fastest last."""

    def __init__(self, path: str, model, m: dict):   # noqa: D107 - the model's image
        layout = SimpleNamespace(dtype=np.dtype(m["dtype"]), nbytes=int(m["nbytes"]),
                                 compression=m["compression"], coordinates=m["coordinates"])
        Image.__init__(self, 0, m["axes"], tuple(int(n) for n in m["shape"]), layout.dtype,
                       name=os.path.splitext(os.path.basename(path))[0])
        self._data, self._offset, self._layout, self._entries = m["data"], int(m["offset"]), layout, None
        self._path = path
        self._flip = layout.coordinates == "cartesian"
        self._closed = False
        self._deflate = None if m["deflate"] is None else tuple(int(v) for v in m["deflate"])
        self._model, self._core_model = m, model

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this ICS image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        try:
            read = self._core_model.read([(s.start, s.stop) for s in block], out.reshape(-1).view(np.uint8),
                                         ics.SEPARATE_READ_BYTES)
        except ValueError as exc:
            raise _rust_error.error(exc) from None
        return out, int(read)

    def close(self) -> None:
        self._closed = True
        self._core_model.forget()                   # the gzip stream's file handles

    def _read_metadata(self):
        m = self._model
        channels = tuple(Channel(excitation_wavelength=_quantity(ex), emission_wavelength=_quantity(em))
                         for ex, em in m["channels"])
        return Metadata(pixel_sizes={a: _quantity(v) for a, v in m["sizes"].items()}, channels=channels)


def open_file(path: str):
    """``ics.open`` on the Rust model."""
    try:
        model = _core.IcsModel(path)
    except ValueError as exc:
        raise _rust_error.error(exc) from None
    return ics._IcsFile(path, [RustIcsImage(path, model, model.image())])
