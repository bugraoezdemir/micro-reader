"""CellH5 (CellCognition's HDF5 layout: ``.ch5``), read in Rust (crate
micro-reader-formats, module ``cellh5``, on its own HDF5 reader; no h5py): one image per
position, ``/sample/<s>/plate/<plate>/experiment/<well>/position/<pos>/image/channel``
with axes ``ctzyx``, named "<plate> <well> <position>". Channel names and colours from
``/definition/image/channel``, the voxel size when the file records one, the time step
from the frames' stamps when they rise from every frame to the next. Reads are planned in Rust and the chunks
decoded by the read engine (its "hdf5" codec).

Segmentation (``image/region``), objects and features are not read.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .. import _engine, _memory, _pool
from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._io import ThreadHandles
from .._metadata import Channel, Metadata, Quantity
from ._hdf5 import is_hdf5

NAME = "cellh5"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: CellH5 is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "CellH5Model")


def sniff(head: bytes, path: str) -> bool:
    """An HDF5 file holding /definition and /sample (CellH5), asked of the Rust reader."""
    return _CORE and is_hdf5(head) and _core.cellh5_is(path)


class _CellH5Image(Image):
    def __init__(self, cfile: "_CellH5File", k: int, info: dict):
        chunk = tuple(int(c) for c in info["chunk"])
        super().__init__(k, "ctzyx", tuple(int(n) for n in info["shape"]), np.dtype(info["dtype"]),
                         name=info["name"], index={"series": k}, read_unit=chunk)
        self._file, self._k, self._info = cfile, k, info
        self._own_name = info["name"]
        self._closed = False
        self._codecs: dict = {}

    def _codec(self, mask: int):
        spec = self._codecs.get(mask)
        if spec is None:
            info = self._info
            spec = self._codecs[mask] = _engine.codec(
                "hdf5", info["itemsize"], 1, big_endian=info["big_endian"],
                hdf5=tuple((int(i), tuple(int(v) for v in p)) for i, p in info["filters"]),
                hdf5_mask=int(mask))
        return spec

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this CellH5 image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        out = np.zeros(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        eng = _engine.engine()
        if eng is None:
            raise UnsupportedFormatError(
                f"{self._file.path!r}: CellH5 is read by micro-reader-core's engine, which "
                "MICRO_READER_ENGINE=0 or MICRO_READER_NO_NATIVE turned off")
        region = [(s.start, s.stop) for s in block]
        data, n, masks = self._file._model.plan(self._k, region, list(out.strides))
        if n == 0:
            return out, 0
        rows = np.frombuffer(data, dtype=np.int64).reshape(n, _core.PLAN_COLUMNS).copy()
        rows[:, 0] = self._file._handle.engine_file(eng)
        rows[:, 13] += out.__array_interface__["data"][0]
        codecs = [self._codec(m) for m in masks]
        chunk = int(np.prod(self._info["chunk"], dtype=np.int64)) * self.dtype.itemsize
        threads = _pool.decode_threads()
        hold = min(_memory.memory_limit(), min(threads, n) * (chunk + (4 << 20)))
        try:
            with _memory.reserve(hold, "CellH5 chunks decoded by the read engine"):
                read = eng.read(rows, codecs, [], out, threads)
        except (ValueError, OSError) as exc:           # the engine names the file and offset
            raise CorruptFileError(str(exc)) from exc
        return out, read

    def _read_metadata(self):
        model = self._file._model
        sizes = {}
        for axis, v in zip("xyz", model.voxel):
            if v and (axis != "z" or self.shape[2] > 1):
                sizes[axis] = Quantity(float(v), "micrometer")
        step = self._info["time_step"]
        if step and self.shape[1] > 1:
            sizes["t"] = Quantity(float(step), "second")
        names = model.channels
        n_c = self.shape[0]
        channels = tuple(Channel(name=names[c][0], color=names[c][1]) if c < len(names) else Channel()
                         for c in range(n_c))
        return Metadata(pixel_sizes=sizes, channels=channels)

    def close(self) -> None:
        self._closed = True


class _CellH5File(File):
    backend = NAME
    format = "cellh5"

    def __init__(self, path: str, model):
        self._model = model
        self._handle = ThreadHandles(path)
        images = [_CellH5Image(self, k, info) for k, info in enumerate(model.images())]
        super().__init__(path, images)

    def _mosaic_levels(self, series, images):
        return None

    def close(self) -> None:
        super().close()
        self._handle.close()


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _CellH5File:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is CellH5, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.CellH5Model(path)
    except ValueError as exc:
        text = str(exc)
        kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
        raise kind(f"{path!r}: {text.split(': ', 1)[-1]}") from None
    except OSError as exc:
        raise CorruptFileError(f"{path!r}: {exc}") from None
    return _CellH5File(path, model)
