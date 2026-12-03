"""Gatan Digital Micrograph DM3 / DM4 (``.dm3``, ``.dm4``), read in Rust (crate
micro-reader-formats, module ``gatan``): the tag tree parsed, the images of
``ImageList`` found, read plans made there; the pixels are read by the read engine.

- Images: each entry of ``ImageList`` but the thumbnail (the first entry, when there
  are several, which Digital Micrograph stores as a preview: offered as ``thumbnail``
  when its pixel type is read). Axes x, y, then a third axis by its calibration's unit:
  z for a length, t for a time, else the ``sequence`` index (nothing says what it is).
- Pixel size: ``Calibrations/Dimension`` scale and units per axis (``µm``, ``nm``, ...);
  reciprocal units (diffraction) and unknown ones are left out.
- Pixel types: integers, floats, complex (3, 13) and binary; RGB and packed complex images are refused.
- Every tag (numbers and strings) is kept in the main image's original metadata.
"""
from __future__ import annotations

import numpy as np

from .. import _engine, _pool
from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._metadata import Metadata, SPACE_UNITS, TIME_UNITS, quantity, unit_name

NAME = "gatan"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: DM is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "GatanModel")

#: bytes read as one piece where rows are skipped
_GAP = 1 << 16


def sniff(head: bytes, path: str) -> bool:
    """Version 3 or 4, then a byte-order word of 0 or 1 where the version puts it."""
    return _CORE and _core.gatan_is(head[:16])


def _third_axis(info: dict) -> str:
    cal = info["calibration"]
    unit = unit_name(cal[2][2]) if len(cal) > 2 else None
    if unit in SPACE_UNITS:
        return "z"
    if unit in TIME_UNITS:
        return "t"
    return "sequence"


class _DmImage(Image):
    def __init__(self, dfile: "_DmFile", k: int, position: int, info: dict, plane: int = 0, index: dict = None):
        dims = [int(d) for d in info["dims"]]
        x, y = dims[0], dims[1] if len(dims) > 1 else 1
        third = _third_axis(info) if len(dims) > 2 else None
        t = dims[2] if third == "t" else 1
        z = dims[2] if third == "z" else 1
        super().__init__(position, "tczyx", (t, 1, z, y, x), np.dtype(info["dtype"]),
                         index=index or {"series": position})
        self._file, self._k, self._info, self._plane, self._third = dfile, k, info, plane, third
        self._closed = False
        if info["thumbnail"]:
            self._own_name = "thumbnail"
            self._role = "thumbnail"
        elif info.get("name"):
            self._own_name = info["name"]

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this DM image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        eng = _engine.engine()
        if eng is None:
            raise UnsupportedFormatError(
                f"{self._file.path!r}: Gatan DM files are read by micro-reader-core's engine, which "
                "MICRO_READER_ENGINE=0 or MICRO_READER_NO_NATIVE turned off")
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        ts, _cs, zs, ys, xs = block
        planes = []
        for t in range(ts.start, ts.stop):
            for z in range(zs.start, zs.stop):
                plane = t if self._third == "t" else z if self._third == "z" else self._plane
                planes.append((plane, (t - ts.start) * out.strides[0] + (z - zs.start) * out.strides[2]))
        data, n = self._file._model.plan(self._k, planes, (ys.start, ys.stop), (xs.start, xs.stop),
                                         [out.strides[3], out.strides[4]])
        rows = np.frombuffer(data, dtype=np.int64).reshape(n, _core.PLAN_COLUMNS).copy()
        rows[:, 0] = self._file._handle.engine_file(eng)
        rows[:, 13] += out.__array_interface__["data"][0]
        codecs = [_engine.codec("raw", self.dtype.itemsize, 1, big_endian=not self._file._model.little, gap=_GAP)]
        try:
            read = eng.read(rows, codecs, [], out, _pool.decode_threads())
        except (ValueError, OSError) as exc:            # the engine names the file and offset
            raise CorruptFileError(str(exc)) from exc
        return out, read

    def _read_metadata(self):
        cal = self._info["calibration"]
        sizes = {}
        for axis, k in (("x", 0), ("y", 1), (self._third, 2)):
            if axis in ("x", "y", "z", "t") and k < len(cal):
                q = quantity(cal[k][0], cal[k][2])
                if q is not None:
                    sizes[axis] = q
        return Metadata(pixel_sizes=sizes, channels=Metadata.unknown(1).channels)

    def close(self) -> None:
        self._closed = True


class _DmFile(File):
    backend = NAME
    format = "gatan-dm"

    def __init__(self, path: str, model):
        from .._io import ThreadHandles
        self._model = model
        self._handle = ThreadHandles(path)
        infos = model.images()
        main = [(k, i) for k, i in enumerate(infos) if not i["thumbnail"]]
        refused = [i for _, i in main if i["dtype"] is None]
        if refused and len(refused) == len(main):
            raise UnsupportedFormatError(
                f"{path!r}: Gatan DM pixel type {refused[0]['data_type']} (RGB, packed complex or another type) is not read yet")
        images = []
        for k, info in [(k, i) for k, i in enumerate(infos) if i["dtype"] is not None]:
            dims = info["dims"]
            if len(dims) > 3:
                raise UnsupportedFormatError(f"{path!r}: a Gatan DM image of {len(dims)} dimensions")
            if len(dims) == 3 and _third_axis(info) == "sequence":
                for q in range(int(dims[2])):
                    images.append(_DmImage(self, k, len(images), info, q, {"series": k, "sequence": q}))
            else:
                images.append(_DmImage(self, k, len(images), info))
        self._extra = dict(model.tags())
        for image in images:
            if not image._info["thumbnail"]:
                image._extra = self._extra
                break
        super().__init__(path, images)

    def _mosaic_levels(self, series, images):
        return None

    def close(self) -> None:
        super().close()
        self._handle.close()


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _DmFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is a Gatan DM file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.GatanModel(path)
    except ValueError as exc:
        text = str(exc)
        kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
        raise kind(f"{path!r}: {text.split(': ', 1)[-1]}") from None
    except OSError as exc:
        raise CorruptFileError(f"{path!r}: {exc}") from None
    return _DmFile(path, model)
