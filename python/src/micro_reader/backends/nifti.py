"""NIfTI-1 / NIfTI-2 (``.nii``, ``.nii.gz``, ``.hdr`` + ``.img``) and Analyze 7.5
headers, read in Rust (crate micro-reader-formats, module ``nifti``).

- Axes: x, y, z, t from ``dim``; the fifth dimension (components, e.g. vectors) is c;
  RGB / RGBA voxels are colour samples. The sixth and seventh dimensions are refused.
- Values are the stored ones: ``scl_slope`` / ``scl_inter`` are in the original metadata,
  not applied (micro-reader does not process pixels).
- Pixel size: ``pixdim`` in the unit of ``xyzt_units``; none when the unit is unknown
  (Analyze headers have none).
"""
from __future__ import annotations

import builtins

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._metadata import Metadata, quantity

NAME = "nifti"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: NIfTI is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "NiftiModel")

#: Bytes of the head needed to tell a header (NIfTI-1 is 348, NIfTI-2 540)
HEAD = 540


def sniff(head: bytes, path: str) -> bool:
    """A NIfTI-1 / -2 header by its size field and magic; an Analyze ``.hdr``; a gzip
    file named ``.nii.gz`` / ``.hdr.gz``."""
    if not _CORE:
        return False
    if len(head) < HEAD and head[:2] != b"\x1f\x8b":
        try:
            with builtins.open(path, "rb") as f:      # this module's open() is the backend's
                head = f.read(HEAD)
        except OSError:
            return False
    return _core.nifti_is(head[:HEAD], path)


class _NiftiImage(Image):
    def __init__(self, nfile: "_NiftiFile", header: dict):
        nx, ny, nz, nt, nc = (int(v) for v in header["sizes"])
        samples = int(header["samples"])
        axes, shape = ("tczyx", (nt, nc, nz, ny, nx)) if samples == 1 else ("tczyxs", (nt, nc, nz, ny, nx, samples))
        super().__init__(0, axes, shape, np.dtype(header["dtype"]), index={"series": 0})
        self._file, self._header = nfile, header
        self._closed = False
        self._extra = {k: v for k, v in header.items() if k not in ("sizes", "pixdim")}

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this NIfTI image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        ts, cs, zs, ys, xs = block[:5]
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        plane_shape = self.shape[3:]
        buf = np.empty((zs.stop - zs.start,) + plane_shape, dtype=self.dtype)
        rest = (ys, xs) + tuple(block[5:])
        for t in range(ts.start, ts.stop):
            for c in range(cs.start, cs.stop):
                try:
                    self._file._model.read(zs.start, zs.stop, t, c, buf.reshape(-1).view(np.uint8))
                except ValueError as exc:
                    raise CorruptFileError(f"{self._file.path!r}: {str(exc).split(': ', 1)[-1]}") from None
                except OSError as exc:
                    raise CorruptFileError(f"{self._file.path!r}: {exc}") from None
                out[t - ts.start, c - cs.start] = buf[(slice(None),) + rest]
        return out, out.nbytes

    def _read_metadata(self):
        h = self._header
        sizes = {}
        for axis, v in zip("xyz", h["pixdim"][:3]):
            q = quantity(abs(v), h["space_unit"]) if h["space_unit"] else None
            if q is not None and (axis != "z" or self.shape[2] > 1):
                sizes[axis] = q
        if self.shape[0] > 1 and h["time_unit"]:
            q = quantity(h["pixdim"][3], h["time_unit"])
            if q is not None:
                sizes["t"] = q
        return Metadata(pixel_sizes=sizes, channels=Metadata.unknown(self.shape[1]).channels)

    def _member_paths(self) -> set:
        return {self._file.path, self._header["data_path"]}

    def close(self) -> None:
        self._closed = True


class _NiftiFile(File):
    backend = NAME

    def __init__(self, path: str, model):
        self._model = model
        header = model.header()
        self.format = {0: "analyze", 1: "nifti1", 2: "nifti2"}[int(header["version"])]
        super().__init__(path, [_NiftiImage(self, header)])

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _NiftiFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is a NIfTI file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.NiftiModel(path)
    except ValueError as exc:
        text = str(exc)
        kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
        raise kind(f"{path!r}: {text.split(': ', 1)[-1]}") from None
    except OSError as exc:
        raise CorruptFileError(f"{path!r}: {exc}") from None
    return _NiftiFile(path, model)
