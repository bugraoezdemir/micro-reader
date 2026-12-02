"""NRRD (Nearly Raw Raster Data: ``.nrrd``, or a ``.nhdr`` header and its data files),
read in Rust (crate micro-reader-formats, module ``nrrd``): the header parsed and the
data read and decoded (raw, gzip, text, hex) there.

- Axes: an axis is spatial when its ``kinds`` entry says so (``domain``, ``space``),
  else when its space direction is not ``none``, its spacing or axis minimum not NaN.
  Spatial axes are x, y, z in order; ``time`` is t; the first other axis is c (``s`` when
  it is the fastest axis and its kind a colour). A file that marks no axis either way
  has x, y, z first. A further axis is the ``sequence`` index (one image per position;
  nothing says what it is).
- Pixel size: the length of each spatial axis' space direction, else its spacing, in the
  unit the header gives (``space units`` / ``units``); none without a unit.
- Every header field is kept in the main image's original metadata.
"""
from __future__ import annotations

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError
from .._metadata import Metadata, quantity
from . import _rules

NAME = "nrrd"

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: NRRD is refused
    _core = None

_CORE = _core is not None and hasattr(_core, "NrrdModel")

@_rules.rule
def sniff(head: bytes, path: str) -> bool:
    """An NRRD header ("NRRD000" and a digit)."""
    return head[:7] == b"NRRD000" and head[7:8].isdigit()


class _NrrdImage(Image):
    def __init__(self, nfile: "_NrrdFile", k: int, axes: str, shape: tuple, seq):
        index = {"series": 0} if seq is None else {"series": 0, "sequence": seq}
        super().__init__(k, axes, shape, np.dtype(nfile._model.dtype), index=index)
        self._file, self._seq = nfile, seq
        self._closed = False
        if k == 0:
            self._extra = dict(nfile._model.fields)

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this NRRD image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        model = self._file._model
        sizes, roles = self._file._sizes, self._file._roles
        n = len(sizes)
        slow = roles[-1]
        if slow == "sequence":
            k0, k1 = self._seq, self._seq + 1
        else:
            s = block[self.axes.index(slow)]
            k0, k1 = s.start, s.stop
        shape = list(reversed(sizes))
        shape[0] = k1 - k0
        buf = np.empty(shape, dtype=self.dtype)
        try:
            model.read(k0, k1, buf.reshape(-1).view(np.uint8))
        except ValueError as exc:
            raise CorruptFileError(f"{self._file.path!r}: {str(exc).split(': ', 1)[-1]}") from None
        except OSError as exc:
            raise CorruptFileError(f"{self._file.path!r}: {exc}") from None
        labels = [roles[n - 1 - i] for i in range(n)]               # per array axis, slowest first
        pick = []
        for i, label in enumerate(labels):
            if label == "sequence":
                pick.append(0 if i == 0 else self._seq)
            elif i == 0:
                pick.append(slice(None))                            # read as cut
            else:
                pick.append(block[self.axes.index(label)])
        a = buf[tuple(pick)]
        kept = [label for label in labels if label != "sequence"]
        a = a.transpose([kept.index(ax) for ax in self.axes if ax in kept])
        for pos, ax in enumerate(self.axes):
            if ax not in kept:
                a = np.expand_dims(a, pos)
        out = np.ascontiguousarray(a)
        return out, out.nbytes

    def _read_metadata(self):
        model = self._file._model
        sizes = {}
        for role, spacing in zip(self._file._roles, model.spacing):
            q = quantity(spacing[0], spacing[1]) if role in ("x", "y", "z", "t") and spacing and spacing[1] else None
            if q is not None:
                sizes[role] = q
        n_c = self.shape[self.axes.index("c")]
        return Metadata(pixel_sizes=sizes, channels=Metadata.unknown(n_c).channels)

    def _member_paths(self) -> set:
        return {self._file.path, *self._file._model.files}

    def close(self) -> None:
        self._closed = True


class _NrrdFile(File):
    backend = NAME
    format = "nrrd"

    def __init__(self, path: str, model):
        self._model = model
        self._sizes = [int(s) for s in model.sizes]
        self._roles = list(model.roles)
        seq = [k for k, r in enumerate(self._roles) if r == "sequence"]
        if len(seq) > 1:
            raise UnsupportedFormatError(
                f"{path!r}: {len(seq)} NRRD axes that are neither spatial nor marked (kinds "
                f"{list(model.kinds) or 'none'}); micro-reader reads one such axis, as its "
                "'sequence' index")
        axes = "tczyx" + ("s" if "s" in self._roles else "")
        size = dict(zip(self._roles, self._sizes))
        shape = tuple(size.get(a, 1) for a in axes)
        positions = [None] if not seq else list(range(self._sizes[seq[0]]))
        images = [_NrrdImage(self, k, axes, shape, q) for k, q in enumerate(positions)]
        super().__init__(path, images)

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _NrrdFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is an NRRD file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.NrrdModel(path)
    except ValueError as exc:
        text = str(exc)
        kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
        raise kind(f"{path!r}: {text.split(': ', 1)[-1]}") from None
    except OSError as exc:
        raise CorruptFileError(f"{path!r}: {exc}") from None
    return _NrrdFile(path, model)
