"""Leica LCS LEI (``.lei``: the index of a Leica TCS SP / SP2 experiment, its images TIFF
files beside it), the index read in Rust (crate micro-reader-formats, module ``lei``), the
TIFFs by the file-set layer.

- One image per series (index ``series``), axes ``t c z y x``, stacked from its TIFF files in
  the order the series' dimensions give.
- Metadata: pixel sizes (x, y: a dimension's length over its size; z: over its size less one,
  as LCS's own Voxel-Depth), channel colours from the look-up tables' names. Each series'
  name, dimensions and physical origins are in the image's ``_extra`` dict.
- Left out, with a warning naming them: series that are not x-y images (x-z and x-t line
  scans, whose TIFF rows are z or t) and series of dimensions this reader does not know. Their
  TIFFs, and the readable ``.txt`` dump LCS writes, are the set's side files.
"""
from __future__ import annotations

import os
import warnings

from .._base import File
from .._errors import CorruptFileError, UnsupportedFormatError
from .._fileset import Members, PlaneImage
from .._metadata import Channel, Metadata, quantity

NAME = "lei"
SUFFIXES = (".lei",)
#: the index of a set: a folder holding it opens it
SET_INDEX = True

#: look-up table names -> channel colours
COLOURS = {"red": "#FF0000", "green": "#00FF00", "blue": "#0000FF", "cyan": "#00FFFF", "magenta": "#FF00FF",
           "yellow": "#FFFF00"}

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: refused
    _core = None

_CORE = _core is not None and hasattr(_core, "lei_index")


def may_index(name: str) -> bool:
    """``group_files``' cheap test (reads nothing): a ``.lei`` file."""
    return name.lower().endswith(SUFFIXES)


def sniff(head: bytes, path: str) -> bool:
    """A ``.lei`` file starting ``IIII`` and the id 0x016033F0."""
    return _CORE and path.lower().endswith(SUFFIXES) and _core.lei_is(head[:8])


def _error(path, exc):
    text = str(exc)
    kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
    while text.startswith(("unsupported: ", "malformed: ", "truncated: ", "io: ")):   # Rust marks unsupported twice
        text = text.split(": ", 1)[1]
    return kind(text if text.startswith(repr(path)) else f"{path!r}: {text}")


class _LeiImage(PlaneImage):
    def __init__(self, *args, info: dict, **kwargs):
        super().__init__(*args, **kwargs)
        self._info = info
        self._extra = {"name": info["name"], "dims": info["dims"], "luts": info["luts"]}

    def _read_metadata(self):
        sx, sy, sz = self._info["pixel_sizes"]
        sizes = {a: quantity(v, "micrometer") for a, v in (("x", sx), ("y", sy)) if v is not None}
        if sz is not None and self.shape[2] > 1:
            sizes["z"] = quantity(sz, "micrometer")
        luts = self._info["luts"] if len(self._info["luts"]) == self.shape[1] else [None] * self.shape[1]
        return Metadata(pixel_sizes=sizes,
                        channels=tuple(Channel(color=COLOURS.get((n or "").lower())) for n in luts))


class _LeiFile(File):
    backend = NAME
    format = "leica-lei"

    def __init__(self, path: str, found: dict):
        self._members = Members()
        self._sides = {path[:-4] + ".txt"} if os.path.isfile(path[:-4] + ".txt") else set()
        images, left_out = [], []
        for s in found["series"]:
            if s["planes"] is None:
                left_out.append(f"{s['name']!r} ({s['why']})")
                self._sides.update(s["files"])
                continue
            planes = {tuple(k): f for k, f in zip(s["planes"], s["files"])}
            sizes = [max(k[a] for k in planes) + 1 for a in range(3)]
            first = s["files"][0]
            dtype, unit, shape = self._members.plane_info(first, (int(s["height"]), int(s["width"])))
            images.append(_LeiImage(self._members, len(images), planes, tuple(sizes) + tuple(shape), dtype, s["name"],
                                    unit, {"series": len(images)}, info=s))
        if left_out:
            warnings.warn(f"{path!r}: series not read yet, left out: {', '.join(left_out)}", UserWarning, stacklevel=4)
        if not images:
            raise UnsupportedFormatError(f"{path!r}: none of its series is read yet ({', '.join(left_out)})")
        super().__init__(path, images)

    def _side_files(self) -> set:
        return set(self._sides)

    def close(self) -> None:
        super().close()
        self._members.close()

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _LeiFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is a Leica LEI file, which micro-reader reads with "
                                     "micro-reader-core (pip install micro-reader-core)")
    try:
        found = _core.lei_index(path)
    except (ValueError, OSError) as exc:
        raise _error(path, exc) from None
    return _LeiFile(path, found)
