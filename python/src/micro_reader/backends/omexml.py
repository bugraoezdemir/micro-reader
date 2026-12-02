"""OME-XML files that hold their own pixels (``BinData``: ``.ome``, ``.ome.xml``), read in
Rust (crate micro-reader-formats, module ``omexml``).

- One image per OME ``Image`` (axes ``t c z y x``, index ``series``), its planes stored in
  ``DimensionOrder`` as base64 text, uncompressed or zlib / bzip2 compressed, little or big
  endian.
- Metadata: the OME-XML's, read as for OME-TIFF and companion files.
- OME-XML whose pixels are in TIFFs (``TiffData``) is a companion file: the ``companion``
  backend reads it. Refused here: images without pixels (``MetadataOnly``, empty
  ``BinData``), the ``bit`` type, several samples per pixel.
"""
from __future__ import annotations

import warnings

import numpy as np

from .._base import File, Image
from .._errors import CorruptFileError, UnsupportedFormatError

NAME = "omexml"
SUFFIXES = (".ome", ".ome.xml")

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: refused
    _core = None

_CORE = _core is not None and hasattr(_core, "OmeXmlModel")


def sniff(head: bytes, path: str) -> bool:
    """An OME-XML file (by name and root) that holds ``BinData``: pixels inside the XML."""
    return (_CORE and path.lower().endswith(SUFFIXES) and b"<OME" in head
            and not head.startswith((b"II", b"MM")) and _core.omexml_has_bindata(path))


def _error(path, exc):
    text = str(exc)
    kind = UnsupportedFormatError if text.startswith("unsupported") else CorruptFileError
    while text.startswith(("unsupported: ", "malformed: ", "truncated: ", "io: ")):   # Rust marks unsupported twice
        text = text.split(": ", 1)[1]
    return kind(text if text.startswith(repr(path)) else f"{path!r}: {text}")


class _OmeXmlImage(Image):
    def __init__(self, ofile: "_OmeXmlFile", k: int, info: dict):
        super().__init__(k, "tczyx", tuple(int(v) for v in info["shape"]), np.dtype(info["dtype"]),
                         index={"series": k})
        self._file, self._k, self._info = ofile, k, info
        self._closed = False
        self._extra = {"name": info["name"], "dimension_order": "xy" + info["order"], "blocks": info["blocks"]}

    def _read_block(self, block):
        if self._closed:
            raise ValueError("this OME-XML image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        ts, cs, zs, ys, xs = block
        planes = np.empty((ts.stop - ts.start, cs.stop - cs.start, zs.stop - zs.start) + self.shape[3:],
                          dtype=self.dtype)
        try:
            self._file._model.read(self._k, ts.start, ts.stop, cs.start, cs.stop, zs.start, zs.stop,
                                   planes.reshape(-1).view(np.uint8))
        except (ValueError, OSError) as exc:
            raise _error(self._file.path, exc) from None
        return planes[..., ys, xs], planes.nbytes

    def _read_metadata(self):
        from .companion import _rust_metadata
        return _rust_metadata(self._info["metadata"])

    def close(self) -> None:
        self._closed = True


class _OmeXmlFile(File):
    backend = NAME
    format = "ome-xml"

    def __init__(self, path: str, model):
        self._model = model
        images, fallback = model.info()
        if fallback is not None:
            wanted, where, used = fallback
            warnings.warn(f"{path!r}: not {wanted} as it declares ({where}): read as {used}", UserWarning,
                          stacklevel=4)
        super().__init__(path, [_OmeXmlImage(self, k, info) for k, info in enumerate(images)])

    def _mosaic_levels(self, series, images):
        return None


def open(path: str, tiles: str = "separate", resolutions: str = "base") -> _OmeXmlFile:  # noqa: A001 - backend protocol
    if not _CORE:
        raise UnsupportedFormatError(f"{path!r} is an OME-XML file holding its pixels, which micro-reader reads "
                                     "with micro-reader-core (pip install micro-reader-core)")
    try:
        model = _core.OmeXmlModel(path)
    except (ValueError, OSError) as exc:
        raise _error(path, exc) from None
    return _OmeXmlFile(path, model)
