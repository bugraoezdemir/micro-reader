"""TIFF read through the Rust model (Workplan MR25, stage 4): a stand-in for the
parts of tifffile's ``TiffFile`` that the ``tiff`` backend uses, built on
``micro_reader_core.TiffModel``.

The Rust model parses the file: the IFD chain, every page's attributes, the tag
values, the series of every kind tifffile reads (with their names and levels) and
the file metadata (ImageJ, STK, LSM, Micro-Manager, ScanImage, MetaSeries). This
module shapes them as tifffile's objects, so ``backends/tiff.py`` plans and decodes
the pixels as before. The default since the speed session (Workplan MR48, 2026-12-02);
``MICRO_READER_TIFF=python`` goes back to the Python route. Every series kind of tifffile is
ported (the rarer ones in Workplan MR56 stage 5); where tifffile raises on a file's
series, or its result is not ours yet (MD Gel's scaled values), tifffile reads them.

Nothing is computed before it is asked for, as in tifffile: the series when the
backend lists them (a file that only points to its set's metadata file never
computes its own), a page when it is read, the metadata of one kind when asked.
Segments micro-reader's decoders do not read are decoded with tifffile's decode
function of the same page (``_Page.decode``), the file opened with tifffile then.
"""
from __future__ import annotations

import os
import struct
import threading
import types

import numpy as np

try:
    import micro_reader_core as _core
except ImportError:                                    # not installed: tifffile
    _core = None

#: tag names micro-reader's TIFF code looks tags up by
TAG_NAMES = {"ImageDescription": 270, "Software": 305, "XResolution": 282, "YResolution": 283,
             "ResolutionUnit": 296, "XPosition": 286, "YPosition": 287, "DateTime": 306,
             "Make": 271, "Model": 272, "Artist": 315, "JPEGTables": 347, "XMP": 700}
CODE_NAMES = {v: k for k, v in TAG_NAMES.items()}
#: series kinds the stand-in serves
KINDS = ("uniform", "generic", "imagej", "shaped", "ome", "scanimage", "stk", "lsm", "ndpi", "svs",
         "qpi", "scn", "ndtiff", "mmstack", "bif", "philips", "fluoview", "sis", "mikroscan", "motic",
         "trestle", "huron", "avs", "eer", "indica", "nih", "mdgel", "geotiff", "flimage")
DTYPES = {"bool": "?", "uint8": "u1", "int8": "i1", "uint16": "u2", "int16": "i2", "float16": "f2",
          "uint32": "u4", "int32": "i4", "float32": "f4", "uint64": "u8", "int64": "i8", "float64": "f8",
          "complex64": "c8", "complex128": "c16"}


#: tifffile's file and pages are made under it (decoders built on first use, by pool threads)
_TIFFFILE_LOCK = threading.RLock()


def available() -> bool:
    return _core is not None and hasattr(_core, "TiffModel")


def _dtype(name):
    return None if name is None else np.dtype(DTYPES.get(name, name))


def _array(v):
    """A metadata value from the binding: ("__ndarray__", kind, shape, values) as numpy."""
    if isinstance(v, tuple) and v[:1] == ("__ndarray__",):
        _, kind, shape, values = v
        if kind == "M":
            return np.array(values, dtype="datetime64[ns]").reshape(shape)
        dt = {"f": np.float64, "u": np.uint64, "i": np.int64}[kind]
        return np.array(values, dtype=dt).reshape(shape)
    if isinstance(v, dict):
        return {k: _array(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_array(x) for x in v]
    if isinstance(v, tuple):
        return tuple(_array(x) for x in v)
    return v


class _FileHandle:
    """tifffile's FileHandle, as far as micro-reader uses it."""

    def __init__(self, path: str, size: int):
        self.path = os.path.abspath(path)
        self.name = os.path.basename(path)
        self.dirname = os.path.dirname(self.path)
        self.size = size
        self.is_file = True
        self.lock = threading.RLock()
        self._fh = None

    @property
    def closed(self) -> bool:
        return self._fh is None

    def open(self):
        if self._fh is None:
            self._fh = open(self.path, "rb")             # noqa: SIM115 - kept open, closed by close()

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def seek(self, offset, whence=0):
        self.open()
        return self._fh.seek(offset, whence)

    def tell(self):
        self.open()
        return self._fh.tell()

    def read(self, n=-1):
        self.open()
        return self._fh.read(n)


class _Tag:
    __slots__ = ("code", "dtype", "count", "valueoffset", "value", "name")

    def __init__(self, code, dtype, count, valueoffset, value):
        self.code, self.dtype, self.count, self.valueoffset, self.value = code, dtype, count, valueoffset, value
        self.name = CODE_NAMES.get(code, str(code))


class _Tags:
    """tifffile's TiffTags: the first tag of each code by code or name."""

    def __init__(self, tags):
        self._list = tags

    def get(self, key, default=None, index=None):
        if isinstance(key, str):
            key = TAG_NAMES.get(key, key)
        found = [t for t in self._list if t.code == key]
        if not found:
            return default
        return found[index or 0] if (index or 0) < len(found) else default

    def valueof(self, key, default=None, index=None):
        tag = self.get(key, None, index)
        return default if tag is None or tag.value is None else tag.value

    def __contains__(self, key):
        return self.get(key) is not None

    def __iter__(self):
        return iter(self._list)

    def __len__(self):
        return len(self._list)

    def values(self):
        return list(self._list)


class _Page:
    """A page (IFD) with tifffile's TiffPage attributes."""

    is_frame = False

    def __init__(self, parent: RustTiffFile, index, attrs: dict):
        self.parent, self.index = parent, index
        a = attrs
        self.offset = a["offset"]
        self.shape = tuple(a["shape"])
        self.shaped = tuple(a["shaped"])
        self.axes = a["axes"]
        self.dtype = _dtype(a["dtype"])
        self._dtype = self.dtype
        #: the attributes looked up when asked for (``__getattr__``): a series of thousands
        #: of small pages made each page's 23 copies on its first read (2026-11-30)
        self._attrs = a
        bits = a["bitspersample"]
        self.bitspersample = int(bits[0]) if all(b == bits[0] for b in bits) else tuple(bits)
        self.extrasamples = tuple(a["extrasamples"])
        self.dataoffsets = tuple(a["dataoffsets"])
        self.databytecounts = tuple(a["databytecounts"])
        #: where the last segment with bytes ends (0: none)
        self.data_end = a["data_end"]
        self.subifds = None if a["subifds"] is None else tuple(a["subifds"])
        self._key = tuple(a["key"])
        self._tags = None

    #: the page attributes read from the binding's dict on first use
    _LAZY = frozenset(("subfiletype", "rowsperstrip", "tilewidth", "tilelength", "tiledepth", "compression",
                       "photometric", "planarconfig", "predictor", "sampleformat", "samplesperpixel", "fillorder",
                       "imagedepth", "imagewidth", "imagelength",
                       "is_subsampled", "is_contiguous", "is_final", "nbytes", "jpegheader"))

    #: made by the binding when asked for (``page_texts``)
    _TEXTS = ("description", "description1", "software")

    def __getattr__(self, name):
        if name in _Page._TEXTS:
            texts = self.parent._model.page_texts(self.offset)
            for k, v in zip(_Page._TEXTS, texts):
                setattr(self, k, v)
            return getattr(self, name)
        if name in _Page._LAZY:
            value = self.__dict__["_attrs"][name]
            setattr(self, name, value)
            return value
        raise AttributeError(name)

    keyframe = property(lambda self: self)
    is_tiled = property(lambda self: self.tilewidth > 0)
    is_reduced = property(lambda self: bool(self.subfiletype & 1))
    is_subifd = property(lambda self: isinstance(self.index, tuple))
    size = property(lambda self: int(np.prod(self.shape, dtype=np.int64)))
    hash = property(lambda self: hash(self._key))

    @property
    def tags(self) -> _Tags:
        if self._tags is None:
            # values of tags with readers of their own (IJMetadata, MicroManagerMetadata) as numpy
            self._tags = _Tags([_Tag(c, d, n, o, _array(v) if own else v)
                                for c, d, n, o, v, own in self.parent._model.tags(self.offset)])
        return self._tags

    @property
    def jpegtables(self):
        given = self._attrs.get("jpegtables", "tags")
        if given != "tags":                         # the binding read it (an UNDEFINED tag, or none)
            return given
        v = self.tags.valueof(347)
        return None if v is None else bytes(v)

    @property
    def is_jfif(self) -> bool:
        if (self.compression not in (6, 7, 34892, 33007) or not self.dataoffsets or self.dataoffsets[0] == 0
                or not self.databytecounts or self.databytecounts[0] < 11):
            return False
        fh = self.parent.filehandle
        try:
            with fh.lock:
                fh.seek(self.dataoffsets[0] + 6)
                return fh.read(4) == b"JFIF"
        except OSError:
            return False

    @property
    def is_eer(self) -> bool:
        if not self.parent.is_bigtiff:
            return False
        tag = self.tags.get(65001)
        return tag is not None and tag.dtype == 7 and bytes(tag.value or b"")[:10] == b"<metadata>"

    @property
    def nodata(self):
        """tifffile's GDAL_NODATA value (0 without the tag)."""
        value = self.tags.valueof(42113)
        if value is None or self.dtype is None:
            return 0
        try:
            pytype = type(self.dtype.type(0).item())
            value = pytype(str(value).replace(",", "."))
        except (ValueError, TypeError, AttributeError):
            return 0
        return value if np.can_cast(np.min_scalar_type(value), self.dtype) else 0

    @property
    def decode(self):
        """tifffile's decode function of this page: for the segments micro-reader's
        decoders do not read (``tiff.own_codec`` is None), as tifffile decodes them.
        tifffile is imported when a segment is decoded, not before: without it the read
        is refused (``tiff._TiffImage._decode_error``), the file still opens."""
        found = []

        def decode(*args, **kwargs):
            if not found:
                with _TIFFFILE_LOCK:                # pool threads: one tifffile file, one page
                    if not found:
                        import tifffile
                        tf = self.parent._tifffile()
                        fh = tf.filehandle
                        with fh.lock:
                            fh.seek(self.offset)
                            found.append(tifffile.TiffPage(tf, index=self.index).decode)
            return found[0](*args, **kwargs)
        return decode

    def aspage(self):
        return self

    def __repr__(self):
        return f"<micro-reader TiffPage {self.index} @{self.offset}>"


class _Frame:
    """tifffile's TiffFrame: a page known by its data only (an NDTiff frame the index
    places, a Micro-Manager stack's frame); the rest is its key page's."""

    is_frame = True

    def __init__(self, parent, index, offset, dataoffsets, databytecounts, keyframe):
        self.parent, self.index, self.offset = parent, index, offset
        self.dataoffsets, self.databytecounts = tuple(dataoffsets), tuple(databytecounts)
        self.keyframe = keyframe
        self.jpegtables = None

    @property
    def data_end(self):
        return max((o + c for o, c in zip(self.dataoffsets, self.databytecounts) if c), default=0)

    def __getattr__(self, name):
        return getattr(self.keyframe, name)

    def __repr__(self):
        return f"<micro-reader TiffFrame {self.index} @{self.offset}>"


class _Pages:
    """The IFD chain as tifffile's TiffPages (every item a page)."""

    def __init__(self, parent: RustTiffFile, offsets: list):
        self._parent, self._offsets = parent, offsets
        self._index = {o: k for k, o in enumerate(offsets)}
        self._pages = {}
        self._fixes = {}                                 # offset -> sizes the series correct
        self.cache = True
        self.useframes = False

    def __len__(self):
        return len(self._offsets)

    def _get(self, k: int) -> _Page:
        if k < 0:
            k += len(self._offsets)
        if not 0 <= k < len(self._offsets):
            raise IndexError(f"page {k} out of range")
        page = self._pages.get(k)
        if page is None:
            page = self._pages[k] = _Page(self._parent, k, self._parent._model.page(k))
            if page.offset in self._fixes:
                self._fix(page)
        return page

    def fix(self, fixes):
        """Correct the pages' sizes as the series say (tifffile corrects its cached
        pages: Philips levels padded to whole tiles), made or still to be made."""
        for offset, width, length, shape, shaped in fixes:
            self._fixes[offset] = (width, length, tuple(shape), tuple(shaped))
        for page in self._pages.values():
            if page.offset in self._fixes:
                self._fix(page)

    def _fix(self, page):
        width, length, shape, shaped = self._fixes[page.offset]
        page.imagewidth, page.imagelength, page.shape, page.shaped = width, length, shape, shaped
        page.nbytes = int(np.prod(shape, dtype=np.int64)) * page.dtype.itemsize

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self._get(k) for k in range(*key.indices(len(self)))]
        return self._get(int(key))

    def _getitem(self, k):
        return self._get(k)

    def _getlist(self, key=None, validate=False):
        return self[key] if key is not None else [self._get(k) for k in range(len(self))]

    def __iter__(self):
        return (self._get(k) for k in range(len(self)))

    @property
    def first(self) -> _Page:
        return self._get(0)

    keyframe = first

    def set_keyframe(self, k):
        pass

    def by_offset(self, offset: int, parent_index: int = 0):
        k = self._index.get(offset)
        if k is not None:
            return self._get(k)
        key = ("sub", offset)
        page = self._pages.get(key)
        if page is None:
            page = self._pages[key] = _Page(self._parent, (parent_index, offset),
                                            self._parent._model.page_at(offset, parent_index))
        return page


class _LazyPages:
    """A series' pages made when first used (as tifffile makes its frames);
    *present*: which are not None, known without making them."""

    def __init__(self, n: int, make, present=None):
        self._n, self._make, self._done = n, make, {}
        self.present = present

    def __len__(self):
        return self._n

    def __getitem__(self, k):
        if isinstance(k, slice):
            return [self[i] for i in range(*k.indices(self._n))]
        if k < 0:
            k += self._n
        if not 0 <= k < self._n:
            raise IndexError(k)
        if k not in self._done:
            self._done[k] = self._make(k)
        return self._done[k]

    def __iter__(self):
        return (self[k] for k in range(self._n))

    def __reversed__(self):
        return (self[k] for k in range(self._n - 1, -1, -1))


class _Series:
    """tifffile's TiffPageSeries, as micro-reader uses it."""

    def __init__(self, pages, shape, dtype, axes, *, parent=None, name="", kind="", truncated=False,
                 multifile=False, key=None, **_):
        self._pages = pages if isinstance(pages, _LazyPages) else list(pages)
        self.levels = [self]
        self.shape = self._shape = tuple(int(x) for x in shape)
        self.dtype = np.dtype(dtype)
        self.axes = self._axes = axes
        self.name, self.kind = name or "", kind or ""
        self.is_multifile, self.is_truncated = bool(multifile), bool(truncated)
        own = parent
        if key is not None:                     # the keyframe's place, found without the pages
            self.keyframe = self._pages[key].keyframe
        else:
            self.keyframe = next((p.keyframe for p in self._pages if p is not None
                                  and (own is None or p.parent is own)), None) or \
                next((p.keyframe for p in self._pages if p is not None), None)
        if self.keyframe is None:
            raise ValueError("no valid keyframe found in pages")
        self.parent = parent if parent is not None else self.keyframe.parent
        n = len(self._pages)
        if not truncated and n == 1:
            s = int(np.prod(self.keyframe.shape, dtype=np.int64))
            self._len = int(np.prod(self.shape, dtype=np.int64)) // s if s > 0 else n
        else:
            self._len = n

    pages = property(lambda self: self)
    ndim = property(lambda self: len(self.shape))
    size = property(lambda self: int(np.prod(self.shape, dtype=np.int64)))
    is_pyramidal = property(lambda self: len(self.levels) > 1)

    def __len__(self):
        return self._len

    def _getitem(self, key: int):
        key = int(key)
        if key < 0:
            key %= self._len
        if len(self._pages) == 1 and 0 < key < self._len:
            page = self._pages[0]
            return self.parent.pages._getitem(page.index + key)
        return self._pages[key]

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self._getitem(k) for k in range(*key.indices(self._len))]
        return self._getitem(key)

    def __iter__(self):
        known = self._known()
        if known is not None:                    # missing pages are not made to be None
            return (self._getitem(k) if known[k] else None for k in range(self._len))
        return (self._getitem(k) for k in range(self._len))

    def __reversed__(self):
        known = self._known()
        if known is not None:
            return (self._getitem(k) if known[k] else None for k in range(self._len - 1, -1, -1))
        return (self._getitem(k) for k in range(self._len - 1, -1, -1))

    def _known(self):
        """Which pages are there, when the Rust series says so for all of them."""
        known = getattr(self._pages, "present", None)
        return known if known is not None and len(known) == self._len else None

    def present(self) -> np.ndarray:
        """Which pages of the series are there (not None), as a bool array: from
        the Rust series, without making the pages."""
        known = getattr(self._pages, "present", None)
        if known is not None and len(known) == self._len:
            return np.asarray(known, bool)
        return np.array([p is not None for p in self], bool)

    @property
    def dataoffset(self):
        """tifffile's ``dataoffset``: where the pixels start when they are contiguous."""
        if not self._pages:
            return None
        pos = 0
        for page in self._pages:
            if page is None or len(page.dataoffsets) == 0 or not page.is_final:
                return None
            if not pos:
                pos = page.dataoffsets[0] + page.nbytes
                continue
            if pos != page.dataoffsets[0]:
                return None
            pos += page.nbytes
        page = self._pages[0]
        offset = page.dataoffsets[0]
        descs = (page.description, page.description1)
        imagej = any(d[:7] in ("ImageJ=", "SCIFIO=") for d in descs)
        shaped = any(d and '"mibi.' not in d and ((d[:1] == "{" and '"shape":' in d) or d[:6] == "shape=")
                     for d in descs)
        if len(self._pages) == 1 and (imagej or shaped or 33628 in page.tags):
            return offset                               # truncated files
        if pos == offset + self.size * self.dtype.itemsize:
            return offset
        return None

    def __repr__(self):
        return f"<micro-reader TiffPageSeries {self.kind} {self.shape} {self.axes}>"


class RustTiffFile:
    """tifffile's TiffFile, as the ``tiff`` backend uses it, on the Rust model."""

    def __init__(self, path: str, plain: bool = False):
        self.filename = os.path.basename(path)
        #: tifffile's TiffFile(path, **tiff.PLAIN_PAGES): OME, ImageJ and shaped not read
        self._plain = plain
        self._model = _core.TiffModel(path, plain)
        h = self._model.header
        self.filename = os.path.basename(path)
        self.filehandle = self._fh = _FileHandle(path, h["size"])
        self.byteorder = "<" if h["little"] else ">"
        self.is_bigtiff = bool(h["big"])
        bo = self.byteorder
        if h["big"]:
            fmt = dict(version=43, offsetsize=8, offsetformat=bo + "Q", tagnosize=8, tagnoformat=bo + "Q",
                       tagsize=20)
        elif h["ndpi"]:
            fmt = dict(version=42, offsetsize=8, offsetformat=bo + "Q", tagnosize=2, tagnoformat=bo + "H",
                       tagsize=12)
        else:
            fmt = dict(version=42, offsetsize=4, offsetformat=bo + "I", tagnosize=2, tagnoformat=bo + "H",
                       tagsize=12)
        self.tiff = types.SimpleNamespace(byteorder=bo, **fmt)
        self.pages = _Pages(self, list(self._model.offsets))
        self._kinds = set(self._model.kinds()) if len(self.pages) else set()
        self._series = None
        self._metadata = None
        self._others = {}
        self._found = None
        self._tf = None                                 # tifffile's TiffFile, when needed
        self.supported = True
        self._closed = False

    # -- flags and metadata ------------------------------------------------------

    def __getattr__(self, name):
        if name.startswith("is_"):
            kind = name[3:]
            if kind == "micromanager":
                return len(self.pages) > 0 and 51123 in self.pages.first.tags
            if kind == "sem":                           # Zeiss SEM (tifffile's is_sem)
                return len(self.pages) > 0 and 34118 in self.pages.first.tags
            if kind == "metaseries":
                return self.metaseries_metadata is not None
            return kind in self._kinds
        if name.endswith("_metadata"):
            kind = name[:-len("_metadata")]
            if kind in ("ome", "philips", "scn", "qpi", "svs"):
                return self.pages.first.description if getattr(self, "is_" + kind) else None
            if kind in ("stk", "lsm", "micromanager", "scanimage", "metaseries", "imagej"):
                if kind == "imagej" and self._plain:
                    return None                 # tifffile's is_imagej=False
                return self._meta(kind)[kind]
        raise AttributeError(name)

    def _meta(self, kind=None) -> dict:
        """The file metadata of *kind* (every kind when None), computed once."""
        if self._metadata is None:
            self._metadata = {}
        if kind is None:
            missing = None if len(self._metadata) < 6 else ()
        else:
            missing = () if kind in self._metadata else kind
        if missing != ():
            for k, v in self._model.metadata(missing).items():
                self._metadata[k] = _array(v)
        return self._metadata

    def ome_summary(self):
        """What the OME metadata reads of this file's OME-XML, parsed in Rust
        (``_tiff_metadata._ome_images``); None: the Python reader reads it."""
        xml = self.ome_metadata
        if not xml or not hasattr(_core, "ome_summary"):
            return None
        return _core.ome_summary(xml)

    def _tifffile(self):
        """tifffile's TiffFile of this file (opened once, for tifffile's decoders and
        the series the Rust model leaves to tifffile)."""
        with _TIFFFILE_LOCK:
            if self._tf is None:
                import tifffile
                from .tiff import PLAIN_PAGES
                self._tf = tifffile.TiffFile(self._fh.path, **(PLAIN_PAGES if self._plain else {}))
        return self._tf

    # -- series ------------------------------------------------------------------

    @property
    def series(self) -> list:
        if self._series is None:
            kind, found = self._series_dicts()
            if found is None:
                # where tifffile raises (an NDTiff index or OME-XML it refuses, vendor
                # metadata it cannot read): tifffile's series, so its error is the same;
                # without tifffile (test-only, Workplan MR56 stage 6) the refusal is ours
                try:
                    tf = self._tifffile()
                except ImportError:
                    from .._errors import CorruptFileError
                    raise CorruptFileError(
                        f"{self.filename!r}: its {kind} metadata cannot be read, so its images "
                        "cannot be laid out (tifffile, which would say why, is not installed)") from None
                self._series = tf.series
            else:
                if kind in ("bif", "philips"):
                    self._kinds.discard("uniform")      # tifffile: is_uniform = False
                    # the sizes tifffile corrects, before the series count pages by them
                    self.pages.fix(self._model.page_fixes())
                self._series = [self._make(d) for d in found]
        return self._series

    def _series_dicts(self):
        if self._found is None:
            self._found = self._model.series()
        return self._found

    def _other(self, name: str) -> RustTiffFile:
        """The file *name* next to this one (a series' pages in other files)."""
        if name == self.filename:
            return self
        tif = self._others.get(name)
        if tif is None:
            tif = self._others[name] = RustTiffFile(os.path.join(self._fh.dirname, name))
        return tif

    def _pages_of(self, d: dict, subifd_parent: int) -> _LazyPages:
        kind, frames = d["kind"], d["frames"]
        offsets = d["pages"][:1] if d["first_only"] else d["pages"]

        def ndtiff(k):
            off, fr = offsets[k], frames[k]
            if fr is None:
                return None
            tif = self._other(fr[0])
            key = tif.pages.first
            return tif.pages.by_offset(off) if off else _Frame(tif, k, 0, (fr[1],), key.databytecounts, key)

        def mmstack(k):
            off = offsets[k]
            tif = self._other(frames[k][0]) if frames and frames[k] is not None else self
            key = tif.pages.first
            if off is None:
                return None
            if off == key.offset:
                return key
            if off > 0:
                return _Frame(tif, k, off, (off + 162,), key.databytecounts, key)
            return _Frame(tif, k, 0, (0,), (0,), key)

        def other(k):                                   # OME: pages of the files the UUIDs name
            off, fr = offsets[k], frames[k]
            return None if off is None or fr is None else self._other(fr[0]).pages.by_offset(off, subifd_parent)

        def own(k):
            off = offsets[k]
            return None if off is None else self.pages.by_offset(off, subifd_parent)

        make = ndtiff if kind == "ndtiff" else mmstack if kind == "mmstack" else other if frames else own
        if kind == "ndtiff":
            present = [fr is not None for fr in frames[:len(offsets)]]
        elif kind != "mmstack" and frames:
            present = [o is not None and fr is not None for o, fr in zip(offsets, frames)]
        else:
            present = [o is not None for o in offsets]
        return _LazyPages(len(offsets), make, present)

    def _key_index(self, d: dict, present: list):
        """Where the keyframe of series *d* is: its first page in this file, else its
        first page (None: no page) -- found from the file names, opening no file."""
        frames, kind = d["frames"], d["kind"]
        first = None
        for k, here in enumerate(present):
            if not here:
                continue
            if not frames or frames[k] is None:
                name = self.filename            # Micro-Manager: a page of this file
            else:
                name = frames[k][0]
            if name == self.filename:
                return k
            if first is None:
                first = k
        return first

    def _make(self, d: dict, subifd_parent: int = 0) -> _Series:
        pages = self._pages_of(d, subifd_parent)
        names = {fr[0] for fr in d["frames"] if fr is not None}
        multifile = len(names) > 1 or (len(names) == 1 and self.filename not in names)
        key = self._key_index(d, pages.present)
        s = _Series(pages, d["shape"], _dtype(d["dtype"]), d["axes"], parent=self, name=d["name"], kind=d["kind"],
                    truncated=d["truncated"], multifile=multifile, key=key)
        for level in d["levels"]:
            s.levels.append(self._make(level, subifd_parent))
        return s

    def check(self) -> bool:
        """Whether the Rust model computes this file's series (a ported kind)."""
        kind, found = self._series_dicts()
        return found is not None and kind in KINDS

    def close(self):
        self._closed = True
        self._fh.close()
        if self._tf is not None:
            self._tf.close()
            self._tf = None
        for tif in self._others.values():
            tif.close()
        self._others = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):
        return f"<micro-reader TiffFile {self.filename!r} (Rust model)>"


def open_file(path: str, plain: bool = False, why: list = None):
    """The Rust stand-in for *path*, or None when tifffile must read it. *plain*:
    as ``tifffile.TiffFile(path, **tiff.PLAIN_PAGES)``. *why*: a list that gets the
    reason (the Rust parser's error, or the text of what it found damaged), for a
    refusal without tifffile (``tiff._tifffile_or_refuse``)."""
    note = why.append if why is not None else (lambda _x: None)
    if not available():
        note(None)
        return None
    try:
        tif = RustTiffFile(path, plain)
    except (OSError, ValueError) as exc:
        note(exc)
        return None
    # a damaged file (tifffile logs what it leaves out: the truncation guard reads it)
    # opens with tifffile; nothing else is computed here
    if tif._model.header["warnings"] or not len(tif.pages):
        note(str(tif._model.header["warnings"][0]) if tif._model.header["warnings"] else "no pages")
        tif.close()
        return None
    return tif


__all__ = ["RustTiffFile", "open_file", "available", "struct"]
