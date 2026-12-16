"""TIFF images on the Rust model (Workplan MR25, MR56): micro-reader-core builds the
images of a TIFF file and plans every read (crate micro-reader-formats, module
``tiff::model``); this module only wraps them in micro-reader's File and Image and
hands the plans to the read engine.

What the model decides, in Rust: which series are images (an ImageJ acquisition
stopped early, LSM previews, the whole-slide variants' rules and BIF tile layouts),
the images' axes, indices, names and pyramids (``rename`` included), the checks and
warnings of opening, and per read the engine's rows. Used on the ``MICRO_READER_TIFF=
rust`` route after the steps that still read the file set's metadata in Python
(OME companions, file-set members, plates; Workplan MR56). The metadata is read in
Rust too (``tiff::metadata``): this module only builds micro-reader's ``Metadata``
from its values.

``open`` returns None for a file the older route must read: segments the engine does
not decode yet (tifffile's own codecs, which no sample uses), a segment larger than the
whole memory budget, or no engine.
"""
from __future__ import annotations

import warnings

import numpy as np

from .. import _codecs, _engine, _memory, _pool
from .._base import File, Image
from .._errors import CorruptFileError, MissingImagesWarning, StoredValuesWarning
from .._io import ThreadHandles
from .._metadata import Channel, Metadata, Quantity
from .._spatial import CoordinateSystem, system_id
from . import _rust_error

#: the shared coordinate systems: OME stage positions, the slide formats' slide (plan 4.6, 4.11)
STAGE = system_id("stage")
SLIDE = system_id("slide")

#: the slide variants whose positions are on the slide (tiff.SLIDE_VARIANTS)
SLIDE_VARIANTS = ("svs", "scn", "qpi")
#: the Rust model's warning kinds
WARNINGS = {"missing": MissingImagesWarning, "stored": StoredValuesWarning}


def open(tif, path: str, tiles: str, resolutions: str, rename, pages: bool = False) -> "ModelFile | None":  # noqa: A001
    """The images of *tif* (``_tiff_rust.RustTiffFile``) on the Rust model, or None when
    the older route reads the file."""
    model = getattr(tif, "_model", None)
    if model is None or not hasattr(model, "images") or _engine.engine() is None:
        return None
    try:
        info = model.images(list((rename or {}).items()), tiles == "mosaic", resolutions == "all",
                            bool(_codecs.has_libjpeg_turbo()), path, pages)
    except ValueError as exc:
        raise _rust_error.error(exc) from None
    except OSError as exc:
        raise CorruptFileError(str(exc)) from None
    if info["served"] is not None:
        return None
    for e in info["images"]:
        # the engine decodes a segment whole, holding its share of the memory budget; one
        # larger than the whole budget is decoded in parts on the older route
        if not e["exact"] and not _memory.fits(e["segment_bytes"]):
            return None
    for kind, text in info["warnings"]:
        warnings.warn(WARNINGS.get(kind, UserWarning)(text), stacklevel=4)
    return ModelFile(tif, path, info, (tiles, resolutions, rename))


def pages_file(tif, path: str) -> "ModelFile | None":
    """``tiff.pages_file`` on the model: *tif* (a ``RustTiffFile`` opened plain) as plain
    pages -- one image per run of same-shaped pages, axes ``zyx`` -- with ``File.pages``,
    IFD -> (image, page in it). None when the older route reads the file."""
    found = open(tif, path, "separate", "base", {"sequence": "z"}, pages=True)
    if found is None:
        return None
    pages = {}
    for image, ifds in zip(found._every, found._page_ifds):
        for k, ifd in enumerate(ifds):
            if ifd is not None:
                pages[ifd] = (image, k)
    found.pages = pages
    return found


_SPECS: dict = {}


def codec_spec(info: dict):
    """The engine's codec (``_engine.codec``) of a codec the Rust model gives (a dict);
    uncompressed rows skip up to ``tiff.SEPARATE_READ_BYTES`` rather than read again (a
    setting of the backend)."""
    from . import tiff
    c = dict(info)
    kind, item, samples = c.pop("kind"), c.pop("itemsize"), c.pop("samples")
    if kind == "raw":
        c["gap"] = tiff.SEPARATE_READ_BYTES
    else:
        c.pop("gap")
    if kind != "jpeg":
        c.pop("colour")
        c.pop("jpeg_header")
    if not c.get("bits"):
        c.pop("bits", None)
    if not c.get("reverse_bits"):
        c.pop("reverse_bits", None)
    if kind != "eer":
        c.pop("eer", None)
    else:
        c["eer"] = tuple(c["eer"])
    if c.get("scaled") is None:
        c.pop("scaled", None)
    else:
        c["scaled"] = tuple(c["scaled"])
    key = (kind, item, samples, tuple(sorted(c.items())))
    spec = _SPECS.get(key)
    if spec is None:
        spec = _SPECS[key] = _engine.codec(kind, item, samples, **c)
    return spec


#: no rows left for the pool (``_engine_split``)
_NO_ROWS = np.empty((0, 0), np.int64)


def _engine_read(eng, rows, codecs, tables, out, threads) -> int:
    """The engine's read of a plan (a function of its own: the tests count its pieces)."""
    return eng.read(rows, codecs, tables, out, threads)


def _add_rows(batch, image, rows, tables) -> None:
    """*image*'s rows into a batch of the engine's (``_engine.Batch``): its file
    numbers, codec and tables as the batch numbers them."""
    files = image._file._engine_files(batch.engine)
    codec = batch._codec(image._codec_spec())
    at = [batch._table(t) for t in tables]
    if not image._info["exact"]:
        batch.max_segment = max(batch.max_segment, image._info["segment_bytes"])
    for row in rows.tolist():
        row[0] = int(files[row[0]])
        row[3] = codec
        if row[4] >= 0:
            row[4] = at[row[4]]
        batch.rows.append(tuple(row))
        batch.owners.append(batch.owner)


class ModelImage(Image):
    """One image of the model: a view / tile / position of one level of a series."""

    def __init__(self, mfile: "ModelFile", k: int, e: dict):
        super().__init__(k, e["axes"], e["shape"], np.dtype(e["dtype"]), name=e["name"],
                         read_unit=e["read_unit"], index=dict(e["index"]))
        self._file, self._k, self._info = mfile, k, e
        self._closed = False
        self._nodata = e["nodata"]
        if e["own_name"]:
            #: the format's own name (``_naming``): an OME Image@Name, a slide image's role
            self._own_name = e["own_name"]
        if e["main_scan"]:
            self._main_scan = True
        if e["label"]:
            self._label = e["label"]
        #: micro-reader's decoder of the segments (None: uncompressed), as the older route names it
        self._codec = None if e["exact"] else e["codec"]["kind"]
        self._specs: dict = {}
        #: the page's axes are the image's last ones; the others lead (LIF's TIFF frames)
        self._lead_shape = self.shape[:len(self.shape) - e["page_axes"]]
        #: series axis -> the index this image is fixed at (views, tiles, positions)
        self._fixed = dict(e["fixed"])

    @property
    def _tif(self):
        """The file's parse (``_tiff_rust.RustTiffFile``): the tags its file-set users
        read (MetaMorph, Micro-Manager members), until they read them in Rust."""
        return self._file._tif

    def _plan_series(self, block, out):
        """The plan of *block* over the series' axes (a file set's member: plain pages,
        no fixed axis) into *out*, for ``_engine.run_plans``."""
        if self._fixed:
            raise ValueError("_plan_series of an image with fixed axes")
        return self._plan(block, out)

    @property
    def _handles(self):
        """The handles of the file the image reads (the file's: closed with it)."""
        return self._file._handles[0]

    @property
    def exact_reads(self) -> bool:
        """Uncompressed pages (no ``read_unit``) are read exactly."""
        return bool(self._info["exact"])

    def _codec_spec(self):
        """The engine's codec of the segments (``codec_spec``)."""
        return codec_spec(self._info["codec"])

    def _plan(self, block, out):
        """The plan of *block* into *out*: (rows with the model's file numbers, the byte
        tables they name, *out*), *out* filled with the no-data value first when a page
        or segment is missing."""
        from . import tiff
        if self._closed:
            raise ValueError("this TIFF image has been closed: its file was closed "
                             "(File.close() or the end of a with block)")
        try:
            data, n, fill, tables = self._file._model.plan(
                self._k, [(s.start, s.stop) for s in block], list(out.strides), tiff.RAW_TASK_BYTES)
        except ValueError as exc:
            raise _rust_error.error(exc) from None
        if fill:
            out[...] = self._nodata
        rows = np.frombuffer(data, dtype=np.int64).reshape(n, _engine.NCOL).copy()
        if n:
            rows[:, 13] += out.__array_interface__["data"][0]
        return rows, tables, out

    def _read_block(self, block):
        if _engine.engine() is None:                      # switched off after the file opened
            return self._older()._read_block(block)
        out = np.empty(tuple(s.stop - s.start for s in block), dtype=self.dtype)
        return out, _engine.run_plans([(self, self._plan(block, out))], out)

    # -- the engine's batches (read_many: the rows of many images in one call) ---------

    def _plan_into(self, block, out, stack):
        if _engine.engine() is None:
            return self._older()._plan_into(block, out, stack)
        return [(self, self._plan(block, out))]

    def _engine_split(self, batch, rows, tables, out) -> tuple:
        if len(rows):
            _add_rows(batch, self, rows, tables)
        return _NO_ROWS, [], out

    def _tasks(self, rows, tables, out):
        """The plan as one task (run_plans gives a read of one uncompressed piece here)."""
        if not len(rows):
            return iter(())
        return iter([lambda: self._run(rows, tables, out)])

    def _run(self, rows, tables, out) -> int:
        eng = _engine.engine()
        rows = rows.copy()
        rows[:, 0] = self._file._engine_files(eng)[rows[:, 0]]
        segment = 0 if self._info["exact"] else self._info["segment_bytes"]
        hold = min(_memory.memory_limit(), min(_pool.decode_threads(), len(rows)) * (segment + (4 << 20)))
        try:
            with _memory.reserve(hold, "TIFF segments decoded by the read engine"):
                return _engine_read(eng, rows, [self._codec_spec()], list(tables), out, _pool.decode_threads())
        except (ValueError, OSError) as exc:              # the engine names the file and offset
            raise CorruptFileError(str(exc)) from exc

    def _older(self):
        """This image on the older route (the engine was switched off after opening)."""
        return self._file._older_image(self)

    def _read_metadata(self):
        return self._model_metadata()

    def _model_metadata(self, resolution_tags: bool = True):
        """The metadata the model reads (Rust, ``tiff::metadata``), as micro-reader's;
        *resolution_tags* False: the file's own metadata only (a companion's members)."""
        try:
            found = self._file._model.image_metadata(self._k, resolution_tags)
        except ValueError as exc:
            raise _rust_error.error(exc) from None
        if found is None:
            return None
        for text in found["warnings"]:
            warnings.warn(UserWarning(text), stacklevel=3)

        def q(pair):
            return None if pair is None else Quantity(pair[0], pair[1])
        system = found["system"]
        return Metadata(
            pixel_sizes={a: Quantity(v, u) for a, v, u in found["pixel_sizes"]},
            position={a: Quantity(v, u) for a, v, u in found["position"]},
            coordinate_system=system_id(system) if system else None,
            channels=tuple(Channel(name=name, color=color, emission_wavelength=q(em), excitation_wavelength=q(ex))
                           for name, color, em, ex in found["channels"]),
            index_values={n: Quantity(v, u) for n, v, u in found["index_values"]},
            stage_position={a: Quantity(v, u) for a, v, u in found["stage_position"]})

    def _read_plane_positions(self):
        """Each timepoint's position, from its first OME plane (the model's)."""
        from .._metadata import per_timepoint
        try:
            found = self._file._model.image_metadata(self._k, True)
        except ValueError as exc:
            raise _rust_error.error(exc) from None
        if not found or not found.get("timepoints"):
            return None
        return per_timepoint(self.metadata, [{a: Quantity(v, u) for a, v, u in p} for p in found["timepoints"]])

    def _member_paths(self) -> set:
        files = self._file._files
        return {files[k] for k in self._info["member_files"]}

    def close(self) -> None:
        self._closed = True


class ModelFile(File):
    backend = "tiff"

    def __init__(self, tif, path: str, info: dict, options: tuple):
        self.format = info["format"]
        self._variant = info["variant"]
        self._path = tif.filehandle.path
        self._tif = tif
        self._model = tif._model
        self._files = list(info["files"])
        self._handles = [ThreadHandles(p) for p in self._files]
        self._numbers = None
        self._path_given, self._options, self._older_file = path, options, None
        every = [ModelImage(self, k, e) for k, e in enumerate(info["images"])]
        for image in every:
            pyramid = image._info["pyramid"]
            if pyramid:
                image._resolutions = [every[j] for j in pyramid]
        listed = [image for image in every if image._info["listed"]]
        self._every = every
        self._page_ifds = info.get("page_ifds") or [[] for _ in every]
        self._listed_at = {image._k: n for n, image in enumerate(listed)}
        for n, image in enumerate(listed):
            image._position = n
        super().__init__(path, listed)

    def _engine_files(self, eng) -> np.ndarray:
        numbers = self._numbers
        if numbers is None or numbers[0] is not eng:
            numbers = self._numbers = (eng, np.array([h.engine_file(eng) for h in self._handles], np.int64))
        return numbers[1]

    def _older_image(self, image):
        """*image* on the older route: the file opened again there, once."""
        if self._older_file is None:
            from . import tiff
            self._older_file = tiff.open_older(self._path_given, *self._options)
        listed = self._older_file.images
        pyramid = image._info["pyramid"]
        base = pyramid[0] if pyramid else image._k
        n = self._listed_at[base]
        level = pyramid.index(image._k) if pyramid else 0
        return listed[n].resolutions[level] if level else listed[n]

    def _declare_coordinate_systems(self):
        systems = []
        if self.format == "ome-tiff":
            systems.append(CoordinateSystem(STAGE))
        if self._variant in SLIDE_VARIANTS:
            systems.append(CoordinateSystem(SLIDE))
        return tuple(systems)

    def close(self) -> None:
        super().close()
        for h in self._handles:
            h.close()
        self._tif.close()
        if self._older_file is not None:
            self._older_file.close()
