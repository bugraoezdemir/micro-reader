"""The driver of test_rust_only.py, run in a process of its own: every format switch on
Rust, the parsing libraries' entry points traced *before* micro_reader is imported, then
files of every format the tests can write are written, opened, their images' metadata
and a block of pixels read, and their folder grouped. Prints JSON: {"written": [format,
...], "hits": {"<library call> <- <micro_reader module>:<function> [format]": count}, "failed":
[(format, error)]}. micro_reader's own modules cannot import tifffile or h5py here. Calls made while a module is imported (its constants) are not
counted: they define the reference route's parsers, they parse nothing.
"""
import collections
import json
import os
import struct
import sys
import tempfile
import traceback
import xml.etree.ElementTree as ET
import zlib
import gzip

SWITCHES = ("BDV CELLOMICS COMPANION CV7000 DV FLEX HARMONY HDF5 ICS INCELL JDCE KLB METAMORPH METAXPRESS "
            "MICROMANAGER MRC NDPIS OIF OIR RASTER SCANR VSI TIFF ND2 LIF CZI").split()
for s in SWITCHES:
    os.environ[f"MICRO_READER_{s}"] = "rust"

HITS = collections.Counter()
#: the format being read (each hit names it)
NOW = [""]


def _caller():
    f = sys._getframe(2)
    while f is not None:
        mod = f.f_globals.get("__name__", "")
        if mod.startswith("micro_reader"):
            return None if f.f_code.co_name == "<module>" else f"{mod}:{f.f_code.co_name}"
        f = f.f_back
    return None


def _note(label):
    c = _caller()
    if c is not None:
        HITS[f"{label} <- {c} [{NOW[0]}]"] += 1


def _wrap(owner, name, label):
    orig = getattr(owner, name, None)
    if orig is None:
        return

    def traced(*a, **k):
        _note(label)
        return orig(*a, **k)

    setattr(owner, name, traced)


class _Struct(struct.Struct):
    """``struct.Struct`` whose reads are traced too (the reference modules keep some)."""

    def unpack(self, *a):
        _note("Struct.unpack")
        return super().unpack(*a)

    def unpack_from(self, *a, **k):
        _note("Struct.unpack_from")
        return super().unpack_from(*a, **k)

    def iter_unpack(self, *a):
        _note("Struct.iter_unpack")
        return super().iter_unpack(*a)


for n in ("fromstring", "parse", "iterparse", "XML", "XMLParser"):
    _wrap(ET, n, f"ET.{n}")
for n in ("unpack", "unpack_from", "iter_unpack"):
    _wrap(struct, n, f"struct.{n}")
struct.Struct = _Struct
for n in ("decompress", "decompressobj"):
    _wrap(zlib, n, f"zlib.{n}")
_wrap(gzip, "open", "gzip.open")
_wrap(gzip, "decompress", "gzip.decompress")
try:
    import h5py
    _wrap(h5py, "File", "h5py.File")
except ImportError:
    pass
try:
    import tifffile
    _wrap(tifffile, "TiffFile", "tifffile.TiffFile")
    _wrap(tifffile, "imread", "tifffile.imread")
except ImportError:
    pass

# micro_reader's own modules may not import tifffile or h5py on the Rust routes (the tests'
# writers still use them): as tests/conftest.py's MICRO_READER_TEST_NO_TIFFFILE does
import builtins                                        # noqa: E402

_real_import = builtins.__import__


def _guarded(name, globals=None, locals=None, fromlist=(), level=0):
    importer = (globals or {}).get("__name__", "")
    if level == 0 and name.split(".")[0] in ("tifffile", "h5py") and importer.startswith("micro_reader"):
        raise ImportError(f"{name} blocked for {importer} (test_rust_only)")
    return _real_import(name, globals, locals, fromlist, level)


builtins.__import__ = _guarded

import numpy as np                                     # noqa: E402

import micro_reader                                    # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def u2(shape, seed=0):
    return np.random.default_rng(seed).integers(0, 4000, shape).astype(np.uint16)


def writers(root):
    """(format, callable writing into its own folder and returning what to open)."""
    def folder(name):
        p = os.path.join(root, name)
        os.makedirs(p, exist_ok=True)
        return p

    def tiff():
        from _tiff_writer import write_tiff
        p = os.path.join(folder("tiff"), "plain.tif")
        write_tiff(p, u2((20, 24)), 16)
        return [p]

    def czi():
        from _czi_writer import raw_payload, write_czi
        p = os.path.join(folder("czi"), "a.czi")
        write_czi(p, [dict(series=0, plane={"C": 0}, x=0, y=0, height=6, width=8, dtype="u2", compression=0,
                           payload=raw_payload(u2((6, 8))))])
        return [p]

    def dm():
        from _dm_writer import write_dm
        p = os.path.join(folder("dm"), "a.dm4")
        write_dm(p, [(u2((30, 41)), [(0.5, 0, "nm"), (0.5, 0, "nm")])], version=4)
        return [p]

    def ilastik():
        from _hdf5_writer import write_ilastik
        p = os.path.join(folder("ilastik"), "a.h5")
        write_ilastik(p, u2((1, 4, 16, 16, 2)), "tzyxc")
        return [p]

    def luxendo():
        from _hdf5_writer import write_luxendo
        p = os.path.join(folder("luxendo"), "Cam_long_00000.lux.h5")
        write_luxendo(p, u2((6, 20, 24)))
        return [p]

    def fiji():
        from _hdf5_writer import write_fiji
        p = os.path.join(folder("fiji"), "stack.h5")
        write_fiji(p, {f"t{t}/channel{c}": u2((3, 10, 12), t + c) for t in range(2) for c in range(2)})
        return [p]

    def bdv():
        from _hdf5_writer import write_bdv
        f = folder("bdv")
        import pathlib
        write_bdv(pathlib.Path(f))
        return [os.path.join(f, n) for n in os.listdir(f) if n.endswith(".xml")]

    def ims():
        from _hdf5_writer import write_ims_multifile
        f = folder("ims")
        import pathlib
        write_ims_multifile(pathlib.Path(f), levels=2, copy=False)
        return [os.path.join(f, n) for n in os.listdir(f) if n.endswith(".ims")]

    def ics():
        from _ics_writer import write_ics
        return [write_ics(folder("ics"), u2((2, 3, 21, 37)), "czyx"),
                write_ics(folder("ics_gzip"), u2((2, 3, 21, 37)), "czyx", compression="gzip")]

    def lif():
        import test_lif
        p = os.path.join(folder("lif"), "a.lif")
        elements, _expected, kwargs = test_lif.CASES["stack_12bit"]
        from _lif_writer import write_lif
        write_lif(p, elements, **kwargs)
        return [p]

    def nd2():
        from _nd2_writer import write_nd2
        p = os.path.join(folder("nd2"), "a.nd2")
        write_nd2(p, u2((2, 8, 10, 1, 1)), [("T", 2)])
        return [p]

    def ndtiff():
        from _ndtiff_writer import write_ndtiff
        f = folder("ndtiff")
        write_ndtiff(os.path.join(f, "nd"), [({"time": t}, u2((6, 7), t)) for t in range(4)], per_file=2)
        return [os.path.join(f, "nd")]

    def oif():
        from _oif_writer import write_oib, write_oif
        f = folder("oif")
        return [write_oif(f, "cells", u2((1, 2, 2, 9, 11))), write_oib(os.path.join(f, "a.oib"), u2((1, 2, 2, 9, 11)))]

    def oir():
        from _oir_writer import write_oir
        p = os.path.join(folder("oir"), "a.oir")
        write_oir(p, u2((2, 3, 4, 37, 53)))
        return [p]

    def raster():
        from _raster_writer import write_bmp, write_png
        f = folder("raster")
        write_png(os.path.join(f, "a.png"), u2((12, 17)).astype("u1"), bits=8, colour=0)
        pal = np.stack([np.arange(256)] * 3, 1).astype("u1")
        write_bmp(os.path.join(f, "a.bmp"), u2((12, 17)).astype("u1"), bpp=8, palette=pal)
        return [os.path.join(f, "a.png"), os.path.join(f, "a.bmp")]

    def vsi():
        from _vsi_writer import image_volume, write_vsi
        f = folder("vsi")
        return [write_vsi(f, "slide", [image_volume(1, (20, 30))], {1: {"levels": [u2((20, 30))]}})]

    def metamorph():
        from _metamorph_writer import write_set
        nd, _data, _paths = write_set(folder("metamorph"), times=2, waves=[("DAPI", True), ("BF", False)], nz=3)
        return [nd]

    def stk():
        from _metamorph_writer import write_set
        nd, _data, _paths = write_set(folder("stk"), stk=True, nz=3)
        return [nd]

    def micromanager():
        from _micromanager_writer import write_acquisition
        _data, files = write_acquisition(folder("micromanager"), positions=2, labels=["A1", "B2"])
        return [files[0]]

    def ndpis():
        from _ndpis_writer import write_set
        f = folder("ndpis")
        write_set(f)
        return [os.path.join(f, n) for n in os.listdir(f) if n.lower().endswith(".ndpis")]

    return [("tiff", tiff), ("czi", czi), ("dm", dm), ("ilastik", ilastik), ("luxendo", luxendo), ("fiji-hdf5", fiji),
            ("bdv", bdv), ("ims", ims), ("ics", ics), ("lif", lif), ("nd2", nd2), ("ndtiff", ndtiff), ("oif", oif),
            ("oir", oir), ("raster", raster), ("vsi", vsi), ("metamorph", metamorph), ("stk", stk),
            ("micromanager", micromanager), ("ndpis", ndpis)]


def main():
    written, failed = [], []
    with tempfile.TemporaryDirectory() as root:
        # writing is not counted: the writers are the tests', not micro_reader's
        for name, write in writers(root):
            before = collections.Counter(HITS)
            try:
                paths = write()
            except Exception as exc:                      # noqa: BLE001 - a writer this machine lacks
                failed.append((name, f"write: {type(exc).__name__}: {exc}"))
                HITS.clear()
                HITS.update(before)
                continue
            NOW[0] = name
            try:
                for p in paths:
                    with micro_reader.open(p) as f:
                        for image in f.images:
                            image.metadata
                            image[tuple(slice(0, 2) for _ in image.shape)]
                micro_reader.group_files(os.path.dirname(paths[0]))
                written.append(name)
            except Exception:                             # noqa: BLE001 - reported
                failed.append((name, traceback.format_exc(limit=3)))
    print(json.dumps({"written": written, "hits": dict(HITS), "failed": failed}))


if __name__ == "__main__":
    main()
