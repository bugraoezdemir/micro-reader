"""Files of the TIFF series kinds no real sample has (Workplan MR56 stage 5), written
with tifffile so that tifffile recognises each kind: FluoView, Olympus SIS, NIH Image,
MD Gel, Argos AVS, Trestle, Mikroscan, Motic, Huron, Indica Labs, GeoTIFF and FLIMage
(EER: tests/_eer.py). Each writer returns the path it wrote."""
from __future__ import annotations

import os
import struct

import numpy as np
import tifffile

RNG = np.random.default_rng(7)


def _u2(shape):
    return RNG.integers(0, 4000, shape, dtype="u2")


def fluoview(folder, name="fluoview.tif", z=3, c=2, size=(24, 31), unused=1, image_name="FV image", header=True):
    """Pages in C, Z order (MM_Header's dimensions in file order X, Y, Z, CH); without
    *header*: only the MM_Stamp tag (tifffile raises on its series)."""
    h, w = size
    rec = np.zeros(1, np.dtype(tifffile.TIFF.MM_HEADER))
    rec["HeaderFlag"] = 1
    rec["ImageName"] = image_name.encode()
    dims = [(b"X", w, 0.0, 0.207, b"um"), (b"Y", h, 0.0, 0.207, b"um"), (b"Z", z, 1.5, 0.5, b"um"),
            (b"CH", c, 0.0, 1.0, b"")]
    dims += [(b"", unused, 0.0, 0.0, b"")] * (10 - len(dims))
    for k, d in enumerate(dims):
        rec["Dimensions"][0][k] = d
    data = _u2((c, z, h, w))
    path = os.path.join(folder, name)
    hd = (34361, 7, rec.nbytes, rec.tobytes(), True)
    stamp = (34362, 12, 8, tuple(float(i) for i in range(8)), False)
    with tifffile.TiffWriter(path) as tw:
        for k, plane in enumerate(data.reshape(-1, h, w)):
            first = [hd, stamp] if header else [stamp]
            tw.write(plane, extratags=first if k == 0 else [stamp], metadata=None, contiguous=False)
    return path


def sis(folder, name="sis.tif", ini=True, structure=True, z=3, bands=2, size=(20, 26)):
    """Olympus SIS: the OlympusINI dimensions (Z outer, bands inner) and / or the SIS0 record."""
    h, w = size
    tags = []
    if ini:
        text = f"[Dimension]\r\nZ={z}\r\nBand={bands}\r\nTime=1\r\n[Z]\r\nStartPosZ=0\r\nStepZ=0.5\r\n[Time]\r\nStartTime=0\r\n"
        tags.append((33471, 2, 0, text, True))
    if structure:
        rec = struct.pack("<4s6xhhhhh6x32sH", b"SIS0", 5, 10, 3, 4, 120, b"sis name", 0)
        tags.append((33560, 7, len(rec), rec, True))
    n = z * bands if ini else 4
    path = os.path.join(folder, name)
    tifffile.imwrite(path, _u2((n, h, w)), photometric="minisblack", extratags=tags, metadata=None)
    return path


def nih(folder, name="nih.tif", n=3, size=(18, 22)):
    rec = np.zeros(1, np.dtype(tifffile.TIFF.NIH_IMAGE_HEADER))
    rec["XScale"] = 2.0
    rec["UnitsID"] = 1
    path = os.path.join(folder, name)
    tifffile.imwrite(path, RNG.integers(0, 255, (n, *size), dtype="u1"), photometric="minisblack",
                     extratags=[(43314, 7, rec.nbytes, rec.tobytes(), True)], metadata=None)
    return path


def mdgel(folder, name="mdgel.tif", filetag=128, second=False, size=(16, 21), scale=(1, 3), **kw):
    """MD Gel: the MDFileTag on the first page (or, *second*, on the second only); *kw*:
    how the pages are written (compression, tiles, byte order)."""
    tags = [(33445, 4, 1, filetag, True), (33446, 5, 1, scale, True), (33452, 2, 0, "Counts", True)]
    path = os.path.join(folder, name)
    with tifffile.TiffWriter(path, byteorder=kw.pop("byteorder", "<")) as tw:
        if second:
            tw.write(_u2(size), metadata=None, **kw)
            tw.write(_u2(size), extratags=tags, metadata=None, **kw)
        else:
            tw.write(_u2(size), extratags=tags, metadata=None, **kw)
            tw.write(_u2(size), metadata=None, **kw)
    return path


def avs(folder, name="avs.tif", z=2):
    """Argos AVS: a pyramid of *z* focal planes, a map and a macro image."""
    xml = "<Argos><ObjectiveMagnification>20</ObjectiveMagnification><ZRange>4</ZRange></Argos>"
    path = os.path.join(folder, name)
    with tifffile.TiffWriter(path) as tw:
        for k in range(z):
            tw.write(_u2((64, 64)), tile=(16, 16), metadata=None,
                     extratags=[(65000, 2, 0, xml, True)] if k == 0 else [])
        for k in range(z):
            tw.write(_u2((32, 32)), tile=(16, 16), subfiletype=1, metadata=None)
        tw.write(RNG.integers(0, 255, (20, 30, 3), dtype="u1"), photometric="rgb", metadata=None)
        tw.write(RNG.integers(0, 255, (40, 25, 3), dtype="u1"), photometric="rgb", metadata=None)
    return path


def trestle(folder, name="trestle.tif"):
    """Trestle: tiled levels and a stripped page (not part of the pyramid)."""
    path = os.path.join(folder, name)
    desc = "Background Color=FFFFFF;OverlapsXY=0 0 0 0;"
    with tifffile.TiffWriter(path) as tw:
        tw.write(_u2((64, 80)), tile=(16, 16), software="MedScan", description=desc, metadata=None)
        tw.write(_u2((32, 40)), tile=(16, 16), software="MedScan", metadata=None)
        tw.write(_u2((20, 20)), software="MedScan", metadata=None)
        tw.write(_u2((16, 20)), tile=(16, 16), software="MedScan", metadata=None)
    return path


def svs_like(folder, kind, name=None, z=1, label=True, macro=True):
    """Mikroscan / Motic / Huron: Aperio SVS's layout (levels of *z* planes, thumbnail,
    label, macro), told apart by the first page's description or Make."""
    path = os.path.join(folder, name or f"{kind}.tif")
    first = {"mikroscan": dict(description="Mikroscan Image Structure|AppMag = 20"),
             "motic": dict(description="Motic Digital Slide|x"),
             "huron": dict(description="Huron slide", extratags=[(271, 2, 0, "Huron Technologies", True)])}[kind]
    with tifffile.TiffWriter(path) as tw:
        for k in range(z):
            tw.write(_u2((64, 96)), tile=(16, 16), metadata=None, **(first if k == 0 else {}))
        tw.write(_u2((12, 18)), metadata=None)                                  # thumbnail
        for k in range(z):
            tw.write(_u2((32, 48)), tile=(16, 16), metadata=None)
        if label:
            tw.write(_u2((10, 14)), subfiletype=1, metadata=None)
        if macro:
            tw.write(_u2((11, 15)), subfiletype=9, metadata=None)
    return path


def indica(folder, name="indica.tif", channels=2, xml=None):
    """Indica Labs: per level and channel the IFD the XML names."""
    if xml is None:
        dims = "".join(f'<dimension level="{lv}" channel="{c}" ifd="{lv * channels + c}"/>'
                       for lv in range(2) for c in range(channels))
        chans = "".join(f'<channel name="ch{c}"/>' for c in range(channels))
        xml = (f'<indica><image><pixels>{dims}</pixels></image><channels>{chans}</channels>'
               '<objective value="20"/></indica>')
    path = os.path.join(folder, name)
    with tifffile.TiffWriter(path) as tw:
        for lv, size in enumerate([(64, 48), (32, 24)]):
            for c in range(channels):
                first = lv == 0 and c == 0
                tw.write(_u2(size), tile=(16, 16), metadata=None, description=xml if first else None,
                         software="IndicaLabsImageWriter v1.2" if first else None)
    return path


def geotiff(folder, name="geo.tif", valid=True):
    """GeoTIFF: a GeoKeyDirectory (version 1, or not when not *valid*), an overview
    (reduced) and an image of its own."""
    keys = (1, 1, 0, 1, 1024, 0, 1, 1) if valid else (2, 1, 0, 0)
    path = os.path.join(folder, name)
    with tifffile.TiffWriter(path) as tw:
        tw.write(_u2((64, 64)), tile=(16, 16), metadata=None, extratags=[(34735, 3, len(keys), keys, True)])
        tw.write(_u2((32, 32)), tile=(16, 16), subfiletype=1, metadata=None)
        tw.write(_u2((20, 20)), metadata=None)
    return path


def flimage(folder, name="flimage.tif", fmt="Linear", channels=2, time=4, size=(6, 5), pages=2,
            consistent=True):
    """FLIMage: each page a linearised (channels, y, x, time) block."""
    h, w = size
    desc = "\r\n".join([
        "FLIMimage parameters",
        f"State.Acq.pixelsPerLine = {w};",
        f"State.Acq.linesPerFrame = {h};",
        f"State.Acq.nChannels = {channels};",
        f"State.Spc.spcData.n_dataPoint = {time};",
        "State.Acq.acquisition = [" + ", ".join(["1"] * channels) + "];",
        "State.Acq.acqFLIMA = [" + ", ".join(["1"] * channels) + "];",
        f'Format = "{fmt}";',
    ])
    n = channels * h * w * time + (0 if consistent else 1)
    path = os.path.join(folder, name)
    tifffile.imwrite(path, _u2((pages, 1, n)), photometric="minisblack", description=desc, metadata=None)
    return path
