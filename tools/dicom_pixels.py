"""Check micro-reader's DICOM whole-slide reader against pydicom, tile by tile.

    python -I tools/dicom_pixels.py <folder> [<folder> ...]

For every image of every folder (micro_reader.open with axes="native"), every
level that one TILED_FULL instance holds is compared on a few frames: the region
micro-reader reads for the frame's tile against pydicom's decode of that frame
(Pillow decodes JPEG and JPEG 2000). Reports per image: levels checked, frames
compared, the largest absolute difference, and the time micro-reader took.

Local only: the DCM1 samples include files that must not be redistributed.
"""
import glob
import os
import sys
import time
import warnings

import numpy as np
import pydicom
from pydicom.pixels import pixel_array

import micro_reader

FRAMES = 4
#: compare YCbCr JPEG frames with Pillow's decode (libjpeg's colour conversion) rather
#: than pydicom's own conversion: --pillow
JPEG_YBR = "--pillow" in sys.argv


def decoded(full, k, nframes):
    """pydicom's decode of frame *k*: through Pillow (libjpeg-turbo and OpenJPEG, the
    libraries micro-reader uses) where it can, else whatever pydicom has (pylibjpeg
    for lossless JPEG)."""
    index = {"index": k} if nframes > 1 else {}
    try:
        return pixel_array(full, raw=False, decoding_plugin="pillow", **index)
    except Exception:                                    # noqa: BLE001 - Pillow cannot
        return pixel_array(full, raw=False, **index)


def instances(folder):
    out = []
    for p in sorted(glob.glob(os.path.join(glob.escape(folder), "**", "*"), recursive=True)):
        if not os.path.isfile(p):
            continue
        with open(p, "rb") as fh:
            if fh.read(132)[128:132] != b"DICM":
                continue
        ds = pydicom.dcmread(p, stop_before_pixels=True)
        if ds.get("SOPClassUID") != "1.2.840.10008.5.1.4.1.1.77.1.6":
            continue
        out.append((p, ds))
    return out


def check(folder):
    found = instances(folder)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = micro_reader.open(folder, axes="native", samples="keep")
    rows = []
    for image in f.images:
        extra = image._extra
        series = extra.get("series_uid")
        sops = set(extra.get("sop_instance_uids", []))
        worst, compared, levels, took = 0, 0, 0, 0.0
        for level in image.resolutions:
            c, z, ny, nx = level.shape[:4]
            # a TILED_FULL instance holding this whole level
            cands = [(p, ds) for p, ds in found
                     if ds.get("SeriesInstanceUID") == series and ds.SOPInstanceUID in sops
                     and int(ds.get("TotalPixelMatrixRows", ds.Rows)) == ny
                     and int(ds.get("TotalPixelMatrixColumns", ds.Columns)) == nx
                     and "ConcatenationUID" not in ds]
            if not cands:
                continue
            # channels in separate instances (one optical path each): the image's channel
            # order is the identifiers', numerically when they are numbers
            ids = [str(ds.OpticalPathSequence[0].OpticalPathIdentifier) for _, ds in cands
                   if len(ds.get("OpticalPathSequence", [])) == 1]
            if len(ids) == len(cands) == c and c > 1:
                order = sorted(ids, key=int) if all(i.strip().isdigit() for i in ids) else ids
            else:
                order = None
                cands = cands[:1]
            planes_all = int(cands[0][1].get("TotalPixelMatrixFocalPlanes", 1))
            if order is None and planes_all != z:
                continue
            levels += 1
            for p, ds in cands[:3]:
                n_paths = len(ds.get("OpticalPathSequence", [1])) if image._role is None else 1
                planes = int(ds.get("TotalPixelMatrixFocalPlanes", 1))
                tr, tc = int(ds.Rows), int(ds.Columns)
                across, down = -(-nx // tc), -(-ny // tr)
                nframes = int(ds.get("NumberOfFrames", 1))
                full = pydicom.dcmread(p)
                per = full.get("PerFrameFunctionalGroupsSequence")
                sparse = per is not None and "PlanePositionSlideSequence" in per[0] and                     full.get("DimensionOrganizationType", "") != "TILED_FULL"
                for k in sorted({0, nframes // 2, nframes - 1, min(nframes - 1, across)})[:FRAMES]:
                    if sparse:
                        pos = per[k].PlanePositionSlideSequence[0]
                        col = (int(pos.ColumnPositionInTotalImagePixelMatrix) - 1) // tc
                        row = (int(pos.RowPositionInTotalImagePixelMatrix) - 1) // tr
                        zz = 0
                        ids_here = [str(o.OpticalPathIdentifier) for o in ds.get("OpticalPathSequence", [])]
                        fid = per[k].get("OpticalPathIdentificationSequence")
                        pp = ids_here.index(str(fid[0].OpticalPathIdentifier)) if fid and ids_here else 0
                    else:
                        col, row = k % across, (k // across) % down
                        zz = (k // (across * down)) % planes
                        pp = min(k // (across * down * planes), c - 1)
                    if order is not None:
                        pp = order.index(str(ds.OpticalPathSequence[0].OpticalPathIdentifier))
                    try:
                        ref = decoded(full, k, nframes)
                    except Exception as exc:                # noqa: BLE001 - the reference failed
                        ref = None
                        why = f"{type(exc).__name__}: {str(exc).splitlines()[0][:80]}"
                    if JPEG_YBR and ds.PhotometricInterpretation.startswith("YBR_FULL") and                             ds.file_meta.TransferSyntaxUID.endswith(("4.50", "4.90", "4.91")):
                        # libjpeg's own colour conversion (Pillow), not pydicom's
                        from pydicom.encaps import get_frame
                        from PIL import Image as PILImage
                        import io
                        try:
                            ref = np.asarray(PILImage.open(io.BytesIO(get_frame(full.PixelData, k, number_of_frames=nframes))).convert("RGB"))
                        except Exception as exc:            # noqa: BLE001
                            ref = None
                            why = f"Pillow: {exc}"
                    y0, x0 = row * tr, col * tc
                    y1, x1 = min(ny, y0 + tr), min(nx, x0 + tc)
                    t = time.perf_counter()
                    try:
                        got = level[pp, zz, y0:y1, x0:x1]
                    except micro_reader.CorruptFileError as exc:
                        rows.append(f"    {image.name!r} level {image.resolutions.index(level)} frame {k}: "
                                    f"micro-reader refuses it ({str(exc)[-110:]}); "
                                    f"reference {'fails too' if ref is None else 'reads it'}")
                        continue
                    took += time.perf_counter() - t
                    if ref is None:
                        rows.append(f"    {image.name!r} level {image.resolutions.index(level)} frame {k}: "
                                    f"no reference ({why}); micro-reader read {got.shape}, mean {got.mean():.1f}")
                        continue
                    ref = ref[: y1 - y0, : x1 - x0]
                    if got.shape != ref.shape:
                        rows.append(f"    {image.name!r} level {image.resolutions.index(level)} frame {k}: shape {got.shape} vs pydicom {ref.shape}")
                        worst = max(worst, 999)
                        continue
                    d = int(np.abs(got.astype(np.int32) - ref.astype(np.int32)).max())
                    worst = max(worst, d)
                    compared += 1
        rows.append(f"  {image.name!r:40} {image._role or 'image':9} levels checked {levels}/{len(image.resolutions)}, "
                    f"frames {compared}, max |diff| {worst}, {took * 1e3:.1f} ms")
    f.close()
    return rows


if __name__ == "__main__":
    for folder in [a for a in sys.argv[1:] if not a.startswith("--")]:
        print(folder)
        try:
            for line in check(folder):
                print(line)
        except Exception as exc:                        # noqa: BLE001 - reported per folder
            print(f"  ERROR {type(exc).__name__}: {exc}")
