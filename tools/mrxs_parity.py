"""MIRAX slides read by micro-reader (backends/mrxs.py, Rust) against OpenSlide
(Workplan MR34): the reference for brightfield; for fluorescence OpenSlide shows the
stored components as R, G, B, so each channel is compared with its component.

    python -I tools/mrxs_parity.py [--windows N] [--levels 0,1,2] <folder or .mrxs> [...]

Per slide and level: N windows of 512 x 512 in the scanned area (OpenSlide's bounds),
compared where OpenSlide paints (alpha 255): exact pixels, the largest difference;
the associated images whole. Needs openslide-python with openslide-bin.
"""
import glob
import os
import sys

import numpy as np
import openslide

import micro_reader

N = int(sys.argv[sys.argv.index("--windows") + 1]) if "--windows" in sys.argv else 8
LEVELS = [int(v) for v in sys.argv[sys.argv.index("--levels") + 1].split(",")] if "--levels" in sys.argv else [0, 1, 2]
SIZE = 512


def compare(ref_rgba, ours_rgb):
    mask = ref_rgba[..., 3] == 255
    ref = ref_rgba[..., :3].astype(int)
    diff = np.abs(ref - ours_rgb.astype(int)).max(axis=-1)
    return int(mask.sum()), int((diff[mask] == 0).sum()), int(diff[mask].max()) if mask.any() else 0


def main(paths):
    slides = []
    for p in paths:
        slides += [p] if p.lower().endswith(".mrxs") else sorted(glob.glob(os.path.join(p, "**", "*.mrxs"), recursive=True))
    rng = np.random.default_rng(0)
    for path in slides:
        ref = openslide.OpenSlide(path)
        bx, by = int(ref.properties.get("openslide.bounds-x", 0)), int(ref.properties.get("openslide.bounds-y", 0))
        bw = int(ref.properties.get("openslide.bounds-width", ref.dimensions[0]))
        bh = int(ref.properties.get("openslide.bounds-height", ref.dimensions[1]))
        with micro_reader.open(path, samples="keep", resolutions="base") as f:
            scan = f.images[0]
            native = getattr(scan, "source", scan)
            fluo = "s" not in native.axes
            for level in LEVELS:
                if level >= ref.level_count:
                    continue
                lv = native.resolutions[level]
                d = ref.level_downsamples[level]
                total = [0, 0, 0]
                for _ in range(N):
                    w, h = min(SIZE, int(bw / d)), min(SIZE, int(bh / d))
                    x = int(bx / d) + int(rng.integers(0, max(1, int(bw / d) - w + 1)))
                    y = int(by / d) + int(rng.integers(0, max(1, int(bh / d) - h + 1)))
                    r = np.asarray(ref.read_region((int(x * d), int(y * d)), level, (w, h)))
                    if fluo:
                        ours = np.asarray(lv[:, 0, y:y + h, x:x + w])         # (c, h, w)
                        comp = np.zeros((h, w, 3), np.uint8)
                        for c in range(ours.shape[0]):
                            comp[..., f._model_component(c)] = ours[c]
                        a = compare(r, comp)
                    else:
                        ours = np.asarray(lv[0, 0, y:y + h, x:x + w, :])
                        a = compare(r, ours)
                    total = [total[0] + a[0], total[1] + a[1], max(total[2], a[2])]
                share = total[1] / total[0] if total[0] else float("nan")
                print(f"{os.path.basename(path)} level {level}: {total[0]} pixels painted, "
                      f"{share:.4%} exact, largest difference {total[2]}", flush=True)
            for im in f.images[1:]:
                name = getattr(getattr(im, "source", im), "_own_name", None)
                if name in ref.associated_images:
                    r = np.asarray(ref.associated_images[name].convert("RGBA"))
                    ours = np.asarray(getattr(im, "source", im)[0, 0])
                    a = compare(r, ours)
                    print(f"  {name}: {a[1]}/{a[0]} exact, largest difference {a[2]}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    for flag in ("--windows", "--levels"):
        if flag in args:
            k = args.index(flag)
            del args[k:k + 2]
    main(args)
