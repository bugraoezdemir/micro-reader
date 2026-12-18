"""Luxendo experiment folders (backends/luxendo.py): any part opens the
experiment; pixels from raw/, link files say what should exist."""
from __future__ import annotations

import gc
import os
import shutil
import warnings

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

import micro_reader  # noqa: E402
from micro_reader import (CompositeWarning, CorruptFileError, MissingImagesWarning,  # noqa: E402
                          UnsupportedFormatError)
from micro_reader._spatial import image_key  # noqa: E402
from micro_reader.backends import luxendo  # noqa: E402
from _hdf5_writer import write_ims_luxendo, write_luxendo  # noqa: E402
from _route import limit_open_members, open_members  # noqa: E402

SHAPE = (3, 20, 24)
#: (folder channel number, description) of the default experiment, out of order on disk
CHANNELS = ((10, "Far-red"), (2, "RFP"))


def _folder(stack, channel, description, objective="bottom"):
    return f"stack_{stack}-Zstack_channel_{channel}-{description}_obj_{objective}"


def experiment(root, n_t=3, channels=CHANNELS, stacks=(0,), cameras=("long",), skip=(),
               levels=(), sidecar=True, seed=0):
    """An experiment folder: raw/<stack folder>/Cam_<camera>_<ttttt>.lux.h5 (+ .json).
    -> {(stack, camera): data (T, C, Z, Y, X)}, channels sorted by number, zeros
    where (t, channel number) is in *skip*."""
    rng = np.random.default_rng(seed)
    order = sorted(channels)
    out = {}
    for stack in stacks:
        for camera in cameras:
            data = rng.integers(1, 4000, (n_t, len(order), *SHAPE)).astype(np.uint16)
            for c, (number, description) in enumerate(order):
                folder = root / "raw" / _folder(stack, number, description)
                folder.mkdir(parents=True, exist_ok=True)
                for t in range(n_t):
                    if (t, number) in skip:
                        data[t, c] = 0
                        continue
                    write_luxendo(folder / f"Cam_{camera}_{t:05d}.lux.h5", data[t, c],
                                  levels=levels, channel=number, time_point=t, stack=stack,
                                  camera=camera, description=description, sidecar=sidecar,
                                  stamp=f"2025-03-17T18:{13 + 30 * t // 60:02d}:{(30 * t) % 60:02d}"
                                        ".000+01:00")
            out[(stack, camera)] = data
    return out


def _keys(shape, n=12, seed=4):
    rng = np.random.default_rng(seed)
    keys = [tuple(slice(None) for _ in shape)]
    for _ in range(n):
        key = []
        for size in shape:
            a = int(rng.integers(0, size))
            b = int(rng.integers(a + 1, size + 1))
            key.append(slice(a, b))
        keys.append(tuple(key))
    return keys


def test_raw_alone_is_one_image(tmp_path):
    root = tmp_path / "2025-03-17_181310"
    data = experiment(root)[(0, "long")]
    with micro_reader.open(root) as f:
        assert (f.backend, f.format, f.path) == ("luxendo", "luxendo", str(root))
        assert f.link_files == []
        image, = f.images
        assert (image.name, image.axes, image.shape) == (root.name, "tczyx", data.shape)
        assert image.index == {"series": 0}
        for key in _keys(data.shape):
            np.testing.assert_array_equal(image[key], data[key], err_msg=str(key))
        meta = image.metadata
        # channels by Luxendo channel number (2 before 10), named by their description
        assert [c.name for c in meta.channels] == ["RFP", "Far-red"]
        assert meta.pixel_sizes["x"] == (0.26, "micrometer")
        assert meta.pixel_sizes["t"] == (30.0, "second")          # first and last time stamps
        assert f.collection.name == root.name


@pytest.mark.parametrize("target", [
    ".", "raw", "raw/stack_0-Zstack_channel_2-RFP_obj_bottom",
    "raw/stack_0-Zstack_channel_2-RFP_obj_bottom/Cam_long_00001.lux.h5",
    "raw/stack_0-Zstack_channel_2-RFP_obj_bottom/Cam_long_00001.json",
    "imaris.ims", "ims/stacks/imaris_0.ims", "bdv.xml"])
def test_every_part_opens_the_experiment(tmp_path, target):
    root = tmp_path / "exp"
    data = experiment(root)[(0, "long")]
    _links(root)
    with micro_reader.open(root / target) as f:
        assert (f.backend, f.path, f.opened) == ("luxendo", str(root), str(root / target))
        np.testing.assert_array_equal(f.images[0][...], data)


def _links(root, n_t=3, channels=CHANNELS):
    """imaris.ims, ims/stacks/imaris_0.ims and a bdv.xml (+ bdv.h5) over the raw files."""
    order = sorted(channels)
    stacks = root / "ims" / "stacks"
    stacks.mkdir(parents=True, exist_ok=True)
    for path, prefix in ((root / "imaris.ims", ""), (stacks / "imaris_0.ims", "../../")):
        with h5py.File(path, "w") as f:
            for t in range(n_t):
                for c, (number, description) in enumerate(order):
                    g = f.require_group(f"DataSet/ResolutionLevel 0/TimePoint {t}/Channel {c}")
                    g["Data"] = h5py.ExternalLink(
                        f"{prefix}raw/{_folder(0, number, description)}/Cam_long_{t:05d}.lux.h5", "Data")
    with h5py.File(root / "bdv.h5", "w") as f:
        for t in range(n_t):
            for s, (number, description) in enumerate(order):
                f[f"t{t:05d}/s{s:02d}/0/cells"] = h5py.ExternalLink(
                    f"raw/{_folder(0, number, description)}/Cam_long_{t:05d}.lux.h5", "Data")
    (root / "bdv.xml").write_text(
        '<?xml version="1.0"?><SpimData version="0.2"><SequenceDescription>'
        '<ImageLoader format="bdv.hdf5"><hdf5 type="relative">bdv.h5</hdf5></ImageLoader>'
        '</SequenceDescription></SpimData>')


def test_multifile_false_reads_the_file_alone(tmp_path):
    root = tmp_path / "exp"
    data = experiment(root)[(0, "long")]
    _links(root)
    stack = root / "raw" / _folder(0, 2, "RFP") / "Cam_long_00001.lux.h5"
    with micro_reader.open(stack, multifile=False) as f:
        assert (f.backend, f.images[0].shape) == ("hdf5", (1, 1) + SHAPE)
        np.testing.assert_array_equal(f.images[0][0, 0], data[1, 0])
    with micro_reader.open(root / "imaris.ims", multifile=False) as f:
        assert f.backend == "ims"
    with micro_reader.open(root, multifile=False) as f:          # a folder has no "alone"
        assert f.backend == "luxendo"


def test_a_file_the_link_file_names_is_missing(tmp_path):
    """A stack file a link file names but raw/ lacks has no JSON to say its place: it is
    counted in a warning and left out (here a whole channel, Magenta). A gap the other
    files show (channel 2 at time point 2) reads as zeros."""
    import re
    root = tmp_path / "exp"
    data = experiment(root, skip={(2, 2)})[(0, "long")]
    _links(root, channels=CHANNELS + ((3, "Magenta"),))
    with pytest.warns(MissingImagesWarning) as caught:
        f = micro_reader.open(root)
    said = [str(w.message) for w in caught]
    assert any(re.search(r"'imaris\.ims' names 4 stack files that are missing .*left out", m) for m in said), said
    assert any(re.search(r"1 of 6 stack files are missing \(stack 0, channel 2, objective 'bottom', "
                         r"camera 'long', time point 2;", m) for m in said), said
    with f:
        image = f.images[0]
        assert image.shape == (3, 2) + SHAPE
        assert [c.name for c in image.metadata.channels] == ["RFP", "Far-red"]
        np.testing.assert_array_equal(image[...], data)
        assert f.link_files == [str(root / "imaris.ims")]


def test_a_gap_in_the_time_points(tmp_path):
    root = tmp_path / "exp"
    data = experiment(root, skip={(1, 10)})[(0, "long")]
    with pytest.warns(MissingImagesWarning,
                      match=r"1 of 6 stack files are missing \(stack 0, channel 10, objective 'bottom', "
                            r"camera 'long', time point 1;"):
        f = micro_reader.open(root)
    with f:
        np.testing.assert_array_equal(f.images[0][...], data)


def test_the_time_point_is_the_jsons_not_the_file_names(tmp_path):
    """A file's time point is what its JSON says: two files whose names are swapped
    still read in their JSON's order, and a file name with no number at all is fine."""
    root = tmp_path / "exp"
    data = experiment(root, channels=((2, "RFP"),), n_t=3)[(0, "long")]
    folder = root / "raw" / _folder(0, 2, "RFP")
    for name in ("Cam_long_00000", "Cam_long_00001"):
        (folder / f"{name}.json").unlink()
    (folder / "Cam_long_00000.lux.h5").rename(folder / "swap.lux.h5")
    (folder / "Cam_long_00001.lux.h5").rename(folder / "Cam_long_00000.lux.h5")
    (folder / "swap.lux.h5").rename(folder / "late stack, no number.lux.h5")
    with micro_reader.open(root) as f:
        np.testing.assert_array_equal(f.images[0][...], data)


def test_two_files_at_one_place_are_refused(tmp_path):
    root = tmp_path / "exp"
    experiment(root, channels=((2, "RFP"),), n_t=2)
    folder = root / "raw" / _folder(0, 2, "RFP")
    write_luxendo(folder / "Cam_long_00007.lux.h5", np.zeros(SHAPE, np.uint16), levels=(), channel=2,
                  time_point=1, description="RFP")
    with pytest.raises(UnsupportedFormatError,
                       match=r"channel 2 twice for stack 0, objective 'bottom', camera 'long', time point 1: "
                             r"raw/.*Cam_long_00001\.lux\.h5 and raw/.*Cam_long_00007\.lux\.h5"):
        micro_reader.open(root)


def test_a_stack_acquired_again_reads_the_take_acquired_last(tmp_path):
    """A stack acquired again is saved beside the first as ``<name>_R_<n>.lux.h5``, its
    JSON giving the same place (as on a MuVi SPIM, 2026-05-29: each take stamped about two
    minutes after the one before). Of files at one place, the one whose JSON stamps its
    acquisition last is read, whatever the names say (here ``_R_1``, stamped after
    ``_R_2``), and one CompositeWarning counts the files left out."""
    root = tmp_path / "exp"
    data = experiment(root, channels=((2, "RFP"),), n_t=2)[(0, "long")]   # t 1: 18:13:30
    folder = root / "raw" / _folder(0, 2, "RFP")
    takes = {}
    for n, stamp in ((1, "2025-03-17T18:20:00.000+01:00"), (2, "2025-03-17T18:15:00.000+01:00")):
        takes[n] = np.full(SHAPE, n, np.uint16)
        write_luxendo(folder / f"Cam_long_00001_R_{n}.lux.h5", takes[n], levels=(), channel=2,
                      time_point=1, description="RFP", sidecar=True, stamp=stamp)
    with pytest.warns(CompositeWarning,
                      match=r"2 stack files are left out: a file at the same place was acquired later "
                            r"\(by its metadata's time stamp\) and is read instead "
                            r"\(e\.g\. 'raw/.*Cam_long_00001_R_1\.lux\.h5' for 'raw/.*Cam_long_00001\.lux\.h5'\)"):
        f = micro_reader.open(root)
    data[1, 0] = takes[1]
    with f:
        assert f.images[0].shape == (2, 1, *SHAPE)
        np.testing.assert_array_equal(f.images[0][...], data)


@pytest.mark.parametrize("stamp, why", [
    (None, "no acquisition time stamp to tell which was acquired later"),
    # the first take's instant, written in another time zone
    ("2025-03-17T17:13:30.000+00:00", "the same acquisition time stamp")])
def test_files_at_one_place_without_a_later_stamp_are_refused(tmp_path, stamp, why):
    """Without a time stamp on each file, or with the same instant, nothing says which was
    acquired later: two files at one place are refused, even when the names look like
    takes."""
    root = tmp_path / "exp"
    experiment(root, channels=((2, "RFP"),), n_t=2)
    folder = root / "raw" / _folder(0, 2, "RFP")
    write_luxendo(folder / "Cam_long_00001_R_1.lux.h5", np.zeros(SHAPE, np.uint16), levels=(), channel=2,
                  time_point=1, description="RFP", stamp=stamp)
    with pytest.raises(UnsupportedFormatError,
                       match=rf"channel 2 twice for stack 0.*time point 1: raw/.*Cam_long_00001\.lux\.h5 and "
                             rf"raw/.*Cam_long_00001_R_1\.lux\.h5 \(their metadata give {why}\)"):
        micro_reader.open(root)


def test_a_file_that_does_not_fit_its_place(tmp_path):
    """Each file's JSON is checked again when it is first read: a file that changed
    after the experiment was opened raises naming it."""
    root = tmp_path / "exp"
    experiment(root)
    wrong = root / "raw" / _folder(0, 10, "Far-red") / "Cam_long_00002.lux.h5"
    with micro_reader.open(root) as f:
        write_luxendo(wrong, np.zeros(SHAPE, np.uint16), levels=(), channel=10, time_point=7,
                      description="Far-red")
        image = f.images[0]
        image.read(t=1)                                           # the others read
        with pytest.raises(CorruptFileError, match=r"Cam_long_00002.*time_point 7.*2"):
            image.read(t=2, c=1)
    small = root / "raw" / _folder(0, 2, "RFP") / "Cam_long_00001.lux.h5"
    write_luxendo(small, np.zeros((3, 10, 24), np.uint16), levels=(), channel=2, time_point=1,
                  description="RFP")
    with micro_reader.open(root) as f:
        with pytest.raises(CorruptFileError, match=r"Cam_long_00001.*Data is \(3, 10, 24\)"):
            f.images[0].read(t=1, c=0)


def test_stacks_and_cameras_are_series_and_views(tmp_path):
    """Stacks are series, cameras views (decision ZS-6, 2026-12-14: before, stacks were
    tiles). A stack is a sample of its own, so a mosaic leaves stacks apart."""
    root = tmp_path / "exp"
    data = experiment(root, n_t=1, stacks=(0, 1), cameras=("left", "right"))
    with micro_reader.open(root) as f:
        assert [dict(i.index) for i in f.images] == [
            {"series": 0, "view": 0}, {"series": 0, "view": 1},
            {"series": 1, "view": 0}, {"series": 1, "view": 1}]
        assert f.images[3].name == "st:1 obj:bottom cam:right"     # labels tell them apart (MR-2)
        for image, key in zip(f.images, [(0, "left"), (0, "right"), (1, "left"), (1, "right")]):
            np.testing.assert_array_equal(image[...], data[key])
    with micro_reader.open(root, tiles="mosaic") as f:            # one tile per stack: as they are
        assert len(f.images) == 4


#: the stage translations of issue #40's MuVi acquisition (its JSON files): the grid
#: tiles of stack 0 are 200 um apart
STAGE = {"0-x00-y00": (15.0, 3509.0, -406.0), "0-x01-y00": (15.0, 3709.0, -406.0), "2": (380.0, 1249.0, -600.0)}


def muvi_affine(stage, mirrored=False, size_zyx=(2.0, 0.26, 0.26), shape=SHAPE, turned=True):
    """``affine_to_sample`` as a MuVi SPIM writes it: the centring, the voxel scale (x
    negative for its second camera) with the stage translation, the stage's 45 degree
    turn (the values of issue #40's files); *turned* False: an identity last entry, as
    the BIA sample (S-BIAD3686) writes it."""
    z, y, x = shape
    c = 0.70710677
    if not turned:
        return [{"matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                 "translation": [-(x - 1) / 2, -(y - 1) / 2, 0.0]},
                {"matrix": [[-size_zyx[2] if mirrored else size_zyx[2], 0.0, 0.0], [0.0, size_zyx[1], 0.0],
                            [0.0, 0.0, size_zyx[0]]], "translation": list(stage)},
                {"matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "translation": [0.0, 0.0, 0.0]}]
    return [{"matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
             "translation": [-(x - 1) / 2, -(y - 1) / 2, 0.0]},
            {"matrix": [[-size_zyx[2] if mirrored else size_zyx[2], 0.0, -0.0], [0.0, size_zyx[1], -0.0],
                        [0.0, 0.0, size_zyx[0]]], "translation": list(stage)},
            {"matrix": [[c, 0.0, c], [-0.0, 1.0, 0.0], [-c, -0.0, c]], "translation": [-6.7071075, 0.0, 125.67826]}]


def grid_experiment(root, objectives=("left", "right"), channels=((0, "GFP"), (2, "DAPI")),
                    stacks=("0-x00-y00", "0-x01-y00", "2"), stated=True, seed=1, placed=False, turned=True):
    """A MuVi grid acquisition as in micro-reader issue #40: stack 0 scanned as two grid
    tiles (stack_0-x00-y00, stack_0-x01-y00), stack 2 untiled; per objective its camera
    of the same name. *stated*: the JSON says the stack with its grid position (as
    Luxendo writes it), else only the folder name does. *placed*: the JSON gives the
    affine of ``STAGE``, the right camera mirrored (*turned*: with the stage's 45 degree
    turn). -> {(stack, objective): data}."""
    rng = np.random.default_rng(seed)
    out = {}
    for stack in stacks:
        for obj in objectives:
            data = rng.integers(1, 4000, (1, len(channels), *SHAPE)).astype(np.uint16)
            for c, (number, description) in enumerate(channels):
                folder = root / "raw" / f"stack_{stack}_channel_{number}-{description}_obj_{obj}"
                folder.mkdir(parents=True, exist_ok=True)
                write_luxendo(folder / f"Cam_{obj}_00000.lux.h5", data[0, c], levels=(), channel=number,
                              stack=stack if stated else stack.split("-")[0], objective=obj, camera=obj,
                              description=description, sidecar=True,
                              affine=muvi_affine(STAGE[stack], obj == "right", turned=turned) if placed else None)
            out[(stack, obj)] = data
    return out


def test_grid_tiles_of_a_stack_are_its_tiles(tmp_path):
    """Issue #40 point 1: a stack scanned as a grid (stack_0-x00-y00, stack_0-x01-y00)
    gave 'channel 0 twice for stack 0'. Each grid position is now a tile of its stack's
    series, row by row (decision ZS-6); an untiled stack is a series with one tile."""
    root = tmp_path / "exp"
    data = grid_experiment(root)
    with micro_reader.open(root) as f:
        got = [(dict(i.index), i.name) for i in f.images]
        assert got == [
            ({"series": 0, "tile": 0, "view": 0}, "st:0-x00-y00 obj:left cam:left"),
            ({"series": 0, "tile": 0, "view": 1}, "st:0-x00-y00 obj:right cam:right"),
            ({"series": 0, "tile": 1, "view": 0}, "st:0-x01-y00 obj:left cam:left"),
            ({"series": 0, "tile": 1, "view": 1}, "st:0-x01-y00 obj:right cam:right"),
            ({"series": 1, "tile": 0, "view": 0}, "st:2 obj:left cam:left"),
            ({"series": 1, "tile": 0, "view": 1}, "st:2 obj:right cam:right")]
        keys = [("0-x00-y00", "left"), ("0-x00-y00", "right"), ("0-x01-y00", "left"),
                ("0-x01-y00", "right"), ("2", "left"), ("2", "right")]
        for image, key in zip(f.images, keys):
            assert image.shape == (1, 2) + SHAPE
            np.testing.assert_array_equal(image[...], data[key])
            assert [c.name for c in image.metadata.channels] == ["GFP", "DAPI"]
    with pytest.raises(UnsupportedFormatError, match="grid tiles"):
        micro_reader.open(root, tiles="mosaic")


def test_names_do_not_place_a_stack(tmp_path):
    """A stack's place is what its own metadata says, never its folder's name (Bugra,
    2026-12-14): a JSON saying stack 0 without a grid position, in folders named
    stack_0-x00-y00 and stack_0-x01-y00, is two files of the same stack and channel."""
    root = tmp_path / "exp"
    grid_experiment(root, objectives=("left",), channels=((0, "GFP"),),
                    stacks=("0-x00-y00", "0-x01-y00"), stated=False)
    with pytest.raises(UnsupportedFormatError, match="channel 0 twice for stack 0"):
        micro_reader.open(root)


@pytest.mark.parametrize("key", ["stack", "channel", "camera", "time_point"])
def test_metadata_without_a_place_is_refused(tmp_path, key):
    """A Luxendo stack whose JSON does not say its stack, channel or camera is refused,
    rather than placed by its file's name."""
    import json
    root = tmp_path / "exp"
    grid_experiment(root, objectives=("left",), channels=((0, "GFP"),), stacks=("2",))
    path = next(root.rglob("*.lux.h5"))
    with h5py.File(path, "r+") as h5:
        meta = json.loads(h5["metadata"][()])
        del meta["processingInformation"][key]
        meta["processingInformation"]["acquisition"][0].pop(key)
        del h5["metadata"]
        h5["metadata"] = json.dumps(meta)
    path.with_name(path.name[:-len(".lux.h5")] + ".json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(UnsupportedFormatError, match=rf"its metadata gives no {key} \(processingInformation\.{key}\)"):
        micro_reader.open(root)


def test_grid_tiles_are_numbered_row_by_row(tmp_path):
    """A 2 x 2 grid: tile 0 (x00, y00), 1 (x01, y00), 2 (x00, y01), 3 (x01, y01)."""
    root = tmp_path / "exp"
    grid_experiment(root, objectives=("left",), channels=((0, "GFP"),),
                    stacks=("0-x01-y01", "0-x00-y01", "0-x01-y00", "0-x00-y00"))
    with micro_reader.open(root) as f:
        assert [(i.index["tile"], i.name) for i in f.images] == [
            (0, "st:0-x00-y00 obj:left cam:left"), (1, "st:0-x01-y00 obj:left cam:left"),
            (2, "st:0-x00-y01 obj:left cam:left"), (3, "st:0-x01-y01 obj:left cam:left")]


def _chain(affine):
    """``affine_to_sample``'s entries composed in their order (4 x 4)."""
    out = np.eye(4)
    for e in affine:
        a = np.eye(4)
        a[:3, :3], a[:3, 3] = e["matrix"], e["translation"]
        out = a @ out
    return out


def test_every_affine_of_affine_to_sample_is_read(tmp_path):
    """Issue #40 point 2: a stack is placed by its JSON's whole affine_to_sample (the
    rule: every affine a file stores is read), the stage's 45 degree turn included, as
    Luxendo's own bdv.xml places it. A turned stack has no position: each image has an
    affine edge into 'sample', from its own coordinates (pixel index times pixel size),
    the mirrored camera's x column negated."""
    root = tmp_path / "exp"
    grid_experiment(root, placed=True)
    px = np.array([0.26, 0.26, 2.0])
    with micro_reader.open(root) as f:
        assert [s.id for s in f.coordinate_systems] == ["sample"]
        assert all(i.metadata.position == {} and i.metadata.coordinate_system is None for i in f.images)
        edges = {t.input: t for t in f.coordinate_transformations}
        assert set(edges) == {image_key(i) for i in f.images}
        for image in f.images:
            stack, obj = image.name.split(" ")[0][3:], image.name.split("obj:")[1].split(" ")[0]
            want = _chain(muvi_affine(STAGE[stack], obj == "right"))
            want[:3, :3] /= px                                   # own coordinates: index times pixel size
            t = edges[image_key(image)]
            assert (t.type, t.output) == ("affine", "sample")
            rows, axes = t.params["affine"], image.axes
            for r, a in enumerate("xyz"):
                row = rows[axes.index(a)]
                got = [row[axes.index(b)] for b in "xyz"] + [row[-1]]
                np.testing.assert_allclose(got, want[r], rtol=1e-6, atol=1e-6, err_msg=f"{image.name} {a}")
            assert (np.array(rows[axes.index("x")][axes.index("x")]) < 0) == (obj == "right")


def test_an_unturned_stack_has_a_position(tmp_path):
    """A stack whose affine_to_sample only scales by its pixel sizes and shifts (the
    stage's last entry the identity, as on the BIA sample): its position in 'sample' is
    its first pixel's centre; the mirrored camera still has an edge (x row -1)."""
    root = tmp_path / "exp"
    grid_experiment(root, placed=True, turned=False)
    half_x, half_y = 0.26 * (SHAPE[2] - 1) / 2, 0.26 * (SHAPE[1] - 1) / 2
    with micro_reader.open(root) as f:
        assert [s.id for s in f.coordinate_systems] == ["sample"]
        left = [i for i in f.images if i.name.endswith("cam:left")]
        right = [i for i in f.images if i.name.endswith("cam:right")]
        got = [{a: round(q.value, 9) for a, q in i.metadata.position.items()} for i in left]
        assert got == [{"x": round(x - half_x, 9), "y": round(y - half_y, 9), "z": z}
                       for x, y, z in STAGE.values()]
        assert {i.metadata.coordinate_system for i in left} == {"sample"}
        assert all(i.metadata.position == {} for i in right)
        edges = {t.input: t for t in f.coordinate_transformations}
        assert set(edges) == {image_key(i) for i in right}
        for image, (x, y, z) in zip(right, STAGE.values()):
            t = edges[image_key(image)]
            rows, axes = t.params["affine"], image.axes
            want = {"x": (-1.0, x + half_x), "y": (1.0, y - half_y), "z": (1.0, z)}
            for a, (scale, shift) in want.items():
                row = rows[axes.index(a)]
                assert row[:-1] == [scale if b == a else 0.0 for b in axes], (a, row)
                assert row[-1] == pytest.approx(shift, abs=1e-9), (a, row)


def test_a_stack_without_an_affine_is_not_placed(tmp_path):
    root = tmp_path / "exp"
    grid_experiment(root)
    with micro_reader.open(root) as f:
        assert f.coordinate_systems == () and f.coordinate_transformations == ()
        assert all(i.metadata.position == {} for i in f.images)


@pytest.mark.parametrize("turned", [True, False], ids=["turned", "unturned"])
def test_a_stack_file_alone_is_placed(tmp_path, turned):
    root = tmp_path / "exp"
    grid_experiment(root, placed=True, turned=turned)
    for obj in ("left", "right"):
        path = root / "raw" / f"stack_0-x01-y00_channel_0-GFP_obj_{obj}" / f"Cam_{obj}_00000.lux.h5"
        with micro_reader.open(path, multifile=False) as f:
            image, = f.images
            assert [s.id for s in f.coordinate_systems] == ["sample"]
            if obj == "left" and not turned:
                assert image.metadata.position["y"].value == pytest.approx(3709.0 - 0.26 * 9.5)
                assert f.coordinate_transformations == ()
            else:
                assert image.metadata.position == {}
                t, = f.coordinate_transformations
                want = _chain(muvi_affine(STAGE["0-x01-y00"], obj == "right", turned=turned))
                x = image.axes.index("x")
                assert t.params["affine"][x][x] == pytest.approx(want[0, 0] / 0.26, rel=1e-6)


def test_a_file_in_another_tiles_folder_is_placed_by_its_json(tmp_path):
    """A file lying in tile x01's folder whose JSON says tile x00 is a time point of
    tile x00: where a file lies does not place it."""
    root = tmp_path / "exp"
    grid_experiment(root, objectives=("left",), channels=((0, "GFP"),), stacks=("0-x00-y00", "0-x01-y00"))
    moved = root / "raw" / "stack_0-x01-y00_channel_0-GFP_obj_left" / "Cam_left_00001.lux.h5"
    write_luxendo(moved, np.ones(SHAPE, np.uint16), levels=(), channel=0, time_point=1, stack="0-x00-y00",
                  objective="left", camera="left", description="GFP")
    with micro_reader.open(root) as f:
        tiles = {i.index["tile"]: i for i in f.images}
        assert (tiles[0].shape[0], tiles[1].shape[0]) == (2, 1)
        assert (tiles[0].read(t=1) == 1).all()

def test_resolution_levels(tmp_path):
    root = tmp_path / "exp"
    data = experiment(root, n_t=2, levels=(2,))[(0, "long")]
    with micro_reader.open(root) as f:
        image = f.images[0]
        level = image.resolutions[1]
        assert level.shape == (2, 2, 2, 10, 12)
        np.testing.assert_array_equal(level[...], data[:, :, ::2, ::2, ::2])
        assert level.metadata.pixel_sizes["x"] == (0.52, "micrometer")


def test_open_files_are_bounded(tmp_path, monkeypatch, request):
    limit_open_members(request, monkeypatch, 2, luxendo, "OPEN_FILES", "set_open_hdf5_files")
    root = tmp_path / "exp"
    data = experiment(root, n_t=4)[(0, "long")]
    with micro_reader.open(root) as f:
        image = f.images[0]
        for t in range(4):
            for c in range(2):
                np.testing.assert_array_equal(image.read(t=t, c=c), data[t, c])
                assert open_members(f, lambda f: len(f._files._open)) <= 2
        np.testing.assert_array_equal(image[...], data)           # all 8 at once, then closed
        assert open_members(f, lambda f: len(f._files._open)) <= 2


def _h5_handles(root) -> int:
    """The HDF5 files under *root* this process holds open now (Linux). Only *root*'s:
    files of earlier tests that the garbage collector has not closed yet come and go
    while a test runs (Python 3.14 on CI, pure-Python route). Collected first, so that
    h5py objects nothing refers to any more are not counted."""
    gc.collect()
    root = os.path.join(os.path.realpath(root), "")
    n = 0
    for fd in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        n += target.startswith(root) and target.endswith(".h5")
    return n


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="counts the process's open files (Linux)")
def test_the_process_holds_no_more_hdf5_files_than_the_limit(tmp_path, monkeypatch, request):
    """Issue #40, point 3: the HDF5 model parses an experiment's files to open it and to
    plan a read, and closes them once done; between reads the process holds the read
    engine's files only, at most the limit. Before, every file parsed stayed open (up to
    64 at any limit), so an experiment of 8 files held 8 after opening it."""
    limit_open_members(request, monkeypatch, 2, luxendo, "OPEN_FILES", "set_open_hdf5_files")
    root = tmp_path / "exp"
    data = experiment(root, n_t=4)[(0, "long")]                  # 8 files
    assert _h5_handles(root) == 0
    with micro_reader.open(root) as f:
        assert _h5_handles(root) == 0                             # opened: nothing kept open
        image = f.images[0]
        for t in range(4):
            for c in range(2):
                np.testing.assert_array_equal(image.read(t=t, c=c), data[t, c])
                assert _h5_handles(root) <= 2
        np.testing.assert_array_equal(image[...], data)
        assert _h5_handles(root) <= 2
    assert _h5_handles(root) == 0


def test_reading_after_close(tmp_path):
    root = tmp_path / "exp"
    experiment(root, n_t=1)
    f = micro_reader.open(root)
    image = f.images[0]
    f.close()
    with pytest.raises(ValueError, match="closed"):
        image.read(t=0)


def test_group_files_one_experiment(tmp_path):
    root = tmp_path / "exp"
    experiment(root, n_t=2)
    _links(root, n_t=2)
    (root / "processed").mkdir()
    write_luxendo(root / "processed" / "fused_00000.lux.h5", np.zeros(SHAPE, np.uint16), levels=())
    grouping = micro_reader.group_files(tmp_path)
    group, = grouping.groups
    assert (group.kind, group.main, group.format) == ("composite", str(root), "luxendo")
    assert len(group.parts) == 2 * 2 * 2 + 4                     # stacks + sidecars, 3 link files + .h5
    assert grouping.singles == [str(root / "processed" / "fused_00000.lux.h5")]
    with micro_reader.open(grouping.singles[0]) as f:            # processed/ opens alone
        assert f.backend == "hdf5"


def test_a_stack_outside_an_experiment_reads_alone(tmp_path):
    write_luxendo(tmp_path / "Cam_long_00000.lux.h5", np.zeros(SHAPE, np.uint16), levels=())
    with micro_reader.open(tmp_path / "Cam_long_00000.lux.h5") as f:
        assert f.backend == "hdf5"
    assert luxendo.experiment_folder(tmp_path) is None


def test_folder_names_without_descriptions(tmp_path):
    """The spec's own example names (stack_0-x00-y01_channel_0_obj_left)."""
    root = tmp_path / "exp"
    folder = root / "raw" / "stack_0-x00-y01_channel_0_obj_left"
    folder.mkdir(parents=True)
    write_luxendo(folder / "Cam_left_00000.lux.h5", np.ones(SHAPE, np.uint16), levels=(),
                  objective="left", camera="left")
    with micro_reader.open(folder / "Cam_left_00000.lux.h5") as f:
        assert (f.backend, f.images[0].shape) == ("luxendo", (1, 1) + SHAPE)


def test_folder_whose_chosen_file_fails_names_the_others(tmp_path):
    """A folder opens its index file first (a BigDataViewer XML); when that
    fails, the error names the folder's other images."""
    import tifffile
    (tmp_path / "dataset.xml").write_text(
        '<?xml version="1.0"?><SpimData version="0.2"><SequenceDescription>'
        '<ImageLoader format="bdv.hdf5"><hdf5 type="relative">dataset.h5</hdf5></ImageLoader>'
        '<ViewSetups><ViewSetup><id>0</id><size>4 4 2</size></ViewSetup></ViewSetups>'
        '<Timepoints type="range"><first>0</first><last>0</last></Timepoints>'
        '</SequenceDescription></SpimData>')
    tifffile.imwrite(tmp_path / "other.tif", np.zeros((4, 4), np.uint8))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises((CorruptFileError, UnsupportedFormatError),
                           match=r"the folder also holds other\.tif"):
            micro_reader.open(tmp_path)
