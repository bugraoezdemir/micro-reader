"""``open(independent_files=True)`` (Workplan MR72, decision MR-20): a file that belongs to
a set the format defines (an OME-TIFF set, a MetaMorph ``.nd`` set, a Micro-Manager
image-per-file acquisition) read as an image of its own: its own pixels and only the
metadata that describes them, with a CompositeWarning naming the set. A part that is
no image of its own, a set's index file and a folder are refused.

Also the regression of 0.7.0's Rust route: an OME-TIFF member opened with
``multifile=False`` listed every channel from its first one on (a member holding
channel 1 of 3 named two channels)."""
from __future__ import annotations

import os
import uuid
import warnings

import numpy as np
import pytest

import micro_reader

tifffile = pytest.importorskip("tifffile")

from _metamorph_writer import write_set  # noqa: E402
from _micromanager_writer import name_14, write_acquisition  # noqa: E402

NS = "http://www.openmicroscopy.org/Schemas/OME/2016-06"
NAMES = ["DAPI", "GFP", "RFP"]


def _ome_set(folder, layout: str, axis: str) -> list:
    """Three OME-TIFFs of one plane each, split along *axis* ("C" or "T"), plane k
    filled with 100 * (k + 1). *layout* "full": every file's OME-XML describes the whole
    set; "stub": the others hold a BinaryOnly stub pointing to the first."""
    os.makedirs(folder, exist_ok=True)
    tag = "Ch" if axis == "C" else "T"
    files = [f"img_{tag}{i}.ome.tif" for i in range(3)]
    uuids = [f"urn:uuid:{uuid.uuid4()}" for _ in files]
    first, other = ("FirstC", "FirstT") if axis == "C" else ("FirstT", "FirstC")
    tiffdata = "".join(f'<TiffData {first}="{i}" {other}="0" FirstZ="0" IFD="0" PlaneCount="1">'
                       f'<UUID FileName="{n}">{u}</UUID></TiffData>' for i, (n, u) in enumerate(zip(files, uuids)))
    sizec, sizet = (3, 1) if axis == "C" else (1, 3)
    channels = ("".join(f'<Channel ID="Channel:0:{i}" Name="{NAMES[i]}" SamplesPerPixel="1"/>' for i in range(3))
                if axis == "C" else '<Channel ID="Channel:0:0" Name="DAPI" SamplesPerPixel="1"/>')
    paths = []
    for i, (name, own) in enumerate(zip(files, uuids)):
        if layout == "full" or i == 0:
            xml = (f'<OME xmlns="{NS}" UUID="{own}"><Image ID="Image:0" Name="set">'
                   f'<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="32" SizeY="24" '
                   f'SizeZ="1" SizeC="{sizec}" SizeT="{sizet}" PhysicalSizeX="0.5" PhysicalSizeY="0.5" '
                   f'TimeIncrement="10" TimeIncrementUnit="s">{channels}{tiffdata}</Pixels></Image></OME>')
        else:
            xml = f'<OME xmlns="{NS}" UUID="{own}"><BinaryOnly MetadataFile="{files[0]}" UUID="{uuids[0]}"/></OME>'
        path = os.path.join(folder, name)
        tifffile.imwrite(path, np.full((24, 32), 100 * (i + 1), "u2"), description=xml, metadata=None,
                         photometric="minisblack")
        paths.append(path)
    return paths


def _open(path, **kw):
    return micro_reader.open(path, axes="tczyx", **kw)


def _independent(path):
    """*path* opened with independent_files=True, and the CompositeWarnings it gave."""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        f = _open(path, independent_files=True)
    told = [str(w.message) for w in said if issubclass(w.category, micro_reader.CompositeWarning)]
    return f, told


@pytest.mark.parametrize("layout", ["full", "stub"])
def test_an_ome_member_split_by_channel_is_its_own_channel(tmp_path, layout):
    paths = _ome_set(str(tmp_path), layout, "C")
    for k, path in enumerate(paths):
        f, told = _independent(path)
        with f:
            im = f.images[0]
            assert tuple(im.shape) == (1, 1, 1, 24, 32)
            assert [c.name for c in im.metadata.channels] == [NAMES[k]]
            assert int(im.read()[0, 0, 0, 0, 0]) == 100 * (k + 1)
            assert os.path.samefile(f.path, path)
        assert len(told) == 1 and "independent_files=True" in told[0] and "own planes" in told[0], told


@pytest.mark.parametrize("layout", ["full", "stub"])
def test_an_ome_member_opened_alone_names_only_its_own_channels(tmp_path, layout):
    """multifile=False (regression: the Rust route listed every channel from the block's
    first one on)."""
    paths = _ome_set(str(tmp_path), layout, "C")
    for k, path in enumerate(paths):
        with _open(path, multifile=False) as f:
            assert [c.name for c in f.images[0].metadata.channels] == [NAMES[k]]


@pytest.mark.parametrize("layout", ["full", "stub"])
def test_an_ome_member_split_by_time_is_its_own_time_point(tmp_path, layout):
    paths = _ome_set(str(tmp_path), layout, "T")
    for k, path in enumerate(paths):
        f, told = _independent(path)
        with f:
            im = f.images[0]
            assert tuple(im.shape) == (1, 1, 1, 24, 32)
            assert int(im.read()[0, 0, 0, 0, 0]) == 100 * (k + 1)
            assert [c.name for c in im.metadata.channels] == ["DAPI"]
        assert len(told) == 1


def test_the_set_still_opens_whole_without_it(tmp_path):
    paths = _ome_set(str(tmp_path), "stub", "C")
    with _open(paths[1]) as f:
        assert tuple(f.images[0].shape) == (1, 3, 1, 24, 32)


def test_a_metamorph_member_is_its_own_plane(tmp_path):
    nd, data, paths = write_set(str(tmp_path), "Dish1", times=2, waves=[("FRET", False), ("CFP", False)])
    member = paths[(0, 0, 1)]
    with _open(member) as f:                       # as before: the whole set
        assert f.backend == "metamorph" and tuple(f.images[0].shape)[:2] == (2, 2)
    f, told = _independent(member)
    with f:
        assert os.path.samefile(f.path, member)
        im = f.images[0]
        assert tuple(im.shape) == (1, 1, 1) + data[(0, 0, 1)].shape[1:]
        np.testing.assert_array_equal(im.read()[0, 0, 0], data[(0, 0, 1)][0])
        # the name the member records of itself (MetaSeries _IllumSetting_)
        assert [c.name for c in im.metadata.channels] == ["CFP"]
    assert len(told) == 1 and "Dish1.nd" in told[0] and "may be missing" in told[0], told


def test_a_metaseries_tiff_without_its_set_file_names_its_channel(tmp_path):
    """Without the .nd file next to it, a member opens alone also without the setting,
    and keeps the name it records of itself."""
    nd, _, paths = write_set(str(tmp_path), "Dish1", times=1, waves=[("FRET", False), ("CFP", False)])
    os.remove(nd)
    with _open(paths[(0, 0, 0)]) as f:
        assert f.backend == "tiff"
        assert [c.name for c in f.images[0].metadata.channels] == ["FRET"]


def test_a_micro_manager_plane_is_its_own_plane(tmp_path):
    data, files = write_acquisition(str(tmp_path), frames=2, channels=("DAPI", "GFP"))
    plane = os.path.join(os.path.dirname(files[0]), name_14(1, "GFP", 0))
    with _open(plane) as f:                        # as before: the whole acquisition
        assert f.backend == "micromanager"
    f, told = _independent(plane)
    with f:
        im = f.images[0]
        assert tuple(im.shape) == (1, 1, 1, 8, 12)
        np.testing.assert_array_equal(im.read()[0, 0, 0], data[(0, 1, 1, 0)])
        md = im.metadata
        # the plane's own Info: its channel; PixelSizeUm 0 is "no calibration"
        assert [c.name for c in md.channels] == ["GFP"]
        assert "x" not in (md.pixel_sizes or {})
    assert len(told) == 1 and "metadata.txt" in told[0], told


def test_a_micro_manager_plane_keeps_its_own_pixel_size(tmp_path):
    _, files = write_acquisition(str(tmp_path), frames=1, channels=("DAPI", "GFP"), plane_pixel_size=0.65)
    plane = os.path.join(os.path.dirname(files[0]), name_14(0, "DAPI", 0))
    f, _ = _independent(plane)
    with f:
        md = f.images[0].metadata
        assert [c.name for c in md.channels] == ["DAPI"]
        for axis in "xy":
            q = md.pixel_sizes[axis]
            assert q.unit == "micrometer" and q.value == pytest.approx(0.65)


def test_a_file_of_no_set_opens_as_before_without_a_warning(tmp_path):
    path = str(tmp_path / "plain.tif")
    tifffile.imwrite(path, np.arange(24 * 32, dtype="u2").reshape(24, 32))
    f, told = _independent(path)
    with f:
        assert tuple(f.images[0].shape) == (1, 1, 1, 24, 32)
    assert told == []


def test_index_files_and_folders_are_refused(tmp_path):
    nd, _, _ = write_set(str(tmp_path / "mm"), "Dish1", times=1, waves=[("FRET", False)])
    with pytest.raises(micro_reader.UnsupportedFormatError, match="index file of a metamorph set"):
        _open(nd, independent_files=True)
    _, files = write_acquisition(str(tmp_path / "acq"), frames=1, channels=("DAPI",))
    with pytest.raises(micro_reader.UnsupportedFormatError, match="independent_files"):
        _open(files[0], independent_files=True)        # metadata.txt
    with pytest.raises(micro_reader.UnsupportedFormatError, match="not a folder"):
        _open(str(tmp_path / "acq"), independent_files=True)


def test_a_later_file_of_a_micro_manager_stack_is_refused(tmp_path):
    names = ["run_MMStack_Pos0.ome.tif", "run_MMStack_Pos0_1.ome.tif"]
    for name in names:
        tifffile.imwrite(tmp_path / name, np.zeros((4, 5), np.uint8))
    with pytest.raises(micro_reader.UnsupportedFormatError, match="no image of its own"):
        _open(str(tmp_path / names[1]), independent_files=True)
