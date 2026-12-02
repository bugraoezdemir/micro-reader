"""A file the Rust model refuses is refused as the Python reader refuses it: the same
exception class and the same message (Workplan WP20 ports; the Rust error's kind word,
"malformed: " / "unsupported: ", is not part of the message)."""
from __future__ import annotations

import struct

import pytest

import micro_reader

core = pytest.importorskip("micro_reader_core")


def _mrc_truncated(folder):
    head = bytearray(1024)
    struct.pack_into("<4i", head, 0, 64, 64, 4, 1)
    head[208:212], head[212] = b"MAP ", 0x44
    path = folder / "cut.mrc"
    path.write_bytes(bytes(head) + b"\0" * 100)
    return path


def _dv_complex_int(folder):
    head = bytearray(1024)
    struct.pack_into("<4i", head, 0, 8, 8, 1, 3)
    head[96:98] = b"\xa0\xc0"
    path = folder / "c.dv"
    path.write_bytes(bytes(head) + b"\0" * 512)
    return path


def _klb_version(folder):
    head = bytearray(319)
    head[0] = 3
    path = folder / "v.klb"
    path.write_bytes(bytes(head))
    return path


def _ics_layout(folder):
    path = folder / "bad.ics"
    path.write_bytes(b"\t\nics_version\t1.0\nlayout\torder\tbits\tx\ty\nlayout\tsizes\t16\t4\nend\n")
    (folder / "bad.ids").write_bytes(b"\0" * 32)
    return path


CASES = {"MRC": _mrc_truncated, "DV": _dv_complex_int, "KLB": _klb_version, "ICS": _ics_layout}


@pytest.mark.parametrize("compression", [1, 2])
def test_klb_block_of_another_size_is_refused_alike(tmp_path, monkeypatch, compression):
    """A KLB block that decodes to fewer or more bytes than its shape holds (the block is
    read and inflated in Rust on the Rust route)."""
    import bz2
    import zlib
    pack = {1: bz2.compress, 2: zlib.compress}[compression]
    refused = {}
    for stored, name in ((b"\1\2\3", "short"), (b"\1\2\3\4\5", "long")):
        block = pack(stored)
        head = struct.pack("<B5I5fBB256s5I", 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, compression, b"",
                           2, 2, 1, 1, 1)
        path = tmp_path / f"{name}{compression}.klb"
        path.write_bytes(head + struct.pack("<Q", len(block)) + block)
        for route in ("python", "rust"):
            monkeypatch.setenv("MICRO_READER_KLB", route)
            with micro_reader.open(str(path)) as f, pytest.raises(Exception) as info:
                f.images[0][...]
            refused[name, route] = (type(info.value), str(info.value))
        assert refused[name, "rust"] == refused[name, "python"]
        assert "decodes to" in refused[name, "rust"][1]


@pytest.mark.parametrize("switch", sorted(CASES))
def test_refused_alike(tmp_path, monkeypatch, switch):
    path = CASES[switch](tmp_path)
    refused = {}
    for route in ("python", "rust"):
        monkeypatch.setenv(f"MICRO_READER_{switch}", route)
        with pytest.raises(Exception) as info:
            micro_reader.open(str(path))
        refused[route] = (type(info.value), str(info.value))
    assert refused["rust"] == refused["python"]
    assert not refused["rust"][1].startswith(("malformed", "unsupported"))
