"""The test CHDs of tests/chd_writer.py read back to the image they were written from.

In Python: chd_writer.read_iso, chd2iso.c's rules for an uncompressed CHD. The toolkit's own readers (disc.cpp,
launcher.c, tools/chd2iso) are C/C++ on libchdr: test_chd2iso_program runs a built tools/chd2iso on the same
files when PS2_CHD2ISO names its program, and is skipped without one."""

import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chd_writer  # noqa: E402


def image(sectors=43):
    """An ISO-like image: every sector its own bytes, the volume descriptor at sector 16; 43 = no full last hunk."""
    data = bytearray()
    for index in range(sectors):
        data += struct.pack("<I", index) + bytes((index * 7 + at) & 0xFF for at in range(chd_writer.SECTOR - 4))
    if sectors > 16:
        data[16 * 2048:16 * 2048 + 6] = b"\x01CD001"
    return bytes(data)


@pytest.mark.parametrize("kind,unit", [("dvd", 2048), ("cd", 2448), ("cd-raw", 2448)])
def test_header_is_what_libchdr_reads(kind, unit):
    iso = image()
    chd = chd_writer.chd_bytes(iso, kind)
    head = chd_writer.header(chd)
    assert head["compression"] == (0, 0, 0, 0)               # uncompressed: 4-byte map entries, a hunk's number
    assert head["unitbytes"] == unit and head["hunkbytes"] == 8 * unit
    assert head["logicalbytes"] == 43 * unit                 # the readers' sector count: logicalbytes / unitbytes
    assert head["mapoffset"] == 124
    hunks = 6
    entries = struct.unpack_from(">%dI" % hunks, chd, head["mapoffset"])
    assert head["metaoffset"] == 124 + 4 * hunks
    assert entries == tuple(range(entries[0], entries[0] + hunks))
    assert entries[0] * head["hunkbytes"] >= head["metaoffset"] + 16      # the data after the metadata
    assert len(chd) == (entries[0] + hunks) * head["hunkbytes"]          # every hunk whole (libchdr reads whole ones)
    tag, flags_length = struct.unpack_from(">4sI", chd, head["metaoffset"])
    assert tag == (b"DVD " if kind == "dvd" else b"CHT2") and flags_length >> 24 == 1
    text = chd[head["metaoffset"] + 16:head["metaoffset"] + 16 + (flags_length & 0xFFFFFF)]
    if kind != "dvd":
        assert text.startswith(b"TRACK:1 TYPE:%s SUBTYPE:NONE FRAMES:43 " % (b"MODE1" if kind == "cd" else b"MODE1_RAW"))


@pytest.mark.parametrize("kind", chd_writer.KINDS)
def test_reads_back_to_the_image(kind):
    iso = image()
    assert chd_writer.read_iso(chd_writer.chd_bytes(iso, kind)) == iso


def test_cooked_cd_has_the_data_at_the_units_start():
    iso = image()
    chd = chd_writer.chd_bytes(iso, "cd")
    head = chd_writer.header(chd)
    first = struct.unpack_from(">I", chd, head["mapoffset"])[0] * head["hunkbytes"]
    for sector in (0, 16, 42):
        unit = chd[first + sector * 2448:first + (sector + 1) * 2448]
        assert unit[:2048] == iso[sector * 2048:(sector + 1) * 2048] and not any(unit[2048:])
    # disc.cpp tells cooked from raw by sector 16's frame: no sync there.
    assert chd[first + 16 * 2448:first + 16 * 2448 + 12] != chd_writer.SYNC


def test_raw_cd_has_sync_header_and_the_data_at_16():
    iso = image()
    chd = chd_writer.chd_bytes(iso, "cd-raw")
    head = chd_writer.header(chd)
    first = struct.unpack_from(">I", chd, head["mapoffset"])[0] * head["hunkbytes"]
    unit = chd[first + 16 * 2448:first + 17 * 2448]
    assert unit[:12] == chd_writer.SYNC and unit[12:16] == bytes((0x00, 0x02, 0x16, 1))    # 00:02:16, mode 1
    assert unit[16:16 + 2048] == iso[16 * 2048:17 * 2048] and not any(unit[16 + 2048:])


def test_an_image_of_no_whole_sector_is_padded():
    iso = image(3)[:-100]
    for kind in chd_writer.KINDS:
        assert chd_writer.read_iso(chd_writer.chd_bytes(iso, kind)) == iso + bytes(100)


def test_the_program_writes_the_same_file(tmp_path, capsys):
    iso = image()
    (tmp_path / "t.iso").write_bytes(iso)
    assert chd_writer.main([str(tmp_path / "t.iso"), str(tmp_path / "t.chd"), "--kind", "cd"]) == 0
    assert (tmp_path / "t.chd").read_bytes() == chd_writer.chd_bytes(iso, "cd")
    assert "cd, 6 hunks" in capsys.readouterr().out


def test_no_chd_and_compressed_are_refused():
    with pytest.raises(ValueError):
        chd_writer.read_iso(b"not a CHD at all")
    chd = bytearray(chd_writer.chd_bytes(image(8)))
    chd[16:20] = b"zstd"
    with pytest.raises(ValueError):
        chd_writer.read_iso(bytes(chd))
    with pytest.raises(ValueError):
        chd_writer.chd_bytes(b"", "gd")


@pytest.mark.skipif(not os.environ.get("PS2_CHD2ISO"), reason="PS2_CHD2ISO: a built tools/chd2iso program")
@pytest.mark.parametrize("kind", chd_writer.KINDS)
def test_chd2iso_program(tmp_path, kind):
    iso = image()
    (tmp_path / "t.chd").write_bytes(chd_writer.chd_bytes(iso, kind))
    done = subprocess.run([os.environ["PS2_CHD2ISO"], str(tmp_path / "t.chd"), str(tmp_path / "t.iso")],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "t.iso").read_bytes() == iso
    assert not (tmp_path / "t.iso.progress").exists()
