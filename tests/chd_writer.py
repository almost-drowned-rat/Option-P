#!/usr/bin/env python3
"""Test CHDs written from an .iso, for checking the CHD path of the engine (host/src/disc.cpp), the launcher
(launcher.c chd_job) and tools/chd2iso - without chdman, and small enough to make in a test.

CHD v5 with uncompressed hunks (no codec: libchdr reads them as they lie), 8 units a hunk. A player's CHD comes
from chdman, compressed - that is libchdr's codecs, not ours; what ours decide is which bytes of a unit are the
sector's, and the three kinds here are the three cases of that:

  dvd      unit 2048, the "DVD " metadata chdman createdvd writes: a unit is the sector.
  cd       unit 2448 (2352 of a raw sector + 96 subcode) with COOKED sectors: the 2048 data bytes at offset 0 of
           each unit, no sync, the rest zero (CHD TYPE:MODE1). God of War II's EU install case (2026-12-06): read
           as raw, every sector was 16 bytes off.
  cd-raw   unit 2448 with raw MODE1 sectors: 12 bytes of sync, a 4-byte header (minute, second, frame in BCD,
           mode 1), the 2048 data bytes at 16, EDC/ECC left zero (no reader of ours checks them).

    python engine/tests/chd_writer.py <image.iso> <out.chd> [--kind dvd|cd|cd-raw]

In a test: chd_writer.chd_bytes(iso, "cd"), and chd_writer.read_iso(chd) - the sectors back, by chd2iso.c's rules
in Python (uncompressed v5 only): the toolkit's CHD readers are C/C++ on libchdr, with no Python entry point. An
image whose length is no multiple of 2048 is padded with zeros to the next sector.
(ZOE's tools/m10/make_test_chd.py, with the CD kinds added.)
"""

from __future__ import annotations

import argparse
import io
import os
import struct
import sys

SECTOR = 2048
RAW_SECTOR = 2352
CD_FRAME = 2448                                             # libchdr's CD_FRAME_SIZE: a raw sector + 96 subcode
UNITS_PER_HUNK = 8
HEADER = 124
SYNC = b"\0" + b"\xff" * 10 + b"\0"
KINDS = ("dvd", "cd", "cd-raw")


def _bcd(value: int) -> int:
    return (value // 10) << 4 | value % 10


def _unit(kind: str, index: int, data: bytes) -> bytes:
    """One sector's 2048 bytes as the kind's unit."""
    if kind == "dvd":
        return data
    if kind == "cd":
        return data + bytes(CD_FRAME - SECTOR)
    frame = index + 150                                     # a CD's first sector is at 00:02:00
    head = SYNC + bytes((_bcd(frame // 75 // 60), _bcd(frame // 75 % 60), _bcd(frame % 75), 1))
    return head + data + bytes(CD_FRAME - len(head) - SECTOR)


def write_chd(source, size: int, out, kind: str = "dvd") -> int:
    """The image read from `source` (size bytes) written to `out` as a CHD; the number of hunks."""
    if kind not in KINDS:
        raise ValueError("kind %r: one of %s" % (kind, ", ".join(KINDS)))
    unit = SECTOR if kind == "dvd" else CD_FRAME
    hunk = UNITS_PER_HUNK * unit
    sectors = (size + SECTOR - 1) // SECTOR
    hunks = (sectors + UNITS_PER_HUNK - 1) // UNITS_PER_HUNK
    if kind == "dvd":
        tag, text = b"DVD ", b"\0"                          # empty text, as chdman's
    else:
        mode = "MODE1" if kind == "cd" else "MODE1_RAW"
        tag = b"CHT2"
        text = ("TRACK:1 TYPE:%s SUBTYPE:NONE FRAMES:%d PREGAP:0 PGTYPE:MODE1 PGSUB:NONE POSTGAP:0"
                % (mode, sectors)).encode("ascii") + b"\0"
    map_at = HEADER
    meta_at = map_at + 4 * hunks
    meta = tag + struct.pack(">I", (1 << 24) | len(text)) + struct.pack(">Q", 0) + text
    data_at = (meta_at + len(meta) + hunk - 1) // hunk * hunk   # an uncompressed map entry counts in hunks
    header = (b"MComprHD" + struct.pack(">II", HEADER, 5) + struct.pack(">IIII", 0, 0, 0, 0)
              + struct.pack(">QQQ", sectors * unit, map_at, meta_at) + struct.pack(">II", hunk, unit) + bytes(60))
    assert len(header) == HEADER
    out.write(header)
    out.write(b"".join(struct.pack(">I", data_at // hunk + i) for i in range(hunks)))
    out.write(meta)
    out.write(bytes(data_at - meta_at - len(meta)))
    for index in range(hunks * UNITS_PER_HUNK):             # the last hunk filled with empty sectors
        data = source.read(SECTOR) if index < sectors else b""
        out.write(_unit(kind, index, data + bytes(SECTOR - len(data))))
    return hunks


def chd_bytes(iso: bytes, kind: str = "dvd") -> bytes:
    """An image's bytes as a CHD's."""
    out = io.BytesIO()
    write_chd(io.BytesIO(iso), len(iso), out, kind)
    return out.getvalue()


def header(chd: bytes) -> dict:
    """A v5 header's fields, as libchdr's header_read takes them."""
    if chd[:8] != b"MComprHD":
        raise ValueError("no CHD")
    length, version = struct.unpack_from(">II", chd, 8)
    if version != 5 or length != HEADER:
        raise ValueError("CHD version %d: only v5 is read here" % version)
    logical, map_at, meta_at = struct.unpack_from(">QQQ", chd, 32)
    hunk, unit = struct.unpack_from(">II", chd, 56)
    return {"compression": struct.unpack_from(">IIII", chd, 16), "logicalbytes": logical, "mapoffset": map_at,
            "metaoffset": meta_at, "hunkbytes": hunk, "unitbytes": unit}


def read_iso(chd: bytes) -> bytes:
    """A disc CHD's sectors as the .iso, by tools/chd2iso/chd2iso.c's rules (uncompressed v5 only).

    Unit 2048: the unit. Unit 2448: from the first sector - with a sync its data lie at 16 (mode 1) or 24
    (mode 2 form 1), without one (cooked) at 0."""
    h = header(chd)
    if any(h["compression"]):
        raise ValueError("a compressed CHD: libchdr's work, not read here")
    hunk, unit = h["hunkbytes"], h["unitbytes"]
    if not hunk or hunk % unit or unit not in (SECTOR, CD_FRAME):
        raise ValueError("no disc CHD (unit %d bytes)" % unit)
    units = hunk // unit
    data_at = 0
    out = bytearray()
    for at in range(h["logicalbytes"] // unit):
        start = struct.unpack_from(">I", chd, h["mapoffset"] + 4 * (at // units))[0] * hunk + (at % units) * unit
        sector = chd[start:start + unit]
        if len(sector) != unit:
            raise ValueError("sector %d unreadable" % at)
        if unit == CD_FRAME:
            if at == 0:
                data_at = 0 if sector[:12] != SYNC else 24 if sector[15] == 2 else 16
            sector = sector[data_at:]
        out += sector[:SECTOR]
    return bytes(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("iso")
    parser.add_argument("chd")
    parser.add_argument("--kind", choices=KINDS, default="dvd")
    args = parser.parse_args(argv)
    size = os.path.getsize(args.iso)
    with open(args.iso, "rb") as source, open(args.chd, "wb") as out:
        hunks = write_chd(source, size, out, args.kind)
    print("%s: %s, %d hunks, %d bytes of image" % (args.chd, args.kind, hunks, size))
    return 0


if __name__ == "__main__":
    sys.exit(main())
