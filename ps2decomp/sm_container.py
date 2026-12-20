"""Sony Santa Monica's disc container: GODOFWAR.TOC naming the files inside PART1.PAK / PART2.PAK (God of War,
God of War II). One reader for both games' tables (consolidation C.3 / G19: gow2's toc.py + gowdisc.py and gow1's
toc.py + toc_gow1.py each read it themselves); the host's copy is host/include/ps2host/sm_container.h.

Two layouts:

  God of War II (GOW2): u32 count, then `count` 36-byte entries
      char name[24]; u32 size; u32 copies; u32 index
  and after them a u32 location per copy: entry i's copies are locations[index .. index + copies). A location
  below 10,000,000 is a sector of PART1.PAK, else (location - 10,000,000) a sector of PART2 (layer 1, as SMPD maps
  it; gowdisc.py, the port's SetSpeechSectors).

  God of War (GOW): no count; 24-byte entries up to the first whose name starts with a zero byte
      char name[12]; u32 part; u32 size; u32 sector
  part 0 = PART1.PAK, 1 = PART2.PAK (decoded from SCES_531.33's disc, P 2026-12-13, toc_gow1.py). A name stored
  several times (R_SAVEPT.WAD 7x) is the same file in several places: one entry per record, as the disc has them.

Entries keep the table's order; every copy is (part, sector), the sector counted from that part's PAK start.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

GOW2 = "gow2"
GOW = "gow"
PART2_BASE = 10_000_000          # God of War II: a location at or past it lies in PART2


@dataclass
class Entry:
    name: str
    size: int
    copies: list = field(default_factory=list)        # [(part, sector), ...]

    def sectors(self) -> int:
        return (self.size + 2047) // 2048


def parse(data: bytes, layout: str) -> list:
    """The table's entries (Entry), in order. ValueError where the bytes are not the layout's."""
    if layout == GOW2:
        if len(data) < 4:
            raise ValueError("a God of War II TOC starts with its count")
        (count,) = struct.unpack_from("<I", data, 0)
        table = 4 + 36 * count
        if table > len(data):
            raise ValueError("%d entries of 36 bytes do not fit in %d bytes" % (count, len(data)))
        out = []
        for i in range(count):
            name, size, copies, index = struct.unpack_from("<24sIII", data, 4 + 36 * i)
            if table + 4 * (index + copies) > len(data):
                raise ValueError("entry %d's locations run past the table" % i)
            entry = Entry(name.split(b"\0")[0].decode("latin1"), size)
            for k in range(copies):
                (location,) = struct.unpack_from("<I", data, table + 4 * (index + k))
                entry.copies.append((0, location) if location < PART2_BASE else (1, location - PART2_BASE))
            out.append(entry)
        return out
    if layout == GOW:
        out = []
        for at in range(0, len(data) - 23, 24):
            if data[at] == 0:
                break
            name, part, size, sector = struct.unpack_from("<12sIII", data, at)
            if part > 1:
                raise ValueError("record %d: part %d (God of War has PART1 and PART2)" % (at // 24, part))
            out.append(Entry(name.split(b"\0")[0].decode("latin1"), size, [(part, sector)]))
        return out
    raise ValueError("no layout %r (gow2, gow)" % layout)


def find(entries: list, name: str) -> Entry | None:
    """The first entry of that name (case ignored)."""
    want = name.upper()
    for entry in entries:
        if entry.name.upper() == want:
            return entry
    return None


def lsn(copy: tuple, part_lsns: tuple) -> int:
    """A copy's absolute sector: its part's PAK start (part_lsns[part]) + its sector."""
    part, sector = copy
    return part_lsns[part] + sector


def sector_runs(entries: list, wanted, part_lsns: tuple) -> list:
    """[first, end) absolute sectors of every copy of every entry `wanted(name)` accepts (God of War II's speech:
    the .VAG / .VA1-5 / .VP1-5 files, VOICE VOLUME)."""
    runs = []
    for entry in entries:
        if wanted(entry.name):
            for copy in entry.copies:
                first = lsn(copy, part_lsns)
                runs.append((first, first + entry.sectors()))
    return runs
