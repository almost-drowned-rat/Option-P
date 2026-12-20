"""Tests for ps2decomp/sm_container.py: both GODOFWAR.TOC layouts, hand-built so each field's place is visible -
God of War II's count + 36-byte entries with copies in a location table (PART2 past 10,000,000), God of War's
24-byte records {name[12], part, size, sector} ending at a zero name."""

import os
import struct
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT]

from ps2decomp import sm_container as smc  # noqa: E402


def gow2_toc(entries):
    """entries: (name, size, [locations])."""
    head, locations = b"", []
    for name, size, locs in entries:
        head += struct.pack("<24sIII", name.encode(), size, len(locs), len(locations))
        locations += locs
    return struct.pack("<I", len(entries)) + head + b"".join(struct.pack("<I", x) for x in locations)


def gow_toc(records, padding=12):
    """records: (name, part, size, sector)."""
    return b"".join(struct.pack("<12sIII", n.encode(), p, s, sec) for n, p, s, sec in records) + bytes(padding)


class Gow2Test(unittest.TestCase):
    def test_copies_and_parts(self):
        data = gow2_toc([("BOOT.WAD", 5000, [100]),
                         ("V_KRATOS.VAG", 4096, [200, 10_000_050]),
                         ("EMPTY.BIN", 0, [])])
        e = smc.parse(data, smc.GOW2)
        self.assertEqual([x.name for x in e], ["BOOT.WAD", "V_KRATOS.VAG", "EMPTY.BIN"])
        self.assertEqual(e[0].copies, [(0, 100)])
        self.assertEqual(e[1].copies, [(0, 200), (1, 50)], "the second copy on PART2 (layer 1)")
        self.assertEqual(e[0].sectors(), 3)
        self.assertEqual(e[2].copies, [])

    def test_speech_runs_as_the_port_made_them(self):
        # The port's SetSpeechSectors: PART1.PAK's LSN + L, or (L - 10,000,000) + 2,081,163.
        data = gow2_toc([("A.VAG", 2049, [10, 10_000_007]), ("B.WAD", 10, [20]), ("C.VP3", 1, [30])])
        speech = lambda n: n.rsplit(".", 1)[-1] in ("VAG", "VP3")
        runs = smc.sector_runs(smc.parse(data, smc.GOW2), speech, (1000, 2_081_163))
        self.assertEqual(runs, [(1010, 1012), (2_081_170, 2_081_172), (1030, 1031)])

    def test_bad_tables(self):
        with self.assertRaises(ValueError):
            smc.parse(struct.pack("<I", 5), smc.GOW2)
        bad = struct.pack("<I", 1) + struct.pack("<24sIII", b"X", 1, 2, 7)      # locations past the end
        with self.assertRaises(ValueError):
            smc.parse(bad, smc.GOW2)


class GowTest(unittest.TestCase):
    def test_records_parts_and_the_end(self):
        data = gow_toc([("R_SAVEPT.WAD", 0, 3000, 40),        # a 12-character name: no terminator
                        ("R_SAVEPT.WAD", 1, 3000, 9),         # the same file on PART2
                        ("MOVIE.PSS", 0, 2048, 77)])
        e = smc.parse(data, smc.GOW)
        self.assertEqual([(x.name, x.size, x.copies) for x in e],
                         [("R_SAVEPT.WAD", 3000, [(0, 40)]), ("R_SAVEPT.WAD", 3000, [(1, 9)]),
                          ("MOVIE.PSS", 2048, [(0, 77)])])
        self.assertEqual(smc.lsn(e[1].copies[0], (500, 9000)), 9009, "PART2's start + its sector")

    def test_find_first_and_case(self):
        e = smc.parse(gow_toc([("A.WAD", 1, 5, 1), ("A.WAD", 0, 5, 2)]), smc.GOW)
        self.assertEqual(smc.find(e, "a.wad").copies, [(1, 1)])
        self.assertIsNone(smc.find(e, "B.WAD"))

    def test_no_padding_and_bad_part(self):
        self.assertEqual(len(smc.parse(gow_toc([("X.BIN", 0, 1, 1)], padding=0), smc.GOW)), 1)
        with self.assertRaises(ValueError):
            smc.parse(gow_toc([("X.BIN", 2, 1, 1)]), smc.GOW)

    def test_unknown_layout(self):
        with self.assertRaises(ValueError):
            smc.parse(b"", "gow3")


if __name__ == "__main__":
    unittest.main()
