"""Tests for tools/rate_sites.py: a PAL game's logic-rate sites found against its NTSC executable (A.2).

Synthetic code (words() replaced): unique filler around each site, an instruction inserted in the PAL code so the
alignment must move, every pair kind, a low half, a 50.0 both games hold (no site) and a site in code the two do
not share (unaligned). On the real God of War pair the tool finds all 30 of its port's sites (checked 2026-12-14,
see the tool's head).
"""

import contextlib
import io
import json
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

import rate_sites  # noqa: E402

BASE = 0x00100000


def lui(rt, imm): return (15 << 26) | (rt << 16) | imm
def ori(rt, imm): return (13 << 26) | (rt << 21) | (rt << 16) | imm
def addiu(rt, imm): return (9 << 26) | (rt << 16) | imm
def filler(n): return 0x00000025 | (n << 11)          # "or $n, $0, $0"-like words, all different


def block(seed, *middle):
    """Eight unique words, the site(s), eight more: a window either side to align on."""
    return [filler(seed * 32 + k) for k in range(8)] + list(middle) + [filler(seed * 32 + 16 + k) for k in range(8)]


def code(ntsc: bool):
    v = (lambda n, p: n) if ntsc else (lambda n, p: p)
    words = []
    words += block(1, addiu(4, v(60, 50)))                          # rate_int
    words += block(2, lui(5, v(0x4270, 0x4248)))                    # rate_hi 60.0 / 50.0
    if not ntsc:
        words += [filler(900)]                                      # PAL has one more word: the offset moves
    words += block(3, lui(6, v(0x3C88, 0x3CA3)))                    # recip_hi 1/60 / 1/50
    words += block(4, lui(7, v(0x3991, 0x39D1)), ori(7, v(0xA2B4, 0x1B71)))   # recip_sq_hi + its low half
    words += block(5, lui(8, v(0x42C0, 0x42E6)), ori(8, v(0x3333, 0x6666)))   # timer0_hi + low half
    words += block(6, lui(9, 0x4248))                               # 50.0 in both: no site
    words += block(7, ori(10, v(9610, 11520)))                      # rate_int (ori 11520 -> 9610)
    if not ntsc:
        words += [filler(950), lui(11, 0x4248), filler(951)]        # PAL-only code with a 50.0: unaligned
    return words


class Diff(unittest.TestCase):
    def setUp(self):
        self.saved = rate_sites.words
        rate_sites.words = lambda path: (BASE, code(path == "ntsc"))

    def tearDown(self):
        rate_sites.words = self.saved

    def test_every_kind_found(self):
        sites = rate_sites.diff("ntsc", "pal")
        kinds = [(s["kind"], s["op"], s["ntsc"] is None) for s in sites]
        self.assertEqual(kinds, [
            ("rate_int", "addiu", False), ("rate_hi", "lui", False), ("recip_hi", "lui", False),
            ("recip_sq_hi", "lui", False), ("recip_sq_lo", "ori", False),
            ("timer0_hi", "lui", False), ("timer0_lo", "ori", False),
            ("rate_int", "ori", False), ("rate_hi", "lui", True)])
        self.assertEqual(sites[0]["pal_value"], 50)
        self.assertEqual(sites[0]["ntsc_value"], 60)
        # The alignment moved by one word after the PAL-only filler: the 1/50 site's NTSC address is one lower.
        self.assertEqual(sites[2]["pal"] - sites[2]["ntsc"], 4)

    def test_draft_and_lines(self):
        draft = rate_sites.draft(rate_sites.diff("ntsc", "pal"))
        self.assertEqual(len(draft["sites"]), 9)
        self.assertEqual(draft["words"], [])
        self.assertTrue(draft["sites"][-1]["what"].endswith("(unaligned: check)"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(rate_sites.main(["diff", "ntsc", "pal"]), 0)
        text = out.getvalue()
        self.assertIn("lui 50 -> 60", text)
        self.assertIn("unaligned", text)
        self.assertIn("9 sites", text)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rate_sites.main(["diff", "ntsc", "pal", "--json"])
        self.assertEqual(len(json.loads(out.getvalue())["logic_rate"]["sites"]), 9)

    def test_scan(self):
        found = rate_sites.scan("pal")
        self.assertEqual(len(found["lui 50.x"]), 3)
        self.assertEqual(len(found["lui 115.2 Timer0/100 PAL"]), 1)
        self.assertEqual(len(found["ori 11520"]), 1)


if __name__ == "__main__":
    unittest.main()
