"""Tests for a game's logic-rate sites held once in game.json (consolidation A.2).

game.json "logic_rate" gives the lifter its immediates (game.py) and the port its C++ table
(tools/logic_rate_sites.py). Both God of War ports' tables of 2026-12-14 are the fixtures
(host/tests/logic_rate/<game>/game.json): the .inc files beside them are what the host test compiles and checks
against the hand-written tables, so here they must be exactly what the tool makes today.
"""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

from ps2decomp import game, logic_rate  # noqa: E402
import logic_rate_sites  # noqa: E402

FIXTURES = os.path.join(ROOT, "host", "tests", "logic_rate")


def read(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read().replace("\r\n", "\n")


class GeneratedTables(unittest.TestCase):
    def test_both_fixtures_regenerate_exactly(self):
        for name, sites, words in (("gow2", 28, 3), ("gow1", 30, 4)):
            text = logic_rate_sites.render(os.path.join(FIXTURES, name))
            self.assertEqual(text, read(os.path.join(FIXTURES, name + ".inc")), name)
            self.assertIn("kLogicRateSpec = {kLogicRateSites, %d, kLogicRateWords, %d};" % (sites, words), text)

    def test_site_forms(self):
        self.assertEqual(logic_rate.site_cpp({"at": 0x1B8C00, "site": "rate_hi", "fraction": 0.11,
                                              "what": "lui 50.11"}),
                         'RateHi("0x1B8C00 lui 50.11", 0.11)')
        self.assertEqual(logic_rate.site_cpp({"at": 0x1B8C14, "site": "values", "at60": None, "at120": 0x3852,
                                              "what": "ori 0x70A4"}),
                         'Values(kKeep, 0x3852, "0x1B8C14 ori 0x70A4")')
        self.assertEqual(logic_rate.site_cpp({"at": 0x21B084, "site": "keep", "what": 'say "x"'}),
                         'Keep("0x21B084 say \\"x\\"")')

    def test_no_words(self):
        text = logic_rate.table_cpp({"sites": [{"at": "0x100", "site": "rate_int"}]}, "game.json")
        self.assertIn("kLogicRateSpec = {kLogicRateSites, 1, nullptr, 0};", text)
        self.assertNotIn("kLogicRateWords", text)


class Checks(unittest.TestCase):
    def test_wrong_entries_refused(self):
        for block, word in (({"sites": [{"at": "0x100", "site": "rate"}]}, "unknown kind"),
                            ({"sites": [{"site": "rate_int"}]}, "no \"at\""),
                            ({"sites": [{"at": "0x100", "site": "rate_lo"}]}, "fraction"),
                            ({"sites": [{"at": "0x100", "site": "values", "at60": 1}]}, "at120"),
                            ({"sites": [{"at": "0x100", "site": "keep"}, {"at": 256, "site": "keep"}]}, "twice"),
                            ({"words": [{"at": "0x100", "word": "fps"}]}, "rate or recip")):
            with self.assertRaises(ValueError) as caught:
                logic_rate.parse(block)
            self.assertIn(word, str(caught.exception))

    def test_immediates_from_the_sites(self):
        block = {"sites": [{"at": "0x200", "site": "rate_int"}, {"at": "0x100", "site": "keep"}]}
        self.assertEqual(logic_rate.immediates(block, []), [0x200, 0x100])
        self.assertEqual(logic_rate.immediates(block, [0x200, 0x100, 0x300]), [0x200, 0x100, 0x300])
        self.assertEqual(logic_rate.immediates(block, [0x300]), [0x200, 0x100, 0x300])
        with self.assertRaises(ValueError):
            logic_rate.immediates(block, [0x100, 0x200])        # the sites in another order: k would move


class GameJson(unittest.TestCase):
    def test_game_loads_the_block(self):
        loaded = game.load(os.path.join(FIXTURES, "gow2"))
        self.assertEqual(len(loaded.immediates), 28)
        self.assertEqual(loaded.immediates[0], 0x00186CC4)
        self.assertEqual(len(loaded.logic_rate["sites"]), 28)

    def test_game_without_immediates_takes_the_sites(self):
        with tempfile.TemporaryDirectory() as folder:
            values = json.loads(read(os.path.join(FIXTURES, "gow1", "game.json")))
            del values["immediates"]
            with open(os.path.join(folder, "game.json"), "w", encoding="utf-8") as handle:
                json.dump(values, handle)
            loaded = game.load(folder)
            self.assertEqual(len(loaded.immediates), 30)
            self.assertEqual(loaded.immediates[-1], 0x0017D9B4)


class Tool(unittest.TestCase):
    def run_tool(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = logic_rate_sites.main(list(args))
        return code, out.getvalue()

    def test_write_then_check(self):
        with tempfile.TemporaryDirectory() as folder:
            shutil.copy(os.path.join(FIXTURES, "gow1", "game.json"), folder)
            os.makedirs(os.path.join(folder, "port"))
            code, text = self.run_tool("--game", folder, "--check")
            self.assertEqual(code, 1)
            self.assertIn("missing", text)
            self.assertEqual(self.run_tool("--game", folder)[0], 0)
            self.assertEqual(self.run_tool("--game", folder, "--check")[0], 0)
            target = os.path.join(folder, "port", "logic_rate_sites.inc")
            with open(target, "a", encoding="utf-8") as handle:
                handle.write("// edited by hand\n")
            code, text = self.run_tool("--game", folder, "--check")
            self.assertEqual(code, 1)
            self.assertIn("differs", text)

    def test_game_without_block(self):
        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, "game.json"), "w", encoding="utf-8") as handle:
                json.dump({"executable": "X"}, handle)
            code, text = self.run_tool("--game", folder)
            self.assertEqual(code, 1)
            self.assertIn("no \"logic_rate\"", text)


if __name__ == "__main__":
    unittest.main()
