"""The port's generated dispatch table."""
import os
import sys
import tempfile
import unittest

sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "tools"),
                os.path.join(os.path.dirname(__file__), "..")]

import port  # noqa: E402


class TestDispatch(unittest.TestCase):
    def test_translated_functions_are_found(self):
        folder = tempfile.mkdtemp()
        with open(os.path.join(folder, "lifted_000.cpp"), "w") as handle:
            handle.write("void F_00100010(lifted::Context& c) {\n}\n"
                         "void F_00100008(lifted::Context& c) {\n}\n"
                         "/* void F_00100020(lifted::Context& c) { in a comment */\n")
        self.assertEqual(port.translated_functions(folder), [0x100008, 0x100010])

    def test_table_is_sorted_and_names_what_has_no_translation(self):
        text = port.dispatch_source([0x100010, 0x100008], {0x100008: "_start"}, [0x100004],
                                    {0x100008: 528})
        rows = [line.strip() for line in text.splitlines() if line.strip().startswith("{0x")]
        self.assertEqual(rows, ['{0x00100004u, nullptr, nullptr, 0u},',
                                '{0x00100008u, F_00100008, "_start", 528u},',
                                '{0x00100010u, F_00100010, nullptr, 0u},'])
        self.assertIn("kGuestFunctionCount = 3;", text)
        self.assertIn("void F_00100008(lifted::Context& c);", text)

    def test_setting_defaults_follow_the_table(self):
        # consolidation A.18: game.json's setting_defaults built in; none still gives the (empty) table main.cpp needs
        text = port.dispatch_source([0x100008], {}, (), None, {"feedback": "fast", "alpha_test": "fast"})
        self.assertIn('kGameSettingDefaults[] = {\n    "alpha_test", "fast",\n    "feedback", "fast",\n    nullptr};',
                      text)
        self.assertIn("kGameSettingDefaults[] = {\n    nullptr};", port.dispatch_source([0x100008], {}))

    def test_clip_latency_follows_the_table(self):
        # P 2026-12-19: game.json vu_clip_latency for main.cpp's SetVuClipLatency; 4 where the game sets none
        self.assertIn("extern const int kGameVuClipLatency = 4;", port.dispatch_source([0x100008], {}))
        self.assertIn("extern const int kGameVuClipLatency = 2;",
                      port.dispatch_source([0x100008], {}, (), None, None, 2))

    def test_no_function_hides_a_module_it_calls(self):
        # 2026-12-14: generate() had a local `copies` below its call of the ps2decomp.copies module - every game's
        # build stopped with UnboundLocalError, and no test runs generate (it needs a lifted game). A local of a
        # module's name in any of port.py's functions is refused here.
        import types
        modules = {name for name, value in vars(port).items() if isinstance(value, types.ModuleType)}
        for name, value in vars(port).items():
            if isinstance(value, types.FunctionType) and value.__module__ == port.__name__:
                hidden = modules & set(value.__code__.co_varnames)
                self.assertFalse(hidden, "%s() has a local named as the module %s" % (name, sorted(hidden)))


class TestSettingDefaults(unittest.TestCase):
    def test_game_json_values_become_text_and_bad_ones_are_refused(self):
        from ps2decomp import game as game_module
        self.assertEqual(game_module._setting_defaults({"vif1_split": False, "fast_loading": True, "n": 2}),
                         {"vif1_split": "0", "fast_loading": "1", "n": "2"})
        for bad in ({"a": 'x"y'}, {"": "1"}, {"a": [1]}, ["alpha_test"]):
            with self.assertRaises(ValueError):
                game_module._setting_defaults(bad)


if __name__ == "__main__":
    unittest.main()
