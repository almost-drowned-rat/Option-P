"""Rule 10: a port's bring-up against the earlier ports' recorded numbers."""
import json
import os
import sys
import tempfile
import unittest

sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "tools")]

import compare_ports  # noqa: E402

EARLIER = [
    {"game": "a", "hours_to_gameplay": 36.0, "full_runs": 12, "lift_hours": 14.5, "functions": 100, "verified": 90,
     "port_lines": 3000, "complete": True},
    {"game": "b", "hours_to_gameplay": 5.0, "full_runs": 7, "lift_hours": 21.0, "functions": 100, "verified": 91,
     "port_lines": 5000, "complete": True},
    {"game": "c", "hours_to_gameplay": 22.5, "full_runs": 3, "lift_hours": 9.0, "functions": 100, "verified": 92,
     "port_lines": 400, "complete": False},
]


def verdicts(new):
    return {label: verdict for label, _m, _t, verdict in compare_ports.compare(new, EARLIER)}


class TestCompare(unittest.TestCase):
    def test_best_within_and_step_back(self):
        v = verdicts({"game": "d", "hours_to_gameplay": 4.0, "full_runs": 5, "lift_hours": 30.0,
                      "functions": 100, "verified": 92, "port_lines": 4000, "complete": True})
        self.assertEqual(v["hours to first gameplay"], "best so far")
        self.assertEqual(v["full-size lift runs"], "within range")
        self.assertEqual(v["lift hours"], "STEP BACK")
        self.assertEqual(v["verified share"], "best so far")          # equal to the best is no step back
        self.assertEqual(v["port lines (toolkit share)"], "within range")

    def test_equal_to_the_worst_is_within_range(self):
        v = verdicts({"game": "d", "hours_to_gameplay": 36.0, "complete": False})
        self.assertEqual(v["hours to first gameplay"], "within range")
        self.assertEqual(v["lift hours"], "-")                          # not given

    def test_port_size_only_between_complete_ports(self):
        # 3500 lines would beat the incomplete port's 400 - not compared with it.
        v = verdicts({"game": "d", "port_lines": 3500, "complete": True})
        self.assertEqual(v["port lines (toolkit share)"], "within range")
        v = verdicts({"game": "d", "port_lines": 9000, "complete": False})
        self.assertEqual(v["port lines (toolkit share)"], "not judged (port not complete)")

    def test_measure_and_record(self):
        with tempfile.TemporaryDirectory() as d:
            game = os.path.join(d, "games", "d")
            os.makedirs(os.path.join(game, "build"))
            os.makedirs(os.path.join(game, "port", "sub"))
            with open(os.path.join(game, "build", "lift_outcomes.json"), "w") as f:
                json.dump({"0x1": "verified", "0x2": "untestable: x", "0x3": "verified", "0x4": "verified"}, f)
            with open(os.path.join(game, "port", "overrides.cpp"), "w") as f:
                f.write("a\nb\nc\n")
            with open(os.path.join(game, "port", "sub", "x.h"), "w") as f:
                f.write("d\n")
            with open(os.path.join(game, "port", "notes.txt"), "w") as f:
                f.write("not code\n")
            self.assertEqual(compare_ports.measure_game(game), {"functions": 4, "verified": 3, "port_lines": 4})
            table = os.path.join(d, "table.json")
            with open(table, "w") as f:
                json.dump({"ports": list(EARLIER)}, f)
            code = compare_ports.main(["--game", game, "--hours", "50", "--table", table, "--record"])
            self.assertEqual(code, 1)                                   # 50 h: worse than every earlier port
            with open(table) as f:
                ports = json.load(f)["ports"]
            self.assertEqual(ports[-1]["game"], "d")
            self.assertEqual(ports[-1]["hours_to_gameplay"], 50)
            self.assertEqual(len(ports), 4)


if __name__ == "__main__":
    unittest.main()
