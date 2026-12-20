#!/usr/bin/env python3
"""A port's bring-up compared with the earlier ports (toolkit rule 10, 2026-12-14).

    python tools/compare_ports.py --game games/<name> --hours 22.5 --lift-hours 9.4 --full-runs 3
    python tools/compare_ports.py --game games/<name> ... --complete      # menus/options written: port size counts
    python tools/compare_ports.py --game games/<name> ... --record        # and keep its numbers in the table

At the end of a bring-up (first gameplay) its numbers are compared with docs/option_p/port_table.json, the ports'
recorded numbers. The verified share comes from the game's last lift (build/lift_outcomes.json), the port size from
port/*.cpp|h|inc; the hours and lift runs are given (bringup_history.md keeps how they were counted). Recorded
numbers only: no old game is re-tested, so this takes seconds.

Each number is "best so far", "within range" or STEP BACK (worse than every earlier port). A step back goes into
docs/option_p/lessons_learned.md with its cause, and the cause is fixed in the toolkit (rule 10). Port size is
judged only between complete ports: a port in bring-up has no menus yet (God of War's 464 lines on 12-14). Exit 1
when anything stepped back.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(os.path.dirname(HERE), "docs", "option_p", "port_table.json")

# (key, label, better: "low" | "high", format)
METRICS = [
    ("hours_to_gameplay", "hours to first gameplay", "low", "%.1f h"),
    ("full_runs", "full-size lift runs", "low", "%d"),
    ("lift_hours", "lift hours", "low", "%.1f h"),
    ("verified_share", "verified share", "high", "%.1f %%"),
    ("port_lines", "port lines (toolkit share)", "low", "%d"),
]


def verified_share(port: dict):
    if port.get("functions") and port.get("verified") is not None:
        return 100.0 * port["verified"] / port["functions"]
    return None


def value(port: dict, key: str):
    return verified_share(port) if key == "verified_share" else port.get(key)


def measure_game(directory: str) -> dict:
    """functions / verified from the last lift, port_lines from the port's own sources."""
    found = {}
    outcomes = os.path.join(directory, "build", "lift_outcomes.json")
    if os.path.exists(outcomes):
        with open(outcomes, encoding="utf-8") as handle:
            results = json.load(handle)
        found["functions"] = len(results)
        found["verified"] = sum(1 for outcome in results.values() if outcome == "verified")
    lines = 0
    for path in glob.glob(os.path.join(directory, "port", "**", "*"), recursive=True):
        if path.endswith((".cpp", ".h", ".inc")) and os.path.isfile(path):
            with open(path, encoding="utf-8", errors="replace") as handle:
                lines += sum(1 for _ in handle)
    found["port_lines"] = lines
    return found


def compare(new: dict, earlier: list) -> list:
    """[(label, new text, earlier text, verdict)]; verdict "best so far" | "within range" | "STEP BACK" | a note."""
    rows = []
    for key, label, better, fmt in METRICS:
        mine = value(new, key)
        if key == "port_lines":
            others = [p for p in earlier if p.get("complete")]
        else:
            others = earlier
        theirs = [(p["game"], value(p, key)) for p in others if value(p, key) is not None]
        earlier_text = ", ".join("%s %s" % (g, fmt % v) for g, v in theirs) or "-"
        if mine is None:
            rows.append((label, "not given", earlier_text, "-"))
            continue
        if key == "port_lines" and not new.get("complete"):
            rows.append((label, fmt % mine, earlier_text, "not judged (port not complete)"))
            continue
        if not theirs:
            rows.append((label, fmt % mine, earlier_text, "first port"))
            continue
        values = [v for _g, v in theirs]
        best, worst = (min(values), max(values)) if better == "low" else (max(values), min(values))
        beats = (lambda a, b: a < b) if better == "low" else (lambda a, b: a > b)
        if not beats(best, mine):
            verdict = "best so far"
        elif not beats(worst, mine):        # no worse than the worst earlier port
            verdict = "within range"
        else:
            verdict = "STEP BACK"
        rows.append((label, fmt % mine, earlier_text, verdict))
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", required=True, help="the game folder (game.json, build/, port/)")
    parser.add_argument("--name", help="its name in the table (default: the folder's name)")
    parser.add_argument("--hours", type=float, help="hours from project start to first gameplay")
    parser.add_argument("--lift-hours", type=float, help="hours of full-size lift runs")
    parser.add_argument("--full-runs", type=int, help="full-size lift runs")
    parser.add_argument("--complete", action="store_true", help="the port's menus and options are written")
    parser.add_argument("--record", action="store_true", help="keep these numbers in the table")
    parser.add_argument("--table", default=TABLE)
    args = parser.parse_args(argv)

    with open(args.table, encoding="utf-8") as handle:
        table = json.load(handle)
    name = args.name or os.path.basename(os.path.normpath(args.game))
    new = {"game": name, "complete": args.complete}
    new.update(measure_game(args.game))
    for key, given in (("hours_to_gameplay", args.hours), ("lift_hours", args.lift_hours),
                       ("full_runs", args.full_runs)):
        if given is not None:
            new[key] = given
    earlier = [p for p in table["ports"] if p["game"] != name]

    rows = compare(new, earlier)
    print("%s against %s" % (name, ", ".join(p["game"] for p in earlier) or "no earlier port"))
    for label, mine, theirs, verdict in rows:
        print("  %-28s %-10s %-31s earlier: %s" % (label, mine, verdict, theirs))
    back = [r for r in rows if r[3] == "STEP BACK"]
    if back:
        print("\n%d step(s) back: enter each in docs/option_p/lessons_learned.md with its cause and fix it in the "
              "toolkit (rule 10)." % len(back))

    if args.record:
        kept = [p for p in table["ports"] if p["game"] != name]
        old = next((p for p in table["ports"] if p["game"] == name), {})
        kept.append(dict(old, **new))
        table["ports"] = kept
        with open(args.table, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(table, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        print("recorded %s in %s" % (name, args.table))
    return 1 if back else 0


if __name__ == "__main__":
    sys.exit(main())
