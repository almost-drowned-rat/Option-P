#!/usr/bin/env python3
"""The analysis of every game a toolkit change could move, compared with a reference: what a change does to
ZOE, God of War II, God of War ... in a minute, before any lift.

    python tools/analysis_regression.py --refs DIR GAME_DIR...            # compare, print what moved
    python tools/analysis_regression.py --refs DIR --freeze GAME_DIR...   # take the current results as reference

A GAME_DIR is a game folder (game.json). The reference per game is DIR/<game folder name>.json: every function's
start, end and confidence. Nothing is written to the game. Each game's analysis takes ~15 s (one process).

Why (the maintainer 2026-12-14, docs/option_p/bringup_history.md): an analysis fix made for one game was seen in the
others only when they relifted - a full run each. Here it shows at once what it moves in every game: the starts
that come and go, the ends that change. Fewer is not better by itself: each moved start is read.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

from ps2decomp import game as game_config  # noqa: E402
import analyze  # noqa: E402  (tools/analyze.py)


def summary(database: dict) -> dict:
    """{start: [end, confidence]} as text keys (JSON)."""
    return {"0x%08X" % f["addr"]: [f["end"], f["confidence"]] for f in database["functions"]}


def compare(old: dict, new: dict) -> dict:
    gone = sorted(set(old) - set(new))
    came = sorted(set(new) - set(old))
    ends = sorted(k for k in set(old) & set(new) if old[k][0] != new[k][0])
    return {"gone": gone, "new": came, "ends": ends}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refs", required=True, help="folder of the references (outside the public repo)")
    parser.add_argument("--freeze", action="store_true", help="write the current results as the references")
    parser.add_argument("--show", type=int, default=12, help="addresses listed per kind of change")
    parser.add_argument("games", nargs="+")
    args = parser.parse_args(argv)
    os.makedirs(args.refs, exist_ok=True)
    moved_games = 0
    for directory in args.games:
        game = game_config.load(directory)
        name = os.path.basename(os.path.normpath(directory))
        started = time.time()
        database = analyze.build_database(game.elf_path, verbose=False, keep=game.code_ranges)
        current = summary(database)
        path = os.path.join(args.refs, name + ".json")
        took = time.time() - started
        if args.freeze or not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(current, handle, indent=0)
            print("%-10s %5d functions (%.0f s) - reference %s" % (name, len(current), took,
                                                                   "written" if args.freeze else "new"))
            continue
        with open(path, encoding="utf-8") as handle:
            reference = json.load(handle)
        change = compare(reference, current)
        moved = sum(len(v) for v in change.values())
        moved_games += bool(moved)
        print("%-10s %5d functions (%.0f s): %s" % (
            name, len(current), took,
            "unchanged" if not moved else "%d starts gone, %d new, %d ends changed"
            % (len(change["gone"]), len(change["new"]), len(change["ends"]))))
        for kind in ("gone", "new", "ends"):
            listed = change[kind][:args.show]
            if listed:
                table = reference if kind == "gone" else current
                print("    %-5s %s%s" % (kind, ", ".join("%s (%s)" % (k, table[k][1]) for k in listed),
                                         " ..." if len(change[kind]) > len(listed) else ""))
    return 1 if moved_games else 0


if __name__ == "__main__":
    raise SystemExit(main())
