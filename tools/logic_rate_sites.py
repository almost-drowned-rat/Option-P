#!/usr/bin/env python3
"""A game's logic-rate table, generated from game.json "logic_rate" (consolidation A.2).

    python engine/tools/logic_rate_sites.py --game games/gow1            # write port/logic_rate_sites.inc
    python engine/tools/logic_rate_sites.py --game games/gow1 --check    # exit 1 where the .inc is not current

game.json "logic_rate" names every site once: its address (which the lifter keeps as an immediate), its kind and
its values (ps2decomp/logic_rate.py has the form). This writes the port's include - kLogicRateSites,
kLogicRateWords and kLogicRateSpec for ps2host::logic_rate::Apply - so that the addresses and the values cannot drift
apart again (God of War II and God of War kept a C++ table beside game.json's list, coupled by a static_assert on
the count only). The port includes it where it applies the rate:

    #include "logic_rate_sites.inc"
    ... ps2host::logic_rate::Apply(kLogicRateSpec);
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ps2decomp import logic_rate  # noqa: E402

INC = "logic_rate_sites.inc"


def render(game_dir: str) -> str:
    """The include for the game in `game_dir` (its game.json's "logic_rate"). ValueError where there is none."""
    with open(os.path.join(game_dir, "game.json"), encoding="utf-8") as handle:
        values = json.load(handle)
    block = values.get("logic_rate")
    if not block:
        raise ValueError("%s: game.json has no \"logic_rate\"" % game_dir)
    listed = [int(v, 0) if isinstance(v, str) else int(v) for v in values.get("immediates", [])]
    logic_rate.immediates(block, listed)            # the same check game.py makes
    return logic_rate.table_cpp(block, "game.json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--game", required=True, help="the game's folder (games/<name>)")
    ap.add_argument("--out", help="where to write (default: <game>/port/%s)" % INC)
    ap.add_argument("--check", action="store_true", help="compare with the file; write nothing (exit 1: differs)")
    args = ap.parse_args(argv)

    game = os.path.abspath(args.game)
    try:
        text = render(game)
    except (OSError, ValueError) as error:
        print("logic_rate_sites: %s" % error, file=sys.stderr)
        return 1
    target = args.out or os.path.join(game, "port", INC)
    old = None
    if os.path.exists(target):
        with open(target, encoding="utf-8") as handle:
            old = handle.read().replace("\r\n", "\n")
    if args.check:
        if old == text:
            print("logic_rate_sites: %s is current" % target)
            return 0
        print("logic_rate_sites: %s %s - run without --check" % (target, "missing" if old is None else "differs"))
        return 1
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    print("logic_rate_sites: wrote %s (%d sites)" % (target, text.count("\n    ") - text.count("Word::")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
