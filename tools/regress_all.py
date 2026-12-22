#!/usr/bin/env python3
"""Every game's recorded runs, before an engine version is tagged.

    python engine/tools/regress_all.py                         # this repository's games
    python engine/tools/regress_all.py --build ../other-pc     # and another's, built first
    python engine/tools/regress_all.py --only race             # just the runs named so
    python engine/tools/regress_all.py --game zoe_us ../gow2   # only the games being brought up to date

Scope (toolkit rule 3 and its check scope, the maintainer 2026-12-14): recorded runs belong to the
games being brought up to date to the toolkit's state ("bring game X up to
date" - his order), not to every game at every toolkit change. --game names
them (a games/<name> folder; repeatable); without it every game runs, and the
summary says so.

An engine change reaches every port, so a version is tagged only when every
game still draws what it recorded. For each game repository named (default:
the one this engine is the submodule of) and each game in it, this runs each
recorded run: port/runs/<run>.gpu.crc with --gpu, <run>.soft.crc with the
software GS, and <run>.<renderer>.vudefault.crc with --vu default (the port's
own VU FLOAT - the players' path in a port with both VU variants) - each
game's own engine/tools/regress.py, against the build it has (--build: built
first, with port.py build).

A game repository builds against its own engine/ submodule, so it tests the
engine commit checked out there: each one's is printed, and one that is not
this engine's commit is a warning - check the candidate out there first
(git -C <repo>/engine fetch <this engine> && git -C <repo>/engine checkout
<commit>). Exits non-zero if any run differs from its recording, or failed
to run.
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)


def engine_commit(engine: str) -> str:
    result = subprocess.run(["git", "-C", engine, "rev-parse", "--short=12", "HEAD"],
                            capture_output=True, text=True)
    commit = result.stdout.strip() or "?"
    dirty = subprocess.run(["git", "-C", engine, "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    return commit + ("+changes" if dirty else "")


VENDORS = ("nvidia", "amd", "intel", "qualcomm", "arm", "apple", "software", "other")   # regress.py vendor_of


def parse_recording(name: str) -> tuple:
    """A CRC file's name -> (run, renderer, vu), or None: <run>.<renderer>[.<vendor>][.vu<vu>].crc (a vendor's
    set, regress.py --vendor, is the same run: the vendor is chosen when it runs)."""
    if not name.endswith(".crc"):
        return None
    parts = name[:-len(".crc")].split(".")
    vu = "exact"
    if len(parts) >= 3 and parts[-1].startswith("vu"):
        vu = parts.pop()[2:]
    if len(parts) >= 3 and parts[-2] == "gpu" and parts[-1] in VENDORS:
        parts.pop()
    if len(parts) < 2 or parts[-1] not in ("gpu", "soft") or vu not in ("exact", "default"):
        return None
    return ".".join(parts[:-1]), parts[-1], vu


def recorded_runs(game: str) -> list:
    """(run, gpu, vu) for each recording in the game's port/runs (a run with vendor sets: once)."""
    found = []
    for path in sorted(glob.glob(os.path.join(game, "port", "runs", "*.crc"))):
        parsed = parse_recording(os.path.basename(path))
        if parsed and os.path.exists(os.path.join(os.path.dirname(path), parsed[0] + ".args")):
            entry = (parsed[0], parsed[1] == "gpu", parsed[2])
            if entry not in found:
                found.append(entry)
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repos", nargs="*", default=[os.path.dirname(ENGINE)],
                        help="game repositories (default: the one this engine is in)")
    parser.add_argument("--build", action="store_true", help="build each game first (port.py build)")
    parser.add_argument("--only", action="append", default=[], metavar="RUN",
                        help="only the runs named so (repeatable)")
    parser.add_argument("--gpu-only", action="store_true", help="only the GPU renderer's recordings")
    parser.add_argument("--vendor", help="regress.py --vendor for the GPU runs (auto: the GPU each run drew on)")
    parser.add_argument("--game", action="append", default=[], metavar="NAME",
                        help="only the games named so (games/<NAME>; repeatable): the ones being brought up to date")
    args = parser.parse_args(argv)
    wanted = set(args.game)
    seen = set()

    candidate = engine_commit(ENGINE)
    print("engine under test: %s (%s)" % (candidate, ENGINE))
    results = []
    mismatched = []
    for repo in args.repos:
        repo = os.path.abspath(repo)
        engine = os.path.join(repo, "engine")
        tools = os.path.join(engine, "tools")
        if not os.path.exists(os.path.join(tools, "regress.py")):
            print("%s: no engine/ submodule (git submodule update --init?)" % repo)
            results.append((repo, "-", False, "no engine"))
            continue
        commit = engine_commit(engine)
        if commit != candidate:
            mismatched.append(repo)
        for game in sorted(glob.glob(os.path.join(repo, "games", "*", "game.json"))):
            game = os.path.dirname(game)
            name = os.path.basename(game)
            if wanted and name not in wanted:
                continue
            seen.add(name)
            print("\n=== %s (%s), engine %s%s" % (name, repo, commit,
                                                  "" if commit == candidate else "  WARNING: not the engine under test"))
            if args.build:
                built = subprocess.run([sys.executable, os.path.join(tools, "port.py"), "--game", game, "build"],
                                       cwd=repo)
                if built.returncode:
                    results.append((name, "build", False, "build failed"))
                    continue
            for run, gpu, vu in recorded_runs(game):
                if args.only and run not in args.only:
                    continue
                if args.gpu_only and not gpu:
                    continue
                label = "%s %s%s" % (run, "gpu" if gpu else "soft", "" if vu == "exact" else " vu " + vu)
                print("--- %s %s" % (name, label), flush=True)
                started = time.time()
                command = [sys.executable, os.path.join(tools, "regress.py"), "--game", game, run]
                command += (["--gpu"] if gpu else []) + ([] if vu == "exact" else ["--vu", vu])
                command += ["--vendor", args.vendor] if gpu and args.vendor else []
                done = subprocess.run(command, cwd=repo,
                                      capture_output=True, text=True, errors="replace")
                tail = [line for line in done.stdout.splitlines() if line.strip()]
                for line in tail[-12:]:
                    print("    " + line)
                if done.returncode and done.stderr.strip():
                    print("    " + done.stderr.strip().splitlines()[-1])
                verdict = tail[-1] if tail else "no output"
                results.append((name, label, done.returncode == 0, "%s (%.0f s)" % (verdict, time.time() - started)))

    print("\n=== summary (engine %s; %s)" % (candidate, "scoped to " + ", ".join(sorted(wanted)) if wanted
                                             else "every game: no --game given"))
    for name in sorted(wanted - seen):
        results.append((name, "-", False, "not found in the repositories named"))
    for name, label, ok, detail in results:
        print("  %-4s %-14s %-24s %s" % ("ok" if ok else "FAIL", name, label, detail))
    for repo in mismatched:
        print("  WARNING: %s tested its own engine commit, not %s" % (repo, candidate))
    failed = [r for r in results if not r[2]]
    if not results:
        print("  no recorded runs found")
        return 1
    print("%d of %d runs as recorded" % (len(results) - len(failed), len(results)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
