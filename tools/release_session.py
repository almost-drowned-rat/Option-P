#!/usr/bin/env python3
"""A play session on an OLD release as a player has it: its installed folder, card and settings restored after.

To compare two releases under the same conditions (ZOE 2026-12-13: "start 0.8.8 again and we compare it with
0.8.6"), the person plays each install's own exe - data/<game>.exe, real time, windowed as the settings say, with
sound, started as the launcher starts it (no arguments, working folder data/) - on a COPY of one card and with one
settings file for every version:

    python engine/tools/release_session.py --game games/<g> v0.5.2 --card SAVES_DIR --settings his.ini
    python engine/tools/release_session.py --game games/<g> v0.5.2 --restore      (after a crash of this tool)

The install (games/<g>/build/release/<version>/e2eA_target, or --install DIR) is changed only for the session:
its memcard/ and pc_settings.ini are put aside (memcard.keep, pc_settings.ini.keep) and put back in every case, its
GPU pipeline lists copied and put back (so the next session starts from the same cache). The settings file is
written with the install's own disc lines kept (disc=, disc_ja=: where this install found the player's image).
A leftover memcard.keep (an earlier session not cleaned up) stops it: --restore puts it back first.

Out: games/<g>/build/release_sessions/<version>_<stamp>/ session.txt, pc_settings.ini (as played), run.log,
stdout.log, and the game's new logs (data/logs).

No lock of its own (toolkit decision Z28): on a shared machine the caller wraps it (a manual session: the shared
class, "please start nothing").
"""
from __future__ import annotations

import argparse
import datetime
import glob
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from ps2decomp import game as game_config  # noqa: E402

ASIDE = ("memcard", "pc_settings.ini")                          # moved aside, the session's own in their place
KEPT = ("gpu_pipelines.txt", "gpu_pipeline_cache.bin")         # copied aside, put back as they were
DISC_KEYS = ("disc", "disc_ja")


def install_folder(game, version: str, install: str | None) -> str:
    folder = install or game.path(os.path.join(game.build, "release", version, "e2eA_target"))
    if not os.path.isdir(folder):
        raise SystemExit("release_session: no install at %s" % folder)
    return os.path.abspath(folder)


def game_exe(install: str) -> str:
    """The game's exe in data/ (the launcher sits at the top: *_launcher.exe)."""
    found = [p for p in glob.glob(os.path.join(install, "data", "*.exe")) if not p.endswith("_launcher.exe")]
    if len(found) != 1:
        raise SystemExit("release_session: expected one exe in %s, found %d" % (os.path.join(install, "data"),
                                                                                len(found)))
    return found[0]


def session_settings(installed: str, wanted: str, header: str) -> str:
    """The wanted settings with the install's own disc lines (the player's image path) in place of any in them."""
    def disc_line(line):
        return line.split("=", 1)[0].strip() in DISC_KEYS
    own = [l for l in installed.splitlines() if disc_line(l)]
    rest = [l for l in wanted.splitlines() if not disc_line(l)]
    return "\n".join(["# " + header] + own + rest) + "\n"


def put_aside(install: str) -> None:
    if os.path.exists(os.path.join(install, "memcard.keep")):
        raise SystemExit("release_session: %s has a memcard.keep - an earlier session not cleaned up; run with "
                         "--restore first" % install)
    for name in ASIDE + KEPT:
        path = os.path.join(install, name)
        if not os.path.exists(path):
            continue
        if name in ASIDE:
            os.replace(path, path + ".keep")
        else:
            shutil.copy2(path, path + ".keep")


def restore(install: str) -> list:
    """Every *.keep back in place (the session's own removed); returns the names restored."""
    done = []
    for name in ASIDE + KEPT:
        path, kept = os.path.join(install, name), os.path.join(install, name + ".keep")
        if not os.path.exists(kept):
            continue
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.remove(path)
        os.replace(kept, path)
        done.append(name)
    return done


def prepare(install: str, card: str, settings: str, header: str) -> str:
    """The install made ready: its own state aside, the card copy and the settings in place. Returns the ini text."""
    with open(os.path.join(install, "pc_settings.ini"), encoding="utf-8", errors="replace") as handle:
        installed = handle.read()
    with open(settings, encoding="utf-8", errors="replace") as handle:
        wanted = handle.read()
    put_aside(install)
    shutil.copytree(card, os.path.join(install, "memcard"))
    text = session_settings(installed, wanted, header)
    with open(os.path.join(install, "pc_settings.ini"), "w", encoding="ascii", errors="replace", newline="\n") as h:
        h.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    game_config.add_argument(ap)
    ap.add_argument("version", help="the release folder's name (v0.5.2)")
    ap.add_argument("--install", help="the installed folder (default build/release/<version>/e2eA_target)")
    ap.add_argument("--card", help="the card folder to play on (copied; the original is never touched)")
    ap.add_argument("--settings", help="the pc_settings.ini for every version compared")
    ap.add_argument("--restore", action="store_true", help="only put an interrupted session's *.keep back")
    args = ap.parse_args(argv)
    game = game_config.from_args(args)
    install = install_folder(game, args.version, args.install)
    if args.restore:
        print("restored: %s" % (", ".join(restore(install)) or "nothing to restore"))
        return 0
    if not args.card or not args.settings:
        raise SystemExit("release_session: --card and --settings (the same two for every version compared)")
    if not os.path.isdir(args.card):
        raise SystemExit("release_session: no card folder %s" % args.card)
    exe = game_exe(install)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = game.path(os.path.join(game.build, "release_sessions", "%s_%s" % (args.version, stamp)))
    os.makedirs(out)
    logs = os.path.join(install, "data", "logs")
    before = {p: os.path.getmtime(p) for p in glob.glob(os.path.join(logs, "*"))}
    header = "release_session %s %s, card %s, settings %s" % (args.version, stamp, args.card, args.settings)
    text = prepare(install, args.card, args.settings, header)
    code = None
    try:
        with open(os.path.join(out, "pc_settings.ini"), "w", encoding="ascii", errors="replace") as handle:
            handle.write(text)
        with open(os.path.join(out, "session.txt"), "w", encoding="utf-8") as handle:
            handle.write("%s\nexe %s (%s)\n" % (header, exe, datetime.datetime.fromtimestamp(
                os.path.getmtime(exe)).strftime("%Y-%m-%d %H:%M")))
        start = time.monotonic()
        with open(os.path.join(out, "run.log"), "w") as err, open(os.path.join(out, "stdout.log"), "w") as std:
            # no arguments, as the launcher starts it (an argument is taken for the ELF)
            proc = subprocess.Popen([exe], cwd=os.path.dirname(exe), stdout=std, stderr=err)
            print("session started: %s %s, pid %d -> %s" % (game.name, args.version, proc.pid, out))
            code = proc.wait()
        with open(os.path.join(out, "session.txt"), "a", encoding="utf-8") as handle:
            handle.write("exit %d after %.0f min\n" % (code, (time.monotonic() - start) / 60))
    finally:
        for path in glob.glob(os.path.join(logs, "*")):
            if os.path.isfile(path) and before.get(path) != os.path.getmtime(path):
                shutil.copy2(path, out)
        restored = restore(install)
        print("session ended%s; the install's own %s back -> %s" % (
            "" if code is None else ", exit %d" % code, ", ".join(restored), out))
    return 0 if code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
