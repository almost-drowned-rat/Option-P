#!/usr/bin/env python3
"""The storage test: save, kill mid-save, start again and load, then load with the run's own files gone.

From the Xbox kit's porting guide ("a storage test like THPS 2X tests/storage.ps1"; toolkit rule list OC8). Every
part runs on a COPY of a card, never on a player's saves; four runs of the port's exe, each in its own folder
(games/<g>/build/runs/storage_<part>/, as runkit's):

  save    a copy of --card-from (none: an empty card), --save presses up to --save-frames: the game saves.
          PASS when the card's files changed.
  crash   the same start, PS2HOST_SAVE_CRASH_TEST=<--crash>: the first write to a card file whose name holds it
          writes only its first half and the process ends at once (exit 86, host mc2.h SaveCrashTest).
          PASS when the exe ended so, with its "save crash test:" line.
  reload  the CUT card, --load presses up to --load-frames: the game must start and get through its card check
          (a damaged save reported or skipped is the game's own answer, a stop in the port is not).
          PASS when the run reaches its last frame.
  clean   the saved card in an otherwise empty folder (no pc_settings.ini, no GPU pipeline lists: the Xbox kit's
          "delete data\\ and load"), --load presses: PASS when the run reaches its last frame.

The presses are the game's (a save and a load are menu ways only the port knows): files with one press a line, as
runkit's --press-file. reload and clean keep pictures (frames/, every --every frames from --load-from) so the
loaded game can be looked at - whether the RIGHT save came back, the tool cannot tell.

    python engine/tools/storage_test.py --game games/<g> --save save.txt --load load.txt --crash BASLUS \\
        --save-frames 9000 --load-frames 6000 [--card-from DIR] [--parts save,crash,reload,clean]

Needs a host with the crash hook (toolkit A.20, 2026-12-14). No lock of its own (Z28): the caller wraps it.
Exit 0 when every part asked for passed; one summary line a part.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import runkit  # noqa: E402

CRASH_EXIT = 86
CRASH_LINE = "save crash test: killed mid-save of "
PARTS = ("save", "crash", "reload", "clean")


def card_state(card: str) -> dict:
    """{relative path: sha1} of every file on a card folder."""
    out = {}
    for root, _dirs, files in os.walk(card):
        for name in files:
            path = os.path.join(root, name)
            with open(path, "rb") as handle:
                out[os.path.relpath(path, card).replace(os.sep, "/")] = hashlib.sha1(handle.read()).hexdigest()
    return out


def read_presses(path: str) -> list:
    with open(path, encoding="utf-8") as handle:
        lines = [l.strip() for l in handle if l.strip() and not l.startswith("#")]
    return [p.strip() for line in lines for p in line.split(";") if p.strip()]


def place_card(folder: str, source: str | None) -> str:
    card = os.path.join(folder, "memcard")
    if source:
        shutil.copytree(source, card)
    else:
        os.makedirs(card)
    return card


def part_run(game, folder: str, card_from, press_list: list, frames: int, env: dict, args, pictures: bool,
             ini: dict | None) -> tuple:
    """One run in a fresh folder; (exit code, card folder, log text)."""
    runkit.fresh_folder(folder)
    card = place_card(folder, card_from)
    if ini is not None:
        runkit.write_ini(os.path.join(folder, "pc_settings.ini"), ini)
    run_args = ["--gpu", "--window", "--memcard", card, "--virtual-time", "--until-frame", str(frames),
                "--timeout", str(args.timeout)]
    if pictures:
        os.makedirs(os.path.join(folder, "frames"))
        run_args += ["--frames", os.path.join(folder, "frames"), "--frames-every", str(args.every),
                     "--frames-from", str(args.load_from or max(0, frames - 20 * args.every))]
    for p in press_list:
        run_args += ["--press", p]
    code = runkit.run_exe(game, folder, run_args, env, args.timeout, sample_gpu=False)
    with open(os.path.join(folder, "run.log"), encoding="utf-8", errors="replace") as handle:
        return code, card, handle.read()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    runkit.game_config.add_argument(ap)
    ap.add_argument("--save", required=True, help="the presses that save (one a line)")
    ap.add_argument("--load", required=True, help="the presses that load")
    ap.add_argument("--crash", required=True, help="a part of the save file's name: the write that is cut")
    ap.add_argument("--save-frames", type=int, required=True, help="the save run's last frame (the save done)")
    ap.add_argument("--load-frames", type=int, required=True, help="the load runs' last frame (in the loaded game)")
    ap.add_argument("--card-from", help="the card the runs start from (copied; default: an empty card)")
    ap.add_argument("--parts", default=",".join(PARTS))
    ap.add_argument("--every", type=int, default=50, help="reload/clean: a picture every N frames")
    ap.add_argument("--load-from", type=int, help="reload/clean: pictures from this frame (default: the last 20)")
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args(argv)
    if args.game:
        args.game = os.path.abspath(args.game)
    game = runkit.game_config.from_args(args)
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    unknown = [p for p in parts if p not in PARTS]
    if unknown:
        raise SystemExit("storage_test: unknown part(s) %s (%s)" % (", ".join(unknown), ", ".join(PARTS)))
    save, load = read_presses(args.save), read_presses(args.load)
    runs = game.path(os.path.join(game.build, "runs"))
    ini = {"vsync": "0"}                      # (virtual time, as runkit's boot)
    before = card_state(args.card_from) if args.card_from else {}
    results = []
    saved_card = cut_card = None

    def folder(part):
        return os.path.join(runs, "storage_" + part)

    if "save" in parts or "clean" in parts:
        code, saved_card, _log = part_run(game, folder("save"), args.card_from, save, args.save_frames, {}, args,
                                          False, ini)
        changed = sorted(k for k in set(before) | set(card_state(saved_card))
                         if before.get(k) != card_state(saved_card).get(k))
        ok = code == 0 and bool(changed)
        results.append(("save", ok, "exit %d, %d card file(s) changed%s" % (
            code, len(changed), (": " + ", ".join(changed[:4])) if changed else " - the presses did not save")))
    if "crash" in parts or "reload" in parts:
        code, cut_card, log = part_run(game, folder("crash"), args.card_from, save, args.save_frames,
                                       {"PS2HOST_SAVE_CRASH_TEST": args.crash}, args, False, ini)
        line = next((l for l in log.splitlines() if l.startswith(CRASH_LINE)), "")
        ok = code == CRASH_EXIT and bool(line)
        results.append(("crash", ok, line or "exit %d, no '%s' line: no write matched '%s' (a host without the "
                                             "hook, or another file name)" % (code, CRASH_LINE.strip(), args.crash)))
    if "reload" in parts:
        code, _card, _log = part_run(game, folder("reload"), cut_card, load, args.load_frames, {}, args, True, ini)
        results.append(("reload", code == 0, "exit %d on the cut card; pictures %s" % (
            code, os.path.join(folder("reload"), "frames"))))
    if "clean" in parts:
        code, _card, _log = part_run(game, folder("clean"), saved_card, load, args.load_frames, {}, args, True, None)
        results.append(("clean", code == 0, "exit %d, no pc_settings.ini, no pipeline lists; pictures %s" % (
            code, os.path.join(folder("clean"), "frames"))))
    for part, ok, evidence in results:
        if part in parts:
            print("%-6s %s  %s" % (part, "PASS" if ok else "FAIL", evidence))
    return 0 if all(ok for part, ok, _e in results if part in parts) else 1


if __name__ == "__main__":
    raise SystemExit(main())
