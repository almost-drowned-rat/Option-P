#!/usr/bin/env python3
"""Forced-failure switches: each fallback a port has, made to run on a machine where it never would by itself
(consolidation C.16, option-c's lessons_learned "Prove a fallback by forcing the failure").

A fallback that never runs on the maintainer's machine is untested: a card with free VRAM never refuses an image,
a machine with Vulkan never opens the GDI window. Every fallback gets an environment switch that forces its
failure, and this tool drives each one once (tools/runkit.py boot, a short run) and checks the line the fallback
writes - read the refusal line before the result (option-c: the first MSAA test did not trip at all).

    python engine/tools/forced_failures.py --game games/<g>               # every automatic switch
    python engine/tools/forced_failures.py --game games/<g> --only effect-images
    python engine/tools/forced_failures.py --list                         # the switches, automatic and by hand

Exit 0 = every switch checked showed its line, 1 = one did not, 2 = a run could not start. A heavy run: hold this
machine's lock around it.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
sys.path.insert(0, ENGINE)

from ps2decomp import game as game_config  # noqa: E402

# name, environment, settings, the lines the fallback must write (all, regex), platforms, what it proves
SWITCHES = [
    {"name": "effect-images", "env": {"RECOMP_VK_FAIL_ALLOC_MB": "0"},
     "settings": ["antialiasing=fxaa", "sharpening=medium"],
     "expect": [r"\[display\] test: a \d+x\d+ image .* refused \(RECOMP_VK_FAIL_ALLOC_MB=0\)",
                r"\[display\] FXAA / SMAA off: vkCreateImage \(FXAA\) failed",
                r"\[display\] the scaling \(FSR, sharpening, downsample\) off: "],
     "platforms": "all", "proves": "a post effect whose images cannot be made (no VRAM left) is shown without, once "
                                   "said in the log; the game goes on (gpu/src/vulkan_display.cpp)"},
    {"name": "vulkan-1.2", "env": {"RECOMP_VK_API": "1.2"}, "settings": [],
     "expect": [r"window: Vulkan on .*; 1\.1 \+ extensions\)"],
     "platforms": "all", "proves": "a 1.1 / 1.2 GPU's path (extensions for dynamic rendering etc.) on a 1.3 GPU "
                                   "(gpu/src/gpu_internal.h VkFloorInstanceApi)"},
    {"name": "no-vulkan", "env": {"PS2HOST_TEST_NO_VULKAN": "1"}, "settings": [],
     "expect": [r"window: no Vulkan display \(test: PS2HOST_TEST_NO_VULKAN\); drawing with GDI"],
     "platforms": "win32", "proves": "no Vulkan display: the GDI window, the game going on in it (Windows; "
                                     "host/src/window.cpp) - its first run (GoW 1 2026-12-14) crashed in the "
                                     "renderer's Flush: Gs::Picture's draws flushed from the main thread"},
]
BY_HAND = [
    ("PS2HOST_TEST_CRASH=<s>", "a crash after s seconds: the report beside the game and the player told "
                               "(host/src/crash_report.cpp) - armed only in a player's run (the exe started with no "
                               "arguments, main.cpp), so not through runkit"),
    ("PS2HOST_TEST_NO_AVX2=1", "Windows, clang-cl/MSVC builds: the way to <name>-sse4.exe, or the 'Processor not "
                               "supported' box when there is none (host/src/cpu_check.cpp) - a message box: by hand"),
    ("PS2HOST_AUDIO_WAVEOUT=1", "Windows: waveOut instead of WASAPI; '[audio] playing (waveOut, ...)' - needs "
                                "--audio, a play session (tools/runkit.py play)"),
]


def check_log(text: str, switch: dict) -> list:
    """The expected lines the log lacks."""
    return [e for e in switch["expect"] if not re.search(e, text)]


def run_switch(game, switch: dict, frames: int) -> tuple:
    """(ok, missing lines, log path, runkit exit)."""
    name = "forced_" + switch["name"].replace("-", "_")
    run = [sys.executable, os.path.join(HERE, "runkit.py"), "--game", game.directory, "boot", name,
           "--frames", str(frames), "--every", "100000"]
    for s in switch["settings"]:
        run += ["--setting", s]
    code = subprocess.call(run, env=dict(os.environ, **switch["env"]))
    log = game.path(os.path.join(game.build, "runs", name, "run.log"))
    if not os.path.exists(log):
        return False, switch["expect"], log, code
    with open(log, encoding="utf-8", errors="replace") as handle:
        missing = check_log(handle.read(), switch)
    ok = not missing and code == 0          # the fallback's line, and the game going on to its frame
    if not missing and code != 0:
        missing = ["(the lines are there, but the run stopped before frame %d: runkit exit %d)" % (frames, code)]
    return ok, missing, log, code


def applies(switch: dict) -> bool:
    return switch["platforms"] == "all" or sys.platform.startswith(switch["platforms"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    game_config.add_argument(ap)
    ap.add_argument("--only", action="append", help="this switch only (repeatable)")
    ap.add_argument("--frames", type=int, default=600, help="each run's length in frames")
    ap.add_argument("--list", action="store_true", help="list the switches, run nothing")
    args = ap.parse_args(argv)
    if args.list:
        for s in SWITCHES:
            env = " ".join("%s=%s" % kv for kv in s["env"].items())
            print("%-14s %-32s %s%s" % (s["name"], env, s["proves"],
                                        "" if s["platforms"] == "all" else " [%s only]" % s["platforms"]))
        for env, what in BY_HAND:
            print("%-14s %-32s %s" % ("(by hand)", env, what))
        return 0
    if args.game:
        args.game = os.path.abspath(args.game)
    game = game_config.from_args(args)
    chosen = [s for s in SWITCHES if (not args.only or s["name"] in args.only) and applies(s)]
    if args.only and len(chosen) != len(args.only):
        print("forced_failures: unknown or not on this platform: %s" % ", ".join(
            sorted(set(args.only) - {s["name"] for s in chosen})))
        return 2
    failed = 0
    results = []
    for s in chosen:
        ok, missing, log, code = run_switch(game, s, args.frames)
        results.append((s["name"], ok, missing, log, code))
        failed += not ok
    print()
    for name, ok, missing, log, code in results:
        print("%-14s %s (runkit exit %d)" % (name, "OK" if ok else "FAILED", code))
        for m in missing:
            print("    missing: %s" % m)
        if not ok:
            print("    %s" % log)
    for env, what in BY_HAND:
        print("%-14s by hand: %s - %s" % ("", env, what))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
