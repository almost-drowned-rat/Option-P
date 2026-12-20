#!/usr/bin/env python3
"""Run a scripted run and check its pictures against the ones recorded for it.

    python engine/tools/regress.py --game games/burnout3 car_select --gpu
    python engine/tools/regress.py --game games/burnout3 car_select --gpu --update
    python engine/tools/regress.py --game games/gow2 pgo_gameplay --vu default          # the players' VU path

A scripted run (port/runs/<name>.args, under --virtual-time) draws the same
pictures every time with the same build, so a picture that changes is either
a fix or a bug - this says which frames did. The run's pictures (every
--every frames) are reduced to CRCs and compared with
port/runs/<name>.<renderer>.crc; only the CRCs are kept in the repository,
never the pictures. --update records the run's CRCs as the new expectation,
for a change meant to alter them (say what changed in the commit).

The renderer is the GPU's with --gpu here or in the run's own arguments, else
the software GS. (A run whose arguments say --gpu but was recorded as
<name>.soft.crc - from before the arguments counted - keeps that file: its
pictures are the GPU's all the same, as a note says.)

VU (--vu): "exact" (the default) runs at VU FLOAT exact - the recorded
pictures are the exact VU's, a port with the PCSX2-like float defaulting to
it. "default" leaves VU FLOAT at the port's own default: in a port with both
VU variants (game.json vu_float_option, God of War II) that is the relaxed one
with its steady loops - what players run, which exact never reaches - checked
against <name>.<renderer>.vudefault.crc. Recorded with --update, a "default"
run is made twice and kept only if both agree (the fast path's pictures must
be reproducible before they can be a reference). A port with one VU variant
(ZOE) runs exact either way: it needs no second set.

GPU vendor (--vendor auto, or a name): another vendor's GPU draws some pictures
differently (Zone of the Enders on AMD matched 74 of the 168 recorded on
NVIDIA), so the GPU renderer's pictures can be kept per vendor -
<name>.gpu.<vendor>.crc, the vendor from the GPU the run drew on. Without a
set for that vendor the plain <name>.gpu.crc (this project's recordings, made
on NVIDIA) is compared and the run says so; --update --vendor records the
vendor's own set, on a machine with that GPU. Without --vendor, nothing changes.

The run's own report (its time line) is printed too, so a run is also a
timing check.

A run's arguments may name `{memcard}`: the run then gets an empty memory
card (--memcard, a fresh directory), and what the game left on it is checked
with the pictures, file by file (memcard/<path> in the CRC list).
`{memcard:<folder>}` starts it from a copy of that card instead (a folder
relative to the game's, say build/memcard_pgo - a save to start from): the
card named is never written, so every run starts from the same save.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ps2decomp import game as game_config  # noqa: E402

VU_SETTINGS = {
    # VU FLOAT exact: the recorded pictures are the exact VU's (a port with the PCSX2-like float defaults to it).
    "exact": ["--setting", "vu_float=exact"],
    # The port's own default: no setting (God of War II: FAST, the relaxed variant with its steady loops).
    "default": [],
}


def crcs(directory: str) -> dict:
    out = {}
    for name in sorted(os.listdir(directory)):
        if name.startswith("frame_") and name.endswith(".bmp"):
            with open(os.path.join(directory, name), "rb") as handle:
                out[name] = "%08X" % (zlib.crc32(handle.read()) & 0xFFFFFFFF)
    return out


def renderer_of(gpu: bool, run_args: list) -> str:
    """The pictures' renderer: --gpu given here or in the run's own arguments."""
    return "gpu" if gpu or "--gpu" in run_args else "soft"


def vendor_of(device: str) -> str:
    """A GPU's vendor, short, from its Vulkan device name ("NVIDIA GeForce RTX 3050 Ti Laptop GPU" -> nvidia)."""
    d = device.lower()
    for vendor, marks in (("nvidia", ("nvidia", "geforce", "quadro", "tesla")), ("amd", ("amd", "radeon")),
                          ("intel", ("intel",)), ("qualcomm", ("adreno", "qualcomm")), ("arm", ("mali",)),
                          ("apple", ("apple",)), ("software", ("llvmpipe", "lavapipe", "swiftshader"))):
        if any(m in d for m in marks):
            return vendor
    return "other"


def device_of(stdout: str) -> str:
    """The GPU a --gpu run drew on: its "gpu: drawing on <device> (Vulkan ...)" line ("" for none)."""
    for line in stdout.splitlines():
        if line.startswith("gpu: drawing on "):
            return line[len("gpu: drawing on "):].split(" (")[0].strip()
    return ""


def expected_file(runs: str, run: str, renderer: str, vu: str, vendor: str = None) -> tuple:
    """(the CRC file, a note or None). A run recorded as .soft before its own --gpu counted keeps that file.

    vendor (--vendor, the GPU renderer only): <run>.gpu.<vendor>.crc - another vendor's GPU draws some pictures
    differently (ZOE on AMD matched 74 of NVIDIA's 168, LP:37), so each keeps its own set. Without one for this
    vendor yet, the plain <run>.gpu.crc (this project's recordings: the NVIDIA machine's) is compared, said so."""
    suffix = "" if vu == "exact" else ".vu" + vu
    path = os.path.join(runs, "%s.%s%s.crc" % (run, renderer, suffix))
    if renderer == "gpu" and vendor:
        own = os.path.join(runs, "%s.gpu.%s%s.crc" % (run, vendor, suffix))
        if os.path.exists(own):
            return own, None
        plain, note = expected_file(runs, run, renderer, vu)
        if os.path.exists(plain):
            return plain, ("note: no %s set (%s) yet - compared with %s, the plain recording (this project's: "
                           "NVIDIA); a difference may be the vendor's. Record this vendor's set with --update "
                           "--vendor on its GPU" % (vendor, os.path.basename(own), os.path.basename(plain)))
        return own, note
    if renderer == "gpu" and not os.path.exists(path):
        old = os.path.join(runs, "%s.soft%s.crc" % (run, suffix))
        if os.path.exists(old):
            return old, ("note: %s - recorded before the run's own --gpu counted; its pictures are the GPU's"
                         % os.path.basename(old))
    return path, None


def vendor_file(runs: str, run: str, vu: str, vendor: str) -> str:
    """Where --update --vendor records: always the vendor's own set."""
    return os.path.join(runs, "%s.gpu.%s%s.crc" % (run, vendor, "" if vu == "exact" else ".vu" + vu))


def memcard(run_args: list, game) -> tuple:
    """(the arguments with {memcard} / {memcard:<folder>} made a fresh card, that card's directory or None)."""
    card = None
    out = []
    for arg in run_args:
        start = arg.find("{memcard")
        if start >= 0:
            end = arg.index("}", start)
            if card is None:
                card = tempfile.mkdtemp(prefix="regress_card_")
                seed = arg[start + len("{memcard"):end]
                if seed.startswith(":"):
                    source = game.path(seed[1:])
                    if not os.path.isdir(source):
                        shutil.rmtree(card, ignore_errors=True)
                        raise FileNotFoundError("the run's card %s is not there" % source)
                    shutil.copytree(source, card, dirs_exist_ok=True)
            arg = arg[:start] + card + arg[end + 1:]
        out.append(arg)
    return out, card


def run_once(head: list, run_args: list, game, tail: list, keep: str = None) -> tuple:
    """One run: (its pictures' and card's CRCs, seconds, the run's result)."""
    args, card = memcard(run_args, game)
    pictures = keep or tempfile.mkdtemp(prefix="regress_")
    os.makedirs(pictures, exist_ok=True)
    started = time.time()
    try:
        result = subprocess.run(head + args + ["--frames", pictures] + tail,
                                capture_output=True, text=True, errors="replace")
        elapsed = time.time() - started
        found = crcs(pictures)
        if card:
            for root, _, files in os.walk(card):
                for name in sorted(files):
                    path = os.path.join(root, name)
                    with open(path, "rb") as handle:
                        key = "memcard/" + os.path.relpath(path, card).replace(os.sep, "/")
                        found[key] = "%08X" % (zlib.crc32(handle.read()) & 0xFFFFFFFF)
    finally:
        if card:
            shutil.rmtree(card, ignore_errors=True)
        if not keep:
            shutil.rmtree(pictures, ignore_errors=True)
    return found, elapsed, result


def differing(a: dict, b: dict) -> list:
    return sorted(name for name in set(a) | set(b) if a.get(name) != b.get(name))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    game_config.add_argument(parser)
    parser.add_argument("run", help="the scripted run (port/runs/<run>.args)")
    parser.add_argument("--gpu", action="store_true", help="the GPU renderer (--gpu), else the software GS")
    parser.add_argument("--every", type=int, default=200, help="a picture every N frames")
    parser.add_argument("--vu", choices=sorted(VU_SETTINGS), default="exact",
                        help="VU FLOAT: exact (default; <run>.<renderer>.crc) or the port's own default "
                             "(<run>.<renderer>.vudefault.crc)")
    parser.add_argument("--vu-fast", action="store_true",
                        help="run with --vu-fast (compared with the same CRCs: what the exact VU drew)")
    parser.add_argument("--update", action="store_true", help="record this run's pictures as expected")
    parser.add_argument("--vendor", help="the GPU renderer's pictures per GPU vendor: <run>.gpu.<vendor>.crc - 'auto' "
                        "(the GPU the run drew on: nvidia, amd, intel, qualcomm, arm, apple, software) or a name; "
                        "without a set for it, the plain recording (NVIDIA's) is compared, said so")
    parser.add_argument("--keep", help="keep the pictures in this directory")
    parser.add_argument("--exe", help="the port's executable to run (default: the one port.py builds; a .py runs "
                                      "under this Python - the tests' stand-in)")
    parser.add_argument("--disc", help="the disc to play (default: game.json's image) - an image or an unpacked "
                                       "disc's folder")
    parser.add_argument("--frame-times", type=int, default=0, metavar="N",
                        help="print the wall-clock frame rate every N frames (the run's --frame-times)")
    args = parser.parse_args(argv)
    if args.vu_fast and args.update:
        parser.error("--update records the exact VU's pictures: not with --vu-fast")
    game = game_config.from_args(args)

    runs = game.path(os.path.join("port", "runs"))
    with open(os.path.join(runs, args.run + ".args"), encoding="utf-8") as handle:
        run_args = handle.read().split()
    executable = args.exe or game.path(os.path.join(game.build, "port", "cmake", os.path.basename(
        os.path.normpath(game.directory)) + ".exe"))
    elf = game.path(os.path.join(game.extracted, game.executable))
    disc = args.disc or (game.path(game.iso) if game.iso else "")
    head = ([sys.executable] if executable.endswith(".py") else []) + [executable, elf] + (
        ["--disc", disc] if disc and os.path.exists(disc) else [])
    renderer = renderer_of(args.gpu, run_args)
    tail = ["--timeout", "14400", "--frames-every", str(args.every)] + VU_SETTINGS[args.vu] + [
        # TEXTURE FILTERING ACCURATE: the pictures as recorded before AUTO became FAST (the maintainer 2026-12-13:
        # FAST for players, every check and measurement at ACCURATE - the most load, the GS's own filter).
        "--setting", "texture_filtering=accurate"]
    if renderer == "gpu" and "--gpu" not in run_args:
        tail.append("--gpu")
    if args.vu_fast:
        tail.append("--vu-fast")
    if args.frame_times:
        tail += ["--frame-times", str(args.frame_times)]

    found, elapsed, result = run_once(head, run_args, game, tail, args.keep)
    for line in result.stdout.splitlines():
        if line.startswith("time:") or line.startswith("gpu: "):
            print(line)
    for line in result.stderr.splitlines():
        if line.startswith("[frames]") or line.startswith("[gpu]"):     # [gpu]: PS2HOST_GPU_COUNT=1 counters
            print(line)
    print("run: %.0f s" % elapsed)

    vendor = None
    if args.vendor and renderer == "gpu":
        device = device_of(result.stdout)
        vendor = vendor_of(device) if args.vendor == "auto" else args.vendor
        print("vendor: %s (%s)" % (vendor, device or "no 'gpu: drawing on' line"))
        if args.vendor == "auto" and not device:
            print("--vendor auto: the run did not say which GPU it drew on - nothing compared or recorded")
            return 1
    expected_path, note = expected_file(runs, args.run, renderer, args.vu, vendor)
    if note:
        print(note)
    if vendor and args.update:
        expected_path = vendor_file(runs, args.run, args.vu, vendor)
    if args.update or not os.path.exists(expected_path):
        if args.vu != "exact":
            # The port's default VU path is recorded only when a second run draws the same.
            again, elapsed2, _ = run_once(head, run_args, game, tail)
            print("run again: %.0f s" % elapsed2)
            apart = differing(found, again)
            if apart:
                for name in apart[:20]:
                    print("  %s: differs between the two runs" % name)
                print("not recorded: %d of %d pictures differ between two runs of the same build"
                      % (len(apart), len(set(found) | set(again))))
                return 1
        with open(expected_path, "w", encoding="utf-8", newline="\n") as handle:
            for name, crc in found.items():
                handle.write("%s %s\n" % (name, crc))
        try:
            shown = os.path.relpath(expected_path)
        except ValueError:                  # (on another drive than the current directory)
            shown = expected_path
        print("recorded %d pictures in %s" % (len(found), shown))
        return 0
    expected = {}
    with open(expected_path, encoding="utf-8") as handle:
        for line in handle:
            name, crc = line.split()
            expected[name] = crc
    changed = [name for name in expected if found.get(name) != expected[name]]
    extra = [name for name in found if name not in expected]
    for name in changed:
        print("  %s: %s" % (name, "missing" if name not in found else "changed"))
    for name in extra:
        print("  %s: new" % name)
    print("%d of %d pictures as recorded" % (len(expected) - len(changed), len(expected)))
    return 1 if changed or extra else 0


if __name__ == "__main__":
    sys.exit(main())
