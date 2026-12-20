#!/usr/bin/env python3
"""A port's versions of one title (consolidation C.15; port rule R49, the maintainer 2026-11-01): a player plays
the one disc they own; development may need several. Read only.

Option P keeps one games/<folder> (one game.json, one exe) per version; the folders of one title are the versions
(Zone of the Enders: zoe = PAL SLES-50111, zoe_us = US SLUS-20148). For each title with its versions this lists
the disc each one is made for - its executable, region and video mode, the extracted executable's SHA-256 (the
list option-c's porting guide asks for) - and checks:

  V1  FAIL  two versions name the same executable (a disc can only be one of them)
  V2  FAIL  the disc image's SYSTEM.CNF boots another executable than game.json names (a .chd is not read here:
            NOTE); or its VMODE disagrees with the executable's region (a PAL serial on an NTSC disc)
  V3  FAIL  the extracted executable is missing (nothing to hash: the version cannot be built as it stands)
  V4  NOTE  a serial whose region is not known here

    python engine/tools/versions.py [--games <folder with the games' folders>] [--title "Zone of the Enders"]

Exit 1 on a FAIL. Option C's other half - several versions linked into ONE development exe - is not in Option P
(each version its own build); --list says so once per title with several versions, for P's decision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
sys.path.insert(0, ENGINE)

from ps2decomp.iso9660 import Iso9660  # noqa: E402

# serial prefix -> (region, the video mode its discs boot in)
REGIONS = {"SLUS": ("US", "NTSC"), "SCUS": ("US", "NTSC"), "PBPX": ("JP", "NTSC"),
           "SLES": ("EU", "PAL"), "SCES": ("EU", "PAL"), "SCED": ("EU", "PAL"),
           "SLPM": ("JP", "NTSC"), "SLPS": ("JP", "NTSC"), "SCPS": ("JP", "NTSC"), "SCAJ": ("Asia", "NTSC"),
           "SLAJ": ("Asia", "NTSC"), "SLKA": ("Korea", "NTSC"), "SCKA": ("Korea", "NTSC")}


def region(executable: str):
    return REGIONS.get(executable[:4].upper())


def disc_boot(iso_path: str):
    """(BOOT2 executable, VMODE or None) from the disc's SYSTEM.CNF."""
    with Iso9660.open(iso_path) as iso:
        text = iso.read_file(iso.find("SYSTEM.CNF")).decode("ascii", "replace")
    boot = re.search(r"BOOT2\s*=\s*cdrom0?:\\?([^;\s]+)", text, re.I)
    vmode = re.search(r"VMODE\s*=\s*(\w+)", text, re.I)
    return (boot.group(1) if boot else None), (vmode.group(1).upper() if vmode else None)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_versions(games: str) -> dict:
    """{title: [version dict]} for every games/<folder>/game.json."""
    out = {}
    for name in sorted(os.listdir(games)):
        folder = os.path.join(games, name)
        try:
            with open(os.path.join(folder, "game.json"), encoding="utf-8") as h:
                data = json.load(h)
        except (OSError, ValueError):
            continue
        if data.get("overlay"):
            continue                                    # an overlay is part of its base game, not a version
        exe = data.get("executable", "")
        iso = data.get("iso")
        out.setdefault(data.get("title") or data.get("name", name), []).append({
            "folder": name, "path": folder, "executable": exe, "version": data.get("version", ""),
            "iso": os.path.normpath(os.path.join(folder, iso)) if iso else None,
            "elf": os.path.join(folder, data.get("extracted", "extracted"), exe)})
    return out


def check(versions: list, read_disc=disc_boot) -> list:
    """[(FAIL | NOTE, folder, text)] for one title's versions; fills each version's region / disc / sha256."""
    out = []
    seen = {}
    for v in versions:
        exe = v["executable"]
        if exe in seen:
            out.append(("FAIL", v["folder"], "V1 %s is also %s's executable" % (exe, seen[exe])))
        seen.setdefault(exe, v["folder"])
        r = region(exe)
        v["region"], v["mode"] = r if r else ("?", "?")
        if not r:
            out.append(("NOTE", v["folder"], "V4 %s: a serial whose region is not known here" % exe))
        v["sha256"] = sha256(v["elf"]) if os.path.exists(v["elf"]) else None
        if not v["sha256"]:
            out.append(("FAIL", v["folder"], "V3 %s missing (extract it from the disc: tools/init_game.py)" % v["elf"]))
        iso = v["iso"]
        v["disc"] = None
        if not iso or not os.path.exists(iso):
            out.append(("NOTE", v["folder"], "V2 no disc image at %s: not compared" % iso))
        elif not iso.lower().endswith(".iso"):
            out.append(("NOTE", v["folder"], "V2 %s: not an .iso, not read here" % os.path.basename(iso)))
        else:
            boot, vmode = read_disc(iso)
            v["disc"] = (boot, vmode)
            if boot and boot.upper() != exe.upper():
                out.append(("FAIL", v["folder"], "V2 the disc boots %s, game.json names %s" % (boot, exe)))
            if vmode and r and vmode != r[1]:
                out.append(("FAIL", v["folder"], "V2 the disc's VMODE is %s, a %s serial's is %s" % (vmode, exe, r[1])))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--games", default=os.path.join(ENGINE, "..", "games"), help="the folder of the games' folders")
    ap.add_argument("--title", help="this title only")
    args = ap.parse_args(argv)
    titles = load_versions(os.path.abspath(args.games))
    if args.title:
        titles = {t: v for t, v in titles.items() if t == args.title}
    if not titles:
        print("versions: no games in %s" % args.games)
        return 2
    fails = 0
    for title, versions in sorted(titles.items()):
        found = check(versions)
        print("%s: %d version(s)" % (title, len(versions)))
        for v in versions:
            disc = "disc %s %s" % v["disc"] if v["disc"] else "disc not read"
            print("  %-10s %-12s %-5s %-4s %-12s sha256 %s  (%s)" % (
                v["folder"], v["executable"], v["region"], v["mode"], v["version"] or "-",
                (v["sha256"] or "-")[:16], disc))
        for level, folder, text in found:
            print("  %s  %s: %s" % (level, folder, text))
            fails += level == "FAIL"
        if len(versions) > 1:
            print("  OPEN  several versions, each its own build: option-c links them into one development exe "
                  "(R49) - not in Option P; P's decision")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
