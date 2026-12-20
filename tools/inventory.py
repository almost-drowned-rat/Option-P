#!/usr/bin/env python3
"""Before M0: a new title's fixed inventory from its disc and executable, and the questions for the maintainer.

    python engine/tools/inventory.py --game games/<name>                  # game.json's disc and executable
    python engine/tools/inventory.py --iso <disc image> [--elf <executable>] [--out docs/inventory.md]

Read only; seconds. Consolidation A.22 (Option C's "questions before M0, a fixed inventory"; R41 movie skip). Every
port so far found these by hand, some late: PAL video mode and language (the pre-check rules), the IOP modules to run
(God of War 1, "IOP modules listed but never run"), the code the start-up copies into the kernel (both God of War
games met it in their first boot), the archives that hold run-time code (ZOE's stage code in ZOE.DAT, found in
play). The inventory names each; the questions are what only the maintainer decides, asked once before M0 - his
answers go into the game's docs/FINDINGS.md under "Before M0" (bringup.md section 0).

The inventory is a first look, not a verdict: "chosen at run time" or "none found" is a question for the first runs.
"""

from __future__ import annotations

import argparse
import collections
import os
import re
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import versions  # noqa: E402
from ps2decomp import copies  # noqa: E402
from ps2decomp import game as game_config  # noqa: E402
from ps2decomp.elf import ElfFile  # noqa: E402
from ps2decomp.iso9660 import Iso9660, IsoError  # noqa: E402

# Syscall stubs (addiu $v1, $zero, N; syscall) the pre-checks look for.
SET_GS_CRT, GET_OSD_CONFIG = 0x02, 0x4B
MODES = {2: "NTSC", 3: "PAL", 0x50: "VESA/480p (DTV)", 0x52: "480p (DTV 640x480)", 0x1C: "VESA"}

# What an IOP module's name says about the port's work (rules: rumble in every port; the toolkit's IOP side).
MODULE_KINDS = [
    ("controller", re.compile(r"^(X?PADMAN|DBCMAN|DS[12]\w*|SIO2(MAN|D)|PADMAN\w*)", re.I)),
    ("memory card", re.compile(r"^(X?MCMAN|X?MCSERV|MC2_\w+|MCX\w*)", re.I)),
    ("sound", re.compile(r"^(989\w+|LIBSD|SDRDRV|MODHSYN|MODMIDI|MODSEIN|SMPD\w*|\w*SND\w*)", re.I)),
    ("disc / files", re.compile(r"^(CDVD\w*|IOPRP\w*|FILEIO|CDVDSTM)", re.I)),
    ("network / USB / HDD", re.compile(r"^(DEV9|NETMAN|SMAP|USBD|ATAD|HDD|PFS|INET\w*)", re.I)),
]
MOVIE_EXT = {".PSS", ".PSM", ".IPU", ".M2V", ".MPG", ".PMF", ".STR"}
AUDIO_EXT = {".VAG", ".VB", ".VH", ".BD", ".HD", ".SQ", ".ADS", ".ADPCM", ".SNG", ".VAB"}
CODE_EXT = {".ELF", ".IRX", ".ERX", ".BIN", ".OVL", ".RLX"}

QUESTIONS = [
    ("Versions", "Which discs of the title does he own and want ported (regions, revisions, language discs)? A "
     "player uses exactly one; the dev build takes every version in one tree (multi-version rule). The inventory "
     "above lists this disc's region and boot executable; each other version gets its own inventory."),
    ("Movie skip", "Does the game let the player skip its movies and scenes itself (Start, X)? If it does, the port "
     "adds no skip of its own (R41: movie skip only where the game lacks it); if it does not, the port's double-press "
     "skip is a RECOMP OPTIONS line. Answer from his own play of the original, or the first boot shows it."),
    ("Video mode and rate", "From the pre-check above: the mode the game asks for (PAL 50 Hz fixed, NTSC, a choice, "
     "or chosen at run time). Which frame rate does he want as the port's default (60 Hz for a PAL title means its "
     "logic constants and movie cadence, as God of War 1 / II), and is 120 Hz a goal?"),
    ("Languages", "From the pre-check: whether the game reads the console's language (GetOsdConfigParam) or asks in "
     "its own menu. Which languages must the port offer, and from which disc (PAL multi-language, JP voices)?"),
    ("Controller", "From the IOP modules: the pad library (DBCMAN, PADMAN, XPADMAN) - rumble in every port. Any "
     "control he wants differently from the original (inverted axes, button swap)?"),
    ("Anything else", "Known bugs of the original he wants kept or fixed, difficulty, cut content, anything he wants "
     "first: asked once here, so M0 starts with his decisions instead of meeting them in play."),
]


def syscall_stubs(words: dict, number: int) -> list:
    return [a for a, w in sorted(words.items()) if w == 0x24030000 | number and words.get(a + 4) == 0x0000000C]


def callers(words: dict, target: int, tail: bool = False) -> list:
    """jal (and with tail, j) sites of target."""
    index = (target >> 2) & 0x03FFFFFF
    wanted = {0x0C000000 | index} | ({0x08000000 | index} if tail else set())
    return [a for a, w in sorted(words.items()) if w in wanted]


def function_start(words: dict, at: int, limit: int = 0x4000) -> int:
    """The first instruction after the `jr $ra` + delay slot before `at` (the start of the function holding it)."""
    a = at
    while a > at - limit:
        if words.get(a - 8) == 0x03E00008:
            return a
        a -= 4
    return at


def elf_facts(elf: ElfFile) -> dict:
    """The executable's pre-checks: SetGsCrt (video mode), GetOsdConfigParam (language), start-up copies, VU code."""
    words = {}
    for section in elf.sections:
        if section.is_alloc and section.is_exec and section.size:
            blob = elf.section_data(section)
            for k in range(0, len(blob) - 3, 4):
                words[section.addr + k] = struct.unpack_from("<I", blob, k)[0]
    facts = {"sections": [(s.name, s.addr, s.size) for s in elf.sections if s.is_alloc and s.size]}
    modes, wrapped = [], []
    for stub in syscall_stubs(words, SET_GS_CRT):
        for site in callers(words, stub, tail=True):
            regs = copies._arguments(words.get, site)
            if words[site] >> 26 == 0x03 and 5 in regs:                    # a direct call with a constant mode
                modes.append((site, regs.get(4), regs.get(5), regs.get(6)))  # interlace, mode, field
                continue
            # The mode comes from the caller's caller (sceGsResetGraph(mode, interlace, omode, ffmode): omode in $a2
            # = 2 NTSC / 3 PAL): the wrapper's callers with their constant arguments.
            wrapper = function_start(words, site)
            for up in callers(words, wrapper):
                regs = copies._arguments(words.get, up)
                entry = (wrapper, up, [regs.get(r) for r in (4, 5, 6, 7)])
                if entry not in wrapped:                    # (a wrapper reaching the stub twice: one line a caller)
                    wrapped.append(entry)
    facts["gscrt_stubs"] = syscall_stubs(words, SET_GS_CRT)
    facts["gscrt_calls"] = modes
    facts["gscrt_wrapped"] = wrapped
    osd = syscall_stubs(words, GET_OSD_CONFIG)
    facts["osd_stubs"] = osd
    facts["osd_calls"] = sum(len(callers(words, s)) for s in osd)
    facts["copies"] = copies.find(elf)
    facts["vu_sections"] = [s.name for s in elf.sections if s.name.upper().startswith(".DVP") or "VU" in s.name.upper()]
    return facts


def disc_facts(iso_path: str) -> dict:
    """SYSTEM.CNF, every file by kind, the IOP modules, the biggest files (archives that may hold run-time code)."""
    with Iso9660.open(iso_path) as iso:
        cnf = iso.read_file(iso.find("SYSTEM.CNF")).decode("ascii", "replace")
        files = [(r.path, r.size) for r in iso.walk() if not r.is_dir]
    boot = re.search(r"BOOT2\s*=\s*cdrom0?:\\?([^;\s]+)", cnf, re.I)
    vmode = re.search(r"VMODE\s*=\s*(\w+)", cnf, re.I)
    kinds = collections.defaultdict(list)
    for path, size in files:
        ext = os.path.splitext(path)[1].upper()
        kind = ("movies" if ext in MOVIE_EXT else "audio" if ext in AUDIO_EXT else "code" if ext in CODE_EXT
                else "other")
        kinds[kind].append((path, size))
    modules = sorted({os.path.basename(p).upper() for p, _ in files if p.upper().endswith((".IRX", ".IMG"))})
    return {"boot": boot.group(1) if boot else None, "vmode": vmode.group(1).upper() if vmode else None,
            "files": files, "kinds": dict(kinds), "modules": modules,
            "biggest": sorted(files, key=lambda f: -f[1])[:6]}


def module_kinds(modules: list) -> dict:
    out = collections.OrderedDict((name, []) for name, _ in MODULE_KINDS)
    out["other"] = []
    for module in modules:
        stem = os.path.splitext(module)[0]
        for name, pattern in MODULE_KINDS:
            if pattern.match(stem):
                out[name].append(module)
                break
        else:
            out["other"].append(module)
    return out


def mb(size: int) -> str:
    return "%.1f MB" % (size / 1048576.0)


def report(executable: str, disc: dict, facts: dict, disc_note: str = None) -> list:
    lines = ["# %s: inventory before M0 (inventory.py, %s)" % (executable, time.strftime("%Y-%m-%d")), ""]
    region = versions.region(executable) if executable else None
    lines.append("## Disc and executable")
    lines.append("")
    if disc_note:
        lines.append("- Note: " + disc_note)
    if disc:
        lines.append("- Boot executable (SYSTEM.CNF BOOT2): %s; VMODE: %s" % (disc["boot"], disc["vmode"] or "not set"))
        lines.append("- Files: %d, %s" % (len(disc["files"]), mb(sum(s for _, s in disc["files"]))))
    lines.append("- Region from the executable's name: %s" % (
        "%s, %s" % region if region else "unknown prefix - check versions.py REGIONS"))
    if facts:
        lines.append("- Loaded sections: %s" % ", ".join("%s 0x%08X (%s)" % (n, a, mb(s)) for n, a, s in facts["sections"]))
        if facts["vu_sections"]:
            overlays = sum(1 for name in facts["vu_sections"] if ".overlay" in name.lower())
            lines.append("- VU microcode: %d section(s), %d of them .DVP overlays%s (the toolkit reads them whole)" % (
                len(facts["vu_sections"]), overlays,
                ", with .DVP.ovlytab" if any(n.lower() == ".dvp.ovlytab" for n in facts["vu_sections"]) else ""))
    lines.append("")
    if facts:
        lines += ["## Pre-checks (rules: PAL video mode, PAL language)", ""]
        if not facts["gscrt_stubs"]:
            lines.append("- Video mode: no SetGsCrt stub - the mode is set elsewhere (a library's own call): look at "
                         "the first boot's sceGsResetGraph")
        for site, interlace, mode, field in facts["gscrt_calls"]:
            what = MODES.get(mode, "chosen at run time" if mode is None else "mode %d" % mode)
            lines.append("- Video mode: SetGsCrt called at 0x%08X with mode %s (interlace %s, field %s)"
                         % (site, what, "?" if interlace is None else interlace, "?" if field is None else field))
        for wrapper, up, args in facts["gscrt_wrapped"]:
            shown = ", ".join("?" if v is None else str(v) for v in args)
            omode = args[2]
            lines.append("- Video mode: SetGsCrt through 0x%08X (sceGsResetGraph or a wrapper), called at 0x%08X with "
                         "$a0-$a3 = %s%s" % (wrapper, up, shown, " - $a2 = %s if this is sceGsResetGraph" % MODES[omode]
                                             if omode in MODES else " - the mode chosen at run time (a variable): "
                                             "the first boot's sceGsResetGraph shows it" if omode is None else ""))
        if facts["gscrt_stubs"] and not facts["gscrt_calls"] and not facts["gscrt_wrapped"]:
            lines.append("- Video mode: SetGsCrt stub at %s, reached through a pointer only - the first boot's "
                         "sceGsResetGraph shows the mode" % ", ".join("0x%08X" % s for s in facts["gscrt_stubs"]))
        if facts["osd_stubs"]:
            lines.append("- Language: GetOsdConfigParam stub at %s, %d call(s): the game reads the console's language "
                         "(the host reports it from the player's setting)" % (
                             ", ".join("0x%08X" % s for s in facts["osd_stubs"]), facts["osd_calls"]))
        else:
            lines.append("- Language: no GetOsdConfigParam - the game asks in its own menu or has one language")
        if facts["copies"]:
            lines.append("- Code the start-up copies into the kernel (ps2decomp.copies; translated in the first "
                         "build): " + "; ".join("0x%08X from 0x%08X%s" % (c.run, c.source, "" if c.returns
                                                                            else " (kernel glue)")
                                                for c in facts["copies"]))
        else:
            lines.append("- Code the start-up copies into the kernel: none")
        lines.append("")
    if disc:
        lines += ["## IOP modules on the disc (game.json iop_modules: the ones the game loads must also run)", ""]
        for kind, names in module_kinds(disc["modules"]).items():
            if names:
                lines.append("- %s: %s" % (kind, ", ".join(names)))
        if not disc["modules"]:
            lines.append("- none on the disc (inside an archive, or the BIOS's own)")
        lines += ["", "## Content", ""]
        for kind in ("movies", "audio", "code"):
            found = disc["kinds"].get(kind, [])
            if found:
                exts = collections.Counter(os.path.splitext(p)[1].upper() for p, _ in found)
                lines.append("- %s: %d (%s), %s" % (kind, len(found), ", ".join("%s %d" % e for e in exts.most_common()),
                                                     mb(sum(s for _, s in found))))
        lines.append("- Biggest files (archives: scan them for run-time code before the first build - rule \"runtime "
                     "code from the disc, by content\"): " + ", ".join("%s %s" % (p, mb(s)) for p, s in disc["biggest"]))
        lines.append("")
    lines += ["## Questions for the maintainer before M0", "",
              "Asked once, all together; his answers go into docs/FINDINGS.md under \"Before M0\".", ""]
    for number, (topic, text) in enumerate(QUESTIONS, 1):
        lines.append("%d. **%s.** %s" % (number, topic, text))
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--game", help="the game's folder (game.json's disc and executable)")
    parser.add_argument("--iso", help="the disc image")
    parser.add_argument("--elf", help="the executable (default: extracted/<executable> or read from the disc)")
    parser.add_argument("--out", help="write the inventory here (default: print it)")
    args = parser.parse_args(argv)
    iso, elf_path, executable = args.iso, args.elf, None
    if args.game:
        game = game_config.load(game_config.resolve(args.game))
        iso = iso or (game.path(game.iso) if game.iso else None)
        elf_path = elf_path or game.elf_path
        executable = game.executable
    if not iso and not elf_path:
        parser.error("--game, --iso or --elf")
    disc, disc_note = None, None
    if iso and os.path.exists(iso):
        try:
            disc = disc_facts(iso)
        except (IsoError, OSError, KeyError, FileNotFoundError) as exc:     # a .chd of a CD, say (ZOE US)
            disc_note = "the disc %s not read (%s): the executable alone below; extract it (isotool.py)" % (iso, exc)
    elif iso:
        disc_note = "no disc at %s (game.json iso): the executable alone below" % iso
    if disc and not executable:
        executable = os.path.basename(disc["boot"] or "")
    elf = None
    if elf_path and os.path.exists(elf_path):
        elf = ElfFile.load(elf_path)
    elif disc and disc["boot"]:
        with Iso9660.open(iso) as image:
            elf = ElfFile(image.read_file(image.find(disc["boot"])))
    lines = report(executable or os.path.basename(elf_path or ""), disc, elf_facts(elf) if elf else None, disc_note)
    text = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        print("inventory: %s" % args.out)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
