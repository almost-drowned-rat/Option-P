#!/usr/bin/env python3
"""Find a PAL game's 50-Hz logic-rate sites: the instructions whose values the NTSC game has at 60 (consolidation A.2).

    python engine/tools/rate_sites.py diff NTSC.elf PAL.elf             # the sites, one line each
    python engine/tools/rate_sites.py diff NTSC.elf PAL.elf --json      # a game.json "logic_rate" draft
    python engine/tools/rate_sites.py scan PAL.elf [NTSC.elf]           # rate-looking constants, counted

God of War II and God of War found their sites this way (their ports' tools/analysis/immdiff.py, luidiff.py and
tools/m3/immscan.py, 2026-11-23 / 12-13 - three scripts, once here). `diff` lines the two executables up by unique
8-word windows whose immediates and jump targets are masked, then keeps the instructions that are equal except for
the immediate, where the pair is a rate pair:

    addiu / ori      50 -> 60, 25 -> 30, 11520 -> 9610                      rate_int  (the PAL value 50: Int)
    lui (a float)    NTSC / PAL = 1.2: 50.0 -> 60.0                          rate_hi
                     NTSC / PAL = 1/1.2: 1/50 -> 1/60                        recip_hi
                     NTSC / PAL = 1/1.44: 1/2500 -> 1/3600                   recip_sq_hi
                     115.2 -> 96.1 (Timer0 ticks a blank / 100)              timer0_hi
    ori              the low half of a site's lui (same register, the next 4 instructions)  the _lo of its kind

Then the PAL instructions the alignment did not place (code that differs between the two) holding a site's constant
(lui 50.x, 1/50, 1/2500, 115.2 and their ori), or placed against an instruction that is no rate pair: listed as
"unaligned" - most are sites, some are not. Those the NTSC game has unchanged are left out, except 115.2 (PAL's
Timer0 rate: God of War's US executable holds it too at the aligned place, its port still converts it).
Checked on God of War (US SCUS_973.99 vs EU SCES_531.33, 2026-12-14): 30 of its port's 30 sites, one extra (an ori
after a 50.0 that the port leaves alone).

The draft is where a port starts, not its table: every site still needs reading (God of War II's 0x21B084 is a
50.0 that is not a rate - the red souls, kept), and the data words (fps / 1/fps written at start) are not found here.
The game.json form is ps2decomp/logic_rate.py's; tools/logic_rate_sites.py writes the port's table from it.
`scan` needs no NTSC disc: the constants a rate site usually holds, with their addresses, in one executable or two.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ps2decomp.elf import ElfFile  # noqa: E402

WINDOW = 8
# Opcodes with a 16-bit immediate (masked for the alignment), and the branch opcodes (their offsets differ too).
IMMEDIATE = {9, 10, 11, 12, 13, 15, 35, 43, 49, 57, 32, 33, 36, 37, 40, 41, 55, 63, 24, 25}
BRANCH = {1, 4, 5, 6, 7, 20, 21, 22, 23}
ADDIU, ORI, LUI = 9, 13, 15
INT_PAIRS = {(60, 50), (30, 25), (9610, 11520), (120, 100)}
TIMER0 = (0x42C0, 0x42E6)                  # lui 96.1 (NTSC) / 115.2 (PAL)
SCAN_LUI = {0x4248: "50.x", 0x4270: "60.x", 0x42E6: "115.2 Timer0/100 PAL", 0x42C0: "96.x Timer0/100 NTSC",
            0x4634: "11520.0", 0x4616: "9610.0", 0x3CA3: "1/50", 0x3C88: "1/60", 0x3D23: "1/25",
            0x3D08: "1/30", 0x41C8: "25.0", 0x41F0: "30.0", 0x39D1: "1/2500", 0x3991: "1/3600"}
SCAN_INT = {11520, 9610}
# PAL constants a site holds, for the pass over what the alignment did not place (code that differs between the two
# executables: GoW 1, 13 of its 30 sites).
UNALIGNED = {0x4248: "rate_hi", 0x3CA3: "recip_hi", 0x39D1: "recip_sq_hi", 0x42E6: "timer0_hi"}


def words(path: str):
    """(address, [u32]) of the executable's code: its executable sections in address order, as one run."""
    elf = ElfFile.load(path)
    sections = sorted(elf.exec_sections, key=lambda s: s.addr)
    if not sections:
        raise ValueError("%s: no executable section" % path)
    base = sections[0].addr
    end = max(s.addr + s.size for s in sections)
    image = bytearray(end - base)
    for s in sections:
        data = elf.section_data(s)
        image[s.addr - base:s.addr - base + len(data)] = data
    return base, list(struct.unpack_from("<%dI" % (len(image) // 4), image))


def mask(word: int) -> int:
    op = word >> 26
    if op in (2, 3):
        return op << 26
    if op in IMMEDIATE or op in BRANCH:
        return word & 0xFFFF0000
    return word


def as_float(high: int) -> float:
    return struct.unpack("<f", struct.pack("<I", high << 16))[0]


def align(ntsc, pal):
    """Per NTSC index the PAL index of the same instruction (None where no unique window placed it yet)."""
    masked_n = [mask(w) for w in ntsc]
    masked_p = [mask(w) for w in pal]
    index = collections.defaultdict(list)
    for i in range(len(masked_p) - WINDOW + 1):
        index[tuple(masked_p[i:i + WINDOW])].append(i)
    out, delta = [], None
    for i in range(len(ntsc)):
        if i + WINDOW <= len(ntsc):
            hit = index.get(tuple(masked_n[i:i + WINDOW]))
            if hit and len(hit) == 1:
                delta = hit[0] - i
        j = None if delta is None else i + delta
        out.append(j if j is not None and 0 <= j < len(pal) and masked_n[i] == masked_p[j] else None)
    return out


def lui_kind(n: int, p: int):
    if (n, p) == TIMER0:
        return "timer0_hi"
    fn, fp = as_float(n), as_float(p)
    if fn == 0 or fp == 0:
        return None
    ratio = fn / fp
    for kind, want in (("rate_hi", 1.2), ("recip_hi", 1 / 1.2), ("recip_sq_hi", 1 / 1.44)):
        if abs(ratio - want) < 0.01 * want:
            return kind
    return None


def diff(ntsc_path: str, pal_path: str) -> list:
    """The sites, in PAL address order: dicts with pal / ntsc addresses, kind, and the two immediates."""
    nbase, ntsc = words(ntsc_path)
    pbase, pal = words(pal_path)
    where = align(ntsc, pal)
    found = {}
    for i, j in enumerate(where):
        if j is None or ntsc[i] == pal[j]:
            continue
        op = ntsc[i] >> 26
        n, p = ntsc[i] & 0xFFFF, pal[j] & 0xFFFF
        kind = None
        if op in (ADDIU, ORI) and (n, p) in INT_PAIRS:
            kind = "rate_int"
        elif op == LUI:
            kind = lui_kind(n, p)
        if kind:
            found[j] = {"pal": pbase + 4 * j, "ntsc": nbase + 4 * i, "kind": kind,
                        "op": {ADDIU: "addiu", ORI: "ori", LUI: "lui"}[op], "pal_value": p, "ntsc_value": n}
    ntsc_at = {j: i for i, j in enumerate(where) if j is not None}
    # The rest: PAL instructions holding a site's constant that the alignment did not place, or placed against an
    # NTSC instruction that is no rate pair (a masked lui matches any lui of its register: a stale offset lands
    # there). Left out: those the NTSC game has unchanged (it keeps 50 there: no site). Some are not sites - flagged.
    for j, w in enumerate(pal):
        i = ntsc_at.get(j)
        timer0 = (w & 0xFFFF) == TIMER0[1]    # 115.2 is PAL's Timer0 rate even where both games hold it (GoW 1)
        if j not in found and w >> 26 == LUI and (w & 0xFFFF) in UNALIGNED and (i is None or ntsc[i] != w or timer0):
            found[j] = {"pal": pbase + 4 * j, "ntsc": None, "kind": UNALIGNED[w & 0xFFFF], "op": "lui",
                        "pal_value": w & 0xFFFF, "ntsc_value": None}
    # A site's low half: an ori of the same register within the next 4 instructions (changed, where it is placed).
    for j, site in list(found.items()):
        if site["op"] != "lui":
            continue
        reg = (pal[j] >> 16) & 31
        for k in range(j + 1, min(j + 5, len(pal))):
            w = pal[k]
            if w >> 26 == ORI and (w >> 21) & 31 == reg and (w >> 16) & 31 == reg:
                i = ntsc_at.get(k)
                if site["ntsc"] is None:
                    i = None                                    # an unaligned site's half: unaligned too
                if k not in found and (i is None or ntsc[i] != w):
                    found[k] = {"pal": pbase + 4 * k, "ntsc": None if i is None else nbase + 4 * i,
                                "kind": site["kind"].replace("_hi", "_lo"), "op": "ori",
                                "pal_value": w & 0xFFFF, "ntsc_value": None if i is None else ntsc[i] & 0xFFFF}
                break
    return [found[j] for j in sorted(found)]


def describe(site: dict) -> str:
    def value(v):
        if v is None:
            return "?"
        return "%g" % as_float(v) if site["op"] == "lui" else "0x%04X" % v if site["op"] == "ori" else "%d" % v
    return "%s %s -> %s" % (site["op"], value(site["pal_value"]), value(site["ntsc_value"]))


def draft(sites: list) -> dict:
    out = []
    for site in sites:
        entry = {"at": "0x%08X" % site["pal"], "site": site["kind"],
                 "what": describe(site) + (" (check)" if site["ntsc"] is not None else " (unaligned: check)")}
        if site["kind"] == "rate_lo":
            entry["fraction"] = 0.0
            entry["what"] += " - give its fraction"
        out.append(entry)
    return {"sites": out, "words": []}


def scan(path: str) -> dict:
    """{label: [addresses]} of rate-looking constants in one executable's code."""
    base, code = words(path)
    found = collections.defaultdict(list)
    for i, w in enumerate(code):
        op, imm = w >> 26, w & 0xFFFF
        if op == LUI and imm in SCAN_LUI:
            found["lui " + SCAN_LUI[imm]].append(base + 4 * i)
        elif op in (ADDIU, ORI) and imm in SCAN_INT:
            found["%s %d" % ("addiu" if op == ADDIU else "ori", imm)].append(base + 4 * i)
    return found


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    d = sub.add_parser("diff", help="NTSC vs PAL: the rate sites")
    d.add_argument("ntsc")
    d.add_argument("pal")
    d.add_argument("--json", action="store_true", help="print a game.json \"logic_rate\" draft")
    s = sub.add_parser("scan", help="rate-looking constants in one executable (or two, side by side)")
    s.add_argument("elf")
    s.add_argument("other", nargs="?")
    args = ap.parse_args(argv)
    try:
        if args.command == "diff":
            sites = diff(args.ntsc, args.pal)
            if args.json:
                print(json.dumps({"logic_rate": draft(sites)}, indent=2))
            else:
                for site in sites:
                    ntsc = "unaligned " if site["ntsc"] is None else "0x%08X" % site["ntsc"]
                    print("PAL 0x%08X  NTSC %s  %-12s %s" % (site["pal"], ntsc, site["kind"], describe(site)))
                print("rate_sites: %d sites (read each; data words are not found here)" % len(sites))
            return 0
        first = scan(args.elf)
        second = scan(args.other) if args.other else {}
        for label in sorted(set(first) | set(second)):
            here = first.get(label, [])
            line = "%-26s %3d" % (label, len(here))
            if args.other:
                line += "  other %3d" % len(second.get(label, []))
            print(line + "   " + " ".join("%X" % a for a in here[:14]))
        return 0
    except (OSError, ValueError) as error:
        print("rate_sites: %s" % error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
