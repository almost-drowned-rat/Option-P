#!/usr/bin/env python3
"""Static pointer scan (the standing rule "run-time code from the disc, by content", the main executable's part;
consolidation C.10: God of War II's tools/analysis/ptrscan.py, copied to God of War 1 with only the game's path
changed - here once, for every game).

Every pointer into the executable's code - aligned data words outside the code, and lui + addiu/ori pairs inside
it - checked against the translated functions (the analysis's build/functions.json). A pointer that lands on code
no function starts at is a function the translation may lack (reached only through that pointer), unless it points
into a function's body (a jump-table case, a return address) - those are listed apart, by function.

    python engine/tools/ptrscan.py --game games/<g> [--out <file>]

Read only (the old copies wrote build/ptrscan.txt; --out writes the same text where asked).
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import struct
import sys
from collections import defaultdict

LOADSTORE_KEEP = (0x2B, 0x23, 0x29, 0x28, 0x3F, 0x37, 0x31, 0x39)   # sw lw sh sb sd ld lwc1 swc1: the base kept


def sections(elf: bytes):
    """(code, data): [(addr, end, file offset, name)] - code = .text (executable); data = allocated with file bytes
    (an executable section other than .text counts as data: God of War II's .data holds VU microcode)."""
    shoff, = struct.unpack_from("<I", elf, 0x20)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x2E)

    def sh(i):
        return struct.unpack_from("<10I", elf, shoff + i * shentsize)
    strtab = sh(shstrndx)

    def secname(off):
        s = elf[strtab[4] + off:]
        return s[:s.index(b"\0")].decode()
    code, data = [], []
    for i in range(shnum):
        name, typ, flags, addr, off, size = sh(i)[:6]
        if not flags & 2 or not addr or not size:
            continue
        n = secname(name)
        if flags & 4 and n == ".text":
            code.append((addr, addr + size, off, n))
        elif flags & 4 or typ != 8:             # (8: NOBITS)
            data.append((addr, addr + size, off, n))
    return code, data


def scan(elf: bytes, functions: list):
    """(code, data, hits {target: [(kind, where)]}, new starts [(target, None)], bodies [(target, function index)])."""
    starts = [f["addr"] for f in functions]
    ends = [f["end"] for f in functions]
    startset = set(starts)
    code, data = sections(elf)
    lo, hi = min(c[0] for c in code), max(c[1] for c in code)

    def in_code(a):
        return any(c[0] <= a < c[1] for c in code)

    def owner(a):
        i = bisect.bisect_right(starts, a) - 1
        return i if i >= 0 and a < ends[i] else None

    hits = defaultdict(list)
    for s, e, off, n in data:
        for k in range(0, (e - s) & ~3, 4):
            w, = struct.unpack_from("<I", elf, off + k)
            if lo <= w < hi and not w & 3 and in_code(w):
                hits[w].append(("data:" + n, s + k))
    for s, e, off, n in code:
        words = struct.unpack_from("<%dI" % ((e - s) // 4), elf, off)
        for k, w in enumerate(words):
            if w >> 26 != 0x0F:                 # lui
                continue
            rt, up = (w >> 16) & 31, (w & 0xFFFF) << 16
            for j in range(k + 1, min(k + 12, len(words))):
                v = words[j]
                op = v >> 26
                if op in (0x09, 0x0D) and (v >> 21) & 31 == rt:     # addiu / ori from the lui's register
                    imm = v & 0xFFFF
                    t = (up + (imm - 0x10000 if op == 0x09 and imm & 0x8000 else imm)) & 0xFFFFFFFF
                    if lo <= t < hi and not t & 3 and in_code(t):
                        hits[t].append(("lui+%s" % ("addiu" if op == 0x09 else "ori"), s + j * 4))
                    break
                if (v >> 16) & 31 == rt and op not in LOADSTORE_KEEP:
                    break                       # the register was overwritten (loads / stores through it keep it)
    new_starts, bodies = [], []
    for t in sorted(hits):
        if t in startset:
            continue
        i = owner(t)
        (bodies if i is not None else new_starts).append((t, i))
    return code, data, hits, new_starts, bodies, starts


def report(code, data, hits, new_starts, bodies, starts) -> list:
    startset = set(starts)
    out = ["code 0x%08X-0x%08X in %s; data sections %s" % (min(c[0] for c in code), max(c[1] for c in code),
                                                          [c[3] for c in code], [d[3] for d in data]),
           "pointer targets into code: %d distinct; on a function start: %d; into a function body: %d; "
           "on code no function covers: %d" % (len(hits), sum(1 for t in hits if t in startset), len(bodies),
                                               len(new_starts)),
           "", "== on code no function covers (would be missing functions) =="]
    for t, _ in new_starts:
        out.append("0x%08X  %s" % (t, ", ".join("%s@0x%08X" % h for h in hits[t][:4])))
    out += ["", "== into a function body (jump-table cases, mid-function labels) - by function =="]
    by = defaultdict(list)
    for t, i in bodies:
        by[starts[i]].append(t)
    for f in sorted(by):
        kinds = sorted({h[0] for t in by[f] for h in hits[t]})
        out.append("0x%08X: %d targets (%s)" % (f, len(by[f]), ", ".join(kinds)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--game", required=True, help="the game's folder")
    ap.add_argument("--out", help="write the report here too")
    args = ap.parse_args(argv)
    with open(os.path.join(args.game, "game.json"), encoding="utf-8") as h:
        data = json.load(h)
    with open(os.path.join(args.game, data.get("extracted", "extracted"), data["executable"]), "rb") as h:
        elf = h.read()
    with open(os.path.join(args.game, data.get("build", "build"), "functions.json"), encoding="utf-8") as h:
        functions = sorted(json.load(h)["functions"], key=lambda f: f["addr"])
    lines = report(*scan(elf, functions))
    print("\n".join(lines))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as h:
            h.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
