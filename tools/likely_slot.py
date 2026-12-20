#!/usr/bin/env python3
"""Likely branches whose delay slot writes a register that the fall-through path reads first (consolidation C.10:
God of War II's tools/analysis/likely_slot.py of 2026-11-25, copied to God of War 1 with only the game's path
changed - here once, for every game).

A likely branch (beql/bnel/blezl/bgtzl/bltzl/bgezl/bltzall/bgezall, bc1fl/bc1tl) runs its delay slot only when it is
taken. If the slot writes rX and the path that falls through reads rX before writing it, the fall-through needs rX's
value from BEFORE the branch - a lifter that counts the slot as always run sees that value as dead and may drop the
instruction that set it (God of War II 2026-11-25 at 0x24B540: `bnel` with `move $a0,$s2` in the slot,
`sw $v0,4($a0)` on the fall-through; `addiu $a0,$sp,0xc0` was dropped - an endless loop in 0x24AC80).

    python engine/tools/likely_slot.py --game games/<g> [--sp]

Lists each site: branch, slot, the first fall-through read, the function, and where the register was last set
before the branch (--sp: only the sites whose value came from addiu ...$sp - the 0x24B540 kind). Integer registers
only ($1..$31; HI/LO and FPRs not followed). The fall-through is followed straight on for up to 48 instructions, up
to and including the first branch or jump (its delay slot too). Reads game.json's executable and the analysis's
build/functions.json; read only.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys


def rw(w):
    """(reads, writes, kind) for an instruction word; kind: 'likely', 'branch', 'jump' or ''."""
    op, rs, rt, rd, fn = w >> 26, (w >> 21) & 31, (w >> 16) & 31, (w >> 11) & 31, w & 63
    R, W = set(), set()
    kind = ""
    if op == 0:                                   # SPECIAL
        if fn in (0x00, 0x02, 0x03, 0x38, 0x3A, 0x3B, 0x3C, 0x3E, 0x3F):      # shifts by sa: rt -> rd
            R, W = {rt}, {rd}
        elif fn == 0x08:                          # jr
            R, kind = {rs}, "jump"
        elif fn == 0x09:                          # jalr
            R, W, kind = {rs}, {rd}, "jump"
        elif fn in (0x0C, 0x0D, 0x0F):            # syscall, break, sync
            pass
        elif fn in (0x10, 0x12):                  # mfhi, mflo
            W = {rd}
        elif fn in (0x11, 0x13):                  # mthi, mtlo
            R = {rs}
        elif fn in (0x18, 0x19, 0x1A, 0x1B):      # mult/multu (R5900: rd too), div/divu
            R, W = {rs, rt}, ({rd} if fn in (0x18, 0x19) else set())
        elif fn in (0x0A, 0x0B):                  # movz, movn: rd kept or replaced - read too
            R, W = {rs, rt, rd}, {rd}
        else:                                     # the three-register ALU ops (and the shifts by register)
            R, W = {rs, rt}, {rd}
    elif op == 1:                                 # REGIMM
        R = {rs}
        if rt in (0x02, 0x03, 0x12, 0x13):
            kind = "likely"
        elif rt in (0x00, 0x01, 0x10, 0x11):
            kind = "branch"
        if rt in (0x10, 0x11, 0x12, 0x13):
            W = {31}
    elif op in (0x02, 0x03):                      # j, jal
        kind = "jump"
        if op == 0x03:
            W = {31}
    elif op in (0x04, 0x05):                      # beq, bne
        R, kind = {rs, rt}, "branch"
    elif op in (0x06, 0x07):                      # blez, bgtz
        R, kind = {rs}, "branch"
    elif op in (0x14, 0x15):                      # beql, bnel
        R, kind = {rs, rt}, "likely"
    elif op in (0x16, 0x17):                      # blezl, bgtzl
        R, kind = {rs}, "likely"
    elif op in (0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x18, 0x19):   # addi(u), slti(u), andi, ori, xori, daddi(u)
        R, W = {rs}, {rt}
    elif op == 0x0F:                              # lui
        W = {rt}
    elif op == 0x11:                              # COP1
        if rs == 0x08:                            # bc1f/bc1t(l)
            kind = "likely" if rt & 2 else "branch"
        elif rs in (0x00, 0x02):                  # mfc1, cfc1
            W = {rt}
        elif rs in (0x04, 0x06):                  # mtc1, ctc1
            R = {rt}
    elif op == 0x12:                              # COP2 (VU0 macro)
        if rs in (0x01, 0x02):                    # qmfc2, cfc2
            W = {rt}
        elif rs in (0x05, 0x06):                  # qmtc2, ctc2
            R = {rt}
        elif rs == 0x08:
            kind = "likely" if rt & 2 else "branch"
    elif op == 0x1C:                              # MMI: rd from rs, rt (most of them)
        R, W = {rs, rt}, {rd}
    elif op in (0x1A, 0x1B, 0x1E, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x37):   # loads: rs -> rt
        R, W = {rs}, {rt}
        if op in (0x1A, 0x1B, 0x22, 0x26):        # ldl/ldr/lwl/lwr merge into rt
            R = {rs, rt}
    elif op in (0x1F, 0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x3F):     # stores
        R = {rs, rt}
    elif op in (0x31, 0x36, 0x39, 0x3E, 0x2F, 0x33):  # lwc1, lqc2, swc1, sqc2, cache, pref: the base only
        R = {rs}
    R.discard(0)
    W.discard(0)
    return R, W, kind


def sites(word_at, functions):
    """[(branch, word, slot, read at, [regs], function, [(reg, set at, word, from $sp)])]."""
    found = []
    for f in functions:
        for x in range(f["addr"], f["end"], 4):
            w = word_at(x)
            if w is None or rw(w)[2] != "likely":
                continue
            slot = word_at(x + 4) or 0
            slot_writes = rw(slot)[1]
            if not slot_writes:
                continue
            live, at, hit_at, hit = set(slot_writes), x + 8, None, None
            for _ in range(48):                   # the fall-through, from x + 8
                ww = word_at(at)
                if ww is None or at >= f["end"]:
                    break
                r, wr, k = rw(ww)
                if r & live:
                    hit_at, hit = at, sorted(r & live)
                    break
                live -= wr
                if not live:
                    break
                if k in ("branch", "jump", "likely"):
                    rs2 = rw(word_at(at + 4) or 0)[0]       # its delay slot reads too (the always-run kinds)
                    if k != "likely" and rs2 & live:
                        hit_at, hit = at + 4, sorted(rs2 & live)
                    break
                at += 4
            if hit is None:
                continue
            # the value the fall-through needs: the register's last write before the branch (16 instructions back)
            prior = []
            for reg in hit:
                a = x - 4
                while a >= f["addr"] and a >= x - 64:
                    pw = word_at(a) or 0
                    if reg in rw(pw)[1]:
                        prior.append((reg, a, pw, (pw >> 26) in (0x09, 0x19) and ((pw >> 21) & 31) == 29))
                        break
                    a -= 4
            found.append((x, w, slot, hit_at, hit, f["addr"], prior))
    return found


def load(game: str):
    """(word_at, functions sorted by address) of a game folder."""
    with open(os.path.join(game, "game.json"), encoding="utf-8") as h:
        data = json.load(h)
    with open(os.path.join(game, data.get("extracted", "extracted"), data["executable"]), "rb") as h:
        elf = h.read()
    with open(os.path.join(game, data.get("build", "build"), "functions.json"), encoding="utf-8") as h:
        functions = sorted(json.load(h)["functions"], key=lambda f: f["addr"])
    phoff, = struct.unpack_from("<I", elf, 0x1C)
    phnum, = struct.unpack_from("<H", elf, 0x2C)
    segs = [s for s in (struct.unpack_from("<6I", elf, phoff + i * 32) for i in range(phnum)) if s[0] == 1]

    def word_at(va):
        for _, off, v, _, fsz, _ in segs:
            if v <= va < v + fsz - 3:
                return struct.unpack_from("<I", elf, off + va - v)[0]
        return None
    return word_at, functions


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--game", required=True, help="the game's folder")
    ap.add_argument("--sp", action="store_true", help="only the sites whose value came from addiu $sp")
    args = ap.parse_args(argv)
    word_at, functions = load(args.game)
    lines = []
    for x, w, slot, at, regs, fa, prior in sites(word_at, functions):
        if args.sp and not any(p[3] for p in prior):
            continue
        lines.append("  %08X %08X slot %08X - fall-through reads $%s at %08X (function %08X)%s" %
                     (x, w, slot, ",$".join(str(r) for r in regs), at, fa,
                      "".join("; $%d set at %08X by %08X%s" % (r, a, pw, " = addiu from $sp" if s else "")
                              for r, a, pw, s in prior)))
    print("%d likely branches whose slot writes a register the fall-through reads first%s:" %
          (len(lines), " (its value from addiu $sp)" if args.sp else ""))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
