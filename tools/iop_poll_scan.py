#!/usr/bin/env python3
"""List the loops of an EE executable that spin on an answer of the IOP.

On the console the IOP runs beside the EE, so a game may simply loop until the
IOP has answered. In a port the IOP only gets its interrupt slices, and such a
loop then holds the game for a whole vertical blank per answer (ZOE US: 66-ms
holds; God of War II: about 7 s of black boot). The host cures a known loop with
`ps2host::AddIopPollSite` (host/include/ps2host/run.h); this preflight finds
the candidates before anybody has to notice the hold in a profile.

A loop here is a short backward branch with a `jal` inside. The result of the
call ($v0) is followed forward to the branch that keeps the loop going, and two
forms are reported, one per form of AddIopPollSite:

* status (ZOE): the loop calls F, loads a word from the pointer F returned and
  tests it. Hook F with status_offset = the load's offset and the mask of the
  tested bits (`bltz` = 0x80000000, `andi` = its immediate, 0xFFFFFFFF where the
  test is not that simple).
* call (God of War II): `while (A()) B();` - the branch tests A's result itself.
  Hook the body's call B with status_offset = -1, or A where the loop has no
  other call (`while (A());`).

Honest limits: the walk through a loop is linear (branches inside it are not
followed), nothing proves that the tested function asks the IOP, and a status
site only helps where the loop spins while the bit is SET - the "spins while"
column says which way each loop goes. The list is where to look, not what to hook.

    python tools/iop_poll_scan.py game.elf
    python tools/iop_poll_scan.py game.elf --min-loops 2
    python tools/iop_poll_scan.py game.elf --max-body 0x80 --json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

from ps2decomp.elf import ElfFile

MAX_BODY = 0x40
FULL = 0xFFFFFFFF
V0 = 2
JR_RA = 0x03E00008
LOOK_BACK = 64                                           # words above a loop read for a mask kept in a register
CALL_SAVED = frozenset((16, 17, 18, 19, 20, 21, 22, 23, 28, 29, 30))   # s0-s7, gp, sp, fp
LOADS = {0x20: 0xFF, 0x21: 0xFFFF, 0x23: FULL, 0x24: 0xFF, 0x25: 0xFFFF, 0x27: FULL, 0x37: FULL}
OTHER_LOADS = (0x22, 0x26, 0x1A, 0x1B, 0x1E)            # lwl lwr ldl ldr lq: a write, no status
REGIMM_BRANCH = {0: "bltz", 1: "bgez", 2: "bltz", 3: "bgez"}
BRANCH = {4: "beq", 5: "bne", 6: "blez", 7: "bgtz", 20: "beq", 21: "bne", 22: "blez", 23: "bgtz"}

# What is known of a register: `kind` "call" (the result of the jal at `site` to `callee`; `off` = what was added to
# it since) or "status" (a word loaded from that result + `off`). `mask` = the bits of the original value that can
# still matter; `sh` = value bit k is original bit k + sh, None once the value is no plain copy/shift/mask any more.
Taint = collections.namedtuple("Taint", "kind callee site off mask sh")


def s16(word):
    return (word & 0x7FFF) - (word & 0x8000)


def branch_of(word, addr):
    """(name, rs, rt, target) of a conditional branch or an always-taken `b`/`j`, else None."""
    op, rs, rt = word >> 26, (word >> 21) & 31, (word >> 16) & 31
    target = (addr + 4 + (s16(word) << 2)) & FULL
    if op == 2:
        return ("j", 0, 0, ((addr + 4) & 0xF0000000) | ((word & 0x3FFFFFF) << 2))
    if op == 1 and rt in REGIMM_BRANCH:
        return (REGIMM_BRANCH[rt], rs, 0, target)
    if op in BRANCH:
        return ("j" if BRANCH[op] == "beq" and rs == rt else BRANCH[op], rs, rt, target)
    return None


def is_transfer(word, addr):
    op = word >> 26
    return op == 3 or branch_of(word, addr) is not None or (op == 0 and (word & 0x3F) in (8, 9))


def _mask_shifted(taint, value_mask):
    """The original bits left when the value is ANDed with value_mask."""
    if taint.sh is None:
        return taint
    moved = (value_mask << taint.sh) if taint.sh >= 0 else (value_mask >> -taint.sh)
    return taint._replace(mask=taint.mask & moved & FULL)


def step(word, regs, consts):
    """Apply one non-transfer instruction to the register state."""
    op, rs, rt, rd = word >> 26, (word >> 21) & 31, (word >> 16) & 31, (word >> 11) & 31
    imm, uimm, funct, sa = s16(word), word & 0xFFFF, word & 0x3F, (word >> 6) & 31
    dest, taint, const = None, None, None
    blur = lambda t: t and t._replace(sh=None)
    if op == 0:
        dest = rd
        a, b = regs.get(rs), regs.get(rt)
        if funct in (0x20, 0x21, 0x25, 0x2C, 0x2D) and 0 in (rs, rt):      # move
            src = rt if rs == 0 else rs
            taint, const = regs.get(src), (0 if src == 0 else consts.get(src))
        elif funct == 0x24 and (a or b):                                    # and
            t, other = (a, rt) if a else (b, rs)
            taint = _mask_shifted(t, consts[other]) if other in consts and not (a and b) else blur(t)
        elif funct in (0x20, 0x21, 0x22, 0x23, 0x25, 0x26, 0x27, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F):
            both = [t for t in (a, b) if t]
            taint = blur(next((t for t in both if t.kind == "status"), both[0] if both else None))
        elif funct in (0, 2) and b:                                         # sll, srl
            taint = b if b.sh is None else b._replace(sh=b.sh + (sa if funct == 2 else -sa))
        elif funct in (3, 4, 6, 7, 0x38, 0x3A, 0x3B, 0x3C, 0x3E, 0x3F):     # other shifts
            taint = blur(b)
        elif funct in (8, 0x0C, 0x0D, 0x0F) or 0x30 <= funct <= 0x36:       # jr syscall break sync traps
            dest = None
    elif op in (8, 9, 0x18, 0x19):                                          # addi(u), daddi(u)
        dest, t = rt, regs.get(rs)
        if rs == 0 or rs in consts:
            const = (consts.get(rs, 0) + imm) & FULL
        if t:
            taint = t._replace(off=t.off + imm) if t.kind == "call" and t.sh == 0 else blur(t)
    elif op == 0x0C:                                                        # andi
        dest, t = rt, regs.get(rs)
        taint = t and _mask_shifted(t, uimm)
    elif op in (0x0A, 0x0B, 0x0D, 0x0E):                                    # slti sltiu ori xori
        dest, taint = rt, blur(regs.get(rs))
        if op == 0x0D and (rs == 0 or rs in consts):
            const = consts.get(rs, 0) | uimm
    elif op == 0x0F:                                                        # lui
        dest, const = rt, (uimm << 16) & FULL
    elif op in LOADS:
        dest, t = rt, regs.get(rs)
        if t and t.kind == "call" and t.sh == 0:                            # through the returned pointer
            off = t.off + imm
            lane = 8 * (off & 3) if LOADS[op] != FULL else 0
            taint = Taint("status", t.callee, t.site, off & ~3 if lane or LOADS[op] != FULL else off,
                          (LOADS[op] << lane) & FULL, 0 if LOADS[op] == FULL else None)
    elif op in OTHER_LOADS:
        dest = rt
    elif op == 0x1C:                                                        # MMI
        dest = rd
    elif op in (0x10, 0x11, 0x12) and rs in (0, 1, 2):                      # mfc/dmfc/cfc
        dest = rt
    if dest:
        regs.pop(dest, None)
        consts.pop(dest, None)
        if taint:
            regs[dest] = taint
        if const is not None:
            consts[dest] = const


def _test(name, rs, rt, regs, exits):
    """(taint, spins-while) of a branch on a followed value; `exits`: taken = the loop is left."""
    a, b = regs.get(rs), regs.get(rt)
    taint = next((t for t in (a, b) if t and t.kind == "status"), a or b)
    if taint is None or name == "j":
        return None
    if name in ("beq", "bne") and 0 not in (rs, rt):                        # two values compared: no bit test
        return None
    spins = "?"
    if taint.sh is not None and name in ("beq", "bne", "bltz", "bgez"):
        if name in ("bltz", "bgez") and 0 <= 31 + taint.sh < 32 and taint.mask >> (31 + taint.sh) & 1:
            taint = taint._replace(mask=1 << (31 + taint.sh))
        spins = "set" if (name in ("bne", "bltz")) != exits else "clear"
    return taint, spins


def constants_before(base, words, top, reach=LOOK_BACK):
    """The constants the code just above a loop left in registers (ZOE keeps its mask in $s1: `lui` above the
    loop, `and` inside) - read straight down from the function's start or `reach` words, a plausible guess."""
    start = max(0, top - reach)
    for i in range(top - 2, start - 1, -1):
        if words[i] == JR_RA:
            start = i + 2
            break
    consts = {}
    for i in range(start, top):
        if not is_transfer(words[i], base + i * 4):
            step(words[i], {}, consts)
        if i and words[i - 1] >> 26 == 3 or (i and words[i - 1] >> 26 == 0 and (words[i - 1] & 0x3F) == 9):
            consts = {r: c for r, c in consts.items() if r in CALL_SAVED}
    return consts


def scan(base, words, max_body=MAX_BODY):
    """The polling loops of one stretch of code: a list of dicts, one per loop."""
    found = {}
    for index, word in enumerate(words):
        addr = base + index * 4
        back = branch_of(word, addr)
        if back is None or not (addr - max_body <= back[3] < addr) or back[3] < base:
            continue
        if index and is_transfer(words[index - 1], addr - 4):               # a delay slot: data, not a loop
            continue
        top, regs, calls, tests = back[3], {}, [], []
        i = (top - base) // 4
        consts = constants_before(base, words, i)
        while i <= index:
            here, w = base + i * 4, words[i]
            br = branch_of(w, here)
            if w >> 26 == 3 or (w >> 26 == 0 and (w & 0x3F) == 9):          # jal, jalr: the slot runs first
                if i + 1 < len(words) and not is_transfer(words[i + 1], here + 4):
                    step(words[i + 1], regs, consts)
                regs = {r: t for r, t in regs.items() if r in CALL_SAVED}
                consts = {r: c for r, c in consts.items() if r in CALL_SAVED}
                if w >> 26 == 3:
                    callee = ((here + 4) & 0xF0000000) | ((w & 0x3FFFFFF) << 2)
                    calls.append((here, callee))
                    regs[V0] = Taint("call", callee, here, 0, FULL, 0)
                i += 2
                continue
            if br is not None:
                leaves = not (top <= br[3] <= addr + 4)
                if i == index or leaves:
                    hit = _test(br[0], br[1], br[2], regs, exits=i != index)
                    if hit:
                        tests.append((here,) + hit)
            elif not (w >> 26 == 0 and (w & 0x3F) == 8):
                step(w, regs, consts)
            i += 1
        if back[0] != "j":                                                  # a conditional loop: its own test only
            tests = [t for t in tests if t[0] == addr]
        tests.sort(key=lambda t: t[1].kind != "status")
        if not tests:
            continue
        at, taint, spins = tests[0]
        if taint.kind == "status":
            hook, offset, mask = taint.callee, taint.off, taint.mask or FULL
        else:
            body = [c for site, c in calls if site != taint.site and c != taint.callee]
            hook, offset, mask = (body[0] if body else taint.callee), -1, FULL
        loop = {"hook": hook, "kind": taint.kind, "status_offset": offset, "mask": mask, "top": top, "branch": addr,
                "test": at, "tested": taint.callee, "spins_while": spins,
                "calls": sorted({c for _, c in calls})}
        key = (taint.site, at)                                              # the same test seen from a nested loop
        if key not in found or addr - top < found[key]["branch"] - found[key]["top"]:
            found[key] = loop
    return sorted(found.values(), key=lambda l: l["top"])


def code_regions(elf):
    """(vaddr, words) of the code: the executable sections, or the executable segments of a stripped file."""
    spans = [(s.addr, s.offset, s.size) for s in elf.exec_sections if s.occupies_file]
    if not spans:
        spans = [(s.vaddr, s.offset, s.filesz) for s in elf.segments if s.type == 1 and s.flags & 1 and s.filesz]
    for vaddr, offset, size in spans:
        count = min(size, len(elf.data) - offset) // 4
        yield vaddr, struct.unpack_from("<%dI" % count, elf.data, offset)


def group(loops, min_loops=1):
    """Loops by the function to hook (and how): the AddIopPollSite candidates, most loops first."""
    groups = collections.OrderedDict()
    for loop in loops:
        key = (loop["hook"], loop["kind"], loop["status_offset"], loop["mask"])
        groups.setdefault(key, []).append(loop)
    out = []
    for (hook, kind, offset, mask), members in groups.items():
        if len(members) >= min_loops:
            out.append({"address": hook, "kind": kind, "status_offset": offset, "mask": mask, "loops": len(members),
                        "tested": sorted({m["tested"] for m in members}),
                        "spins_while": sorted({m["spins_while"] for m in members}),
                        "sites": [[m["top"], m["branch"]] for m in members]})
    return sorted(out, key=lambda g: (-g["loops"], g["address"]))


def render(groups):
    lines = ["%d candidate function(s), %d loop(s)" % (len(groups), sum(g["loops"] for g in groups))]
    for g in groups:
        how = ("status_offset=%d mask=0x%08X" % (g["status_offset"], g["mask"]) if g["kind"] == "status"
               else "status_offset=-1 (tests %s)" % ", ".join("0x%08X" % t for t in g["tested"]))
        lines.append("0x%08X  %-6s  %s  spins while %s  loops=%d"
                     % (g["address"], g["kind"], how, "/".join(g["spins_while"]), g["loops"]))
        lines.extend("    0x%08X..0x%08X" % tuple(site) for site in g["sites"])
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="List the EE loops spinning on an IOP answer (AddIopPollSite).")
    parser.add_argument("elf", metavar="ELF")
    parser.add_argument("--max-body", type=lambda v: int(v, 0), default=MAX_BODY,
                        help="largest loop, branch minus target in bytes (default 0x%X)" % MAX_BODY)
    parser.add_argument("--min-loops", type=int, default=1, help="only functions with at least N loops")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    loops = []
    for base, words in code_regions(ElfFile.load(args.elf)):
        loops.extend(scan(base, words, args.max_body))
    groups = group(loops, args.min_loops)
    print(json.dumps(groups, indent=1) if args.json else render(groups))
    return 0


if __name__ == "__main__":
    sys.exit(main())
