#!/usr/bin/env python3
"""Preflight: the analysis checked for known kinds of error before a lift (toolkit rule 2, 2026-12-14).

    python engine/tools/preflight.py --game games/<game> [--database other.json] [--show 10]

Each check is a "spot early" of docs/option_p/lessons_learned.md that a machine can test on the analysis alone, in
seconds, before a lift spends an hour. God of War's two analysis stops of 12-14 (0x00208098, 0x00228070) each cost a
full relift and are both found here from the analysis. A finding is a question, not a verdict: some are legitimate
(a tail call through a register is a `jr` with no table). Exit 1 when a check marked "stop" finds anything.

Add a check whenever a lesson's "spot early" can be computed; name the lesson it comes from.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import likely_slot  # noqa: E402
import ptrscan  # noqa: E402
from ps2decomp import game as game_config  # noqa: E402
from ps2decomp.analysis import ImageAnalyzer  # noqa: E402
from ps2decomp.r5900 import DISASM  # noqa: E402

# How far into a function a named address marks a missed entry (lessons: "Dead code before a pointer entry").
NEAR_START = 16


def load(game, database_path=None):
    elf = game.load_elf()
    section = elf.exec_sections[0]
    data = elf.section_data(section)
    data_sections = [(other.addr, elf.section_data(other)) for other in elf.sections
                     if other is not section and other.is_alloc and other.occupies_file
                     and not other.is_exec and other.size]
    with open(database_path or game.database_path, encoding="utf-8") as handle:
        database = json.load(handle)
    return elf, section, data, data_sections, database


def checks(data: bytes, base: int, entry: int, data_sections, database, elf_bytes: bytes = None) -> list:
    """[(name, severity, lesson, [(address, note)])]. elf_bytes: the whole executable (check 8 reads its sections)."""
    words = struct.unpack_from("<%dI" % (len(data) // 4), data, 0)
    end = base + len(data)
    functions = sorted((f["addr"], f["end"]) for f in database["functions"] if f["end"] > f["addr"])
    starts = [s for s, _e in functions]
    start_set = set(starts)

    def ins_at(address):
        return DISASM.decode(words[(address - base) // 4], address)

    def owner(address):
        i = bisect.bisect_right(starts, address) - 1
        return functions[i] if i >= 0 and functions[i][0] <= address < functions[i][1] else None

    data_words = []
    for address, blob in data_sections:
        data_words += struct.unpack_from("<%dI" % (len(blob) // 4), blob, 0)
    named = {}                                           # address -> why it is named
    for word in list(words) + data_words:
        if base <= word < end and not word & 3:
            named.setdefault(word, "pointer")
    for at in range(base, end, 4):
        ins = ins_at(at)
        if ins.is_call and ins.target is not None and base <= ins.target < end:
            named[ins.target] = "call"

    def opens_frame(address):
        ins = ins_at(address)
        return ins.mnemonic in ("addiu", "daddiu") and ins.rs == 29 and ins.rt == 29 and ins.imm < 0

    results = []

    # 1. A called or pointed-to address a few instructions into a function (GoW 1 0x00228070, 12-14).
    found = []
    for address, why in sorted(named.items()):
        if address in start_set:
            continue
        span = owner(address)
        # (A function that opens its frame at its start is one: a data word equal to a later address of it is chance -
        # GoW 1's 0x00101978.)
        if span and 0 < address - span[0] <= NEAR_START and not opens_frame(span[0]):
            found.append((address, "%s, %d bytes into 0x%08X" % (why, address - span[0], span[0])))
    results.append(("entry a few instructions into a function", "stop",
                    "Dead code before a pointer entry", found))

    # 2. A function starting in the delay slot of the jump before it: the function before was cut one instruction
    #    short, and the real start after the slot lies inside this one (GoW 1 0x00202064, found 12-14). Only a jump
    #    that belongs to a function: a dead `jr $ra` between two functions borrows the next one's first instruction
    #    as its slot harmlessly (a library routine in GoW 1 0x00297884, GoW II 0x002D212C, ZOE US 0x0048B924: after
    #    a `jr $ra; nop`, reached by no branch, named by no word).
    found = []
    for start, _end in functions:
        if start - 4 >= base and ins_at(start - 4).has_delay_slot and ins_at(start - 4).ends_block \
                and owner(start - 4):
            found.append((start, "%s at 0x%08X before it" % (ins_at(start - 4).mnemonic, start - 4)))
    results.append(("function starting in a jump's delay slot", "stop",
                    "Function starting in a delay slot", found))

    # 3. A function whose first instruction releases a frame (addiu $sp, $sp, +N): an epilogue or dead code, not an
    #    entry (the dead code before GoW 1's 0x00228070).
    found = []
    for start, _end in functions:
        ins = ins_at(start)
        if ins.mnemonic in ("addiu", "daddiu") and ins.rs == 29 and ins.rt == 29 and ins.imm > 0:
            found.append((start, "addiu $sp, $sp, %d" % ins.imm))
    results.append(("function starting by releasing a frame", "review",
                    "Dead code before a pointer entry", found))

    # 4. A call to an address that is no function's start (the port stops there: "code no function covers").
    found = []
    for address, why in sorted(named.items()):
        if why != "call" or address in start_set:
            continue
        span = owner(address)
        found.append((address, "inside 0x%08X" % span[0] if span else "in no function"))
    results.append(("call target that starts no function", "stop",
                    "Switch bound in a branch's delay slot / Callbacks built in code", found))

    # 5. A `jr` on another register than $ra whose table the analysis cannot read (a switch whose cases are lost -
    #    GoW 1 0x00207D68's second switch, 12-14; or a legitimate tail call through a register).
    analyzer = ImageAnalyzer(data, base, entry, data_sections)
    found = []
    for start, stop in functions:
        for at in range(start, stop, 4):
            ins = ins_at(at)
            if ins.mnemonic == "jr" and ins.rs != 31 and not analyzer.jump_table(at, ins.rs):
                found.append((at, "jr $%d in 0x%08X, no table" % (ins.rs, start)))
    results.append(("jr without a readable table", "review",
                    "Switch bound in a branch's delay slot", found))

    # 6. A function that reloads $ra from the stack before saving it: another function's out-of-line tail.
    found = []
    for start, stop in functions:
        saved = False
        for at in range(start, min(stop, start + 64), 4):
            ins = ins_at(at)
            if ins.mnemonic in ("sd", "sw", "sq") and ins.rt == 31:
                saved = True
            elif ins.mnemonic in ("ld", "lw", "lq") and ins.rt == 31 and ins.rs == 29 and not saved:
                found.append((start, "loads $ra at 0x%08X before saving it" % at))
                break
    results.append(("function reading a frame it never opened", "review",
                    "Cold paths after a function taken as functions", found))

    # 7. A likely branch whose delay slot writes a register the fall-through reads first, the register set before the
    #    branch by addiu ...$sp (God of War II 0x24B540, 11-25: liveness took the annulled slot as the definition and
    #    dropped `addiu $a0,$sp,0xc0` - a hang in 0x24AC80). The lifter handles it since 3ea246c: a site is a place to
    #    look when a function there misbehaves, not a stop (tools/likely_slot.py lists every kind).
    def word_at(address):
        return words[(address - base) // 4] if base <= address < end else None
    found = []
    for x, _w, _slot, at, regs, fa, prior in likely_slot.sites(word_at, [{"addr": s, "end": e} for s, e in functions]):
        if any(p[3] for p in prior):
            found.append((x, "slot writes $%s, read at 0x%08X, set from $sp before it (function 0x%08X)"
                          % (",$".join(str(r) for r in regs), at, fa)))
    results.append(("likely slot's register read on the fall-through", "review",
                    "A likely branch's delay slot on the fall-through", found))

    # 8. A pointer into code no function covers: a data word, or a lui + addiu/ori pair, naming code the analysis has
    #    no function for - reached only through that pointer, the port would stop there ("code no function covers").
    #    Calls are check 4's (a stop); a pointer can be chance (a number that looks like an address) - review.
    found = []
    if elf_bytes is not None:
        try:
            _code, _data, hits, new_starts, _bodies, _starts = ptrscan.scan(
                elf_bytes, [{"addr": s, "end": e} for s, e in functions])
        except (ValueError, struct.error):          # (no section headers: an executable stripped of them)
            hits, new_starts = {}, []
        for target, _ in new_starts:
            found.append((target, ", ".join("%s@0x%08X" % h for h in hits[target][:3])))
    results.append(("pointer into code no function covers", "review",
                    "Dead code before a pointer entry", found))
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    game_config.add_argument(parser)
    parser.add_argument("--database", help="another analysis file than the game's (to compare)")
    parser.add_argument("--show", type=int, default=10)
    args = parser.parse_args(argv)
    game = game_config.from_args(args)
    elf, section, data, data_sections, database = load(game, args.database)
    stop = 0
    for name, severity, lesson, found in checks(data, section.addr, elf.e_entry, data_sections, database,
                                                elf.data):
        mark = "ok" if not found else severity.upper()
        print("%-6s %-42s %5d   (lesson: %s)" % (mark, name, len(found), lesson))
        for address, note in found[:args.show]:
            print("         0x%08X  %s" % (address, note))
        if len(found) > args.show:
            print("         ... %d more" % (len(found) - args.show))
        if found and severity == "stop":
            stop += 1
    return 1 if stop else 0


if __name__ == "__main__":
    raise SystemExit(main())
