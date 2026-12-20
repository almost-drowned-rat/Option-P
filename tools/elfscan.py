#!/usr/bin/env python3
"""Quick questions to a PS2 executable, straight from its bytes (no analysis database) - consolidation C.10: the
analysis scripts God of War 1 and II each kept a copy of (tools/analysis: gsmode, gscrt_refs, near, stores,
strref, mipsdis, immdiff; G42), once in the toolkit, on the toolkit's ELF reader and R5900 decoder.

    python engine/tools/elfscan.py --game games/<g> gscrt [--back 16]       SetGsCrt's stub, its callers 3 levels up
                                                                            (the PAL pre-check: interlace/mode/field)
    python engine/tools/elfscan.py --game games/<g> near 0x24B540 [--back 20]   the function start before an
                                                                            address (addiu sp,sp,-N), its callers
    python engine/tools/elfscan.py --game games/<g> stores 0x3A1F20         lui + load/store pairs reaching an
                                                                            address, and its first value
    python engine/tools/elfscan.py --game games/<g> strref "PauseMenu"      a string's addresses and its references
                                                                            (data words, lui + addiu/ori pairs)
    python engine/tools/elfscan.py --game games/<g> dis 0x100000 0x100040   a range, decoded
    python engine/tools/elfscan.py --elf A.ELF immdiff B.ELF [-o pairs.txt] two versions aligned by masked 8-word
                                                                            windows: instructions equal but for the
                                                                            immediate (the rate-site finder, US vs EU)

--elf names an executable; --game takes game.json's (extracted/<executable>). Read only.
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

from ps2decomp.elf import ElfFile  # noqa: E402
from ps2decomp.r5900 import DISASM  # noqa: E402

PT_LOAD = 1
JR_RA = 0x03E00008
SETGSCRT_STUB = (0x24030002, 0x0000000C)        # addiu v1,zero,2 ; syscall  (EE syscall 2)
LOADSTORE = {40: "sb", 41: "sh", 43: "sw", 63: "sd", 32: "lb", 33: "lh", 35: "lw", 36: "lbu", 37: "lhu", 55: "ld",
             39: "lwu", 49: "lwc1", 57: "swc1"}


class Image:
    """An executable's loadable words by address."""

    def __init__(self, path: str):
        with open(path, "rb") as h:
            self.data = h.read()
        self.elf = ElfFile(self.data)
        self.words = {}
        self.segments = []
        for s in self.elf.segments:
            if s.type != PT_LOAD:
                continue
            self.segments.append(s)
            for k in range(0, s.filesz - 3, 4):
                self.words[s.vaddr + k] = struct.unpack_from("<I", self.data, s.offset + k)[0]

    def text(self, addr: int) -> str:
        return str(DISASM.decode(self.words.get(addr, 0), addr))

    def refs(self, target: int, kinds=("j", "jal")) -> list:
        """Addresses of j / jal to target."""
        enc = set()
        if "j" in kinds:
            enc.add(0x08000000 | ((target >> 2) & 0x3FFFFFF))
        if "jal" in kinds:
            enc.add(0x0C000000 | ((target >> 2) & 0x3FFFFFF))
        return sorted(a for a, w in self.words.items() if w in enc and (a & 0xF0000000) == (target & 0xF0000000))

    def after_return(self, addr: int) -> int:
        """The first address after the last jr ra (and its delay slot) before addr: a function's start, roughly."""
        a = addr
        while a - 4 in self.words and self.words[a - 4] != JR_RA:
            a -= 4
        return a + 4 if self.words.get(a) == 0 and a - 4 in self.words else a

    def frame_start(self, addr: int, limit: int = 0x4000):
        """The nearest addiu sp,sp,-N at or before addr (within limit bytes), else None."""
        a = addr & ~3
        while addr - a <= limit and a in self.words:
            w = self.words[a]
            if (w >> 16) == 0x27BD and (w & 0x8000):
                return a
            a -= 4
        return None

    def file_offset(self, index: int):
        """The address of a byte of the file (index into data), or None outside every loaded segment."""
        for s in self.segments:
            if s.offset <= index < s.offset + s.filesz:
                return s.vaddr + index - s.offset
        return None


def lohi(addr: int):
    hi = ((addr + 0x8000) >> 16) & 0xFFFF
    return hi, (addr - (hi << 16)) & 0xFFFF


def show(img: Image, at: int, back: int, indent: str, out) -> None:
    for a in range(at - back * 4, at + 8, 4):
        out.append("%s  %08X: %s" % (indent, a, img.text(a)))


def cmd_gscrt(img: Image, back: int) -> list:
    out = []
    stubs = [a for a, w in sorted(img.words.items()) if w == SETGSCRT_STUB[0] and img.words.get(a + 4) == SETGSCRT_STUB[1]]
    if not stubs:
        return ["no SetGsCrt stub (addiu v1,zero,2 ; syscall) in this executable"]
    for s in stubs:
        out.append("SetGsCrt stub 0x%08X" % s)
        for c in img.refs(s):
            f = img.after_return(c)
            out.append("")
            out.append(" called at 0x%08X, in ~0x%08X (sceGsResetGraph or a wrapper):" % (c, f))
            show(img, c, back, "  ", out)
            for c2 in img.refs(f):
                f2 = img.after_return(c2)
                out.append("")
                out.append("   its caller at 0x%08X, in ~0x%08X:" % (c2, f2))
                show(img, c2, back, "    ", out)
                for c3 in img.refs(f2):
                    out.append("")
                    out.append("     one more up at 0x%08X, in ~0x%08X:" % (c3, img.after_return(c3)))
                    show(img, c3, back // 2, "      ", out)
    return out


def cmd_near(img: Image, addr: int, back: int) -> list:
    start = img.frame_start(addr)
    if start is None:
        return ["no addiu sp,sp,-N within 16 KB before 0x%08X (a leaf without a frame? try gscrt's ~start)" % addr]
    out = ["function start 0x%08X (%s)" % (start, img.text(start))]
    for c in img.refs(start):
        out.append("-- caller 0x%08X" % c)
        show(img, c, back, "", out)
    return out


def cmd_stores(img: Image, target: int, window: int = 40) -> list:
    out = ["first value 0x%08X" % img.words[target & ~3] if (target & ~3) in img.words
           else "no first value (0x%08X: not in the file's data - .bss)" % target]
    hi, lo = lohi(target)
    for a, w in sorted(img.words.items()):
        if w >> 26 == 15 and (w & 0xFFFF) == hi:
            r = (w >> 16) & 31
            for b in range(a + 4, a + 4 * window, 4):
                x = img.words.get(b, 0)
                op = x >> 26
                if op in LOADSTORE and ((x >> 21) & 31) == r and (x & 0xFFFF) == lo:
                    out.append("0x%08X %-4s (lui at 0x%08X): %s" % (b, LOADSTORE[op], a, img.text(b)))
    return out


def cmd_strref(img: Image, text: str, window: int = 30) -> list:
    out = []
    needle = text.encode()
    i = img.data.find(needle)
    while i >= 0:
        a = img.file_offset(i)
        if a is not None:
            out.append("string at 0x%08X" % a)
            hi, lo = lohi(a)
            for x, w in sorted(img.words.items()):
                if w == a:
                    out.append("  data ref 0x%08X" % x)
                if w >> 26 == 15 and (w & 0xFFFF) == hi:
                    r = (w >> 16) & 31
                    for b in range(x + 4, x + 4 * window, 4):
                        y = img.words.get(b, 0)
                        if y >> 26 in (9, 13) and ((y >> 21) & 31) == r and (y & 0xFFFF) == lo:
                            out.append("  code ref lui 0x%08X, %s at 0x%08X" % (x, "addiu" if y >> 26 == 9 else "ori", b))
                            break
        i = img.data.find(needle, i + 1)
    return out or ["%r: not in the executable" % text]


def cmd_dis(img: Image, lo: int, hi: int) -> list:
    return ["%08X: %08X  %s" % (a, img.words.get(a, 0), img.text(a)) for a in range(lo & ~3, hi, 4)]


# immdiff: instructions with an immediate, the loads / stores left out (their offsets move with the data)
IMM_OPS = {9: "addiu", 10: "slti", 11: "sltiu", 12: "andi", 13: "ori", 24: "daddi", 25: "daddiu"}
MASKED = set(IMM_OPS) | {15, 32, 33, 35, 36, 37, 40, 41, 43, 49, 55, 57, 63, 1, 4, 5, 6, 7, 20, 21, 22, 23}


def _mask(w: int) -> int:
    op = w >> 26
    if op in (2, 3):
        return op << 26
    return w & 0xFFFF0000 if op in MASKED else w


def code_words(img: Image) -> list:
    """(address, word) of the first executable segment's words, in order."""
    s = next((s for s in img.segments if s.flags & 1), img.segments[0])
    return [(s.vaddr + k, img.words[s.vaddr + k]) for k in range(0, s.filesz - 3, 4)]


def cmd_immdiff(a: Image, b: Image, window: int = 8):
    """([(addr_a, addr_b, op name, imm_a, imm_b)], Counter of (op, imm_a, imm_b))."""
    A, B = code_words(a), code_words(b)
    ma = [_mask(w) for _, w in A]
    mb = [_mask(w) for _, w in B]
    index = collections.defaultdict(list)
    for i in range(len(mb) - window):
        index[tuple(mb[i:i + window])].append(i)
    rows, pairs, cur = [], collections.Counter(), None
    for i in range(len(A)):
        found = index.get(tuple(ma[i:i + window])) if i + window <= len(ma) else None
        if found and len(found) == 1:
            cur = found[0] - i
        if cur is None or not 0 <= i + cur < len(B):
            continue
        wa, wb = A[i][1], B[i + cur][1]
        op = wa >> 26
        if wa != wb and ma[i] == mb[i + cur] and op in IMM_OPS:
            rows.append((A[i][0], B[i + cur][0], IMM_OPS[op], wa & 0xFFFF, wb & 0xFFFF))
            pairs[(IMM_OPS[op], wa & 0xFFFF, wb & 0xFFFF)] += 1
    return rows, pairs


def executable_of(game: str) -> str:
    with open(os.path.join(game, "game.json"), encoding="utf-8") as h:
        data = json.load(h)
    return os.path.join(game, data.get("extracted", "extracted"), data["executable"])


def cmd_copies(path: str) -> list:
    """Code the start-up copies into the kernel's memory: what port.py translates before the first boot."""
    from ps2decomp import copies
    found = copies.find(ElfFile.load(path))
    lines = ["0x%08X <- 0x%08X  0x%X bytes  copied at 0x%08X via %s%s"
             % (c.run, c.source, c.size, c.call, c.via, "" if c.returns else "  (no jr $ra: kernel glue, not translated)")
             for c in found]
    return lines or ["no code copied into the kernel's memory"]


def number(text: str) -> int:
    return int(text, 16) if not text.lower().startswith("0x") else int(text, 0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--elf", help="the executable")
    where.add_argument("--game", help="the game's folder (game.json's executable)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gscrt")
    p.add_argument("--back", type=int, default=16)
    p = sub.add_parser("near")
    p.add_argument("addr")
    p.add_argument("--back", type=int, default=20)
    p = sub.add_parser("stores")
    p.add_argument("addr")
    p = sub.add_parser("strref")
    p.add_argument("text")
    p = sub.add_parser("dis")
    p.add_argument("lo")
    p.add_argument("hi")
    sub.add_parser("copies", help="code the start-up copies into the kernel's memory (ps2decomp.copies)")
    p = sub.add_parser("immdiff")
    p.add_argument("other", help="the other version's executable")
    p.add_argument("-o", "--out", help="every pair, one a line")
    args = ap.parse_args(argv)
    img = Image(args.elf or executable_of(args.game))
    if args.cmd == "gscrt":
        lines = cmd_gscrt(img, args.back)
    elif args.cmd == "near":
        lines = cmd_near(img, number(args.addr), args.back)
    elif args.cmd == "stores":
        lines = cmd_stores(img, number(args.addr))
    elif args.cmd == "strref":
        lines = cmd_strref(img, args.text)
    elif args.cmd == "dis":
        lines = cmd_dis(img, number(args.lo), number(args.hi))
    elif args.cmd == "copies":
        lines = cmd_copies(args.elf or executable_of(args.game))
    else:
        rows, pairs = cmd_immdiff(img, Image(args.other))
        if args.out:
            with open(args.out, "w", encoding="utf-8") as h:
                for r in rows:
                    h.write("A 0x%08X B 0x%08X %s %d -> %d\n" % r)
        lines = ["%-7s %6d -> %6d  x%d" % (op, x, y, n) for (op, x, y), n in pairs.most_common(60)]
        lines.append("%d instructions differ only in the immediate" % len(rows))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
