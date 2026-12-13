#!/usr/bin/env python3
"""Compile vector unit microprograms to C++ ahead of time.

A run with `--vu-record FILE` writes each microprogram it starts: the unit,
the address it started at and the instruction pairs reachable from there (one
line each; see engine/host/src/vu.cpp, RecordProgram). This turns those into
C++ - each pair a block of straight-line code whose registers, fields and
operations are constants - that works the Vu's state through ps2host::VuCore
(engine/host/include/ps2host/vu_core.h), the interpreter's own steps. The
port links it in; Vu::Run takes a compiled program where the code in
instruction memory is still what it was compiled from, and the interpreter
otherwise.

What each instruction does is the interpreter's (vu.cpp: Run, Lower, Upper),
mirrored here pair by pair; `--corpus` writes random programs compiled the same
way for the host tests (VuCompiledIsTheInterpreter), which run each one both
ways and compare the whole state.

    python engine/tools/vurecomp.py --manifest build/vu_programs.txt --out-dir build/port/generated
    python engine/tools/vurecomp.py --corpus --out engine/host/tests/vu_corpus.cpp
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vu_static  # noqa: E402

NONE = 0xFFFFFFFF
K_ADD, K_SUB, K_MUL, K_MADD, K_MSUB, K_MAX, K_MINI = range(7)
OP_NAMES = ["lifted::kAdd", "lifted::kSub", "lifted::kMul", "lifted::kMadd", "lifted::kMsub",
            "lifted::kMax_", "lifted::kMini"]
EFU_LATENCY = [11, 18, 18, 24, 54, 54, 12, 0, 12, 18, 12, 0, 29, 54, 44, 0]


def field(word: int, low: int, count: int) -> int:
    return (word >> low) & ((1 << count) - 1)


def imm11(word: int) -> int:
    value = word & 0x7FF
    return value - 0x800 if value & 0x400 else value


def lane_bit(lane: int) -> int:
    return 8 >> lane


def special_index(word: int) -> int:
    return (word & 3) | ((word >> 4) & 0x7C)


# ---------------------------------------------------------------- stalls (vu.cpp)

def upper_reads(word: int) -> list:
    reads = []

    def add(r, lanes):
        if r and lanes:
            reads.append((r, lanes))
    funct, dest = word & 0x3F, field(word, 21, 4)
    fs, ft = field(word, 11, 5), field(word, 16, 5)
    if funct < 0x1C:
        add(fs, dest)
        add(ft, lane_bit(funct & 3))
        return reads
    if funct < 0x28:
        add(fs, dest)
        return reads
    if funct < 0x30:
        lanes = 0xE if funct == 0x2E else dest
        add(fs, lanes)
        add(ft, lanes)
        return reads
    if funct < 0x3C:
        return reads
    index = special_index(word)
    if index == 0x2F:
        return reads
    if index == 0x1F:
        add(fs, 0xE)
        add(ft, 0x1)
        return reads
    if index < 0x10 or 0x18 <= index < 0x1C:
        add(fs, dest)
        add(ft, lane_bit(index & 3))
        return reads
    if index < 0x28:
        add(fs, dest)
        return reads
    lanes = 0xE if index == 0x2E else dest
    add(fs, lanes)
    add(ft, lanes)
    return reads


def lower_reads(word: int) -> list:
    reads = []

    def add(r, lanes):
        if r and lanes:
            reads.append((r, lanes))
    op, dest = word >> 25, field(word, 21, 4)
    is_, it = field(word, 11, 5), field(word, 16, 5)
    fsf, ftf = lane_bit(field(word, 21, 2)), lane_bit(field(word, 23, 2))
    if op == 0x01:
        add(is_, dest)
        return reads
    if op != 0x40 or (word & 0x3F) < 0x3C:
        return reads
    index = special_index(word)
    if index == 0x30:
        add(is_, dest)
    elif index == 0x31:
        add(is_, ((dest << 3) | (dest >> 1)) & 0xF)
    elif index in (0x35, 0x37):
        add(is_, dest)
    elif index in (0x38, 0x3A):
        add(is_, fsf)
        add(it, ftf)
    elif index == 0x39:
        add(it, ftf)
    elif index in (0x3C, 0x42, 0x43):
        add(is_, fsf)
    elif index in (0x70, 0x71, 0x72, 0x73):
        add(is_, 0xE)
    elif index == 0x74:
        add(is_, 0xC)
    elif index == 0x75:
        add(is_, 0xA)
    elif index == 0x76:
        add(is_, 0xF)
    elif index in (0x78, 0x79, 0x7A, 0x7C, 0x7D, 0x7E):
        add(is_, fsf)
    return reads


def is_special(word: int) -> bool:
    return (word >> 25) == 0x40 and (word & 0x3F) >= 0x3C


def is_efu(word: int) -> bool:
    return is_special(word) and 0x70 <= special_index(word) <= 0x7E and special_index(word) not in (0x77, 0x7B)


def is_divide(word: int) -> bool:
    return is_special(word) and 0x38 <= special_index(word) <= 0x3A


def is_wait(word: int, which: int) -> bool:
    return is_special(word) and special_index(word) == which


# ---------------------------------------------------------------- FMAC (runtime vu0.cpp)

def decode_fmac(word: int):
    """(op, operand, to_acc) as lifted::DecodeFmac decodes the upper, or None."""
    funct = word & 0x3F
    if funct < 0x3C:
        broadcast = [K_ADD, K_SUB, K_MADD, K_MSUB, K_MAX, K_MINI, K_MUL]
        if funct <= 0x1B:
            return broadcast[funct >> 2], funct & 3, False
        table = {0x1C: (K_MUL, 4), 0x1D: (K_MAX, 5), 0x1E: (K_MUL, 5), 0x1F: (K_MINI, 5),
                 0x20: (K_ADD, 4), 0x21: (K_MADD, 4), 0x22: (K_ADD, 5), 0x23: (K_MADD, 5),
                 0x24: (K_SUB, 4), 0x25: (K_MSUB, 4), 0x26: (K_SUB, 5), 0x27: (K_MSUB, 5),
                 0x28: (K_ADD, 6), 0x29: (K_MADD, 6), 0x2A: (K_MUL, 6), 0x2B: (K_MAX, 6),
                 0x2C: (K_SUB, 6), 0x2D: (K_MSUB, 6), 0x2F: (K_MINI, 6)}
        if funct in table:
            return table[funct][0], table[funct][1], False
        return None
    index = special_index(word)
    broadcast = [K_ADD, K_SUB, K_MADD, K_MSUB]
    if index <= 0x0F:
        return broadcast[index >> 2], index & 3, True
    if 0x18 <= index <= 0x1B:
        return K_MUL, index & 3, True
    table = {0x1C: (K_MUL, 4), 0x1E: (K_MUL, 5), 0x20: (K_ADD, 4), 0x21: (K_MADD, 4),
             0x22: (K_ADD, 5), 0x23: (K_MADD, 5), 0x24: (K_SUB, 4), 0x25: (K_MSUB, 4),
             0x26: (K_SUB, 5), 0x27: (K_MSUB, 5), 0x28: (K_ADD, 6), 0x29: (K_MADD, 6),
             0x2A: (K_MUL, 6), 0x2C: (K_SUB, 6), 0x2D: (K_MSUB, 6)}
    if index in table:
        return table[index][0], table[index][1], True
    return None


# ---------------------------------------------------------------- one pair

def setvi(r: int, value: str) -> list:
    """vu.cpp's setvi: VI1-VI15 only."""
    return ["C::SetVi(v, %d, %s);" % (r, value)] if 0 < r < 16 else []


def efu_value(index: int, val, fsf: int):
    """An EFU op's result in double (the libm path): (lines before, the expression), its operand's lanes from
    val(lane) - the blocks' C::Value(v, ...) or a steady pass's local."""
    if index in (0x70, 0x71, 0x72, 0x73):
        body = ["const double x = %s, y = %s, z = %s;" % (val(0), val(1), val(2)),
                "const double sum = x * x + y * y + z * z;"]
        return body, {0x70: "sum", 0x71: "1.0 / sum", 0x72: "std::sqrt(sum)", 0x73: "1.0 / std::sqrt(sum)"}[index]
    return [], {0x74: "std::atan2(%s, %s)" % (val(1), val(0)),
                0x75: "std::atan2(%s, %s)" % (val(2), val(0)),
                0x76: "%s + %s + %s + %s" % (val(0), val(1), val(2), val(3)),
                0x78: "std::sqrt(std::fabs(%s))" % val(fsf),
                0x79: "1.0 / std::sqrt(std::fabs(%s))" % val(fsf),
                0x7A: "1.0 / %s" % val(fsf),
                0x7C: "std::sin(%s)" % val(fsf),
                0x7D: "std::atan(%s)" % val(fsf),
                0x7E: "std::exp(-%s)" % val(fsf)}[index]


def emit_lower(word: int, pc: int, mask: int):
    """C++ for the lower instruction; (lines, uses pending, branch: None | 'static' | 'dynamic')."""
    op, dest = word >> 25, field(word, 21, 4)
    it, is_ = field(word, 16, 5), field(word, 11, 5)
    target = (pc + 8 + imm11(word) * 8) & mask
    vi = lambda r: "C::Vi(v, %d)" % r
    plus_imm = lambda base: "%s + 0x%Xu" % (base, imm11(word) & 0xFFFFFFFF)
    if op == 0x40:
        funct = word & 0x3F
        if 0x30 <= funct <= 0x35:
            ident = field(word, 6, 5)
            if funct == 0x32:
                imm = ident - 32 if ident & 0x10 else ident
                return setvi(it, "u32(std::int32_t(%s) + %d)" % (vi(is_), imm)), False, None
            x, y = vi(is_), vi(it)
            expression = {0x30: "%s + %s", 0x31: "%s - %s", 0x34: "(%s & %s)"}.get(funct, "(%s | %s)") % (x, y)
            return setvi(ident, expression), False, None
        if funct < 0x3C:
            return ["C::ThroughCop2(v, pd, 0x%08Xu, %d, %du);" % (word, it, dest)], True, None
        index = special_index(word)
        fsf = field(word, 21, 2)
        if index == 0x34:                                               # LQI
            return (["C::Load(v, pd, %s, %d, %du);" % (vi(is_), it, dest)] +
                    setvi(is_, "%s + 1" % vi(is_))), True, None
        if index == 0x35:                                               # SQI
            return (["C::Store<%du>(v, %s, %d);" % (dest, vi(it), is_)] +
                    setvi(it, "%s + 1" % vi(it))), False, None
        if index == 0x36:                                               # LQD
            return (setvi(is_, "%s - 1" % vi(is_)) +
                    ["C::Load(v, pd, %s, %d, %du);" % (vi(is_), it, dest)]), True, None
        if index == 0x37:                                               # SQD
            return (setvi(it, "%s - 1" % vi(it)) +
                    ["C::Store<%du>(v, %s, %d);" % (dest, vi(it), is_)]), False, None
        if index == 0x3E:                                               # ILWR
            lanes = [lane for lane in range(4) if dest & (8 >> lane)]
            if not lanes:
                return [], False, None
            return setvi(it, "C::Word(v, %s, %d)" % (vi(is_), lanes[0])), False, None
        if index == 0x3F:                                               # ISWR
            return ["C::StoreVi<%du>(v, %s, %d);" % (dest, vi(is_), it)], False, None
        if index in (0x64, 0x30, 0x31, 0x3D) and it == 0:
            # MFP, MOVE, MR32, MFIR into VF0, which keeps 0, 0, 0, 1: nothing
            # (`move vf0, vf0` is the assemblers' NOP, a third of the lowers
            # that held a write). What they read still stalls: lower_reads.
            return [], False, None
        if index == 0x64:                                               # MFP
            return ["C::Mfp(v, pd, %d, %du);" % (it, dest)], True, None
        if index == 0x68:
            return setvi(it, "C::Top(v)"), False, None
        if index == 0x69:
            return setvi(it, "C::Itop(v)"), False, None
        if index == 0x6C:
            return ["C::Kick(v, %s);" % vi(is_)], False, None
        if 0x70 <= index <= 0x7E and index not in (0x77, 0x7B):
            latency = EFU_LATENCY[(index - 0x70) & 15]
            body, value = efu_value(index, lambda lane: "C::Value(v, %d, %d)" % (is_, lane), fsf)
            # lifted::g_efu_exact (PS2HOST_VU_EFU=exact): the EFU's own series, vu_math.h.
            return ["if (lifted::g_efu_exact) {",
                    "    C::EfuBits(pd, lifted::efu::Exact(0x%X, v.regs.vf[%d], %d), %d);" % (index, is_, fsf, latency),
                    "} else {"] + ["    " + line for line in body] + [
                "    C::Efu(pd, %s, %d);" % (value, latency), "}"], True, None
        ftf = field(word, 23, 2)
        if index == 0x38:                                               # DIV
            return ["C::Divide(pd, C::Div(v, %d, %d, %d, %d), 7);" % (is_, fsf, it, ftf)], True, None
        if index == 0x39:                                               # SQRT
            return ["C::Divide(pd, C::Sqrt(v, %d, %d), 7);" % (it, ftf)], True, None
        if index == 0x3A:                                               # RSQRT
            return ["C::Divide(pd, C::Rsqrt(v, %d, %d, %d, %d), 13);" % (is_, fsf, it, ftf)], True, None
        if index == 0x30:                                               # MOVE
            return ["C::Move(v, pd, %d, %d, %du);" % (it, is_, dest)], True, None
        if index == 0x31:                                               # MR32
            return ["C::Mr32(v, pd, %d, %d, %du);" % (it, is_, dest)], True, None
        if index == 0x3D:                                               # MFIR
            return ["C::Mfir(v, pd, %d, %d, %du);" % (it, is_, dest)], True, None
        if index == 0x3C:                                               # MTIR
            return (["C::Mtir(v, pd, %d, %d, %d);" % (it, is_, fsf)] if 0 < it < 16 else []), True, None
        if index in (0x3B, 0x7B):                                       # WAITQ WAITP: stalls
            return [], False, None
        return ["C::ThroughCop2(v, pd, 0x%08Xu, %d, %du);" % (word, it, dest)], True, None
    if op == 0x00:
        return ["C::Load(v, pd, %s, %d, %du);" % (plus_imm(vi(is_)), it, dest)], True, None
    if op == 0x01:
        return ["C::Store<%du>(v, %s, %d);" % (dest, plus_imm(vi(it)), is_)], False, None
    if op == 0x04:
        lanes = [lane for lane in range(4) if dest & (8 >> lane)]
        if not lanes:
            return [], False, None
        return setvi(it, "C::Word(v, %s, %d)" % (plus_imm(vi(is_)), lanes[0])), False, None
    if op == 0x05:
        return ["C::StoreVi<%du>(v, %s, %d);" % (dest, plus_imm(vi(is_)), it)], False, None
    unsigned = (field(word, 21, 4) << 11) | field(word, 0, 11)
    if op == 0x08:
        return setvi(it, "%s + 0x%Xu" % (vi(is_), unsigned)), False, None
    if op == 0x09:
        return setvi(it, "%s - 0x%Xu" % (vi(is_), unsigned)), False, None
    low24 = word & 0xFFFFFF
    if op == 0x10:
        return setvi(1, "u32((C::Clip(v, cyc) & 0xFFFFFF) == 0x%Xu)" % low24), False, None
    if op == 0x11:
        return ["C::Clip(v, cyc) = C::ClipLatest(v) = 0x%Xu;" % low24], False, None
    if op == 0x12:
        return setvi(1, "u32((C::Clip(v, cyc) & 0x%Xu) != 0)" % low24), False, None
    if op == 0x13:
        return setvi(1, "u32(((C::Clip(v, cyc) | 0x%Xu) & 0xFFFFFF) == 0xFFFFFF)" % low24), False, None
    if 0x14 <= op <= 0x17:
        imm = (field(word, 21, 1) << 11) | field(word, 0, 11)
        if op == 0x14:
            return setvi(it, "u32((C::Status(v, cyc) & 0xFFF) == 0x%Xu)" % imm), False, None
        if op == 0x15:
            return ["C::Status(v, cyc) = (C::Status(v, cyc) & 0x3F) | 0x%Xu;" % (imm & 0xFC0),
                    "C::StatusLatest(v) = (C::StatusLatest(v) & 0x3F) | 0x%Xu;" % (imm & 0xFC0)], False, None
        if op == 0x16:
            return setvi(it, "C::Status(v, cyc) & 0x%Xu" % imm), False, None
        return setvi(it, "u32(((C::Status(v, cyc) | 0x%Xu) & 0xFFF) == 0xFFF)" % imm), False, None
    if op == 0x18:
        return setvi(it, "u32((%s & 0xFFFF) == (C::Mac(v, cyc) & 0xFFFF))" % vi(is_)), False, None
    if op == 0x1A:
        return setvi(it, "%s & C::Mac(v, cyc)" % vi(is_)), False, None
    if op == 0x1B:
        return setvi(it, "%s | C::Mac(v, cyc)" % vi(is_)), False, None
    if op == 0x1C:
        return setvi(it, "C::Clip(v, cyc) & 0xFFF"), False, None
    if op == 0x20:
        return ["branch = 0x%Xu;" % target], False, "static"
    if op == 0x21:
        return setvi(it, "0x%Xu" % ((pc + 16) // 8)) + ["branch = 0x%Xu;" % target], False, "static"
    if op == 0x24:
        return ["branch = (%s * 8) & 0x%Xu;" % (vi(is_), mask)], False, "dynamic"
    if op == 0x25:
        return (["const u32 to = (%s * 8) & 0x%Xu;" % (vi(is_), mask)] +
                setvi(it, "0x%Xu" % ((pc + 16) // 8)) + ["branch = to;"]), False, "dynamic"
    conditions = {0x28: "a == b", 0x29: "a != b", 0x2C: "a < 0", 0x2D: "a > 0", 0x2E: "a <= 0", 0x2F: "a >= 0"}
    if op in conditions:
        return (["const std::int16_t a = std::int16_t(%s), b = std::int16_t(%s);" % (vi(is_), vi(it)),
                 "(void)b;",
                 "if (%s) branch = 0x%Xu;" % (conditions[op], target)]), False, "static"
    return [], False, None


def known_clean(word: int, clean: dict) -> int:
    """Which of an FMAC's operands are clean in every lane it keeps, from
    `clean` ((register or 'acc', lane) -> written clean earlier in the block):
    bit 0 fs, bit 1 ft (or its broadcast lane), bit 2 ACC."""
    fmac = decode_fmac(word)
    if not fmac or clean is None:
        return 0
    op, operand, _to_acc = fmac
    dest, ft, fs = field(word, 21, 4), field(word, 16, 5), field(word, 11, 5)
    lanes = [lane for lane in range(4) if dest & (8 >> lane)]
    is_clean = lambda r, lane: r == 0 or clean.get((r, lane), False)
    known = 0
    if all(is_clean(fs, lane) for lane in lanes):
        known |= 1
    if operand < 4:
        known |= 2 if is_clean(ft, operand) else 0
    elif operand == 6:
        known |= 2 if all(is_clean(ft, lane) for lane in lanes) else 0
    if all(clean.get(("acc", lane), False) for lane in lanes):
        known |= 4
    return known


def clean_writes(word: int) -> list:
    """(register or 'acc', lanes, clean) the upper instruction writes: the
    FMAC, OPMULA, OPMSUB, ITOF and ABS leave their fields clean - but MAX and
    MINI hand an operand back as it is; FTOI leaves integers, anything else is
    not known."""
    funct, dest = word & 0x3F, field(word, 21, 4)
    ft, fs, fd = field(word, 16, 5), field(word, 11, 5), field(word, 6, 5)
    fmac = decode_fmac(word)
    if fmac:
        return [("acc" if fmac[2] else fd, dest, OP_NAMES[fmac[0]] not in ("lifted::kMax_", "lifted::kMini"))]
    if funct < 0x3C:
        if funct == 0x2E:
            return [(fd, dest & 0xE, True)]                             # OPMSUB
        if funct >= 0x30:
            return []
        return [(fd, dest, False), ("acc", 0xF, False)]
    index = special_index(word)
    if index in (0x1F, 0x2F):                                           # CLIP, NOP
        return []
    if index == 0x2E:
        return [("acc", dest & 0xE, True)]                              # OPMULA
    if 0x10 <= index <= 0x13 or index == 0x1D:
        return [(ft, dest, True)]                                       # ITOF, ABS
    if 0x14 <= index <= 0x17:
        return [(ft, dest, False)]                                      # FTOI
    return [("acc", 0xF, False)]


def emit_upper(word: int, clean: dict = None):
    """C++ for the upper instruction; (lines, written, lanes, set_flags)."""
    funct, dest = word & 0x3F, field(word, 21, 4)
    ft, fs, fd = field(word, 16, 5), field(word, 11, 5), field(word, 6, 5)
    if funct < 0x3C:
        if funct >= 0x30:
            return [], -1, 0, False
        target = fd
        flags = not (0x10 <= funct <= 0x17 or funct in (0x1D, 0x1F, 0x2B, 0x2F))
    else:
        index = special_index(word)
        if index == 0x1F:
            return ["C::ClipJudge(v, %d, %d);" % (fs, ft)], -1, 0, True
        if index == 0x2F:
            return [], -1, 0, False
        if 0x10 <= index <= 0x17 or index == 0x1D:
            target, flags = ft, False
        else:
            target, flags = -1, True
    fmac = decode_fmac(word)
    lines = []
    if fmac:
        op, operand, to_acc = fmac
        known = known_clean(word, clean)
        lines.append("C::Fmac<%s, %d, %d, %du%s>(v, %d, %d);" % (OP_NAMES[op], operand, -1 if to_acc else fd,
                                                                dest, ", %d" % known if known else "", fs, ft))
    elif funct == 0x2E:                                                 # OPMSUB
        lines.append("C::Opmsub<%du>(v, %d, %d, %d);" % (dest, fd, fs, ft))
    elif funct >= 0x3C and special_index(word) == 0x2E:                 # OPMULA
        lines.append("C::Opmula<%du>(v, %d, %d);" % (dest, fs, ft))
    elif funct >= 0x3C and 0x10 <= special_index(word) <= 0x13:         # ITOF0 4 12 15
        lines.append("C::Itof<%du, %d>(v, %d, %d);" % (dest, special_index(word) & 3, ft, fs))
    elif funct >= 0x3C and 0x14 <= special_index(word) <= 0x17:         # FTOI0 4 12 15
        lines.append("C::Ftoi<%du, %d>(v, %d, %d);" % (dest, special_index(word) & 3, ft, fs))
    elif funct >= 0x3C and special_index(word) == 0x1D:                 # ABS
        lines.append("C::Abs<%du>(v, %d, %d);" % (dest, ft, fs))
    else:
        lines.append("C::Cop2(v, 0x%08Xu);" % word)
    if flags:
        lines.append("C::Flags<%d, %du>(v);" % (target, dest))
    written = target if target > 0 else -1
    return lines, written, dest if target > 0 else 0, flags


def fuse_flags(lines: list) -> list:
    """An FMAC then its flags, as one: Fmac's SetFlags (1 Flags, 2
    StickyFlags) takes them from the result while it is in a register."""
    if len(lines) != 2 or not lines[0].startswith("C::Fmac<"):
        return lines
    mode = 1 if lines[1].startswith("C::Flags<") else 2 if lines[1].startswith("C::StickyFlags<") else 0
    if not mode:
        return lines
    head, args = lines[0][:-len(lines[0].split(">(")[-1]) - 2], lines[0].split(">(")[-1]
    params = head[len("C::Fmac<"):].split(", ")
    if len(params) == 4:
        params.append("0")
    return ["C::Fmac<%s, %d>(%s" % (", ".join(params), mode, args)]


def mac_only(lines: list) -> list:
    """The upper's flags as a fast block of a program that never reads
    STATUS sets them: MAC alone (Fmac's SetFlags 3, MacFlags), STATUS's
    sticky bits not at all."""
    out = []
    for line in lines:
        if line.startswith("C::StickyFlags<"):
            continue
        if line.startswith("C::Flags<"):
            line = "C::MacFlags<" + line[len("C::Flags<"):]
        elif line.startswith("C::Fmac<"):
            head, args = line.split(">(", 1)
            params = head[len("C::Fmac<"):].split(", ")
            if len(params) == 6:
                if params[5] == "2":
                    params = params[:5]
                elif params[5] == "1":
                    params[5] = "3"
                line = "C::Fmac<%s>(%s" % (", ".join(params), args)
        out.append(line)
    return out


# The lower operations that hold a vector register write back to the pair's
# end, and where their arguments name it: (index of `it`, index of `dest`)
# counted from the end of the argument list.
HELD_WRITES = {"Load": (-2, -1), "Move": (-3, -1), "Mr32": (-3, -1), "Mfir": (-3, -1),
               "Mfp": (-2, -1), "ThroughCop2": (-2, -1)}


def lower_writes(lines: list) -> list:
    """(register, lanes) the lower's held write may land in, from its C++ (a direct load's too: LoadNow)."""
    out = []
    for line in lines:
        line = line.strip()
        for name, (it, dest) in HELD_WRITES.items():
            if line.startswith("C::%s(v, pd, " % name):
                args = line[len("C::%s(" % name):].rstrip(");").split(", ")
                out.append((int(args[it]), int(args[dest].rstrip("u"))))
        if line.startswith("C::LoadNow(v, cyc, "):
            args = line[len("C::LoadNow("):].rstrip(");").split(", ")
            out.append((int(args[-2]), int(args[-1].rstrip("u"))))
    return out


def direct_loads(lower_lines: list, upper: int, upper_written: int) -> bool:
    """Whether the pair's held write is a load alone (LQ, LQI, LQD: nothing else uses the Pending) into a VF the
    upper neither reads nor writes - then it may land at once (LoadNow): held, it lands at the pair's end, after
    the upper read its operands, where the upper's own fields win; with no upper read or write of that VF the
    order cannot be seen."""
    held = [line for line in lower_lines if "pd" in line]
    if not held or not all(line.startswith("C::Load(v, pd, ") for line in held):
        return False
    upper_regs = {r for r, _ in upper_reads(upper)}
    for line in held:
        r = int(line[len("C::Load("):].rstrip(");").split(", ")[-2])
        if r in upper_regs or r == upper_written:
            return False
    return True


def ready_stores(block: list, pairs: dict) -> set:
    """The block's pairs whose upper must store its result's ready cycle (FinishUpper's vf_ready_): a pair i's
    result lands at its issue cycle + 4, and a pair takes a cycle at least, so it has landed by the end of pair
    i + 3. Nothing reads the store but a stall check (C::Wait, which takes the larger of it and the cycle - one
    landed is any other landed one: the cycle only grows, a store left out leaves an older, smaller one) - so it
    is left out where no pair i + 1 .. i + 3 of the block reads the register (needless_wait's checks there read
    it) and the block cannot leave after pair i, i + 1 or i + 2 (the next block's first pairs check it): a pair
    leaves after itself where it is the last, the first (a delay slot or E bit pending from before the block) or
    follows an E bit or a branch (emit_pair's may_stop / may_branch). Exact: the same stalls, the same cycles
    (God of War II's VU1: the pipeline bookkeeping 17 % of stage 2, P1's nopipe fixed work 2026-12-10 - nopipe
    itself visibly wrong). PS2_VU_ALL_READY_STORES=1: every one stored, as before."""
    if os.environ.get("PS2_VU_ALL_READY_STORES", "") not in ("", "0"):
        return set(range(len(block)))
    last = len(block) - 1

    def leaves_after(j):
        if j >= last or j == 0:
            return True
        lower, upper = pairs[block[j - 1]]
        return bool(upper & 0x40000000) or is_branch(lower, upper)[0]

    def reads(k):
        lower, upper = pairs[block[k]]
        return {r for r, _ in upper_reads(upper) + ([] if upper & 0x80000000 else lower_reads(lower))}

    stores = set()
    for i, pc in enumerate(block):
        reg = emit_upper(pairs[pc][1])[1]
        if reg <= 0:
            continue
        if i + 3 > last or any(leaves_after(j) for j in range(i, i + 3)) or \
                any(reg in reads(k) for k in range(i + 1, min(i + 4, last + 1))):
            stores.add(i)
    return stores


def needless_wait(r: int, lane: int, index: int, written: dict) -> bool:
    """Whether a stall check on (r, lane) at the block's pair `index` can never
    stall: VF0 is never written; a field written by the block's pair j lands
    at j's issue cycle + 4, and every pair takes a cycle at least, so from
    pair j + 4 on it has landed; a field the block has not written was last
    written before the block, landing by the entry cycle + 3 at the latest
    (only ever set to an issue cycle + 4, and the cycle only grows), so from
    pair 3 on."""
    if r == 0:
        return True
    j = written.get((r, lane))
    return index - j >= 4 if j is not None else index >= 3


class Flags:
    """A block's flags as the generator follows them. A pair that sets MAC
    (and STATUS) or CLIP does not queue them (FinishUpper's flag queue, a
    dozen stores and a loop to land them): it keeps them in locals, held -
    in flight - until the generator knows they have landed. A pair takes a
    cycle at least, and exactly one where it cannot stall (no Wait: `stalls`
    has those that can), so a reader at pair i knows pair j's flags landed
    (c_i >= c_j + 4) when i - j >= 4, and not when i - j < 4 with no stall
    in between; then it lands them itself (Land Mac/Clip, after what is
    still queued: older, so landed too) and reads them straight, the queue
    known empty. Where it cannot know, or as the block leaves, the held ones
    are queued as FinishUpper would have (QueueFlags) - those certain to
    have landed by then landed instead, as Issue would land them anyway.
    `held`: [(pair, 'mac' | 'clip')], in order; every one is newer than
    anything queued."""

    def __init__(self):
        self.held = []
        self.empty = False          # the queue known empty
        self.stalls = set()
        self.declared = []

    def landed(self, j: int, i: int):
        """Whether pair j's flags have landed by pair i's issue: True, False
        or None (not known: a stall between)."""
        if i - j >= 4:
            return True
        if any(k in self.stalls for k in range(j + 1, i + 1)):
            return None
        return False

    def land(self, entries: list) -> list:
        """Lines landing `entries` (a prefix of held, in order)."""
        lines = []
        if not entries:
            return lines
        if not self.empty:
            lines.append("C::LandAllFlags(v);")
        macs = [j for j, kind in entries if kind == "mac"]
        clips = [j for j, kind in entries if kind == "clip"]
        if macs:
            sticky = "".join(" | (fs%d & 0xC0u)" % j for j in macs[:-1])
            lines.append("C::LandMac(v, fm%d, fs%d%s);" % (macs[-1], macs[-1], sticky))
        if clips:
            lines.append("C::LandClip(v, fl%d);" % clips[-1])
        return lines

    @staticmethod
    def queue(entries: list) -> list:
        return ["C::QueueFlags(v, fc%d, fm%d, fs%d, 0u, true, false);" % (j, j, j) if kind == "mac" else
                "C::QueueFlags(v, fc%d, 0u, 0u, fl%d, false, true);" % (j, j) for j, kind in entries]

    def before_reader(self, i: int) -> list:
        """At a reader in pair i: the held flags landed by now landed, or all
        of them queued if it cannot tell. Changes what is held."""
        states = [self.landed(j, i) for j, _ in self.held]
        if None in states:
            # Those certain to have landed (a prefix: later pairs land later, and i - j >= 4 is True whatever
            # stalled) landed, the rest queued - not all of them queued and landed again through the queue's loop by
            # the reader (God of War II's 0x1728 culling block: six QueueFlags and their landing each pass for one
            # flag a stall made uncertain, 2026-11-26).
            count = 0
            while count < len(states) and states[count] is True:
                count += 1
            lines = self.land(self.held[:count]) + self.queue(self.held[count:])
            self.held = []
            self.empty = False
            return lines
        count = states.count(True)                  # a prefix: later pairs land later
        lines = self.land(self.held[:count])
        if count:
            self.empty = True
        self.held = self.held[count:]
        return lines

    def leaving(self, i: int, quiet: bool = False) -> str:
        """As the block leaves after pair i (its cycle then c_i + 1): those
        landed by then (i - j >= 3) landed, the rest queued - or all landed
        where it goes on into a block that is `quiet`: one that reads no
        flags in its first three pairs, nor leaves before them, so that
        anything read after has landed (held flags land by c_i + 4, and its
        third pair issues at c_i + 3 at the earliest), as Issue would have
        landed them on the way. Changes nothing: the block goes on where it
        does not leave."""
        certain = [(j, kind) for j, kind in self.held if quiet or i - j >= 3]
        rest = self.held[len(certain):]
        return " ".join(self.land(certain) + self.queue(rest))


# How a block leaves: its locals back where the driver and the Vu keep them.
LEAVE = "s.count = count; s.stopping = stopping; s.delayed = delayed; C::Cycle(v) = cyc; return;"


def leave_to(pc: int, chain: dict) -> str:
    """LEAVE where the run goes on at `pc`, a pair the generator knows: into
    that block (PS2HOST_VU_NEXT) if the program has one starting there."""
    if chain and pc in chain:
        return LEAVE[:-len("return;")] + "PS2HOST_VU_NEXT(%s);" % chain[pc]
    return LEAVE


def emit_pair(pc: int, lower: int, upper: int, mask: int, last: bool, index: int = 0,
              written: dict = None, clean: dict = None, dead_flags: bool = False,
              after: tuple = None, no_flags: bool = False, chain: dict = None, fl: Flags = None,
              quiet: set = frozenset(), no_status: bool = False, follow: int = None,
              ready_store: bool = True) -> list:
    """One pair, as Run runs it, then where the run goes: on to the next pair
    of the block, or (`last`, a branch taken, the program's end) back to the
    driver with s.pc. `index` is its place in the block and `written` where
    the block's pairs before it wrote each vector field; the pair's own
    writes are added to it. `after` is the pair before it in the block
    (lower, upper), None for the first: from the second pair on, a block
    runs with no E bit or branch pending from before it (emit_block), so
    `stopping` and `delayed` can be set only by the pair before - and are
    checked only after one that may set them. `no_flags`: the fast blocks
    of a program that never reads MAC or STATUS (fast_eligible) - an FMAC
    leaves both alone (CLIP is as ever). `no_status`: the fast blocks of a
    program that never reads STATUS - an FMAC sets MAC alone (mac_only)."""
    if written is None:
        written = {}
    immediate = bool(upper & 0x80000000)
    end = bool(upper & 0x40000000)
    reads = upper_reads(upper) + ([] if immediate else lower_reads(lower))
    out = ["    {"]
    body = []
    waits = []
    for r, lanes in reads:
        for lane in range(4):
            if lanes & (8 >> lane) and (r, lane) not in waits and not needless_wait(r, lane, index, written):
                waits.append((r, lane))
    q_waits = not immediate and (is_divide(lower) or is_wait(lower, 0x3B))
    p_waits = not immediate and (is_efu(lower) or is_wait(lower, 0x7B))
    if (waits or q_waits or p_waits) and fl is not None:
        fl.stalls.add(index)
    if waits or q_waits or p_waits:
        body.append("u64 t = cyc;")
        body += ["C::Wait(t, v, %d, %d);" % w for w in waits]
        if q_waits:
            body.append("C::WaitQ(t, v);")
        if p_waits:
            body.append("C::WaitP(t, v);")
        body.append("C::Issue(v, cyc, t);")
    else:
        body.append("C::Issue(v, cyc, cyc);")
    issue_at = len(body) - 1
    lower_lines, pending, branch = ([], False, None) if immediate else emit_lower(lower, pc, mask)
    if pending:
        body.append("C::Pending pd;")
    if branch:
        body.append("u32 branch = kNone;")
    body += lower_lines
    upper_lines, upper_written, lanes, set_flags = emit_upper(upper, clean)
    if pending and direct_loads(lower_lines, upper, upper_written):
        # The lower's only held write a load the upper never touches: straight into the register (LoadNow) -
        # the same fields, ready at the same cycle - without the Pending and Finish's blend (2026-11-23).
        body = [line.replace("C::Load(v, pd, ", "C::LoadNow(v, cyc, ") for line in body if line != "C::Pending pd;"]
        lower_lines = [line.replace("C::Load(v, pd, ", "C::LoadNow(v, cyc, ") for line in lower_lines]
        pending = False
    if no_flags and set_flags and not upper_lines[0].startswith("C::ClipJudge"):
        upper_lines = [line for line in upper_lines if not line.startswith("C::Flags<")]
        set_flags = False
    if dead_flags:
        upper_lines = [line.replace("C::Flags<", "C::StickyFlags<") for line in upper_lines]
        set_flags = False
    upper_lines = fuse_flags(upper_lines)
    if no_status:
        upper_lines = mac_only(upper_lines)
    if fl is not None and any(name in line for line in lower_lines
                              for name in ("C::Mac(v, cyc)", "C::Clip(v, cyc)", "C::Status(v, cyc)")):
        # A flag reader: what it reads landed first (Flags), and straight
        # from the Vu where the queue is known empty.
        at = len(body) - len(lower_lines)
        body[at:at] = fl.before_reader(index)
        if fl.empty:
            for k in range(len(body) - len(lower_lines), len(body)):
                body[k] = (body[k].replace("C::Mac(v, cyc)", "C::MacNow(v)")
                           .replace("C::Clip(v, cyc)", "C::ClipNow(v)")
                           .replace("C::Status(v, cyc)", "C::StatusNow(v)"))
    body += upper_lines
    # Q and P land at a pair's issue only where it can tell: a pair that
    # reads Q (an FMAC's Q operand) or P (MFP), starts a DIV or an EFU op
    # (which would replace a result due but not landed), copies the VI file
    # (MTIR, macro mode's COP2) or waits for either. Any other pair leaves
    # them to the next that can tell, which lands all that is due by then -
    # the same values in Q and P wherever they are read (IssueAt).
    fmac = decode_fmac(upper)
    lands = q_waits or p_waits or (fmac is not None and fmac[1] == 4) or any(
        name in line for line in lower_lines + upper_lines
        for name in ("Cop2(", "Mtir(", "Mfp(", "Divide(", "Efu("))
    if not lands:
        body[issue_at] = body[issue_at].replace("C::Issue(v, cyc, ", "C::IssueAt(cyc, ")
    for r, dest in lower_writes(lower_lines) + [(upper_written, lanes)]:
        for lane in range(4):
            if r > 0 and dest & (8 >> lane):
                written[(r, lane)] = index
    if clean is not None:
        # The pair's end: the lower's held writes (not known clean), then the
        # upper's, which win over them in the fields both write.
        for r, dest in lower_writes(lower_lines):
            for lane in range(4):
                if dest & (8 >> lane):
                    clean[(r, lane)] = False
        for r, dest, is_clean in clean_writes(upper):
            for lane in range(4):
                if dest & (8 >> lane) and r != 0:
                    clean[(r, lane)] = is_clean
    # The upper's ready cycle stored only where something can wait for it (ready_stores): else as VF0's - none.
    # Not with a held lower write (Finish): there the register tells which fields the upper wins over the
    # lower's - the same register, as ever.
    written_reg = upper_written if ready_store or upper_written <= 0 or pending else 0
    if immediate:
        # I's value from instruction memory as it is now, not as recorded: a game patches its constants in its
        # microcode (God of War II's 0x2070 between MPGs - one word stale, the whole program interpreted:
        # 55 % of VU1, 2026-11-26). The word is left out of the program's code check (runs_of).
        body.append("std::memcpy(&v.regs.vc[lifted::kRegI], v.micro.data() + 0x%Xu, 4);" % (pc & mask))
    sets_mac = "true" if (upper & 0x7FF) != 0x1FF else "false"
    sets_clip = "true" if (upper & 0x7FF) == 0x1FF else "false"
    if set_flags and fl is not None:
        # Held, not queued (Flags): the pair's flags as FinishUpper takes them.
        kind = "mac" if sets_mac == "true" else "clip"
        if kind == "mac":
            body.append("fm%d = C::MacLatest(v); fs%d = %s; fc%d = cyc;"
                        % (index, index, "0u" if no_status else "C::StatusLatest(v)", index))
            fl.declared.append("u32 fm%d, fs%d; u64 fc%d;" % (index, index, index))
        else:
            body.append("fl%d = C::ClipLatest(v); fc%d = cyc;" % (index, index))
            fl.declared.append("u32 fl%d; u64 fc%d;" % (index, index))
        fl.held.append((index, kind))
        set_flags = False
    flags = "true" if set_flags else "false"
    # VI0 back to 0 (End) after a block's first pair (a run may start with
    # it otherwise) and after macro mode's COP2 operations, which may write
    # it; every other pair leaves it 0 (Next).
    vi0 = index == 0 or any("Cop2(" in line for line in body)
    if pending:
        body.append("C::Finish(v, cyc, pd, %d, %du, %s, %s, %s%s);" % (written_reg, lanes, flags, sets_mac,
                                                                      sets_clip, "" if vi0 else ", false"))
    else:
        if written_reg > 0 or set_flags:
            body.append("C::FinishUpper(v, cyc, %d, %du, %s, %s, %s);" % (written_reg, lanes, flags, sets_mac,
                                                                          sets_clip))
        body.append("C::End(v, cyc);" if vi0 else "C::Next(cyc);")
    next_pc = (pc + 8) & mask
    body.append("++count;")
    leaving = fl.leaving(index) + " " if fl is not None and fl.held else ""
    # Going on into a quiet block with nothing pending (no E bit here, no
    # branch to follow): the held flags all landed (Flags.leaving).
    calm = not end and not branch
    landing_into = lambda to: (fl.leaving(index, to in quiet and calm and to in (chain or {})) + " "
                               if fl is not None and fl.held else "")
    may_stop = after is None or bool(after[1] & 0x40000000)
    may_branch = after is None or is_branch(*after)[0]
    if may_stop:
        # A branch in the E-bit pair is still taken: the program ends at its target (MSCNT goes on there).
        body.append("if (stopping) { s.pc = delayed != kNone ? delayed : 0x%Xu; s.done = true; %s%s }"
                    % (next_pc, leaving, LEAVE))
    if end:
        body.append("stopping = true;")
    new_delayed = "branch" if branch else "kNone"
    if may_branch:
        # After a branch of the block with a target of its own, delayed is
        # that target if it is set at all.
        static = after is not None and is_branch(*after)[1] == "static"
        target = (pc - 8 + 8 + imm11(after[0]) * 8) & mask if static else None
        if target is not None and follow == target and not is_branch(*after)[2] and not branch:
            # An unconditional branch whose target the block goes on with (superblock): taken, nothing to leave.
            body.append("delayed = kNone;")
        elif target is not None:
            body.append("if (delayed != kNone) { s.pc = 0x%Xu; delayed = %s; %s%s }" %
                        (target, new_delayed, landing_into(target), leave_to(target, chain)))
        else:
            body.append("if (delayed != kNone) { s.pc = delayed; delayed = %s; %s%s }" % (new_delayed, leaving, LEAVE))
    if branch:
        body.append("delayed = branch;")
    if last:
        body.append("s.pc = 0x%Xu;" % next_pc)
        if leaving:
            body.append(landing_into(next_pc).strip())
        body.append(leave_to(next_pc, chain))
    out += ["        " + line for line in body]
    out.append("    }")
    return out


def is_branch(lower: int, upper: int):
    """(a branch, its static target if it has one, conditional) for the pair's lower."""
    if upper & 0x80000000:
        return False, None, False
    op = lower >> 25
    conditional = op in (0x28, 0x29, 0x2C, 0x2D, 0x2E, 0x2F)
    if op in (0x20, 0x21) or conditional:
        return True, "static", conditional
    return op in (0x24, 0x25), None, False


def blocks_of(pairs: dict, entries: list, mask: int) -> list:
    """The program as blocks - [[pc, ...], ...] - each entered at its first
    pair only: where runs start, branch targets, the pair after an
    unconditional branch's delay slot (a return's place), the start of each
    run of code. A block ends at an unconditional branch's delay slot, at the
    pair after an E bit and where code or a leader breaks it. A conditional
    branch does not end it: the block goes on where it is not taken, and
    leaves after the delay slot where it is (a side exit) - so what the
    generator knows (the fields written, the clean registers, the flags
    held) goes on with it, where a block of its own started knowing
    nothing: the race's clipping loops were blocks of two and three pairs."""
    leaders = set(e for e in entries if e in pairs)
    for pc, (lower, upper) in pairs.items():
        branch, static, conditional = is_branch(lower, upper)
        if branch:
            if static:
                target = (pc + 8 + imm11(lower) * 8) & mask
                if target in pairs:
                    leaders.add(target)
            if not conditional:
                leaders.add((pc + 16) & mask)
        if upper & 0x40000000:
            leaders.add((pc + 16) & mask)
    blocks = []
    previous = None
    ends_block = False
    for pc in sorted(pairs):
        if not blocks or pc in leaders or ends_block or previous + 8 != pc:
            blocks.append([])
        blocks[-1].append(pc)
        lower, upper = pairs[pc]
        before = pairs.get((pc - 8) & mask)
        ends_block = bool(before and ((is_branch(*before)[0] and not is_branch(*before)[2]) or
                                      before[1] & 0x40000000))
        previous = pc
    return blocks


def reads_mac(lower: int, upper: int) -> bool:
    """FSEQ, FSSET, FSAND, FSOR, FMEQ, FMAND, FMOR: the lowers that read or
    set the landed MAC or STATUS flags (FCEQ ... FCOR and FCGET touch CLIP
    alone)."""
    return not (upper & 0x80000000) and 0x14 <= (lower >> 25) <= 0x1B


def sets_mac(upper: int) -> bool:
    """Whether the upper pushes MAC and STATUS flags (an FMAC; not CLIP)."""
    return emit_upper(upper)[3] and (upper & 0x7FF) != 0x1FF


def dead_flags(block: list, pairs: dict) -> set:
    """The block's pairs whose MAC/STATUS flags no one can see: the next
    pair j of the block that pushes its own is four or more pairs from the
    block's end, and nothing reads or sets the landed MAC or STATUS from
    after i to three pairs after j. j's flags land four cycles after it
    issues, and a pair takes one cycle at least, so from j + 4 on - and
    after the block, whatever comes next - the landed flags are j's or
    later ones; before that a reader might see i's. The block runs whole
    (it does not start where it could not: emit_block) but for its side
    exits (a conditional branch taken, after its delay slot k): none may
    come from i to three pairs after j - before j, j does not run; after
    j, its flags may not have landed. STATUS's sticky bits are still
    gathered."""
    n = len(block)
    exits = [k for k in range(1, n) if is_branch(*pairs[block[k - 1]])[0]]
    dead = set()
    for i in range(n):
        if not sets_mac(pairs[block[i]][1]):
            continue
        j = next((j for j in range(i + 1, n) if sets_mac(pairs[block[j]][1])), None)
        if j is None or j >= n - 3 or any(i <= k < j + 3 for k in exits):
            continue
        if not any(reads_mac(*pairs[block[k]]) for k in range(i + 1, j + 4)):
            dead.add(i)
    return dead


def reads_status(lower: int, upper: int) -> bool:
    """FSEQ, FSSET, FSAND, FSOR: the lowers that read or set STATUS."""
    return not (upper & 0x80000000) and 0x14 <= (lower >> 25) <= 0x17


def reads_mac_only(lower: int, upper: int) -> bool:
    """FMEQ, FMAND, FMOR: the lowers that read the landed MAC flags."""
    return not (upper & 0x80000000) and (lower >> 25) in (0x18, 0x1A, 0x1B)


def mac_live(pairs: dict, mask: int, start: int) -> bool:
    """Whether a reader of MAC can see the flags of the FMAC at `start`: a
    walk of the program from the pair after it, branches and delay slots as
    they run, until a later FMAC's flags have landed for certain - four
    pairs after it, a pair taking a cycle at least - or the program ends.
    A reader met before then (even one it reaches before `start`'s own
    flags land) sees them; so does code not recorded, or a jump to a
    register's address (where it goes is not known)."""
    END = "end"
    seen = set()
    todo = []

    def after(pc, pending):
        """The pair to run after `pc` (pending: its branch's targets, if it
        is a delay slot; END after an E bit): [(pc, pending)] or None."""
        if pending == END:
            return []
        if pending is not None:
            return [(t, None) for t in pending]
        lower, upper = pairs[pc]
        branch, static, conditional = is_branch(lower, upper)
        if branch:
            if not static:
                return None                         # JR, JALR: anywhere
            targets = [(pc + 8 + imm11(lower) * 8) & mask]
            if conditional:
                targets.append((pc + 16) & mask)
            return [((pc + 8) & mask, tuple(targets))]
        if upper & 0x40000000:
            return [((pc + 8) & mask, END)]
        return [((pc + 8) & mask, None)]

    # `start` runs as a pair of its own, or (after a branch) as its delay
    # slot - then what follows is the branch's target.
    first = after(start, None)
    if first is None:
        return True
    before = pairs.get((start - 8) & mask)
    if before and is_branch(*before)[0]:
        slot = after((start - 8) & mask, None)
        if slot is None:
            return True                             # JR, JALR: anywhere
        first += after(start, slot[0][1])
    todo = [(pc, pending, None) for pc, pending in first]
    while todo:
        pc, pending, since = todo.pop()
        if since is not None:
            since += 1
            if since >= 4:
                continue                            # a later FMAC's flags have landed
        if (pc, pending, since) in seen:
            continue
        seen.add((pc, pending, since))
        if pc not in pairs:
            return True
        lower, upper = pairs[pc]
        if pending is not None and pending != END and is_branch(lower, upper)[0]:
            return True                             # a branch in a delay slot: not followed
        if reads_mac_only(lower, upper):
            return True
        if sets_mac(upper):
            since = 0
        nexts = after(pc, pending)
        if nexts is None:
            return True
        todo += [(n, np, since) for n, np in nexts]
    return False


def fast_drops(unit: int, pairs: dict, mask: int) -> set:
    """The pairs whose MAC and STATUS flags --vu-fast leaves out, or None
    where it runs the program exact. A VU1 program only (the EE reads VU0's
    flags, CFC2; never VU1's), and one that never reads or sets STATUS
    (FSEQ ... FSOR): then the flags matter only to the MAC readers (FMEQ,
    FMAND, FMOR), and an FMAC's only where one can see them (mac_live).
    What fast mode gives up: a later run reading the flags a run left
    before an FMAC of its own lands - and so, in a program with no MAC
    reader at all, every FMAC's: mac_live's walk gives up at a jump to a
    register's address (JR, JALR: anywhere), but anywhere in the program
    there is no reader, and code beyond it is a later run's. God of War
    II's VU1 programs jump through tables (JALR VI15 after VI15 -= 5, JR
    to an ILW'd VI14): 1863 FMACs worked out MAC only for that, in the
    programs of 26 % of VIF1's stage 2 (P, 2026-12-05)."""
    if unit != 1 or any(reads_status(lower, upper) for lower, upper in pairs.values()):
        return None
    if not any(reads_mac_only(lower, upper) for lower, upper in pairs.values()):
        return {pc for pc, (lower, upper) in pairs.items() if sets_mac(upper)}
    return {pc for pc, (lower, upper) in pairs.items() if sets_mac(upper) and not mac_live(pairs, mask, pc)}


def reads_flags(lower: int, upper: int) -> bool:
    """FCEQ ... FCGET, FSEQ ... FSOR, FMEQ ... FMOR: the lowers that read or
    set the landed flags."""
    return not (upper & 0x80000000) and 0x10 <= (lower >> 25) <= 0x1C


def quiet_blocks(blocks: list, pairs: dict) -> set:
    """The blocks (by start) that read no landed flags in their first three
    pairs and run them all: three pairs or more, no branch first (a block
    leaves after its first pair with an E bit or a branch pending - which
    Flags.leaving's caller rules out - after a branch's delay slot, or
    after its last)."""
    return {b[0] for b in blocks if len(b) >= 3 and not is_branch(*pairs[b[0]])[0] and
            not any(reads_flags(*pairs[pc]) for pc in b[:3])}


def drop_unread_macs(out: list, fl) -> None:
    """A held MAC (fmN, Flags.held) that nothing in the block reads - no LandMac, QueueFlags or leave takes it:
    a later FMAC's flags replace it first on every way out - is not worked out: its FMAC sets no flags (Fmac's
    SetFlags 0; a non-FMAC upper's MacFlags line goes) and fmN = MacLatest goes. The compiler cannot drop them
    itself: MacFlagsOf writes v.mac_latest_, memory a later call might read. In a fast block held flags are read
    only through fmN (FinishUpper is told set_flags false). God of War II's hottest VU1 block (Program5 0x1728)
    worked out nine MACs and read four; MacFlagsOf was 7.6 % of the VIF1 worker (P, 2026-12-01)."""
    import re
    text = "\n".join(out)
    # (Every held MAC the block declared: Flags.held keeps only those still held at its end.)
    for index in [int(m) for line in fl.declared for m in re.findall(r"u32 fm(\d+),", line)]:
        fm = "fm%d" % index
        if len(re.findall(r"\b%s\b" % fm, text)) != 2:        # its declaration and its assignment only
            continue
        assign = "%s = C::MacLatest(v); " % fm
        at = next((k for k, line in enumerate(out) if assign in line), None)
        if at is None:
            continue
        # The pair's flag work: the nearest FMAC with SetFlags 3 (or MacFlags line) before the assignment.
        found = False
        for k in range(at, -1, -1):
            line = out[k]
            if k != at and ("C::MacLatest(v)" in line or line.strip() == "{"):
                break
            if "C::MacFlags<" in line:
                out[k] = ""
                found = True
                break
            if "C::Fmac<" in line:
                head, rest = line.split("C::Fmac<", 1)
                params, tail = rest.split(">(", 1)
                parts = params.split(", ")
                if len(parts) == 6 and parts[5] == "3":
                    out[k] = "%sC::Fmac<%s, 0>(%s" % (head, ", ".join(parts[:5]), tail)
                    found = True
                break
        if not found:
            continue
        out[at] = out[at].replace(assign, "")
        out[:] = [line.replace("u32 %s, fs%d;" % (fm, index), "u32 fs%d;" % index) for line in out]
    out[:] = [line for line in out if line != ""]


# ---------------------------------------------------------------- steady loops

# The most pairs a steady loop's pass may have.
STEADY_PAIRS = 64
# DIV / SQRT / RSQRT latencies (emit_lower).
Q_LATENCY = {0x38: 7, 0x39: 7, 0x3A: 13}


def lower_kind(word: int):
    """What a steady pass does with a lower: ('vi', lines) - VI and memory alone, emit_lower's lines as they are;
    ('lq', it, dest, base, offset, step) - step -1 before (LQD), +1 after (LQI); ('sq', fs, dest, base, offset,
    step); ('move' | 'mr32', it, fs, dest); ('mfir', it, is, dest); ('mtir', it, fs, fsf); ('div', index, fs, fsf,
    ft, ftf); ('branch',); ('none',); None where it cannot (the loop is left to the blocks)."""
    op, dest = word >> 25, field(word, 21, 4)
    it, is_ = field(word, 16, 5), field(word, 11, 5)
    if op == 0x40:
        funct = word & 0x3F
        if 0x30 <= funct <= 0x35 and funct != 0x33:
            return ("vi", emit_lower(word, 0, 0x3FFF)[0])
        if funct < 0x3C:
            return None
        index = special_index(word)
        fsf, ftf = field(word, 21, 2), field(word, 23, 2)
        if index in (0x64, 0x30, 0x31, 0x3D) and it == 0:
            return ("none",)
        if index in (0x34, 0x36):
            return ("lq", it, dest, is_, 0, 1 if index == 0x34 else -1)
        if index in (0x35, 0x37):
            return ("sq", is_, dest, it, 0, 1 if index == 0x35 else -1)
        if index in (0x3E, 0x3F, 0x68, 0x69):
            return ("vi", emit_lower(word, 0, 0x3FFF)[0])
        if index == 0x30:
            return ("move", it, is_, dest)
        if index == 0x31:
            return ("mr32", it, is_, dest)
        if index == 0x3D:
            return ("mfir", it, is_, dest)
        if index == 0x3C:
            return ("mtir", it, is_, fsf) if 0 < it < 16 else ("none",)
        if index in Q_LATENCY:
            return ("div", index, is_, fsf, it, ftf)
        if index == 0x3B:
            return ("none",)
        # P (P1 2026-12-13): an EFU op starts P's next value as DIV starts Q's; MFP takes P as it has landed
        # into a VF (always stamped - no HoldVf); WAITP waits for P (steady_loop: never a stall in a pass).
        if 0x70 <= index <= 0x7E and index not in (0x77, 0x7B):
            return ("efu", index, is_, fsf)
        if index == 0x64:
            return ("mfp", it, dest)
        if index == 0x7B:
            return ("waitp",)
        return None
    if op == 0x00:
        return ("lq", it, dest, is_, imm11(word), 0)
    if op == 0x01:
        return ("sq", is_, dest, it, imm11(word), 0)
    if op in (0x04, 0x05, 0x08, 0x09):
        return ("vi", emit_lower(word, 0, 0x3FFF)[0])
    if op in (0x20, 0x28, 0x29, 0x2C, 0x2D, 0x2E, 0x2F):
        return ("branch",)
    if op in (0x18, 0x1A, 0x1B):                                        # FMEQ FMAND FMOR
        return ("macread", op, it, is_)
    if op in (0x10, 0x12, 0x13, 0x1C):                                  # FCEQ FCAND FCOR FCGET
        return ("clipread", op, 1 if op != 0x1C else it, word & 0xFFFFFF)
    return None


def upper_kind(word: int):
    """('fmac', op, operand, to (-1 ACC, 0 none), dest, fs, ft); ('itof' | 'ftoi', shift, ft, fs, dest);
    ('none',); None where a steady pass cannot."""
    funct, dest = word & 0x3F, field(word, 21, 4)
    ft, fs, fd = field(word, 16, 5), field(word, 11, 5), field(word, 6, 5)
    if 0x30 <= funct < 0x3C:
        return ("none",)
    if funct >= 0x3C:
        index = special_index(word)
        if index == 0x2F:
            return ("none",)
        if index == 0x1F:                                               # CLIP: the judgement into a local
            return ("clip", field(word, 11, 5), field(word, 16, 5))
        if 0x10 <= index <= 0x13:
            return ("itof", index & 3, ft, fs, dest)
        if 0x14 <= index <= 0x17:
            return ("ftoi", index & 3, ft, fs, dest)
    fmac = decode_fmac(word)
    if fmac is None:
        return None
    op, operand, to_acc = fmac
    return ("fmac", op, operand, -1 if to_acc else fd, dest, fs, ft)


def loop_path(head: int, pairs: dict, mask: int, every: bool = False):
    """The pass of the loop that goes round to `head` - [(pc, taken)] in the order it runs, `taken` for a branch
    pair whether the pass takes it - closed by a branch taken back to `head`; None unless there is exactly one."""
    found = []

    def walk(pc, path, depth):
        if len(found) > (STEADY_PATHS if every else 1) or depth > STEADY_PAIRS:
            return
        if pc not in pairs:
            return
        lower, upper = pairs[pc]
        if upper & 0x40000000:
            return
        branch, static, conditional = is_branch(lower, upper)
        if not branch:
            nxt = (pc + 8) & mask
            if nxt == head:
                return                                  # (run into, not branched to: no call site)
            walk(nxt, path + [(pc, None)], depth + 1)
            return
        if static != "static":
            return
        slot = (pc + 8) & mask
        if slot not in pairs or is_branch(*pairs[slot])[0] or pairs[slot][1] & 0x40000000:
            return
        target = (pc + 8 + imm11(lower) * 8) & mask
        choices = [(True, target)] + ([(False, (pc + 16) & mask)] if conditional else [])
        for taken, nxt in choices:
            step = path + [(pc, taken), (slot, None)]
            if nxt == head:
                if taken:
                    found.append(step)
                continue
            if any(p == nxt for p, _ in step):
                continue
            walk(nxt, step, depth + 2)

    walk(head, [], 0)
    if every:
        return found
    return found[0] if len(found) == 1 else None


# The most passes loop_paths gives one head (a loop with more: none of them steady).
STEADY_PATHS = 16


def loop_paths(head: int, pairs: dict, mask: int) -> list:
    """Every pass of the loop that goes round to `head` (as loop_path's), up to STEADY_PATHS."""
    return loop_path(head, pairs, mask, every=True)


def steady_loop(head: int, pairs: dict, mask: int, path: list = None, stamped: dict = None):
    """A loop whose passes after the first can run as one (emit_steady), or None. Its pass must: use only what
    lower_kind / upper_kind take; branch where its counters say before it starts (each branch's VI written in
    the pass only by IADDIU / ISUBIU / IADDI of itself, the other operand not at all); run without a stall once
    it runs pass after pass (every VF field read at least four pairs after the pass's last write of it - a
    cycle a pair - and Q's DIV at most once, landing within a pass); and write a MOVE's (MR32's, MFIR's) fields
    with nothing else of the pass (their ready cycles are stamped only where the value changed: HoldVf)."""
    if path is None:
        path = loop_path(head, pairs, mask)
    if path is None:
        return None
    n = len(path)
    lowers, uppers = [], []
    for pc, _ in path:
        lower, upper = pairs[pc]
        uk = upper_kind(upper)
        lk = ("imm",) if upper & 0x80000000 else lower_kind(lower)
        if uk is None or lk is None:
            return None
        if lk[0] == "vi" and any("C::Mac(" in s or "C::Clip(" in s or "C::Status(" in s for s in lk[1]):
            return None
        lowers.append(lk)
        uppers.append(uk)
    # The fields each pair reads and writes.
    reads, writes, dynamic = [], [], {}
    for i, (pc, _) in enumerate(path):
        lower, upper = pairs[pc]
        r = upper_reads(upper) + ([] if upper & 0x80000000 else lower_reads(lower))
        reads.append([(reg, lane) for reg, lanes in r for lane in range(4) if lanes & (8 >> lane) and reg])
        w = []
        uk, lk = uppers[i], lowers[i]
        upper_reg, upper_lanes = 0, 0
        if uk[0] == "fmac" and uk[3] > 0:
            upper_reg, upper_lanes = uk[3], uk[4]
        elif uk[0] in ("itof", "ftoi") and uk[2] > 0:
            upper_reg, upper_lanes = uk[2], uk[4]
        w += [(upper_reg, lane) for lane in range(4) if upper_lanes & (8 >> lane)] if upper_reg else []
        if lk[0] in ("lq", "mfp") and lk[1] > 0:
            w += [(lk[1], lane) for lane in range(4) if lk[2] & (8 >> lane)]
        if lk[0] in ("move", "mr32", "mfir") and lk[1] > 0:
            landing = lk[3] & ~(upper_lanes if upper_reg == lk[1] else 0)
            if stamped is not None and i in stamped:
                # An arm's variant (steady_arms): the MOVE taken as changing its fields (stamped, a write as any)
                # or as leaving them as they were (HoldVf stamps nothing: no write) - the pass checks which.
                if stamped[i]:
                    w += [(lk[1], lane) for lane in range(4) if landing & (8 >> lane)]
            else:
                for lane in range(4):
                    if landing & (8 >> lane):
                        dynamic[(lk[1], lane)] = i
        writes.append(w)
    # A MOVE's field the pass also writes otherwise: after the MOVE, its write's stamp alone (the field static);
    # before it, the MOVE's stamp where it changed the value, else that write's ("before": the move's pair, the
    # latest such write's index - one for all the MOVE's fields).
    before_move = {}
    moved = dict(dynamic)                               # every field a MOVE writes (for the stalls)
    for f, i in list(dynamic.items()):
        others = [j for j in range(n) if f in writes[j]]
        if any(j > i for j in others):
            del dynamic[f]
        elif others:
            if before_move.setdefault(i, others[-1]) != others[-1]:
                return None
    for i in set(dynamic.values()):
        lanes = [f for f, k in dynamic.items() if k == i]
        if i in before_move and not all(any(f in writes[j] for j in range(i)) for f in lanes):
            return None
    # The pass's timing pass after pass: each pair's issue offset from the pass's start (o) and the pass's length
    # in cycles (period), found by running passes until they repeat. A stall is taken only where a write of the
    # same pass makes it (the state before the passes, a MOVE that may not stamp - HoldVf - or a DIV still in
    # flight never may: then the passes could run shorter than found).
    def field_writers(f, lo, hi):
        return [j for j in range(lo, hi) if f in writes[j] or moved.get(f) == j]
    o, period = list(range(n)), n
    for _ in range(16):
        new = []
        for i in range(n):
            t = new[-1] + 1 if new else 0
            for f in reads[i]:
                inside = field_writers(f, 0, i)
                if inside:
                    t = max(t, new[inside[-1]] + 4)
                else:
                    outside = field_writers(f, i, n)
                    if outside:
                        t = max(t, o[outside[-1]] + 4 - period)
            new.append(t)
        if new == o and new[-1] + 1 == period:
            break
        o, period = new, new[-1] + 1
    else:
        return None
    for i in range(n):
        base = o[i - 1] + 1 if i else 0
        own, other = base, -1 << 30
        for f in reads[i]:
            inside = field_writers(f, 0, i)
            if inside:
                j = inside[-1]
                if f in writes[j]:
                    own = max(own, o[j] + 4)
                else:
                    other = max(other, o[j] + 4)
            else:
                outside = field_writers(f, i, n)
                if outside:
                    other = max(other, o[outside[-1]] + 4 - period)
        if other > own or own != o[i]:
            return None
    # Q: each DIV lands before the next one starts (no WaitQ stall: the one before it lands by its issue).
    divs = [i for i, lk in enumerate(lowers) if lk[0] == "div"]
    lands = []
    for i, (pc, _) in enumerate(path):
        lower, upper = pairs[pc]
        uk = uppers[i]
        # (the pairs that land Q and P in the blocks - emit_pair's `lands`: a Q operand, DIV, MTIR, WAITQ, and
        # MFP, an EFU op, WAITP)
        if (uk[0] == "fmac" and uk[2] == 4) or lowers[i][0] in ("div", "mtir", "efu", "mfp", "waitp") or \
                (not upper & 0x80000000 and is_wait(lower, 0x3B)):
            lands.append(i)
    q = []
    for k, d in enumerate(divs):
        latency = Q_LATENCY[lowers[d][1]]
        following = o[divs[k + 1]] if k + 1 < len(divs) else o[divs[0]] + period
        if following - o[d] < latency:
            return None
        later = [i for i in lands if i > d and o[i] >= o[d] + latency]
        land = later[0] if later else next(i for i in lands if o[i] + period >= o[d] + latency)
        q.append((d, latency, land))
    # (At most the last DIV lands in the next pass.)
    if any(land <= d for d, _, land in q[:-1]):
        return None
    # P as Q: each EFU op's result ready by the next one's issue (no WaitP stall), landing at the first pair that
    # lands P from then on; at most the last lands in the next pass. A WAITP must find P ready (no stall): the
    # EFU op before it - in the pass, else the pass before's last - ready by its issue.
    efus = [i for i, lk in enumerate(lowers) if lk[0] == "efu"]
    p = []
    for k, d in enumerate(efus):
        latency = EFU_LATENCY[(lowers[d][1] - 0x70) & 15]
        following = o[efus[k + 1]] if k + 1 < len(efus) else o[efus[0]] + period
        if following - o[d] < latency:
            return None
        later = [i for i in lands if i > d and o[i] >= o[d] + latency]
        land = later[0] if later else next((i for i in lands if o[i] + period >= o[d] + latency), None)
        if land is None:
            return None
        p.append((d, latency, land))
    if any(land <= d for d, _, land in p[:-1]):
        return None
    for i, lk in enumerate(lowers):
        if lk[0] != "waitp" or not efus:
            continue
        before = [d for d in efus if d < i]
        d, at = (before[-1], o[before[-1]]) if before else (efus[-1], o[efus[-1]] - period)
        if o[i] < at + EFU_LATENCY[(lowers[d][1] - 0x70) & 15]:
            return None
    # The branches, from the counters at the pass's start. A counter steps by an immediate (IADDIU / ISUBIU /
    # IADDI of itself) or by a VI the pass never writes (IADD / ISUB of itself - God of War II's 0x04A8-style back
    # edges, vi10 += vi8): its delta at a pair is (the immediates so far, ((that VI, +1 / -1), ...)), the VIs
    # read as the pass starts - the same value all the pass (P1 2026-12-13).
    vi_written = set()
    for i, (pc, _) in enumerate(path):
        lower, upper = pairs[pc]
        if upper & 0x80000000:
            continue
        lk = lowers[i]
        for line in (lk[1] if lk[0] == "vi" else []):
            if line.startswith("C::SetVi(v, "):
                vi_written.add(int(line[len("C::SetVi(v, "):].split(",")[0]))
        if lk[0] in ("lq", "sq") and lk[5]:
            vi_written.add(lk[3])
        if lk[0] == "mtir":
            vi_written.add(lk[1])
        if lk[0] in ("macread", "clipread"):
            vi_written.add(lk[2])
    deltas, steps, opaque = {}, {}, set()
    conditions, guards, branch_at = [], [], []
    for i, (pc, taken) in enumerate(path):
        lower, upper = pairs[pc]
        if upper & 0x80000000:
            continue
        op = lower >> 25
        it, is_ = field(lower, 16, 5), field(lower, 11, 5)
        if taken is not None and op != 0x20:
            regs = [is_] + ([it] if op in (0x28, 0x29) else [])
            values = []
            guarded = False
            for reg in regs:
                if reg in opaque:
                    guarded = True              # data: checked in the pass as it runs (a guard), not before
                values.append((reg, deltas.get(reg, 0), tuple(steps.get(reg, ()))))
            if guarded:
                guards.append((i, op, regs, taken))
            else:
                conditions.append((op, values, taken))
                branch_at.append(i)
        lk = lowers[i]
        unsigned = (field(lower, 21, 4) << 11) | field(lower, 0, 11)
        id_ = field(lower, 6, 5)
        funct = lower & 0x3F
        if op in (0x08, 0x09) and it == is_:
            deltas[it] = deltas.get(it, 0) + (unsigned if op == 0x08 else -unsigned)
        elif op == 0x40 and funct == 0x32 and it == is_:
            ident = field(lower, 6, 5)
            deltas[it] = deltas.get(it, 0) + (ident - 32 if ident & 0x10 else ident)
        elif op == 0x40 and funct in (0x30, 0x31) and id_ and (id_ == is_ or (funct == 0x30 and id_ == it)) and \
                (it if id_ == is_ else is_) not in vi_written and (it if id_ == is_ else is_) != id_:
            # IADD id = id + r / r + id, ISUB id = id - r: r never written in the pass (VI0 reads 0: no step)
            r = it if id_ == is_ else is_
            if r:
                steps[id_] = steps.get(id_, ()) + ((r, -1 if funct == 0x31 else 1),)
        else:
            for line in (lk[1] if lk[0] == "vi" else []):
                if line.startswith("C::SetVi(v, "):
                    opaque.add(int(line[len("C::SetVi(v, "):].split(",")[0]))
            if lk[0] in ("lq", "sq") and lk[5]:
                opaque.add(lk[3])
            if lk[0] == "mtir":
                opaque.add(lk[1])
            if lk[0] in ("macread", "clipread"):
                opaque.add(lk[2])
    # A counter the pass also writes otherwise (after its branch): a guard too - read as the branch reads it.
    kept = []
    for k, (op, values, taken) in enumerate(conditions):
        if any(reg in opaque for reg, _, _ in values):
            guards.append((branch_at[k], op, [reg for reg, _, _ in values], taken))
        else:
            kept.append((op, values, taken))
    conditions = kept
    guards.sort()
    # A guard rolls its pass back (emit_steady): nothing may be stored before the last one.
    if guards:
        last_guard = guards[-1][0]
        for i in range(last_guard):
            lk = lowers[i]
            if lk[0] == "sq" or (lk[0] == "vi" and any("C::Store" in s or "C::Put" in s for s in lk[1])):
                return None
    flagged = [i for i, (pc, _) in enumerate(path) if emit_upper(pairs[path[i][0]][1])[3]
               and uppers[i][0] != "clip"]
    clips = [i for i, uk in enumerate(uppers) if uk[0] == "clip"]
    return {"head": head, "path": path, "lowers": lowers, "uppers": uppers, "writes": writes, "flagged": flagged,
            "dynamic": dynamic, "moved": moved, "before_move": before_move, "o": o, "period": period, "reads": reads, "q": q, "p": p, "lands": lands,
            "conditions": conditions, "guards": guards, "clips": clips, "stamped": dict(stamped or {})}


# The most variants steady_arms takes for one head (paths x their MOVEs' stamped / same; the stats count 8).
STEADY_ARMS = 8


def steady_arms(head: int, pairs: dict, mask: int):
    """A loop whose pass goes one of several ways, each steady on its own (P1 2026-12-13, God of War II's clipping
    loop 0x0CD8: a data branch picks one of two arms, and an arm's MFIR stalls the pass or not as it changes its
    field): the variants - a path of loop_paths and, for each MOVE-kind pair in it, whether it changes its fields
    (stamped) or not - that steady_loop takes, at most STEADY_ARMS, shortest first, as {"head", "arms": [loop...]};
    None unless two or more. Any two must follow each other as each runs alone: the pass of one then the other
    (steady_loop over the two paths as one) gives each pair the offset it has in its own pass - no stall reaches
    across the switch. Each MAC / CLIP reader finds its flags in its own pass, none waits on Q or P, the counters'
    conditions are the same in all, and no MOVE is left to the runtime stamp (dynamic): the pass decides each."""
    paths = loop_paths(head, pairs, mask)
    if not paths or len(paths) > STEADY_PATHS:
        return None
    variants = []
    for path in sorted(paths, key=len):
        moves = [i for i, (pc, _) in enumerate(path)
                 if not pairs[pc][1] & 0x80000000 and (lower_kind(pairs[pc][0]) or ("",))[0] in ("move", "mr32", "mfir")
                 and lower_kind(pairs[pc][0])[1] > 0]
        if len(moves) > 2:
            continue
        for bits in range(1 << len(moves)):
            stamped = {m: bool(bits >> k & 1) for k, m in enumerate(moves)}
            loop = steady_loop(head, pairs, mask, path, stamped)
            if loop is None or loop["dynamic"] or loop["q"] or loop["p"]:
                continue
            o, period = loop["o"], loop["period"]
            own = True
            for i, lk in enumerate(loop["lowers"]):
                if lk[0] == "macread" and not [j for j in loop["flagged"] if j < i and o[j] + 4 <= o[i]]:
                    own = False
                if lk[0] == "clipread" and not [j for j in loop["clips"] if j < i and o[j] + 4 <= o[i]]:
                    own = False
            if own and loop["conditions"] == (variants or [loop])[0]["conditions"] and \
                    all(arms_follow(head, pairs, mask, x, loop) for x in variants):
                variants.append(loop)               # (shortest first, each one that goes with all kept before)
            if len(variants) >= STEADY_ARMS:
                break
        if len(variants) >= STEADY_ARMS:
            break
    # A MOVE taken one way with no arm for the other is a guard of its own (rolled back): no store before it.
    for x in list(variants):
        for m, s in x["stamped"].items():
            if not any(y["path"] == x["path"] and y["stamped"].get(m) == (not s) for y in variants) and \
                    any(lk[0] == "sq" for lk in x["lowers"][:m]):
                variants.remove(x)
                break
    if len(variants) < 2:
        return None
    return {"head": head, "arms": variants}


def arms_follow(head: int, pairs: dict, mask: int, x: dict, y: dict) -> bool:
    """Two arms (steady_arms) that follow each other either way with the offsets each has alone."""
    for a, b in ((x, y), (y, x)):
        both = dict(a["stamped"])
        both.update({len(a["path"]) + i: s for i, s in b["stamped"].items()})
        ab = steady_loop(head, pairs, mask, a["path"] + b["path"], both)
        if ab is None or ab["period"] != a["period"] + b["period"] or \
                ab["o"] != a["o"] + [t + a["period"] for t in b["o"]]:
            return False
    return True


def steady_loops(pairs: dict, mask: int, unit: int) -> dict:
    """{head: loop} for the program's loops that steady_loop takes (VU1)."""
    if unit != 1:
        return {}
    heads = set()
    for pc, (lower, upper) in pairs.items():
        branch, static, _ = is_branch(lower, upper)
        if branch and static == "static":
            heads.add((pc + 8 + imm11(lower) * 8) & mask)
    loops = {}
    guarded = os.environ.get("PS2HOST_VU_STEADY_GUARDS", "1") != "0"
    for head in sorted(heads):
        loop = steady_loop(head, pairs, mask)
        if loop is not None and loop["guards"] and not guarded:
            loop = None
        if loop is None and guarded:
            # Several passes (a data branch inside): the shortest one that steady_loop takes, its data branches
            # guards - a pass that goes another way is rolled back and left to the blocks (2026-12-13, God of
            # War II's clipping loops: program E0's 0CD8, 1258's 1728).
            paths = loop_paths(head, pairs, mask)
            if paths and len(paths) <= STEADY_PATHS:
                for path in sorted(paths, key=len):
                    loop = steady_loop(head, pairs, mask, path)
                    if loop is not None:
                        break
        # Several ways a pass goes, each steady (steady_arms): all of them in one function, the one-path loop (if
        # any) its fallback (PS2HOST_VU_STEADY_ARMS=0). PS2HOST_VU_ARMS=0 at generation: none (P1 2026-12-13).
        if guarded and os.environ.get("PS2HOST_VU_ARMS", "1") != "0" and (loop is None or loop["guards"]):
            armed = steady_arms(head, pairs, mask)
            if armed is not None:
                armed["path"] = armed["arms"][0]["path"]    # (the call site: the shortest arm's closing branch)
                armed["single"] = loop
                loop = armed
        if loop is not None:
            loops[head] = loop
    # The same loop from another head (a branch into the middle of an arms loop's pass - God of War II's 0CD8 and
    # 0D78, 0D40 going to 0D78): its one-path function would be called first in each pass and hold it, the arms
    # function left the passes it rolls back. It yields to the arms (nothing while PS2HOST_VU_STEADY_ARMS is on).
    # An arms loop that is a rotation of another (0D50 of 0CD8) yields the same way to the one with the most arms
    # (then the lowest head); with the arms off it runs its one-path function as before.
    armed = sorted(((-len(loop["arms"]), head, {pc for a in loop["arms"] for pc, _ in a["path"]})
                    for head, loop in loops.items() if "arms" in loop), key=lambda t: (t[0], t[1]))
    for head, loop in loops.items():
        pcs = {pc for a in loop["arms"] for pc, _ in a["path"]} if "arms" in loop else {pc for pc, _ in loop["path"]}
        if "arms" not in loop and not loop["guards"]:
            continue
        for _, other, other_pcs in armed:
            if other == head:
                break                               # (none before it in that order holds it: it stays)
            if pcs <= other_pcs:
                loop["yields"] = True
                break
    return loops


def steady_vi_locals(out: list) -> list:
    """A steady function's VI registers (VI1-VI15) in locals viN (P1 2026-12-13, the profile of 0CD8's arms fn:
    Vi + SetVi 22 % - the stores through QuadV may alias v.regs.vc, so every C::Vi was a load): loaded where the
    passes start ("    u64 c = c0;"), every C::Vi(v, N) / C::SetVi(v, N, x); after it on the locals, written back
    after the do-while (after its rollback, if any). The function's text as emit_steady / emit_steady_arms make it."""
    import re
    try:
        start = out.index("    u64 c = c0;")
        end = next(k for k in range(start, len(out)) if out[k].startswith("    } while ("))
    except (ValueError, StopIteration):
        return out
    after = end + 1
    if after < len(out) and out[after] == "    if (rolled) {":
        after = next(k for k in range(after, len(out)) if out[k] == "    }") + 1
    used, written = set(), set()
    get = re.compile(r"C::Vi\(v, (\d+)\)")
    put = re.compile(r"^(\s*)C::SetVi\(v, (\d+), (.*)\);$")
    store_vi = re.compile(r"C::StoreVi<(\w+)>\(v, (.*), (\d+)\);")
    body = []
    for line in out[start:after]:
        m = put.match(line)
        if m and 0 < int(m.group(2)) < 16:
            r = int(m.group(2))
            written.add(r)
            used.add(r)
            line = "%svi%d = u32(%s) & 0xFFFFu;" % (m.group(1), r, m.group(3))
        line = get.sub(lambda g: ("vi%s" % g.group(1)) if 0 < int(g.group(1)) < 16 else g.group(0), line)
        # ISW / ISWR: StoreVi reads the VI by its number - the local's value instead (StoreViValue)
        line = store_vi.sub(lambda g: ("C::StoreViValue<%s>(v, %s, %s);" % (
            g.group(1), g.group(2), "vi%s" % g.group(3) if 0 < int(g.group(3)) < 16 else "0u")), line)
        used |= {int(n) for n in re.findall(r"\bvi(\d+)\b", line) if 0 < int(n) < 16}
        body.append(line)
    if not used:
        return out
    load = ["    u32 vi%d = C::Vi(v, %d);" % (r, r) for r in sorted(used)]
    store = ["    C::SetVi(v, %d, vi%d);" % (r, r) for r in sorted(written)]
    return out[:start] + load + body + store + out[after:]


def guard_text(gop: int, gregs: list) -> str:
    """A data branch's condition as the blocks have it (emit_lower): the VI registers as they stand."""
    cond = {0x28: "a == b", 0x29: "a != b", 0x2C: "a < 0", 0x2D: "a > 0", 0x2E: "a <= 0", 0x2F: "a >= 0"}[gop]
    a = "std::int16_t(C::Vi(v, %d))" % gregs[0]
    b = "std::int16_t(C::Vi(v, %d))" % gregs[1] if len(gregs) > 1 else "0"
    return cond.replace("a", "(%s)" % a, 1).replace("b", "(%s)" % b, 1)


def steady_pair(loop: dict, i: int, ctx: dict) -> list:
    """One pair of a steady pass (emit_steady, emit_steady_arms): its lines after the guards, the locals named by
    ctx["name"](i) (fmN, fcN, frN, ldN, mvN: the pair's index in a single pass, its node in an arm tree).
    ctx: "sources" / "clip_sources" {i: (local, _)} - where a MAC / CLIP reader takes its flags, "flagged", "q",
    "pq", "dynamic", "no_status", "stamp" (arms: each VF field written stamps its runtime ready local, rfR_L, at
    c + its offset + 4), "decide" (arms: {i: local} - a MOVE whose change the pass tells: the bool)."""
    lowers, uppers, o, path = loop["lowers"], loop["uppers"], loop["o"], loop["path"]
    lk, uk = lowers[i], uppers[i]
    nm = ctx["name"]
    vf = lambda r: "vf%02d" % r if r else "vf00"
    sources, clip_sources, flagged = ctx["sources"], ctx["clip_sources"], ctx["flagged"]
    q, pq, dynamic = ctx["q"], ctx["pq"], ctx["dynamic"]
    body = []
    if any(i == land for _, _, land in q):
        body.append("q = qn;")
    if any(i == land for _, _, land in pq):
        body.append("p = pn;")
    held = None
    div = None
    efu = None
    if lk[0] == "vi":
        body += lk[1]
    elif lk[0] == "lq":
        _, it, dest, base, offset, step = lk
        if step < 0:
            body += setvi(base, "C::Vi(v, %d) - 1" % base)
        body.append("const __m128i ld%s = _mm_loadu_si128(C::QuadV(v, C::Vi(v, %d) + 0x%Xu));"
                    % (nm(i), base, offset & 0xFFFFFFFF))
        if step > 0:
            body += setvi(base, "C::Vi(v, %d) + 1" % base)
        if it > 0:
            held = (it, dest, "ld%s" % nm(i), False)
    elif lk[0] == "sq":
        _, fs, dest, base, offset, step = lk
        if step < 0:
            body += setvi(base, "C::Vi(v, %d) - 1" % base)
        address = "C::Vi(v, %d) + 0x%Xu" % (base, offset & 0xFFFFFFFF)
        if dest == 15:
            body.append("_mm_storeu_si128(C::QuadV(v, %s), %s);" % (address, vf(fs)))
        elif dest:
            body.append("{ __m128i* to = C::QuadV(v, %s); _mm_storeu_si128(to, C::Blend(C::LaneMask(%du), %s, "
                        "_mm_loadu_si128(to))); }" % (address, dest, vf(fs)))
        if step > 0:
            body += setvi(base, "C::Vi(v, %d) + 1" % base)
    elif lk[0] in ("move", "mr32", "mfir"):
        _, it, src, dest = lk
        if lk[0] == "move":
            value = vf(src)
        elif lk[0] == "mr32":
            value = "_mm_shuffle_epi32(%s, _MM_SHUFFLE(0, 3, 2, 1))" % vf(src)
        else:
            value = "_mm_set1_epi32(int(std::int16_t(C::Vi(v, %d))))" % src
        body.append("const __m128i mv%s = C::Blend(C::LaneMask(%du), %s, %s);" % (nm(i), dest, value, vf(it)))
        if i in dynamic.values():
            body.append("if (_mm_movemask_epi8(_mm_cmpeq_epi32(mv%s, %s)) != 0xFFFF) rdy%s = c + %d;"
                        % (nm(i), vf(it), nm(i), o[i] + 4))
        if i in ctx.get("decide", {}):
            body.append("%s = _mm_movemask_epi8(_mm_cmpeq_epi32(mv%s, %s)) != 0xFFFF;"
                        % (ctx["decide"][i], nm(i), vf(it)))
        elif i in ctx.get("expect", {}):
            # (arms) a MOVE taken one way only: the other is a guard (rolled back)
            body.append("if ((_mm_movemask_epi8(_mm_cmpeq_epi32(mv%s, %s)) != 0xFFFF) != %s) { rolled = true; break; }"
                        % (nm(i), vf(it), "true" if ctx["expect"][i] else "false"))
        held = (it, dest, "mv%s" % nm(i), True)
    elif lk[0] == "mtir":
        _, it, fs, fsf = lk
        body += setvi(it, "C::Field(%s, %d) & 0xFFFF" % (vf(fs), fsf))
    elif lk[0] == "macread":
        _, op, it, is_ = lk
        src = sources[i][0]
        body += setvi(it, {0x18: "u32((C::Vi(v, %d) & 0xFFFF) == (%s & 0xFFFF))",
                           0x1A: "C::Vi(v, %d) & %s", 0x1B: "C::Vi(v, %d) | %s"}[op] % (is_, src))
    elif lk[0] == "clipread":
        _, op, it, imm = lk
        src = clip_sources[i][0]
        body += setvi(it, {0x10: "u32((%s & 0xFFFFFF) == 0x%Xu)" % (src, imm),
                           0x12: "u32((%s & 0x%Xu) != 0)" % (src, imm),
                           0x13: "u32(((%s | 0x%Xu) & 0xFFFFFF) == 0xFFFFFF)" % (src, imm),
                           0x1C: "%s & 0xFFF" % src}[op])
    elif lk[0] == "div":
        _, index, fs, fsf, ft, ftf = lk
        if index == 0x38:
            body.append("const u32 dv = C::DivBits(C::Field(%s, %d), C::Field(%s, %d));" % (vf(fs), fsf, vf(ft), ftf))
        elif index == 0x39:
            body.append("const u32 dv = C::SqrtBits(C::Field(%s, %d));" % (vf(ft), ftf))
        else:
            body.append("const u32 dv = C::RsqrtBits(C::Field(%s, %d), C::Field(%s, %d));" % (vf(fs), fsf, vf(ft), ftf))
        div = True
    elif lk[0] == "efu":
        _, index, fs, fsf = lk
        lines, value = efu_value(index, lambda lane: "lifted::Value(C::Field(%s, %d))" % (vf(fs), lane), fsf)
        body.append("u32 ev;")
        body.append("if (lifted::g_efu_exact) { alignas(16) u32 ef[4]; "
                    "_mm_store_si128(reinterpret_cast<__m128i*>(ef), %s); ev = lifted::efu::Exact(0x%X, ef, %d); }"
                    % (vf(fs), index, fsf))
        body.append("else { %s }" % " ".join(lines + ["ev = lifted::Result(%s);" % value]))
        efu = True
    elif lk[0] == "mfp":
        _, it, dest = lk
        if it > 0:
            held = (it, dest, "_mm_set1_epi32(int(p))", False)
    upper_reg, upper_lanes = 0, 0
    if uk[0] == "fmac":
        _, op, operand, to, dest, fs, ft = uk
        if i in flagged or (to != 0 and dest):
            b = {4: "_mm_set1_epi32(int(q))", 5: "_mm_set1_epi32(int(iv))", 6: vf(ft)}.get(
                operand, "C::Bc<%d>(%s)" % (operand, vf(ft)))
            body.append("const __m128i fr%s = C::FmacV<%s>(%s, %s, acc);" % (nm(i), OP_NAMES[op], vf(fs), b))
            result = "fr%s" % nm(i)
            if i in flagged:
                body.append("fm%s = C::MacOf<%du>(fr%s);" % (nm(i), dest, nm(i)))
                if not ctx["no_status"]:
                    body.append("sl = C::StatusOf(sl, fm%s); fs%s = sl;" % (nm(i), nm(i)))
        if to != 0 and dest:
            target = "acc" if to < 0 else vf(to)
            if dest == 15:
                body.append("%s = %s;" % (target, result))
            else:
                body.append("%s = C::Blend(C::LaneMask(%du), %s, %s);" % (target, dest, result, target))
            if to > 0:
                upper_reg, upper_lanes = to, dest
    elif uk[0] == "clip":
        _, fs, ft = uk
        body.append("cl = C::ClipJudgeV(cl, %s, %s); fc%s = cl;" % (vf(fs), vf(ft), nm(i)))
    elif uk[0] in ("itof", "ftoi"):
        _, shift, ft, fs, dest = uk
        if ft > 0 and dest:
            result = "C::%sV<%d>(%s)" % ("Itof" if uk[0] == "itof" else "Ftoi", shift, vf(fs))
            if dest == 15:
                body.append("%s = %s;" % (vf(ft), result))
            else:
                body.append("%s = C::Blend(C::LaneMask(%du), %s, %s);" % (vf(ft), dest, result, vf(ft)))
            upper_reg, upper_lanes = ft, dest
    if lk[0] == "imm":
        body.append("iv = iw%s;" % nm(i))
    if held is not None:
        it, dest, value, _ = held
        landing = dest & ~(upper_lanes if upper_reg == it else 0)
        if landing == 15:
            body.append("%s = %s;" % (vf(it), value))
        elif landing:
            body.append("%s = C::Blend(C::LaneMask(%du), %s, %s);" % (vf(it), landing, value, vf(it)))
    if div:
        body.append("qn = dv;")
    if efu:
        body.append("pn = ev;")
    for m, j in loop["before_move"].items():
        if j == i:
            body.append("rdy%s = c + %d;" % (nm(m), o[i] + 4))
    if ctx.get("stamp"):
        # (arms) every field this pair writes, as the pass's writes list has them: its ready cycle as it stands
        for r, lane in loop["writes"][i]:
            body.append("rf%d_%d = c + %d;" % (r, lane, o[i] + 4))
    return body


def steady_predicate(conditions: list) -> str:
    """The counters' conditions (steady_loop's) as the pass will find them: true while the loop goes round."""
    parts = []
    cond = {0x28: "%s == %s", 0x29: "%s != %s", 0x2C: "%s < 0", 0x2D: "%s > 0", 0x2E: "%s <= 0", 0x2F: "%s >= 0"}

    def term(reg, delta, step):
        text = " + ".join(["C::Vi(v, %d)" % reg] + (["0x%Xu" % (delta & 0xFFFFFFFF)] if delta else []))
        for r, sign in step:
            text += (" + " if sign > 0 else " - ") + "C::Vi(v, %d)" % r
        return "std::int16_t(u32(%s))" % text if delta or step else "std::int16_t(C::Vi(v, %d))" % reg

    for op, values, taken in conditions:
        terms = [term(reg, delta, step) for reg, delta, step in values]
        text = cond[op] % tuple(terms + ["0"] * (2 - len(terms)))[:cond[op].count("%s")]
        parts.append(("(%s)" if taken else "!(%s)") % text)
    return " && ".join(parts) if parts else "true"


def emit_steady_arms(fn: str, loop: dict, mask: int, no_status: bool = False, drops: frozenset = frozenset()) -> list:
    """A steady loop of several arms (steady_arms) as one function: the passes after the first, each going the
    way its data goes - the pairs the arms share once, and where they part (a data branch both ways, a MOVE that
    changes its fields or not) an if / else into each arm's own, with its own offsets; a way none of them goes is a
    guard, rolled back as emit_steady's. The ready cycles in locals as each pass stamps them (rfR_L), the flags of
    the last pass by its arm. PS2HOST_VU_STEADY_ARMS=0: the one-path function (fn + "One") or none."""
    arms, single = loop["arms"], loop.get("single")
    out = []
    one = fn + "One"
    if single is not None:
        out += emit_steady(one, single, mask, no_status, drops) + [""]
    fallback = out + ["static void %s(Vu& v, u64& cyc, u64& count, u64 limit) {" % fn,
                      ("    %s(v, cyc, count, limit);" % one) if single is not None else
                      "    (void)v, (void)cyc, (void)count, (void)limit;", "}"]
    if loop.get("yields"):
        # (a rotation of another arms loop, steady_loops: that one's function holds the passes)
        return out + ["static void %s(Vu& v, u64& cyc, u64& count, u64 limit) {" % fn,
                      ("    if (!C::SteadyArmsOn()) %s(v, cyc, count, limit);" % one) if single is not None else
                      "    (void)v, (void)cyc, (void)count, (void)limit;", "}"]
    vf = lambda r: "vf%02d" % r if r else "vf00"
    info = []
    for a in arms:
        flagged = [j for j in a["flagged"] if a["path"][j][0] not in drops]
        o = a["o"]
        sources, clip_sources = {}, {}
        for i, lk in enumerate(a["lowers"]):
            if lk[0] == "macread":
                inside = [j for j in flagged if j < i and o[j] + 4 <= o[i]]
                if not inside:
                    return fallback
                sources[i] = inside[-1]
            if lk[0] == "clipread":
                inside = [j for j in a["clips"] if j < i and o[j] + 4 <= o[i]]
                if not inside:
                    return fallback
                clip_sources[i] = inside[-1]
        info.append({"flagged": flagged, "sources": sources, "clip_sources": clip_sources, "names": {}})
    if len({bool(x["flagged"]) for x in info}) > 1 or len({bool(a["clips"]) for a in arms}) > 1:
        return fallback
    has_flags, has_clips = bool(info[0]["flagged"]), bool(arms[0]["clips"])
    has_p = any(lk[0] == "mfp" for a in arms for lk in a["lowers"])
    nmax = max(len(a["path"]) for a in arms)

    # The tree: shared pairs once, a decision where the arms part.
    decls, imms, kept, counter, guard_ids = [], [], [], [0], []

    def same(S, i):
        a0 = arms[S[0]]
        return all(i < len(arms[k]["path"]) and arms[k]["path"][i][0] == a0["path"][i][0] and
                   arms[k]["o"][i] == a0["o"][i] for k in S)

    def emit(S, pos, pad):
        node = counter[0]
        counter[0] += 1
        m = pos
        while same(S, m):
            m += 1
        dec, kind = None, None
        if len(S) > 1:
            for d in range(pos, m):
                takens = {arms[k]["path"][d][1] for k in S}
                stamps = {arms[k]["stamped"].get(d) for k in S}
                if len(takens) > 1 or len(stamps) > 1:
                    if dec is not None:
                        return None                     # (two places that part in one stretch: not taken)
                    dec, kind = d, "branch" if len(takens) > 1 else "move"
            if dec is None:
                return None
        rep = S[0]
        a = arms[rep]
        lines = []
        decide = "d%d" % node
        if dec is not None:
            decls.append("    bool %s = false;" % decide)
        for i in range(pos, m):
            pc = a["path"][i][0]
            name = "%d_%d" % (node, i)
            for k in S:
                info[k]["names"][i] = name
            names = info[rep]["names"]
            lines.append("// %d: 0x%04X" % (i, pc))
            for g, gop, gregs, gtaken in a["guards"]:
                if g != i:
                    continue
                if dec == i and kind == "branch":
                    lines.append("%s = %s;" % (decide, guard_text(gop, gregs)))
                else:
                    lines.append("if (%s(%s)) { PS2HOST_VU_STEADY_GUARD(%d); rolled = true; break; }  // 0x%04X"
                                 % ("!" if gtaken else "", guard_text(gop, gregs), len(guard_ids), pc))
                    guard_ids.append(pc)
            ctx = {"name": lambda j, names=names: names[j],
                   "sources": {j: ("fm" + names[s], None) for j, s in info[rep]["sources"].items() if j == i},
                   "clip_sources": {j: ("fc" + names[s], None) for j, s in info[rep]["clip_sources"].items()
                                    if j == i},
                   "flagged": info[rep]["flagged"], "q": [], "pq": [], "dynamic": {}, "no_status": no_status,
                   "decide": {i: decide} if dec == i and kind == "move" else {},
                   "expect": {i: a["stamped"][i]} if i in a["stamped"] and not (dec == i and kind == "move") else {}}
            pair = steady_pair(a, i, ctx)
            if a["lowers"][i][0] == "imm":
                imms.append((name, pc))
            for f, j in ((f, j) for j in info[rep]["flagged"] if j == i for f in ("fm", "fs")):
                decls.append("    u32 %s%s = 0;" % (f, name))
            if i in a["clips"]:
                decls.append("    u32 fc%s = 0;" % name)
            lines.append("{")
            lines += ["    " + line for line in pair]
            lines.append("}")
        if len(S) == 1:
            names = info[rep]["names"]
            # The pass done: what the write-back takes from the last pass, kept by its arm (a pass rolled back
            # leaves these as they were - none of a pass's own locals is saved for it).
            # (only those it uses: the newest that lands by the pass's end, the ones after it, the last MAC)
            end = []
            fl, cls, per = info[rep]["flagged"], a["clips"], a["period"]
            need_m = [j for j in fl if a["o"][j] + 4 > per] + [j for j in fl if a["o"][j] + 4 <= per][-1:] + fl[-1:]
            need_c = [j for j in cls if a["o"][j] + 4 > per] + [j for j in cls if a["o"][j] + 4 <= per][-1:]
            for j in sorted(set(need_m)):
                end.append("cm%d_%d = fm%s; cs%d_%d = fs%s;" % (rep, j, names[j], rep, j, names[j]))
                kept.append("    u32 cm%d_%d = 0, cs%d_%d = 0;" % (rep, j, rep, j))
            for j in sorted(set(need_c)):
                end.append("cc%d_%d = fc%s;" % (rep, j, names[j]))
                kept.append("    u32 cc%d_%d = 0;" % (rep, j))
            if has_flags:
                last = info[rep]["flagged"][-1]
                end.append("lm = fm%s; ls = fs%s;" % (names[last], names[last]))
            if has_clips:
                end.append("lc = fc%s;" % names[a["clips"][-1]])
            end += ["lastv = %d; lastc = c; lp%d = c; c += %d; count += %d; ++done;"
                    % (rep, rep, a["period"], len(a["path"])),
                    "PS2HOST_VU_STEADY_ARM(%d);" % rep]
            return [pad + line for line in lines + end]
        groups = {}
        for k in S:
            value = arms[k]["path"][dec][1] if kind == "branch" else arms[k]["stamped"].get(dec)
            groups.setdefault(bool(value), []).append(k)
        if len(groups) != 2:
            return None
        yes, no = emit(groups[True], m, "    "), emit(groups[False], m, "    ")
        if yes is None or no is None:
            return None
        return [pad + line for line in lines + ["if (%s) {" % decide] + yes + ["} else {"] + no + ["}"]]

    tree = emit(list(range(len(arms))), 0, "        ")
    if tree is None:
        return fallback

    regs, written, vis = set(), set(), set()
    for a in arms:
        for w in a["writes"]:
            written |= {f[0] for f in w}
        for r in a["reads"]:
            regs |= {f[0] for f in r}
        for lk in a["lowers"]:
            if lk[0] == "vi":
                vis |= {int(s[len("C::SetVi(v, "):].split(",")[0]) for s in lk[1] if s.startswith("C::SetVi(v, ")}
            elif lk[0] in ("lq", "sq") and lk[5]:
                vis.add(lk[3])
            elif lk[0] in ("mtir", "macread", "clipread"):
                vis.add(lk[1] if lk[0] == "mtir" else lk[2])
            elif lk[0] in ("move", "mr32", "mfir") and lk[1] > 0:
                written.add(lk[1])
    written.discard(0)
    regs = sorted((regs | written) - {0})
    written = sorted(written)
    vis = sorted(r for r in vis if 0 < r < 16)
    acc_written = any(uk[0] == "fmac" and uk[3] == -1 for a in arms for uk in a["uppers"])

    out += ["static void %s(Vu& v, u64& cyc, u64& count, u64 limit) {" % fn,
            "#if PS2HOST_VU_RELAXED_VARIANT && PS2RT_VU_SSE && !PS2RT_VU_SSE2NEON"]
    if single is not None:
        out.append("    if (!C::SteadyArmsOn()) { %s(v, cyc, count, limit); return; }" % one)
    else:
        out.append("    if (!C::SteadyArmsOn()) return;")
    out += ["    static C::SteadyGauge gauge;",
            "    if (!C::SteadyOn() || !C::SteadyGuardsOn() || count + %d > limit || !(%s)) "
            "{ PS2HOST_VU_STEADY_NO(0); return; }" % (nmax, steady_predicate(arms[0]["conditions"])),
            "    const u64 c0 = cyc;",
            "    if (C::GaugeOff(gauge)) return;"]
    # Fields read before the pass writes them: landed by their first read in whichever arm reads them first.
    first = {}
    for a in arms:
        for i in range(len(a["path"])):
            for f in a["reads"][i]:
                if f[0] and not any(f in a["writes"][j] for j in range(i)):
                    first[f] = min(first.get(f, 1 << 30), a["o"][i])
    for (r, lane), at in sorted(first.items()):
        out.append("    if (C::Ready(v, %d, %d) > c0 + %d) { PS2HOST_VU_STEADY_NO(1); return; }" % (r, lane, at))
    out.append("    if (C::QBusy(v)) { PS2HOST_VU_STEADY_NO(2); return; }")
    out.append("    if (!C::SteadyCanEnter(v)) { PS2HOST_VU_STEADY_NO(4); return; }")
    if has_flags:
        out.append("    u32 sl = C::StatusLatestNow(v), pm = 0, ps = 0, lm = 0, ls = 0;")
    out.append("    u64 passes = 0, done = 0, lastc = c0;")
    out.append("    int lastv = -1;")
    if has_clips:
        out.append("    u32 cl = C::ClipLatest(v), pcl = 0, lc = 0;")
    out += decls
    out.append("    const __m128i vf00 = C::Reg(v, 0);")
    for r in regs:
        out.append("    __m128i %s = C::Reg(v, %d);" % (vf(r), r))
    out.append("    __m128i acc = C::AccReg(v);")
    out.append("    u32 q = C::Vi(v, lifted::kRegQ), qn = C::QNext(v);")
    if has_p:
        out.append("    u32 p = C::PNow(v), pn = C::PNext(v);")
    out.append("    u32 iv = v.regs.vc[lifted::kRegI];")
    for name, pc in imms:
        out.append("    const u32 iw%s = C::IWord(v, 0x%Xu);" % (name, pc & mask))
    # The ready cycles: a field's last write in each arm (its offset), stamped at the write-back from the start of
    # that arm's last pass (lpK, ~0 for none) - the latest of them, as the passes would have left it.
    stamps = {}
    for k, a in enumerate(arms):
        for j, w in enumerate(a["writes"]):
            for f in w:
                if f[0]:
                    stamps.setdefault(f, {})[k] = a["o"][j] + 4
    out += ["    u64 lp%d = ~u64(0);" % k for k in range(len(arms))]
    out += kept
    out.append("    u64 c = c0;")
    saved = [("u32", "C::Vi(v, %d)" % r, "vi%d" % r) for r in vis]
    saved += [("__m128i", vf(r), None) for r in written]
    if acc_written:
        saved.append(("__m128i", "acc", None))
    saved += [("u32", "q", None), ("u32", "qn", None), ("u32", "iv", None)]
    if has_p:
        saved += [("u32", "p", None), ("u32", "pn", None)]
    if has_flags:
        saved += [("u32", "sl", None), ("u32", "pm", None), ("u32", "ps", None)]
    saved.append(("u64", "passes", None))
    if has_clips:
        saved += [("u32", "cl", None), ("u32", "pcl", None)]
    for t, expr, name in saved:
        out.append("    %s sv_%s;" % (t, name or expr))
    out.append("    bool rolled = false;")
    out.append("    do {")
    for t, expr, name in saved:
        out.append("        sv_%s = %s;" % (name or expr, expr))
    prev = (["pm = lm, ps = ls"] if has_flags else []) + (["pcl = lc"] if has_clips else [])
    out.append("        if (passes++) %s;" % ", ".join(prev) if prev else "        ++passes;")
    out += tree
    out.append("    } while (count + %d <= limit && (%s));" % (nmax, steady_predicate(arms[0]["conditions"])))
    out.append("    if (rolled) {")
    for t, expr, name in saved:
        out.append("        C::SetVi(v, %s, sv_%s);" % (name[2:], name) if name else "        %s = sv_%s;" % (expr, expr))
    out.append("    }")
    out.append("    C::GaugeNote(gauge, done);")
    out.append("    if (!done) { PS2HOST_VU_STEADY_NO(5); return; }      // not one pass: nothing changed")
    out.append("    if (rolled) PS2HOST_VU_STEADY_NO(6);")
    out.append("    C::SteadyLand(v);")
    for r in written:
        out.append("    C::Put(v, %d, %s);" % (r, vf(r)))
    if acc_written:
        out.append("    C::PutAcc(v, acc);")
    if imms:
        out.append("    v.regs.vc[lifted::kRegI] = iv;")
    by = {}
    for (r, lane), per in sorted(stamps.items()):
        by.setdefault((r, tuple(sorted(per.items()))), 0)
        by[(r, tuple(sorted(per.items())))] |= 8 >> lane
    for (r, per), lanes in sorted(by.items()):
        terms = " ".join("if (lp%d != ~u64(0) && lp%d + %d > t) t = lp%d + %d;" % (k, k, at, k, at) for k, at in per)
        out.append("    { u64 t = 0; %s if (t) C::SetReady(v, %d, %du, t); }" % (terms, r, lanes))
    out.append("    C::SteadyLeave(v, q, C::QNext(v), false, C::QReady(v), c - 1);")
    # The last pass's flags (P's cut, 2026-12-13): the blocks go on at c, so what lands by then (its pair's issue
    # + 4 <= the period) is landed now - the newest of it, the older ones it replaces (MAC, STATUS's low bits;
    # its STATUS holds the sticky bits of all before) - and only the rest queued: no queue overflow.
    out.append("    switch (lastv) {")
    for k, a in enumerate(arms):
        out.append("    case %d:" % k)
        landed_m = [j for j in info[k]["flagged"] if a["o"][j] + 4 <= a["period"]]
        landed_c = [j for j in a["clips"] if a["o"][j] + 4 <= a["period"]]
        if landed_m:
            out.append("        C::LandMac(v, cm%d_%d, cs%d_%d);" % (k, landed_m[-1], k, landed_m[-1]))
        elif has_flags:
            out.append("        if (passes > 1) C::LandMac(v, pm, ps);")
        if landed_c:
            out.append("        C::LandClip(v, cc%d_%d);" % (k, landed_c[-1]))
        elif has_clips:
            out.append("        if (passes > 1) C::LandClip(v, pcl);")
        for j in sorted(info[k]["flagged"] + a["clips"]):
            if j in landed_m or j in landed_c:
                continue
            if j in a["clips"]:
                out.append("        C::QueueFlags(v, lastc + %d, 0u, 0u, cc%d_%d, false, true);" % (a["o"][j], k, j))
            else:
                out.append("        C::QueueFlags(v, lastc + %d, cm%d_%d, cs%d_%d, 0u, true, false);"
                           % (a["o"][j], k, j, k, j))
        if has_flags:
            last = info[k]["flagged"][-1]
            out.append("        C::SteadyLatest(v, cm%d_%d, sl, %s);" % (k, last, "false" if no_status else "true"))
        out.append("        break;")
    out.append("    }")
    if has_clips:
        out.append("    C::SteadyClip(v, cl);")
    out.append("    PS2HOST_VU_STEADY_RAN(done);")
    out.append("    cyc = c;")
    out.append("#else")
    out.append("    (void)v, (void)cyc, (void)count, (void)limit;")
    out.append("#endif")
    out.append("}")
    if os.environ.get("PS2HOST_VU_VI_LOCALS", "1") != "0":
        k = out.index("static void %s(Vu& v, u64& cyc, u64& count, u64 limit) {" % fn)
        out = out[:k] + steady_vi_locals(out[k:])
    return out


def steady_name(name: str, head: int) -> str:
    return "%sSteady%04X" % (name, head)


def emit_steady(fn: str, loop: dict, mask: int, no_status: bool = False, drops: frozenset = frozenset()) -> list:
    """The loop's passes after the first as one function (C::SteadyOn, vu_core.h): called where a pass goes
    round to the head, it runs every following pass that goes round again (the branches known from the
    counters), with the VF registers, ACC, Q and I in locals and the cycle a pair, and writes back what the
    last of them leaves - the ready cycles, Q in flight - for the blocks, which run the pass that leaves.
    Nothing where its state is not the one it was found for (a field not landed in time, Q not where the
    passes have it)."""
    path, n = loop["path"], len(loop["path"])
    lowers, uppers, writes, dynamic = loop["lowers"], loop["uppers"], loop["writes"], loop["dynamic"]
    regs = set()
    for f in [f for w in writes for f in w] + list(loop["moved"]) + [f for r in loop["reads"] for f in r]:
        regs.add(f[0])
    regs.discard(0)
    acc_written = any(uk[0] == "fmac" and uk[3] == -1 for uk in uppers)
    vf = lambda r: "vf%02d" % r if r else "vf00"
    # The flags: the FMACs that set them here (in the fast variant not those `drops` leaves out, as its blocks
    # do), and where each MAC reader finds them landed - an FMAC of the pass four pairs back or more, else the
    # pass before's (its value carried in mxN; in the first pass, what the queue holds at that cycle: MacAt).
    o, period = loop["o"], loop["period"]
    flagged = [j for j in loop["flagged"] if path[j][0] not in drops]
    sources = {}
    for i, lk in enumerate(lowers):
        if lk[0] != "macread":
            continue
        inside = [j for j in flagged if j < i and o[j] + 4 <= o[i]]
        before = [j for j in flagged if o[j] + 4 - period <= o[i]]
        if inside:
            sources[i] = ("fm%d" % inside[-1], None)
        elif before:
            sources[i] = ("mx%d" % i, before[-1])
        else:
            return ["static void %s(Vu&, u64&, u64&, u64) {}" % fn]
    # CLIP the same way: a judgement of the pass four pairs back or more (fcN), else the pass before's (cxN; in the
    # first pass what the queue holds at that cycle: ClipAt).
    clips, guards = loop.get("clips", []), loop.get("guards", [])
    clip_sources = {}
    for i, lk in enumerate(lowers):
        if lk[0] != "clipread":
            continue
        inside = [j for j in clips if j < i and o[j] + 4 <= o[i]]
        before = [j for j in clips if o[j] + 4 - period <= o[i]]
        if inside:
            clip_sources[i] = ("fc%d" % inside[-1], None)
        elif before:
            clip_sources[i] = ("cx%d" % i, before[-1])
        else:
            return ["static void %s(Vu&, u64&, u64&, u64) {}" % fn]
    # Guarded (data branches checked as the pass runs, rolled back where one goes another way) or judging CLIP: the
    # queued flags landed once a pass is done (SteadyLand), so a pass rolled back leaves nothing changed.
    guarded = bool(guards or clips or clip_sources)
    passes_kept = bool(flagged or clips)
    vi_written = set()
    for lk in lowers:
        if lk[0] == "vi":
            vi_written |= {int(s[len("C::SetVi(v, "):].split(",")[0]) for s in lk[1] if s.startswith("C::SetVi(v, ")}
        elif lk[0] in ("lq", "sq") and lk[5]:
            vi_written.add(lk[3])
        elif lk[0] in ("mtir", "macread", "clipread"):
            vi_written.add(lk[1] if lk[0] == "mtir" else lk[2])
    vi_written = sorted(r for r in vi_written if 0 < r < 16)

    def predicate():
        parts = []
        cond = {0x28: "%s == %s", 0x29: "%s != %s", 0x2C: "%s < 0", 0x2D: "%s > 0", 0x2E: "%s <= 0",
                0x2F: "%s >= 0"}
        def term(reg, delta, step):
            # the VI as the pass will find it: its value now, the immediates and the steps by other VIs before
            # the branch (those VIs the pass never writes: their values now)
            parts = ["C::Vi(v, %d)" % reg] + (["0x%Xu" % (delta & 0xFFFFFFFF)] if delta else [])
            text = " + ".join(parts)
            for r, sign in step:
                text += (" + " if sign > 0 else " - ") + "C::Vi(v, %d)" % r
            return "std::int16_t(u32(%s))" % text if delta or step else "std::int16_t(C::Vi(v, %d))" % reg

        for op, values, taken in loop["conditions"]:
            terms = [term(reg, delta, step) for reg, delta, step in values]
            text = cond[op] % tuple(terms + ["0"] * (2 - len(terms)))[:cond[op].count("%s")]
            parts.append(("(%s)" if taken else "!(%s)") % text)
        return " && ".join(parts) if parts else "true"

    out = ["static void %s(Vu& v, u64& cyc, u64& count, u64 limit) {" % fn,
           "#if PS2HOST_VU_RELAXED_VARIANT && PS2RT_VU_SSE && !PS2RT_VU_SSE2NEON",
           "    if (!C::SteadyOn() || %s%scount + %d > limit || !(%s)) return;"
           % ("C::SteadyArmsOn() || " if loop.get("yields") else "", "!C::SteadyGuardsOn() || " if guarded else "",
              n, predicate()),
           "    const u64 c0 = cyc;"]
    if guards:
        out[2:2] = ["    static C::SteadyGauge gauge;"]
        out.insert(4, "    if (C::GaugeOff(gauge)) return;")
    # Fields read before the pass writes them: landed by their first read.
    first = {}
    for i in range(n):
        for f in loop["reads"][i]:
            if f[0] and f not in first and not any(f in writes[j] or loop["moved"].get(f) == j for j in range(i)):
                first[f] = i
    for (r, lane), i in sorted(first.items()):
        out.append("    if (C::Ready(v, %d, %d) > c0 + %d) return;" % (r, lane, o[i]))
    q = loop["q"]
    wraps = q[-1] if q and q[-1][2] <= q[-1][0] else None     # the last DIV, landing in the next pass
    if wraps is None:
        out.append("    if (C::QBusy(v)) return;")
    else:
        d, latency, land = wraps
        out.append("    if (!C::QBusy(v) || C::QReady(v) > c0 + %d) return;" % o[land])
        for i in loop["lands"]:
            if i < land:
                out.append("    if (C::QReady(v) <= c0 + %d) return;" % o[i])
    # P as Q (P1 2026-12-13): with no EFU op in the pass, nothing in flight (SteadyEnter); with them, P as the
    # last one leaves it - landed, or (the last landing in the next pass) in flight to land at its landing pair.
    pq = loop["p"]
    p_wraps = pq[-1] if pq and pq[-1][2] <= pq[-1][0] else None
    if pq and p_wraps is None:
        out.append("    if (C::PBusy(v)) return;")
    elif pq:
        d, latency, land = p_wraps
        out.append("    if (!C::PBusy(v) || C::PReady(v) > c0 + %d) return;" % o[land])
        for i in loop["lands"]:
            if i < land:
                out.append("    if (C::PReady(v) <= c0 + %d) return;" % o[i])
    for i, (name, j) in sorted(sources.items()):
        if j is not None:
            out.append("    u32 %s = C::MacAt(v, c0 + %d);" % (name, o[i]))
    for i, (name, j) in sorted(clip_sources.items()):
        if j is not None:
            out.append("    u32 %s = C::ClipAt(v, c0 + %d);" % (name, o[i]))
    if guarded:
        out.append("    if (!C::SteadyCanEnter(v%s)) return;" % (", true" if pq else ""))
    else:
        out.append("    if (!C::SteadyEnter(v%s)) return;" % (", true" if pq else ""))
    if flagged:
        out.append("    u32 sl = C::StatusLatestNow(v), pm = 0, ps = 0;")
        out += ["    u32 fm%d = 0, fs%d = 0;" % (j, j) for j in flagged]
    if passes_kept:
        out.append("    u64 passes = 0;")
    if clips:
        out.append("    u32 cl = C::ClipLatest(v), pcl = 0;")
        out += ["    u32 fc%d = 0;" % j for j in clips]
    out.append("    const __m128i vf00 = C::Reg(v, 0);")
    for r in sorted(regs):
        out.append("    __m128i %s = C::Reg(v, %d);" % (vf(r), r))
    out.append("    __m128i acc = C::AccReg(v);")
    out.append("    u32 q = C::Vi(v, lifted::kRegQ), qn = C::QNext(v);")
    if pq or any(lk[0] == "mfp" for lk in lowers):
        out.append("    u32 p = C::PNow(v), pn = C::PNext(v);")
    out.append("    u32 iv = v.regs.vc[lifted::kRegI];")
    for i, (pc, _) in enumerate(path):
        if lowers[i][0] == "imm":
            out.append("    const u32 iw%d = C::IWord(v, 0x%Xu);" % (i, pc & mask))
    moves = sorted({i for f, i in dynamic.items()})
    for i in moves:
        out.append("    u64 rdy%d = 0;" % i)
    out.append("    u64 c = c0;")
    # What a pass changes, kept as it starts (a guard rolls it back): its VI registers, the locals.
    saved = []
    if guards:
        written_regs = sorted(r for r in regs if any(f[0] == r for w in writes for f in w) or
                              any(f[0] == r for f in loop["moved"]))
        saved += [("u32", "C::Vi(v, %d)" % r, "vi%d" % r) for r in vi_written]
        saved += [("__m128i", vf(r), None) for r in written_regs]
        if acc_written:
            saved.append(("__m128i", "acc", None))
        saved += [("u32", "q", None), ("u32", "qn", None), ("u32", "iv", None)]
        if pq or any(lk[0] == "mfp" for lk in lowers):
            saved += [("u32", "p", None), ("u32", "pn", None)]
        if flagged:
            saved += [("u32", "sl", None), ("u32", "pm", None), ("u32", "ps", None)]
            saved += [("u32", "fm%d" % j, None) for j in flagged] + [("u32", "fs%d" % j, None) for j in flagged]
        if passes_kept:
            saved.append(("u64", "passes", None))
        if clips:
            saved += [("u32", "cl", None), ("u32", "pcl", None)] + [("u32", "fc%d" % j, None) for j in clips]
        saved += [("u64", "rdy%d" % i, None) for i in moves]
        for t, expr, name in saved:
            out.append("    %s sv_%s;" % (t, name or expr))
        out.append("    bool rolled = false;")
    out.append("    do {")
    for t, expr, name in saved:
        out.append("        sv_%s = %s;" % (name or expr, expr))
    if passes_kept:
        prev = []
        if flagged:
            prev.append("pm = fm%d, ps = fs%d" % (flagged[-1], flagged[-1]))
        if clips:
            prev.append("pcl = fc%d" % clips[-1])
        out.append("        if (passes++) %s;" % ", ".join(prev))
    body = []
    ctx = {"name": str, "sources": sources, "clip_sources": clip_sources, "flagged": flagged, "q": q, "pq": pq,
           "dynamic": dynamic, "no_status": no_status}
    for i, (pc, _) in enumerate(path):
        body.append("// %d: 0x%04X" % (i, pc))
        for g, gop, gregs, gtaken in guards:
            if g == i:
                body.append("if (%s(%s)) { rolled = true; break; }" % ("!" if gtaken else "", guard_text(gop, gregs)))
        body += steady_pair(loop, i, ctx)
    # Scope each pair: its temporaries are per pair.
    grouped, current = [], None
    for line in body:
        if line.startswith("// "):
            if current is not None:
                grouped.append("        }")
            grouped.append("        " + line)
            grouped.append("        {")
            current = True
        else:
            grouped.append("            " + line)
    if current is not None:
        grouped.append("        }")
    out += grouped
    for i, (name, j) in sorted(sources.items()):
        if j is not None:
            out.append("        %s = fm%d;" % (name, j))
    for i, (name, j) in sorted(clip_sources.items()):
        if j is not None:
            out.append("        %s = fc%d;" % (name, j))
    out.append("        c += %d;" % period)
    out.append("        count += %d;" % n)
    out.append("    } while (count + %d <= limit && (%s));" % (n, predicate()))
    if guards:
        # A pass that went another way: as it started (its VI registers, the locals) - the blocks run it.
        out.append("    if (rolled) {")
        for t, expr, name in saved:
            if name:
                out.append("        C::SetVi(v, %s, sv_%s);" % (name[2:], name))
            else:
                out.append("        %s = sv_%s;" % (expr, expr))
        out.append("    }")
        out.append("    C::GaugeNote(gauge, (c - c0) / %d);" % period)
        out.append("    if (c == c0) { PS2HOST_VU_STEADY_NO(5); return; }      // not one pass: nothing changed")
        out.append("    if (rolled) PS2HOST_VU_STEADY_NO(6);")
    if guarded:
        out.append("    C::SteadyLand(v);")
    for r in sorted(regs):
        if any(f[0] == r for w in writes for f in w) or any(f[0] == r for f in loop["moved"]):
            out.append("    C::Put(v, %d, %s);" % (r, vf(r)))
    if acc_written:
        out.append("    C::PutAcc(v, acc);")
    if any(lk[0] == "imm" for lk in lowers):
        out.append("    v.regs.vc[lifted::kRegI] = iv;")
    out.append("    const u64 last = c - %d;" % period)
    stamps = {}
    for j in range(n):
        for f in writes[j]:
            if f not in dynamic:
                stamps[f] = j
    by = {}
    for (r, lane), j in stamps.items():
        by.setdefault((r, j), 0)
        by[(r, j)] |= 8 >> lane
    for (r, j), lanes in sorted(by.items()):
        out.append("    C::SetReady(v, %d, %du, last + %d);" % (r, lanes, o[j] + 4))
    for i in moves:
        lanes = 0
        r = None
        for (reg, lane), k in dynamic.items():
            if k == i:
                lanes |= 8 >> lane
                r = reg
        out.append("    if (rdy%d) C::SetReady(v, %d, %du, rdy%d);" % (i, r, lanes, i))
    if not q:
        out.append("    C::SteadyLeave(v, q, C::QNext(v), false, C::QReady(v), c - 1);")
    else:
        d, latency, land = q[-1]
        out.append("    C::SteadyLeave(v, q, qn, %s, last + %d, c - 1);" % ("true" if wraps else "false", o[d] + latency))
    if pq:
        d, latency, land = pq[-1]
        out.append("    C::SteadyLeaveP(v, p, pn, %s, last + %d);" % ("true" if p_wraps else "false", o[d] + latency))
    # The flags as the blocks would leave them: the last pass's that land by c (the blocks go on there: its pair's
    # issue + 4 <= the period) landed now - the newest, which holds what the older ones would leave (MAC, STATUS's
    # low bits; its STATUS the sticky bits before it) - else the pass before the last's; the rest of the last
    # pass's queued at their pairs' issues, nothing in the queue before them (SteadyEnter / SteadyLand), the
    # latest ones the last FMAC's (P's cut, P1 2026-12-13: 15 queued a run overflowed the queue of 8).
    landed_m = [j for j in flagged if o[j] + 4 <= period]
    landed_c = [j for j in clips if o[j] + 4 <= period]
    if landed_m:
        out.append("    C::LandMac(v, fm%d, fs%d);" % (landed_m[-1], landed_m[-1]))
    elif flagged:
        out.append("    if (passes > 1) C::LandMac(v, pm, ps);")
    if landed_c:
        out.append("    C::LandClip(v, fc%d);" % landed_c[-1])
    elif clips:
        out.append("    if (passes > 1) C::LandClip(v, pcl);")
    # (In issue order, MAC's and CLIP's: one queue.)
    for j in sorted(flagged + clips):
        if j in landed_m or j in landed_c:
            continue
        if j in clips:
            out.append("    C::QueueFlags(v, last + %d, 0u, 0u, fc%d, false, true);" % (o[j], j))
        else:
            out.append("    C::QueueFlags(v, last + %d, fm%d, fs%d, 0u, true, false);" % (o[j], j, j))
    if flagged:
        out.append("    C::SteadyLatest(v, fm%d, sl, %s);" % (flagged[-1], "false" if no_status else "true"))
    if clips:
        out.append("    C::SteadyClip(v, cl);")
    out.append("    PS2HOST_VU_STEADY_RAN((c - c0) / %d);" % period)
    out.append("    cyc = c;")
    out.append("#else")
    out.append("    (void)v, (void)cyc, (void)count, (void)limit;")
    out.append("#endif")
    out.append("}")
    # The checks before the passes, each counted where it leaves the loop to the blocks (PS2_VU_ENTRY_STATS, a
    # measurement build; nothing otherwise): its counters or the limit, a field, Q, P, the flags.
    for k, line in enumerate(out):
        if line == "    u64 c = c0;":
            break
        if line.endswith(" return;"):
            check = (2 if "C::Q" in line else 3 if "C::P" in line else
                     4 if "SteadyEnter" in line or "SteadyCanEnter" in line else 1 if "C::Ready(" in line else 0)
            out[k] = line[:-len(" return;")] + " { PS2HOST_VU_STEADY_NO(%d); return; }" % check
    if os.environ.get("PS2HOST_VU_VI_LOCALS", "1") != "0":
        out = steady_vi_locals(out)
    return out


def add_steady_calls(out: list, block: list, loops: dict, name: str, variant: str) -> list:
    """Where the block goes round to a steady loop's head by the branch that closes its pass: the passes after
    as one (emit_steady) before it leaves into the head's block. Returns the heads it calls."""
    called = []
    for head, loop in loops.items():
        closing = loop["path"][-1][0]                   # the closing branch's delay slot
        if closing not in block or block.index(closing) == 0:
            continue
        key = "s.pc = 0x%Xu; delayed = kNone; " % head
        fn = steady_name(name, head) + variant
        for k, line in enumerate(out):
            if key in line and fn not in line and "s.count = count;" in line:
                # After the held flags are landed or queued (the passes read the queue as it stands), before LEAVE.
                at = line.index("s.count = count;", line.index(key))
                out[k] = line[:at] + "%s(v, cyc, count, limit); " % fn + line[at:]
                if head not in called:
                    called.append(head)
    return called


# The most pairs a superblock (superblock()) grows to.
SUPERBLOCK_PAIRS = 48


def superblock(block: list, blocks_at: dict, pairs: dict, mask: int) -> list:
    """The block, and after it the blocks it always goes on into - by an unconditional static branch (B, BAL: after
    its delay slot, the target's block) or by running into the next block's first pair - as one, each block once,
    up to SUPERBLOCK_PAIRS: the pairs it runs as a list. Where a block left for the next (PS2HOST_VU_NEXT) it wrote
    its state back and the next read it again, its held flags landed or queued (QueueFlags) - God of War II's
    hottest VU1 loops run 15-pair blocks into one another, a third of a pair's time spent between them (P,
    2026-12-01). The blocks taken in stay blocks of their own too (other ways in). Off until its gain is measured:
    PS2HOST_VU_SUPERBLOCKS=1 at generation turns it on (else the block alone, as before)."""
    seq = list(block)
    if not os.environ.get("PS2HOST_VU_SUPERBLOCKS") or not blocks_at:
        return seq
    seen = {block[0]}
    while True:
        last = seq[-1]
        lower, upper = pairs[last]
        if upper & 0x40000000 or is_branch(lower, upper)[0]:
            break                       # an E bit (the program ends after the next pair), or a branch to follow
        prev = (last - 8) & mask
        before = pairs.get(prev) if len(seq) > 1 and seq[-2] == prev else None
        if before and before[1] & 0x40000000:
            break
        if before and is_branch(*before)[0]:
            _, static, conditional = is_branch(*before)
            if static != "static" or conditional:
                break
            nxt = (prev + 8 + imm11(before[0]) * 8) & mask
        else:
            nxt = (last + 8) & mask     # running on into the next block
        succ = blocks_at.get(nxt)
        # Only a block with no other way in (no other branch to it, not where a run starts): taken in once, the
        # code stays about the size it was - taking in every successor made it three times as large.
        # PS2HOST_VU_SUPERBLOCK_WAYS=n: blocks with up to n ways in (a loop head has two) - to measure the gain.
        ways = int(os.environ.get("PS2HOST_VU_SUPERBLOCK_WAYS", "1"))
        if succ is None or nxt in seen or len(seq) + len(succ) > SUPERBLOCK_PAIRS or blocks_at.get(("ways", nxt), 0) > ways:
            break
        seq += succ
        seen.add(nxt)
    return seq


def emit_block(name: str, block: list, pairs: dict, mask: int, drops: set = frozenset(),
               chain: dict = None, quiet: set = frozenset(), no_status: bool = False,
               blocks_at: dict = None, loops: dict = None, program: str = None, variant: str = "") -> list:
    # The run's state and the cycle as locals, written back where the block
    # leaves (LEAVE): nothing the block does can reach them through memory.
    # A block starts only with as many pairs left to the limit as it has
    # (else the interpreter takes them: Vu::RunCompiled, no progress), so no
    # pair of it checks the limit. A branch or an E bit pending as it starts
    # (a delay slot or the pair after an E bit that begins a block) ends it
    # after its first pair - so from its second pair on it runs whole, which
    # dead_flags relies on; the first pair's flags are never left out.
    # `chain`: the program's blocks of the same kind by where they start, for
    # going straight on into the next (leave_to).
    block = superblock(block, blocks_at, pairs, mask)
    out = ["PS2HOST_VU_BLOCK void %s(Vu& v, VuRunState& s, std::uint64_t limit) {" % name,
           "    if (s.count + %d > limit) return;" % len(block),
           "    u64 count = s.count, cyc = C::Cycle(v);",
           # (PS2_VU_ENTRY_STATS: whether it starts with the pipeline quiet - nothing in a default build)
           "    C::NoteEntry(v, cyc, reinterpret_cast<const void*>(&%s), %du, 0x%Xu);" % (name, len(block), block[0]),
           "    bool stopping = s.stopping;",
           "    u32 delayed = s.delayed;"]
    written, clean = {}, {}
    dead = dead_flags(block, pairs) - {0}
    stores = ready_stores(block, pairs)
    fl = Flags()
    head = len(out)
    for i, pc in enumerate(block):
        out += emit_pair(pc, pairs[pc][0], pairs[pc][1], mask, i == len(block) - 1, i, written, clean,
                         i in dead, pairs[block[i - 1]] if i else None, pc in drops, chain, fl, quiet,
                         no_status, block[i + 1] if i + 1 < len(block) else None, i in stores)
    out[head:head] = ["    " + line for line in fl.declared]
    out.append("}")
    drop_unread_macs(out, fl)
    if loops:
        add_steady_calls(out, block, loops, program, variant)
    # The blocks it goes on into, declared before it (they may be in another file).
    called = sorted(set(line.split("PS2HOST_VU_NEXT(")[1].split(")")[0]
                        for line in out if "PS2HOST_VU_NEXT(" in line))
    return ["PS2HOST_VU_BLOCK void %s(Vu& v, VuRunState& s, std::uint64_t limit);" % c for c in called] + out


def runs_of(pairs: dict) -> list:
    """The code as runs of words: [(byte address, [words...]), ...] - what Vu::RunCompiled checks memory still
    holds. An I-bit pair's lower (I's value, read from memory as the pair runs: emit_pair) is left out: a game
    patching its constants keeps its compiled program."""
    runs = []
    for pc in sorted(pairs):
        lower, upper = pairs[pc]
        for address, word in ([] if upper & 0x80000000 else [(pc, lower)]) + [(pc + 4, upper)]:
            if runs and runs[-1][0] + 4 * len(runs[-1][1]) == address:
                runs[-1][1].append(word)
            else:
                runs.append((address, [word]))
    return runs


def code_array(runs: list) -> str:
    values = [len(runs)]
    for base, words in runs:
        values += [base, len(words)] + words
    lines = []
    for i in range(0, len(values), 8):
        lines.append("    " + ", ".join("0x%08Xu" % x for x in values[i:i + 8]) + ",")
    return "\n".join(lines)


HEADER = """/* Generated by engine/tools/vurecomp.py: %s. Do not edit. */

#include <cmath>
#include <cstdint>
#include <cstring>

#include "ps2host/vu_core.h"

// (PS2HOST_VU_GENERATED, PS2HOST_VU_CORE: vu_generated / the exact VuCore, or VU FLOAT's second compile -
// vu_core.h.)
namespace PS2HOST_VU_GENERATED {

using ps2host::Vu;
using ps2host::VuCompiled;
using ps2host::VuRunState;
using C = PS2HOST_VU_CORE;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
constexpr u32 kNone = ~0u;
"""

FOOTER = """
}  // namespace PS2HOST_VU_GENERATED
"""

# Block functions a file: a few thousand lines each, compiled in parallel.
LINES_PER_FILE = 6000


def generate_files(programs: list, what: str, single: str = None) -> dict:
    """programs: [(unit, [entries], pairs)] -> {file name: C++}. `single`
    names one file for everything (the tests' corpus); otherwise the blocks go
    in vu_blocks_N.cpp and the tables in vu_programs.cpp."""
    files = {}
    chunks = [[]]
    chunk_steady = [set()]
    tables = []
    registrations = []
    declarations = []
    for number, (unit, entries, pairs) in enumerate(programs):
        mask = 0x3FFF if unit == 1 else 0xFFF
        name = "Vu%dProgram%d" % (unit, number)
        blocks = blocks_of(pairs, entries, mask)
        names = []
        drops = fast_drops(unit, pairs, mask)
        # A fast variant wherever STATUS is never read: its MAC left out where
        # no one sees it (drops), its STATUS everywhere (no_status).
        fast = drops is not None
        quiet = quiet_blocks(blocks, pairs)
        # PS2HOST_VU_NO_STEADY=1 at generation: no steady loops (emit_steady).
        loops = {} if os.environ.get("PS2HOST_VU_NO_STEADY") else steady_loops(pairs, mask, unit)
        blocks_at = {b[0]: b for b in blocks}
        # The ways into each block (superblock): runs starting there, static branches to it, the block before
        # running on into it.
        for e in entries:
            blocks_at[("ways", e)] = blocks_at.get(("ways", e), 0) + 1
        for at, (lower, upper) in pairs.items():
            b, static, _ = is_branch(lower, upper)
            if b and static == "static":
                t = (at + 8 + imm11(lower) * 8) & mask
                blocks_at[("ways", t)] = blocks_at.get(("ways", t), 0) + 1
        for b in blocks:
            last = b[-1]
            lower, upper = pairs[last]
            before = pairs.get((last - 8) & mask) if len(b) > 1 else None
            ends = upper & 0x40000000 or (before and ((is_branch(*before)[0] and not is_branch(*before)[2]) or
                                                      before[1] & 0x40000000))
            if not ends:
                n = (last + 8) & mask
                blocks_at[("ways", n)] = blocks_at.get(("ways", n), 0) + 1
        for block in blocks:
            block_name = "%sBlock%04X" % (name, block[0])
            names.append((block[0], block_name))
            for variant, dropped in [("", frozenset())] + ([("Fast", drops)] if fast else []):
                chain = {b[0]: "%sBlock%04X%s" % (name, b[0], variant) for b in blocks}
                code = emit_block(block_name + variant, block, pairs, mask, dropped, chain, quiet,
                                  no_status=variant == "Fast", blocks_at=blocks_at, loops=loops, program=name,
                                  variant=variant)
                if single is None and len(chunks[-1]) + len(code) > LINES_PER_FILE and chunks[-1]:
                    chunks.append([])
                    chunk_steady.append(set())
                # The steady loops it calls, defined before it once in its file.
                for head, loop in loops.items():
                    fn = steady_name(name, head) + variant
                    if fn not in chunk_steady[-1] and any(fn + "(" in line for line in code):
                        emit = emit_steady_arms if "arms" in loop else emit_steady
                        chunks[-1] += emit(fn, loop, mask, variant == "Fast", dropped) + [""]
                        chunk_steady[-1].add(fn)
                chunks[-1] += code + [""]
                declarations.append("PS2HOST_VU_BLOCK void %s%s(Vu& v, VuRunState& s, std::uint64_t limit);" % (block_name, variant))
        tables.append("const u32 k%sCode[] = {" % name)
        tables.append(code_array(runs_of(pairs)))
        tables.append("};")
        tables.append("const u32 k%sStarts[] = {%s};" % (name, ", ".join("0x%Xu" % pc for pc, _ in names)))
        tables.append("const ps2host::VuBlock k%sBlocks[] = {%s};" % (name, ", ".join(n for _, n in names)))
        if fast:
            tables.append("const ps2host::VuBlock k%sFastBlocks[] = {%s};" %
                          (name, ", ".join(n + "Fast" for _, n in names)))
        tables.append("")
        # Entered at more than one pair: an image from the game's files (vu_static.py) - every_pair, so that
        # --vu-record records a run that goes into it as a program of its own (longer blocks).
        every_pair = "true" if len(entries) > 1 else "false"
        for entry in entries:
            registrations.append("    {%d, 0x%Xu, k%sCode, k%sStarts, k%sBlocks, %du, %s, %s}," %
                                 (unit, entry, name, name, name, len(names),
                                  "k%sFastBlocks" % name if fast else "nullptr", every_pair))
    main = [HEADER % what]
    if single is not None:
        main += declarations + [""] + chunks[0]
    else:
        main += declarations + [""]
    main += tables
    main.append("const VuCompiled kPrograms[] = {")
    main += registrations or ["    {0, 0, nullptr, nullptr, nullptr, 0},"]
    main.append("};")
    main.append("")
    main.append("struct Registration {")
    main.append("    Registration() {")
    main.append("        for (const VuCompiled& program : kPrograms)")
    main.append("#if PS2HOST_VU_RELAXED_VARIANT")
    main.append("            if (program.block_count && program.unit == 1) ps2host::RegisterVuProgramRelaxed(&program);")
    main.append("#else")
    main.append("            if (program.block_count) ps2host::RegisterVuProgram(&program);")
    main.append("#endif")
    main.append("    }")
    main.append("} registration;")
    main.append(FOOTER)
    main.append("#if !PS2HOST_VU_RELAXED_VARIANT")
    main.append("/* The programs, for the tests (the port has them registered). */")
    main.append("const ps2host::VuCompiled* VuGeneratedPrograms(std::size_t* count) {")
    main.append("    *count = sizeof vu_generated::kPrograms / sizeof vu_generated::kPrograms[0];")
    main.append("    return vu_generated::kPrograms;")
    main.append("}")
    main.append("#endif")
    files[single or "vu_programs.cpp"] = "\n".join(main) + "\n"
    if single is None:
        for i, chunk in enumerate(chunks):
            if chunk:
                files["vu_blocks_%d.cpp" % i] = "\n".join([HEADER % what] + chunk + [FOOTER])
    return files


# ---------------------------------------------------------------- the manifest

def read_manifest(path: str) -> list:
    """Each line: `vu<unit> <entry> <base>:<word>,<word>...;<base>:...` (hex).
    Programs with the same code become one function, entered at each entry."""
    by_code = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) != 3 or not parts[0].startswith("vu"):
                continue
            unit, entry = int(parts[0][2:]), int(parts[1], 16)
            pairs = {}
            for run in parts[2].split(";"):
                base, words = run.split(":")
                words = [int(w, 16) for w in words.split(",")]
                for i in range(0, len(words), 2):
                    pairs[int(base, 16) + 4 * i] = (words[i], words[i + 1])
            key = (unit, tuple(sorted(pairs.items())))
            by_code.setdefault(key, (unit, set(), pairs))[1].add(entry)
    return [(unit, sorted(entries), pairs) for unit, entries, pairs in by_code.values()]


# ---------------------------------------------------------------- the test corpus

def random_upper(rng: random.Random) -> int:
    dest = rng.choice([0xF, 0xF, 0xE, 0x8, 0x4, 0x2, 0x1, 0x3, 0xC, rng.randrange(16)])
    ft, fs, fd = rng.randrange(32), rng.randrange(32), rng.randrange(32)
    if rng.random() < 0.6:
        funct = rng.randrange(0x30)
    else:
        # The special forms (index in fd and funct's low bits); 0x2B is no
        # instruction (macro mode's COP2 stops at it), and no game has it.
        index = rng.choice([i for i in range(0x30) if i != 0x2B])
        funct = 0x3C | (index & 3)
        fd = index >> 2
    word = funct | (fd << 6) | (fs << 11) | (ft << 16) | (dest << 21)
    if rng.random() < 0.05:
        word |= 0x80000000                       # I: the lower is a float
    return word


LOWER_OPS = [0x00, 0x01, 0x04, 0x05, 0x08, 0x09, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
             0x18, 0x1A, 0x1B, 0x1C, 0x20, 0x21, 0x24, 0x25, 0x28, 0x29, 0x2C, 0x2D, 0x2E, 0x2F]
SPECIAL_INDEXES = [0x30, 0x31, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D, 0x3E, 0x3F,
                   0x40, 0x41, 0x42, 0x43, 0x64, 0x68, 0x69, 0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76,
                   0x78, 0x79, 0x7A, 0x7B, 0x7C, 0x7D, 0x7E]


def random_lower(rng: random.Random, pc: int, size: int, last: int, flag_reads: bool = True) -> int:
    dest = rng.choice([0xF, 0xF, 0x8, 0x4, 0x2, 0x1, 0xE, rng.randrange(16)])
    it, is_ = rng.randrange(1, 16) if rng.random() < 0.9 else rng.randrange(32), rng.randrange(16)
    roll = rng.random()
    if roll < 0.35:
        index = rng.choice(SPECIAL_INDEXES)
        fd = index >> 2
        return (0x40 << 25) | (dest << 21) | (it << 16) | (is_ << 11) | (fd << 6) | 0x3C | (index & 3)
    if roll < 0.45:                                              # IADD ISUB IADDI IAND IOR (and 0x33)
        return (0x40 << 25) | (it << 16) | (is_ << 11) | (rng.randrange(32) << 6) | rng.randrange(0x30, 0x36)
    if flag_reads is True:
        ops = LOWER_OPS
    elif flag_reads == "mac":
        ops = [o for o in LOWER_OPS if not 0x14 <= o <= 0x17]
    else:
        ops = [o for o in LOWER_OPS if not 0x14 <= o <= 0x1B]
    op = rng.choice(ops)
    imm = rng.randrange(0x800)
    if op in (0x20, 0x21, 0x28, 0x29, 0x2C, 0x2D, 0x2E, 0x2F):
        # Mostly forward, sometimes back: loops end at the run's limit if not before.
        to = rng.randrange(0, last + 1) if rng.random() < 0.2 else rng.randrange(pc // 8, last + 1)
        imm = (to - pc // 8 - 1) & 0x7FF
    return (op << 25) | (dest << 21) | (it << 16) | (is_ << 11) | imm


def random_program(rng: random.Random, unit: int, flag_reads: bool = True) -> dict:
    size = 0x4000 if unit == 1 else 0x1000
    count = rng.randrange(8, 48)
    base = rng.randrange(0, size // 8 - count - 2) * 8
    last = base // 8 + count + 1
    pairs = {}
    for i in range(count):
        pc = base + 8 * i
        upper = random_upper(rng)
        lower = struct.unpack("<I", struct.pack("<f", rng.uniform(-4, 4)))[0] if upper & 0x80000000 \
            else random_lower(rng, pc, size, last, flag_reads)
        pairs[pc] = (lower, upper)
    end = base + 8 * count
    pairs[end] = (0x8000033C, 0x400002FF)                           # NOP with E
    pairs[end + 8] = (0x8000033C, 0x000002FF)                       # the pair after it
    return pairs


def corpus(count: int, seed: int, name: str) -> dict:
    rng = random.Random(seed)
    programs = []
    for _ in range(count):
        unit = 1 if rng.random() < 0.8 else 0
        pairs = random_program(rng, unit)
        programs.append((unit, [min(pairs)], pairs))
    # And VU1 programs for --vu-fast's blocks (VuFastIsTheExactButFlags):
    # none reading STATUS, half reading MAC (FMEQ, FMAND, FMOR) and half
    # neither; a generator of their own, so the ones above stay as they were.
    rng = random.Random(seed + 1000)
    for k in range(count // 3):
        pairs = random_program(rng, 1, flag_reads="mac" if k % 2 else False)
        programs.append((1, [min(pairs)], pairs))
    # And programs entered at every pair, as the images from the game's files are (vu_static.py): each pair a
    # block of its own, each a registered entry the test starts at.
    rng = random.Random(seed + 2000)
    for _ in range(count // 30):
        unit = 1 if rng.random() < 0.8 else 0
        pairs = random_program(rng, unit)
        programs.append((unit, sorted(pairs), pairs))
    return generate_files(programs, "%d random programs (seed %d) for VuCompiledIsTheInterpreter"
                          % (count, seed), single=name)


def write_if_changed(path: str, text: str) -> None:
    old = open(path, encoding="utf-8").read() if os.path.exists(path) else None
    if text != old:
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", help="the programs a run recorded (--vu-record)")
    parser.add_argument("--corpus", action="store_true", help="random programs for the host tests")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", help="the corpus: one file")
    parser.add_argument("--out-dir", help="the programs: vu_programs.cpp and vu_blocks_N.cpp here")
    parser.add_argument("--static", action="append", default=[],
                        help="a game file to take microcode from (vu_static.py); may repeat")
    args = parser.parse_args(argv)
    if args.corpus:
        if not args.out:
            parser.error("--corpus needs --out")
        for name, text in corpus(args.count, args.seed, os.path.basename(args.out)).items():
            write_if_changed(os.path.join(os.path.dirname(args.out), name), text)
        return 0
    if not args.out_dir:
        parser.error("--manifest needs --out-dir")
    programs = read_manifest(args.manifest) if args.manifest and os.path.exists(args.manifest) else []
    recorded = len(programs)
    # The microcode in the game's files (vu_static.py), as a fallback behind the recorded programs (registered
    # after them, so their blocks - and fast variants - are found first at their entries): enterable at every pair,
    # each pair a block of its own, run where no recorded program starts or holds - so a start no run recorded
    # runs compiled, not in the interpreter, while the memory holds what the disc has.
    images = vu_static.images_of(args.static) if args.static else []
    programs += [(unit, sorted(image), image) for unit, image in images]
    files = generate_files(programs, "%d programs from %s, %d images from %s" %
                           (recorded, args.manifest or "nothing", len(images),
                            ", ".join(os.path.basename(p) for p in args.static) or "nothing"))
    for name, text in files.items():
        write_if_changed(os.path.join(args.out_dir, name), text)
    # Blocks files a smaller set of programs no longer needs.
    for name in os.listdir(args.out_dir):
        if name.startswith("vu_blocks_") and name.endswith(".cpp") and name not in files:
            os.remove(os.path.join(args.out_dir, name))
    print("vurecomp: %d programs, %d pairs, %d files" % (len(programs), sum(len(p[2]) for p in programs),
                                                         len(files)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
