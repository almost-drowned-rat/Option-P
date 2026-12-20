"""Code the program copies into the kernel's memory at start-up, found from the executable alone.

The SDK's start-up copies kernel routines from the executable to kernel RAM and runs them there: God of War II
copies 0x740 bytes from 0x002DCC10 to 0x80076000 and 0x330 from 0x002DD3E0 to 0x80075000 (the DelayThread / alarm
patch, kCopy = syscall 0x5A behind a three-word stub), God of War the same from 0x002A7110 / 0x002A78E0. The analysis
sees those bytes only at their load address, so before this a port met them as "code no function covers" in its
first boot and translated them in a discovery round (lessons_learned "Code the SDK start-up copies to 0x80076000").

A copy here is a call - to a kCopy stub, an inline syscall 0x5A, or any routine (a memcpy) - whose destination
($a0), source ($a1) and size ($a2) are constants at the call, the destination below the program (the kernel's
memory: physical address under the lowest loaded section), the source inside a loaded section and decoding as
instructions. Each that returns (a `jr $ra` in it) is a (run address, source address) pair, as discovered.txt holds
them; tools/port.py generate translates them with the code runs found, so the first build has them. Both God of War
games: 0x80074000, 0x80075000, 0x80076000 (the runs had found the last two; no run reached 0x80074000, translated
all the same); 0x00082000 does not return (kernel glue) and is listed only.
`tools/elfscan.py copies` shows them. Here and not in the function list: the code runs at an address outside the
image, which functions.json does not hold; not a preflight check: a copy is an input, not an error.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from .elf import ElfFile
from .r5900 import DISASM

KCOPY = 0x5A
JR_RA = 0x03E00008
A0, A1, A2, V1 = 4, 5, 6, 3
WINDOW = 16                 # instructions looked back from a call for its arguments
MAX_SIZE = 0x10000          # a start-up copy of code is small (GoW: 0x28-0x740 bytes)
CODE_WORDS = 4              # the copied bytes' first words must decode as instructions

# Opcodes that write no general register (stores, branches, jumps without link, cache, sq).
_NO_WRITE = {0x01, 0x02, 0x04, 0x05, 0x06, 0x07, 0x14, 0x15, 0x16, 0x17, 0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E,
             0x2F, 0x1F, 0x39, 0x3D, 0x3F}


@dataclass(frozen=True)
class Copy:
    run: int                # where the code runs (the destination, as the program names it)
    source: int             # where it lies in the executable
    size: int
    call: int               # the call (or syscall) that copies it
    via: str                # "kCopy stub 0x...", "syscall 0x5A" or "call 0x..."
    returns: bool = True    # a `jr $ra` within the copied bytes: a routine the program calls. Without one it is
    #                         kernel-side glue the host replaces (GoW's 0x28 bytes at 0x00082000: sp set, jalr $v1,
    #                         syscall -8) - listed, not translated.


def _is_control(word: int) -> bool:
    op = word >> 26
    if op == 0:
        return (word & 0x3F) in (0x08, 0x09, 0x0C, 0x0D)          # jr, jalr, syscall, break
    return op in (0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x14, 0x15, 0x16, 0x17) or \
        (op in (0x10, 0x11, 0x12) and ((word >> 21) & 31) == 8)    # COPz branches


def _step(regs: dict, word: int) -> None:
    """The constants in regs after one instruction (a register written any other way is forgotten)."""
    op, rs, rt, rd = word >> 26, (word >> 21) & 31, (word >> 16) & 31, (word >> 11) & 31
    imm = word & 0xFFFF
    simm = imm - 0x10000 if imm & 0x8000 else imm
    if op == 0x0F:                                                          # lui
        regs[rt] = (imm << 16) & 0xFFFFFFFF
    elif op in (0x09, 0x19):                                                # addiu, daddiu
        regs[rt] = (regs[rs] + simm) & 0xFFFFFFFF if rs in regs else None
    elif op == 0x0D:                                                        # ori
        regs[rt] = regs[rs] | imm if rs in regs else None
    elif op == 0 and (word & 0x3F) in (0x21, 0x25, 0x2D) and rt == 0:       # addu / or / daddu rd, rs, $zero
        regs[rd] = regs.get(rs)
    elif op == 0 and (word & 0x3F) in (0x21, 0x25, 0x2D) and rs == 0:
        regs[rd] = regs.get(rt)
    elif op == 0x03:                                                        # jal writes $ra
        regs[31] = None
    elif op == 0:
        regs[rd] = None
    elif op not in _NO_WRITE:
        regs[rt] = None
        regs[rd] = None
    regs[0] = 0
    for r in [r for r, v in regs.items() if v is None]:
        del regs[r]


def _arguments(word_at, at: int) -> dict:
    """The registers holding constants at the control transfer at `at` (with its delay slot for a call)."""
    start = at
    while start > at - 4 * WINDOW:
        before = word_at(start - 4)
        if before is None or _is_control(before):
            break
        start -= 4
    regs = {0: 0}
    for address in range(start, at, 4):
        _step(regs, word_at(address))
    if word_at(at) >> 26 == 0x03:                                          # jal: its delay slot runs first
        slot = word_at(at + 4)
        if slot is not None:
            _step(regs, slot)
    return regs


def find(elf: ElfFile) -> list:
    """[Copy], by run address."""
    loaded = [(s.addr, elf.section_data(s)) for s in elf.sections if s.is_alloc and s.size and s.occupies_file]
    if not loaded:
        return []
    lowest = min(addr for addr, _ in loaded)
    words = {}
    for addr, blob in loaded:
        for k in range(0, len(blob) - 3, 4):
            words[addr + k] = struct.unpack_from("<I", blob, k)[0]
    word_at = words.get

    def is_kcopy_stub(target):
        first, second = word_at(target), word_at(target + 4)
        return first == 0x24030000 | KCOPY and second is not None and (second & 0xFC00003F) == 0x0C

    def looks_like_code(source, size):
        for k in range(0, min(size, 4 * CODE_WORDS), 4):
            word = word_at(source + k)
            if word is None or not DISASM.decode(word, source + k).is_valid:
                return False
        return word_at(source) not in (None, 0)

    found = {}
    for section in elf.sections:
        if not (section.is_alloc and section.is_exec and section.size):
            continue
        for at in range(section.addr, section.addr + section.size, 4):
            word = word_at(at)
            if word is None:
                continue
            if word >> 26 == 0x03:                                          # jal
                target = (at & 0xF0000000) | ((word & 0x03FFFFFF) << 2)
                via = ("kCopy stub 0x%08X" % target) if is_kcopy_stub(target) else "call 0x%08X" % target
            elif (word & 0xFC00003F) == 0x0C:                               # syscall
                via = "syscall 0x5A"
            else:
                continue
            regs = _arguments(word_at, at)
            if via == "syscall 0x5A" and regs.get(V1) != KCOPY:
                continue
            run, source, size = regs.get(A0), regs.get(A1), regs.get(A2)
            if run is None or source is None or size is None or not 0 < size <= MAX_SIZE:
                continue
            if (run & 0x1FFFFFFF) >= lowest:                                # not below the program: not the kernel's
                continue
            if run & 3 or (run & 0x1FFFFFFF) < 0x1000:                      # a count or flag, not an address
                continue                                                    # (GoW 1 0x00293318: a call with $a0 = 1)
            if not looks_like_code(source, size):
                continue
            returns = any(word_at(source + k) == JR_RA for k in range(0, size, 4))
            found.setdefault(run, Copy(run, source, size, at, via, returns))
    return [found[r] for r in sorted(found)]


def pairs(elf: ElfFile) -> set:
    """{(run address, source address)} of the copies the program calls (they return), as discovered.txt holds them."""
    return {(c.run, c.source) for c in find(elf) if c.returns}
