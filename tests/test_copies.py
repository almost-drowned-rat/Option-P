"""ps2decomp.copies: code the start-up copies into the kernel's memory, found from the executable (God of War's
0x80076000), on built executables; elfscan.py copies."""
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import elfscan  # noqa: E402
from ps2decomp import copies  # noqa: E402
from ps2decomp.elf import ElfFile  # noqa: E402
from test_elf_tools import DATA, JR_RA, NOP, TEXT, jal, tiny_elf  # noqa: E402

STUB = TEXT + 0x40                      # kCopy(dest, src, size): addiu $v1, $zero, 0x5A; syscall; jr $ra; nop
ROUTINE = [0x27BDFFF0, 0x24020001, JR_RA, 0x27BD0010]      # the copied code, in .data as ps2sdk keeps it
GLUE = [0x3C1D0008, 0x0060F809, 0x27BD1FC0, 0x2403FFF8, 0x0000000C, NOP]     # sp set, jalr $v1, syscall: no return


def li_pair(reg, value):
    """lui reg, hi; ori reg, reg, lo."""
    return [0x3C000000 | (reg << 16) | (value >> 16), 0x34000000 | (reg << 21) | (reg << 16) | (value & 0xFFFF)]


def caller(dest, src, size, target=STUB):
    return li_pair(5, src) + li_pair(4, dest) + [jal(target), 0x24060000 | size]   # size in jal's delay slot


def build(text_words, data_words=ROUTINE):
    text = list(text_words) + [NOP] * ((STUB - TEXT) // 4 - len(text_words)) + [0x2403005A, 0x0000000C, JR_RA, NOP]
    return ElfFile(tiny_elf(text, struct.pack("<%dI" % len(data_words), *data_words)))


def test_a_kcopy_stub_call_found():
    found = copies.find(build(caller(0x80076000, DATA, 0x10) + [JR_RA, NOP]))
    assert [(c.run, c.source, c.size, c.returns) for c in found] == [(0x80076000, DATA, 0x10, True)]
    assert found[0].via == "kCopy stub 0x00100040" and found[0].call == TEXT + 0x10
    assert copies.pairs(build(caller(0x80076000, DATA, 0x10))) == {(0x80076000, DATA)}


def test_inline_syscall_and_a_memcpy_call():
    inline = li_pair(5, DATA) + li_pair(4, 0x80075000) + [0x24060010, 0x2403005A, 0x0000000C, JR_RA, NOP]
    assert copies.pairs(build(inline)) == {(0x80075000, DATA)}
    memcpy = TEXT + 0x30                 # any routine: the constants and the kernel destination make it a copy
    assert [c.via for c in copies.find(build(caller(0x00074000, DATA, 0x10, memcpy)))] == ["call 0x00100030"]


def test_glue_that_does_not_return_is_listed_not_paired():
    elf = build(caller(0x00082000, DATA, 0x18) + [JR_RA, NOP], GLUE)
    assert [c.returns for c in copies.find(elf)] == [False]
    assert copies.pairs(elf) == set()


def test_not_copies():
    assert copies.find(build(caller(0x00300000, DATA, 0x10))) == []        # above the program: not the kernel's
    assert copies.find(build(caller(0x00000001, DATA, 0x10))) == []        # a count, not an address (GoW 1)
    assert copies.find(build(caller(0x80076000, DATA, 0x10), [0] * 4)) == []   # zeros: not code
    unknown = li_pair(5, DATA) + [0x8C840000, jal(STUB), 0x24060010]        # lw $a0: no constant destination
    assert copies.find(build(unknown)) == []
    branch = li_pair(5, DATA) + li_pair(4, 0x80076000) + [0x10000001, NOP, jal(STUB), 0x24060010]
    assert copies.find(build(branch)) == []                                 # the arguments before a branch: unknown


def test_elfscan_copies(tmp_path):
    path = tmp_path / "a.elf"
    path.write_bytes(build(caller(0x80076000, DATA, 0x10)).data)
    assert elfscan.cmd_copies(str(path)) == [
        "0x80076000 <- 0x00200000  0x10 bytes  copied at 0x00100010 via kCopy stub 0x00100040"]
    path.write_bytes(build([JR_RA, NOP]).data)
    assert elfscan.cmd_copies(str(path)) == ["no code copied into the kernel's memory"]
