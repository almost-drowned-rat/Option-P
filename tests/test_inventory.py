"""inventory.py (consolidation A.22): the before-M0 inventory's pre-checks on a built executable, the disc part
from its facts, the questions."""
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import inventory  # noqa: E402
from ps2decomp.elf import ElfFile  # noqa: E402
from test_elf_tools import DATA, JR_RA, NOP, TEXT, jal, tiny_elf  # noqa: E402

GSCRT, OSD = TEXT + 0x80, TEXT + 0x90           # syscall stubs: addiu $v1, $zero, N; syscall; jr $ra; nop
WRAPPER = TEXT + 0x60                           # sceGsResetGraph-like: tail-jumps to SetGsCrt


def li(reg, value):
    return 0x24000000 | (reg << 16) | value     # addiu reg, $zero, value


def program(omode=3, direct_mode=None):
    words = [NOP] * 0x28
    words[0:6] = [li(4, 0), li(6, omode), jal(WRAPPER), li(7, 1), JR_RA, NOP]            # caller: a2 = omode
    words[6:10] = [jal(OSD), NOP, JR_RA, NOP]
    if direct_mode is not None:
        words[10:14] = [li(5, direct_mode), jal(GSCRT), li(4, 1), JR_RA]
    words[0x16:0x18] = [JR_RA, NOP]                                                      # ends before the wrapper
    words[0x18:0x1A] = [0x08000000 | (GSCRT >> 2) & 0x3FFFFFF, NOP]                      # j SetGsCrt (tail call)
    words[0x20:0x24] = [li(3, 2), 0x0000000C, JR_RA, NOP]
    words[0x24:0x28] = [li(3, 0x4B), 0x0000000C, JR_RA, NOP]
    return ElfFile(tiny_elf(words, b"\0" * 16))


def test_video_mode_through_the_wrapper_and_language():
    facts = inventory.elf_facts(program(omode=3))
    assert facts["gscrt_stubs"] == [GSCRT] and facts["osd_stubs"] == [OSD] and facts["osd_calls"] == 1
    assert facts["gscrt_wrapped"] == [(WRAPPER, TEXT + 8, [0, None, 3, 1])]
    text = "\n".join(inventory.report("SLES_123.45", None, facts))
    assert "$a2 = PAL if this is sceGsResetGraph" in text and "Region from the executable's name: EU, PAL" in text
    assert "GetOsdConfigParam stub at 0x00100090, 1 call(s)" in text


def test_a_direct_constant_mode_and_a_run_time_one():
    facts = inventory.elf_facts(program(direct_mode=2))
    assert [(site, mode) for site, _i, mode, _f in facts["gscrt_calls"]] == [(TEXT + 0x2C, 2)]
    assert "with mode NTSC" in "\n".join(inventory.report("SLUS_000.01", None, facts))
    facts = inventory.elf_facts(program(omode=3))
    facts["gscrt_wrapped"] = [(WRAPPER, TEXT + 8, [0, None, None, None])]    # $a2 from a variable (God of War)
    assert "the mode chosen at run time" in "\n".join(inventory.report("SCES_000.01", None, facts))


def test_disc_part_and_questions():
    disc = {"boot": "SLUS_201.48", "vmode": None, "files": [("ZOE.DAT", 900 << 20), ("PADMAN.IRX", 9000)],
            "kinds": {"other": [("ZOE.DAT", 900 << 20)], "code": [("PADMAN.IRX", 9000)]},
            "modules": ["PADMAN.IRX", "MCSERV.IRX", "LIBSD.IRX", "FOO.IRX"], "biggest": [("ZOE.DAT", 900 << 20)]}
    kinds = inventory.module_kinds(disc["modules"])
    assert kinds["controller"] == ["PADMAN.IRX"] and kinds["memory card"] == ["MCSERV.IRX"]
    assert kinds["sound"] == ["LIBSD.IRX"] and kinds["other"] == ["FOO.IRX"]
    text = "\n".join(inventory.report("SLUS_201.48", disc, None, "the disc x.chd not read"))
    assert "VMODE: not set" in text and "ZOE.DAT 900.0 MB" in text and "- Note: the disc x.chd not read" in text
    assert text.count("**") == 2 * len(inventory.QUESTIONS) and "**Movie skip.**" in text and "R41" in text


def test_main_on_an_executable(tmp_path, capsys):
    path = tmp_path / "SCES_531.33"
    path.write_bytes(program().data)
    out = tmp_path / "inventory.md"
    assert inventory.main(["--elf", str(path), "--out", str(out)]) == 0
    assert out.read_text().startswith("# SCES_531.33: inventory before M0")
