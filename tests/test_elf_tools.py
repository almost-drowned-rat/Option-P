"""elfscan.py, likely_slot.py, ptrscan.py (consolidation C.10: the God of War ports' shared analysis scripts in the
toolkit) on small built executables."""
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import elfscan  # noqa: E402
import likely_slot  # noqa: E402
import ptrscan  # noqa: E402

TEXT, DATA = 0x00100000, 0x00200000


def tiny_elf(text_words, data_bytes=b"", text=TEXT, data=DATA) -> bytes:
    """An ELF32 MIPS executable: .text (PT_LOAD, executable) and .data (PT_LOAD), with section headers."""
    code = struct.pack("<%dI" % len(text_words), *text_words)
    data_bytes = data_bytes + b"\0" * (-len(data_bytes) % 4)
    shstr = b"\0.text\0.data\0.shstrtab\0"
    text_off = 0x100
    data_off = text_off + len(code)
    shstr_off = data_off + len(data_bytes)
    sh_off = (shstr_off + len(shstr) + 3) & ~3
    head = b"\x7fELF\x01\x01\x01" + b"\0" * 9 + struct.pack("<HHIIIIIHHHHHH", 2, 8, 1, text, 52, sh_off, 0x20924001,
                                                            52, 32, 2, 40, 4, 3)
    ph = struct.pack("<8I", 1, text_off, text, text, len(code), len(code), 5, 16)
    ph += struct.pack("<8I", 1, data_off, data, data, len(data_bytes), len(data_bytes), 6, 16)
    out = bytearray(head + ph)
    out += b"\0" * (text_off - len(out)) + code + data_bytes + shstr
    out += b"\0" * (sh_off - len(out))
    out += struct.pack("<10I", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    out += struct.pack("<10I", 1, 1, 6, text, text_off, len(code), 0, 0, 16, 0)
    out += struct.pack("<10I", 7, 1, 3, data, data_off, len(data_bytes), 0, 0, 16, 0)
    out += struct.pack("<10I", 13, 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0)
    return bytes(out)


def jal(target):
    return 0x0C000000 | ((target >> 2) & 0x3FFFFFF)


NOP, JR_RA = 0, 0x03E00008


def image(tmp_path, words, data=b"", name="a.elf"):
    p = tmp_path / name
    p.write_bytes(tiny_elf(words, data))
    return elfscan.Image(str(p))


def test_gscrt_finds_the_stub_and_its_callers(tmp_path):
    stub = TEXT + 0x20
    words = [0x27BDFFF0, 0x24040001, jal(stub), NOP, JR_RA, NOP, NOP, NOP,     # 0x00: the caller
             0x24030002, 0x0000000C, JR_RA, NOP]                               # 0x20: SetGsCrt's stub
    out = "\n".join(elfscan.cmd_gscrt(image(tmp_path, words), 4))
    assert "SetGsCrt stub 0x00100020" in out and "called at 0x00100008" in out and "jal" in out
    assert "no SetGsCrt stub" in elfscan.cmd_gscrt(image(tmp_path, [NOP] * 4, name="b.elf"), 4)[0]


def test_near_stops_where_no_frame_starts(tmp_path):
    words = [0x27BDFFE0, NOP, NOP, JR_RA, NOP, jal(TEXT), NOP]
    img = image(tmp_path, words)
    out = elfscan.cmd_near(img, TEXT + 8, 2)
    assert out[0].startswith("function start 0x00100000") and "-- caller 0x00100014" in out
    assert "no addiu sp,sp,-N" in elfscan.cmd_near(image(tmp_path, [NOP] * 8, name="c.elf"), TEXT + 0x1C, 2)[0]


def test_stores_and_strref(tmp_path):
    target = DATA + 0x10
    hi, lo = elfscan.lohi(target)
    data = b"\0" * 0x10 + struct.pack("<I", 0xCAFEF00D) + b"PauseMenu\0\0\0"       # (the pointer after: aligned)
    words = [0x3C080000 | hi, 0xAD090000 | lo,                                   # lui t0,hi ; sw t1,lo(t0)
             0x3C0A0000 | elfscan.lohi(DATA + 0x14)[0], 0x254A0000 | elfscan.lohi(DATA + 0x14)[1]]   # the string
    img = image(tmp_path, words, data + struct.pack("<I", DATA + 0x14))
    out = elfscan.cmd_stores(img, target)
    assert out[0] == "first value 0xCAFEF00D" and "0x00100004 sw" in out[1]
    refs = elfscan.cmd_strref(img, "PauseMenu")
    assert refs[0] == "string at 0x00200014" and any("data ref" in r for r in refs)
    assert any("code ref lui 0x00100008, addiu at 0x0010000C" in r for r in refs)
    assert "not in the executable" in elfscan.cmd_strref(img, "nothing here")[0]


def test_immdiff_pairs_the_versions(tmp_path):
    body = [0x24840000 + i for i in range(1, 30)]                    # addiu a0,a0,i: masked alike, aligned by context
    unique = [0x00851020 + (i << 11) for i in range(12)]             # three-register ops: unmasked anchors
    a = unique + [0x24050010] + unique[::-1] + body
    b = [NOP, NOP] + unique + [0x24050020] + unique[::-1] + body
    rows, pairs = elfscan.cmd_immdiff(image(tmp_path, a), image(tmp_path, b, name="b.elf"))
    assert (TEXT + 48, TEXT + 56, "addiu", 0x10, 0x20) in rows and pairs[("addiu", 0x10, 0x20)] == 1


def test_likely_slot_finds_the_0x24B540_kind():
    words = {0x1000: 0x27A400C0,          # addiu a0,sp,0xc0  (the value the fall-through needs)
             0x1004: 0x5440_0003,         # bnel v0,zero
             0x1008: 0x02402021,          # move a0,s2 (its slot)
             0x100C: 0xAC820004,          # sw v0,4(a0) (the fall-through reads a0)
             0x1010: JR_RA, 0x1014: NOP}
    found = likely_slot.sites(words.get, [{"addr": 0x1000, "end": 0x1018}])
    assert len(found) == 1
    x, w, slot, at, regs, fa, prior = found[0]
    assert (x, at, regs, fa) == (0x1004, 0x100C, [4], 0x1000) and prior == [(4, 0x1000, 0x27A400C0, True)]
    words[0x100C] = 0x24840001            # addiu a0,a0,1: reads a0 too
    assert likely_slot.sites(words.get, [{"addr": 0x1000, "end": 0x1018}])
    words[0x100C] = 0x24040001            # addiu a0,zero,1: writes it first - nothing
    assert likely_slot.sites(words.get, [{"addr": 0x1000, "end": 0x1018}]) == []
    assert likely_slot.rw(0x5440_0003)[2] == "likely" and likely_slot.rw(0x14400003)[2] == "branch"


def test_ptrscan_sorts_the_pointers():
    target_new, target_body = TEXT + 0x20, TEXT + 0x08
    hi, lo = elfscan.lohi(target_body)
    words = [0x27BDFFF0, 0x3C040000 | hi, 0x24840000 | lo, JR_RA, NOP, NOP, NOP, NOP,   # function 0x00-0x14
             0x27BDFFF0, JR_RA, NOP, NOP]                                               # 0x20: no function knows it
    elf = tiny_elf(words, struct.pack("<II", target_new, TEXT))
    functions = [{"addr": TEXT, "end": TEXT + 0x14}]
    code, data, hits, new_starts, bodies, starts = ptrscan.scan(elf, functions)
    assert [t for t, _ in new_starts] == [target_new]
    assert [t for t, _ in bodies] == [target_body]
    assert hits[TEXT] == [("data:.data", DATA + 4)]
    text = "\n".join(ptrscan.report(code, data, hits, new_starts, bodies, starts))
    assert "on code no function covers: 1" in text and "0x00100020  data:.data@0x00200000" in text


def test_game_folder_entry_points(tmp_path):
    game = tmp_path / "g"
    (game / "extracted").mkdir(parents=True)
    (game / "build").mkdir()
    (game / "game.json").write_text(json.dumps({"executable": "SLUS_000.01"}))
    (game / "extracted" / "SLUS_000.01").write_bytes(tiny_elf([0x27BDFFF0, JR_RA, NOP, NOP]))
    (game / "build" / "functions.json").write_text(json.dumps({"functions": [{"addr": TEXT, "end": TEXT + 16}]}))
    assert elfscan.main(["--game", str(game), "dis", "0x100000", "0x100008"]) == 0
    assert likely_slot.main(["--game", str(game)]) == 0
    out = tmp_path / "p.txt"
    assert ptrscan.main(["--game", str(game), "--out", str(out)]) == 0 and out.exists()
