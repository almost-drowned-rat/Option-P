"""preflight.py: the likely-slot check (God of War II 0x24B540) and "a pointer into code no function covers", on a
small built executable; a review finding is information, not a stop."""
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import preflight  # noqa: E402
from test_elf_tools import DATA, JR_RA, NOP, TEXT, tiny_elf  # noqa: E402

SET_A0_FROM_SP = 0x27A400C0          # addiu a0,sp,0xc0: the value the fall-through needs (0x24B540's)

# Function A (0x00-0x20): the 0x24B540 kind; function B (0x20-0x30); code at 0x30 no function covers, named by .data.
WORDS = [0x27BDFFF0, SET_A0_FROM_SP, 0x54400003, 0x02402021,    # addiu sp,-16; addiu a0,sp; bnel v0,zero; move a0,s2
         0xAC820004, JR_RA, 0x27BD0010, NOP,                     # sw v0,4(a0): reads a0 on the fall-through
         0x27BDFFF0, JR_RA, 0x27BD0010, NOP,                     # function B
         0x27BDFFF0, JR_RA, 0x27BD0010, NOP]                     # 0x30: no function
FUNCTIONS = {"functions": [{"addr": TEXT, "end": TEXT + 0x20}, {"addr": TEXT + 0x20, "end": TEXT + 0x30}]}


def run(words):
    elf = tiny_elf(words, struct.pack("<II", TEXT + 0x30, TEXT))
    data = struct.pack("<%dI" % len(words), *words)
    return {name: (severity, found) for name, severity, _lesson, found in
            preflight.checks(data, TEXT, TEXT, [(DATA, struct.pack("<II", TEXT + 0x30, TEXT))], FUNCTIONS, elf)}


def test_likely_slot_and_uncovered_pointer():
    found = run(WORDS)
    severity, sites = found["likely slot's register read on the fall-through"]
    assert severity == "review" and [a for a, _ in sites] == [TEXT + 8]
    assert "slot writes $4, read at 0x00100010" in sites[0][1]
    severity, pointers = found["pointer into code no function covers"]
    assert severity == "review" and pointers == [(TEXT + 0x30, "data:.data@0x00200000")]


def test_likely_slot_only_when_the_value_came_from_sp():
    words = list(WORDS)
    words[1] = 0x24040001                # addiu a0,zero,1: not the 0x24B540 kind
    assert run(words)["likely slot's register read on the fall-through"][1] == []


def test_no_section_headers_skips_the_pointer_check():
    words = WORDS
    data = struct.pack("<%dI" % len(words), *words)
    found = {n: f for n, _s, _l, f in preflight.checks(data, TEXT, TEXT, [], FUNCTIONS, b"\x7fELF" + b"\0" * 60)}
    assert found["pointer into code no function covers"] == []


def test_review_findings_are_not_a_stop(tmp_path, capsys):
    game = tmp_path / "g"
    (game / "extracted").mkdir(parents=True)
    (game / "build").mkdir()
    (game / "game.json").write_text(json.dumps({"executable": "SLUS_000.01"}))
    (game / "extracted" / "SLUS_000.01").write_bytes(tiny_elf(WORDS, struct.pack("<II", TEXT + 0x30, TEXT)))
    (game / "build" / "functions.json").write_text(json.dumps(FUNCTIONS))
    assert preflight.main(["--game", str(game)]) == 0
    out = capsys.readouterr().out
    assert "REVIEW likely slot's register read on the fall-through" in out
    assert "REVIEW pointer into code no function covers" in out
