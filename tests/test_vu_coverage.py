"""tools/vu_coverage.py: the VU1 coverage report runkit prints after play/map/leg, and the safe merge of a recording
(runkit play/map --vu-record) into build/vu_programs.txt. Synthetic logs in the exe's own line forms."""
import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import runkit  # noqa: E402
import vu_coverage  # noqa: E402
import vurecomp  # noqa: E402

HEAD = "VIF1 commands: NOP 5 MSCAL 4 MPG 2 UNPACK 9"


def vif(pairs, compiled, entered=10, stale=0, top=None, started=" 0x0 x3"):
    line = "%s; VU: %d instruction pairs (%d compiled: %d entered, %d stale, 1 MB checked), 7 XGKICKs; started at%s" % (
        HEAD, pairs, compiled, entered, stale, started)
    if top:
        line += "; interpreted from" + "".join(" 0x%X x%d" % (pc, n) for pc, n in top)
    return line


def log(*lines, outcome="stopped: frame 3000 reached (--until-frame)"):
    body = list(lines)
    if outcome is not None:
        body = ["[host] entry", "", "=== host report ===", outcome, "functions executed: 10 distinct"] + body
    return "\n".join(body) + "\n"


# ---------------------------------------------------------------- the report
def test_complete_report_counts_and_top_entries():
    cov = vu_coverage.coverage(log(vif(1000, 600, top=[(0x3568, 250), (0x3698, 100)])))
    assert cov["verdict"] == "gaps" and cov["end"] == "planned"
    assert (cov["pairs"], cov["compiled"], cov["interpreted"]) == (1000, 600, 400)
    assert cov["share"] == pytest.approx(0.4)
    assert cov["top"] == [(0x3568, 250), (0x3698, 100)]
    text = "\n".join(vu_coverage.report_lines(cov, "games/x"))
    assert "40.00 % interpreted" in text and "3568 x250" in text
    assert "WARNING" in text and "--vu-record" in text and "games/x" in text
    assert "not of time" in text and "fps" not in text.lower()          # no frame-rate promise from the share


def test_doubled_report_counted_once():
    line = vif(1000, 995, top=[(0x10, 5)])
    cov = vu_coverage.coverage(log(line, "GS: 1 primitives", line))
    assert cov["pairs"] == 1000 and cov["verdict"] == "covered"
    assert any("2 VIF1 reports" in n and "identical" in n for n in cov["notes"])
    cov = vu_coverage.coverage(log(vif(500, 400, top=[(0x10, 100)]), vif(1000, 995, top=[(0x10, 5)])))
    assert cov["pairs"] == 1000                                         # the last complete one
    assert any("DIFFERENT" in n for n in cov["notes"])


def test_cut_line_is_not_counted():
    whole = vif(1000, 990, top=[(0x10, 10)])
    cut = whole[: whole.index("compiled") + 4]
    cov = vu_coverage.coverage(log(whole, cut))
    assert cov["pairs"] == 1000 and any("cut short" in n for n in cov["notes"])
    cov = vu_coverage.coverage(log(cut))
    assert cov["verdict"] == "no data"
    # a line cut inside the interpreted-from list: no closing list, no line end after started-at - not whole
    cut2 = vif(1000, 500, top=[(0x10, 300), (0x20, 200)])[:-3]
    assert vu_coverage.vif1_lines(log(cut2)) == ([], [cut2])


def test_missing_data_and_no_report():
    cov = vu_coverage.coverage("", "")
    assert cov["verdict"] == "no data" and cov["end"] == "no report"
    assert "NO HOST REPORT" in vu_coverage.report_lines(cov)[0]
    cov = vu_coverage.coverage(log("VIF1 commands: NOP 5"))           # a VIF1 line without the VU part
    assert cov["verdict"] == "no data"


def test_contradictory_counters():
    assert vu_coverage.coverage(log(vif(100, 150)))["verdict"] == "contradictory"
    assert vu_coverage.coverage(log(vif(100, 50, top=[(0x10, 80)])))["verdict"] == "contradictory"
    assert vu_coverage.coverage(log(vif(100, 50, entered=0)))["verdict"] == "contradictory"
    lines = vu_coverage.report_lines(vu_coverage.coverage(log(vif(100, 150))))
    assert any("contradict" in l for l in lines) and not any("--vu-record" in l for l in lines)


def test_no_vu1_work():
    cov = vu_coverage.coverage(log(vif(0, 0, entered=0, started="")))
    assert cov["verdict"] == "no VU1 work"
    assert "no VU1 work" in vu_coverage.report_lines(cov)[0]


def test_forced_interpreter_is_no_gap():
    cov = vu_coverage.coverage(log(vif(1000, 0, entered=0, top=[(0x0, 1000)])), "elf --gpu --vu-interpret --window")
    assert cov["verdict"] == "forced"
    text = "\n".join(vu_coverage.report_lines(cov))
    assert "asked for" in text and "WARNING" not in text


def test_build_without_interpreter_missing_microcode():
    text = log("[vu] VU1: no compiled microprogram at 3698 (a build without tier E has no interpreter)",
               "[vu] VU1: no compiled microprogram at 3C08 (a build without tier E has no interpreter)",
               "[vu] VU0: no compiled microprogram at 0010 (a build without tier E has no interpreter)",
               vif(900, 900))
    cov = vu_coverage.coverage(text)
    assert cov["verdict"] == "missing microcode" and sorted(cov["missing"]) == [0x3698, 0x3C08]
    out = "\n".join(vu_coverage.report_lines(cov))
    assert "3698" in out and "tier E" in out and "--vu-record" in out


def test_run_end_kinds():
    assert vu_coverage.run_end(log())[0] == "planned"
    assert vu_coverage.run_end(log(outcome="the guest exited with code 0"))[0] == "planned"      # window closed
    assert vu_coverage.run_end(log(outcome="stopped: the time limit, in the loop at 0x100"))[0] == "planned"
    how, line = vu_coverage.run_end(log(outcome="stopped: a call to 0x0017B534, code no function covers"))
    assert how == "cut" and "0x0017B534" in line
    assert vu_coverage.run_end(log() + "\n=== runkit ===\nkilled: the exe outlived its own --timeout by 60s\n")[0] == "cut"
    cov = vu_coverage.coverage(log(vif(100, 100), outcome="stopped: a trap at 0x1234"))
    assert "CUT SHORT" in vu_coverage.report_lines(cov)[0]


def test_stale_entries_are_marked():
    text = log("[vustale] VU1 entry 3568 candidate 0 of 1: 12 of 400 words differ, first in the run at 3500 (40 words) "
               "word 3 = pair 3508 (frame 99)", vif(1000, 500, stale=7, top=[(0x3568, 300), (0x3C08, 200)]))
    cov = vu_coverage.coverage(text)
    assert cov["stale"] == {0x3568: 1}
    out = "\n".join(vu_coverage.report_lines(cov))
    assert "3568 x300 (stale-logged)" in out and "3C08 x200," not in out and "7 lookups" in out


# ---------------------------------------------------------------- recording and merging
PROG_A = "vu1 0 0:10010000,2FF,40000009,2FF"
PROG_B = "vu1 E0 88:800066FC,2FF;E0:800D06BC,2FF"
PROG_C = "vu1 10 10:1,2"


@pytest.fixture
def elf(tmp_path):
    path = tmp_path / "SCES_531.33"
    path.write_bytes(b"\x7fELF game bytes")
    return str(path)


def recording(tmp_path, elf, body, name="vu_record.txt"):
    path = tmp_path / name
    vu_coverage.start_record(str(path), elf, "(test)")
    with open(path, "a", encoding="utf-8", newline="") as handle:
        handle.write(body)
    return str(path)


def test_start_record_header(tmp_path, elf):
    path = recording(tmp_path, elf, "")
    head = open(path, encoding="utf-8").read()
    assert head.startswith("# vu-record executable SCES_531.33 elf-sha1 %s" % hashlib.sha1(b"\x7fELF game bytes").hexdigest())
    assert vurecomp.read_manifest(path) == []                          # the header is no program


def test_merge_adds_new_keeps_old(tmp_path, elf):
    manifest = tmp_path / "vu_programs.txt"
    manifest.write_text(PROG_A + "\n", encoding="utf-8")
    rec = recording(tmp_path, elf, PROG_A + "\n" + PROG_B + "\n" + PROG_B + "\n" + PROG_C + "\n")
    result = vu_coverage.merge(rec, str(manifest), elf)
    assert result == {"added": 2, "already": 2, "rejected": 0}
    assert manifest.read_text(encoding="utf-8") == PROG_A + "\n" + PROG_B + "\n" + PROG_C + "\n"
    assert len(vurecomp.read_manifest(str(manifest))) == 3


def test_merge_takes_only_complete_lines(tmp_path, elf):
    manifest = tmp_path / "vu_programs.txt"
    rec = recording(tmp_path, elf, PROG_A + "\n" + "vu1 20 20:1,2,3\n" + "garbage line\n" + PROG_B[:-6])  # odd words, junk, cut
    result = vu_coverage.merge(rec, str(manifest), elf)
    assert result == {"added": 1, "already": 0, "rejected": 3}
    assert manifest.read_text(encoding="utf-8") == PROG_A + "\n"


def test_repeated_identical_recording_changes_nothing(tmp_path, elf):
    manifest = tmp_path / "vu_programs.txt"
    rec = recording(tmp_path, elf, PROG_A + "\n" + PROG_B + "\n")
    assert vu_coverage.merge(rec, str(manifest), elf)["added"] == 2
    before = manifest.read_bytes()
    stamp = os.stat(manifest).st_mtime_ns
    again = recording(tmp_path, elf, PROG_B + "\n" + PROG_A + "\n", name="again.txt")
    assert vu_coverage.merge(again, str(manifest), elf) == {"added": 0, "already": 2, "rejected": 0}
    assert manifest.read_bytes() == before and os.stat(manifest).st_mtime_ns == stamp


def test_merge_refuses_other_game_or_disc(tmp_path, elf):
    manifest = tmp_path / "vu_programs.txt"
    manifest.write_text(PROG_A + "\n", encoding="utf-8")
    other = tmp_path / "other"
    other.mkdir()
    other_elf = other / "SCES_531.33"
    other_elf.write_bytes(b"\x7fELF another disc version")
    rec = recording(tmp_path, str(other_elf), PROG_B + "\n")
    with pytest.raises(SystemExit, match="another game or disc"):
        vu_coverage.merge(rec, str(manifest), elf)
    bare = tmp_path / "bare.txt"
    bare.write_text(PROG_B + "\n", encoding="utf-8")                  # no header: whose is it?
    with pytest.raises(SystemExit, match="header"):
        vu_coverage.merge(str(bare), str(manifest), elf)
    assert manifest.read_text(encoding="utf-8") == PROG_A + "\n"


def test_failed_write_leaves_the_list_whole(tmp_path, elf, monkeypatch):
    manifest = tmp_path / "vu_programs.txt"
    manifest.write_text(PROG_A + "\n", encoding="utf-8")
    rec = recording(tmp_path, elf, PROG_B + "\n")

    def broken(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(vu_coverage.os, "replace", broken)
    with pytest.raises(OSError):
        vu_coverage.merge(rec, str(manifest), elf)
    assert manifest.read_text(encoding="utf-8") == PROG_A + "\n"
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".vu_programs.")] == []


def test_merge_into_list_without_final_newline(tmp_path, elf):
    manifest = tmp_path / "vu_programs.txt"
    manifest.write_text(PROG_A, encoding="utf-8")
    rec = recording(tmp_path, elf, PROG_B + "\n")
    vu_coverage.merge(rec, str(manifest), elf)
    assert manifest.read_text(encoding="utf-8") == PROG_A + "\n" + PROG_B + "\n"


# ---------------------------------------------------------------- recording kept apart from measuring
def parsed(*argv):
    return runkit.build_parser().parse_args(["--game", "g"] + list(argv))


def test_recording_only_in_play_and_map():
    runkit.recording_allowed(parsed("map", "vurec", "--vu-record"), "map")
    runkit.recording_allowed(parsed("play", "--vu-record", "--vu-rebuild"), "play")
    with pytest.raises(SystemExit, match="play or map only"):
        runkit.recording_allowed(parsed("leg", "x", "--vu-record"), "leg")
    with pytest.raises(SystemExit, match="play or map only"):
        runkit.recording_allowed(parsed("boot", "x", "--vu-record"), "boot")
    with pytest.raises(SystemExit, match="with --vu-record"):
        runkit.recording_allowed(parsed("map", "x", "--vu-rebuild"), "map")
    with pytest.raises(SystemExit, match="runkit's own option"):
        runkit.recording_allowed(parsed("leg", "x", "--", "--vu-record", "file.txt"), "leg")


def test_refused_leg_leaves_its_folder(tmp_path):
    (tmp_path / "game.json").write_text("{}", encoding="utf-8")
    folder = tmp_path / "build" / "runs" / "x"
    folder.mkdir(parents=True)
    (folder / "keep.txt").write_text("an earlier leg", encoding="utf-8")
    game = SimpleNamespace(directory=str(tmp_path), build="build", path=lambda rel: os.path.join(str(tmp_path), rel))
    args = parsed("leg", "x", "--vu-record")
    args.name = "x"
    with pytest.raises(SystemExit):
        runkit.cmd_run(args, game)
    assert (folder / "keep.txt").exists()


def test_leg_and_play_record_nothing_by_default():
    for argv in (("leg", "x"), ("play",), ("map", "m")):
        args = parsed(*argv)
        assert not args.vu_record and not args.vu_rebuild
