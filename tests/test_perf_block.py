import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import perf_block  # noqa: E402

LOG = """[settings] x\\pc_settings.ini: a=1 one_press_mash=auto
[gpu] texture filtering accurate
[cores] CORE HINTS auto: off (6 physical cores, all alike)
[mash] one_press_mash auto
[frames] 0-100: 1.00 s, game 50.0 pictures a second (x), EE idle 9%, GPU busy 10%; CPU: EE 50%
[frames] 100-200: 1.00 s, game 100.0 pictures a second (x), EE idle 4%, GPU busy 60%; CPU: EE 90%, GS 70%
[speed] second: 90.0 %, 100 pictures, longest gap 12.0 ms (x)
[frames] 200-300: 0.50 s, game 120.0 pictures a second (x), EE idle 2%, GPU busy 80%; CPU: EE 96%, GS 74%
[speed] second: 100.0 %, 120 pictures, longest gap 9.0 ms (x)
"""


def test_block_reads_the_measured_part(tmp_path):
    (tmp_path / "run.log").write_text(LOG, encoding="utf-8")
    (tmp_path / "cmd.txt").write_text("--gpu --real-time-from 100", encoding="utf-8")
    (tmp_path / "gpu.csv").write_text("t, 1800, 6001, P0, 70\nt, 300, 6001, P8, 1\n", encoding="utf-8")
    text = perf_block.block(tmp_path, None, "leg", "GUARD OK")
    first = text.splitlines()[0]
    assert "**106.7 pictures/s**" in first           # time-weighted: (100*1 + 120*0.5) / 1.5
    assert "worst window 100.0" in first and "200 frames from frame 100" in first
    assert "slowest 20 % 100.0" in first             # 0.3 s of 1.5: all from the 100 window
    assert "slowest second 90.0 %" in text and "longest gap 12.0 ms" in text
    assert "EE 93 %" in text and "GPU busy 70 %" in text and "GPU clock 1800 MHz" in text
    assert "texture filtering accurate" in text and "mash auto" in text and "guard: GUARD OK" in text


def test_slowest_share_time_weighted():
    assert perf_block.slowest_share([(100, 1.0), (120, 0.5)]) == 100.0
    # 20 % of 10 s = 2 s: 1 s at 50 and 1 s of the 2 s at 80
    assert perf_block.slowest_share([(80, 2.0), (50, 1.0), (120, 7.0)]) == 65.0
    assert perf_block.slowest_share([]) == 0.0


def test_gpu_csv_as_runkit_writes_it(tmp_path):
    # runkit's nvidia-smi --format=csv: a header row and units - read, not "unreadable" (GoW 1 leg 2026-12-14)
    (tmp_path / "run.log").write_text(LOG, encoding="utf-8")
    (tmp_path / "cmd.txt").write_text("--gpu --real-time-from 100", encoding="utf-8")
    (tmp_path / "gpu.csv").write_text(
        "timestamp, clocks.current.graphics [MHz], clocks.current.memory [MHz], pstate, utilization.gpu [%]\n"
        "2026/12/14 20:42:42.570, 1485 MHz, 6001 MHz, P0, 40 %\n"
        "2026/12/14 20:42:43.575, 210 MHz, 810 MHz, P5, 0 %\n", encoding="utf-8")
    text = perf_block.block(tmp_path, None, "leg", "GUARD OK")
    assert "GPU clock 1485 MHz (busy samples, min 1485)" in text and "unreadable" not in text


def test_guard_reads_json_booleans_as_the_ini_has_them():
    # game.json "measure_guard": {"a": true} - written 1 by runkit, so a game that read a=1 keeps the guard
    assert perf_block.setting_text(True) == "1" and perf_block.setting_text(False) == "0"
    assert perf_block.guard_breaks(LOG.splitlines(), {"a": True}) == []
    assert perf_block.guard_breaks(LOG.splitlines(), {"a": False}) == ["a=1 (wanted 0)"]
    assert perf_block.guard_breaks(LOG.splitlines(), {"one_press_mash": "auto"}) == []


def test_no_window_is_no_block(tmp_path):
    (tmp_path / "run.log").write_text("[settings] x: a=1\n", encoding="utf-8")
    assert perf_block.block(tmp_path, 0, "", "") is None


def test_content_gate():
    ok = perf_block.measured_windows([
        "[frames] 100-160: 1.00 s, game 60.0 pictures a second (x), 60.0 frames a second, 240.0 VIF1 transfers a second",
        "[frames] 160-220: 1.00 s, game 58.0 pictures a second (x), 60.0 frames a second, 230.0 VIF1 transfers a second",
    ], 100)
    assert perf_block.content_breaks(ok, None) == []
    stuck = perf_block.measured_windows([
        "[frames] 100-160: 1.00 s, game 0.0 pictures a second (x), 60.0 frames a second, 0.0 VIF1 transfers a second",
    ], 100)
    breaks = perf_block.content_breaks(stuck, None)
    assert len(breaks) == 2 and "pictures" in breaks[0] and "VIF1" in breaks[1]
    assert perf_block.content_breaks(ok, {"min_pictures": 59.5}) != []          # a game's own minimum
    assert perf_block.measured_windows(LOG.splitlines(), 1000) == []            # before the measured part: none


def test_cpu_clock_reported_and_guarded(tmp_path):
    assert perf_block.cpu_clock(tmp_path) is None
    (tmp_path / "cpu.csv").write_text("seconds,mhz,percent\n1.0,3276,99.2\n2.0,3280,99.3\n3.0,3270,99.0\n",
                                      encoding="ascii")
    clock = perf_block.cpu_clock(tmp_path)
    assert clock == (3276.0, 99.2)
    assert perf_block.cpu_breaks(clock, None) == []                              # no expectation: only reported
    assert perf_block.cpu_breaks(clock, {"mhz": 3276}) == []
    assert perf_block.cpu_breaks(clock, {"mhz": 4200}) != []                     # boost on vs off: another window
    assert perf_block.cpu_breaks(None, {"mhz": 3276}) != []
    (tmp_path / "run.log").write_text(LOG, encoding="utf-8")
    assert "CPU clock 3276 MHz (99 % of nominal)" in perf_block.block(tmp_path, 0, "", "")
