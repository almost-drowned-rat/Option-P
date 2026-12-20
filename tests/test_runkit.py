import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import runkit  # noqa: E402


def test_planned_stop_is_only_the_until_frame_line():
    assert runkit.planned_stop("stopped: frame 3000 reached (--until-frame)")
    assert runkit.planned_stop("stopped: frame 600 reached (--until-frame)\n")
    assert not runkit.planned_stop("stopped: call to 0x208098 (not translated)")
    assert not runkit.planned_stop("stopped: the time limit, between threads (no thread was in a loop)")


def test_hints_note_is_one_line(tmp_path, capsys):
    from types import SimpleNamespace
    game = SimpleNamespace(directory=str(tmp_path))
    runkit.hints_note(game)                          # no lists yet: the tool's own one line, no exception
    assert "pipeline_hints" in capsys.readouterr().out
    run = tmp_path / "build" / "runs" / "leg"
    run.mkdir(parents=True)
    (run / "gpu_pipelines.txt").write_text("0x00000001\n0x00000002\n", encoding="utf-8")
    runkit.hints_note(game)
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and "1 lists" in out[0] and "none yet" in out[0]


def test_deck_cores_and_picture():
    six = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11]]           # this machine: 6 cores, 12 threads
    assert runkit.deck_cpus("deck8t", six) == [4, 5, 6, 7, 8, 9, 10, 11]
    assert runkit.deck_cpus("deck4t", six) == [4, 6, 8, 10]
    assert runkit.deck_cpus("deck8t", [[0], [1]]) == [0, 1]              # fewer cores than the Deck: all of them
    assert runkit.deck_picture({}) == {"aspect": "4:3", "render_size_4:3": "1067x800"}
    assert runkit.deck_picture({"aspect": "16:10"}) == {"aspect": "16:10", "render_size_16:10": "1280x800"}
    assert all(core for core in runkit.core_threads())


def test_the_exe_inherits_the_deck_cpus():
    import subprocess
    if sys.platform == "win32":
        child = ("import ctypes;k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=ctypes.c_void_p;"
                 "a,b=ctypes.c_size_t(),ctypes.c_size_t();"
                 "k.GetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()),ctypes.byref(a),ctypes.byref(b));"
                 "print(sorted(i for i in range(64) if a.value>>i&1))")
    else:
        child = "import os;print(sorted(os.sched_getaffinity(0)))"
    cores = runkit.core_threads()
    cpus = runkit.deck_cpus("deck4t", cores)
    before = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True).stdout.strip()
    with runkit.Affinity(cpus):
        inside = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True).stdout.strip()
    after = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True).stdout.strip()
    assert inside == str(cpus) and after == before


def test_a_deck_leg(tmp_path, monkeypatch, capsys):
    import json
    game = tmp_path / "g"
    game.mkdir()
    (game / "game.json").write_text(json.dumps({"executable": "SCES_531.33",
                                                "runkit": {"measure_guard": {"aspect": "16:9"}}}))
    seen = {}

    def fake_run(game_, folder, run_args, env, timeout, sample_gpu, cpus=None):
        seen.update(folder=folder, cpus=cpus, ini=(Path(folder) / "pc_settings.ini").read_text())
        return 0
    calls = []
    monkeypatch.setattr(runkit, "run_exe", fake_run)
    monkeypatch.setattr(runkit, "nvenc_sessions", lambda: 0)
    monkeypatch.setattr(runkit, "hints_note", lambda g: None)
    monkeypatch.setattr(runkit.subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    assert runkit.main(["--game", str(game), "leg", "x", "--real-from", "100", "--deck", "deck8t"]) == 0
    assert seen["cpus"] == runkit.deck_cpus("deck8t", runkit.core_threads())
    assert "aspect=16:9" in seen["ini"] and "render_size_16:9=1422x800" in seen["ini"]   # the game's guard aspect
    assert "texture_filtering=accurate" in seen["ini"]
    assert calls[0][-2:] == ["--label", "deck8t"]
    assert "No clock cap" in (Path(seen["folder"]) / "deck.txt").read_text()
    try:
        runkit.main(["--game", str(game), "boot", "--deck", "deck4t"])
        raise AssertionError("--deck on a boot")
    except SystemExit as exc:
        assert "a leg's option" in str(exc)


def test_a_replay_in_the_one_environment(tmp_path, monkeypatch, capsys):
    import json
    game = tmp_path / "g"
    capture = game / "data" / "captures" / "20261210-143218-frame7001"
    capture.mkdir(parents=True)
    (capture / "replay.bin").write_bytes(b"GSRP1")
    (game / "game.json").write_text(json.dumps({"executable": "SCES_542.06", "runkit": {
        "measure_guard": {"mash": True}}, "setting_defaults": {"palette_baked": 1}}))
    seen = {}

    def fake_run(game_, folder, run_args, env, timeout, sample_gpu, cpus=None, with_game=True):
        seen.update(folder=folder, args=run_args, env=env, gpu=sample_gpu, with_game=with_game)
        (Path(folder) / "run.log").write_text("gs-replay: GPU 16.10 ms a pass\nother\n")
        return 0
    monkeypatch.setattr(runkit, "run_exe", fake_run)
    monkeypatch.setattr(runkit, "nvenc_sessions", lambda: 0)
    assert runkit.main(["--game", str(game), "replay", str(capture), "--scale", "2", "--setting", "anisotropic=8"]) == 0
    env, args = seen["env"], seen["args"]
    assert env["PS2HOST_REPLAY_TRACE"] == "0" and env["PS2HOST_GPU_PROFILE"] == "1" and env["PS2HOST_REPLAY_GPU"] == "1"
    assert "PS2HOST_GPU_BAKED_CLUT" not in env and env["PS2HOST_REPLAY_REPEAT"] == "30"   # (the exe's own: A.18)
    assert env["PS2HOST_REPLAY_SCALE"] == "2"
    assert args[:4] == ["--setting", "anisotropic=8", "--setting", "mash=1"]          # --setting wins over 16
    assert args[-3] == "--gs-replay" and args[-2] == str(capture / "replay.bin")
    assert not seen["with_game"] and seen["gpu"]
    assert seen["folder"].endswith("replay_20261210-143218-frame7001")
    out = capsys.readouterr().out
    assert "GPU 16.10 ms a pass" in out and "no setting_defaults" not in out
    assert "PS2HOST_REPLAY_TRACE=0" in (Path(seen["folder"]) / "replay_env.txt").read_text()

    (game / "game.json").write_text(json.dumps({"executable": "SCES_542.06"}))
    assert runkit.main(["--game", str(game), "replay", str(capture / "replay.bin"), "--trace"]) == 0
    assert "PS2HOST_REPLAY_TRACE" not in seen["env"] and not seen["gpu"]
    assert "no setting_defaults" in capsys.readouterr().out
    monkeypatch.setattr(runkit, "nvenc_sessions", lambda: 1)
    assert runkit.main(["--game", str(game), "replay", str(capture)]) == 4
    assert "PS2_STREAM_OK=1" in capsys.readouterr().out
    # The maintainer 2026-12-15: a stream may stay open (PCSX2's reference numbers were taken that way) - the run
    # then says so and leaves stream.txt, to keep it apart from stream-closed runs.
    monkeypatch.setenv("PS2_STREAM_OK", "1")
    assert runkit.main(["--game", str(game), "replay", str(capture)]) == 0
    assert "compare only with stream-open runs" in capsys.readouterr().out
    assert "1 NVENC session" in (Path(seen["folder"]) / "stream.txt").read_text()


def test_ini_values_as_the_game_reads_them(tmp_path):
    path = tmp_path / "pc_settings.ini"
    runkit.write_ini(str(path), {"vsync": "1", "flag": True, "off": False, "n": 3})
    lines = [l for l in path.read_text(encoding="ascii").splitlines() if not l.startswith("#")]
    assert lines == ["vsync=1", "flag=1", "off=0", "n=3"]


def test_validation_env_loads_the_layer_and_logs_to_the_run(tmp_path):
    log = str(tmp_path / "vk_validation.txt")
    env = runkit.validation_env(log)
    assert env["VK_INSTANCE_LAYERS"] == "VK_LAYER_KHRONOS_validation"
    assert env["VK_KHRONOS_VALIDATION_LOG_FILENAME"] == log
    assert "error" in env["VK_KHRONOS_VALIDATION_REPORT_FLAGS"]


def test_validation_counts_errors_warnings_and_first_lines(tmp_path):
    assert runkit.validation_counts(str(tmp_path / "none.txt")) == (None, 0, [])
    log = tmp_path / "vk_validation.txt"
    log.write_text("Validation Error: [ VUID-a ] bad barrier\n"
                   "Validation Error: [ VUID-a ] bad barrier\n"
                   "Validation Warning: [ BestPractices ] slow\n"
                   "Validation Performance Warning: [ x ] y\n"
                   "Validation Error: [ VUID-b ] other\n", encoding="utf-8")
    errors, warnings, first = runkit.validation_counts(str(log))
    assert (errors, warnings) == (3, 2)
    assert first == ["Validation Error: [ VUID-a ] bad barrier", "Validation Error: [ VUID-b ] other"]


def test_validation_refused_for_a_leg_and_play():
    import pytest
    for kind in ("leg", "play"):
        with pytest.raises(SystemExit) as stop:
            runkit.validation_allowed(kind)
        assert "boot/map only" in str(stop.value)
    runkit.validation_allowed("boot")
    runkit.validation_allowed("map")


def _baseline_game(tmp_path, runkit_block=None):
    import json
    game = tmp_path / "g"
    game.mkdir()
    (game / "game.json").write_text(json.dumps({"executable": "SCES_531.33", "runkit": runkit_block or {}}))
    return game


def test_baseline_dry_run_plans_every_leg(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    game = _baseline_game(tmp_path)
    monkeypatch.setattr(runkit, "run_exe", lambda *a, **k: (_ for _ in ()).throw(AssertionError("a dry run ran")))
    assert runkit.main(["--game", str(game), "baseline", "--real-from", "4800", "--seconds", "30", "--dry-run"]) == 0
    out = capsys.readouterr().out
    names = ["baseline"] + ["baseline_" + v for v in runkit.BASELINE_VARIANTS]
    assert [l.split(":")[0] for l in out.splitlines() if l.startswith("leg ")] == ["leg " + n for n in names]
    commands = [l for l in out.splitlines() if "runkit.py" in l]
    assert len(commands) == len(names) and all("--real-from 4800 --seconds 30" in c for c in commands)
    assert "--env PS2HOST_SPU_NO_MIX=1" in out and "--env PS2HOST_GPU_WHATIF=nobreak" in out
    assert "--env PS2HOST_GPU_PROFILE=1" in out and "--env PS2HOST_TIMED=1" in out
    assert not (game / "build").exists()                      # nothing made, nothing run

    args = SimpleNamespace(only=None, real_from=4800, seconds=30, press=["CROSS@100"], press_file=None,
                           no_default_presses=False, timeout=None, vsync_off=True, frame_times=None,
                           setting=["aspect=16:9"])
    legs = runkit.baseline_legs(args, SimpleNamespace(directory=str(game), path=lambda r: str(game / r)))
    assert [leg["name"] for leg in legs] == names
    assert [leg["label"] for leg in legs] == ["baseline"] + list(runkit.BASELINE_VARIANTS)
    assert legs[0]["env"] == {} and "--env" not in legs[0]["argv"]
    by = {leg["label"]: leg for leg in legs}
    assert by["no_mix"]["env"] == {"PS2HOST_SPU_NO_MIX": "1"}
    assert by["nobreak"]["env"] == {"PS2HOST_GPU_WHATIF": "nobreak"}
    for leg in legs:                                          # the same part of the game, the same leg options
        argv = leg["argv"]
        assert argv[argv.index("--real-from") + 1] == "4800" and argv[argv.index("--seconds") + 1] == "30"
        assert argv[argv.index("--label") + 1] == leg["label"] and argv[3] == leg["name"]
        assert "--vsync-off" in argv and argv[argv.index("--press") + 1] == "CROSS@100"
        parsed = runkit.build_parser().parse_args(argv)       # each is a leg runkit itself takes
        assert parsed.kind == "leg" and parsed.name == leg["name"]
        assert runkit.settings_dict(parsed.env) == leg["env"]


def test_baseline_only_and_refusals(tmp_path, capsys):
    game = _baseline_game(tmp_path, {"play_from": 600})
    assert runkit.main(["--game", str(game), "baseline", "--only", "nobreak,no_mix", "--dry-run"]) == 0
    out = capsys.readouterr().out
    legs = [l.split(":")[0] for l in out.splitlines() if l.startswith("leg ")]
    assert legs == ["leg baseline", "leg baseline_nobreak", "leg baseline_no_mix"]
    assert out.count("--real-from 600 --seconds 120") == 3    # game.json's play_from, the leg's 120 s
    try:
        runkit.main(["--game", str(game), "baseline", "--only", "no_mix,warp", "--dry-run"])
        raise AssertionError("an unknown variant")
    except SystemExit as exc:
        assert "no variant warp" in str(exc) and "no_mix" in str(exc)
    (game / "game.json").write_text('{"executable": "SCES_531.33"}')
    try:
        runkit.main(["--game", str(game), "baseline", "--dry-run"])
        raise AssertionError("no --real-from")
    except SystemExit as exc:
        assert "--real-from" in str(exc)


def _frames(start, pictures, gpu):
    return ("[frames] %d-%d: 1.00 s, game %.1f pictures a second (one every 1.00 vertical blanks), CPU: EE 50%%, "
            "GPU busy %d%%\n" % (start, start + 60, pictures, gpu))


def test_baseline_series_ranks_and_stops_at_a_refused_leg(tmp_path, monkeypatch, capsys):
    game = _baseline_game(tmp_path)
    pictures = {"baseline": (50.0, 80), "baseline_no_mix": (52.0, 80), "baseline_nobreak": (60.0, 60)}
    ran = []

    def fake_run(game_, folder, run_args, env, timeout, sample_gpu, cpus=None):
        name = Path(folder).name
        ran.append((name, dict(env)))
        p, g = pictures[name]
        (Path(folder) / "run.log").write_text(_frames(40, 99.0, 5) + _frames(100, p, g) + _frames(160, p, g))
        return 0
    monkeypatch.setattr(runkit, "run_exe", fake_run)
    monkeypatch.setattr(runkit, "nvenc_sessions", lambda: 0)
    monkeypatch.setattr(runkit, "hints_note", lambda g: None)
    labels = []
    monkeypatch.setattr(runkit.subprocess, "call", lambda cmd: labels.append(cmd[cmd.index("--label") + 1]) or 0)
    series = ["--game", str(game), "baseline", "--real-from", "100", "--seconds", "2", "--only", "no_mix,nobreak"]
    assert runkit.main(series) == 0
    assert [name for name, _ in ran] == ["baseline", "baseline_no_mix", "baseline_nobreak"]
    assert ran[1][1]["PS2HOST_SPU_NO_MIX"] == "1" and ran[2][1]["PS2HOST_GPU_WHATIF"] == "nobreak"
    assert "PS2HOST_SPU_NO_MIX" not in ran[0][1] and labels == ["baseline", "no_mix", "nobreak"]
    table = capsys.readouterr().out.split("baseline series: real time from frame 100, 2 s")[1].splitlines()[1:]
    assert [row.split()[0] for row in table[1:4]] == ["baseline", "nobreak", "no_mix"]      # the best variant first
    assert "+20.0 %" in table[2] and "10.00" in table[2] and "-6.00" in table[2]            # 60 % of 1000 ms / 60
    assert "+4.0 %" in table[3] and "16.00" in table[1]                                      # 80 % of 1000 ms / 50

    del ran[:]
    monkeypatch.setattr(runkit, "nvenc_sessions", lambda: 1 if len(ran) == 1 else 0)         # a stream opens
    assert runkit.main(series) == 4
    out = capsys.readouterr().out
    assert [name for name, _ in ran] == ["baseline"]                                         # the series ended there
    assert "STOPPED at leg baseline_no_mix" in out and "variant " not in out                 # and no table


def test_gpu_sampler_file_whole_when_stopped(tmp_path, monkeypatch):
    # gpu.csv complete the moment the run ends (P 2026-12-19: `nvidia-smi -l 1 -f` buffered its file and terminate()
    # dropped it - a short leg's gpu.csv was empty): the header once, every answer's row, readable by perf_block.
    answers = []

    def ask(self, header):
        answers.append(header)
        head = "timestamp, clocks.current.graphics [MHz], clocks.current.memory [MHz], pstate, utilization.gpu [%]\r\n"
        return (head if header else "") + "2026/12/19 15:00:0%d.000, 1890 MHz, 6000 MHz, P0, 3%d %%\r\n" % (
            len(answers) % 10, len(answers) % 10)

    monkeypatch.setattr(runkit.GpuSampler, "ask", ask)
    path = tmp_path / "gpu.csv"
    sampler = runkit.GpuSampler("nvidia-smi", str(path), interval=0.01).start()
    import time
    deadline = time.monotonic() + 5
    while sampler.rows < 5 and time.monotonic() < deadline:
        time.sleep(0.01)
    sampler.stop()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("timestamp, clocks.current.graphics") and sum(l.startswith("timestamp") for l in lines) == 1
    assert len(lines) - 1 == sampler.rows >= 5 and answers[0] is True and not any(answers[1:])
    assert "\r" not in path.read_text(encoding="utf-8") and all(" MHz, " in l for l in lines[1:])


def test_cop2_count_from_the_lifted_text(tmp_path, capsys):
    assert not runkit.cop2_slow(0x4BE2306A) and not runkit.cop2_slow(0x4B01083D)     # vmul, vadday: FMACs, inline
    assert not runkit.cop2_slow(0x4BE1033C)                                           # vmove: Cop2Quick
    assert runkit.cop2_slow(0x4A2003BC) and runkit.cop2_slow(0x4A0003BD)             # vdiv, vsqrt: Cop2Slow
    game = _baseline_game(tmp_path)
    lifted = game / "src" / "lifted"
    lifted.mkdir(parents=True)
    (lifted / "a.cpp").write_text(
        "void F_00100000(lifted::Context& c) {\n"
        "    Cop2(c, 0x4BE2306Au);  /* vmul.xyzw $vf1, $vf6, $vf2 */\n"
        "    Cop2(c, 0x4A2003BCu);  /* vdiv $Q, $vf0w, $vf1x */\n"
        "    Cop2(c, 0x4A2003BCu);  /* vdiv $Q, $vf0w, $vf1x */\n"
        "    Cop2NoFlags(c, 0x4BE2306Au);  /* vmul.xyzw $vf1, $vf6, $vf2 */\n"
        "    MacroChain<0x4BE2306Aull, 0x4B01083Dull>(c);  /* vmul, vadday */\n"
        "}\n"
        "void F_00100040(lifted::Context& c) {\n"
        "    Cop2(c, 0x4BE1033Cu);  /* vmove.xyzw $vf1, $vf2 */\n"
        "    out(); Cop2Move(c, 0x48418800u, 1);  /* cfc2 */ in();\n"
        "}\n", encoding="utf-8")
    (lifted / "b.cpp").write_text(
        "void F_00100080(lifted::Context& c) {\n"
        "    lifted::Cop2(c, 0x4A2003BCu);  /* vdiv $Q, $vf0w, $vf1x */\n"
        "    Cop2(c, 0x4A0003BDu);  /* vsqrt $Q, $vf0x */\n"
        "}\n", encoding="utf-8")
    assert runkit.main(["--game", str(game), "baseline", "--cop2-count"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "COP2 slow path (lifted::Cop2Slow): 2 functions, 4 sites, 2 operations"
    assert out[1].split() == ["vdiv", "3", "sites", "in", "2", "functions"]
    assert out[2].split() == ["vsqrt", "1", "sites", "in", "1", "functions"]
    assert out[3] == "out of line, not Cop2Slow: cfc2 1 sites in 1 functions"
