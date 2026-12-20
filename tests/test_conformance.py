import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import conformance  # noqa: E402
import release_files  # noqa: E402

BLOCK = {
    "name": "T Recompiled", "repo": "o/t", "short": "t", "appimage": "T-x86_64.AppImage", "title": "T",
    "disc_id": "SLUS_000.01", "inputs": [{"id": "game"}],
    "linux": {"game": "T", "disc": "T (USA)", "title": "T - PC port", "desktop_name": "T", "desktop_comment": "c"},
}


def launcher(settings):
    return {"settings": settings}


def test_toolkit_lines_as_the_table():
    good = [json.loads(json.dumps(release_files.ENGINE_SETTINGS[i])) for i in ("vsync", "aspect")]
    good[1]["help"] = "The port's own words."                    # words are the port's
    good.append({"id": "frame_rate", "choices": [], "defaults": {}})  # a port's own line: not checked
    state, _ = conformance.r56_toolkit_lines(None, {"launcher": launcher(good)}, {})
    assert state == "OK"
    bad = json.loads(json.dumps(good))
    bad[0]["defaults"] = {"vsync": "off"}                         # a toolkit default changed by hand
    state, detail = conformance.r56_toolkit_lines(None, {"launcher": launcher(bad)}, {})
    assert state == "DEVIATION" and "vsync defaults" in detail
    assert conformance.r56_toolkit_lines(None, {}, {})[0] == "NOT RUN"


def dump(lines):
    return conformance.Dump([l + "\n" for l in lines])


def test_pre_check_video_mode():
    d = dump(["[host] kernel SetGsCrt (0x02) a0=0x00000001 a1=0x00000003 a2=0x00000000 a3=0x00000000",
              "[host] 60 Hz"])
    state, detail = conformance.r_pal_video(d, {}, {})
    assert state == "OK" and "mode 0x3 (PAL)" in detail and "host 60 Hz" in detail
    assert conformance.r_pal_video(dump(["[host] 60 Hz"]), {}, {})[0] == "NOT RUN"


def test_pre_check_language():
    reads = ["[host] kernel GetOsdConfigParam (0x4B) a0=0x01FFFCE0", "    75  GetOsdConfigParam        x4"]
    state, detail = conformance.r_pal_language(dump(reads), {}, {})
    assert state == "DEVIATION" and "x4" in detail
    declared = dump(reads + ["[conformance] declare languages = en,fr,de"])
    assert conformance.r_pal_language(declared, {}, {})[0] == "OK"
    assert conformance.r_pal_language(dump(["[host] 60 Hz"]), {}, {})[0] == "OK"


def test_generated_files_current(tmp_path):
    for name, text in release_files.files(BLOCK).items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    s = {"release_block": BLOCK, "release_folder": str(tmp_path)}
    assert conformance.r56_generated(None, s, {})[0] == "OK"
    (tmp_path / "linux.sh").write_text('LAUNCHER_GAME="old"\n', encoding="utf-8")
    state, detail = conformance.r56_generated(None, s, {})
    assert state == "DEVIATION" and "linux.sh" in detail
    assert conformance.r56_generated(None, {"release_block": None}, {})[0] == "NOT RUN"
    assert conformance.r56_generated(None, {"release_block": {"error": "x"}}, {})[0] == "DEVIATION"
