import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import release_files as rf  # noqa: E402

BLOCK = {
    "name": "Test Game Recompiled", "repo": "owner/test", "short": "tg", "appimage": "TG-x86_64.AppImage",
    "title": "Test Game", "disc_id": "SLUS_000.01",
    "inputs": [{"id": "game", "label": "disc", "formats": [{"type": "file", "extensions": ["iso"]}],
                "check": {"iso9660": "SLUS_000.01"}}],
    "linux": {"game": "Test Game", "disc": "Test Game (USA)", "title": "Test Game - PC port",
              "desktop_name": "Test Game", "desktop_comment": "built from your disc", "extra_disc": "JP disc"},
}


def test_engine_settings_follow_the_rules():
    # only V-Sync on; texture filtering auto; windowed; no GPU BLENDING; every default is one of the choices' values
    for sid, entry in rf.ENGINE_SETTINGS.items():
        assert "blending" not in json.dumps(entry).lower()
        for key, value in entry.get("defaults", {}).items():
            assert any(c["set"].get(key) == value for c in entry["choices"]), sid
            if value == "on":
                assert sid == "vsync", sid
    assert rf.ENGINE_SETTINGS["texture_filtering"]["defaults"] == {"texture_filtering": "auto"}
    assert rf.ENGINE_SETTINGS["display_mode"]["defaults"] == {"fullscreen": "off"}
    assert [c["label"] for c in rf.ENGINE_SETTINGS["display_mode"]["choices"]] == ["Windowed", "Borderless", "Fullscreen"]


def test_manifest_names_and_default_settings():
    m = rf.manifest(BLOCK)
    assert m["prepare"]["program"] == ["tg_launcher.exe", "TG-x86_64.AppImage", "tg_launcher"]
    assert m["start"]["program"] == m["prepare"]["program"]
    assert [s["id"] for s in m["settings"]] == rf.DEFAULT_SETTINGS
    assert m["inputs"] == BLOCK["inputs"]


def test_settings_words_override_and_port_lines():
    own = {"id": "frame_rate", "label": "Frame rate", "help": "x",
           "choices": [{"label": "60", "set": {"logic_hz": "60"}}], "defaults": {"logic_hz": "60"}}
    block = dict(BLOCK, settings=["display_mode", {"id": "aspect", "help": "Wide."}, own])
    s = rf.manifest(block)["settings"]
    assert [e["id"] for e in s] == ["display_mode", "aspect", "frame_rate"]
    assert s[1]["help"] == "Wide." and s[1]["choices"] == rf.ENGINE_SETTINGS["aspect"]["choices"]
    assert s[2] == own


@pytest.mark.parametrize("settings", [
    ["nope"],                                                   # no such toolkit setting
    [{"id": "vsync", "defaults": {"vsync": "off"}}],            # the toolkit's default is not the port's to change
    [dict(rf.ENGINE_SETTINGS["vsync"])],                        # a toolkit line copied whole
    ["vsync", "vsync"],                                         # twice
    [{"id": "gpu_blending", "label": "GPU blending", "choices": [{"label": "On", "set": {"gpu_blending": "on"}}]}],
])
def test_refused_settings(settings):
    with pytest.raises(rf.ReleaseError):
        rf.manifest(dict(BLOCK, settings=settings))


def test_linux_sh_variables_and_quoting():
    text = rf.linux_sh(dict(BLOCK, linux=dict(BLOCK["linux"], desktop_comment='say "hi" $HOME')))
    values = dict(l.split("=", 1) for l in text.splitlines() if l and not l.startswith("#"))
    assert values["LAUNCHER_GAME_EXE"] == '"tg"' and values["LAUNCHER_TAR_EXE"] == '"tg_launcher"'
    assert values["APPIMAGE_NAME"] == '"TG-x86_64.AppImage"'
    assert values["LAUNCHER_EXTRA_DISC"] == '"JP disc"'
    assert values["DESKTOP_COMMENT"] == '"say \\"hi\\" \\$HOME"'


def test_readme_known_issues():
    text = rf.readme(dict(BLOCK, known_issues=["One.", "Two."]))
    assert "Test Game - PC port" in text and "SLUS_000.01" in text and "@" not in text
    assert "* One.\n* Two." in text and "fill in" not in text
    assert "None known yet." in rf.readme(BLOCK)


def test_check_compares_content_not_layout():
    want = rf.files(BLOCK)
    assert rf._same("recomplauncher.json", json.dumps(json.loads(want["recomplauncher.json"])), want["recomplauncher.json"])
    assert rf._same("linux.sh", "# other comment\n" + want["linux.sh"], want["linux.sh"])
    assert not rf._same("linux.sh", want["linux.sh"].replace('"tg"', '"tg2"'), want["linux.sh"])
