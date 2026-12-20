import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import release_session as rs  # noqa: E402


def make_install(root: Path) -> Path:
    install = root / "build" / "release" / "v0.5.2" / "e2eA_target"
    (install / "data" / "logs").mkdir(parents=True)
    (install / "data" / "gow2.exe").write_bytes(b"MZ")
    (install / "gow2_launcher.exe").write_bytes(b"MZ")
    (install / "memcard").mkdir()
    (install / "memcard" / "player.ps2").write_bytes(b"the player's own save")
    (install / "pc_settings.ini").write_text("disc=D:/his/gow2.iso\nfullscreen=1\n")
    (install / "gpu_pipelines.txt").write_text("0x1\n")
    (install / "data" / "logs" / "old.log").write_text("old")
    return install


def make_game(root: Path) -> Path:
    (root / "game.json").write_text(json.dumps({"executable": "SCES_542.06"}))
    return root


def test_settings_keep_the_install_disc():
    text = rs.session_settings("disc=D:/his.iso\ndisc_ja=D:/ja.iso\nvsync=0\n", "disc=X\nvsync=1\nfullscreen=0\n", "h")
    assert text.splitlines() == ["# h", "disc=D:/his.iso", "disc_ja=D:/ja.iso", "vsync=1", "fullscreen=0"]


def test_prepare_and_restore(tmp_path):
    install = make_install(tmp_path)
    card = tmp_path / "card"
    card.mkdir()
    (card / "test.ps2").write_bytes(b"test save")
    settings = tmp_path / "his.ini"
    settings.write_text("fullscreen=0\n")
    rs.prepare(str(install), str(card), str(settings), "h")
    assert (install / "memcard" / "test.ps2").exists() and not (install / "memcard" / "player.ps2").exists()
    assert (install / "pc_settings.ini").read_text().splitlines() == ["# h", "disc=D:/his/gow2.iso", "fullscreen=0"]
    (install / "gpu_pipelines.txt").write_text("0x1\n0x2\n")            # the session grew the list
    with pytest.raises(SystemExit, match="--restore"):                   # a second session on top: refused
        rs.put_aside(str(install))
    assert sorted(rs.restore(str(install))) == ["gpu_pipelines.txt", "memcard", "pc_settings.ini"]
    assert (install / "memcard" / "player.ps2").read_bytes() == b"the player's own save"
    assert (install / "pc_settings.ini").read_text() == "disc=D:/his/gow2.iso\nfullscreen=1\n"
    assert (install / "gpu_pipelines.txt").read_text() == "0x1\n"
    assert not list(install.glob("*.keep")) and (card / "test.ps2").exists()
    assert rs.restore(str(install)) == []


def test_a_session_restores_even_when_the_game_fails(tmp_path, monkeypatch, capsys):
    root = make_game(tmp_path)
    install = make_install(root)
    card = tmp_path / "card"
    card.mkdir()
    settings = tmp_path / "his.ini"
    settings.write_text("fullscreen=0\n")
    started = {}

    class Game:
        def __init__(self, cmd, cwd, stdout, stderr):
            started.update(cmd=cmd, cwd=cwd, ini=(install / "pc_settings.ini").read_text())
            (install / "data" / "logs" / "new.log").write_text("the session's log")
            self.pid = 1

        def wait(self):
            return 3
    monkeypatch.setattr(rs.subprocess, "Popen", Game)
    assert rs.main(["--game", str(root), "v0.5.2", "--card", str(card), "--settings", str(settings)]) == 1
    assert started["cmd"] == [str(install / "data" / "gow2.exe")] and started["cwd"] == str(install / "data")
    assert "fullscreen=0" in started["ini"] and "disc=D:/his/gow2.iso" in started["ini"]
    out = next((root / "build" / "release_sessions").iterdir())
    assert (out / "new.log").exists() and not (out / "old.log").exists()
    assert "exit 3" in (out / "session.txt").read_text()
    assert (install / "memcard" / "player.ps2").exists() and not list(install.glob("*.keep"))
    assert "fullscreen=1" in (install / "pc_settings.ini").read_text()
    assert rs.game_exe(str(install)).endswith("gow2.exe")
