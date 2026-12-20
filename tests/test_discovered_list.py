"""The run-time discovered list as a tracked per-game input (consolidation A.24): port/discovered.txt, never a build
output; an old build/port/ list read and adopted; the player package carries it."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import player_package  # noqa: E402
import port  # noqa: E402
from ps2decomp import game as game_config  # noqa: E402


def make_game(tmp_path, name="g", tracked=None, legacy=None):
    root = tmp_path / name
    root.mkdir()
    (root / "game.json").write_text(json.dumps({"executable": "SLUS_000.01"}))
    if tracked is not None:
        (root / "port").mkdir()
        (root / "port" / "discovered.txt").write_text(tracked)
    if legacy is not None:
        (root / "build" / "port").mkdir(parents=True)
        (root / "build" / "port" / "discovered.txt").write_text(legacy)
    return game_config.load(str(root))


def test_the_list_is_tracked_not_built(tmp_path):
    game = make_game(tmp_path)
    assert os.path.relpath(port.discoveries_path(game), game.directory) == os.path.join("port", "discovered.txt")
    assert port.game_discovered_pairs(game) == set()


def test_an_old_build_list_is_read_and_said(tmp_path, capsys):
    game = make_game(tmp_path, tracked="0x80076000 0x002DCC10\n",
                     legacy="0x80076000 0x002DCC10\n0x00286440 0x00286440\n")
    assert port.game_discovered_pairs(game) == {(0x80076000, 0x002DCC10), (0x00286440, 0x00286440)}
    assert "1 discovered address(es) only in" in capsys.readouterr().out


def test_adopted_once_without_doubling(tmp_path):
    game = make_game(tmp_path, tracked="0x80076000 0x002DCC10\n",
                     legacy="0x80076000 0x002DCC10\n0x00286440 0x00286440\n0x00286440 0x00286440\n")
    assert port.adopt_legacy_discoveries(game)
    assert not port.adopt_legacy_discoveries(game), "nothing new the second time"
    assert Path(port.discoveries_path(game)).read_text().split() == [
        "0x80076000", "0x002DCC10", "0x00286440", "0x00286440"]
    fresh = make_game(tmp_path, "fresh", legacy="0x00100000 0x00100000\n")      # no tracked list yet
    assert port.adopt_legacy_discoveries(fresh) and Path(port.discoveries_path(fresh)).exists()
    assert not port.adopt_legacy_discoveries(make_game(tmp_path, "none"))


def test_the_package_carries_it(tmp_path):
    game = make_game(tmp_path, tracked="0x80076000 0x002DCC10\n", legacy="0x00286440 0x00286440\n")
    out = tmp_path / "package" / "game"
    assert player_package.write_discovered(game, str(out)) == 2
    assert (out / "port" / "discovered.txt").read_text() == "0x00286440 0x00286440\n0x80076000 0x002DCC10\n"
    assert player_package.write_discovered(make_game(tmp_path, "empty"), str(tmp_path / "p2")) == 0
    assert not (tmp_path / "p2").exists()
