import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import storage_test as st  # noqa: E402


def setup(tmp_path):
    game = tmp_path / "g"
    game.mkdir()
    (game / "game.json").write_text(json.dumps({"executable": "SCES_531.33"}))
    (tmp_path / "save.txt").write_text("cross@100\n# a comment\nstart@200;cross@300\n")
    (tmp_path / "load.txt").write_text("cross@100\n")
    return game


def fake_game(calls, saves=True, hook=True):
    """A stand-in exe: writes BASLUS-1/save.dat on the card when it runs the save presses."""
    def run(game, folder, run_args, env, timeout, sample_gpu, cpus=None, with_game=True):
        card = run_args[run_args.index("--memcard") + 1]
        presses = [run_args[i + 1] for i, a in enumerate(run_args) if a == "--press"]
        calls.append((os.path.basename(folder), presses, dict(env), os.path.exists(os.path.join(folder, "pc_settings.ini")),
                      sorted(os.listdir(card)), "--frames" in run_args))
        log = ""
        code = 0
        if saves and "start@200" in presses:
            os.makedirs(os.path.join(card, "BASLUS-1"), exist_ok=True)
            data = b"x" * 100
            if hook and env.get("PS2HOST_SAVE_CRASH_TEST") == "BASLUS":
                data, code = data[:50], 86
                log = "save crash test: killed mid-save of save.dat after 50 bytes\n"
            with open(os.path.join(card, "BASLUS-1", "save.dat"), "wb") as handle:
                handle.write(data)
        with open(os.path.join(folder, "run.log"), "w") as handle:
            handle.write(log)
        return code
    return run


def run(tmp_path, monkeypatch, **kw):
    game = setup(tmp_path)
    calls = []
    monkeypatch.setattr(st.runkit, "run_exe", fake_game(calls, **kw))
    code = st.main(["--game", str(game), "--save", str(tmp_path / "save.txt"), "--load", str(tmp_path / "load.txt"),
                    "--crash", "BASLUS", "--save-frames", "900", "--load-frames", "600"])
    return code, calls


def test_all_parts_pass(tmp_path, monkeypatch, capsys):
    code, calls = run(tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert code == 0, out
    assert [c[0] for c in calls] == ["storage_save", "storage_crash", "storage_reload", "storage_clean"]
    save, crash, reload, clean = calls
    assert save[1] == ["cross@100", "start@200", "cross@300"] and save[4] == []     # an empty card to start
    assert crash[2] == {"PS2HOST_SAVE_CRASH_TEST": "BASLUS"} and not save[2]
    assert reload[4] == ["BASLUS-1"] and reload[1] == ["cross@100"] and reload[5]  # the cut card, pictures
    assert clean[3] is False and reload[3] is True                                 # clean: no pc_settings.ini
    assert "save   PASS" in out and "BASLUS-1/save.dat" in out and "crash  PASS  save crash test:" in out
    cut = Path(tmp_path / "g" / "build" / "runs" / "storage_crash" / "memcard" / "BASLUS-1" / "save.dat")
    good = Path(tmp_path / "g" / "build" / "runs" / "storage_save" / "memcard" / "BASLUS-1" / "save.dat")
    assert cut.stat().st_size == 50 and good.stat().st_size == 100


def test_no_save_and_no_hook_fail(tmp_path, monkeypatch, capsys):
    code, _calls = run(tmp_path, monkeypatch, saves=False)
    out = capsys.readouterr().out
    assert code == 1 and "save   FAIL" in out and "did not save" in out and "crash  FAIL" in out
    (tmp_path / "b").mkdir()
    code, _calls = run(tmp_path / "b", monkeypatch, hook=False)
    out = capsys.readouterr().out
    assert code == 1 and "save   PASS" in out and "crash  FAIL" in out and "without the hook" in out


def test_card_state_and_presses(tmp_path):
    (tmp_path / "c" / "d").mkdir(parents=True)
    (tmp_path / "c" / "d" / "f").write_bytes(b"1")
    assert list(st.card_state(str(tmp_path / "c"))) == ["d/f"]
    (tmp_path / "p.txt").write_text("a@1;b@2\n\n#x\nc@3\n")
    assert st.read_presses(str(tmp_path / "p.txt")) == ["a@1", "b@2", "c@3"]
