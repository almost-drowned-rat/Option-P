import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import release_layout as rl  # noqa: E402


def make(root: Path, files: dict):
    for rel, data in files.items():
        p = root / rel
        if rel.endswith("/"):
            p.mkdir(parents=True, exist_ok=True)
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


GOOD = {"gow2_launcher.exe": b"MZ..", "recomplauncher.json": b"{}", "pc_settings.ini": b"",
        "data/gow2.exe": b"MZ..", "data/tools/clang.exe": b"MZ..", "data/logs/": b"", "game/disc/": b"",
        "memcard/": b"", "textures/": b""}


def levels(found):
    return [level for level, _ in found]


def test_installed_good(tmp_path):
    make(tmp_path, GOOD)
    tree = rl.Tree(str(tmp_path))
    assert rl.short_name(type("A", (), {"short": None, "game": None})(), tree) == "gow2"
    assert rl.check(tree, "gow2") == []


def test_old_layout_fails(tmp_path):
    make(tmp_path, {"ZOE.exe": b"MZ..", "zoe_us.exe": b"MZ..", "data/": b"", "pc_settings.ini": b""})
    found = rl.check(rl.Tree(str(tmp_path)), "zoe")
    text = " ".join(t for _, t in found)
    assert levels(found).count("FAIL") == 6
    assert "no zoe_launcher" in text and "ZOE.exe on top" in text and "data/zoe(.exe) missing" in text


def test_executable_by_content_and_notes(tmp_path):
    make(tmp_path, dict(GOOD, **{"run_me": b"\x7fELF", "notes.txt": b"x", "extra/": b"", "data/helper.exe": b"MZ"}))
    found = rl.check(rl.Tree(str(tmp_path)), "gow2")
    assert ("FAIL", "run_me on top is executable: only gow2_launcher may be (R54)") in found
    assert levels(found).count("NOTE") == 3          # notes.txt, extra/, data/helper.exe


def test_zip_package_with_a_folder(tmp_path):
    z = tmp_path / "pkg.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("ZoE/zoe_launcher.exe", b"MZ..")
        zf.writestr("ZoE/recomplauncher.json", b"{}")
    tree = rl.Tree(str(z))
    assert tree.top() == ["recomplauncher.json", "zoe_launcher.exe"]
    assert rl.check(tree, "zoe") == []


def test_short_name_rules(tmp_path):
    make(tmp_path, {"GoW2_launcher.exe": b"MZ"})
    found = rl.check(rl.Tree(str(tmp_path)), "GoW2")
    assert any("lower case" in t for _, t in found)
