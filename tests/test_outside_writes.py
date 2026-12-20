import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import outside_writes as ow  # noqa: E402


def test_new_changed_and_left_in_temp(tmp_path):
    root, skip, catch = tmp_path / "appdata", tmp_path / "appdata" / "Temp", tmp_path / "catch"
    for d in (root / "Old", skip, catch):
        d.mkdir(parents=True)
    (root / "Old" / "kept.txt").write_text("a")
    (root / "Old" / "touched.txt").write_text("a")
    before = ow.snapshot([str(root)], [str(skip)])
    began = time.time()
    time.sleep(0.05)
    (root / "Game").mkdir()                                   # a new folder
    (root / "Old" / "touched.txt").write_text("b")            # a changed file
    os.utime(root / "Old" / "touched.txt", (began + 5, began + 5))
    (skip / "ignored.tmp").write_text("x")                    # the real TEMP: replaced by the catch, not watched
    (catch / "left.tmp").write_text("x")                      # left in the catch
    after = ow.snapshot([str(root)], [str(skip)])
    hits = ow.compare(before, after, began, set(), {"HKCU\\Software\\NewKey"}, str(catch))
    kinds = sorted(h.split()[0] for h in hits)
    assert kinds == ["changed", "new", "registry", "temp"], hits
    assert not any("ignored.tmp" in h or "kept.txt" in h for h in hits)


def test_driver_caches_are_info():
    hits = ["new      C:\\Users\\x\\AppData\\Local\\NVIDIA\\DXCache\\a.bin",
            "new      /home/x/.cache/mesa_shader_cache/index",
            "new      C:\\Users\\x\\AppData\\Roaming\\Game\\settings.ini"]
    counted, info = ow.split_driver(hits)
    assert counted == [hits[2]] and len(info) == 2


def test_roots_exist():
    assert ow.roots() and all(os.path.isdir(r) for r in ow.roots())
