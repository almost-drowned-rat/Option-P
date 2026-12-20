import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import versions as vs  # noqa: E402


def game(root: Path, folder, title, exe, iso=None, elf=True):
    d = root / folder
    (d / "extracted").mkdir(parents=True)
    data = {"title": title, "executable": exe}
    if iso:
        data["iso"] = iso
    (d / "game.json").write_text(json.dumps(data))
    if elf:
        (d / "extracted" / exe).write_bytes(b"\x7fELF" + exe.encode())


def test_two_versions_good(tmp_path):
    game(tmp_path, "zoe", "Zone of the Enders", "SLES_501.11", iso="../zoe_eu.iso")
    game(tmp_path, "zoe_us", "Zone of the Enders", "SLUS_201.48", iso="../zoe_us.iso")
    (tmp_path / "zoe_eu.iso").write_bytes(b"")
    (tmp_path / "zoe_us.iso").write_bytes(b"")
    discs = {"zoe_eu.iso": ("SLES_501.11", "PAL"), "zoe_us.iso": ("SLUS_201.48", None)}
    titles = vs.load_versions(str(tmp_path))
    found = vs.check(titles["Zone of the Enders"], read_disc=lambda p: discs[Path(p).name])
    assert found == []
    v = {x["folder"]: x for x in titles["Zone of the Enders"]}
    assert (v["zoe"]["region"], v["zoe"]["mode"]) == ("EU", "PAL") and v["zoe_us"]["region"] == "US"
    assert len(v["zoe"]["sha256"]) == 64 and v["zoe"]["sha256"] != v["zoe_us"]["sha256"]


def test_failures(tmp_path):
    game(tmp_path, "a", "T", "SLUS_200.01", iso="../a.iso")
    game(tmp_path, "b", "T", "SLUS_200.01", elf=False)
    game(tmp_path, "c", "T", "XXXX_123.45", iso="../c.chd")
    (tmp_path / "a.iso").write_bytes(b"")
    (tmp_path / "c.chd").write_bytes(b"")
    found = vs.check(vs.load_versions(str(tmp_path))["T"], read_disc=lambda p: ("SLES_999.99", "PAL"))
    text = [(lvl, t.split()[0]) for lvl, _, t in found]
    assert ("FAIL", "V1") in text and ("FAIL", "V3") in text and ("NOTE", "V4") in text
    assert text.count(("FAIL", "V2")) == 2                # another executable, and PAL on a US serial
    assert ("NOTE", "V2") in text                         # b: no disc; c: a .chd


def test_overlays_are_not_versions(tmp_path):
    game(tmp_path, "base", "T", "SLUS_200.01")
    d = tmp_path / "stage"
    d.mkdir()
    (d / "game.json").write_text(json.dumps({"title": "T", "executable": "STAGE.ELF", "overlay": "../base"}))
    assert [v["folder"] for v in vs.load_versions(str(tmp_path))["T"]] == ["base"]
