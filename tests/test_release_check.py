import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import release_check as rc  # noqa: E402


def levels(findings):
    return [level for level, _text in findings]


def test_assets():
    releases = [{"tag_name": "v0.5.2", "assets": [{"name": "GoW2-windows-x86_64.zip"}, {"name": "SHA256SUMS"},
                                                  {"name": "GoW2-x86_64.AppImage"}]},
                {"tag_name": "v0.5.1", "assets": []}]
    assert rc.check_assets(releases, "v0.5.2") == []
    releases[0]["assets"].append({"name": "gow2_launcher.exe"})
    releases[1]["assets"] = [{"name": "old.zip"}]
    found = rc.check_assets(releases + [{"tag_name": "v0.5.2", "assets": [{"name": "a.zip"}]}], "v0.5.2")
    text = " ".join(t for _l, t in found)
    assert levels(found).count("FAIL") == 3 and "R55" in text and "R57" in text and "one release per version" in text
    assert rc.check_assets(releases, "v9.9.9") == [("FAIL", "no release tagged v9.9.9")]


def test_notes():
    good = "Version 0.5.2\n- The US disc and the European one.\nI fixed the save menu.\n[Android](https://x/android)\n"
    assert rc.check_notes(good, "v0.5.2", android=True) == []
    bad = ("We fixed our menus.\nAI disclosure: AI assistance yes (Claude Code by Anthropic).\n"
           "Saves will come soon.\nSince 0.5.1 the menu ...\n")
    found = rc.check_notes(bad, "v0.5.2", android=True)
    text = " ".join(t for _l, t in found)
    assert levels(found).count("FAIL") == 3 and "first person plural (We)" in text and "AI disclosure" in text
    assert "a promise?" in text and "another version (0.5.1)" in text and "Android line" in text


def test_scrub():
    diff = ("+++ b/tools/run.ps1\n+$x = 'D:\\MyFiles\\projects\\gow2'\n+ok line\n-removed D:\\MyFiles\n"
            "+++ b/CLAUDE.md\n+notes\n+++ b/docs/a.md\n+Agent P2 measured it; mail me@example.com\n"
            "+author 1+x@users.noreply.github.com\n")
    found = rc.check_diff(diff)
    text = " ".join(t for _l, t in found)
    assert levels(found) == ["FAIL"] * 4
    assert "private path" in text and "CLAUDE.md: an internal file" in text and "agent name" in text
    assert "e-mail" in text and "noreply" not in text


def make_install(root: Path, version="0.5.2", started=True, web=False) -> Path:
    (root / "data" / "logs").mkdir(parents=True)
    (root / "data" / "logs" / "gow2.log").write_text("[port] God of War II, version %s\n" % version)
    (root / "data" / "launcher.log").write_text("release v0.5.2\n" + ("started D:/x/data/gow2.exe\n" if started else "")
                                                + ("fetching https://example.com/x.zip\n" if web else ""))
    return root


def test_install(tmp_path):
    assert rc.check_install(str(make_install(tmp_path / "a")), "v0.5.2") == []
    found = rc.check_install(str(make_install(tmp_path / "b", "0.5.2-dirty", started=False, web=True)), "v0.5.2")
    text = " ".join(t for _l, t in found)
    assert levels(found) == ["FAIL"] * 3 and "R60" in text and "R61" in text and "R62" in text
    found = rc.check_install(str(make_install(tmp_path / "c", "0.5.1")), "v0.5.2")
    assert found == [("FAIL", "gow2.log: version 0.5.1, not v0.5.2")]
    (tmp_path / "d" / "data").mkdir(parents=True)
    assert len(rc.check_install(str(tmp_path / "d"), "v0.5.2")) == 2


def payload(tmp_path: Path, licences=True, python_licence=True, bundle_licence=True, empty=False) -> str:
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("llvm/bin/clang.exe", b"MZ")
        if bundle_licence:
            z.writestr("llvm/LICENSE.TXT", b"Apache")
    path = tmp_path / "launcher.exe"
    with open(path, "wb") as handle:
        handle.write(b"MZ launcher stub")
    with zipfile.ZipFile(path, "a") as z:                      # the payload appended to the exe
        if licences:
            z.writestr("LICENSES/miniz-MIT.txt", b"" if empty else b"MIT")
            z.writestr("LICENSES/SDL3-zlib.txt", b"zlib")
        z.writestr("python/python.exe", b"MZ")
        if python_licence:
            z.writestr("python/LICENSE.txt", b"PSF")
        z.writestr("bundle/llvm-mingw.zip", inner.getvalue())
    return str(path)


def test_licences(tmp_path):
    for sub in "abc":
        (tmp_path / sub).mkdir()
    assert rc.check_licences(rc.Payload(payload(tmp_path / "a"))) == []
    found = rc.check_licences(rc.Payload(payload(tmp_path / "b", python_licence=False, bundle_licence=False,
                                                 empty=True)))
    text = " ".join(t for _l, t in found)
    assert levels(found) == ["FAIL"] * 3 and "empty" in text and "python/" in text and "bundle/llvm-mingw.zip" in text
    assert rc.check_licences(rc.Payload(payload(tmp_path / "c", licences=False)))[0][0] == "FAIL"


def test_launcher_lint(tmp_path):
    (tmp_path / "ok.c").write_text('/* the system (3: Unix) */\nint dir; // system(x) in a comment\n'
                                   'SDL_InitSubSystem(SDL_INIT_VIDEO);\nconst char* s = "tar is a word";\n')
    assert rc.check_launcher(str(tmp_path)) == []
    (tmp_path / "bad.c").write_text('run("C:\\\\Windows\\\\System32\\\\curl.exe -L url");\n'
                                    'if (!InternetGetConnectedState(&f, 0)) return;\nsystem("dir");\n')
    found = rc.check_launcher(str(tmp_path))
    assert [t.split(" (")[1].split(")")[0] for _l, t in found] == ["curl", "InternetGetConnectedState", "system"]


def test_main_reads_assets_from_a_file(tmp_path, capsys):
    path = tmp_path / "r.json"
    path.write_text(json.dumps([{"tag_name": "v1.0.0", "assets": [{"name": "a.zip"}]}]))
    assert rc.main(["assets", "--json", str(path), "--version", "v1.0.0"]) == 0
    assert "0 FAIL, 0 NOTE" in capsys.readouterr().out
