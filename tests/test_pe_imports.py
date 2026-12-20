import io
import struct
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pe_imports as pi  # noqa: E402

SECT_RVA = 0x1000
SECT_RAW = 0x200
BASE = 0x140000000


def pe(dlls=(), delay=(), plus=True, delay_va=False) -> bytes:
    """A minimal PE32+ (or PE32) image: one section holding an import directory for `dlls` and a delay-load
    directory for `delay` (delay_va: the old form with virtual addresses)."""
    base = BASE if plus else 0x400000
    imp_size = 20 * (len(dlls) + 1)
    dly_size = 32 * (len(delay) + 1)
    names_at = imp_size + dly_size
    strings, where = b"", {}
    for n in list(dlls) + list(delay):
        where[n] = SECT_RVA + names_at + len(strings)
        strings += n.encode("ascii") + b"\0"
    imp = b"".join(struct.pack("<IIIII", 0, 0, 0, where[n], 0) for n in dlls) + bytes(20)
    dly = b""
    for n in delay:
        dly += struct.pack("<IIIIIIII", 0 if delay_va else 1, (where[n] + base if delay_va else where[n]) & 0xFFFFFFFF,
                           0, 0, 0, 0, 0, 0)
    dly += bytes(32)
    body = imp + dly + strings
    body += bytes(-len(body) % 0x200)

    dirs = [(0, 0)] * 16
    if dlls:
        dirs[1] = (SECT_RVA, imp_size)
    if delay:
        dirs[13] = (SECT_RVA + imp_size, dly_size)
    opt = bytearray(112 if plus else 96)
    struct.pack_into("<H", opt, 0, 0x20B if plus else 0x10B)
    if plus:
        struct.pack_into("<Q", opt, 24, base)
    else:
        struct.pack_into("<I", opt, 28, base)
    struct.pack_into("<II", opt, 32, 0x1000, 0x200)             # section / file alignment
    struct.pack_into("<II", opt, 56, 0x2000 + len(body), 0x200)  # size of image / of headers
    struct.pack_into("<I", opt, 108 if plus else 92, 16)
    opt += b"".join(struct.pack("<II", *d) for d in dirs)

    dos = bytearray(64)
    dos[:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 64)
    coff = struct.pack("<HHIIIHH", 0x8664 if plus else 0x14C, 1, 0, 0, 0, len(opt), 0x2022)
    sect = struct.pack("<8sIIIIIIHHI", b".idata", len(body), SECT_RVA, len(body), SECT_RAW, 0, 0, 0, 0, 0xC0000040)
    head = bytes(dos) + b"PE\0\0" + coff + bytes(opt) + sect
    return head + bytes(SECT_RAW - len(head)) + body


def zipped(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_import_names_pe32_plus():
    assert pi.imports(pe(["KERNEL32.dll", "USER32.dll"])) == ["KERNEL32.dll", "USER32.dll"]


def test_import_names_pe32():
    assert pi.imports(pe(["kernel32.dll", "d3d9.dll"], plus=False)) == ["kernel32.dll", "d3d9.dll"]


def test_delay_load_names_follow_the_imports():
    assert pi.imports(pe(["KERNEL32.dll"], delay=["dbghelp.dll"])) == ["KERNEL32.dll", "dbghelp.dll"]


def test_delay_load_alone_and_old_form_with_virtual_addresses():
    assert pi.imports(pe(delay=["vulkan-1.dll"])) == ["vulkan-1.dll"]
    assert pi.imports(pe(delay=["WINMM.dll"], delay_va=True)) == ["WINMM.dll"]
    assert pi.imports(pe(delay=["WINMM.dll"], delay_va=True, plus=False)) == ["WINMM.dll"]


def test_a_name_in_both_tables_is_listed_once():
    assert pi.imports(pe(["USER32.dll"], delay=["user32.dll"])) == ["USER32.dll"]


def test_no_imports():
    assert pi.imports(pe()) == []


@pytest.mark.parametrize("data", [b"", b"PK\x03\x04" + bytes(100), b"MZ" + bytes(100), b"MZ" + bytes(58) +
                                  struct.pack("<I", 0x7FFFFFF0) + bytes(64), pe(["a.dll"])[:0x90]])
def test_not_a_pe_raises(data):
    with pytest.raises(ValueError):
        pi.imports(data)


def test_system_api_set_and_shipped_are_ok():
    entries = {
        "data/game.exe": pe(["KERNEL32.dll", "api-ms-win-crt-runtime-l1-1-0.dll",
                             "ext-ms-win-ntuser-uicontext-ext-l1-1-0.dll", "SDL3.DLL", "WINSPOOL.DRV",
                             "d3dcompiler_47.dll", "XINPUT9_1_0.dll"]),
        "data/SDL3.dll": pe(["kernel32.dll", "USER32.dll"]),
        "data/tools/bin/libc++.dll": pe(["ucrtbase.dll", "libunwind.dll"]),
        "data/tools/bin/LIBUNWIND.DLL": pe(["ntdll.dll"]),
        "b.zip!bin/clang.exe": pe(["libc++.dll"]),
        "b.zip!bin/libc++.dll": pe(["kernel32.dll"]),
    }
    assert pi.check(entries) == []


def test_shipped_means_in_the_binarys_own_folder():
    # the game's exe importing libc++.dll: the compiler bundle's copy elsewhere does not serve it (Windows loads
    # from the exe's folder or System32)
    found = pi.check({
        "data/game.exe": pe(["kernel32.dll", "libc++.dll"]),
        "data/tools/bin/libc++.dll": pe(["kernel32.dll"]),
        "b.zip!bin/libc++.dll": pe(["kernel32.dll"]),
    })
    assert found == [("FAIL", "data/game.exe", "imports libc++.dll, not part of Windows and not shipped")]
    assert pi.folder_of("a.zip!bin/x.dll") == "a.zip!bin" and pi.folder_of("x.exe") == ""
    assert pi.folder_of("L.exe!python/python.exe") == "l.exe!python"


def test_runtime_not_shipped_fails():
    found = pi.check({"game.exe": pe(["KERNEL32.dll", "MSVCP140.dll", "VCRUNTIME140_1.dll"]),
                      "plugin.dll": pe(["D3DX9_43.dll", "d3dcompiler_43.dll"], delay=["libc++.dll"])})
    assert found == [
        ("FAIL", "game.exe", "imports MSVCP140.dll, not part of Windows and not shipped"),
        ("FAIL", "game.exe", "imports VCRUNTIME140_1.dll, not part of Windows and not shipped"),
        ("FAIL", "plugin.dll", "imports D3DX9_43.dll, not part of Windows and not shipped"),
        ("FAIL", "plugin.dll", "imports d3dcompiler_43.dll, not part of Windows and not shipped"),
        ("FAIL", "plugin.dll", "imports libc++.dll, not part of Windows and not shipped"),
    ]


def test_unknown_dll_fails():
    assert pi.check({"a.exe": pe(["foo.dll"])}) == [("FAIL", "a.exe", "imports foo.dll, not part of Windows and not shipped")]


@pytest.mark.parametrize("dll", ["msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "d3dx9_43.dll",
                                 "d3dcompiler_46.dll", "libc++.dll", "libunwind.dll", "libwinpthread-1.dll",
                                 "libgcc_s_seh-1.dll", "libstdc++-6.dll", "xinput1_3.dll"])
def test_runtimes_are_never_system(dll):
    assert pi.not_windows(dll) and dll not in pi.SYSTEM
    assert [level for level, _, _ in pi.check({"a.exe": pe([dll])})] == ["FAIL"]


def test_names_windows_has_are_not_caught_by_the_runtime_patterns():
    for dll in ("d3dcompiler_47.dll", "msvcrt.dll", "msvcp_win.dll", "xinput1_4.dll", "xinput9_1_0.dll", "xaudio2_9.dll"):
        assert not pi.not_windows(dll) and dll in pi.SYSTEM, dll


def test_vulkan_is_a_note_unless_shipped():
    found = pi.check({"game.exe": pe(["VULKAN-1.dll"])})
    assert [(level, path) for level, path, _ in found] == [("NOTE", "game.exe")]
    assert "VULKAN-1.dll" in found[0][2]
    assert pi.check({"game.exe": pe(["vulkan-1.dll"]), "vulkan-1.dll": pe(["kernel32.dll"])}) == []


def test_a_binary_that_is_no_pe_is_a_note():
    assert [(level, path) for level, path, _ in pi.check({"odd.dll": b"not a dll"})] == [("NOTE", "odd.dll")]


def test_entries_from_a_folder(tmp_path):
    (tmp_path / "data" / "tools").mkdir(parents=True)
    (tmp_path / "x_launcher.exe").write_bytes(pe(["kernel32.dll"]))
    (tmp_path / "data" / "x.exe").write_bytes(pe(["SDL3.dll"]))
    (tmp_path / "data" / "SDL3.dll").write_bytes(pe(["user32.dll"]))
    (tmp_path / "data" / "readme.txt").write_bytes(b"MZ")
    (tmp_path / "data" / "tools" / "kit.zip").write_bytes(zipped({"bin/ld.exe": pe(["libc++.dll"])}))
    entries = pi.entries_from(str(tmp_path))
    assert sorted(entries) == ["data/SDL3.dll", "data/tools/kit.zip!bin/ld.exe", "data/x.exe", "x_launcher.exe"]
    assert pi.check(entries) == [("FAIL", "data/tools/kit.zip!bin/ld.exe",
                                  "imports libc++.dll, not part of Windows and not shipped")]


def test_entries_from_a_zip(tmp_path):
    z = tmp_path / "release.zip"
    z.write_bytes(zipped({"x/x_launcher.exe": pe(["kernel32.dll"]), "x/notes.txt": b"hi", "x/lib/": b"",
                          "x/lib/A.DLL": pe(["ntdll.dll"])}))
    assert sorted(pi.entries_from(str(z))) == ["x/lib/A.DLL", "x/x_launcher.exe"]


def test_entries_from_an_exe_with_an_appended_zip_and_a_nested_zip(tmp_path):
    nested = zipped({"bin/clang.exe": pe(["libc++.dll", "KERNEL32.dll"]), "bin/libc++.dll": pe(["libunwind.dll"]),
                     "share/doc.txt": b"x"})
    payload = zipped({"data/game.dll": pe(["SDL3.dll", "vulkan-1.dll"]), "data/SDL3.dll": pe(["GDI32.dll"]),
                      "bundle/llvm-mingw.zip": nested, "readme.txt": b"x"})
    launcher = pe(["KERNEL32.dll", "COMCTL32.dll"])
    exe = tmp_path / "x_launcher.exe"
    exe.write_bytes(launcher + payload)
    entries = pi.entries_from(str(exe))
    assert sorted(entries) == ["bundle/llvm-mingw.zip!bin/clang.exe", "bundle/llvm-mingw.zip!bin/libc++.dll",
                               "data/SDL3.dll", "data/game.dll", "x_launcher.exe"]
    assert pi.imports(entries["x_launcher.exe"]) == ["KERNEL32.dll", "COMCTL32.dll"]
    assert pi.imports(entries["bundle/llvm-mingw.zip!bin/clang.exe"]) == ["libc++.dll", "KERNEL32.dll"]
    found = pi.check(entries)
    assert [(level, path) for level, path, _ in found] == [
        ("FAIL", "bundle/llvm-mingw.zip!bin/libc++.dll"),       # libunwind.dll: nowhere in the release
        ("NOTE", "data/game.dll"),                              # vulkan-1.dll
    ]


def test_entries_from_a_plain_exe_and_from_something_else(tmp_path):
    exe = tmp_path / "plain.exe"
    exe.write_bytes(pe(["kernel32.dll"]))
    assert list(pi.entries_from(str(exe))) == ["plain.exe"]
    other = tmp_path / "notes.txt"
    other.write_bytes(b"hello")
    with pytest.raises(ValueError):
        pi.entries_from(str(other))


def test_cli(tmp_path, capsys):
    (tmp_path / "a.exe").write_bytes(pe(["kernel32.dll", "vulkan-1.dll"]))
    assert pi.main([str(tmp_path), "--all"]) == 0
    out = capsys.readouterr().out
    assert "a.exe: kernel32.dll, vulkan-1.dll" in out
    assert out.splitlines()[-1] == "1 binaries, 0 FAIL, 1 NOTE"
    (tmp_path / "b.dll").write_bytes(pe(["msvcp140.dll"]))
    assert pi.main([str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "FAIL  b.dll: imports msvcp140.dll, not part of Windows and not shipped" in out
    assert out.splitlines()[-1] == "2 binaries, 1 FAIL, 1 NOTE"
