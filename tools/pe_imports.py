#!/usr/bin/env python3
"""The DLLs a release's Windows binaries import (rule OC19), checked on a folder, a zip, or a launcher exe that
carries its payload as an appended zip - read only, Python's standard library alone.

Why: a third-party DLL shipped beside an exe imported D3DX9_43.dll, which is not part of Windows, so it never
loaded on a player's machine; and an llvm-mingw build can import libc++.dll / libunwind.dll without a word, which
load on the build machine only because llvm-mingw is on its PATH. So at release time the import table (and the
delay-load table) of every shipped or third-party .exe / .dll is read, and each imported DLL must be one of:
a Windows system DLL (SYSTEM), an API set (api-ms-win-*, ext-ms-win-*), or a file shipped in the binary's OWN
folder (case ignored) - where Windows looks: a libc++.dll in the compiler bundle does not serve the game's exe.

    python tools/pe_imports.py <folder | .zip | .exe> [--all]

A zip inside the release (bundle/llvm-mingw.zip) and an exe with a zip appended are opened too; their binaries are
named "outer.zip!inner/path". --all also prints every binary's import list.
Findings are FAIL (an import that is not part of Windows and not shipped) or NOTE (vulkan-1.dll, which the GPU
driver brings; a .exe / .dll that is not a PE image). The last line is "N binaries, F FAIL, M NOTE". Exit 1 on a FAIL.
"""
from __future__ import annotations

import argparse
import fnmatch
import io
import os
import shutil
import struct
import sys
import tempfile
import zipfile

BIN_EXT = (".exe", ".dll")
MAX_DEPTH = 4           # a zip in a zip in a zip ...: deep enough for a release, and a zip bomb stops here
MAX_DESCRIPTORS = 4096  # a damaged table does not run on for ever

# Windows 10/11 System32, the DLLs a game, a launcher or a tool imports. A name without a dot is <name>.dll.
SYSTEM = frozenset((n if "." in n else n + ".dll") for n in """
    kernel32 kernelbase kernel.appcore ntdll user32 win32u gdi32 gdi32full gdiplus advapi32 shell32 shlwapi shcore
    ole32 oleaut32 oleacc oledlg combase rpcrt4 sechost comdlg32 comctl32 uxtheme dwmapi imm32 msimg32 usp10
    ucrtbase msvcrt msvcp_win version winmm winmmbase msacm32 avrt mmdevapi ksuser dsound xaudio2_8 xaudio2_9
    ws2_32 wsock32 mswsock winhttp wininet urlmon iphlpapi dnsapi netapi32 mpr wldap32 winnsi nsi wlanapi
    bcrypt bcryptprimitives ncrypt crypt32 cryptbase cryptsp wintrust secur32 sspicli credui authz normaliz
    dbghelp dbgcore imagehlp psapi pdh powrprof userenv profapi wtsapi32 wevtapi rstrtmgr wer faultrep
    setupapi cfgmgr32 devobj hid winusb bluetoothapis xinput1_4 xinput9_1_0 dinput dinput8
    dxgi dxcore d3d9 d3d10 d3d10_1 d3d10core d3d11 d3d12 ddraw dcomp d3dcompiler_47 dwrite d2d1 windowscodecs
    opengl32 glu32 mf mfplat mfreadwrite msvfw32 avifil32 propsys uiautomationcore cabinet msi mscoree
    winspool.drv
""".split())

# The GPU driver brings these, not Windows: a NOTE, neither OK nor FAIL (unless the release ships its own).
ALLOWED_DRIVER = frozenset({"vulkan-1.dll"})

API_SETS = ("api-ms-win-", "ext-ms-win-")

# Runtimes that look like Windows but are not on a clean one: they FAIL unless shipped, and stay out of SYSTEM
# whatever is added there later. NOT_WINDOWS_EXCEPT are the names the patterns catch that Windows 10+ does have.
NOT_WINDOWS = (
    "msvcp1*.dll", "msvcr[0-9]*.dll", "vcruntime*.dll", "concrt*.dll", "vcomp*.dll", "mfc*.dll",   # MSVC redist
    "d3dx9_*.dll", "d3dx10_*.dll", "d3dx11_*.dll", "d3dcompiler_*.dll", "xinput1_[123].dll",       # DirectX redist
    "xaudio2_[0-7].dll", "x3daudio1_*.dll", "xapofx1_*.dll",
    "libc++.dll", "libunwind.dll", "libwinpthread-1.dll", "libgcc_s_*.dll", "libstdc++-6.dll",     # mingw
    "libssp-0.dll", "libgomp-1.dll", "libomp.dll",
)
NOT_WINDOWS_EXCEPT = frozenset({"d3dcompiler_47.dll"})


def _sections(data, pe: int):
    """(optional header offset, PE32+?, [(virtual address, virtual size, raw size, raw offset)])."""
    nsect, = struct.unpack_from("<H", data, pe + 6)
    optsize, = struct.unpack_from("<H", data, pe + 20)
    opt = pe + 24
    magic, = struct.unpack_from("<H", data, opt)
    if magic not in (0x10B, 0x20B):
        raise ValueError("not a PE image: optional header magic 0x%X" % magic)
    sects = []
    for i in range(nsect):
        vsize, va, rawsize, raw = struct.unpack_from("<IIII", data, opt + optsize + 40 * i + 8)
        sects.append((va, vsize, rawsize, raw))
    return opt, magic == 0x20B, sects


def _offset(sects, headers: int, rva: int):
    """The file offset of an RVA, None if no section holds it."""
    for va, vsize, rawsize, raw in sects:
        if va <= rva < va + max(vsize, rawsize):
            return rva - va + raw if rva - va < rawsize else None
    return rva if rva < headers else None


def _name(data, off):
    if off is None or not 0 <= off < len(data):
        return None
    end = data.find(b"\0", off, off + 260)
    if end <= off:
        return None
    return bytes(data[off:end]).decode("latin-1")


def imports(data: bytes) -> list[str]:
    """The DLL names a PE32 / PE32+ image imports: its import directory, then its delay-load directory, in the
    table's order, each name once. ValueError if data is not a PE image."""
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError("not a PE image: no MZ header")
    try:
        pe, = struct.unpack_from("<I", data, 0x3C)
        if data[pe:pe + 4] != b"PE\0\0":
            raise ValueError("not a PE image: no PE signature")
        opt, plus, sects = _sections(data, pe)
        base, = struct.unpack_from("<Q", data, opt + 24) if plus else struct.unpack_from("<I", data, opt + 28)
        headers, = struct.unpack_from("<I", data, opt + 60)
        ndirs, = struct.unpack_from("<I", data, opt + (108 if plus else 92))
        dirs = opt + (112 if plus else 96)

        def directory(index: int):
            if index >= ndirs:
                return None
            rva, size = struct.unpack_from("<II", data, dirs + 8 * index)
            return _offset(sects, headers, rva) if rva and size else None

        names = []
        off = directory(1)                      # IMAGE_IMPORT_DESCRIPTOR, 20 bytes, the name's RVA at +12
        for i in range(MAX_DESCRIPTORS if off is not None else 0):
            at = off + 20 * i
            if at + 20 > len(data) or not any(data[at:at + 20]):
                break
            names.append(_name(data, _offset(sects, headers, struct.unpack_from("<I", data, at + 12)[0])))
        off = directory(13)                     # ImgDelayDescr, 32 bytes: attributes, then the name's RVA
        for i in range(MAX_DESCRIPTORS if off is not None else 0):
            at = off + 32 * i
            if at + 32 > len(data) or not any(data[at:at + 32]):
                break
            attrs, rva = struct.unpack_from("<II", data, at)
            if not attrs & 1:                   # the old form (VC6): virtual addresses, not RVAs
                rva = (rva - base) & 0xFFFFFFFF
            names.append(_name(data, _offset(sects, headers, rva)))
    except struct.error as e:
        raise ValueError("not a PE image: cut short (%s)" % e) from None
    out, seen = [], set()
    for n in names:
        if n and n.lower() not in seen:
            seen.add(n.lower())
            out.append(n)
    return out


def _try_imports(data):
    try:
        return imports(data)
    except ValueError:
        return None


def not_windows(dll: str) -> bool:
    """A runtime that is not on a clean Windows, whatever its name looks like."""
    dll = dll.lower()
    return dll not in NOT_WINDOWS_EXCEPT and any(fnmatch.fnmatchcase(dll, p) for p in NOT_WINDOWS)


def folder_of(path: str) -> str:
    """The folder a binary sits in, inside its container: "a.zip!bin/x.dll" -> "a.zip!bin", "x.exe" -> ""."""
    path = path.replace("\\", "/").lower()
    container, _, inner = path.rpartition("!")
    folder = inner.rpartition("/")[0]
    return container + "!" + folder if container else folder


def judge(imported: dict) -> list[tuple[str, str, str]]:
    """check() on import lists already read: {path: [dll names], or None for a file that is not a PE image}."""
    # Shipped = in the importing binary's own folder: Windows loads a DLL from the exe's folder (or System32), so
    # a libc++.dll in the compiler bundle's bin/ does not serve the game's exe in data/.
    shipped = {folder_of(p) + "/" + p.replace("\\", "/").rsplit("/", 1)[-1].rsplit("!", 1)[-1].lower()
               for p in imported}
    out = []
    for path in sorted(imported):
        names = imported[path]
        if names is None:
            out.append(("NOTE", path, "not a PE image: its imports were not read"))
            continue
        for dll in names:
            low = dll.lower()
            if folder_of(path) + "/" + low in shipped:
                continue
            if not not_windows(low) and (low in SYSTEM or low.startswith(API_SETS)):
                continue
            if low in ALLOWED_DRIVER:
                out.append(("NOTE", path, "imports %s, which the GPU driver brings (not Windows, not shipped)" % dll))
            else:
                out.append(("FAIL", path, "imports %s, not part of Windows and not shipped" % dll))
    return out


def check(entries: dict[str, bytes]) -> list[tuple[str, str, str]]:
    """[(FAIL | NOTE, the binary's path, text)] for a release's binaries, {relative path with /: the file's bytes}."""
    return judge({path: _try_imports(data) for path, data in entries.items()})


def _zip_binaries(zf: zipfile.ZipFile, prefix: str, depth: int):
    for info in zf.infolist():
        low = info.filename.lower()
        if info.is_dir() or not low.endswith(BIN_EXT + (".zip",)):
            continue
        key = prefix + info.filename
        if low.endswith(BIN_EXT):
            data = zf.read(info)
            yield key, data
            inner = io.BytesIO(data)        # an exe with a zip appended, inside a zip
            del data
        else:                               # a zip in a zip: to a temporary file, not into memory
            inner = tempfile.TemporaryFile()
            with zf.open(info) as src:
                shutil.copyfileobj(src, inner, 1 << 20)
        with inner:
            yield from _container(inner, key + "!", depth + 1)


def _container(file, prefix: str, depth: int):
    """The binaries of a zip (a path or an open file), if it is one and not too deep."""
    if depth > MAX_DEPTH or not zipfile.is_zipfile(file):
        return
    try:
        with zipfile.ZipFile(file) as zf:
            yield from _zip_binaries(zf, prefix, depth)
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, OSError):
        return                              # looked like a zip, is none we can read (damaged, encrypted)


def iter_entries(path: str):
    """(key, bytes) of every .exe / .dll of a release, one in memory at a time. A folder: its files, relative with
    /. A zip: its members. An exe: itself under its file name, then the members of the zip appended to it. A zip
    or an exe-with-zip below the top is opened too, its members named "container!inner/path"."""
    if os.path.isdir(path):
        for here, dirs, files in os.walk(path):
            dirs.sort()
            for f in sorted(files):
                if not f.lower().endswith(BIN_EXT + (".zip",)):
                    continue
                full = os.path.join(here, f)
                rel = os.path.relpath(full, path).replace("\\", "/")
                if f.lower().endswith(BIN_EXT):
                    with open(full, "rb") as h:
                        yield rel, h.read()
                yield from _container(full, rel + "!", 1)
        return
    if path.lower().endswith(BIN_EXT):
        with open(path, "rb") as h:
            data = h.read()
        yield os.path.basename(path), data
        del data
        yield from _container(path, "", 0)
    elif zipfile.is_zipfile(path):
        yield from _container(path, "", 0)
    else:
        raise ValueError("%s: not a folder, a zip, an .exe or a .dll" % path)


def entries_from(path: str) -> dict[str, bytes]:
    """iter_entries() as a dict, for check(). All binaries in memory at once: for a large release use
    iter_entries() with imports() and judge(), as the command line does."""
    return dict(iter_entries(path))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("where", help="a release folder, its .zip, or an .exe (with or without a zip appended)")
    ap.add_argument("--all", action="store_true", help="also print every binary's import list")
    args = ap.parse_args(argv)
    try:
        imported = {key: _try_imports(data) for key, data in iter_entries(args.where)}
    except (OSError, ValueError) as e:
        print("pe_imports: %s" % e)
        return 2
    found = judge(imported)
    if args.all:
        for path in sorted(imported):
            names = imported[path]
            print("  %s: %s" % (path, "not a PE image" if names is None else ", ".join(names) or "no imports"))
    for level, path, text in found:
        print("%s  %s: %s" % (level, path, text))
    fails = sum(1 for level, _, _ in found if level == "FAIL")
    print("%d binaries, %d FAIL, %d NOTE" % (len(imported), fails, len(found) - fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
