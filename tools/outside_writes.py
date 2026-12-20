#!/usr/bin/env python3
"""Test: a port writes nothing outside its own folder during a short run (consolidation C.16, Option C's
templates/game/tests/outside_writes.ps1).

The portable layout is a rule of every port: settings, saves, logs and caches beside the game - no AppData, no
registry, no temp files left behind. This runs the port once (tools/runkit.py boot, its own run folder, the TEMP /
TMP / TMPDIR of the run pointed at a catch folder) and compares before and after:

  Windows  %APPDATA%, %LOCALAPPDATA% (its Temp excluded: TEMP is the catch folder), %PROGRAMDATA%, Documents -
           new entries and changed files two levels deep (a folder's own date changes whenever anything writes into
           it, so changed folders do not count); HKCU\\Software and HKCU\\Software\\Classes - new keys
  Linux    $XDG_CONFIG_HOME, $XDG_DATA_HOME, $XDG_CACHE_HOME, $XDG_STATE_HOME (~/.config, ~/.local/share, ~/.cache,
           ~/.local/state) and the home folder's own entries
  both     anything left in the catch folder

GPU driver shader caches (NVIDIA DXCache/GLCache/ComputeCache/NV_Cache, AMD, Intel, D3DSCache, Mesa) are written
by the driver for every Vulkan program - listed as info, not counted. Other programs running at the same time can
write too: every hit is printed with its path, so a false positive is easy to tell.

    python engine/tools/outside_writes.py --game games/<g> [--frames 600] [--press ...]

Exit 0 = nothing written outside, 1 = something was, 2 = the run did not start. A heavy run: hold this machine's
lock around it (the runkit_locked wrapper of the machine, or the port's own).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
sys.path.insert(0, ENGINE)

from ps2decomp import game as game_config  # noqa: E402

DRIVER_CACHE = re.compile(r"[\\/]NVIDIA[\\/](DXCache|GLCache|ComputeCache)|NVIDIA Corporation[\\/]NV_Cache|"
                          r"[\\/]AMD[\\/](DxCache|DxcCache|VkCache|GLCache)|[\\/]Intel[\\/]ShaderCache|D3DSCache|"
                          r"[\\/]\.cache[\\/](mesa_shader_cache|nvidia|radv_builtin_shaders)", re.I)


def roots() -> list:
    if sys.platform == "win32":
        docs = os.path.join(os.path.expanduser("~"), "Documents")
        found = [os.environ.get(k) for k in ("APPDATA", "LOCALAPPDATA", "PROGRAMDATA")] + [docs]
    else:
        home = os.path.expanduser("~")
        found = [os.environ.get("XDG_CONFIG_HOME") or os.path.join(home, ".config"),
                 os.environ.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share"),
                 os.environ.get("XDG_CACHE_HOME") or os.path.join(home, ".cache"),
                 os.environ.get("XDG_STATE_HOME") or os.path.join(home, ".local", "state"),
                 home]
    out = []
    for r in found:
        if r and os.path.isdir(r) and os.path.abspath(r) not in out:
            out.append(os.path.abspath(r))
    return out


def snapshot(where: list, skip: list, depth: int = 2) -> dict:
    """{path: (mtime, is_dir)} of each root's entries to `depth` levels; paths under `skip` left out."""
    files = {}
    skip = [os.path.normcase(os.path.abspath(s)) for s in skip]

    def walk(folder, level):
        try:
            entries = list(os.scandir(folder))
        except OSError:
            return
        for e in entries:
            norm = os.path.normcase(e.path)
            if any(norm == s or norm.startswith(s + os.sep) for s in skip):
                continue
            try:
                is_dir = e.is_dir(follow_symlinks=False)
                files[e.path] = (e.stat(follow_symlinks=False).st_mtime, is_dir)
            except OSError:
                continue
            if is_dir and level + 1 < depth:
                walk(e.path, level + 1)

    for r in where:
        walk(r, 0)
    return files


def registry_keys() -> set:
    if sys.platform != "win32":
        return set()
    import winreg
    keys = set()
    for path in ("Software", r"Software\Classes"):
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path) as k:
                i = 0
                while True:
                    try:
                        keys.add("HKCU\\%s\\%s" % (path, winreg.EnumKey(k, i)))
                    except OSError:
                        break
                    i += 1
        except OSError:
            pass
    return keys


def compare(before: dict, after: dict, began: float, keys_before: set, keys_after: set, catch: str) -> list:
    hits = []
    for path, (mtime, is_dir) in after.items():
        if path not in before:
            hits.append("new      %s" % path)
        elif not is_dir and mtime > began and mtime != before[path][0]:
            hits.append("changed  %s" % path)
    hits += ["registry %s" % k for k in sorted(keys_after - keys_before)]
    for here, dirs, files in os.walk(catch):
        for name in dirs + files:
            hits.append("temp     %s (left in TEMP)" % os.path.join(here, name))
    return sorted(hits)


def split_driver(hits: list):
    info = [h for h in hits if DRIVER_CACHE.search(h)]
    return [h for h in hits if not DRIVER_CACHE.search(h)], info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    game_config.add_argument(ap)
    ap.add_argument("--frames", type=int, default=600, help="the run's length in frames (virtual time)")
    ap.add_argument("--press", action="append", help="as runkit's (a way past the title)")
    args = ap.parse_args(argv)
    if args.game:
        args.game = os.path.abspath(args.game)
    game = game_config.from_args(args)

    catch =game.path(os.path.join(game.build, "runs", "outside_writes_temp"))
    shutil.rmtree(catch, ignore_errors=True)
    os.makedirs(catch)
    real_temp = os.environ.get("TEMP") or os.environ.get("TMPDIR") or "/tmp"
    where = roots()
    skip = [real_temp, game.path(".")]          # the real TEMP is replaced by the catch; the game folder is allowed
    before, keys_before = snapshot(where, skip), registry_keys()
    began = time.time()
    run = [sys.executable, os.path.join(HERE, "runkit.py"), "--game", game.directory, "boot", "outside_writes",
           "--frames", str(args.frames), "--every", "100000"]
    for p in args.press or []:
        run += ["--press", p]
    env = dict(os.environ, TEMP=catch, TMP=catch, TMPDIR=catch)
    code = subprocess.call(run, env=env)
    time.sleep(2)
    after, keys_after = snapshot(where, skip), registry_keys()
    hits, info = split_driver(compare(before, after, began, keys_before, keys_after, catch))
    shutil.rmtree(catch, ignore_errors=True)
    if code != 0:                               # (runkit: 0 = the run reached its frame; anything else stopped early)
        for h in hits:
            print("  (seen during the failed run) " + h)
        print("outside_writes: the run did not reach frame %d (runkit exit %d) - nothing to judge; see %s"
              % (args.frames, code, game.path(os.path.join(game.build, "runs", "outside_writes", "run.log"))))
        return 2
    for h in info:
        print("  info (GPU driver cache, not the port): %s" % h)
    if hits:
        print("written outside the game's folder (%d) - check each path, other programs can cause some:" % len(hits))
        for h in hits:
            print("  " + h)
        return 1
    print("nothing written outside %s (%d places watched)" % (game.path("."), len(where)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
