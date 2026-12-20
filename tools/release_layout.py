#!/usr/bin/env python3
"""A release's file layout (consolidation C.15; port rules R54 and R40), checked on a package, its zip, or the folder
an install made - read only.

The maintainer's layout (2026-11-21, every port, every OS): the top folder holds one thing to start,
`<short>_launcher` (.exe on Windows), and nothing else executable; the game's own executable `<short>` goes into
data/ (not game/, not the top). game/ keeps the player's disc files; a textures/ folder for the player's packs is
there from the first start (R40); the launcher's tools live in data/tools.

    python engine/tools/release_layout.py <folder or .zip> [--short gow2] [--game games/<g>]

The short name comes from --short, else game.json's "release": {"short"} (--game), else the one *_launcher found.
A package (no data/ yet) is checked for the top rule only; an installed folder (data/ there) for all of them.
Findings are FAIL (the rule broken) or NOTE (an entry the layout does not name - check it). Exit 1 on a FAIL.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zipfile

EXEC_EXT = (".exe", ".appimage", ".bat", ".cmd", ".sh", ".ps1", ".com", ".msi", ".apk")
MAGIC = (b"MZ", b"\x7fELF", b"#!")
# the top entries the layout names (an installed folder; the settings and the renderer's lists sit beside the
# launcher, where the game is started from)
KNOWN_TOP = {"data", "game", "memcard", "textures", "recomplauncher.json", "pc_settings.ini", "gpu_pipelines.txt",
             "gpu_pipeline_cache.bin", "sha256sums", "sha256sums.txt"}
KNOWN_TOP_PREFIX = ("readme", "license", "licence", "third_party", "notice", "changelog")


class Tree:
    """A folder or a zip, read only: its entries as (relative path with /, is_dir), and the first bytes of a file."""

    def __init__(self, path: str):
        self.path = path
        self.zip = zipfile.ZipFile(path) if zipfile.is_zipfile(path) else None
        if self.zip:
            names = self.zip.namelist()
            # a zip whose every entry sits in one folder: that folder is the release's top
            tops = {n.split("/")[0] for n in names if n.strip("/")}
            self.prefix = (tops.pop() + "/") if len(tops) == 1 and all("/" in n for n in names) else ""
            self.entries = {}
            for n in names:
                rel = n[len(self.prefix):]
                if not rel:
                    continue
                parts = rel.rstrip("/").split("/")
                for i in range(1, len(parts)):
                    self.entries["/".join(parts[:i])] = True
                self.entries[rel.rstrip("/")] = n.endswith("/")
        else:
            self.prefix = ""
            self.entries = {}
            for here, dirs, files in os.walk(path):
                rel_here = os.path.relpath(here, path).replace("\\", "/")
                rel_here = "" if rel_here == "." else rel_here + "/"
                if rel_here.count("/") >= 3:        # deep enough for the rules; a build tree below is not walked
                    dirs[:] = []
                for d in dirs:
                    self.entries[rel_here + d] = True
                for f in files:
                    self.entries[rel_here + f] = False

    def head(self, rel: str) -> bytes:
        try:
            if self.zip:
                with self.zip.open(self.prefix + rel) as h:
                    return h.read(4)
            with open(os.path.join(self.path, rel), "rb") as h:
                return h.read(4)
        except (OSError, KeyError):
            return b""

    def top(self) -> list:
        return sorted(e for e in self.entries if "/" not in e)

    def is_dir(self, rel: str) -> bool:
        return self.entries.get(rel) is True

    def exists(self, rel: str) -> bool:
        return rel in self.entries


def executable(tree: Tree, rel: str) -> bool:
    if tree.is_dir(rel):
        return False
    if rel.lower().endswith(EXEC_EXT):
        return True
    return tree.head(rel).startswith(MAGIC)


def short_name(args, tree: Tree):
    if args.short:
        return args.short
    if args.game:
        try:
            with open(os.path.join(args.game, "game.json"), encoding="utf-8") as h:
                short = json.load(h).get("release", {}).get("short")
            if short:
                return short
        except OSError:
            pass
    found = [e for e in tree.top() if re.match(r"^(.+)_launcher(\.exe|\.appimage)?$", e, re.I)]
    return re.match(r"^(.+)_launcher", found[0], re.I).group(1) if len(found) == 1 else None


def check(tree: Tree, short) -> list:
    """[(FAIL | NOTE, text)]."""
    out = []
    top = tree.top()
    installed = tree.is_dir("data")
    if not short:
        return [("FAIL", "no short name: no single <short>_launcher on top, and none given (--short / --game)")]
    if short != short.lower() or not re.fullmatch(r"[a-z0-9_]+", short):
        out.append(("FAIL", "the short name %r: lower case, letters / digits / _ only (orta, thps2x, zoe, gow2)" % short))
    launchers = [e for e in top if re.fullmatch(re.escape(short) + r"_launcher(\.exe|\.appimage)?", e, re.I)]
    if not launchers:
        out.append(("FAIL", "no %s_launcher on top" % short))
    for e in top:
        if e in launchers:
            continue
        if executable(tree, e):
            out.append(("FAIL", "%s on top is executable: only %s_launcher may be (R54)" % (e, short)))
        elif not tree.is_dir(e) and e.lower() not in KNOWN_TOP and not e.lower().startswith(KNOWN_TOP_PREFIX):
            out.append(("NOTE", "%s on top: not an entry the layout names" % e))
        elif tree.is_dir(e) and e.lower() not in KNOWN_TOP:
            out.append(("NOTE", "%s/ on top: not a folder the layout names" % e))
    if installed:
        games = [e for e in tree.entries if re.fullmatch(r"data/" + re.escape(short) + r"(\.exe)?", e)]
        if not games:
            out.append(("FAIL", "data/%s(.exe) missing: the game's executable goes into data/ (R54)" % short))
        if tree.exists(short) or tree.exists(short + ".exe"):
            out.append(("FAIL", "%s on top: the game's executable goes into data/, not the top (R54)" % short))
        if tree.exists("game/" + short) or tree.exists("game/%s.exe" % short):
            out.append(("FAIL", "game/%s: the game's executable goes into data/, game/ keeps the disc (R54)" % short))
        if not tree.is_dir("game"):
            out.append(("FAIL", "no game/ folder (the player's disc files)"))
        if not tree.is_dir("textures"):
            out.append(("FAIL", "no textures/ folder for the player's packs (R40)"))
        others = [e for e in tree.entries if e.startswith("data/") and e.count("/") == 1 and executable(tree, e)
                  and e not in games]
        for e in others:
            out.append(("NOTE", "%s: another executable in data/ (launcher tools belong in data/tools)" % e))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("where", help="a package folder, its .zip, or an installed folder")
    ap.add_argument("--short", help="the game's short name (gow2, zoe)")
    ap.add_argument("--game", help="the game's folder: its game.json's release.short")
    args = ap.parse_args(argv)
    tree = Tree(args.where)
    short = short_name(args, tree)
    found = check(tree, short)
    kind = "installed folder" if tree.is_dir("data") else ("zip" if tree.zip else "package")
    print("%s (%s, short name %s): %d top entries" % (args.where, kind, short, len(tree.top())))
    for level, text in found:
        print("  %s  %s" % (level, text))
    fails = sum(1 for level, _ in found if level == "FAIL")
    print("release_layout: %s" % ("OK" if not found else "%d FAIL, %d NOTE" % (fails, len(found) - fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
