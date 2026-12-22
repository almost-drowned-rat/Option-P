#!/usr/bin/env python3
"""A port's release checks (consolidation A.15): the release rules that a script can check, one subcommand each,
read only. Every port's release recipe ran them by hand or not at all.

    python engine/tools/release_check.py assets   --repo owner/name --version v0.5.2   (R55, R57, ZR21)
    python engine/tools/release_check.py notes    NOTES.md --version v0.5.2 [--android] (R57, R58, L17)
    python engine/tools/release_check.py scrub    --repo-dir DIR --since v0.5.1         (R59)
    python engine/tools/release_check.py install  INSTALLED_FOLDER --version v0.5.2     (R60, R61, R62)
    python engine/tools/release_check.py licences PACKAGE                               (OC17)
    python engine/tools/release_check.py launcher [--dir engine/launcher]               (OC18)

  assets    the GitHub releases (gh api, read only): this version has one release; its assets are zips (the
            Windows zip, extra packs), checksums and the Linux AppImage - no separate .exe (R55: the launcher only
            inside the zip); every OTHER release has no assets left (R57: old assets deleted). --json FILE reads
            the releases from a file instead (the gh api answer: a list of {tag_name, assets: [{name}]}).
  notes     the release notes: no AI disclosure line, no first person plural (public texts: "I/my" or neutral),
            no other version's number (notes for this version only); a promise word (will, soon, planned) is a
            NOTE - the maintainer decides what is promised; --android: the Android line with its link (L17).
  scrub     the lines a repository added since the last release (git diff SINCE..HEAD): no private paths, no
            agent names, no mailbox, no e-mail addresses, no internal files (CLAUDE.md, status files) (R59).
  install   an installed folder after the release test (an e2e install): the game's log names this version and
            not "-dirty" (R60: commit, build, package), the launcher started the game (R61: install + a short
            play start every release), and no web address in the launcher's or the game's logs (R62: the player
            downloads nothing after the release).
  licences  the package (the launcher exe with its payload, a zip or a folder): LICENSES/ is there, no text in
            it empty, the embedded Python's licence and the compiler bundle's own licence texts present (OC17).
            Components linked in without a text there (SDL3) are NOTEs: which ones must ship is the maintainer's.
  launcher  the launcher's sources: no external system tool started (curl, tar, powershell, cmd, certutil ...)
            and no "is the network up" pre-check (OC18; such a check failed on Wine).

The import tables of the shipped binaries (OC19) are tools/pe_imports.py's. Findings are FAIL (a rule broken) or
NOTE (to look at); exit 1 on a FAIL.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)


# ---- assets (R55, R57, ZR21) ----
ASSET_OK = re.compile(r"(?i)\.(zip|appimage|7z)$|sha256|checksums|\.sha256$")


def check_assets(releases: list, version: str) -> list:
    out = []
    mine = [r for r in releases if r.get("tag_name") == version]
    if not mine:
        return [("FAIL", "no release tagged %s" % version)]
    if len(mine) > 1:
        out.append(("FAIL", "%d releases tagged %s: one release per version" % (len(mine), version)))
    for release in mine:
        names = [a.get("name", "") for a in release.get("assets", [])]
        if not any(n.lower().endswith(".zip") for n in names):
            out.append(("FAIL", "%s: no zip among its assets %s" % (version, names)))
        for name in names:
            if name.lower().endswith(".exe"):
                out.append(("FAIL", "%s: %s - Windows ships the zip only, no separate exe (R55)" % (version, name)))
            elif not ASSET_OK.search(name):
                out.append(("NOTE", "%s: asset %s is neither a zip, a checksum nor an AppImage" % (version, name)))
    for release in releases:
        if release.get("tag_name") != version and release.get("assets"):
            out.append(("FAIL", "%s still has %d asset(s): old releases' assets are deleted (R57)" % (
                release.get("tag_name"), len(release["assets"]))))
    return out


def fetch_releases(repo: str) -> list:
    text = subprocess.run(["gh", "api", "--paginate", "repos/%s/releases?per_page=100" % repo],
                          capture_output=True, text=True, check=True).stdout
    # --paginate joins the pages' lists as "][": one list
    return json.loads("[" + text.strip()[1:-1].replace("][", ",") + "]") if text.strip() else []


# ---- notes (R57, R58, L17) ----
AI_LINE = re.compile(r"(?i)AI disclosure|AI[- ]assist|generated (with|by)|Co-Authored-By|\bClaude\b|Anthropic|"
                     r"ChatGPT|Copilot|\bLLM\b")
WE = re.compile(r"(?i)\b(we|we're|we've|we'll|our|ours|us|let's)\b")
PROMISE = re.compile(r"(?i)\b(will|coming soon|soon|planned|next release|in the future|later versions?|roadmap)\b")
VERSION = re.compile(r"\bv?(\d+\.\d+\.\d+)\b")
ANDROID = re.compile(r"(?i)android.*https?://|https?://\S*android")


def check_notes(text: str, version: str, android: bool) -> list:
    out = []
    own = version.lstrip("v")
    for n, line in enumerate(text.splitlines(), 1):
        if AI_LINE.search(line):
            out.append(("FAIL", "line %d: an AI disclosure / tool line - none in release notes: %s" % (n, line.strip())))
        plural = [w for w in WE.findall(line) if w != "US"]      # (the US: the country, a disc's region)
        if plural:
            out.append(("FAIL", "line %d: first person plural (%s) - 'I/my' or neutral" % (n, plural[0])))
        if PROMISE.search(line):
            out.append(("NOTE", "line %d: a promise? (%s) - only what the maintainer decided" % (
                n, PROMISE.search(line).group(0))))
        others = sorted({v for v in VERSION.findall(line) if v != own})
        if others:
            out.append(("NOTE", "line %d: another version (%s) - notes for %s only" % (n, ", ".join(others), version)))
    if android and not ANDROID.search(text):
        out.append(("FAIL", "no Android line with its link (L17: kept in every release's notes)"))
    return out


# ---- scrub (R59) ----
SCRUB = [
    (re.compile(r"(?i)[A-Z]:[\\/]+MyFiles|[A-Z]:\\\\?Users\\|/home/[a-z0-9_]+/|/Users/[A-Za-z0-9_]+/"), "a private path"),
    (re.compile(r"(?i)tools[\\/]private|agent-mailbox|\bmailbox\b"), "the private tools / the mailbox"),
    (re.compile(r"\bAgent (P|P1|P2|X|X1|X2|L|M|C|O|PC-W)\b|\b(P1|P2|PC-W)'s\b"), "an agent name"),
    (re.compile(r"[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com)[A-Za-z0-9.-]+\.[a-z]{2,}"), "an e-mail address"),
    (re.compile(r"(?i)\bCLAUDE\.md\b|\bMEMORY\.md\b|\.claude[\\/]"), "an internal file"),
]
INTERNAL_FILES = re.compile(r"(?i)(^|/)(CLAUDE\.md|MEMORY\.md|status\.md|open_items\.md)$|(^|/)\.claude/")


def check_diff(diff: str) -> list:
    out = []
    current = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            current = line[6:] if line.startswith("+++ b/") else line[4:]
            if INTERNAL_FILES.search(current):
                out.append(("FAIL", "%s: an internal file in the release's diff" % current))
            continue
        if not line.startswith("+") or line.startswith("+++"):
            continue
        for pattern, what in SCRUB:
            hit = pattern.search(line)
            if hit:
                out.append(("FAIL", "%s: %s (%s)" % (current, what, hit.group(0))))
    return out


# ---- install (R60, R61, R62) ----
PORT_VERSION = re.compile(r"^\[port\] .*, version (\S+)")
WEB = re.compile(r"https?://")


def check_install(folder: str, version: str) -> list:
    out = []
    data = os.path.join(folder, "data")
    logs = sorted(os.path.join(data, "logs", n) for n in os.listdir(os.path.join(data, "logs"))) \
        if os.path.isdir(os.path.join(data, "logs")) else []
    seen = []
    for path in logs + [os.path.join(data, "launcher.log")]:
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
        for line in text.splitlines():
            hit = PORT_VERSION.match(line)
            if hit:
                seen.append((os.path.basename(path), hit.group(1)))
            if WEB.search(line):
                out.append(("FAIL", "%s: a web address - the player downloads nothing after the release (R62): %s" % (
                    os.path.basename(path), line.strip()[:160])))
    if not seen:
        out.append(("FAIL", "no '[port] ..., version' line in data/logs: the game was not started (R61)"))
    for name, found in seen:
        if "dirty" in found:
            out.append(("FAIL", "%s: version %s - built from uncommitted files (R60: commit, build, package)" % (
                name, found)))
        elif found != version.lstrip("v"):
            out.append(("FAIL", "%s: version %s, not %s" % (name, found, version)))
    launcher_log = os.path.join(data, "launcher.log")
    if not os.path.isfile(launcher_log):
        out.append(("FAIL", "no data/launcher.log: not installed through the launcher (R61)"))
    else:
        with open(launcher_log, encoding="utf-8", errors="replace") as handle:
            if not re.search(r"(?m)^started ", handle.read()):
                out.append(("FAIL", "launcher.log: no 'started' line - the install's play start is missing (R61)"))
    return out


# ---- licences (OC17) ----
class Payload:
    """A package's names and small files: the launcher exe with its payload appended (a zip), a zip, or a folder."""

    def __init__(self, path: str):
        self.folder = path if os.path.isdir(path) else None
        self.zip = None if self.folder else zipfile.ZipFile(path)

    def names(self) -> list:
        if self.zip:
            return self.zip.namelist()
        out = []
        for root, _dirs, files in os.walk(self.folder):
            out += [os.path.relpath(os.path.join(root, f), self.folder).replace(os.sep, "/") for f in files]
        return out

    def size(self, name: str) -> int:
        return self.zip.getinfo(name).file_size if self.zip else os.path.getsize(os.path.join(self.folder, name))

    def open(self, name: str):
        return self.zip.open(name) if self.zip else open(os.path.join(self.folder, name), "rb")


LICENCE_NAME = re.compile(r"(?i)(^|/)(licen[cs]e|copying|notice)[^/]*$")
# a component linked into the shipped binaries, without a file of its own in the payload
LINKED = {"SDL3 (zlib licence)": re.compile(r"(?i)sdl")}


def check_licences(package: Payload) -> list:
    out = []
    names = package.names()
    texts = [n for n in names if n.startswith("LICENSES/") and not n.endswith("/")]
    if not texts:
        return [("FAIL", "no LICENSES/ in the package: the release stops on a missing licence (OC17)")]
    for name in texts:
        if package.size(name) == 0:
            out.append(("FAIL", "%s is empty" % name))
    if any(n.startswith("python/") for n in names) and not any(
            n.startswith("python/") and LICENCE_NAME.search(n) for n in names):
        out.append(("FAIL", "python/ ships without its LICENSE"))
    for bundle in [n for n in names if n.startswith("bundle/") and n.lower().endswith(".zip")]:
        with zipfile.ZipFile(package.open(bundle)) as inner:
            if not any(LICENCE_NAME.search(n) for n in inner.namelist()):
                out.append(("FAIL", "%s holds no licence text (LICENSE / COPYING)" % bundle))
    for component, pattern in LINKED.items():
        if not any(pattern.search(t) for t in texts):
            out.append(("NOTE", "%s is linked in, with no text in LICENSES/ - the maintainer's call" % component))
    return out


# ---- launcher (OC18) ----
SYSTEM_TOOL = re.compile(r'"(?:[^"\n]*[\\/])?(curl|tar|powershell|pwsh|cmd|certutil|bitsadmin|wget|7z|unzip|'
                         r'robocopy|xcopy|msiexec|wsl)(?:\.exe)?(?:\s+[-/][^"\n]*)?"')    # alone, or an option next
CONNECTIVITY = re.compile(r"\b(InternetGetConnectedState\w*|InternetCheckConnection\w*|IsNetworkAlive|"
                          r"INetworkListManager|NetworkListManager|system|_?popen|WinExec|ShellExecute\w*)\s*\(")
COMMENT = re.compile(r"/\*.*?(\*/|$)|//.*$")


def check_launcher(folder: str) -> list:
    out = []
    for root, _dirs, files in os.walk(folder):
        for name in files:
            if not name.endswith((".c", ".h", ".cpp", ".hpp", ".m")):
                continue
            path = os.path.join(root, name)
            with open(path, encoding="utf-8", errors="replace") as handle:
                for n, line in enumerate(handle, 1):
                    if line.lstrip().startswith(("//", "*", "/*")):
                        continue
                    code = COMMENT.sub("", line)        # (a call named in a comment is no call)
                    for pattern, what, text in ((SYSTEM_TOOL, "a system tool started", line),
                                                (CONNECTIVITY, "a system call / a network pre-check", code)):
                        hit = pattern.search(text)
                        if hit:
                            out.append(("FAIL", "%s:%d: %s (%s) - OC18" % (
                                os.path.relpath(path, folder), n, what, hit.group(1))))
    return out


# ---- the command ----
def report(findings: list) -> int:
    for level, text in findings:
        print("%-4s %s" % (level, text))
    fails = sum(1 for level, _t in findings if level == "FAIL")
    print("%d FAIL, %d NOTE" % (fails, len(findings) - fails))
    return 1 if fails else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="check", required=True)
    p = sub.add_parser("assets")
    p.add_argument("--repo")
    p.add_argument("--json", help="the releases from a file (gh api repos/R/releases)")
    p.add_argument("--version", required=True)
    p = sub.add_parser("notes")
    p.add_argument("file")
    p.add_argument("--version", required=True)
    p.add_argument("--android", action="store_true", help="the game has an Android port: its line is required")
    p = sub.add_parser("scrub")
    p.add_argument("--repo-dir", required=True)
    p.add_argument("--since", required=True, help="the last release's tag or commit")
    p = sub.add_parser("install")
    p.add_argument("folder")
    p.add_argument("--version", required=True)
    p = sub.add_parser("licences")
    p.add_argument("package")
    p = sub.add_parser("launcher")
    p.add_argument("--dir", default=os.path.join(ENGINE, "launcher"))
    args = ap.parse_args(argv)

    if args.check == "assets":
        if args.json:
            with open(args.json, encoding="utf-8") as handle:
                releases = json.load(handle)
        elif args.repo:
            releases = fetch_releases(args.repo)
        else:
            raise SystemExit("assets: --repo owner/name or --json FILE")
        return report(check_assets(releases, args.version))
    if args.check == "notes":
        with open(args.file, encoding="utf-8") as handle:
            return report(check_notes(handle.read(), args.version, args.android))
    if args.check == "scrub":
        diff = subprocess.run(["git", "-C", args.repo_dir, "diff", "-U0", "%s..HEAD" % args.since],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout
        return report(check_diff(diff))
    if args.check == "install":
        return report(check_install(args.folder, args.version))
    if args.check == "licences":
        return report(check_licences(Payload(args.package)))
    return report(check_launcher(args.dir))


if __name__ == "__main__":
    raise SystemExit(main())
