#!/usr/bin/env python3
"""VU1 coverage of a run: how much of the microcode ran compiled, and how a port records and builds what is missing.

A port compiles VU1 microprograms ahead of time: the images vu_static.py finds in the game's files, and the programs
runs recorded (--vu-record) into build/vu_programs.txt. Whatever neither holds runs in the interpreter (tier E) - or,
in a build without it, does not run at all. God of War interpreted 47.87 % of its VU1 instruction pairs in a session
of 2026-12-18 and nobody had looked: this tool reads it out of every played run, mapped run and leg (runkit), once.

    python engine/tools/vu_coverage.py report RUN_LOG [--cmd CMD_TXT]      a run's coverage (runkit does it itself)
    python engine/tools/vu_coverage.py merge  RECORD --game games/<g>      a recording into build/vu_programs.txt

The report reads the exe's "VIF1 commands: ... VU: N instruction pairs (C compiled: ...) ...; interpreted from ..."
line: the LAST complete one (the host report can print it twice - God of War's did - and a killed run can leave half
a line). Its share is of instruction pairs executed, not of time: no frame rate follows from it.

What it tells apart (the "verdict"):
  no data           no complete VIF1 line with VU counts (a run killed before its report, or an old exe)
  no VU1 work       the line is there, 0 instruction pairs
  forced            the run was started with --vu-interpret: interpreting everything was asked for
  missing microcode a build without the interpreter (PS2HOST_TIER_E=OFF) met code it has no compiled form of - the
                    exe's "[vu] VU1: no compiled microprogram at ..." lines; those pairs never ran
  contradictory     the counters do not add up (more compiled than executed, more taken over than interpreted)
  gaps              interpreted share >= GAP_SHARE, not asked for: a warning and the commands that close it
  covered           below GAP_SHARE
and, beside the verdict, whether the run ended as planned (the until-frame, the time limit, the window closed) or
was cut short (a stop in the game, killed, no report at all) - a cut run's numbers cover only what it reached.

Recording (runkit play/map --vu-record): the run appends to a file of its own in its folder (never straight into
build/vu_programs.txt), headed by the game's executable and its SHA-1. merge then takes from it only complete lines
of the right form, only when the header names this game's executable with the same bytes, only lines the list does
not have, and writes the list anew beside it and swaps it in (os.replace): a run that failed, a half line, a second
merge of the same recording change nothing that was there.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import tempfile

GAP_SHARE = 0.01            # an interpreted share from 1 % on is a gap worth a recording run

VU_COUNTS = re.compile(r"VU: (\d+) instruction pairs \((\d+) compiled: (\d+) entered, (\d+) stale, (\d+) MB checked\), "
                       r"(\d+) XGKICKs")
TAKEN_OVER = re.compile(r"; interpreted from((?: 0x[0-9A-Fa-f]+ x\d+)+)\s*$")
STARTED = re.compile(r"; started at((?: 0x[0-9A-Fa-f]+ x\d+)*)")
NO_MICROCODE = re.compile(r"^\[vu\] VU(\d): no compiled microprogram at ([0-9A-Fa-f]+)")
STALE = re.compile(r"^\[vustale\] VU(\d) entry ([0-9A-Fa-f]+) candidate \d+ of \d+: (\d+) of (\d+) words differ")
RECORD_HEADER = re.compile(r"^# vu-record executable (\S+) elf-sha1 ([0-9a-f]{40})\b")
PROGRAM_LINE = re.compile(r"^vu[01] [0-9A-F]+ [0-9A-F]+:[0-9A-F]+(?:,[0-9A-F]+)*(?:;[0-9A-F]+:[0-9A-F]+(?:,[0-9A-F]+)*)*$")


# ---------------------------------------------------------------- the report
def vif1_lines(text: str) -> tuple:
    """(complete, incomplete): the VIF1 lines that carry the VU counts whole, and those cut short."""
    complete, incomplete = [], []
    for line in text.splitlines():
        if not line.startswith("VIF1 commands:"):
            continue
        counts = VU_COUNTS.search(line)
        # A line is whole when the counts are there and nothing after them was cut: the started-at list closes
        # with the interpreted-from list or the line's end; a line the run's kill cut ends mid-number or mid-word.
        if counts and (TAKEN_OVER.search(line) or re.search(r"; started at(?: 0x[0-9A-Fa-f]+ x\d+)*\s*$", line)):
            complete.append(line)
        elif "VU:" in line:
            incomplete.append(line)
    return complete, incomplete


def run_end(text: str) -> tuple:
    """(how, line): 'planned' (until-frame, the time limit, the guest exited - the window closed), 'cut' (any other
    stop, or killed by runkit) or 'no report' (no host report at all: a crash or a kill)."""
    if "\n=== runkit ===\nkilled:" in text:
        return "cut", "killed by runkit (the exe outlived its --timeout)"
    lines = text.splitlines()
    found = [lines[i + 1].strip() for i, l in enumerate(lines) if l.strip() == "=== host report ===" and i + 1 < len(lines)]
    if not found:
        return "no report", "no host report in the log"
    outcome = found[-1]
    if outcome.startswith("the guest exited") or outcome.endswith("reached (--until-frame)") or \
            outcome.startswith("stopped: the time limit"):
        return "planned", outcome
    return "cut", outcome


def coverage(text: str, cmd: str = "") -> dict:
    """The run's VU1 coverage from its log (and its command line, for --vu-interpret)."""
    out = {"verdict": None, "notes": [], "top": [], "missing": [], "stale": {}}
    out["end"], out["end_line"] = run_end(text)
    complete, incomplete = vif1_lines(text)
    for line in text.splitlines():
        m = NO_MICROCODE.match(line)
        if m and m.group(1) == "1":
            out["missing"].append(int(m.group(2), 16))
        m = STALE.match(line)
        if m and m.group(1) == "1":
            entry = int(m.group(2), 16)
            out["stale"][entry] = out["stale"].get(entry, 0) + 1
    if len(complete) > 1:
        same = all(l == complete[-1] for l in complete)
        out["notes"].append("%d VIF1 reports in the log, %s: the last one counted, once" %
                            (len(complete), "identical" if same else "DIFFERENT"))
    if incomplete:
        out["notes"].append("%d VIF1 line(s) cut short, not counted" % len(incomplete))
    if not complete:
        out["verdict"] = "no data"
        return out
    line = complete[-1]
    pairs, compiled, entered, stale, checked, kicks = (int(x) for x in VU_COUNTS.search(line).groups())
    out.update(pairs=pairs, compiled=compiled, interpreted=max(pairs - compiled, 0), entered=entered,
               stale_lookups=stale, kicks=kicks)
    taken = TAKEN_OVER.search(line)
    if taken:
        items = re.findall(r"0x([0-9A-Fa-f]+) x(\d+)", taken.group(1))
        out["top"] = [(int(pc, 16), int(n)) for pc, n in items]
    forced = "--vu-interpret" in cmd.split()
    if pairs == 0:
        out["verdict"] = "no VU1 work"
        return out
    out["share"] = 1.0 - compiled / pairs
    if compiled > pairs or sum(n for _, n in out["top"]) > pairs - compiled or (compiled and not entered):
        out["verdict"] = "contradictory"
        out["notes"].append("counters do not add up: %d pairs, %d compiled, %d entered, %d taken over by the "
                            "interpreter at its top entries" % (pairs, compiled, entered, sum(n for _, n in out["top"])))
        return out
    if forced:
        out["verdict"] = "forced"
    elif out["missing"]:
        out["verdict"] = "missing microcode"
    elif out["share"] >= GAP_SHARE:
        out["verdict"] = "gaps"
    else:
        out["verdict"] = "covered"
    return out


def report_lines(cov: dict, game_dir: str = "", kind: str = "") -> list:
    """What runkit prints after a run: a few lines, the warning, the next commands."""
    tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runkit.py")
    end = {"planned": "", "cut": " - RUN CUT SHORT (%s): the numbers cover only what it reached" % cov["end_line"],
           "no report": " - NO HOST REPORT (killed or crashed)"}[cov["end"]]
    v = cov["verdict"]
    if v == "no data":
        lines = ["VU1 coverage: no data - no complete VIF1 line with VU counts in the log%s" % end]
    elif v == "no VU1 work":
        lines = ["VU1 coverage: no VU1 work in this run (0 instruction pairs)%s" % end]
    else:
        lines = ["VU1 coverage: %d instruction pairs, %d compiled, %d interpreted = %.2f %% interpreted "
                 "(1 - compiled/total; a share of pairs, not of time)%s" %
                 (cov["pairs"], cov["compiled"], cov["interpreted"], 100 * cov["share"], end)]
        if cov["top"]:
            lines.append("  interpreter took over at (VU1 address x pairs): " + ", ".join(
                "%04X x%d%s" % (pc, n, " (stale-logged)" if pc in cov["stale"] else "") for pc, n in cov["top"]))
        if cov["stale_lookups"]:
            lines.append("  %d lookups found a compiled program at the address whose code no longer matches (stale)"
                         % cov["stale_lookups"])
    for note in cov["notes"]:
        lines.append("  note: " + note)
    record = "python %s --game %s %s vurec --vu-record --env PS2HOST_VU_STALE_LOG=200" % (
        tool, game_dir or "games/<g>", "map")
    if v == "forced":
        lines.append("  the run was started with --vu-interpret: interpreting everything was asked for, not a gap")
    elif v == "missing microcode":
        lines.append("  WARNING: a build without the interpreter met VU1 code it has no compiled form of, at %s - "
                     "those pairs did not run. Record with a development build (with tier E) on the same stretch:"
                     % ", ".join("%04X" % pc for pc in sorted(set(cov["missing"]))[:8]))
        lines.append("    " + record + " [--press ...]")
    elif v == "contradictory":
        lines.append("  WARNING: the VU counters contradict each other - the exe's report is wrong, nothing to record")
    elif v == "gaps":
        lines.append("  WARNING: %.2f %% of VU1 pairs ran in the interpreter (not asked for). Record a representative "
                     "stretch (development only, never in a measurement), then build once and compare the same "
                     "input without the recorder:" % (100 * cov["share"]))
        lines.append("    " + record + " [--press ...]   (or: play --vu-record)")
        lines.append("    add --vu-rebuild to build once when the list grew; a stale-logged entry is microcode that "
                     "differs from the compiled variant, the others have no compiled program at all")
    return lines


# ---------------------------------------------------------------- recording and merging
def elf_identity(elf_path: str) -> tuple:
    with open(elf_path, "rb") as handle:
        return os.path.basename(elf_path), hashlib.sha1(handle.read()).hexdigest()


def start_record(path: str, elf_path: str, what: str = "") -> None:
    """The recording file, new, headed by the game's executable and its bytes (merge checks them)."""
    name, sha = elf_identity(elf_path)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("# vu-record executable %s elf-sha1 %s %s\n" % (name, sha, what))


def complete_programs(text: str) -> tuple:
    """(programs, rejected): lines of the manifest's form with a newline after them and an even word count in every
    run; rejected counts the rest (a half line a killed run left, anything else)."""
    programs, rejected = [], 0
    parts = text.split("\n")
    for i, line in enumerate(parts):
        line = line.rstrip("\r")
        if not line or line.startswith("#"):
            continue
        whole = i < len(parts) - 1          # the last piece had no newline after it: cut
        ok = whole and PROGRAM_LINE.match(line)
        if ok:
            ok = all(len(run.split(":")[1].split(",")) % 2 == 0 for run in line.split()[2].split(";"))
        if ok:
            programs.append(line)
        else:
            rejected += 1
    return programs, rejected


def merge(record_path: str, manifest_path: str, elf_path: str) -> dict:
    """A recording into the manifest: {added, already, rejected}, or SystemExit with why nothing was taken."""
    if not os.path.exists(record_path):
        raise SystemExit("vu merge: no recording at %s" % record_path)
    with open(record_path, encoding="utf-8", errors="replace", newline="") as handle:
        text = handle.read()
    header = RECORD_HEADER.match(text)
    if not header:
        raise SystemExit("vu merge: %s has no '# vu-record executable ... elf-sha1 ...' header - not taken (it may be "
                         "another game's or another disc version's)" % record_path)
    name, sha = elf_identity(elf_path)
    if header.group(1) != name or header.group(2) != sha:
        raise SystemExit("vu merge: %s was recorded with %s (%s...), this game is %s (%s...) - another game or disc "
                         "version, not taken" % (record_path, header.group(1), header.group(2)[:12], name, sha[:12]))
    programs, rejected = complete_programs(text)
    old = ""
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8", newline="") as handle:
            old = handle.read()
    have = {l.rstrip("\r") for l in old.split("\n")}
    new, seen = [], set()
    for line in programs:
        if line not in have and line not in seen:
            new.append(line)
            seen.add(line)
    result = {"added": len(new), "already": len(programs) - len(new), "rejected": rejected}
    if not new:
        return result
    text_out = old + ("" if not old or old.endswith("\n") else "\n") + "\n".join(new) + "\n"
    folder = os.path.dirname(os.path.abspath(manifest_path))
    fd, tmp = tempfile.mkstemp(prefix=".vu_programs.", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text_out)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, manifest_path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return result


def merge_lines(result: dict, record_path: str, manifest_path: str) -> list:
    lines = ["vu record: %d new program(s) into %s, %d already there, %d line(s) not complete (left out) - from %s"
             % (result["added"], manifest_path, result["already"], result["rejected"], record_path)]
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="action", required=True)
    p = sub.add_parser("report", help="a run log's VU1 coverage")
    p.add_argument("log")
    p.add_argument("--cmd", help="the run's cmd.txt (to tell --vu-interpret)")
    p.add_argument("--game", default="", help="for the commands it prints")
    p = sub.add_parser("merge", help="a recording into build/vu_programs.txt")
    p.add_argument("record")
    p.add_argument("--game", required=True)
    args = ap.parse_args(argv)
    if args.action == "report":
        with open(args.log, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
        cmd = ""
        if args.cmd and os.path.exists(args.cmd):
            with open(args.cmd, encoding="utf-8", errors="replace") as handle:
                cmd = handle.read()
        cov = coverage(text, cmd)
        print("\n".join(report_lines(cov, args.game)))
        return 0
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ps2decomp import game as game_config
    game = game_config.load(os.path.abspath(args.game))
    manifest = game.path(os.path.join(game.build, "vu_programs.txt"))
    print("\n".join(merge_lines(merge(args.record, manifest, game.elf_path), args.record, manifest)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
