#!/usr/bin/env python3
"""Lint: no blocking console or file I/O in the marked hot paths (consolidation C.16, Option C's tools/hot_path_io.py).

The standing rule (the maintainer 2026-10-27, "no blocking I/O in hot paths"): code on a thread that paces the game -
the EE thread and a port's overrides on it, the GS thread, VIF1's worker, the audio mixer, the presenter - writes no
line to stderr/stdout and opens no file itself; its lines go through ps2host::LogQueued (log_queue.h), whose writer
thread does the I/O. Option C splits its code into hot libraries; Option P marks the hot code where it is:

    // hot-path: <which thread>          on its own line right before a function head or a thread's lambda: the
                                         brace block that follows is hot (nested blocks included)
    ... fprintf(stderr, ...);  // hot-path-ok: <reason>     one line allowed, with its reason (rare, off by default)

In a hot block these are findings: fprintf/printf/vfprintf/puts/fputs/fputc/putc/putchar/fwrite/fflush (and their
std:: forms), std::cout/cerr/clog, fopen/freopen/_wfopen/_fsopen/CreateFile/std::ofstream/std::ifstream/
std::fstream, OutputDebugString, WriteConsole. Calls into other functions are not followed (as Option C's): mark the
callee too if it runs only there.

    python engine/tools/hot_path_io.py                      # the toolkit's host/ gpu/ sources
    python engine/tools/hot_path_io.py --game games/<g>     # and the port's port/*.cpp
    python engine/tools/hot_path_io.py --list               # the marked blocks, with their sizes

Exit 1 when there is a finding.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)

MARK = re.compile(r"^\s*//\s*hot-path:\s*(.*)$")
WAIVER = re.compile(r"//\s*hot-path-ok:\s*\S")
IO_CALL = re.compile(
    r"(?<![\w.>])(?:std::)?(fprintf|printf|vfprintf|vprintf|puts|fputs|fputc|putc|putchar|fwrite|fflush|"
    r"fopen|freopen|_wfopen|_fsopen|CreateFile[AW]?|OutputDebugString[AW]?|WriteConsole[AW]?)\s*\(")
IO_STREAM = re.compile(r"\bstd::(cout|cerr|clog)\b|\bstd::(ofstream|ifstream|fstream)\b")
SOURCES = (".cpp", ".cc", ".c", ".h", ".hpp", ".inc")


def strip_code(text: str) -> str:
    """Comments and string/char literals blanked (newlines and the // hot-path lines' text kept for the marks)."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("".join(c if c == "\n" else " " for c in text[i:j]))
            i = j
        elif text.startswith('R"', i) and re.match(r'R"([^(\s]*)\(', text[i:]):
            delim = re.match(r'R"([^(\s]*)\(', text[i:]).group(1)
            end = text.find(")" + delim + '"', i)
            j = n if end < 0 else end + len(delim) + 2
            out.append("".join(c if c == "\n" else " " for c in text[i:j]))
            i = j
        elif text[i] == "'" and i > 0 and text[i - 1].isalnum() and i + 1 < n and text[i + 1].isalnum():
            out.append(" ")             # a digit separator (500'000), not a character literal
            i += 1
        elif text[i] in "\"'":
            q, j = text[i], i + 1
            while j < n and text[j] != q and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            if j < n and text[j] == q:
                out.append(q + " " * (j - i - 1) + q)
                i = j + 1
            else:                       # unterminated on its line: blank to the line's end, keep the newline
                out.append(" " * (j - i))
                i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def hot_blocks(text: str):
    """[(mark line, what, start offset, end offset)] of each marked brace block (in the stripped code)."""
    code = strip_code(text)
    lines = text.split("\n")
    offsets, pos = [], 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1
    blocks = []
    for number, line in enumerate(lines):
        m = MARK.match(line)
        if not m:
            continue
        start = code.find("{", offsets[number] + len(line))
        if start < 0:
            blocks.append((number + 1, m.group(1).strip(), -1, -1))
            continue
        depth, end = 0, -1
        for k in range(start, len(code)):
            if code[k] == "{":
                depth += 1
            elif code[k] == "}":
                depth -= 1
                if depth == 0:
                    end = k
                    break
        blocks.append((number + 1, m.group(1).strip(), start, end))
    return code, blocks


def check_text(rel: str, text: str):
    """Findings [(rel, line, message)] and the blocks [(rel, mark line, what, lines)] of one source."""
    code, blocks = hot_blocks(text)
    raw_lines = text.split("\n")
    line_of = lambda p: code.count("\n", 0, p) + 1
    found, listed = [], []
    for mark, what, start, end in blocks:
        if start < 0 or end < 0:
            found.append((rel, mark, "// hot-path: mark without a brace block after it"))
            continue
        if not what:
            found.append((rel, mark, "// hot-path: say which thread (e.g. '// hot-path: VIF1 worker')"))
        listed.append((rel, mark, what, line_of(end) - line_of(start) + 1))
        body = code[start:end]
        for rx in (IO_CALL, IO_STREAM):
            for m in rx.finditer(body):
                line = line_of(start + m.start())
                if WAIVER.search(raw_lines[line - 1]):
                    continue
                found.append((rel, line, "%s in a hot path (%s): queue the line (ps2host::LogQueued, log_queue.h) or "
                                         "move the I/O off the thread; '// hot-path-ok: <reason>' if it must stay"
                              % (m.group(0).rstrip("( "), what or "unnamed")))
    return found, listed


def sources(roots):
    for root in roots:
        for here, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in (".git", "third_party", "build", "generated", "lifted", "tests")]
            for f in sorted(files):
                if f.endswith(SOURCES):
                    yield os.path.join(here, f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--game", help="also the port's sources (games/<g>/port)")
    ap.add_argument("--root", default=ENGINE, help="the toolkit (default: this one)")
    ap.add_argument("--list", action="store_true", help="the marked blocks too")
    a = ap.parse_args(argv)
    roots = [os.path.join(a.root, "host", "src"), os.path.join(a.root, "host", "include"), os.path.join(a.root, "gpu", "src")]
    if a.game:
        roots.append(os.path.join(a.game, "port"))
    found, listed = [], []
    base = os.path.abspath(os.path.join(a.root, ".."))
    for path in sources([r for r in roots if os.path.isdir(r)]):
        with open(path, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
        if "hot-path:" not in text:
            continue
        rel = os.path.relpath(path, a.root if not a.game or not path.startswith(os.path.abspath(a.game)) else base)
        f, l = check_text(rel.replace("\\", "/"), text)
        found += f
        listed += l
    if a.list:
        for rel, mark, what, size in listed:
            print("%s:%d: hot block (%s), %d lines" % (rel, mark, what, size))
    for rel, line, message in found:
        print("%s:%d: %s" % (rel, line, message))
    print("hot_path_io: %d finding(s) in %d marked block(s)" % (len(found), len(listed)))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
