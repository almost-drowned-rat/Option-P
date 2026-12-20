"""The standard measurement block of an Option P run: one leg's numbers in the same form for every port.

The maintainer 2026-12-14 (P's proposal 2, "ich nehme sie alle an"): every number that goes into
docs/option_p/perf_ledger.md comes as this block, pasted unchanged - so entries look alike, can be compared and
rerun. It reads only what the run wrote itself (the runtime's standard log lines), never what the script meant to
set:

  run.log   [settings] (the ini the game read), [frames] (pictures/s, thread busy, GPU busy), [speed] second lines,
            [gpu] texture filtering, [cores] CORE HINTS, [mash]
  cmd.txt   the exe's arguments (optional)
  gpu.csv   nvidia-smi samples: time, graphics clock MHz, memory clock, P state, GPU % (optional; rule: GPU clock in
            every timing series)
  cpu.csv   tools/cpu_clock.py samples: seconds, effective MHz, % of nominal (optional; the CPU clock likewise)

Usage: python tools/perf_block.py <leg folder> [--from-frame N] [--label TEXT] [--guard TEXT] [--game DIR]

The measure guard (toolkit_rules.md rule 6.2): a leg is REFUSED (exit 2, no block) when the [settings] line the
game itself wrote breaks a measuring rule - texture_filtering=accurate always, plus the game's game.json
"runkit": {"measure_guard": {...}} (the game found with --game, else the first game.json above the leg folder).
So a leg run by hand, outside tools/runkit.py, is caught too. Also refused (C.16, Option C's practices): a measured
part that never reached its content (fewer game pictures or VIF1 transfers a second than game.json "runkit":
{"content": ...}, default 10 and 1), and - where game.json names one in "runkit": {"cpu_clock": {"mhz": N}} - a CPU
clock off it (cpu.csv, tools/cpu_clock.py; always reported in the block). --allow-guard-break prints the block anyway, marked
GUARD BROKEN (a deliberate deviation, said in the ledger entry).
  --from-frame  only [frames] windows from this frame on (the measured part; default: the real-time part if the
                command line has --real-time-from, else all)
  --guard       the port's own measure guard result (GoW II: tools/m1/check_measure_leg.sh), copied into the block

Prints a block of a few lines; exit 1 if the log has no [frames] window to measure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

FRAMES = re.compile(r"^\[frames\] (\d+)-(\d+): ([\d.]+) s, game ([\d.]+) pictures a second")
VIF1 = re.compile(r"([\d.]+) VIF1 transfers a second")

# "The run reached its content" (C.16, Option C's G3 MinDraws, lessons_learned.md): a leg stuck in a menu, a black
# screen or a load shows few or no new pictures and no geometry - its numbers measure nothing. game.json
# "runkit": {"content": {"min_pictures": N, "min_vif1": N}} per second over the measured part.
CONTENT_DEFAULT = {"min_pictures": 10.0, "min_vif1": 1.0}
SPEED = re.compile(r"^\[speed\] second: ([\d.]+) %, (\d+) pictures, longest gap ([\d.]+) ms")


def field(line: str, name: str):
    m = re.search(re.escape(name) + r" (\d+)%", line)
    return int(m.group(1)) if m else None


def cpu_part(line: str) -> dict:
    m = re.search(r"CPU: (.*)$", line)
    out = {}
    if m:
        for part in m.group(1).split(", "):
            k = re.match(r"(.+) (\d+)%$", part.strip())
            if k:
                out[k.group(1)] = int(k.group(2))
    return out


# The measuring rules every leg must have run with, whatever the game (the maintainer 12-13: TEXTURE FILTERING
# ACCURATE for measuring).
UNIVERSAL_GUARD = {"texture_filtering": "accurate"}


def game_guard(leg: Path, game: Path | None) -> dict:
    """The game's measure_guard from its game.json (--game, else the first one above the leg folder)."""
    return dict(game_runkit(leg, game).get("measure_guard", {}))


def settings_seen(lines) -> dict:
    """The settings the game read: its first "[settings] <file>: key=value ..." line."""
    for line in lines:
        if line.startswith("[settings]") and ": " in line:
            body = line.split(": ", 1)[1]
            return dict(kv.split("=", 1) for kv in body.split() if "=" in kv)
    return {}


def setting_text(v) -> str:
    """A game.json value as pc_settings.ini has it: JSON true/false as 1/0 (str(True) is "True", which no setting
    reads as on), everything else as its text. runkit.py writes the ini with it, the guard compares with it."""
    if isinstance(v, bool):
        return "1" if v else "0"
    return str(v)


def guard_breaks(lines, wanted: dict) -> list:
    """Each wanted setting the game did not run with, as "key=seen (wanted v)"."""
    seen = settings_seen(lines)
    return ["%s=%s (wanted %s)" % (k, seen.get(k, "<not read>"), setting_text(v)) for k, v in wanted.items()
            if seen.get(k) != setting_text(v)]


def mean(xs):
    return statistics.fmean(xs) if xs else None


def game_runkit(leg: Path, game: Path | None) -> dict:
    """game.json's "runkit" block (--game, else the first game.json above the leg folder)."""
    places = [game] if game else [leg.resolve(), *leg.resolve().parents]
    for place in places:
        found = place / "game.json"
        if found.is_file():
            try:
                return dict(json.loads(found.read_text(encoding="utf-8")).get("runkit", {}))
            except (OSError, ValueError):
                return {}
    return {}


def slowest_share(windows, share: float = 0.2) -> float:
    """Pictures/s over the slowest `share` of the measured time: windows (pictures/s, seconds) from the slowest up
    until that much time is in, the last one in part - time-weighted. GoW II's success metric beside the mean
    (P 2026-12-17): the heavy stretches limit what a player sees; a lever can lift the mean and leave them."""
    total = sum(s for _, s in windows)
    if total <= 0:
        return 0.0
    want, took, pictures = share * total, 0.0, 0.0
    for p, s in sorted(windows):
        part = min(s, want - took)
        took += part
        pictures += p * part
        if took >= want:
            break
    return pictures / took


def measured_windows(lines, from_frame: int):
    """The [frames] lines of the measured part: [(start, end, seconds, pictures/s, VIF1/s or None)]."""
    out = []
    for line in lines:
        f = FRAMES.match(line)
        if f and int(f.group(1)) >= from_frame:
            v = VIF1.search(line)
            out.append((int(f.group(1)), int(f.group(2)), float(f.group(3)), float(f.group(4)),
                        float(v.group(1)) if v else None))
    return out


def content_breaks(windows, content: dict) -> list:
    """The measured part's pictures and geometry against the minimum: "the run reached its content"."""
    want = dict(CONTENT_DEFAULT, **(content or {}))
    seconds = sum(w[2] for w in windows)
    if not windows or seconds <= 0:
        return ["no measured [frames] window (did the run reach --real-time-from?)"]
    breaks = []
    pictures = sum(w[3] * w[2] for w in windows) / seconds
    if pictures < want["min_pictures"]:
        breaks.append("content: %.1f game pictures/s < %.1f (a menu, a load or a stop?)" % (pictures, want["min_pictures"]))
    vif = [w for w in windows if w[4] is not None]
    if vif:
        transfers = sum(w[4] * w[2] for w in vif) / sum(w[2] for w in vif)
        if transfers < want["min_vif1"]:
            breaks.append("content: %.1f VIF1 transfers/s < %.1f (no geometry drawn)" % (transfers, want["min_vif1"]))
    return breaks


def cpu_clock(leg: Path):
    """cpu.csv's median effective clock and percentage of nominal, or None (no file: the block says so)."""
    path = leg / "cpu.csv"
    if not path.exists():
        return None
    rows = []
    for line in path.read_text(encoding="ascii", errors="replace").splitlines()[1:]:
        parts = line.split(",")
        try:
            rows.append((float(parts[1]), float(parts[2]) if len(parts) > 2 and parts[2] else None))
        except (ValueError, IndexError):
            pass
    if not rows:
        return None
    percents = [p for _, p in rows if p is not None]
    return statistics.median(m for m, _ in rows), (statistics.median(percents) if percents else None)


def cpu_breaks(clock, want: dict | None) -> list:
    """game.json "runkit": {"cpu_clock": {"mhz": 3276, "tolerance_percent": 3}}: only runs at the same CPU clock
    compare (Option C: boost off for a night moved every timing). Without it the clock is only reported."""
    if not want or "mhz" not in want:
        return []
    if clock is None:
        return ["cpu clock: no cpu.csv (wanted %d MHz)" % want["mhz"]]
    tol = float(want.get("tolerance_percent", 3))
    if abs(clock[0] - want["mhz"]) > want["mhz"] * tol / 100.0:
        return ["cpu clock %.0f MHz, wanted %d +- %.0f %%" % (clock[0], want["mhz"], tol)]
    return []


def block(leg: Path, from_frame: int | None, label: str, guard: str) -> str | None:
    log = (leg / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()
    cmd_file = leg / "cmd.txt"
    cmd = cmd_file.read_text(encoding="utf-8", errors="replace").strip() if cmd_file.exists() else ""
    if from_frame is None:
        m = re.search(r"--real-time-from (\d+)", cmd)
        from_frame = int(m.group(1)) if m else 0

    windows, speeds, in_part = [], [], False
    for line in log:
        f = FRAMES.match(line)
        if f:
            in_part = int(f.group(1)) >= from_frame
            if in_part:
                windows.append((float(f.group(4)), line))
            continue
        s = SPEED.match(line)
        if s and in_part:
            speeds.append((float(s.group(1)), float(s.group(3))))
    if not windows:
        return None

    pics = [p for p, _ in windows]
    total_s = sum(float(FRAMES.match(l).group(3)) for _, l in windows)
    frames = sum(int(FRAMES.match(l).group(2)) - int(FRAMES.match(l).group(1)) for _, l in windows)
    mean_pics = sum(p * float(FRAMES.match(l).group(3)) for p, l in windows) / total_s
    threads: dict[str, list[int]] = {}
    for _, l in windows:
        for k, v in cpu_part(l).items():
            threads.setdefault(k, []).append(v)
    gpu_busy = [v for v in (field(l, "GPU busy") for _, l in windows) if v is not None]
    ee_idle = [v for v in (field(l, "EE idle") for _, l in windows) if v is not None]

    settings = next((l for l in log if l.startswith("[settings]")), "")
    kv = settings.split(": ", 1)[1] if ": " in settings else ""
    digest = hashlib.sha256(kv.encode()).hexdigest()[:12] if kv else "none"
    filtering = next((l.split("texture filtering", 1)[1].strip() for l in log
                      if l.startswith("[gpu] texture filtering")), "?")
    hints = next((l[len("[cores] "):] for l in log if l.startswith("[cores] CORE HINTS")), "CORE HINTS ?")
    mash = next((l for l in log if l.startswith("[mash]")), "")

    clock = ""
    csv = leg / "gpu.csv"
    if csv.exists():
        # runkit's nvidia-smi writes --format=csv: a header row, and units ("780 MHz", "9 %") - both read here
        # (the plain integers too); a leg's clock was "unreadable" for every runkit leg before (2026-12-14)
        # The columns by the header's names where there is one (runkit's five: clock in 1, busy in 4; the window
        # A/B's three: timestamp, clocks.gr, utilization.gpu - read as "unreadable" before, P 2026-12-17).
        pairs = []
        col_m, col_u = 1, 4
        for r in csv.read_text(errors="replace").splitlines():
            cells = r.split(",")
            names = [c.strip().lower() for c in cells]
            if any(n.startswith("clocks") or n.startswith("utilization") for n in names):
                col_m = next((i for i, n in enumerate(names) if n.startswith("clocks.gr") or
                              n.startswith("clocks.current.graphics")), col_m)
                col_u = next((i for i, n in enumerate(names) if n.startswith("utilization.gpu")), col_u)
                continue
            if len(cells) <= max(col_m, col_u):
                continue
            m, u = re.match(r"\s*(\d+)", cells[col_m]), re.match(r"\s*(\d+)", cells[col_u])
            if m and u:
                pairs.append((int(m.group(1)), int(u.group(1))))
        if pairs:
            mhz = [m for m, _ in pairs]
            busy = [m for m, u in pairs if u >= 20]
            which = "busy samples" if busy else "all samples: the GPU never 20 % busy"
            busy = busy or mhz
            clock = " | GPU clock %d MHz (%s, min %d)" % (round(mean(busy)), which, min(busy))
        else:
            clock = " | gpu.csv unreadable"
    cpu = cpu_clock(leg)
    if cpu is None:
        clock += " | CPU clock not sampled"
    else:
        clock += " | CPU clock %.0f MHz%s" % (cpu[0], " (%.0f %% of nominal)" % cpu[1] if cpu[1] is not None else "")

    lines = []
    head = "%s: " % label if label else ""
    slow = slowest_share([(p, float(FRAMES.match(l).group(3))) for p, l in windows])
    lines.append("%s**%.1f pictures/s** (%.2f ms), worst window %.1f, best %.1f, slowest 20 %% %.1f | %d frames from "
                 "frame %d, %.1f s" % (head, mean_pics, 1000.0 / mean_pics, min(pics), max(pics), slow, frames,
                                       from_frame, total_s))
    if speeds:
        sp = [s for s, _ in speeds]
        lines.append("game speed: mean %.1f %%, slowest second %.1f %% | longest gap %.1f ms"
                     % (mean(sp), min(sp), max(g for _, g in speeds)))
    busy_txt = ", ".join("%s %d %%" % (k, round(mean(v))) for k, v in threads.items())
    extra = []
    if gpu_busy:
        extra.append("GPU busy %d %%" % round(mean(gpu_busy)))
    if ee_idle:
        extra.append("EE idle %d %%" % round(mean(ee_idle)))
    lines.append("CPU busy: %s | %s%s" % (busy_txt or "?", ", ".join(extra) or "-", clock))
    lines.append("settings sha %s | texture filtering %s | %s%s"
                 % (digest, filtering, hints, " | mash auto" if "one_press_mash auto" in mash else ""))
    lines.append("leg %s%s" % (leg.resolve(), " | guard: " + guard if guard else ""))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("leg", type=Path)
    ap.add_argument("--from-frame", type=int)
    ap.add_argument("--label", default="")
    ap.add_argument("--guard", default="")
    ap.add_argument("--game", type=Path, help="the game's directory (game.json's measure_guard)")
    ap.add_argument("--allow-guard-break", action="store_true",
                    help="print the block although the measure guard is broken (marked GUARD BROKEN)")
    a = ap.parse_args(argv)
    lines = (a.leg / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()
    wanted = dict(UNIVERSAL_GUARD, **game_guard(a.leg, a.game))
    breaks = guard_breaks(lines, wanted)
    kit = game_runkit(a.leg, a.game)
    from_frame = a.from_frame
    if from_frame is None:
        cmd_file = a.leg / "cmd.txt"
        m = re.search(r"--real-time-from (\d+)", cmd_file.read_text(errors="replace")) if cmd_file.exists() else None
        from_frame = int(m.group(1)) if m else 0
    windows = measured_windows(lines, from_frame)
    if windows:                         # (no window at all: exit 1 below, as before)
        breaks += content_breaks(windows, kit.get("content"))
    breaks += cpu_breaks(cpu_clock(a.leg), kit.get("cpu_clock"))
    guard = a.guard
    if breaks:
        message = "measure guard broken: " + "; ".join(breaks)
        if not a.allow_guard_break:
            print("REFUSED: %s - %s" % (message, a.leg), file=sys.stderr)
            return 2
        guard = ("GUARD BROKEN: %s" % message) + (" | " + guard if guard else "")
    elif not guard:
        guard = "measure guard ok (%s)" % ", ".join("%s=%s" % kv for kv in wanted.items())
    text = block(a.leg, a.from_frame, a.label, guard)
    if text is None:
        print("no [frames] window to measure in %s" % (a.leg / "run.log"), file=sys.stderr)
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
