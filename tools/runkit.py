#!/usr/bin/env python3
"""A port's standard runs: boot, menu mapping, play session, perf leg, discovery rounds, lift - one tool for every game.

Every Option P port wrote these again as its own scripts (GoW 1 redid GoW II's; toolkit_rules.md rule 7). Here
they take the game's paths from game.json and the presses as arguments, and each run gets its own folder:

    games/<game>/build/runs/<name>/   the exe's copy, its own pc_settings.ini, memory card, cmd.txt, run.log
                                      (stdout + stderr in one), frames/, gpu.csv (leg), ram.bin (--dump-ram)

    python engine/tools/runkit.py --game games/<g> boot  [NAME] [--frames N] ...
    python engine/tools/runkit.py --game games/<g> map   [NAME] --log log_setvar --dump-ram --from 4900 ...
    python engine/tools/runkit.py --game games/<g> play  [--seconds 7200]
    python engine/tools/runkit.py --game games/<g> leg   NAME --real-from 4800 --seconds 120 [--vsync-off]
    python engine/tools/runkit.py --game games/<g> baseline [--real-from N] [--seconds S] [--only a,b] [--dry-run]
    python engine/tools/runkit.py --game games/<g> baseline --cop2-count
    python engine/tools/runkit.py --game games/<g> replay CAPTURE [--passes 30] [--scale 2]
    python engine/tools/runkit.py --game games/<g> discover [--rounds 8] [--frames 6000]
    python engine/tools/runkit.py --game games/<g> lift  [--structure] [--jobs 10]

Common options: --press BUTTON@FRAMES (repeatable, as the exe takes it; or ";"-separated in one), --setting KEY=VALUE
(repeatable: written into the run's pc_settings.ini), --press-file FILE (one press a line: a game's way into play).
game.json may give "runkit": {"presses": [...], "play_from": 4800, "measure_guard": {"key": "value"}}.

The kinds:
  boot      virtual time, GPU, windowed, a picture every 100 frames: does it start, where does it stop.
            pc_settings.ini = vsync=0 (virtual time) - or, with --clean (boot/map), NO pc_settings.ini at all: the
            port's own defaults, as a new player starts (tools/conformance.py's dump run).
  map       boot + pictures from --from every --every frames, log settings on (--log NAME -> NAME=1),
            --dump-ram: the EE's 32 MB as the run ends (a menu left open).
  (play and leg end with one line of tools/pipeline_hints.py --check: how far port/pipeline_hints.inc is behind.)
  (play, map and leg print the run's VU1 coverage - tools/vu_coverage.py: pairs in all, compiled, interpreted, the
  interpreter's most used entries; a WARNING with the next commands when the interpreter ran unasked.)
            --vu-record (play/map only, development - never a leg): the run records the VU microprograms it meets
            into vu_record.txt in its folder (headed by the executable's SHA-1); afterwards the complete new ones
            go into build/vu_programs.txt (vu_coverage.merge: same executable only, no duplicates, the old list
            kept whole). --vu-rebuild: then port.py build once, if the list grew (no loop).
                python engine/tools/runkit.py --game games/<g> map vurec --vu-record --frames 9000 --press ...
                python engine/tools/runkit.py --game games/<g> play --vu-record --vu-rebuild
  play      the person's session: real time, --audio, windowed, its folder build/play/ kept between sessions (its
            memory card is the player's saves: never cleared; the exe and its pc_settings.ini are refreshed).
  leg       one measurement for tools/perf_block.py: virtual time to --real-from (the game's way into play), then
            --seconds of real time; pc_settings.ini = V-Sync on (the default; --vsync-off for headroom) +
            texture_filtering=accurate (the measuring rule) + game.json's measure_guard + --setting; the [speed]
            lines on (PS2HOST_SPEED_LOG), gpu.csv from nvidia-smi every second (the GPU clock in every timing
            series), refused while an NVENC session (a stream) is open; then tools/perf_block.py prints the block
            (paste it unchanged) - it checks the measure guard against the [settings] line the game itself wrote
            and refuses a broken leg.
            --deck deck8t|deck4t: the same leg as a Steam Deck approximation (R68, with every perf measurement):
            the exe on 4 physical cores (both threads / one each), 800 lines in the leg's aspect, label = the
            variant, deck.txt in the folder. No clock cap (a power-plan change): the CPU stays too optimistic.
  baseline  the open levers ranked before anything is built (consolidation A.19): the standard leg once as it is
            (folder and label "baseline"), then once per variant of BASELINE_VARIANTS below (folder
            baseline_<variant>, label = the variant: its environment variables and settings on top of the same leg,
            the same --real-from and --seconds), then one table - the variants by the game's pictures a second and
            the GPU's time a picture against the baseline. A what-if's gain is an upper bound, never a gain; a
            profile variant's difference is the profile's own cost. Every leg is a leg: refused with a stream open,
            guarded by perf_block - and a leg that fails ends the series with no table (a ranking of some legs would
            read as the whole). --only a,b: those variants; --dry-run: each leg's command, environment and settings,
            nothing run. --cop2-count runs nothing either: the lifted sources' VU0 macro operations that reach
            lifted::Cop2Slow (the out-of-line decode), by operation and by function.
  replay    a GS capture (an F12 capture folder or its replay.bin) through the GPU renderer, timed passes, in the one
            replay environment (perf_ledger "How to measure"): GPU profile on, no trace (it draws unbatched),
            anisotropic 16 and the measure guard as --setting (a replay reads no pc_settings.ini), ACCURATE (the
            exe); the game's renderer defaults are the exe's own (game.json "setting_defaults", built in and applied
            before a replay too). Refused with a stream open; prints the "GPU n ms" lines (the number: a
            pass's wall time is a CPU floor); replay_env.txt in the folder.
  discover  port.py's build-and-run rounds (code copied at run time), with the presses into play.
  lift      lift.py --emit --csv (plain: bring-up; --structure for a release) with a memory guard: waits for
            --min-free GB of free RAM first, stops the lift's own processes below --kill-below GB.

Locks: a machine that shares one computer between several agents wraps runkit in its own lock (Option P's
maintainer: tools/private/runkit_locked.ps1). runkit takes none itself; `leg` should run alone.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
sys.path.insert(0, ENGINE)

from ps2decomp import game as game_config  # noqa: E402

sys.path.insert(0, HERE)
from perf_block import setting_text  # noqa: E402  (game.json values as the ini has them: true -> 1)
from perf_block import field, measured_windows  # noqa: E402  (baseline's table: the leg's own [frames] lines)
import cpu_clock  # noqa: E402  (the leg's cpu.csv)
import vu_coverage  # noqa: E402  (play/map/leg: the run's VU1 coverage; play/map --vu-record)

GRACE_SECONDS = 60          # past the exe's own --timeout before runkit stops it (a host bug then)


# ---- the machine ----
def free_ram_gb() -> float:
    """Free physical memory, GB (Windows: GlobalMemoryStatusEx; Linux: MemAvailable)."""
    if sys.platform == "win32":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong),
                        ("page_avail", ctypes.c_ulonglong), ("virt_total", ctypes.c_ulonglong),
                        ("virt_avail", ctypes.c_ulonglong), ("ext", ctypes.c_ulonglong)]
        s = Status()
        s.length = ctypes.sizeof(Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.avail / 2**30
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return float("inf")


def nvidia_smi() -> str | None:
    return shutil.which("nvidia-smi")


GPU_QUERY = "--query-gpu=timestamp,clocks.gr,clocks.mem,pstate,utilization.gpu"


class GpuSampler:
    """gpu.csv: nvidia-smi asked once a second, each answer written and flushed at once (--format=csv: the header
    row once, then the rows - what perf_block reads).

    Not `nvidia-smi -l 1 -f gpu.csv` any more (P 2026-12-19): that process buffers its file, and stopping it
    (terminate(): TerminateProcess on Windows) dropped the buffer - a short leg's gpu.csv stayed EMPTY (ZOE's boss
    legs, 71 s: "gpu.csv unreadable", no GPU clock), a long one lost its tail (GoW II's 150 s legs kept ~4 KB)."""

    def __init__(self, exe: str, path: str, interval: float = 1.0):
        self.exe, self.path, self.interval = exe, path, interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gpu.csv", daemon=True)
        self.rows = 0

    def start(self) -> "GpuSampler":
        self._thread.start()
        return self

    def ask(self, header: bool) -> str:
        """One answer of nvidia-smi ("" when it gives none)."""
        try:
            return subprocess.run([self.exe, GPU_QUERY, "--format=csv" if header else "--format=csv,noheader"],
                                  capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            return ""

    def _run(self) -> None:
        with open(self.path, "w", encoding="utf-8", newline="") as out:
            header = True
            while not self._stop.is_set():
                lines = [l for l in self.ask(header).splitlines() if l.strip()]
                if lines:
                    out.write("\n".join(lines) + "\n")
                    out.flush()
                    self.rows += len(lines) - (1 if header else 0)
                    header = False
                self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)


def stream_open(folder: str, what: str) -> int:
    """A timed run with a stream open: refused (returns the sessions), unless PS2_STREAM_OK=1 - then it runs, says
    so, and leaves stream.txt in the run's folder (returns 0). The maintainer, 2026-12-15: his PCSX2 reference numbers
    were taken with the stream open, so stream-open is the like-for-like condition; the stream costs GoW II's fight
    about 9-10 %, so a stream-open run compares only with stream-open runs."""
    sessions = nvenc_sessions()
    if not sessions:
        return 0
    if os.environ.get("PS2_STREAM_OK") != "1":
        print("%s refused: %d NVENC session(s) open (a stream) - the numbers would be invalid "
              "(PS2_STREAM_OK=1: run it, marked stream-open)" % (what, sessions))
        return sessions
    print("%s with a stream open (%d NVENC session(s), PS2_STREAM_OK=1): compare only with stream-open runs"
          % (what, sessions))
    with open(os.path.join(folder, "stream.txt"), "w", encoding="utf-8") as handle:
        handle.write("%d NVENC session(s) open as the run started\n" % sessions)
    return 0


def nvenc_sessions() -> int:
    """Open NVENC sessions (a game stream): a measurement then is invalid. 0 without nvidia-smi."""
    smi = nvidia_smi()
    if not smi:
        return 0
    try:
        out = subprocess.run([smi, "--query-gpu=encoder.stats.sessionCount", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout
        return sum(int(x) for x in re.findall(r"\d+", out))
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def kill_tree(pid: int) -> None:
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.killpg(os.getpgid(pid), 9)
        except OSError:
            pass


# ---- the game ----
def executable(game) -> str:
    # PS2_RUNKIT_EXE: another build of the same game in the same run (a released player build against the current
    # one, the same input and settings - P 2026-12-19, the release comparison).
    other = os.environ.get("PS2_RUNKIT_EXE")
    if other:
        if not os.path.isfile(other):
            raise SystemExit("PS2_RUNKIT_EXE names no file: %s" % other)
        return other
    target = os.path.basename(os.path.normpath(game.directory))
    base = game.path(os.path.join(game.build, "port", "cmake", target))
    for candidate in (base + ".exe", base):
        if os.path.isfile(candidate):
            return candidate
    raise SystemExit("no executable at %s(.exe): build first (port.py build)" % base)


def kit_config(game) -> dict:
    with open(game.path("game.json"), encoding="utf-8") as handle:
        return json.load(handle).get("runkit", {})


def presses(args, kit: dict) -> list:
    out = []
    source = list(args.press or [])
    if args.press_file:
        with open(args.press_file, encoding="utf-8") as handle:
            source += [line.strip() for line in handle if line.strip() and not line.startswith("#")]
    if not source and not args.no_default_presses:
        source = list(kit.get("presses", []))
    for item in source:
        out += [p.strip() for p in item.split(";") if p.strip()]
    return out


def settings_dict(items) -> dict:
    out = {}
    for item in items or []:
        for kv in item.split(";"):
            if "=" in kv:
                k, v = kv.split("=", 1)
                out[k.strip()] = v.strip()
    return out


def write_ini(path: str, values: dict) -> None:
    with open(path, "w", encoding="ascii", newline="\n") as handle:
        handle.write("# written by runkit.py %s\n" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
        for k, v in values.items():
            handle.write("%s=%s\n" % (k, setting_text(v)))


def fresh_folder(path: str, keep=()) -> None:
    """The run's folder emptied, except `keep` (names)."""
    if os.path.isdir(path):
        for entry in os.listdir(path):
            if entry in keep:
                continue
            full = os.path.join(path, entry)
            shutil.rmtree(full) if os.path.isdir(full) else os.remove(full)
    os.makedirs(path, exist_ok=True)


# ---- one run ----
# ---- the Steam Deck approximation (R68: every perf measurement also on a Deck-like CPU; ZOE's measure_deck.ps1 and
# God of War II's deck legs, 11-14 / 12-10) ----
DECK_CORES = 4              # the Deck's Zen 2: 4 cores, 8 threads
DECK_LINES = 800            # its panel: 1280x800


def core_threads() -> list:
    """[[logical CPU, ...] per physical core], from the OS (Windows: GetLogicalProcessorInformation; Linux: sysfs);
    without either, SMT pairs (0,1), (2,3) ... are assumed."""
    if sys.platform == "win32":
        try:
            class Info(ctypes.Structure):
                _fields_ = [("mask", ctypes.c_size_t), ("relationship", ctypes.c_int),
                            ("r0", ctypes.c_ulonglong), ("r1", ctypes.c_ulonglong)]
            size = ctypes.c_ulong(0)
            get = ctypes.windll.kernel32.GetLogicalProcessorInformation
            get(None, ctypes.byref(size))
            count = size.value // ctypes.sizeof(Info)
            buffer = (Info * count)()
            if get(buffer, ctypes.byref(size)):
                cores = [[bit for bit in range(64) if info.mask >> bit & 1] for info in buffer
                         if info.relationship == 0]                         # RelationProcessorCore
                if cores:
                    return cores
        except (AttributeError, OSError):
            pass
    found = {}
    for cpu in range(os.cpu_count() or 1):
        path = "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list" % cpu
        if os.path.exists(path):
            with open(path) as handle:
                found.setdefault(handle.read().strip(), []).append(cpu)
    if found:
        return sorted(found.values())
    n = os.cpu_count() or 1
    return [[c for c in (i, i + 1) if c < n] for i in range(0, n, 2)]


def deck_cpus(variant: str, cores: list) -> list:
    """The logical CPUs of the Deck variant: the last 4 cores (core 0 keeps the system's own work), both threads each
    (deck8t, the Deck's 4C/8T) or the first thread (deck4t, stricter: no SMT)."""
    chosen = cores[-DECK_CORES:] if len(cores) > DECK_CORES else cores
    return sorted(c for core in chosen for c in (core if variant == "deck8t" else core[:1]))


def deck_picture(ini: dict) -> dict:
    """The Deck panel's 800 lines in the leg's own aspect (a 4:3 game draws 1067x800 there, as ZOE's measurement)."""
    aspect = ini.get("aspect", "4:3")
    try:
        aw, ah = (float(x) for x in aspect.split(":"))
    except ValueError:
        aw, ah = 4.0, 3.0
    return {"aspect": aspect, "render_size_%s" % aspect: "%dx%d" % (round(DECK_LINES * aw / ah), DECK_LINES)}


class Affinity:
    """This process's CPUs limited while the exe starts (the exe and its threads inherit them), then restored."""

    def __init__(self, cpus):
        self.cpus, self.old = cpus, None

    def __enter__(self):
        if not self.cpus:
            return self
        if sys.platform == "win32":
            kernel = ctypes.windll.kernel32
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            handle = ctypes.c_void_p(kernel.GetCurrentProcess())
            process, system = ctypes.c_size_t(), ctypes.c_size_t()
            kernel.GetProcessAffinityMask(handle, ctypes.byref(process), ctypes.byref(system))
            self.old = process.value
            if not kernel.SetProcessAffinityMask(handle, ctypes.c_size_t(sum(1 << c for c in self.cpus))):
                raise SystemExit("--deck: SetProcessAffinityMask refused")
        else:
            self.old = os.sched_getaffinity(0)
            os.sched_setaffinity(0, set(self.cpus))
        return self

    def __exit__(self, *exc):
        if self.old is None:
            return
        if sys.platform == "win32":
            kernel = ctypes.windll.kernel32
            kernel.SetProcessAffinityMask(ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.c_size_t(self.old))
        else:
            os.sched_setaffinity(0, self.old)


def run_exe(game, folder: str, run_args: list, env_extra: dict, timeout: int, sample_gpu: bool,
            cpus=None, with_game: bool = True) -> int:
    exe = executable(game)
    copy = os.path.join(folder, os.path.basename(exe))
    shutil.copy2(exe, copy)
    full = list(run_args)
    if with_game:               # (a replay runs the exe on a capture alone: no executable, no disc)
        elf = game.elf_path
        disc = game.path(game.iso) if game.iso else ""
        full = [elf] + (["--disc", disc] if disc and os.path.exists(disc) else []) + full
    with open(os.path.join(folder, "cmd.txt"), "w", encoding="utf-8") as handle:
        handle.write(" ".join(full) + "\n")
    env = dict(os.environ, **env_extra)
    env.pop("PS2RT_EE_ROUND_NEAREST", None)     # as port.py: the game rounds as the console does
    gpu_sampler = None
    if sample_gpu and nvidia_smi():
        gpu_sampler = GpuSampler(nvidia_smi(), os.path.join(folder, "gpu.csv")).start()
    cpu_sampler = None
    if sample_gpu:          # (a timed run: the CPU clock beside the GPU's - cpu.csv, tools/cpu_clock.py; C.16)
        cpu_sampler = cpu_clock.Sampler(os.path.join(folder, "cpu.csv"))
        if not cpu_sampler.start():
            print("cpu clock: no source on this machine - the block says 'not sampled'")
            cpu_sampler = None
    start = time.monotonic()
    log_path = os.path.join(folder, "run.log")
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            with Affinity(cpus):         # (--deck: the exe starts on the Deck's cores and keeps them)
                proc = subprocess.Popen([copy] + full, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=(sys.platform != "win32"))
            try:
                code = proc.wait(timeout=timeout + GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                kill_tree(proc.pid)
                log.write("\n=== runkit ===\nkilled: the exe outlived its own --timeout by %ds (a host bug)\n"
                          % GRACE_SECONDS)
                code = 3
    finally:
        if gpu_sampler:
            gpu_sampler.stop()
        if cpu_sampler:
            cpu_sampler.stop()
    with open(log_path, encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    stopped = [l for l in text.splitlines() if l.startswith("stopped:")]
    planned = code == 2 and stopped and planned_stop(stopped[-1])
    print("== %s: exit %d%s, %d s; %s" % (os.path.basename(folder), code, " (the planned stop: runkit 0)" if planned else "",
                                           time.monotonic() - start, stopped[-1] if stopped else "no 'stopped:' line"))
    print("   %s" % log_path)
    # The exe ends every stopped run with 2, the planned one too (host.cpp: --until-frame reached): that one is
    # the run done as asked - 0 here, so a script can tell it from a stop in the game (GoW 1 2026-12-14).
    if code == 2 and stopped and planned_stop(stopped[-1]):
        return 0
    return code


def validation_env(log_path: str) -> dict:
    """The environment that loads the Khronos validation layer and sends its messages to log_path."""
    return {
        "VK_INSTANCE_LAYERS": "VK_LAYER_KHRONOS_validation",
        "VK_LOADER_LAYERS_ENABLE": "*validation",
        "VK_KHRONOS_VALIDATION_DEBUG_ACTION": "VK_DBG_LAYER_ACTION_LOG_MSG",
        "VK_KHRONOS_VALIDATION_REPORT_FLAGS": "error,warn",
        "VK_KHRONOS_VALIDATION_LOG_FILENAME": log_path,
    }


def validation_allowed(kind: str) -> None:
    """The validation layer only in a boot or map run: it slows the run, a leg's or a play session's numbers and
    feel would be wrong."""
    if kind in ("leg", "play"):
        raise SystemExit("--vk-validation: boot/map only (the layer slows the run: a leg's numbers would be wrong)")


def validation_counts(log_path: str, show: int = 5) -> tuple:
    """(errors, warnings, the first `show` distinct error lines) of a validation log; (None, 0, []) without one."""
    if not os.path.exists(log_path):
        return None, 0, []
    errors = warnings = 0
    first = []
    with open(log_path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if "Validation Error" in line:
                errors += 1
                text = line.strip()[:220]
                if len(first) < show and text not in first:
                    first.append(text)
            elif "Validation Warning" in line or "Validation Performance Warning" in line:
                warnings += 1
    return errors, warnings, first


def planned_stop(line: str) -> bool:
    """The exe's "stopped:" line for a run that ended where it was told to (--until-frame)."""
    return line.startswith("stopped: frame ") and line.rstrip().endswith("reached (--until-frame)")


def recording_allowed(args, kind: str) -> None:
    """--vu-record in a development run only (play, map): recording slows VU1 several times over (6 ns a pair
    against 1.55, 2026-12-10), so a leg with it would measure the recorder."""
    exe_args = args.exe_args or []
    if (args.vu_record or args.vu_rebuild) and kind not in ("play", "map"):
        raise SystemExit("--vu-record/--vu-rebuild: play or map only (development: a recording run is no measurement)")
    if args.vu_rebuild and not args.vu_record:
        raise SystemExit("--vu-rebuild: with --vu-record (it builds once when the recording added programs)")
    if "--vu-record" in exe_args:
        raise SystemExit("--vu-record: runkit's own option (play/map), not an exe option - it keeps the recording "
                         "apart from build/vu_programs.txt until it is checked")


# ---- the kinds ----
def cmd_run(args, game) -> int:
    kit = kit_config(game)
    kind = args.kind
    name = args.name or kind
    recording_allowed(args, kind)     # (before the folder is cleared)
    folder = game.path(os.path.join(game.build, "play" if kind == "play" else os.path.join("runs", name)))
    if kind == "play":
        fresh_folder(folder, keep=("memcard", "pc_settings.ini"))     # the player's saves and his settings stay
    else:
        fresh_folder(folder)
    ini = {}
    if args.clean:
        # a truly clean folder: NO pc_settings.ini, the port's own defaults (conformance reads them)
        if kind in ("leg", "play"):
            raise SystemExit("--clean: boot/map only (a leg needs its measure guard, play keeps his settings)")
        if args.setting or args.log:
            raise SystemExit("--clean writes no pc_settings.ini: --setting/--log contradict it")
    elif kind == "leg":
        ini["vsync"] = "0" if args.vsync_off else "1"
        ini["texture_filtering"] = "accurate"
        ini.update(kit.get("measure_guard", {}))
    elif kind in ("boot", "map"):
        ini["vsync"] = "0"
    for log_name in args.log or []:
        ini[log_name] = "1"
    ini.update(settings_dict(args.setting))
    cpus = None
    if args.deck:
        if kind != "leg":
            raise SystemExit("--deck: a leg's option (the Deck approximation of a measurement)")
        cpus = deck_cpus(args.deck, core_threads())
        picture = deck_picture(ini)
        for key, value in picture.items():
            ini.setdefault(key, value)           # (a --setting of the leg's own wins)
        note = ("Steam Deck approximation %s: CPUs %s (%d of %d cores%s), picture %s %s. No clock cap: the CPU stays "
                "TOO OPTIMISTIC (clock, 16 MB L3, memory); GPU times are this GPU's, not the Deck's iGPU (it needs "
                "roughly 3x) - compare GPU time per frame." % (
                    args.deck, ",".join(map(str, cpus)), min(DECK_CORES, len(core_threads())), len(core_threads()),
                    ", both threads" if args.deck == "deck8t" else ", one thread each",
                    ini["aspect"] if "aspect" in ini else picture["aspect"],
                    ini.get("render_size_%s" % picture["aspect"])))
        with open(os.path.join(folder, "deck.txt"), "w", encoding="utf-8") as handle:
            handle.write(note + "\n")
        print(note)
        if not args.label:
            args.label = args.deck
    ini_path = os.path.join(folder, "pc_settings.ini")
    if args.clean:
        pass
    elif kind != "play" or not os.path.exists(ini_path) or args.setting:
        write_ini(ini_path, ini)

    run_args = ["--gpu", "--window", "--memcard", os.path.join(folder, "memcard")]
    env = {}
    if kind == "play":
        run_args += ["--audio"]
        timeout = args.seconds or 7200
    elif kind == "leg":
        real_from = args.real_from or kit.get("play_from")
        if not real_from:
            raise SystemExit("leg: --real-from N (or game.json runkit.play_from): the frame where play starts")
        seconds = args.seconds or 120
        # --frame-times: the [frames] lines perf_block reads (one every N blanks; 60 = a second at 60 Hz, as the
        # ports' measured runs) - without it a leg printed no block at all (GoW 1's first leg, 2026-12-14).
        run_args += ["--virtual-time", "--real-time-from", str(real_from),
                     "--until-frame", str(real_from + 60 * seconds),
                     "--frame-times", str(args.frame_times or kit.get("frame_times", 60))]
        timeout = seconds + (args.timeout or 300)
        env["PS2HOST_SPEED_LOG"] = "1"
    else:
        frames = args.frames or (3000 if kind == "boot" else 9000)
        run_args += ["--virtual-time", "--until-frame", str(frames)]
        timeout = args.timeout or 1800
        every = args.every or (100 if kind == "boot" else 20)
        os.makedirs(os.path.join(folder, "frames"), exist_ok=True)
        run_args += ["--frames", os.path.join(folder, "frames"), "--frames-every", str(every)]
        if args.from_frame:
            run_args += ["--frames-from", str(args.from_frame)]
    validation_log = None
    if args.vk_validation:
        # The Khronos validation layer for this run (consolidation A.21: after every renderer change, one boot or map
        # with it, then one real-time leg without it). The loader takes the layer from the environment - nothing in
        # the exe changes; the layer writes its messages to a file in the run folder, counted after the run. Not for a
        # leg: the layer costs time, the numbers would mean nothing.
        validation_allowed(kind)
        validation_log = os.path.join(folder, "vk_validation.txt")
        env.update(validation_env(validation_log))
    if args.dump_ram:
        run_args += ["--dump-ram", os.path.join(folder, "ram.bin")]
    run_args += ["--timeout", str(timeout)]
    for p in presses(args, kit):
        run_args += ["--press", p]
    record = None
    if args.vu_record:
        record = os.path.join(folder, "vu_record.txt")
        vu_coverage.start_record(record, game.elf_path, "(runkit %s %s)" % (kind, name))
        run_args += ["--vu-record", record]
    run_args += args.exe_args or []
    env.update(settings_dict(args.env))         # (--env: a what-if or profile switch, as baseline's variants)

    if kind == "leg":
        if stream_open(folder, "leg"):
            return 4
    code = run_exe(game, folder, run_args, env, timeout, sample_gpu=(kind == "leg"), cpus=cpus)
    if validation_log:
        errors, warnings, first = validation_counts(validation_log)
        if errors is None:
            print("validation: no layer output (%s missing) - is the Vulkan SDK's validation layer installed?"
                  % validation_log)
            return 6
        print("validation: %d error(s), %d warning(s) (%s)" % (errors, warnings, validation_log))
        for line in first:
            print("  " + line)
        if errors:
            return 6
    if kind in ("play", "map", "leg"):
        coverage_note(game, folder, run_args)
    if record:
        grown = record_merge(game, record)
        rebuild = [sys.executable, os.path.join(HERE, "port.py"), "--game", game.directory, "build"]
        if grown and args.vu_rebuild:
            print("vu record: the list grew - building once: %s" % " ".join(rebuild))
            built = subprocess.call(rebuild)
            print("vu record: build exit %d; compare the same input WITHOUT --vu-record (the recorder slows VU1)"
                  % built)
            if built:
                return built
        elif grown:
            print("vu record: build it in (once): %s - then the same input without --vu-record" % " ".join(rebuild))
    if kind in ("play", "leg"):
        hints_note(game)
    if kind == "leg":
        # perf_block checks the measure guard itself (texture_filtering=accurate + game.json's measure_guard,
        # against the [settings] line the game wrote) and refuses a broken leg (exit 2).
        block = [sys.executable, os.path.join(HERE, "perf_block.py"), folder, "--game", game.directory]
        if args.label:
            block += ["--label", args.label]
        if subprocess.call(block) == 2:
            return 5
    return code


# ---- replay: a GS capture through the GPU renderer, in the one replay environment (consolidation A.17) ----
# The toolkit's part of a measured replay (perf_ledger "How to measure"): the GPU, the timed passes, the GPU profile
# (its "GPU n ms" totals are the number - a pass's wall time is a CPU floor), no trace (it draws one at a time: a fake
# "31->01 conversion 4 %" once). Texture filtering ACCURATE the exe forces itself (SetMeasuring).
REPLAY_ENV = {"PS2HOST_REPLAY_GPU": "1", "PS2HOST_GPU_PROFILE": "1", "PS2HOST_REPLAY_TRACE": "0"}
REPLAY_SETTINGS = {"anisotropic": "16"}     # replays ignore pc_settings.ini: the measuring value as --setting
REPLAY_LINES = re.compile(r"^gs-replay: (GPU [0-9.]+ ms|counts of|.*a pass|prompt rules)")


def replay_file(capture: str) -> str:
    """A replay.bin, or a capture folder holding one."""
    path = os.path.join(capture, "replay.bin") if os.path.isdir(capture) else capture
    if not os.path.exists(path):
        raise SystemExit("replay: no replay.bin at %s" % path)
    return os.path.abspath(path)


def replay_plan(kit: dict, args, setting_defaults=None) -> tuple:
    """(environment, settings, notes) of a replay: the toolkit's fixed part, the measure guard's settings,
    anisotropic 16, and --setting last. The game's renderer defaults are the exe's own: game.json "setting_defaults"
    (alpha_test, feedback, vif1_split, palette_baked) is built in and applied before a replay too (consolidation
    A.18) - no second list here."""
    env = dict(REPLAY_ENV)
    notes = []
    if not setting_defaults:
        notes.append("note: game.json has no setting_defaults - the replay draws with the toolkit's renderer "
                     "defaults (a port's own Set...Default calls do not run in a replay); a game shipping others "
                     "names them there: alpha_test, feedback, vif1_split, palette_baked")
    env["PS2HOST_REPLAY_REPEAT"] = str(args.passes)
    if args.scale:
        env["PS2HOST_REPLAY_SCALE"] = str(args.scale)
    if args.trace:
        env.pop("PS2HOST_REPLAY_TRACE")          # the trace (trace.txt): draws unbatched - pictures, not timings
        notes.append("note: --trace - the first pass draws one at a time; read the pictures, not the times")
    settings = dict(REPLAY_SETTINGS)
    settings.update({k: setting_text(v) for k, v in kit.get("measure_guard", {}).items()})
    settings.update(settings_dict(args.setting))
    return env, settings, notes


def cmd_replay(args, game) -> int:
    kit = kit_config(game)
    replay = replay_file(args.name_or_capture)
    name = args.out_name or "replay_" + os.path.basename(os.path.dirname(replay) or "capture")
    folder = game.path(os.path.join(game.build, "runs", name))
    fresh_folder(folder)
    env, settings, notes = replay_plan(kit, args, getattr(game, "setting_defaults", None))
    for note in notes:
        print(note)
    run_args = []
    for key, value in settings.items():
        run_args += ["--setting", "%s=%s" % (key, value)]
    run_args += ["--gs-replay", replay, os.path.join(folder, "out")]
    with open(os.path.join(folder, "replay_env.txt"), "w", encoding="utf-8") as handle:
        handle.write("".join("%s=%s\n" % item for item in sorted(env.items())))
    if not args.trace and stream_open(folder, "replay"):
        return 4
    code = run_exe(game, folder, run_args, env, args.timeout or 1800, sample_gpu=not args.trace, with_game=False)
    with open(os.path.join(folder, "run.log"), encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if REPLAY_LINES.match(line):
                print("   " + line.rstrip()[:300])
    return code


# ---- baseline: the standard leg, then one leg per what-if / profile switch, ranked (consolidation A.19) ----
# name -> (environment variables, pc_settings.ini settings, what it bounds). One line adds a variant; each switch is
# the host's or the renderer's own (the file and line that reads it beside it - a renamed switch would run a second
# baseline and rank it as "no gain").
BASELINE_VARIANTS = {
    # host/src/spu2.cpp:763, :898 (set = on): no voice worked out, no reverb - silence
    "no_mix": ({"PS2HOST_SPU_NO_MIX": "1"}, {},
               "what-if: SPU2's mix gone - the upper bound of a SIMD mix or of the mix off the EE thread"),
    # gpu/src/gpu.cpp:228, gpu/src/vulkan_display.cpp:1163, host/src/gpu_bridge.cpp:6471 (set = on)
    "gpu_profile": ({"PS2HOST_GPU_PROFILE": "1"}, {},
                    "profile, no bound: the renderer's \"GPU n ms\" line by kind of work, every 300 frames"),
    # host/src/profile.cpp:148 (set = on), the line: host/src/host.cpp:879. Not PS2HOST_PROFILE: that one is a FILE
    # name (host/src/timeline.cpp:46) and records every thread's timeline too - a file called "1" and its cost.
    # The sections are whole (IOP, SPU2): the host has no share per IRX.
    "sections": ({"PS2HOST_TIMED": "1"}, {},
                 "profile, no bound: the run's \"time:\" line - each host section's share (IOP and SPU2 whole)"),
    # gpu/src/gs_renderer.cpp:292-296 (the value "nobreak"; the same switch as PS2HOST_GPU_ALPHA_TEST_FAST=1). A port
    # that sets ALPHA TEST FAST itself (GpuSetAlphaTestFast: God of War II) runs it already: no difference there.
    "nobreak": ({"PS2HOST_GPU_WHATIF": "nobreak"}, {},
                "what-if: no batch ends at a two-pass alpha test - the upper bound of an exact alpha test without them"),
}
# What a profile variant wrote, shown under the table: the last such line of its run.log.
BASELINE_SHOWN = {"gpu_profile": re.compile(r"^\[gpu\] frame \d+: GPU \d+ ms:"), "sections": re.compile(r"^time: ")}


def baseline_legs(args, game) -> list:
    """The series' legs, the baseline first: {"name" (the run's folder), "label", "env", "settings", "bounds",
    "argv" (the leg as runkit's own command line: what runs, and what --dry-run prints)}."""
    kit = kit_config(game)
    chosen = list(BASELINE_VARIANTS)
    if args.only:
        chosen = [v.strip() for v in args.only.split(",") if v.strip()]
        unknown = [v for v in chosen if v not in BASELINE_VARIANTS]
        if unknown:
            raise SystemExit("baseline: no variant %s (there are: %s)" % (", ".join(unknown), ", ".join(BASELINE_VARIANTS)))
    real_from = args.real_from or kit.get("play_from")
    if not real_from:
        raise SystemExit("baseline: --real-from N (or game.json runkit.play_from): the frame where play starts")
    seconds = args.seconds or 120
    # Every leg gets both numbers spelled out: the same part of the game, whatever a default becomes later.
    shared = ["--real-from", str(real_from), "--seconds", str(seconds)]
    for p in args.press or []:
        shared += ["--press", p]
    if args.press_file:
        shared += ["--press-file", args.press_file]
    if args.no_default_presses:
        shared += ["--no-default-presses"]
    if args.timeout:
        shared += ["--timeout", str(args.timeout)]
    if args.vsync_off:
        shared += ["--vsync-off"]
    if args.frame_times:
        shared += ["--frame-times", str(args.frame_times)]
    for item in args.setting or []:
        shared += ["--setting", item]
    legs = []
    for variant in [None] + chosen:
        env, settings, bounds = BASELINE_VARIANTS[variant] if variant else ({}, {}, "the leg as it is")
        name = "baseline_" + variant if variant else "baseline"
        argv = ["--game", game.directory, "leg", name] + shared + ["--label", variant or "baseline"]
        for key, value in env.items():
            argv += ["--env", "%s=%s" % (key, value)]
        for key, value in settings.items():          # (after --setting: the variant's own value wins)
            argv += ["--setting", "%s=%s" % (key, value)]
        legs.append({"name": name, "label": variant or "baseline", "env": dict(env), "settings": dict(settings),
                     "bounds": bounds, "argv": argv, "real_from": real_from, "seconds": seconds})
    return legs


def leg_numbers(folder: str, from_frame: int):
    """A finished leg's (game pictures a second, GPU busy % or None, GPU ms a picture or None) over its measured
    [frames] windows, time-weighted as perf_block's block; None without a window."""
    with open(os.path.join(folder, "run.log"), encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines()
    windows = measured_windows(lines, from_frame)
    seconds = sum(w[2] for w in windows)
    if not windows or seconds <= 0:
        return None
    pictures = sum(w[3] * w[2] for w in windows) / seconds
    busy, busy_seconds = 0.0, 0.0
    wanted = {(w[0], w[1]) for w in windows}
    for line in lines:
        m = re.match(r"^\[frames\] (\d+)-(\d+): ([\d.]+) s", line)
        if m and (int(m.group(1)), int(m.group(2))) in wanted:
            share = field(line, "GPU busy")
            if share is not None:
                busy += share * float(m.group(3))
                busy_seconds += float(m.group(3))
    if not busy_seconds or pictures <= 0:
        return pictures, None, None
    share = busy / busy_seconds
    return pictures, share, share * 10.0 / pictures          # (% of a second -> ms, over the pictures in it)


def baseline_table(rows: list) -> str:
    """rows: [(label, bounds, numbers of leg_numbers)], the baseline first. The variants by pictures a second, the
    best first; each against the baseline."""
    base = rows[0][2]
    out = ["%-12s %10s %8s %8s %9s %12s %8s  %s" % ("variant", "pictures/s", "vs base", "ms", "GPU busy",
                                                    "GPU ms/pict.", "vs base", "what it bounds")]
    for label, bounds, (pictures, share, gpu_ms) in [rows[0]] + sorted(rows[1:], key=lambda r: -r[2][0]):
        first = label == rows[0][0]
        out.append("%-12s %10.1f %8s %8.2f %9s %12s %8s  %s" % (
            label, pictures, "-" if first else "%+.1f %%" % (100.0 * (pictures - base[0]) / base[0]),
            1000.0 / pictures if pictures else 0.0,
            "-" if share is None else "%.0f %%" % share, "-" if gpu_ms is None else "%.2f" % gpu_ms,
            "-" if first or gpu_ms is None or base[2] is None else "%+.2f" % (gpu_ms - base[2]), bounds))
    return "\n".join(out)


def cmd_baseline(args, game, parser) -> int:
    if args.cop2_count:
        return cop2_count(game)
    legs = baseline_legs(args, game)
    if args.dry_run:
        for leg in legs:
            print("leg %s: folder %s, label %s" % (leg["name"], game.path(os.path.join(game.build, "runs", leg["name"])),
                                                  leg["label"]))
            print("  env: %s" % (" ".join("%s=%s" % kv for kv in leg["env"].items()) or "-"))
            print("  settings: %s" % (" ".join("%s=%s" % kv for kv in leg["settings"].items()) or "-"))
            print("  python %s %s" % (os.path.join(HERE, "runkit.py"), " ".join(leg["argv"])))
        return 0
    rows = []
    for index, leg in enumerate(legs):
        print("== baseline series %d/%d: %s (%s)" % (index + 1, len(legs), leg["label"], leg["bounds"]))
        code = cmd_run(parser.parse_args(leg["argv"]), game)
        folder = game.path(os.path.join(game.build, "runs", leg["name"]))
        numbers = leg_numbers(folder, leg["real_from"]) if code == 0 else None
        if numbers is None:
            # A refused leg (4: a stream; 5: the measure guard), a stop in the game or a leg without a measured
            # window: the series ends here, with no table - the legs so far keep their own blocks above.
            print("baseline series STOPPED at leg %s (%d of %d, exit %d): no ranking - a table of %d legs would read "
                  "as the whole series" % (leg["name"], index + 1, len(legs), code, index))
            return code or 1
        rows.append((leg["label"], leg["bounds"], numbers))
    print()
    print("baseline series: real time from frame %d, %d s, V-Sync %s; %d legs, each with its block above"
          % (legs[0]["real_from"], legs[0]["seconds"], "off" if args.vsync_off else "on (at its cap no what-if shows)",
             len(legs)))
    print(baseline_table(rows))
    for leg in legs:
        shown = BASELINE_SHOWN.get(leg["label"])
        if not shown:
            continue
        path = game.path(os.path.join(game.build, "runs", leg["name"], "run.log"))
        with open(path, encoding="utf-8", errors="replace") as handle:
            found = [line.rstrip() for line in handle if shown.match(line)]
        print("%s: %s" % (leg["label"], found[-1][:2000] if found else "its line is not in %s" % path))
    return 0


# ---- the static count: VU0 macro operations on the slow path (B.L40) ----
# The lifter writes every arithmetic COP2 instruction as `Cop2(c, 0xWORDu);  /* vname.dest operands */`
# (ps2decomp/lift.py _cop2; structure.py turns some into Cop2NoFlags or a MacroChain<...>: FMACs, the fast path).
# lifted::Cop2 (runtime/include/ps2rt/lifted.h) is inline and decides by the word, a constant at the site: an FMAC
# form runs inline (MacroFmac), Cop2Quick's six run inline, every other word goes to lifted::Cop2Slow
# (runtime/src/vu0.cpp: decoded as it runs, the rounding mode set and set back). So the marker is the word itself.
# As the SSE build has it (PS2RT_VU_SSE): without it every FMAC is slow too.
_LIFTED_FUNCTION = re.compile(r"^void F_([0-9A-F]{8})\(lifted::Context& c\) \{")      # (as tools/port.py's)
_COP2_SITE = re.compile(r"\bCop2\(c, 0x([0-9A-Fa-f]{8})u\);(?:\s*/\* (\S+))?")
_COP2_OUT_OF_LINE = re.compile(r"\b(Cop2Move|Vcallms)\(c\b[^;]*;(?:\s*/\* (\S+))?")


def cop2_quick(word: int) -> bool:
    """lifted.h's Cop2Quick: vnop, vwaitq, vmove, vmr32, vabs, vftoi0 - inline, no Cop2Slow."""
    if (word & 0x3F) < 0x3C:
        return False
    return ((word & 3) | ((word >> 4) & 0x7C)) in (0x2F, 0x3B, 0x30, 0x31, 0x1D, 0x14)


def cop2_slow(word: int) -> bool:
    """Whether lifted::Cop2 hands this word to Cop2Slow."""
    from ps2decomp import structure          # (its _fmac_form mirrors lifted.h's FmacFormOf: one copy, not two)
    return not structure._fmac_form(word) and not cop2_quick(word)


def lifted_folders(game) -> list:
    """The game's src/lifted and each overlay's (as tools/port.py finds them: beside `generated`)."""
    parts = [game] + [game_config.load(game.path(relative)) for relative in game.overlays]
    return [part.path(os.path.join(os.path.dirname(part.generated), "lifted")) for part in parts]


def cop2_sites(folder: str) -> tuple:
    """(slow, other) of a lifted folder: slow {operation: [function, ...]} one entry a Cop2Slow site, other the same
    for the out-of-line moves and microprogram calls (cfc2 / ctc2 through Cop2Move, vcallms: not Cop2Slow)."""
    slow, other = {}, {}
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".cpp"):
            continue
        function = None
        with open(os.path.join(folder, name), encoding="utf-8", errors="replace") as handle:
            for line in handle:
                start = _LIFTED_FUNCTION.match(line)
                if start:
                    function = start.group(1)
                    continue
                for m in _COP2_SITE.finditer(line):
                    word = int(m.group(1), 16)
                    if cop2_slow(word):
                        op = (m.group(2) or "funct_%02X" % (word & 0x3F)).split(".")[0]
                        slow.setdefault(op, []).append(function)
                for m in _COP2_OUT_OF_LINE.finditer(line):
                    other.setdefault(m.group(2) or m.group(1), []).append(function)
    return slow, other


def cop2_count(game) -> int:
    slow, other = {}, {}
    for folder in lifted_folders(game):
        if not os.path.isdir(folder):
            if folder == lifted_folders(game)[0]:
                raise SystemExit("no translated sources in %s: run lift.py --emit first" % folder)
            print("no translated sources in %s (an overlay not lifted): not counted" % folder)
            continue
        # A function's address counts once a folder: overlays loaded at the same address have functions of the
        # same names (port.py), so the folder is part of who it is.
        found_slow, found_other = cop2_sites(folder)
        for found, into in ((found_slow, slow), (found_other, other)):
            for op, functions in found.items():
                into.setdefault(op, []).extend((folder, f) for f in functions)
    functions = {f for sites in slow.values() for f in sites}
    print("COP2 slow path (lifted::Cop2Slow): %d functions, %d sites, %d operations"
          % (len(functions), sum(len(s) for s in slow.values()), len(slow)))
    for op, sites in sorted(slow.items(), key=lambda item: (-len(item[1]), item[0])):
        print("  %-10s %6d sites in %5d functions" % (op, len(sites), len(set(sites))))
    if other:
        print("out of line, not Cop2Slow: %s" % ", ".join(
            "%s %d sites in %d functions" % (op, len(sites), len(set(sites)))
            for op, sites in sorted(other.items(), key=lambda item: (-len(item[1]), item[0]))))
    print("(static sites, not how often they run: PS2RT_COP2_STATS=1 counts Cop2Slow's calls in a run)")
    return 0


def coverage_note(game, folder: str, run_args: list) -> None:
    """After a played, mapped or measured run: its VU1 coverage (tools/vu_coverage.py) - a few lines; it never changes
    the run's result."""
    log = os.path.join(folder, "run.log")
    try:
        with open(log, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except OSError:
        text = ""
    cov = vu_coverage.coverage(text, " ".join(str(a) for a in run_args))
    print("\n".join(vu_coverage.report_lines(cov, game.directory)))


def record_merge(game, record: str) -> bool:
    """A recording run's programs into build/vu_programs.txt (checked, no duplicates, the old list kept): True when
    the list grew. A refused recording (another executable) says why and changes nothing."""
    manifest = game.path(os.path.join(game.build, "vu_programs.txt"))
    try:
        result = vu_coverage.merge(record, manifest, game.elf_path)
    except SystemExit as refused:
        print(refused)
        return False
    print("\n".join(vu_coverage.merge_lines(result, record, manifest)))
    return result["added"] > 0


def hints_note(game) -> None:
    """After a played run or a leg (they keep gpu_pipelines.txt): how far port/pipeline_hints.inc is behind the
    runs' lists (tools/pipeline_hints.py --check, toolkit rule 6) - one line; it never changes the run's result. A
    release regenerates the list: python engine/tools/pipeline_hints.py --game <g>."""
    cmd = [sys.executable, os.path.join(HERE, "pipeline_hints.py"), "--game", game.directory, "--check"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        print("pipeline hints: not checked (%s)" % e)
        return
    lines = (out.stdout + out.stderr).strip().splitlines()
    print(lines[0] if lines else "pipeline hints: no answer from pipeline_hints.py")


def cmd_discover(args, game) -> int:
    kit = kit_config(game)
    card = game.path(os.path.join(game.build, "port", "discover_memcard"))
    os.makedirs(card, exist_ok=True)
    extra = ["--virtual-time", "--gpu", "--window", "--until-frame", str(args.frames or 3000),
             "--timeout", str(args.timeout or 900), "--memcard", card]
    for p in presses(args, kit):
        extra += ["--press", p]
    cmd = [sys.executable, "-u", os.path.join(HERE, "port.py"), "--game", game.directory,
           "--rounds", str(args.rounds), "all", "--"] + extra
    print(" ".join(cmd))
    return subprocess.call(cmd)


def cmd_lift(args, game) -> int:
    said = False
    while free_ram_gb() < args.min_free:
        if not said:
            print("lift waits: free RAM %.1f GB < %.1f GB" % (free_ram_gb(), args.min_free))
            said = True
        time.sleep(60)
    cmd = [sys.executable, "-u", os.path.join(HERE, "lift.py"), "--game", game.directory, "--emit", "--csv",
           "--jobs", str(args.jobs)]
    if args.structure:
        cmd.append("--structure")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PS2_LIFT_COMPILE_JOBS=str(args.compile_jobs or args.jobs))
    log_path = game.path(os.path.join(game.build, "lift_runkit.log"))
    print("%s  (log %s, free RAM %.1f GB)" % (" ".join(cmd), log_path, free_ram_gb()))
    start = time.monotonic()
    killed = threading.Event()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                start_new_session=(sys.platform != "win32"))

        def guard() -> None:
            while proc.poll() is None:
                if free_ram_gb() < args.kill_below:
                    killed.set()
                    kill_tree(proc.pid)
                    return
                time.sleep(30)

        threading.Thread(target=guard, daemon=True).start()
        code = proc.wait()
    minutes = (time.monotonic() - start) / 60
    if killed.is_set():
        print("MEMORY GUARD: free RAM below %.1f GB - the lift's processes stopped after %.0f min"
              % (args.kill_below, minutes))
        return 6
    print("lift exit %d, %.0f min, free RAM %.1f GB" % (code, minutes, free_ram_gb()))
    return code


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    game_config.add_argument(ap)
    sub = ap.add_subparsers(dest="kind", required=True)

    def common(p, named=True):
        if named:
            p.add_argument("name", nargs="?", help="the run's folder name under build/runs (default: the kind)")
        p.add_argument("--press", action="append", help="BUTTON@FRAMES as the exe takes it; ';'-separated or repeated")
        p.add_argument("--press-file", help="one press a line")
        p.add_argument("--no-default-presses", action="store_true", help="not game.json's runkit.presses")
        p.add_argument("--timeout", type=int)

    for kind in ("boot", "map", "play", "leg"):
        p = sub.add_parser(kind)
        common(p, named=(kind != "play"))
        p.add_argument("--setting", action="append", help="KEY=VALUE into the run's pc_settings.ini")
        p.add_argument("--log", action="append", help="a log setting switched on (NAME=1)")
        p.add_argument("--env", action="append", help="NAME=VALUE in the exe's environment (a PS2HOST_... switch)")
        p.add_argument("--frames", type=int, help="boot/map: up to this frame")
        p.add_argument("--every", type=int, help="boot/map: a picture every N frames")
        p.add_argument("--from", dest="from_frame", type=int, help="boot/map: pictures from this frame")
        p.add_argument("--dump-ram", action="store_true", help="ram.bin as the run ends")
        p.add_argument("--vk-validation", action="store_true",
                       help="boot/map: the Vulkan validation layer on, its errors counted (exit 6 on any)")
        p.add_argument("--real-from", type=int, help="leg: real time from this frame (play)")
        p.add_argument("--seconds", type=int, help="leg: real-time seconds (120); play: session length (7200)")
        p.add_argument("--vsync-off", action="store_true", help="leg: V-Sync off (headroom)")
        p.add_argument("--label", help="leg: perf_block's label")
        p.add_argument("--deck", choices=("deck8t", "deck4t"),
                       help="leg: the Steam Deck approximation (R68) - 4 cores with both threads (deck8t) or one "
                            "each (deck4t), 800 lines in the leg's aspect; label = the variant")
        p.add_argument("--frame-times", type=int, help="leg: a [frames] line every N blanks (60; game.json runkit.frame_times)")
        p.add_argument("--clean", action="store_true",
                       help="boot/map: write NO pc_settings.ini (the port's defaults, e.g. for conformance)")
        p.add_argument("--vu-record", action="store_true",
                       help="play/map (development): record the VU microprograms met, then add the new complete ones "
                            "to build/vu_programs.txt (never in a leg)")
        p.add_argument("--vu-rebuild", action="store_true",
                       help="with --vu-record: port.py build once if the list grew")
        p.add_argument("exe_args", nargs="*", help="more options for the exe, after --")
    p = sub.add_parser("baseline")
    common(p, named=False)
    p.add_argument("--real-from", type=int, help="every leg: real time from this frame (game.json runkit.play_from)")
    p.add_argument("--seconds", type=int, help="every leg: real-time seconds (120)")
    p.add_argument("--only", help="these variants only, comma-separated (%s)" % ", ".join(BASELINE_VARIANTS))
    p.add_argument("--setting", action="append", help="KEY=VALUE into every leg's pc_settings.ini")
    p.add_argument("--vsync-off", action="store_true", help="every leg with V-Sync off (headroom: a what-if shows)")
    p.add_argument("--frame-times", type=int, help="every leg: a [frames] line every N blanks")
    p.add_argument("--dry-run", action="store_true", help="each leg's command, environment and settings; no run")
    p.add_argument("--cop2-count", action="store_true",
                   help="no run: the lifted sources' VU0 macro operations that reach Cop2Slow, by operation")
    p = sub.add_parser("discover")
    common(p, named=False)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--frames", type=int)
    p = sub.add_parser("replay")
    p.add_argument("name_or_capture", metavar="CAPTURE", help="a capture folder (with replay.bin) or a replay.bin")
    p.add_argument("--name", dest="out_name", help="the run's folder name under build/runs (replay_<capture>)")
    p.add_argument("--passes", type=int, default=30, help="timed passes (PS2HOST_REPLAY_REPEAT; 30)")
    p.add_argument("--scale", help="internal resolution: a factor on the lines (PS2HOST_REPLAY_SCALE: 1, 1.75, 2 ...)")
    p.add_argument("--setting", action="append", help="KEY=VALUE for the replay (it reads no pc_settings.ini)")
    p.add_argument("--trace", action="store_true", help="write trace.txt (unbatched: pictures, not timings)")
    p.add_argument("--timeout", type=int)
    p = sub.add_parser("lift")
    p.add_argument("--structure", action="store_true", help="structured forms + equivalence (release; ~4x longer)")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--compile-jobs", type=int, help="PS2_LIFT_COMPILE_JOBS (default: --jobs)")
    p.add_argument("--min-free", type=float, default=6.0, help="GB free RAM before it starts")
    p.add_argument("--kill-below", type=float, default=4.0, help="GB free RAM below which it is stopped")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if getattr(args, "kind", None) == "play":
        args.name = None
    if args.game:
        # absolute: the exe runs in its run folder, so a relative game folder made the disc image and the memory
        # card relative to the wrong place ("cannot open the disc image disc\gow1_eu.iso", 2026-12-14)
        args.game = os.path.abspath(args.game)
    game = game_config.from_args(args)
    if args.kind == "discover":
        return cmd_discover(args, game)
    if args.kind == "lift":
        return cmd_lift(args, game)
    if args.kind == "replay":
        return cmd_replay(args, game)
    if args.kind == "baseline":
        return cmd_baseline(args, game, ap)
    return cmd_run(args, game)


if __name__ == "__main__":
    raise SystemExit(main())
