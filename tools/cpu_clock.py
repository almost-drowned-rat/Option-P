#!/usr/bin/env python3
"""The effective CPU clock, sampled beside a timed run (consolidation C.16, Option C's practice).

Option C's lesson (lessons_learned.md, "A machine setting can move every timing"): a +70 s first start was the
power plan (CPU boost off, a flat 3276 MHz the whole night), not the package. So every timing carries the clock the
CPU really ran at, as every timing already carries the GPU's (gpu.csv).

  Windows  "Processor Information(_Total)": Processor Frequency (MHz, the nominal clock) x % Processor Performance
           / 100 - Task Manager's "speed", boost and power or thermal limits included. English counter names
           (PdhAddEnglishCounterW), so a localised Windows works too. ctypes: nothing to build.
  Linux    /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq (mean of the CPUs); the nominal clock from
           base_frequency where the driver gives one (intel_pstate, amd-pstate), else none (no percentage).

    python engine/tools/cpu_clock.py <out.csv> [--interval 1.0] [--seconds N]    # standalone
    from cpu_clock import Sampler; s = Sampler("cpu.csv"); s.start(); ...; s.stop()   # runkit's leg

CSV: seconds,mhz,percent  (percent = effective / nominal x 100; empty where the nominal clock is unknown)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import threading
import time


class _Pdh:
    """Windows: the two English counters of _Total."""

    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self.ct = ctypes
        self.pdh = ctypes.WinDLL("pdh")
        self.query = wintypes.HANDLE()
        self.freq = wintypes.HANDLE()
        self.perf = wintypes.HANDLE()
        if self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.query)) != 0:
            raise OSError("PdhOpenQuery failed")
        add = self.pdh.PdhAddEnglishCounterW
        if add(self.query, "\\Processor Information(_Total)\\Processor Frequency", None, ctypes.byref(self.freq)) or \
           add(self.query, "\\Processor Information(_Total)\\% Processor Performance", None, ctypes.byref(self.perf)):
            raise OSError("PDH: processor counters not available")
        self.pdh.PdhCollectQueryData(self.query)      # % Processor Performance is a rate: a first sample

    def _value(self, counter):
        class Value(self.ct.Structure):
            _fields_ = [("CStatus", self.ct.c_ulong), ("pad", self.ct.c_ulong), ("doubleValue", self.ct.c_double)]
        v = Value()
        if self.pdh.PdhGetFormattedCounterValue(counter, 0x00000200, None, self.ct.byref(v)) != 0:   # PDH_FMT_DOUBLE
            return None
        return v.doubleValue

    def sample(self):
        if self.pdh.PdhCollectQueryData(self.query) != 0:
            return None
        nominal, perf = self._value(self.freq), self._value(self.perf)
        if not nominal or perf is None:
            return None
        return nominal * perf / 100.0, perf

    def close(self):
        self.pdh.PdhCloseQuery(self.query)


class _Sysfs:
    """Linux: the cpufreq files."""

    def __init__(self):
        self.cur = sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"))
        if not self.cur:
            raise OSError("no cpufreq files")
        base = [p for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/base_frequency")]
        self.base_khz = None
        if base:
            vals = [int(open(p).read()) for p in base]
            self.base_khz = sum(vals) / len(vals)

    def sample(self):
        vals = []
        for p in self.cur:
            try:
                vals.append(int(open(p).read()))
            except (OSError, ValueError):
                pass
        if not vals:
            return None
        khz = sum(vals) / len(vals)
        return khz / 1000.0, (100.0 * khz / self.base_khz if self.base_khz else None)

    def close(self):
        pass


def source():
    """The platform's clock reader, or None (then no cpu.csv: a timing without it says so)."""
    try:
        return _Pdh() if sys.platform == "win32" else _Sysfs()
    except (OSError, AttributeError):
        return None


class Sampler:
    """A thread writing one row an interval until stop(); each row flushed (a kill loses nothing)."""

    def __init__(self, csv_path: str, interval: float = 1.0):
        self.csv_path, self.interval = csv_path, interval
        self._stop = threading.Event()
        self._thread = None

    def start(self) -> bool:
        reader = source()
        if reader is None:
            return False

        def run():
            start = time.monotonic()
            with open(self.csv_path, "w", encoding="ascii", newline="\n") as out:
                out.write("seconds,mhz,percent\n")
                while not self._stop.wait(self.interval):
                    s = reader.sample()
                    if s:
                        out.write("%.1f,%.0f,%s\n" % (time.monotonic() - start, s[0],
                                                     "" if s[1] is None else "%.1f" % s[1]))
                        out.flush()
            reader.close()

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)


def read_csv(path: str):
    """[(seconds, mhz, percent or None)] from a cpu.csv."""
    rows = []
    with open(path, encoding="ascii", errors="replace") as handle:
        for line in handle.read().splitlines()[1:]:
            parts = line.split(",")
            try:
                rows.append((float(parts[0]), float(parts[1]), float(parts[2]) if len(parts) > 2 and parts[2] else None))
            except (ValueError, IndexError):
                pass
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, help="stop after this long (default: until Ctrl+C)")
    a = ap.parse_args(argv)
    s = Sampler(a.csv, a.interval)
    if not s.start():
        print("cpu_clock: no clock source on this machine", file=sys.stderr)
        return 1
    try:
        time.sleep(a.seconds) if a.seconds else threading.Event().wait()
    except KeyboardInterrupt:
        pass
    s.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
