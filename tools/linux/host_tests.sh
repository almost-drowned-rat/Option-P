#!/bin/bash
# The host's own tests (ps2host_tests) built and run on Linux with clang: a check before every toolkit version
# (docs/option_p/version_checks.md; two Linux build breaks reached L on 2026-12-13). Runs on a Linux machine or WSL;
# WSL counts for building and these tests, never for measurements.
#
#   bash tools/linux/host_tests.sh [toolkit checkout] [jobs]
#
# The build folder is in the Linux file system ($HOME/option_p_linux_host_tests_<checkout folder>), the logs in
# <checkout>/build/host_tests_logs_linux. Exit 0 only if the build and every test passed.
set -u
SRC="${1:-$(cd "$(dirname "$0")/../.." && pwd)}"
JOBS="${2:-4}"
# One build folder a checkout (its folder's name): a second worktree's run stopped at CMake's "source does not
# match the source used to generate cache" (2026-12-14).
BIN="$HOME/option_p_linux_host_tests_$(basename "$SRC")"
OUT="$SRC/build/host_tests_logs_linux"
mkdir -p "$OUT"
{
    echo "checkout $SRC at $(git -C "$SRC" rev-parse --abbrev-ref HEAD 2>/dev/null) $(git -C "$SRC" rev-parse --short HEAD 2>/dev/null), start $(date -Is)"
    echo "compiler: $(clang++ --version | head -1)"
} > "$OUT/build.log"
# SDL_UNIX_CONSOLE_BUILD: no X11 / Wayland development files needed (WSL has none); the tests open no window.
cmake -G Ninja -S "$SRC/tools/option_p/host_tests" -B "$BIN" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DSDL_UNIX_CONSOLE_BUILD=ON >> "$OUT/build.log" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
    cmake --build "$BIN" --target ps2host_tests -j "$JOBS" >> "$OUT/build.log" 2>&1
    rc=$?
fi
echo "build exit $rc" >> "$OUT/build.log"
if [ $rc -ne 0 ]; then
    grep -m 20 "error" "$OUT/build.log"
    echo "Linux host tests: BUILD FAILED (log $OUT/build.log)"
    exit 1
fi
exe=$(find "$BIN" -name ps2host_tests -type f -perm -u+x | head -1)
( cd "$(dirname "$exe")" && env -u PS2HOST_HOME "$exe" ) > "$OUT/run.log" 2>&1
rc=$?
echo "tests exit $rc" >> "$OUT/run.log"
grep "FAIL" "$OUT/run.log" | head -20
echo "Linux host tests: $([ $rc -eq 0 ] && echo passed || echo FAILED) (log $OUT/run.log)"
exit $rc
