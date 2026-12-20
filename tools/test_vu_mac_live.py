#!/usr/bin/env python3
"""vurecomp.mac_live / fast_drops on hand-made VU1 programs (P 2026-12-19, MAC refinement 1): which FMACs' MAC
fast mode may leave out. Run: python tools/test_vu_mac_live.py (exit 1 on a failure).

Pairs are one cycle at least, an FMAC's flags land four cycles after it issues: a reader four pairs or more after
the FIRST later FMAC cannot see an earlier FMAC's MAC (every FMAC replaces MAC whole). Readers before that can."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vurecomp as vr  # noqa: E402

MASK = 0x3FFF
NOP_U = 0x000002FF                                      # upper NOP
NOP_L = 0x8000033C                                      # lower NOP
ADD = (0xF << 21) | (3 << 16) | (2 << 11) | (1 << 6) | 0x28    # ADD.xyzw VF1, VF2, VF3: sets MAC
E_BIT = 0x40000000


def fmand(it=1, is_=2):
    return (0x1A << 25) | (it << 16) | (is_ << 11)


def ibeq(offset, it=3, is_=4):
    return (0x28 << 25) | (it << 16) | (is_ << 11) | (offset & 0x7FF)


def b(offset):
    return (0x20 << 25) | (offset & 0x7FF)


def jr(is_=5):
    return (0x24 << 25) | (is_ << 11)


def program(*pairs):
    """{pc: (lower, upper)} from (lower, upper) tuples, pc 0, 8, 16 ..."""
    return {8 * k: p for k, p in enumerate(pairs)}


W = (NOP_L, ADD)                                        # a MAC writer
R = (fmand(), NOP_U)                                    # a MAC reader
N = (NOP_L, NOP_U)
END = (NOP_L, NOP_U | E_BIT)


def live(pairs, pc):
    return vr.mac_live(pairs, MASK, pc)


failures = 0


def check(what, got, want):
    global failures
    ok = got == want
    failures += not ok
    print("%s %s: %s%s" % ("ok  " if ok else "FAIL", what, got, "" if ok else " (want %s)" % want))


assert vr.sets_mac(ADD) and not vr.sets_mac(NOP_U), "encodings"

# 1. Writer 0, writers 1 and 3, reader 5: W1 lands by pair 5 (four pairs after it), so W0 cannot be seen - the
#    walk used to count again from W3 (two pairs before the reader) and keep W0. W1 and W3 stay.
p = program(W, W, N, W, N, R, N, N, N, N, END)
check("W0 of writers 0/1/3, reader 5", live(p, 0), False)
check("W1 of writers 0/1/3, reader 5 (the reader sees W1)", live(p, 8), True)
check("W3 of writers 0/1/3, reader 5", live(p, 24), True)

# 2. A reader right before the first later writer's flags have certainly landed (three pairs after it): W0 kept.
p = program(W, W, N, N, R, N, N, N, END)
check("W0, W1, reader at W1 + 3", live(p, 0), True)
# ...and one pair later (W1 + 4): W0 gone, W1 kept.
p = program(W, W, N, N, N, R, N, N, N, END)
check("W0, W1, reader at W1 + 4", live(p, 0), False)
check("W1, reader at W1 + 4", live(p, 8), True)

# 3. A reader before W0's own flags land (one pair after it): it may see them - kept.
p = program(W, R, N, N, N, END)
check("reader one pair after the writer", live(p, 0), True)

# 4. A conditional branch: the taken arm reaches a reader before any later writer has landed - kept, even though
#    the other arm writes first. (IBEQ at 8, delay slot 16, target 16 + 8 + 8 * 2 = 40.)
p = program(W, (ibeq(2), NOP_U), N, W, N, R, W, N, N, N, N, END)
check("branch: one arm reaches a reader early", live(p, 0), True)
# The delay slot writes, both arms read only four pairs after it or later: gone. (IBEQ at 8, slot 16 = W,
# target 8 + 8 + 8 * 6 = 64; the fall-through's reader at 48, the target's at 88.)
p = program(W, (ibeq(6), NOP_U), W, N, N, N, R, END, N, N, N, R, END, N)
check("branch: both arms overwritten (delay slot writes) before their readers", live(p, 0), False)

# 5. The writer in a delay slot: the walk goes on at the branch's target too (and after the slot, as it may be
#    entered there). (B at 8, slot 16 = W, target 8 + 8 + 8 * 3 = 40.)
p = program(R, (b(3), NOP_U), W, END, N, N, N, END, N)     # (an E bit's pair after it is part of the program)
check("writer in a delay slot, no reader after it", live(p, 16), False)
# (B at 0, slot 8 = W, target 0 + 8 + 8 * 3 = 32: a reader there only, the fall-through ends.)
p = program((b(3), NOP_U), W, END, N, R, N, END)
check("writer in a delay slot, a reader at the target", live(p, 8), True)

# 6. An early exit (E bit, its delay pair after it) before any reader: nothing in this program sees it (a later
#    run's readers are given up by fast mode as before: fast_drops' docstring).
p = program(W, END, N, R, N, N, N, N)
check("writer, then the program ends", live(p, 0), False)

# 7. An indirect jump (JR) before the later writer lands: where it goes is not known - kept.
p = program(W, W, (jr(), NOP_U), N, N, N, R, END)
check("JR two pairs after the first later writer", live(p, 0), True)
# ...after it has landed: gone (the walk stops before the jump).
p = program(W, W, N, N, N, N, (jr(), NOP_U), N, R, END)
check("JR after the first later writer has landed", live(p, 0), False)

# 8. Code that is not recorded (the walk runs off the program): kept.
p = program(W, N, N)
check("runs off the recorded code", live(p, 0), True)

# 9. A loop back to the writer itself (B -3 from 16 to 0 ... ): the writer is its own first later FMAC.
p = program(W, N, (b(-3), NOP_U), N, R)
check("a loop back to the writer, no reader on it", live(p, 0), False)

# 10. fast_drops: a program with a reader drops exactly the FMACs mac_live calls dead.
p = program(W, W, N, W, N, R, N, N, N, N, END)
check("fast_drops of writers 0/1/3, reader 5", sorted(vr.fast_drops(1, p, MASK)), [0])

print("%d failure(s)" % failures)
sys.exit(1 if failures else 0)
