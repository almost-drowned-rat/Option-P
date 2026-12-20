"""Tests for tools/iop_poll_scan.py: the EE loops that spin on an IOP answer.

The two forms are the ones ps2host::AddIopPollSite cures: ZOE's loop on a
status word behind a returned pointer, and God of War II's `while (A()) B();`.
The code is built from encoded words, so the tests need no game.

    python -I tests/test_iop_poll_scan.py
"""

import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

import iop_poll_scan

BASE = 0x00100000
F, A, B = 0x00200000, 0x00200100, 0x00200200
NOP, JR_RA = 0, 0x03E00008
ZERO, V0, V1, T0, S0, S1 = 0, 2, 3, 8, 16, 17


def jal(target):
    return (3 << 26) | (target >> 2)


def itype(op, rs, rt, imm):
    return (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)


def rtype(funct, rs, rt, rd, sa=0):
    return (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct


def lw(rt, off, base):
    return itype(0x23, base, rt, off)


def branch(op, rs, rt, at, to):
    """A branch at word index `at` to word index `to` (op 1 = REGIMM, rt selects bltz/bgez)."""
    return itype(op, rs, rt, to - at - 1)


def bltz(rs, at, to):
    return branch(1, rs, 0, at, to)


def scan(words, **kw):
    return iop_poll_scan.group(iop_poll_scan.scan(BASE, [NOP, NOP] + list(words) + [JR_RA, NOP], **kw))


class IopPollScan(unittest.TestCase):
    def test_zoe_form_status_word_behind_the_returned_pointer(self):
        groups = scan([jal(F), NOP, lw(T0, 4, V0), NOP, bltz(T0, 4, 0), NOP])
        self.assertEqual(len(groups), 1)
        g = groups[0]
        self.assertEqual((g["address"], g["kind"], g["status_offset"], g["mask"]), (F, "status", 4, 0x80000000))
        self.assertEqual((g["loops"], g["sites"], g["spins_while"]), (1, [[BASE + 8, BASE + 24]], ["set"]))

    def test_gow2_form_hooks_the_body_call(self):
        # top: jal A; nop; beq v0, zero, out; nop; jal B; nop; b top; nop; out:
        groups = scan([jal(A), NOP, branch(4, V0, ZERO, 2, 8), NOP, jal(B), NOP, branch(4, ZERO, ZERO, 6, 0), NOP])
        self.assertEqual(len(groups), 1)
        g = groups[0]
        self.assertEqual((g["address"], g["kind"], g["status_offset"], g["tested"]), (B, "call", -1, [A]))
        self.assertEqual(g["spins_while"], ["set"])

    def test_gow2_form_with_the_test_at_the_bottom(self):
        # body: jal B; nop; cond: jal A; nop; bne v0, zero, body; nop
        groups = scan([jal(B), NOP, jal(A), NOP, branch(5, V0, ZERO, 4, 0), NOP])
        self.assertEqual([(g["address"], g["kind"], g["tested"]) for g in groups], [(B, "call", [A])])

    def test_a_loop_of_one_call_hooks_that_call(self):
        move = rtype(0x25, V0, ZERO, V1)                                    # or v1, v0, zero
        groups = scan([jal(A), NOP, move, branch(5, V1, ZERO, 3, 0), NOP])
        self.assertEqual([(g["address"], g["kind"], g["status_offset"]) for g in groups], [(A, "call", -1)])

    def test_a_branch_on_an_unrelated_register_is_no_candidate(self):
        addiu = itype(9, S0, S0, -1)
        self.assertEqual(scan([jal(F), NOP, addiu, branch(5, S0, ZERO, 3, 0), NOP]), [])

    def test_an_overwritten_result_is_no_candidate(self):
        li = itype(9, ZERO, V0, 1)                                          # addiu v0, zero, 1
        self.assertEqual(scan([jal(F), NOP, li, branch(5, V0, ZERO, 3, 0), NOP]), [])

    def test_a_result_compared_with_another_value_is_no_candidate(self):
        self.assertEqual(scan([jal(F), NOP, lw(T0, 4, V0), branch(5, T0, S0, 3, 0), NOP]), [])

    def test_andi_gives_the_mask(self):
        andi = itype(0x0C, T0, T0, 0x0100)
        groups = scan([jal(F), NOP, lw(T0, 8, V0), andi, branch(5, T0, ZERO, 4, 0), NOP])
        self.assertEqual([(g["address"], g["status_offset"], g["mask"]) for g in groups], [(F, 8, 0x0100)])

    def test_a_shift_before_the_mask_is_followed(self):
        srl = rtype(2, 0, T0, T0, sa=4)
        andi = itype(0x0C, T0, T0, 1)
        groups = scan([jal(F), NOP, lw(T0, 0, V0), srl, andi, branch(4, T0, ZERO, 5, 0), NOP])
        self.assertEqual([(g["mask"], g["spins_while"]) for g in groups], [(0x10, ["clear"])])

    def test_a_mask_kept_in_a_register_above_the_loop(self):
        # ZOE: lui s1, 0x8000 above; and v1, v1, s1 inside
        lui = itype(0x0F, 0, S1, 0x8000)
        land = rtype(0x24, V1, S1, V1)
        words = [lui, jal(F), NOP, lw(V1, 4, V0), land, branch(5, V1, ZERO, 5, 1), NOP]
        groups = scan(words)
        self.assertEqual([(g["address"], g["status_offset"], g["mask"]) for g in groups], [(F, 4, 0x80000000)])

    def test_an_unknown_test_keeps_the_full_mask(self):
        sltu = rtype(0x2B, T0, S0, T0)
        groups = scan([jal(F), NOP, lw(T0, 4, V0), sltu, branch(5, T0, ZERO, 4, 0), NOP])
        self.assertEqual([(g["mask"], g["spins_while"]) for g in groups], [(0xFFFFFFFF, ["?"])])

    def test_the_load_in_the_jal_delay_slot_reads_the_old_v0(self):
        self.assertEqual(scan([jal(F), lw(T0, 4, V0), bltz(T0, 2, 0), NOP]), [])

    def test_max_body_bounds_the_loop(self):
        words = [jal(F), NOP, lw(T0, 4, V0)] + [NOP] * 20 + [bltz(T0, 23, 0), NOP]
        self.assertEqual(scan(words), [])
        self.assertEqual(len(scan(words, max_body=0x80)), 1)

    def test_loops_on_one_function_are_grouped(self):
        loop = [jal(F), NOP, lw(T0, 4, V0), NOP, bltz(T0, 4, 0), NOP]
        groups = scan(loop + loop)
        self.assertEqual([(g["address"], g["loops"]) for g in groups], [(F, 2)])
        self.assertEqual(iop_poll_scan.group(iop_poll_scan.scan(BASE, loop), min_loops=2), [])
        self.assertIn("0x%08X  status  status_offset=4 mask=0x80000000" % F, iop_poll_scan.render(groups))


if __name__ == "__main__":
    unittest.main()
