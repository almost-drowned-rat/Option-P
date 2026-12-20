"""Recovering functions the call-graph analysis cannot reach."""
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ps2decomp import gaps  # noqa: E402

JR_RA, NOP = 0x03E00008, 0


def code(*words):
    return struct.pack("<%dI" % len(words), *words)


def j(target):
    return (2 << 26) | ((target >> 2) & 0x3FFFFFF)


class TestExtent(unittest.TestCase):
    def test_a_function_ends_at_its_return(self):
        self.assertEqual(gaps.function_extent(code(NOP, JR_RA, NOP, 0xDEADBEEF), 0x1000, 0x1000), 12)

    def test_a_branch_past_a_return_extends_the_function(self):
        b_forward_3 = (4 << 26) | 3          # beq $zero, $zero: to the second return
        words = code(b_forward_3, NOP, JR_RA, NOP, JR_RA, NOP)
        self.assertEqual(gaps.function_extent(words, 0x1000, 0x1000), 24)

    def test_a_tail_jump_ends_a_function(self):
        self.assertEqual(gaps.function_extent(code(NOP, j(0x8000), NOP, 0xDEADBEEF), 0x1000, 0x1000), 12)

    def test_a_jump_inside_the_function_does_not(self):
        words = code(j(0x100C), NOP, NOP, JR_RA, NOP)
        self.assertEqual(gaps.function_extent(words, 0x1000, 0x1000), 20)

    def test_no_exit_before_the_limit_is_an_error(self):
        with self.assertRaises(ValueError):
            gaps.function_extent(code(NOP, NOP, JR_RA, NOP), 0x1000, 0x1000, limit=0x1008)


class TestRecover(unittest.TestCase):
    def test_a_pointed_to_function_in_a_gap_is_recovered(self):
        # known: [0x1000, 0x1008); gap function at 0x1010; a pointer to it in data.
        image = code(JR_RA, NOP, NOP, NOP, NOP, JR_RA, NOP, 0x1010)
        found = gaps.recover(image, 0x1000, [(0x1000, 0x1008)])
        self.assertIn((0x1010, 0x101C, "pointer"), found)

    def test_stubs_laid_end_to_end_are_each_recovered(self):
        # known: [0x1000, 0x1008); three tail-jump stubs after it, none referenced.
        image = code(JR_RA, NOP, NOP, j(0x8000), NOP, j(0x8000), NOP, j(0x8000), NOP)
        found = gaps.recover(image, 0x1000, [(0x1000, 0x1008)])
        self.assertEqual([(s, e) for s, e, _ev in found],
                         [(0x100C, 0x1014), (0x1014, 0x101C), (0x101C, 0x1024)])

    def test_an_entry_after_a_tail_jump_inside_a_function_is_found(self):
        # One "function" [0x1000, 0x1018): a stub that j's on, padding, then a
        # frame opened at 0x100C (addiu $sp, $sp, -16) that a pointer names.
        prologue = 0x27BDFFF0
        image = code(j(0x8000), NOP, NOP, prologue, JR_RA, NOP)
        is_prologue = lambda a: a == 0x100C
        self.assertEqual(gaps.entries_inside(image, 0x1000, [(0x1000, 0x1018)], {0x100C}, is_prologue),
                         [(0x1000, 0x100C)])

    def test_a_jumps_delay_slot_is_not_an_entry(self):
        # [0x1000, 0x1010): ... jr $ra at 0x1008, its slot at 0x100C (addiu $sp, $sp, 0x20) named
        # by a pointer: the slot belongs to the return (God of War's 0x00202064, ZOE US's 0x002C6160).
        addiu_sp_up = 0x27BD0020
        image = code(NOP, NOP, JR_RA, addiu_sp_up, NOP)
        self.assertEqual(gaps.entries_inside(image, 0x1000, [(0x1000, 0x1014)], {0x100C}, lambda a: False,
                                             pointed={0x100C}), [])
        # A nop slot and the address after it: still an entry (the jump two words back).
        image = code(NOP, NOP, JR_RA, NOP, addiu_sp_up)
        self.assertEqual(gaps.entries_inside(image, 0x1000, [(0x1000, 0x1014)], {0x1010}, lambda a: False,
                                             pointed={0x1010}), [(0x1000, 0x1010)])

    def test_a_case_that_opens_no_frame_is_not_an_entry(self):
        image = code(j(0x8000), NOP, NOP, NOP, JR_RA, NOP)
        self.assertEqual(gaps.entries_inside(image, 0x1000, [(0x1000, 0x1018)], {0x100C}, lambda a: False), [])

    def test_an_adjacent_epilogue_of_another_frame_is_not_a_function(self):
        # known: [0x1000, 0x1008); after it, code that reloads $ra (ld $ra, 0($sp))
        # it never saved, and returns: another function's out-of-line tail.
        ld_ra = (0x37 << 26) | (29 << 21) | (31 << 16)
        image = code(JR_RA, NOP, ld_ra, JR_RA, NOP)
        self.assertEqual(gaps.recover(image, 0x1000, [(0x1000, 0x1008)]), [])
        # Named by a pointer, it is kept: the weak evidence alone is refused.
        self.assertIn((0x1008, 0x1014, "pointer"),
                      gaps.recover(image + code(0x1008), 0x1000, [(0x1000, 0x1008)]))

    def test_an_adjacent_start_yields_to_a_pointer_just_after_it(self):
        # known: [0x1000, 0x1008); then dead code (addiu $sp, $sp, 0x80; nop) and the
        # real entry at 0x1010, named by a pointer (God of War's 0x00228068 / 0x00228070).
        addiu_sp_up = 0x27BD0080
        image = code(JR_RA, NOP, addiu_sp_up, NOP, NOP, JR_RA, NOP, 0x1010)
        found = gaps.recover(image, 0x1000, [(0x1000, 0x1008)])
        self.assertIn((0x1010, 0x101C, "pointer"), found)
        self.assertNotIn(0x1008, [s for s, _e, _ev in found])
        # Without the pointer the adjacent start stays (the code runs into it).
        found = gaps.recover(image[:-4] + code(0xFFFFFFFF), 0x1000, [(0x1000, 0x1008)])
        self.assertIn(0x1008, [s for s, _e, _ev in found])

    def test_an_adjacent_stub_keeps_its_start_when_the_next_one_is_pointed_to(self):
        # 16-byte stubs end to end; a pointer names the second (its start = the first's end).
        stub = (0x27BDFFF0, NOP, JR_RA, NOP)
        image = code(JR_RA, NOP, *stub, *stub, 0x1018)
        found = [s for s, _e, _ev in gaps.recover(image, 0x1000, [(0x1000, 0x1008)])]
        self.assertEqual(found[:2], [0x1008, 0x1018])

    def test_nothing_is_recovered_inside_a_known_function(self):
        image = code(NOP, NOP, JR_RA, NOP, 0x1004)
        self.assertEqual(gaps.recover(image, 0x1000, [(0x1000, 0x1010)]), [])


if __name__ == "__main__":
    unittest.main()
