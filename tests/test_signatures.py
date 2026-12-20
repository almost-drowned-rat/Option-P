"""Tests for cross-game signatures, evidence-based naming, and address pairing.

Each test hand-assembles the code it needs, so what is being claimed - this field
is relocation, that one is not - is visible in the test itself.
"""

import os
import struct
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

from ps2decomp import naming, signatures
from ps2decomp.symbols import SymbolRecovery

BASE = 0x00100000
NOP = 0
JR_RA = 0x03E00008
SYSCALL = 0x0000000C


def lui(rt, imm): return (0x0F << 26) | (rt << 16) | (imm & 0xFFFF)
def addiu(rt, rs, imm): return (0x09 << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)
def lw(rt, rs, imm): return (0x23 << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)
def jal(target): return (3 << 26) | ((target >> 2) & 0x03FFFFFF)
def move(rd, rs): return (rs << 21) | (rd << 11) | 0x25          # or rd, rs, $zero


def image(words):
    return struct.pack("<%dI" % len(words), *words)


def sig(words):
    return signatures.signature(image(words), BASE, BASE, BASE + 4 * len(words))


class TestSignatures(unittest.TestCase):
    def test_relinked_code_has_the_same_signature(self):
        """Call target, both halves of an absolute address and a $gp offset all move
        when the same code is linked into another executable."""
        def body(call, high, low, small):
            return [lui(4, high), jal(call), addiu(4, 4, low), lw(2, 28, small), JR_RA, NOP]
        self.assertEqual(sig(body(0x00123450, 0x0048, 0x1230, -0x7F00)),
                         sig(body(0x00298760, 0x0051, -0x0400, -0x6A10)))

    def test_a_field_offset_is_not_relocation(self):
        self.assertNotEqual(sig([lw(2, 4, 8), JR_RA, NOP]), sig([lw(2, 4, 12), JR_RA, NOP]))

    def test_a_register_overwritten_after_lui_is_no_longer_an_address(self):
        """`lui $a0` then `move $a0, $s0`: the load is a field of *$s0's* object."""
        def body(offset):
            return [lui(4, 0x48), move(4, 16), lw(2, 4, offset), JR_RA, NOP]
        self.assertNotEqual(sig(body(8)), sig(body(12)))

    def test_instruction_count_is_part_of_the_signature(self):
        self.assertTrue(sig([JR_RA, NOP]).startswith("2:"))


def program(functions, base):
    """(database, image, base) of functions laid out one after another from `base`."""
    words, funcs, at = [], [], base
    for body in functions:
        funcs.append({"addr": at, "end": at + 4 * len(body)})
        words += body
        at += 4 * len(body)
    return {"functions": funcs}, image(words), base


class TestPortFrom(unittest.TestCase):
    """A sibling game's addresses found in this one (rule 1.1): the same code relinked elsewhere."""

    @staticmethod
    def worker(call, high, low):          # a function with a loop-ish middle worth finding by window
        return [lui(4, high), addiu(4, 4, low), jal(call), lw(2, 4, 8), lw(3, 4, 12), addiu(2, 2, 1),
                lw(5, 4, 16), lw(6, 4, 20), lw(7, 4, 24), lw(8, 4, 28), lw(9, 4, 32), JR_RA, NOP]

    @staticmethod
    def other(n):
        return [lw(2, 4, 4 * n), lw(3, 4, 4 * n + 4), addiu(2, 2, n), JR_RA, NOP, NOP]

    def test_function_by_signature_and_a_middle_address_by_window(self):
        theirs = program([self.other(1), self.worker(0x00200000, 0x48, 0x10)], 0x00100000)
        ours = program([self.other(2), self.other(3), self.worker(0x00300000, 0x51, -0x400)], 0x00180000)
        worker_theirs = theirs[0]["functions"][1]["addr"]
        worker_ours = ours[0]["functions"][2]["addr"]
        results = signatures.match_addresses(theirs, ours, [worker_theirs, worker_theirs + 12])
        self.assertEqual(results[0], (worker_theirs, "function", [worker_ours]))
        self.assertEqual(results[1], (worker_theirs + 12, "window", [worker_ours + 12]))

    def test_two_copies_are_ambiguous_and_data_is_not_code(self):
        theirs = program([self.worker(0x00200000, 0x48, 0x10)], 0x00100000)
        ours = program([self.worker(0x00300000, 0x51, 0), self.worker(0x00300000, 0x52, 4)], 0x00180000)
        results = signatures.match_addresses(theirs, ours, [0x00100000, 0x00500000])
        self.assertEqual(len(results[0][2]), 2)
        self.assertEqual(results[1], (0x00500000, "loose window", []))

    def test_copies_in_both_are_taken_by_rank(self):
        """Three Timer 2 stores alike but for their lui: the sibling's second is our second."""
        theirs = program([self.other(1), self.worker(0x00200000, 0x48, 0), self.worker(0x00200000, 0x48, 0x10)],
                         0x00100000)
        ours = program([self.worker(0x00300000, 0x51, 0), self.other(2), self.worker(0x00300000, 0x51, 0x10)],
                       0x00180000)
        second_theirs = theirs[0]["functions"][2]["addr"]
        second_ours = ours[0]["functions"][2]["addr"]
        results = signatures.match_addresses(theirs, ours, [second_theirs, second_theirs + 12])
        self.assertEqual(results[0], (second_theirs, "function by rank", [second_ours]))
        self.assertEqual(results[1], (second_theirs + 12, "window by rank", [second_ours + 12]))

    def test_a_known_hot_path_is_found_from_its_recorded_form(self):
        """Rule 8.2: a form recorded from one game (no file of it kept) finds the function and a loop inside it."""
        theirs = program([self.other(1), self.worker(0x00200000, 0x48, 0x10)], 0x00100000)
        ours = program([self.other(2), self.other(3), self.worker(0x00300000, 0x51, -0x400)], 0x00180000)
        start = theirs[0]["functions"][1]["addr"]
        whole = {"name": "worker", "forms": [signatures.form_of(theirs, start)]}
        loop = {"name": "its middle", "forms": [signatures.form_of(theirs, start + 12)]}
        gone = {"name": "absent", "forms": [{"window_hash": signatures.window_hash(self.other(9)[:6])}]}
        self.assertNotIn("window", whole["forms"][0])          # no code words kept, only hashes
        worker_ours = ours[0]["functions"][2]["addr"]
        found = signatures.find_known(ours, [whole, loop, gone])
        self.assertEqual([(k, h) for _, k, h in found],
                         [("function", [worker_ours]), ("window", [worker_ours + 12]), ("not found", [])])

    def test_code_in_no_function_is_found_by_a_loose_window(self):
        body = self.worker(0x00200000, 0x48, 0x10)
        theirs = program([self.other(1)], 0x00100000)
        theirs = (theirs[0], theirs[1] + image(body), theirs[2])          # code after it, in no function
        ours = program([self.other(2), body], 0x00180000)
        loose = 0x00100000 + 4 * len(self.other(1))
        results = signatures.match_addresses(theirs, ours, [loose])
        self.assertEqual(results[0], (loose, "loose window", [ours[0]["functions"][1]["addr"]]))

    def test_changed_code_is_not_found(self):
        theirs = program([self.worker(0x00200000, 0x48, 0x10)], 0x00100000)
        changed = self.worker(0x00300000, 0x48, 0x10)
        changed[3] = lw(2, 4, 40)                 # a field offset differs: not relocation
        changed[8] = lw(7, 4, 44)
        ours = program([changed], 0x00180000)
        results = signatures.match_addresses(theirs, ours, [0x00100000])
        self.assertEqual(results[0], (0x00100000, "window", []))


class TestLibrary(unittest.TestCase):
    def test_conflicting_names_name_nothing(self):
        library = signatures.Library()
        library.add("8:aa", "sceFoo", "GAME_A")
        self.assertEqual(library.name_for("8:aa"), "sceFoo")
        library.add("8:aa", "sceBar", "GAME_B")
        self.assertIsNone(library.name_for("8:aa"))

    def test_withdrawing_a_game_removes_only_its_names(self):
        library = signatures.Library()
        library.add("8:aa", "sceFoo", "GAME_A")
        library.add("8:aa", "sceBar", "GAME_B")
        library.add("9:bb", "sceOnlyA", "GAME_A")
        library.withdraw("GAME_A")
        self.assertEqual(library.name_for("8:aa"), "sceBar")
        self.assertNotIn("9:bb", library.entries)

    def test_save_and_load_round_trip(self):
        library = signatures.Library()
        library.add("8:aa", "sceFoo", "GAME_A")
        path = os.path.join(tempfile.mkdtemp(), "library.json")
        library.save(path)
        self.assertEqual(signatures.Library.load(path).name_for("8:aa"), "sceFoo")


class TestNaming(unittest.TestCase):
    def test_kernel_stubs_and_their_service_numbers(self):
        words = [addiu(3, 0, 0x42), SYSCALL, JR_RA, NOP,
                 addiu(3, 0, -0x77), SYSCALL, JR_RA, NOP,
                 addiu(3, 0, 0x42), NOP, SYSCALL, JR_RA]          # not a stub
        database = {"functions": [{"addr": BASE + 16 * i, "end": BASE + 16 * (i + 1)}
                                  for i in range(3)]}
        stubs = naming.syscall_stubs(database, image(words), BASE)
        self.assertEqual(stubs, {BASE: 0x42, BASE + 16: -0x77})
        table = naming.syscall_table()
        self.assertEqual(table[0x42], "SignalSema")
        self.assertEqual(table[-0x77], "iSifSetDma")

    def test_the_osd_config_services_are_numbered_as_the_kernel_numbers_them(self):
        # ps2sdk's ee/kernel/include/syscallnr.h, PCSX2's R5900::bios and the
        # host's kernel.cpp: 0x4A sets the configuration, 0x4B reads it.
        table = naming.syscall_table()
        self.assertEqual(table[0x4A], "SetOsdConfigParam")
        self.assertEqual(table[0x4B], "GetOsdConfigParam")

    def test_the_library_names_kernel_stubs_as_the_service_table_does(self):
        # A stub named in another game must not contradict the service numbers.
        library = signatures.Library.load()
        for service, name in naming.syscall_table().items():
            found = library.name_for(sig([addiu(3, 0, service), SYSCALL, JR_RA, NOP]))
            if found is not None:
                self.assertEqual(found, name, "service %#x" % service)

    def _database(self, references):
        """Functions at 0x1000-spaced addresses, each referencing the given strings."""
        strings, xrefs, functions = [], [], []
        for index, texts in enumerate(references):
            start = BASE + 0x1000 * index
            functions.append({"addr": start, "end": start + 0x100})
            for offset, text in enumerate(texts):
                address = 0x00400000 + len(strings) * 0x40
                strings.append({"addr": address, "text": text})
                xrefs.append({"from": start + 4 * offset, "to": address})
        return {"functions": functions, "strings": strings, "xrefs": xrefs}

    def test_a_self_identifying_message_names_its_function(self):
        database = self._database([["sceDbcInitSocket: rpc error\n"]])
        self.assertEqual(naming.diagnostic_names(database)[BASE][0], "sceDbcInitSocket")

    def test_a_name_printed_by_two_functions_names_neither(self):
        database = self._database([["lgDevInit: halted\n"], ["lgDevInit: version %d\n"]])
        self.assertEqual(naming.diagnostic_names(database), {})

    def test_a_function_printing_two_names_gets_neither(self):
        database = self._database([["lgAudGetMixer: bad\n", "lgAudSetMixer: bad\n"]])
        self.assertEqual(naming.diagnostic_names(database), {})

    def test_module_tags_are_not_function_names(self):
        database = self._database([["ProtoMangle: string too long\n"], ["libpad2: error\n"],
                                   ["Connection: lost\n"]])
        self.assertEqual(naming.diagnostic_names(database), {})


def ori(rt, rs, imm): return (0x0D << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)


class TestStatusNames(unittest.TestCase):
    def test_placeholders_are_not_names(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "functions.csv")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("address,name\n0x00100000,lifted::F_00100000\n"
                             "0x00100100,lifted::RenderCar\n0x00100200,generated::x\n")
            self.assertEqual(naming.status_names(path), {0x00100100: "RenderCar"})


class TestRpcNames(unittest.TestCase):
    CALL, BIND, OTHER = 0x00180000, 0x00180100, 0x00180200

    def _build(self, functions):
        """Each function is a list of words; they sit 0x100 apart from BASE."""
        image = bytearray(0x00090000)
        database = {"functions": []}
        for index, words in enumerate(functions):
            start = BASE + 0x100 * index
            struct.pack_into("<%dI" % len(words), image, start - BASE, *words)
            database["functions"].append({"addr": start, "end": start + 4 * len(words)})
        return database, bytes(image)

    def _call_rpc(self, target):
        # a0-a3 and t0-t3, the last in the delay slot
        return [move(4, 16), addiu(5, 0, 1), addiu(6, 0, 0), move(7, 17),
                addiu(8, 0, 16), move(9, 18), addiu(10, 0, 16), jal(target), move(11, 0),
                JR_RA, NOP]

    def _bind(self, server):
        return [move(4, 16), lui(5, server >> 16), ori(5, 5, server), jal(self.BIND),
                move(6, 0), JR_RA, NOP]

    def _functions(self, rpc_callers, servers):
        return ([self._call_rpc(self.CALL)] * rpc_callers
                + [self._call_rpc(self.OTHER)] * 2
                + [self._bind(server) for server in servers])

    def test_call_sites_name_call_and_bind(self):
        database, image = self._build(self._functions(10, [0x80000001, 0x80000592, 0x8000059C]))
        names = naming.rpc_names(database, image, BASE)
        self.assertEqual(names[self.CALL][0], "sceSifCallRpc")
        self.assertEqual(names[self.BIND][0], "sceSifBindRpc")
        self.assertNotIn(self.OTHER, names)

    def test_too_few_callers_names_nothing(self):
        database, image = self._build(self._functions(3, [0x80000001, 0x80000592, 0x8000059C]))
        self.assertEqual(naming.rpc_names(database, image, BASE), {})

    def test_bind_needs_several_sdk_servers(self):
        database, image = self._build(self._functions(10, [0x80000001, 0x12345678]))
        names = naming.rpc_names(database, image, BASE)
        self.assertNotIn(self.BIND, names)

    def test_a_branch_ends_the_argument_window(self):
        call = self._call_rpc(self.CALL)
        call.insert(7, (0x04 << 26) | 2)        # beq $zero, $zero, +2 before the jal
        database, image = self._build([call] * 10)
        self.assertEqual(naming.rpc_names(database, image, BASE), {})


class TestAddressPairing(unittest.TestCase):
    STRING = 0x00100100

    def _xrefs(self, words):
        data = bytearray(0x200)
        data[:4 * len(words)] = image(words)
        recovery = SymbolRecovery(bytes(data), BASE)
        recovery.find_xrefs([(BASE, BASE + 4 * len(words))])
        return [(x.from_addr, x.target) for x in recovery.xrefs]

    def test_low_half_in_a_call_delay_slot(self):
        """The usual way to pass a string: `lui $a0` before the call, `addiu $a0` in
        its delay slot."""
        words = [lui(4, 0x0010), jal(0x00100080), addiu(4, 4, 0x0100), JR_RA, NOP]
        self.assertEqual(self._xrefs(words), [(BASE + 8, self.STRING)])

    def test_overwritten_register_is_not_paired(self):
        words = [lui(4, 0x0010), move(4, 16), addiu(4, 4, 0x0100), JR_RA, NOP]
        self.assertEqual(self._xrefs(words), [])

    def test_callee_saved_register_survives_a_call(self):
        words = [lui(16, 0x0010), jal(0x00100080), NOP, addiu(4, 16, 0x0100), JR_RA, NOP]
        self.assertEqual(self._xrefs(words), [(BASE + 12, self.STRING)])

    def test_caller_saved_register_does_not_survive_a_call(self):
        words = [lui(8, 0x0010), jal(0x00100080), NOP, addiu(4, 8, 0x0100), JR_RA, NOP]
        self.assertEqual(self._xrefs(words), [])


if __name__ == "__main__":
    unittest.main()
