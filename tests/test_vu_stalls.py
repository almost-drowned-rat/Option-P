"""vurecomp's stall_plan and Region: the stalls the generator works out itself are the ones the Vu's ready cycles
give.

No compiler here: the timing statements of the generated blocks (C::Wait, C::Stall, C::WaitUntil, C::WaitQ / WaitP,
C::Issue, the ready-cycle stamps of LoadNow / Finish / FinishUpper / StampReady) are run by a small model of
vu_core.h's, and checked against the interpreter's rule (vu.cpp, Interpret: a pair issues at the largest of the
cycle and the ready cycles of what it reads; what it writes is ready four cycles on) pair by pair, from random
pipeline states. Where a block can leave to code that knows nothing of it (the driver, a steady loop), what that
code could see of the ready cycles must be the same too. With PS2_VU_ENTRY_STATES the model walks from block to
block as the generated code goes (PS2HOST_VU_NEXT into the variants), taking random ways out.
The host tests (VuCompiledIsTheInterpreter) run the compiled code itself against the interpreter.
"""

import os
import random
import re
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROOT, "tools")]

import vurecomp as V  # noqa: E402

MASK = 0x3FFF
LAST_NUMBER = re.compile(r", (\d+)\);$")
STAMP = re.compile(r"C::StampReady\(v, (\d+), (\d+)u, (cyc|we|C::Cycle\(v\)) \+ (\d+)\);")
UNCHAINED = re.compile(r"PS2HOST_VU_UNCHAINED\((.*?)\) (?=s\.count)")
BLOCK = re.compile(r"PS2HOST_VU_BLOCK void (\w+)\(Vu& v, VuRunState& s, std::uint64_t limit\) \{")


def copy(state: dict) -> dict:
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in state.items()}


def entry_state(rng: random.Random, quiet: bool = False) -> dict:
    """A pipeline as a block may find it, the entry cycle 1000: every field ready by 1003 at the latest (stamped
    with an issue cycle + 4 by a pair before the block), Q and P busy or not."""
    e = 1000
    return {"cycle": e,
            "ready": {(r, lane): e + (0 if quiet else rng.choice([-9, -1, 0, 1, 2, 3, 3]))
                      for r in range(1, 32) for lane in range(4)},
            "q_busy": not quiet and rng.random() < 0.5, "q_ready": e + rng.randrange(-3, 14),
            "p_busy": not quiet and rng.random() < 0.5, "p_ready": e + rng.randrange(-3, 55)}


def reference_pair(s: dict, pc: int, pairs: dict, changed: bool, mask: int) -> int:
    """The interpreter's rule for one pair on the state `s`: its issue cycle. changed: whether its maybe-stamping
    lower (MOVE, MR32, MFIR, macro COP2) changed its register."""
    f = V.pair_timing(pc, pairs[pc][0], pairs[pc][1], mask)
    issue = s["cycle"]
    for field in f["reads"]:
        issue = max(issue, s["ready"][field])
    if f["q_waits"] and s["q_busy"]:
        issue = max(issue, s["q_ready"])
    if f["p_waits"] and s["p_busy"]:
        issue = max(issue, s["p_ready"])
    for field in f["stamped"] | (f["maybe"] if changed else set()):
        s["ready"][field] = issue + 4
    if f["q"]:
        s["q_busy"], s["q_ready"] = True, issue + f["q"]
    if f["p"]:
        s["p_busy"], s["p_ready"] = True, issue + f["p"]
    s["cycle"] = issue + 1
    return issue


def split_pairs(text: list) -> list:
    """A generated block's lines, pair by pair (each in braces at four spaces)."""
    groups, current = [], None
    for line in text:
        if line == "    {":
            current = []
        elif line == "    }" and current is not None:
            groups.append(current)
            current = None
        elif current is not None:
            current.append(line.strip())
    return groups


def lanes_of(dest: int) -> list:
    return [lane for lane in range(4) if dest & (8 >> lane)]


def args_of(line: str) -> list:
    return line[line.index("(") + 1:].rstrip(";")[:-1].split(", ")


def generated_pair(lines: list, s: dict, w: dict, changed: bool) -> int:
    """One pair's timing statements of a generated block on the state `s` (w: the block's wN locals and "e", its
    entry cycle): its issue cycle. A way out of the block is one line, not run here (take_exit)."""
    cyc, t, issue, pd = s["cycle"], None, None, None

    def stamp(r, dest):
        for lane in lanes_of(dest):
            if r > 0:
                s["ready"][(r, lane)] = cyc + 4

    for line in lines:
        if line == "u64 t = cyc;":
            t = cyc
        elif line.startswith("C::Stall(t, "):
            t += int(args_of(line)[1])
        elif line.startswith("C::Wait(t, v, "):
            a = args_of(line)
            t = max(t, s["ready"][(int(a[2]), int(a[3]))])
        elif line.startswith("C::WaitUntil(t, w"):
            name, plus = re.match(r"C::WaitUntil\(t, w(\w+) \+ (\d+)\);", line).groups()
            t = max(t, w[name] + int(plus))
        elif line == "C::WaitQ(t, v);":
            t = max(t, s["q_ready"]) if s["q_busy"] else t
        elif line == "C::WaitP(t, v);":
            t = max(t, s["p_ready"]) if s["p_busy"] else t
        elif line.startswith("C::Issue(v, cyc, ") or line.startswith("C::IssueAt(cyc, "):
            cyc = issue = t if args_of(line)[-1] == "t" else cyc
        elif re.match(r"w\d+ = cyc;", line):
            w[line[1:line.index(" ")]] = cyc
        elif line.startswith("C::LoadNow(v, cyc, "):
            a = args_of(line)
            stamp(int(a[-2]), int(a[-1].rstrip("u")))
        elif line == "C::Pending pd;":
            pd = {"vf": 0, "lanes": 0, "q": 0, "p": 0}
        elif line.startswith("C::Divide(pd, "):
            pd["q"] = int(LAST_NUMBER.search(line).group(1))
        elif line.startswith("C::Efu(pd, ") or line.startswith("C::EfuBits(pd, "):
            pd["p"] = int(LAST_NUMBER.search(line).group(1)) or 1
        elif any(line.startswith("C::%s(v, pd, " % name) for name in V.HELD_WRITES):
            name = line[3:line.index("(")]
            a = args_of(line)
            it, dest = V.HELD_WRITES[name]
            if int(a[it]) > 0 and (name not in V.MAYBE_STAMPED or changed):
                pd["vf"], pd["lanes"] = int(a[it]), int(a[dest].rstrip("u"))
        elif line.startswith("C::FinishUpper(v, cyc, "):
            a = args_of(line)
            stamp(int(a[2]), int(a[3].rstrip("u")))
        elif line.startswith("C::Finish(v, cyc, pd, "):
            a = args_of(line)
            written, lanes = int(a[3]), int(a[4].rstrip("u"))
            if pd["vf"] > 0:
                stamp(pd["vf"], pd["lanes"] & ~(lanes if written == pd["vf"] else 0))
            stamp(written, lanes)
            if pd["q"]:
                s["q_busy"], s["q_ready"] = True, cyc + pd["q"]
            if pd["p"]:
                s["p_busy"], s["p_ready"] = True, cyc + pd["p"]
            cyc += 1
        elif line in ("C::End(v, cyc);", "C::Next(cyc);"):
            cyc += 1
    s["cycle"] = cyc
    return issue


def ways_out(lines: list) -> list:
    """The pair's lines that leave the block for somewhere the run goes on (not the program's end)."""
    return [line for line in lines if ("return;" in line or "PS2HOST_VU_NEXT(" in line) and "s.done = true" not in line]


def apply_stamps(text: str, s: dict, w: dict) -> None:
    for r, dest, clock, plus in STAMP.findall(text):
        at = (w["e"] if clock == "we" else s["cycle"]) + int(plus)
        for lane in lanes_of(int(dest)):
            s["ready"][(int(r), lane)] = at


def take_exit(line: str, s: dict, w: dict, chained: bool):
    """A way out taken: its StampReady statements run; the function it goes on in, or None (the driver). Not
    chained: a build without PS2HOST_VU_NEXT - PS2HOST_VU_UNCHAINED's statements run and the driver enters the
    plain block. (A steady loop's function called on the way is taken as not starting: it checks the Vu's ready
    cycles for the fields its pass reads, where it reads them - what the loop head's plain block, entered next,
    checks too.)"""
    held = UNCHAINED.search(line)
    apply_stamps(UNCHAINED.sub("", line), s, w)
    if held and not chained:
        apply_stamps(held.group(1), s, w)
    if "PS2HOST_VU_NEXT(" not in line:
        return None
    name = line.split("PS2HOST_VU_NEXT(")[1].split(")")[0]
    return name if chained else re.sub(r"_e\d+$", "", name)


def visible(s: dict) -> tuple:
    """What code after the block can see of a pipeline state: a ready cycle only while it is ahead of the cycle."""
    return (s["cycle"], tuple(sorted((f, max(x, s["cycle"])) for f, x in s["ready"].items())),
            s["q_ready"] if s["q_busy"] and s["q_ready"] > s["cycle"] else None,
            s["p_ready"] if s["p_busy"] and s["p_ready"] > s["cycle"] else None)


def narrow(pairs: dict, rng: random.Random) -> dict:
    """The program with its vector registers folded onto VF1-VF4, so that pairs read what the pairs just before
    wrote (the stalls stall_plan is about; random registers out of 32 rarely meet) - as the host tests' corpus
    has them."""
    return V.folded_program(pairs, rng)


def check_block(case, block: list, pairs: dict, rng: random.Random, trials: int, mask: int = MASK) -> int:
    """One block alone (emit_block without a Region), every pair of it, from random entry states."""
    text = split_pairs(V.emit_block("B", block, pairs, mask))
    case.assertEqual(len(text), len(block))
    for trial in range(trials):
        want = entry_state(rng, quiet=trial == 0)
        got, w = copy(want), {}
        for i, pc in enumerate(block):
            changed = rng.random() < 0.5
            issue = reference_pair(want, pc, pairs, changed, mask)
            case.assertEqual(issue, generated_pair(text[i], got, w, changed),
                             "pair %d (0x%04X) of block 0x%04X issues at another cycle" % (i, pc, block[0]))
            if ways_out(text[i]):
                case.assertEqual(visible(want), visible(got), "leaving after pair %d of block 0x%04X" % (i, block[0]))
    return trials * len(block)


def functions_of(text: str) -> dict:
    """{name: (its lines before the first pair, its pairs' lines)} of a generated file's block functions."""
    out, name, lines = {}, None, []
    for line in text.split("\n"):
        m = BLOCK.match(line)
        if m:
            name, lines = m.group(1), []
        elif name and line == "}":
            head = lines[:lines.index("    {")] if "    {" in lines else lines
            out[name] = (head, split_pairs(lines))
            name = None
        elif name:
            lines.append(line)
    return out


def walk(case, functions: dict, blocks: dict, pairs: dict, mask: int, start: str, rng: random.Random,
         most: int = 120) -> int:
    """From the plain block `start` through the generated functions as the run would go, taking random ways out;
    each pair's issue cycle against the interpreter's rule, and the visible state wherever the run leaves for code
    that reads the Vu as it is. Returns the pairs run."""
    want = entry_state(rng, quiet=rng.random() < 0.2)
    got = copy(want)
    name, ran = start, 0
    chained = rng.random() < 0.8
    # How the block was entered: by the driver (anything may be pending), or after a pair of the block before -
    # V.leaving_pending: None (nothing pending: its first pair is no way out), "any" (a branch pending: its
    # first pair may leave to anywhere), "end" (the run ends after its first pair).
    pending = "driver"
    targets = []                        # where the branch pending from the block before goes, if the code says
    while name is not None and ran < most:
        head, text = functions[name]
        block = blocks[int(re.search(r"Block([0-9A-F]{4})", name).group(1), 16)]
        case.assertEqual(len(text), len(block), name)
        w = {"e": got["cycle"]}
        if rng.random() < 0.05:
            # It does not start (the limit): what its entry state stood for must be back in the Vu - the
            # interpreter goes on with the block's pairs from the Vu's ready cycles as they are. (Not every ready
            # cycle is there: one no pair can read before its field lands was never stored.)
            apply_stamps(" ".join(line for line in head if "> limit" in line), got, w)
            for i, pc in enumerate(block):
                changed = rng.random() < 0.5
                case.assertEqual(reference_pair(want, pc, pairs, changed, mask),
                                 reference_pair(got, pc, pairs, changed, mask),
                                 "%s not started: the interpreter's pair %d issues at another cycle" % (name, i))
            return ran
        following = None
        for i, pc in enumerate(block):
            changed = rng.random() < 0.5
            issue = reference_pair(want, pc, pairs, changed, mask)
            case.assertEqual(issue, generated_pair(text[i], got, w, changed),
                             "%s: pair %d (0x%04X) issues at another cycle" % (name, i, pc))
            ran += 1
            if (i == 0 and pending == "end") or (i > 0 and pairs[block[i - 1]][1] & 0x40000000):
                break                                   # (the program's end: everything lands)
            exits = ways_out(text[i])
            if i == 0 and pending is None:
                exits = exits[-1:] if len(block) == 1 else []
            elif i > 0 and V.is_branch(*pairs[block[i - 1]])[:2] == (True, "static") and \
                    not V.is_branch(*pairs[block[i - 1]])[2]:
                # The delay slot of a B / BAL: always taken (the way on past it is in the text, never run).
                exits = [line for line in exits if "if (delayed != kNone)" in line]
            if exits and (i == len(block) - 1 or rng.random() < 0.35):
                line = exits[-1] if i == len(block) - 1 and rng.random() < 0.6 else rng.choice(exits)
                following = take_exit(line, got, w, chained)
                if following is None and "s.pc = delayed;" in line and i == 0 and targets:
                    # The delay slot of the block before's branch, to the driver - which enters the plain block at
                    # the branch's target (known code: it reads only what a pair there can read).
                    to = targets[0]
                    if to not in blocks:
                        return ran
                    following = re.sub(r"Block[0-9A-F]{4}.*$", "Block%04X" % to, name) + \
                        ("Fast" if "Fast" in name else "")
                if following is None:
                    case.assertEqual(visible(want), visible(got), "%s: leaving after pair %d" % (name, i))
                pending = V.leaving_pending(pairs[pc][0], pairs[pc][1], pc, mask)
                branch, static, conditional = V.is_branch(pairs[pc][0], pairs[pc][1])
                # (taken: the exit with `delayed` set is the taken branch's)
                targets = [(pc + 8 + V.imm11(pairs[pc][0]) * 8) & mask] \
                    if branch and static and not pairs[pc][1] & 0x40000000 else []
                break
        name = following
    return ran


def check_program(case, unit: int, entries: list, pairs: dict, rng: random.Random, walks: int) -> tuple:
    """A program generated with PS2_VU_ENTRY_STATES, walked from each of its blocks; (pairs run, variants)."""
    mask = 0x3FFF if unit == 1 else 0xFFF
    text = V.generate_files([(unit, entries, pairs)], "test", single="t.cpp")["t.cpp"]
    functions = functions_of(text)
    blocks = {b[0]: b for b in V.blocks_of(pairs, entries, mask)}
    ran = 0
    for start in blocks:
        for kind in ("", "Fast"):
            name = "Vu%dProgram0Block%04X%s" % (unit, start, kind)
            if name in functions:
                for _ in range(walks):
                    ran += walk(case, functions, blocks, pairs, mask, name, rng)
    return ran, sum(1 for name in functions if re.search(r"_e\d+$", name))


class Switches(unittest.TestCase):
    """The generation switches as a test wants them, put back after."""
    wanted = {}

    def setUp(self):
        self.saved = {name: os.environ.get(name) for name in ("PS2_VU_STATIC_STALLS", "PS2_VU_ENTRY_STATES")}
        for name in self.saved:
            os.environ.pop(name, None)
        os.environ.update(self.wanted)

    def tearDown(self):
        for name, value in self.saved.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value


class TestStallPlan(Switches):
    wanted = {"PS2_VU_STATIC_STALLS": "1"}

    def run_programs(self, seed: int, count: int, fold: bool) -> tuple:
        rng = random.Random(seed)
        checked = resolved = 0
        for _ in range(count):
            pairs = V.random_program(rng, 1)
            if fold:
                pairs = narrow(pairs, rng)
            for block in V.blocks_of(pairs, [min(pairs)], MASK):
                plan = V.stall_plan(block, pairs, MASK)
                resolved += sum(1 for step in plan if step["stall"] or step["local"])
                checked += check_block(self, block, pairs, rng, 6)
        return checked, resolved

    def test_random_programs(self):
        checked, _ = self.run_programs(11, 150, fold=False)
        self.assertGreater(checked, 5000)

    def test_programs_that_read_what_they_just_wrote(self):
        checked, resolved = self.run_programs(12, 300, fold=True)
        self.assertGreater(checked, 10000)
        self.assertGreater(resolved, 500)           # (the plan does work something out in them)

    def test_the_model_tells_a_wrong_stall(self):
        """The check is one: a plan with a stall a cycle short is found."""
        rng = random.Random(5)
        real = V.stall_plan
        found = False

        def short(block, pairs, mask, entry=None, snapshots=None):
            plan = real(block, pairs, mask, entry, snapshots)
            for step in plan:
                if step["stall"]:
                    step["stall"] -= 1
            return plan
        V.stall_plan = short
        try:
            for _ in range(40):
                pairs = narrow(V.random_program(rng, 1), rng)
                for block in V.blocks_of(pairs, [min(pairs)], MASK):
                    try:
                        check_block(self, block, pairs, rng, 3)
                    except AssertionError:
                        found = True
        finally:
            V.stall_plan = real
        self.assertTrue(found)

    def test_a_chain_of_four(self):
        """ADD vf1 = vf2 + vf3; ADD vf4 = vf1 + vf1 (reads vf1 a pair after it was written: three cycles' stall,
        a constant); the pairs after read nothing in flight."""
        nop_lower, nop_upper = 0x8000033C, 0x000002FF
        add = lambda fd, fs, ft: 0x28 | (fd << 6) | (fs << 11) | (ft << 16) | (0xF << 21)
        pairs = {0: (nop_lower, add(5, 6, 7)), 8: (nop_lower, add(1, 2, 3)), 16: (nop_lower, add(4, 1, 1)),
                 24: (nop_lower, add(8, 4, 2)), 32: (nop_lower, nop_upper), 40: (nop_lower, nop_upper | 0x40000000),
                 48: (nop_lower, nop_upper)}
        block = V.blocks_of(pairs, [0], MASK)[0]
        plan = V.stall_plan(block, pairs, MASK)
        # Pair 0 and 1 read fields from before the block (on memory); pair 2 reads vf1 written by pair 1 - under
        # the base pair 1's own check started, so a constant; pair 3 reads vf4 from pair 2 (a constant again) and
        # vf2 from before the block - landed for certain by then (the block is 5 cycles in at the least).
        self.assertEqual([len(step["memory"]) for step in plan[:4]], [8, 8, 0, 0])
        self.assertEqual([step["stall"] for step in plan[:4]], [0, 0, 3, 3])
        check_block(self, block, pairs, random.Random(1), 20)

    def test_off_is_the_checks_on_memory(self):
        os.environ["PS2_VU_STATIC_STALLS"] = "0"
        rng = random.Random(2)
        pairs = narrow(V.random_program(rng, 1), rng)
        text = "\n".join(line for block in V.blocks_of(pairs, [min(pairs)], MASK)
                         for line in V.emit_block("B", block, pairs, MASK))
        for name in ("C::Stall(", "C::WaitUntil(", "C::LoadOnly(", "C::StampReady("):
            self.assertNotIn(name, text)


class TestEntryStates(Switches):
    wanted = {"PS2_VU_STATIC_STALLS": "1", "PS2_VU_ENTRY_STATES": "1"}

    def run_programs(self, seed: int, count: int) -> tuple:
        rng = random.Random(seed)
        ran = variants = 0
        for k in range(count):
            pairs = V.random_program(rng, 1)
            if k % 4:
                pairs = narrow(pairs, rng)
            a, b = check_program(self, 1, [min(pairs)], pairs, rng, 12)
            ran, variants = ran + a, variants + b
        return ran, variants

    def test_walks_through_the_variants(self):
        ran, variants = self.run_programs(21, 120)
        self.assertGreater(ran, 20000)
        self.assertGreater(variants, 100)           # (ways out do hand states on)

    def test_the_model_tells_a_stamp_left_out(self):
        """The check is one: a Region that forgets what a variant must put back is found."""
        real = V.Region.plan

        def forgetful(region, block, entry):
            shared = real(region, block, entry)
            shared["bail"] = ""
            shared["edge"] = [{to: "" for to in edges} for edges in shared["edge"]]
            return shared
        V.Region.plan = forgetful
        try:
            with self.assertRaises(AssertionError):
                self.run_programs(22, 60)
        finally:
            V.Region.plan = real

    def test_off_makes_no_variant(self):
        os.environ["PS2_VU_ENTRY_STATES"] = "0"
        rng = random.Random(3)
        pairs = narrow(V.random_program(rng, 1), rng)
        text = V.generate_files([(1, [min(pairs)], pairs)], "test", single="t.cpp")["t.cpp"]
        self.assertNotIn("_e1(", text)
        self.assertNotIn("C::StampReady(", text)


def old_and_new(case, unit: int, entries: list, pairs: dict, rng: random.Random, trials: int) -> int:
    """A program generated twice - PS2_VU_STATIC_STALLS=0 (every stall check on memory, every ready cycle stored:
    the code before stall_plan) and =1 - and each of its functions (plain and Fast) run pair by pair from the same
    random pipeline states: the same issue cycles, and the same visible state wherever the block can leave. This
    does not lean on pair_timing (which stall_plan and reference_pair share): the old statements are the measure.
    Returns the pairs compared."""
    made = []
    for switch in ("0", "1"):
        os.environ["PS2_VU_STATIC_STALLS"] = switch
        made.append(functions_of(V.generate_files([(unit, entries, pairs)], "test", single="t.cpp")["t.cpp"]))
    case.assertEqual(sorted(made[0]), sorted(made[1]))
    ran = 0
    for name in made[0]:
        old, new = made[0][name][1], made[1][name][1]
        case.assertEqual(len(old), len(new), name)
        for trial in range(trials):
            a = entry_state(rng, quiet=trial == 0)
            b, wa, wb = copy(a), {}, {}
            for i in range(len(old)):
                changed = rng.random() < 0.5
                case.assertEqual(generated_pair(old[i], a, wa, changed), generated_pair(new[i], b, wb, changed),
                                 "%s: pair %d issues at another cycle than with the checks on memory" % (name, i))
                case.assertEqual(a["cycle"], b["cycle"], "%s: pair %d" % (name, i))
                if ways_out(new[i]):
                    case.assertEqual(visible(a), visible(b), "%s: leaving after pair %d" % (name, i))
                ran += 1
    return ran


def steady_sites(case, unit: int, entries: list, pairs: dict, rng: random.Random, walks: int) -> int:
    """The program walked (check_program), and at every way out that calls a steady loop's function the pipeline
    as that function can see it (the ready cycles it checks with C::Ready, Q and P) against the interpreter's:
    a ready cycle the block left out (ready_stores, LoadOnly) must be a landed one there. Returns those ways out
    taken."""
    global reference_pair, take_exit
    real_reference, real_exit = reference_pair, take_exit
    latest, taken = [None], [0]

    def reference(s, pc, pairs_, changed, mask):
        latest[0] = s
        return real_reference(s, pc, pairs_, changed, mask)

    def leave(line, s, w, chained):
        out = real_exit(line, s, w, chained)
        if "Steady" in line:
            taken[0] += 1
            case.assertEqual(visible(latest[0]), visible(s), "what a steady loop is called with: " + line[:120])
        return out
    reference_pair, take_exit = reference, leave
    try:
        check_program(case, unit, entries, pairs, rng, walks)
    finally:
        reference_pair, take_exit = real_reference, real_exit
    return taken[0]


class TestAgainstTheChecksOnMemory(Switches):
    """stall_plan's code against the code before it (2026-12-15, after the game's pictures in the fast kind were
    in question): the two generations run side by side."""

    def test_random_programs(self):
        rng = random.Random(31)
        ran = 0
        for k in range(150):
            pairs = V.random_program(rng, 1, flag_reads=(True, "mac", False)[k % 3])
            if k % 4:
                pairs = narrow(pairs, rng)
            ran += old_and_new(self, 1, [min(pairs)], pairs, rng, 4)
        self.assertGreater(ran, 10000)

    def test_a_wrong_stall_is_told(self):
        """The comparison is one: a plan a cycle short differs from the checks on memory."""
        rng = random.Random(32)
        real = V.stall_plan

        def short(block, pairs, mask, entry=None, snapshots=None):
            plan = real(block, pairs, mask, entry, snapshots)
            for step in plan:
                if step["stall"]:
                    step["stall"] -= 1
            return plan
        V.stall_plan = short
        try:
            with self.assertRaises(AssertionError):
                for _ in range(40):
                    pairs = narrow(V.random_program(rng, 1), rng)
                    old_and_new(self, 1, [min(pairs)], pairs, rng, 3)
        finally:
            V.stall_plan = real

    def test_a_games_programs(self):
        """PS2_VU_TEST_MANIFEST=<a game's vu_programs.txt> (--vu-record's): every recorded VU1 program both ways,
        and what its steady loops are called with (God of War II's 562 programs 2026-12-15: 102432 pairs the same,
        12646 calls of steady loops with the interpreter's state). Skipped without it - the test needs no game."""
        manifest = os.environ.get("PS2_VU_TEST_MANIFEST")
        if not manifest or not os.path.exists(manifest):
            self.skipTest("PS2_VU_TEST_MANIFEST not set")
        rng = random.Random(33)
        ran = calls = 0
        for unit, entries, pairs in V.read_manifest(manifest):
            if unit != 1:
                continue
            ran += old_and_new(self, unit, entries, pairs, rng, 4)
            if len(entries) == 1:
                os.environ["PS2_VU_STATIC_STALLS"] = "1"
                calls += steady_sites(self, unit, entries, pairs, rng, 8)
        print("%d pairs the same both ways, %d calls of steady loops with the interpreter's state" % (ran, calls))
        self.assertGreater(ran, 0)


class TestJumps(unittest.TestCase):
    """PS2HOST_VU_JUMP in the generated text (vurecomp's add_jumps): at every way out to the driver's loop at a
    target not known at generation, in every program; PS2_VU_JUMPS=0: the text as before. (What it
    does is the host tests': VuJumpsStraightOn, VuCompiledIsTheInterpreter.)"""

    def setUp(self):
        self.saved = os.environ.pop("PS2_VU_JUMPS", None)

    def tearDown(self):
        os.environ.pop("PS2_VU_JUMPS", None)
        if self.saved is not None:
            os.environ["PS2_VU_JUMPS"] = self.saved

    def text(self, programs: list) -> str:
        return V.generate_files(programs, "test", single="t.cpp")["t.cpp"]

    def test_a_jump_group(self):
        group = V.jump_group(random.Random(7), flag_reads=False)
        self.assertEqual([p[1] for p in group][::3], [[V.JUMP_MAIN], [V.JUMP_ROUTINE]])
        text = self.text(group)
        exits = [line for line in text.split("\n") if V.JUMP_EXIT in line and "s.done = true" not in line]
        # (each block: its first pair's way out for a branch pending from before; the three with a JALR or JR
        # one more after the delay slot - plain and Fast)
        self.assertGreaterEqual(len(exits), 2 * (4 + 3))
        for line in exits:
            self.assertTrue(line.endswith("C::Cycle(v) = cyc; PS2HOST_VU_JUMP(); return; }"), line)
        os.environ["PS2_VU_JUMPS"] = "0"
        off = self.text(group)
        self.assertNotIn("PS2HOST_VU_JUMP", off)
        self.assertEqual(off, text.replace("PS2HOST_VU_JUMP(); ", ""))

    def test_in_a_program_entered_at_every_pair_too(self):
        rng = random.Random(8)
        pairs = V.random_program(rng, 1)
        for entries in (sorted(pairs), [min(pairs)]):
            text = self.text([(1, entries, pairs)])
            exits = [line for line in text.split("\n") if V.JUMP_EXIT in line and "s.done = true" not in line]
            self.assertTrue(exits)
            self.assertTrue(all("PS2HOST_VU_JUMP(); return; }" in line for line in exits))
        group = V.jump_group(rng, flag_reads=True, everywhere=True)
        self.assertGreater(len(group[3][1]), 1)
        self.assertEqual(group[3][1][0], V.JUMP_ROUTINE)


if __name__ == "__main__":
    unittest.main()
