"""Tests for regress.py / regress_all.py: the VU set (--vu exact / default), the renderer from the run's own
arguments (and an old .soft recording kept), {memcard:<folder>} starting from a copy, recording the default VU path
only when two runs agree. A stand-in port (a small Python script) draws "pictures" from what it was asked."""

import io
import json
import os
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stdout

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

import regress  # noqa: E402
import regress_all  # noqa: E402

# The stand-in port: one picture whose bytes say the VU FLOAT asked, the renderer and the card's save; with
# FAKE_NOISE in its environment a picture that differs every run; a save written to its card.
FAKE_PORT = textwrap.dedent('''
    import os, sys, time
    argv = sys.argv[1:]
    frames = argv[argv.index("--frames") + 1]
    card = argv[argv.index("--memcard") + 1] if "--memcard" in argv else None
    seed = ""
    if card and os.path.exists(os.path.join(card, "save.bin")):
        seed = open(os.path.join(card, "save.bin")).read()
    vu = "exact" if "vu_float=exact" in argv else "default"
    gpu = "--gpu" in argv
    device = os.environ.get("FAKE_GPU", "NVIDIA GeForce RTX 3050 Ti Laptop GPU")
    if gpu:
        print("gpu: drawing on %s (Vulkan 1.3.0, driver 1; core 1.3) instead of the software GS" % device)
    with open(os.path.join(frames, "frame_000200.bmp"), "w") as h:
        h.write("vu=%s gpu=%s seed=%s%s" % (vu, gpu, seed, " amd" if gpu and "Radeon" in device else ""))
    if os.environ.get("FAKE_NOISE"):
        with open(os.path.join(frames, "frame_000400.bmp"), "w") as h:
            h.write(str(time.perf_counter_ns()))
    if card:
        with open(os.path.join(card, "save.bin"), "w") as h:
            h.write(seed + "+played")
''')


def read(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


class RegressTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="test_regress_")
        self.game = os.path.join(self.dir, "games", "g")
        self.runs = os.path.join(self.game, "port", "runs")
        os.makedirs(self.runs)
        with open(os.path.join(self.game, "game.json"), "w") as h:
            json.dump({"executable": "GAME.ELF"}, h)
        self.exe = os.path.join(self.dir, "fake_port.py")
        with open(self.exe, "w") as h:
            h.write(FAKE_PORT)
        os.environ.pop("FAKE_NOISE", None)
        os.environ.pop("FAKE_GPU", None)

    def tearDown(self):
        os.environ.pop("FAKE_NOISE", None)
        os.environ.pop("FAKE_GPU", None)
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def args(self, text):
        with open(os.path.join(self.runs, "r.args"), "w") as h:
            h.write(text)

    def regress(self, *extra):
        out = io.StringIO()
        with redirect_stdout(out):
            status = regress.main(["--game", self.game, "r", "--exe", self.exe] + list(extra))
        return status, out.getvalue()

    def crc_file(self, name):
        path = os.path.join(self.runs, name)
        return read(path) if os.path.exists(path) else None

    def test_exact_and_default_are_two_sets(self):
        self.args("--virtual-time")
        self.assertEqual(self.regress("--update")[0], 0)
        self.assertEqual(self.regress("--vu", "default", "--update")[0], 0)
        exact, default = self.crc_file("r.soft.crc"), self.crc_file("r.soft.vudefault.crc")
        self.assertTrue(exact and default and exact != default, "two sets, the VU asked differs")
        self.assertEqual(self.regress()[0], 0)
        self.assertEqual(self.regress("--vu", "default")[0], 0)

    def test_default_recorded_only_when_two_runs_agree(self):
        self.args("--virtual-time")
        os.environ["FAKE_NOISE"] = "1"
        status, out = self.regress("--vu", "default", "--update")
        self.assertEqual(status, 1)
        self.assertIn("not recorded", out)
        self.assertIsNone(self.crc_file("r.soft.vudefault.crc"))

    def test_renderer_from_the_runs_own_arguments(self):
        self.args("--virtual-time --gpu")
        self.assertEqual(self.regress("--update")[0], 0)
        self.assertIsNotNone(self.crc_file("r.gpu.crc"))
        self.assertIsNone(self.crc_file("r.soft.crc"))

    def test_old_soft_recording_of_a_gpu_run_kept(self):
        self.args("--virtual-time --gpu")
        self.regress("--update")
        os.rename(os.path.join(self.runs, "r.gpu.crc"), os.path.join(self.runs, "r.soft.crc"))
        status, out = self.regress()
        self.assertEqual(status, 0)
        self.assertIn("recorded before the run's own --gpu counted", out)
        self.assertIsNone(self.crc_file("r.gpu.crc"), "no second file made")

    def test_memcard_seeded_from_a_copy(self):
        seed = os.path.join(self.game, "build", "memcard_x")
        os.makedirs(seed)
        with open(os.path.join(seed, "save.bin"), "w") as h:
            h.write("chapter3")
        self.args("--virtual-time --memcard {memcard:build/memcard_x}")
        self.assertEqual(self.regress("--update")[0], 0)
        self.assertIn("memcard/save.bin", self.crc_file("r.soft.crc"))
        self.assertEqual(read(os.path.join(seed, "save.bin")), "chapter3", "the named card never written")
        self.assertEqual(self.regress()[0], 0, "every run starts from the same save")

    def test_memcard_missing_seed_is_an_error(self):
        self.args("--virtual-time --memcard {memcard:build/none}")
        with self.assertRaises(FileNotFoundError):
            self.regress()

    def test_vendor_sets(self):
        # NVIDIA's recording is the plain set (this project's); an AMD GPU draws one picture differently
        self.args("--virtual-time --gpu")
        self.assertEqual(self.regress("--update")[0], 0)
        status, out = self.regress("--vendor", "auto")
        self.assertEqual(status, 0)
        self.assertIn("vendor: nvidia (NVIDIA GeForce RTX 3050 Ti Laptop GPU)", out)
        self.assertIn("no nvidia set (r.gpu.nvidia.crc) yet - compared with r.gpu.crc", out)
        os.environ["FAKE_GPU"] = "AMD Radeon RX 6600"
        status, out = self.regress("--vendor", "auto")
        self.assertEqual(status, 1, "the plain (NVIDIA) set differs on AMD")
        self.assertIn("a difference may be the vendor's", out)
        self.assertEqual(self.regress("--vendor", "auto", "--update")[0], 0)
        self.assertIsNotNone(self.crc_file("r.gpu.amd.crc"))
        self.assertNotEqual(self.crc_file("r.gpu.amd.crc"), self.crc_file("r.gpu.crc"), "the plain set kept")
        status, out = self.regress("--vendor", "auto")
        self.assertEqual(status, 0)
        self.assertNotIn("compared with", out)
        self.assertEqual(self.regress()[0], 1, "without --vendor: the plain set, as before")
        self.assertEqual(regress_all.recorded_runs(self.game), [("r", True, "exact")], "one run, two vendor sets")

    def test_vendor_names(self):
        v = regress.vendor_of
        self.assertEqual([v("NVIDIA GeForce RTX 3050 Ti Laptop GPU"), v("AMD Radeon RX 6600"), v("Intel(R) Arc(tm)"),
                          v("Adreno (TM) 740"), v("llvmpipe (LLVM 17.0.6, 256 bits)"), v("Mystery GPU")],
                         ["nvidia", "amd", "intel", "qualcomm", "software", "other"])
        self.assertEqual(regress.device_of("x\ngpu: drawing on AMD Radeon 780M (Vulkan 1.3.2) instead of\n"),
                         "AMD Radeon 780M")
        self.assertEqual(regress.device_of("nothing"), "")

    def test_parse_recording(self):
        p = regress_all.parse_recording
        self.assertEqual(p("r.gpu.amd.crc"), ("r", "gpu", "exact"))
        self.assertEqual(p("r.gpu.amd.vudefault.crc"), ("r", "gpu", "default"))
        self.assertIsNone(p("r.soft.amd.crc"), "the software GS draws alike everywhere: no vendor sets")
        self.assertEqual(p("pgo_gameplay.soft.crc"), ("pgo_gameplay", "soft", "exact"))
        self.assertEqual(p("pgo_gameplay.gpu.vudefault.crc"), ("pgo_gameplay", "gpu", "default"))
        self.assertEqual(p("a.b.gpu.crc"), ("a.b", "gpu", "exact"))
        self.assertIsNone(p("r.gpu.vufoo.crc"))
        self.assertIsNone(p("r.crc"))
        self.assertIsNone(p("r.args"))

    def test_regress_all_finds_both_sets(self):
        self.args("--virtual-time")
        self.regress("--update")
        self.regress("--vu", "default", "--update")
        self.assertEqual(regress_all.recorded_runs(self.game), [("r", False, "exact"), ("r", False, "default")])


if __name__ == "__main__":
    unittest.main()
