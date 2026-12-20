import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import forced_failures as ff  # noqa: E402


def switch(name):
    return next(s for s in ff.SWITCHES if s["name"] == name)


def test_expected_lines_match_what_the_code_prints():
    # the lines as the C++ writes them (format strings filled in): each switch's expectations must match
    samples = {
        "effect-images": "[display] test: a 640x448 image (1.1 MB) refused (RECOMP_VK_FAIL_ALLOC_MB=0)\n"
                         "[display] FXAA / SMAA off: vkCreateImage (FXAA) failed (VkResult -2) - the picture shown "
                         "without it\n[display] the scaling (FSR, sharpening, downsample) off: vkCreateImage (FSR) "
                         "failed (VkResult -2) - the picture shown without it\n",
        "vulkan-1.2": "window: Vulkan on NVIDIA GeForce RTX 3050 Ti Laptop GPU (Vulkan 1.4.312, driver 1; "
                      "1.1 + extensions)\n",
        "no-vulkan": "window: no Vulkan display (test: PS2HOST_TEST_NO_VULKAN); drawing with GDI\n",
    }
    for name, text in samples.items():
        assert ff.check_log(text, switch(name)) == [], name
        assert ff.check_log("", switch(name)) == switch(name)["expect"]


def test_the_code_prints_them():
    # every switch's environment variable is read in the engine's sources, and the format strings are there
    sources = "".join(p.read_text(encoding="utf-8", errors="replace")
                      for d in ("host/src", "gpu/src") for p in (ROOT / d).rglob("*.cpp"))
    sources += (ROOT / "gpu/src/gpu_internal.h").read_text(encoding="utf-8")
    for s in ff.SWITCHES:
        for var in s["env"]:
            assert '"%s"' % var in sources, var
    for text in ("refused (RECOMP_VK_FAIL_ALLOC_MB=%lld)", "off: %s - the picture shown without it",
                 "test: PS2HOST_TEST_NO_VULKAN", "drawing with GDI", "\"core 1.3\" : \"1.1 + extensions\"",
                 "[report] a test's crash in %d s"):
        assert text in sources, text


def test_list_and_platforms(capsys):
    assert ff.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert all(s["name"] in out for s in ff.SWITCHES)
    assert all(var in out for var in ("PS2HOST_TEST_NO_AVX2", "PS2HOST_TEST_CRASH", "PS2HOST_AUDIO_WAVEOUT"))
    assert ff.applies(switch("effect-images"))
    assert ff.applies(switch("no-vulkan")) == sys.platform.startswith("win32")
    assert all(re.compile(e) for s in ff.SWITCHES for e in s["expect"])
