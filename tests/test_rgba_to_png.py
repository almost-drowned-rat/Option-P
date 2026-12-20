import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rgba_to_png  # noqa: E402
from test_framediff import read_png  # noqa: E402


def rgba(width, height, alpha=0x80):
    return bytes(c for y in range(height) for x in range(width) for c in (10 * x, 20 * y, 7, alpha))


def expected(width, height):
    return [[(10 * x, 20 * y, 7) for x in range(width)] for y in range(height)]


def test_dumps_named_by_the_log(tmp_path, capsys):
    (tmp_path / "gpu_tex_0_17.rgba").write_bytes(rgba(3, 2))
    (tmp_path / "gpu_tex_1_40.rgba").write_bytes(rgba(4, 4, alpha=0))
    (tmp_path / "gpu_tex_2_41.rgba").write_bytes(rgba(4, 4)[:-8])         # cut short: skipped
    log = tmp_path / "run.log"
    log.write_text("boot\n"
                   "[texdump] 0_17: frame 4812 3x2 psm 13, from the GPU's memory\n"
                   "[texdump]   cbp 3A00 csa 0 cld 1 kept; rows 0001, model's 0001, GPU's 0001\n"
                   "[texdump] 1_40: 4x4 psm 00\n"                          # the older line, without the frame
                   "[texdump] 2_41: frame 4813 4x4 psm 00, from the CPU's\n"
                   "[texdump] 3_50: frame 4813 8x8 psm 00, from the CPU's\n"   # no file for it
                   "[texdump] frame 4814 prim 9: memory the same, the decode kept (x)\n", encoding="utf-8")
    assert rgba_to_png.log_sizes(str(log)) == {"0_17": (3, 2), "1_40": (4, 4), "2_41": (4, 4), "3_50": (8, 8)}
    assert rgba_to_png.main([str(tmp_path), str(log)]) == 0
    out = capsys.readouterr().out
    assert "skipped" in out and "2 PNGs written" in out
    assert read_png(tmp_path / "gpu_tex_0_17.png") == (3, 2, expected(3, 2))
    assert read_png(tmp_path / "gpu_tex_1_40.png") == (4, 4, expected(4, 4))   # alpha 0: the colour all the same
    assert not (tmp_path / "gpu_tex_2_41.png").exists() and not (tmp_path / "gpu_tex_3_50.png").exists()


def test_files_of_a_given_size(tmp_path):
    (tmp_path / "a.rgba").write_bytes(rgba(5, 3))
    (tmp_path / "b.bin").write_bytes(rgba(5, 3) + b"more")                 # longer than the size: its start
    assert rgba_to_png.main(["--size", "5x3", str(tmp_path / "a.rgba"), str(tmp_path / "b.bin")]) == 0
    assert read_png(tmp_path / "a.png") == (5, 3, expected(5, 3))
    assert read_png(tmp_path / "b.png") == (5, 3, expected(5, 3))


def test_nothing_written_is_exit_1(tmp_path):
    log = tmp_path / "run.log"
    log.write_text("no dump lines\n", encoding="utf-8")
    assert rgba_to_png.main([str(tmp_path), str(log)]) == 1
    (tmp_path / "short.rgba").write_bytes(b"\0" * 7)
    assert rgba_to_png.main(["--size", "2x1", str(tmp_path / "short.rgba")]) == 1
