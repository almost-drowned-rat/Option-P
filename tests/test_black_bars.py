import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import black_bars as bb  # noqa: E402


def picture(w, h, inner, colour=(90, 120, 60)):
    """Black w x h with `inner` (x0, y0, x1, y1, exclusive) filled."""
    im = Image.new("RGB", (w, h), (0, 0, 0))
    ImageDraw.Draw(im).rectangle([inner[0], inner[1], inner[2] - 1, inner[3] - 1], fill=colour)
    return im


def test_bars_from_each_edge():
    m = bb.bars(picture(640, 480, (10, 16, 630, 464)))
    assert (m["top"], m["bottom"], m["left"], m["right"]) == (16, 16, 10, 10)
    assert bb.bars(Image.new("RGB", (64, 48)))["black"]


def test_a_set_keeps_only_the_bars_every_picture_has():
    a = bb.bars(picture(640, 480, (0, 16, 640, 464)))          # 16-line bars (Orta's overscan)
    b = bb.bars(picture(640, 480, (0, 40, 640, 464)))          # a dark sky: 40 dark rows on top by chance
    dark = bb.bars(Image.new("RGB", (640, 480)))               # a black picture between scenes: left out
    c = bb.common([a, b, dark])
    assert (c["top"], c["bottom"]) == (16, 16)
    assert bb.judge(c, "gameplay")
    assert bb.common([dark]) == {}


def test_gameplay_and_menu_rules():
    full = bb.common([bb.bars(picture(1920, 1080, (0, 0, 1920, 1080)))])
    assert bb.judge(full, "gameplay") == [] and bb.judge(full, "menu") == []
    pillar = bb.common([bb.bars(picture(1920, 1080, (240, 0, 1680, 1080)))])     # 1440x1080 = 4:3
    assert bb.judge(pillar, "menu") == []
    assert len(bb.judge(pillar, "gameplay")) == 2
    wrong = bb.common([bb.bars(picture(1920, 1080, (100, 0, 1820, 1080)))])     # 1720x1080
    assert "not 4:3" in bb.judge(wrong, "menu")[0]
    letter = bb.common([bb.bars(picture(1920, 1080, (0, 60, 1920, 1020)))])
    assert len(bb.judge(letter, "menu")) == 2


def test_near_black_noise_is_a_bar_brighter_is_not():
    im = picture(64, 48, (0, 4, 64, 48))
    im.putpixel((5, 0), (5, 5, 5))                  # level 5: still a bar row
    assert bb.bars(im)["top"] == 4
    im.putpixel((6, 1), (40, 40, 40))               # a real pixel in row 1: the bar ends there
    assert bb.bars(im)["top"] == 1


def test_main(tmp_path, capsys):
    picture(320, 240, (0, 8, 320, 232)).save(tmp_path / "a.png")
    picture(320, 240, (0, 8, 320, 240)).save(tmp_path / "b.bmp")
    assert bb.main([str(tmp_path), "--gameplay"]) == 1
    out = capsys.readouterr().out
    assert "top 8 bottom 0" in out and "FAIL" in out
    assert bb.main([str(tmp_path)]) == 0
