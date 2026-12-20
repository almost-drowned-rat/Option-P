import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import framediff  # noqa: E402


def write_bmp(path, width, height, pixel, bpp=24):
    """A bottom-up BMP; pixel(x, y) -> (r, g, b), y from the top."""
    step = bpp // 8
    pad = bytes(-(width * step) % 4)
    rows = b""
    for y in reversed(range(height)):
        for x in range(width):
            r, g, b = pixel(x, y)
            rows += bytes((b, g, r)) + (b"\xff" if step == 4 else b"")
        rows += pad
    head = struct.pack("<IiiHHIIiiII", 40, width, height, 1, bpp, 0, len(rows), 0, 0, 0, 0)
    path.write_bytes(b"BM" + struct.pack("<IHHI", 54 + len(rows), 0, 0, 54) + head + rows)


def read_png(path):
    """(width, height, rows of (r, g, b)) of an RGB PNG whose rows have filter 0 (as write_png's)."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    at, packed, size = 8, b"", None
    while at < len(data):
        length, kind = struct.unpack_from(">I4s", data, at)
        body = data[at + 8:at + 8 + length]
        assert struct.unpack_from(">I", data, at + 8 + length)[0] == zlib.crc32(kind + body) & 0xFFFFFFFF
        if kind == b"IHDR":
            size = struct.unpack_from(">II", body)
            assert body[8:] == bytes((8, 2, 0, 0, 0))
        elif kind == b"IDAT":
            packed += body
        at += 12 + length
    width, height = size
    raw = zlib.decompress(packed)
    assert len(raw) == height * (1 + width * 3)
    rows = []
    for y in range(height):
        line = raw[y * (1 + width * 3):(y + 1) * (1 + width * 3)]
        assert line[0] == 0
        rows.append([tuple(line[1 + 3 * x:4 + 3 * x]) for x in range(width)])
    return width, height, rows


def base(x, y):
    return (30 + 10 * x, 60 + 10 * y, 90)


def changed(x, y):                                           # two pixels far off, one within the slack
    if (x, y) in ((2, 1), (4, 3)):
        return (255, 255, 255)
    if (x, y) == (0, 0):
        return (34, 60, 90)
    return base(x, y)


def frames(tmp_path, bpp_second=24):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    write_bmp(a / "frame_100.bmp", 5, 4, base)              # 5 wide: a 24-bit row has a pad byte
    write_bmp(b / "frame_100.bmp", 5, 4, changed, bpp_second)
    write_bmp(a / "frame_200.bmp", 5, 4, base)
    write_bmp(b / "frame_200.bmp", 5, 4, base)
    write_bmp(a / "frame_300.bmp", 5, 4, base)
    write_bmp(b / "frame_300.bmp", 5, 4, lambda x, y: (0, 0, 0) if y == 2 else base(x, y))
    write_bmp(a / "frame_400.bmp", 5, 4, base)              # only the first run has it
    return a, b


def test_compare_counts_and_box(tmp_path):
    a, b = frames(tmp_path)
    share, worst, box = framediff.compare(str(a / "frame_100.bmp"), str(b / "frame_100.bmp"), 8, None)
    assert share == 18 / 20 and worst == 205 and box == (2, 1, 4, 3)
    share, worst, box = framediff.compare(str(a / "frame_100.bmp"), str(b / "frame_100.bmp"), 0, None)
    assert share == 17 / 20 and box == (0, 0, 4, 3)          # no slack: the third pixel counts
    assert framediff.compare(str(a / "frame_200.bmp"), str(b / "frame_200.bmp"), 8, None) == (1.0, 0, None)


def test_report_and_min(tmp_path, capsys):
    a, b = frames(tmp_path)
    assert framediff.main([str(a), str(b)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "frame_100.bmp   90.00% agree  largest difference 205  in x 2-4, y 1-3"
    assert out[1] == "frame_200.bmp  100.00% agree  largest difference   0"
    assert out[2].startswith("frame_300.bmp   75.00% agree") and "in x 0-4, y 2-2" in out[2]
    assert out[3] == "3 frames, 88.33% of pixels agree on average"
    assert framediff.main([str(a), str(b), "--min", "80"]) == 1
    assert "frame_300.bmp" in [line.split()[0] for line in capsys.readouterr().out.splitlines() if "BELOW 80.0%" in line]
    assert framediff.main([str(a), str(tmp_path)]) == 1      # no frames in common


def test_diff_dir_marks_the_differing_pixels(tmp_path):
    a, b = frames(tmp_path)
    out = tmp_path / "diff"
    assert framediff.main([str(a), str(b), "--diff-dir", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["frame_100.png", "frame_200.png", "frame_300.png"]
    width, height, rows = read_png(out / "frame_100.png")
    assert (width, height) == (5, 4)
    assert rows[1][2] == (255, 0, 0) and rows[3][4] == (255, 0, 0)
    assert rows[0][0] == (10, 20, 30) and rows[2][3] == (20, 26, 30)      # the first picture, dimmed to a third


def test_panels_for_the_most_different_frames(tmp_path, capsys):
    a, b = frames(tmp_path, bpp_second=32)                  # a 32-bit picture beside a 24-bit one
    out = tmp_path / "panels"
    assert framediff.main([str(a), str(b), "--panel-dir", str(out), "--top", "1"]) == 0
    assert [p.name for p in out.iterdir()] == ["frame_300.png"]            # the most different one only
    assert "frame_300.png (75.00% agree)" in capsys.readouterr().out
    assert framediff.main([str(a), str(b), "--panel-dir", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["frame_100.png", "frame_300.png"]   # none for the equal frame
    width, height, rows = read_png(out / "frame_100.png")
    assert (width, height) == (15, 4)
    for y in range(4):
        assert rows[y][0:5] == [base(x, y) for x in range(5)]              # the first picture
        assert rows[y][5:10] == [changed(x, y) for x in range(5)]          # the second
    assert rows[1][12] == (255, 0, 0) and rows[3][14] == (255, 0, 0)       # the marked one
    assert rows[0][10] == (10, 20, 30)
    assert sum(pixel == (255, 0, 0) for row in rows for pixel in row[10:]) == 2
