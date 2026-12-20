import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import hot_path_io as h  # noqa: E402

SRC = """
#include <cstdio>
void Cold() { std::fprintf(stderr, "fine here\\n"); }
// hot-path: test worker
void Hot(int n) {
    int big = 500'000;                       // a digit separator, not a char literal
    const char* s = "fprintf( in a string";  // fprintf( in a comment
    if (n) {
        std::fprintf(stderr, "[x] %d\\n", n);
    }
    fflush(stderr);
    std::fprintf(stderr, "ok\\n");  // hot-path-ok: once, before the loop
    LogQueued("[x] %d", n);
    my_fprintf(1);
    obj.fwrite(2);
    std::cerr << "no";
}
void AlsoCold() { std::fopen("a", "r"); }
"""


def test_findings_only_in_the_marked_block():
    found, listed = h.check_text("t.cpp", SRC)
    lines = sorted(line for _, line, _ in found)
    text = SRC.split("\n")
    assert [text[l - 1].strip().split("(")[0] for l in lines] == ["std::fprintf", "fflush", "std::cerr << \"no\";"]
    assert listed == [("t.cpp", 4, "test worker", 13)]


def test_mark_needs_a_block_and_a_name():
    found, _ = h.check_text("t.cpp", "// hot-path: x\n")
    assert found and "without a brace block" in found[0][2]
    found, _ = h.check_text("t.cpp", "// hot-path:\nvoid F() {}\n")
    assert found and "say which thread" in found[0][2]


def test_stripping_keeps_lines():
    for text in ("a = 1'000;\nb = 2;\n", "x = 'unterminated\ny = 1;\n", 's = "a\\"b";\n// c\n/* d\ne */\n',
                 'r = R"(a "b"\nc)";\n'):
        code = h.strip_code(text)
        assert len(code) == len(text) and code.count("\n") == text.count("\n"), text


def test_toolkit_is_clean():
    assert h.main([]) == 0
