/*
 * Drawing a port's own menu pages over the game's picture in the game's look (the maintainer's rule 2026-11-21: a
 * port's menus look like its game's): the primitives ZOE's and God of War II's ports each wrote for themselves
 * (consolidation C.4 - ZOE overrides.cpp's text / box lambdas, ButtonMask, SetPlacedTexts; God of War II's
 * menu_font.cpp ShowMenuTexts, MenuButton and both ports' scrolling window). The look stays the port's: the game's
 * frame, its colours, letter sizes and line widths are parameters; nothing here picks a colour.
 *
 * Coordinates are the game's frame pixels (ZOE 512 x 448, God of War II 512 x 512), turned into the GameText
 * fractions ps2host::SetGameTexts takes.
 */

#ifndef PS2HOST_MENU_DRAW_H
#define PS2HOST_MENU_DRAW_H

#include <cstdint>
#include <string>
#include <vector>

#include "ps2host/run.h"

namespace ps2host::menu {

/* The game's picture the page is laid out in, and the engine lettering's look there. */
struct Frame {
    float width = 512.0f;          // the frame's pixels across (both ports: 512)
    float height = 448.0f;         // and down (ZOE 448, God of War II 512)
    float letters = 14.0f;         // a text's height in frame pixels (the game's rows)
    float stretch = 1.0f;          // the letters' width times this (ZOE's wider lettering ~1.2)
    float baseline = 0.0f;         // added to y (ZOE's rows sit 2 pixels lower than their box)
};

/* A text in the engine's lettering at x, y (frame pixels; x its left edge, its right edge with `right`). */
GameText Text(const Frame& f, const std::string& s, float x, float y, std::uint32_t colour, bool right = false);
/* How wide Text draws `s` (frame pixels) - a port's legend laid out by its words' widths (ZOE's menus in the game's
   language, 2026-12-20: "PREDEFINITO" is wider than "DEFAULT"). */
float TextWidth(const Frame& f, const std::string& s);
/* A filled box: `cover` 0..255 its opacity (a dark ground 176, a picked-row band 60, a line 255). */
GameText Box(const Frame& f, float x, float y, float w, float h, std::uint32_t colour, std::uint8_t cover = 255);
/* A box's outline, `thickness` pixels wide, inside x, y, w, h: four Boxes. */
void Outline(std::vector<GameText>& out, const Frame& f, float x, float y, float w, float h, float thickness,
             std::uint32_t colour);

/* The rows of a list shown `shown` at a time around the picked one (both ports' scrolling window: the picked row
   in the middle, clamped to the list's ends). */
struct Window {
    int first = 0;
    int end = 0;                   // one past the last shown
};
Window ListWindow(int rows, int picked, int shown);

/* A DualShock face button's sign as a coverage mask (size x size, 0..255), as the game's legends draw it. */
enum class Sign { kCircle, kCross, kTriangle, kSquare, kDisc };
/* The sign for a pad button bit (0x2000 circle, 0x4000 cross, 0x1000 triangle, 0x8000 square). */
Sign SignOf(unsigned button);
/* `line` the stroke's width as a share of the size (ZOE ~0.1 at 16, God of War II ~0.14 at 32), `extent` the
   symbol's half-size as a share (ZOE 0.375, God of War II 0.25 inside its disc). A disc fills to the edge. */
std::vector<std::uint8_t> SignMask(Sign sign, unsigned size, float line = 0.1f, float extent = 0.375f);
/* A mask drawn in `colour` into x, y, w, h (frame pixels). */
GameText Mask(const Frame& f, std::vector<std::uint8_t> mask, unsigned size, float x, float y, float w, float h,
              std::uint32_t colour);

/* How a legend's button signs look: the pad's sign alone (ZOE: in the words' grey) or in a dark disc with the
   button's own colour (God of War II), and whether the keyboard & mouse icon replaces it while those are in use
   (Option P prompts, the maintainer 2026-12-09; off where a port keeps its own drawn signs - ZOE, 12-13). */
struct SignStyle {
    unsigned resolution = 16;      // the mask's pixels across
    float line = 0.1f, extent = 0.375f;
    bool disc = false;
    std::uint32_t disc_colour = 0x06080C;
    std::uint32_t colour = 0x808080;               // the sign's colour without a disc
    std::uint32_t circle = 0xFFFFFF, cross = 0xFFFFFF, triangle = 0xFFFFFF, square = 0xFFFFFF;   // in a disc
    bool keyboard_icons = true;
    float icon_scale = 1.6f;       // an icon is larger than the sign: it carries its own margin
};
/* A pad button's sign (or the bound key's icon) with its middle at cx, cy, `size` frame pixels across. */
void ButtonSign(std::vector<GameText>& out, const Frame& f, unsigned button, float cx, float cy, float size,
                const SignStyle& style);

/* A legend line: "<sign> <word>" pairs ("O SELECT  X BACK"). The words in the game's lettering are the port's:
   `word` draws one with its left edge at x and its letters' top at y, `width` measures it (frame pixels). Laid out
   from `x` (left) or centred on it. */
struct LegendItem {
    unsigned button;
    std::string word;
};
struct LegendLayout {
    float sign = 7.0f;             // the sign's size
    float sign_dy = 0.0f;          // its middle below the words' top, minus half its size (ZOE 0, God of War II 3)
    float word_gap = 3.0f;         // from the sign to its word
    float item_gap = 10.0f;        // from a word to the next sign
    bool centre = false;
};
using WordDraw = void (*)(std::vector<GameText>& out, const std::string& word, float x, float y, void* port);
using WordWidth = float (*)(const std::string& word, void* port);
void Legend(std::vector<GameText>& out, const Frame& f, const std::vector<LegendItem>& items, float x, float y,
            const LegendLayout& layout, const SignStyle& style, WordDraw word, WordWidth width, void* port = nullptr);

/* A 2D page in a wide picture pressed into its 4:3 middle as the game's own UI there: each x about the middle by
   `squeeze` ((4/3) / the shape; 1 = untouched), a mask's width by it. A ground over the whole picture (a mask as
   wide as it) stays whole. */
void Squeeze(std::vector<GameText>& texts, float squeeze);

}  // namespace ps2host::menu

#endif
