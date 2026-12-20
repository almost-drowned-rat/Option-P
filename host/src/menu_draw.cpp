/*
 * A port's own menu pages in the game's look (menu_draw.h).
 */

#include "ps2host/menu_draw.h"

#include "ps2host/prompts.h"
#include "ps2host/wide_picture.h"
#include "game_text.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace ps2host::menu {

GameText Text(const Frame& f, const std::string& s, float x, float y, std::uint32_t colour, bool right) {
    GameText t;
    t.text = s;
    t.x = x / f.width;
    t.y = (y + f.baseline) / f.height;
    t.height = f.letters / f.height;
    t.colour = colour;
    t.right = right;
    t.stretch = f.stretch;
    return t;
}

float TextWidth(const Frame& f, const std::string& s) {
    if (f.width <= 0 || f.height <= 0) return 0;
    return GameTextWidth(s, f.letters / f.height, std::uint32_t(f.width), std::uint32_t(f.height), f.stretch) * f.width;
}

GameText Box(const Frame& f, float x, float y, float w, float h, std::uint32_t colour, std::uint8_t cover) {
    GameText g;
    g.mask.assign(16, cover);            // 4 x 4 of one coverage: filtered, still one flat colour
    g.mask_w = g.mask_h = 4;
    g.x = x / f.width;
    g.y = y / f.height;
    g.width = w / f.width;
    g.height = h / f.height;
    g.colour = colour;
    return g;
}

void Outline(std::vector<GameText>& out, const Frame& f, float x, float y, float w, float h, float thickness,
             std::uint32_t colour) {
    out.push_back(Box(f, x, y, w, thickness, colour));                          // top
    out.push_back(Box(f, x, y + h - thickness, w, thickness, colour));          // bottom
    out.push_back(Box(f, x, y, thickness, h, colour));                          // left
    out.push_back(Box(f, x + w - thickness, y, thickness, h, colour));          // right
}

Window ListWindow(int rows, int picked, int shown) {
    Window w;
    if (rows <= 0 || shown <= 0) return w;
    w.first = std::clamp(picked - shown / 2, 0, std::max(0, rows - shown));
    w.end = std::min(rows, w.first + shown);
    return w;
}

Sign SignOf(unsigned button) {
    switch (button) {
        case 0x4000u: return Sign::kCross;
        case 0x1000u: return Sign::kTriangle;
        case 0x8000u: return Sign::kSquare;
        default: return Sign::kCircle;
    }
}

namespace {

// Distance from p to the segment a-b.
float Segment(float px, float py, float ax, float ay, float bx, float by) {
    const float dx = bx - ax, dy = by - ay;
    const float t = std::clamp(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0.0f, 1.0f);
    return std::hypot(px - (ax + t * dx), py - (ay + t * dy));
}

}  // namespace

std::vector<std::uint8_t> SignMask(Sign sign, unsigned size, float line, float extent) {
    std::vector<std::uint8_t> m(std::size_t(size) * size, 0);
    if (size == 0) return m;
    // Unit coordinates: the mask spans -1..1, a pixel is 2 / size; `half` the symbol's half-size, `stroke` half the
    // line's width, both in those units.
    const float pixel = 2.0f / float(size), half = extent * 2.0f, stroke = line;
    for (unsigned yy = 0; yy < size; ++yy)
        for (unsigned xx = 0; xx < size; ++xx) {
            const float u = (float(xx) + 0.5f) * pixel - 1.0f, v = (float(yy) + 0.5f) * pixel - 1.0f;
            float inside;                // > 0 inside the shape, in units; one pixel of edge
            switch (sign) {
                case Sign::kDisc:
                    inside = 1.0f - std::hypot(u, v);
                    break;
                case Sign::kCircle:
                    inside = stroke - std::fabs(std::hypot(u, v) - half);
                    break;
                case Sign::kSquare:
                    inside = stroke - std::fabs(std::max(std::fabs(u), std::fabs(v)) - half);
                    break;
                case Sign::kCross:
                    inside = std::max(std::fabs(u), std::fabs(v)) > half + stroke
                                 ? -1.0f
                                 : stroke - std::min(std::fabs(u - v), std::fabs(u + v)) * 0.70710678f;
                    break;
                case Sign::kTriangle:
                default: {
                    // Apex up, its base a little above the bottom (the pad's sign sits on its middle).
                    const float top = -half, bottom = half * 0.8f;
                    const float d = std::min({Segment(u, v, 0.0f, top, -half, bottom),
                                              Segment(u, v, 0.0f, top, half, bottom),
                                              Segment(u, v, -half, bottom, half, bottom)});
                    inside = stroke - d;
                    break;
                }
            }
            const float a = std::clamp(inside / pixel + 0.5f, 0.0f, 1.0f);
            m[std::size_t(yy) * size + xx] = std::uint8_t(std::lround(a * 255.0f));
        }
    return m;
}

GameText Mask(const Frame& f, std::vector<std::uint8_t> mask, unsigned size, float x, float y, float w, float h,
              std::uint32_t colour) {
    GameText g;
    g.mask = std::move(mask);
    g.mask_w = g.mask_h = size;
    g.x = x / f.width;
    g.y = y / f.height;
    g.width = w / f.width;
    g.height = h / f.height;
    g.colour = colour;
    return g;
}

void ButtonSign(std::vector<GameText>& out, const Frame& f, unsigned button, float cx, float cy, float size,
                const SignStyle& style) {
    if (style.keyboard_icons) {
        int input = 0;
        while (input < 16 && (button >> input) != 1u) ++input;
        if (const prompts::Icon* icon = input < 16 ? prompts::IconFor(input) : nullptr) {
            const float side = size * style.icon_scale;
            GameText g;
            g.image = icon->rgba;
            g.image_w = icon->width;
            g.image_h = icon->height;
            g.x = (cx - side / 2) / f.width;
            g.y = (cy - side / 2) / f.height;
            g.width = side / f.width;
            g.height = side / f.height;
            out.push_back(std::move(g));
            return;
        }
    }
    const Sign sign = SignOf(button);
    const unsigned n = style.resolution;
    const float x = cx - size / 2, y = cy - size / 2;
    if (!style.disc) {
        out.push_back(Mask(f, SignMask(sign, n, style.line, style.extent), n, x, y, size, size, style.colour));
        return;
    }
    const std::uint32_t colour = sign == Sign::kCross      ? style.cross
                                 : sign == Sign::kTriangle ? style.triangle
                                 : sign == Sign::kSquare   ? style.square
                                                           : style.circle;
    out.push_back(Mask(f, SignMask(Sign::kDisc, n), n, x, y, size, size, style.disc_colour));
    out.push_back(Mask(f, SignMask(sign, n, style.line, style.extent), n, x, y, size, size, colour));
}

void Legend(std::vector<GameText>& out, const Frame& f, const std::vector<LegendItem>& items, float x, float y,
            const LegendLayout& layout, const SignStyle& style, WordDraw word, WordWidth width, void* port) {
    std::vector<float> widths;
    float total = 0;
    for (const LegendItem& item : items) {
        widths.push_back(layout.sign + layout.word_gap + width(item.word, port));
        total += widths.back();
    }
    if (!items.empty()) total += layout.item_gap * float(items.size() - 1);
    float at = layout.centre ? x - total / 2 : x;
    for (std::size_t i = 0; i < items.size(); ++i) {
        ButtonSign(out, f, items[i].button, at + layout.sign / 2, y + layout.sign_dy + layout.sign / 2, layout.sign,
                   style);
        word(out, items[i].word, at + layout.sign + layout.word_gap, y, port);
        at += widths[i] + layout.item_gap;
    }
}

void Squeeze(std::vector<GameText>& texts, float squeeze) {
    if (squeeze >= 0.999f) return;
    for (GameText& t : texts) {
        const bool picture = !t.mask.empty() || !t.image.empty();
        if (picture && t.x <= 0.0001f && t.width >= 0.999f) continue;    // a ground over the whole picture
        t.x = wide::Place(t.x, wide::Anchor::kCentre, squeeze, 1.0f);   // (GameText x is a fraction: frame 1)
        if (picture) t.width *= squeeze;
    }
}

}  // namespace ps2host::menu
