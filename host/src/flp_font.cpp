// An FLP font's menu lettering (flp_font.h). From God of War II's port (menu_font.cpp, 2026-11/12: its loader,
// layout and legend), the game's numbers and places now FontSource / FontStyle.
#include "ps2host/flp_font.h"

#include <ps2host/disc.h>
#include <ps2host/wide_picture.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace ps2host {
namespace flp {
namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

u32 Fnv(const u8* p, std::size_t n) {
    u32 h = 0x811C9DC5u;
    for (std::size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x01000193u;
    return h;
}
u16 U16(const u8* p) { u16 v; std::memcpy(&v, p, 2); return v; }
u32 U32(const u8* p) { u32 v; std::memcpy(&v, p, 4); return v; }

}  // namespace

std::vector<u32> Utf8Codes(const std::string& s) {
    std::vector<u32> out;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const u8 b = u8(s[i]);
        int more = 0;
        u32 cp = b;
        if (b < 0x80) {
            more = 0;
        } else if ((b & 0xE0) == 0xC0) {
            more = 1, cp = b & 0x1Fu;
        } else if ((b & 0xF0) == 0xE0) {
            more = 2, cp = b & 0x0Fu;
        } else if ((b & 0xF8) == 0xF0) {
            more = 3, cp = b & 0x07u;
        } else {
            continue;
        }
        bool ok = i + more < s.size();
        for (int k = 1; ok && k <= more; ++k) {
            const u8 n = u8(s[i + k]);
            if ((n & 0xC0) != 0x80) ok = false;
            cp = (cp << 6) | (n & 0x3Fu);
        }
        if (ok) out.push_back(cp);
        i += std::size_t(more);
    }
    return out;
}

bool ReadContainerFile(const char* name, u32 from, u32 to, std::vector<u8>* part, const u8** at,
                       const ContainerLayout& l) {
    Disc& disc = GuestDisc();
    std::vector<u8> toc;
    Disc::File pak;
    std::vector<smc::Entry> entries;
    if (!disc.ReadFile(l.toc, &toc) || !disc.Find(l.pak, &pak) ||
        !smc::Parse(toc.data(), toc.size(), l.layout, &entries)) {
        std::fprintf(stderr, "[menu] font: no %s / %s - the engine's lettering\n", l.toc, l.pak);
        return false;
    }
    Disc::File pak2;
    const u32 part_lsns[2] = {pak.lsn, l.pak2 && disc.Find(l.pak2, &pak2) ? pak2.lsn : l.part2_lsn};
    const smc::Entry* e = smc::Find(entries, name);
    const smc::Copy* copy = nullptr;
    if (e)
        for (const smc::Copy& c : e->copies)
            if ((c.part == 0 || part_lsns[1]) && (!copy || (copy->part != 0 && c.part == 0))) copy = &c;
    if (!copy || e->size < to) {
        std::fprintf(stderr, "[menu] font: %s not in %s - the engine's lettering\n", name, l.toc);
        return false;
    }
    const u32 first = from / 2048, last = (to + 2047) / 2048;
    part->assign(std::size_t(last - first) * 2048, 0);
    if (!disc.Read(smc::Lsn(*copy, part_lsns) + first, last - first, part->data())) return false;
    *at = part->data() - std::size_t(first) * 2048;
    return true;
}

bool MenuFont::Load(const FontSource& s, const FontStyle& style) {
    loaded_ = false;
    style_ = style;
    alpha_.clear();
    glyphs_.clear();
    std::vector<u8> part;
    const u8* at = nullptr;
    const u32 to = std::max(s.mesh_at + s.mesh_size, s.flp_at + s.flp_size);
    if (!s.wad || !ReadContainerFile(s.wad, std::min(s.atlas_at, s.flp_at), to, &part, &at, s.container)) return false;
    if (Fnv(at + s.atlas_at, s.mesh_at + s.mesh_size - s.atlas_at) != s.atlas_mesh_hash ||
        Fnv(at + s.flp_at, s.flp_size) != s.flp_hash) {
        std::fprintf(stderr, "[menu] font: %s differs from the measured one - the engine's lettering\n", s.wad);
        return false;
    }
    // The atlas as uploaded (linear), the CLUT's alphas doubled (the GS's 0x80 = 1.0); an 8-bit CLUT in CSM1 order
    // (entries 8-15 and 16-23 of every 32 swapped).
    atlas_w_ = s.atlas_width, atlas_h_ = s.atlas_height;
    const int entries = s.bits == 8 ? 256 : 16;
    std::vector<u8> clut(std::size_t(entries), 0);
    for (int i = 0; i < entries; ++i) {
        int stored = i;
        if (entries == 256 && (i & 0x18) != 0 && (i & 0x18) != 0x18) stored = i ^ 0x18;
        clut[std::size_t(i)] = u8(std::min(255, at[s.clut_at + stored * 4 + 3] * 2));
    }
    alpha_.assign(std::size_t(atlas_w_) * atlas_h_, 0);
    for (int y = 0; y < atlas_h_; ++y)
        for (int x = 0; x < atlas_w_; ++x) {
            u8 index;
            if (s.bits == 8) {
                index = at[s.atlas_at + std::size_t(y) * atlas_w_ + x];
            } else {
                const u8 b = at[s.atlas_at + std::size_t(y) * (atlas_w_ / 2) + x / 2];
                index = (x & 1) ? (b >> 4) : (b & 15);
            }
            alpha_[std::size_t(y) * atlas_w_ + x] = clut[index];
        }
    // The FLP: counts at +0x38 (global handlers, meshes, fonts); after the header the handlers (4 bytes each), the
    // meshes ({.., u16 parts} + 8 a part), then the font: 0x24 bytes (+0x10 glyphs, +0x20 flags), per glyph {..,
    // u16 mesh part, u16 n} + 8 a part, the advances (u16 each, to 4), then the codes.
    const u8* f = at + s.flp_at;
    const u32 handlers = U32(f + 0x38), meshes = U32(f + 0x3C);
    u32 o = 0x5C + 4 * handlers;
    u32 parts = 0;
    for (u32 i = 0; i < meshes; ++i, o += 8) parts += U16(f + o + 6);
    o += 8 * parts;
    if (o + 0x24 > s.flp_size) return false;
    const u32 count = U32(f + o + 0x10), flags = U16(f + o + 0x20);
    o += 0x24;
    if (count == 0 || count > 256) {
        std::fprintf(stderr, "[menu] font: %s's font not as measured\n", s.wad);
        return false;
    }
    std::vector<u16> part_of(count);
    parts = 0;
    for (u32 g = 0; g < count; ++g, o += 8) {
        part_of[g] = U16(f + o + 4);
        parts += U16(f + o + 6);
    }
    o += 8 * parts;
    const u32 advances = o;
    o = (o + 2 * count + 3) & ~3u;
    const u32 codes = o;
    // The mesh: u32 parts at +8, their offsets from +0x18; in a part the UV unpack (VIF V2-16, 4 corners, 0x6504..)
    // and the positions' (V4-16, 0x6D04..) within its first 0xE0 bytes.
    const u8* m = at + s.mesh_at;
    const u32 nparts = U32(m + 8);
    struct Quad {
        float u0, v0, u1, v1;
        int py0, py1, px0;
    };
    auto quad = [&](u32 p, Quad* q) {
        if (p >= nparts || 0x18 + 4 * p + 4 > s.mesh_size) return false;
        const u32 from = U32(m + 0x18 + 4 * p);
        const u8* uv = nullptr;
        const u8* pos = nullptr;
        for (u32 i = from + 0x70; i + 2 + 32 <= from + 0xE0 && i + 2 + 32 <= s.mesh_size; ++i) {
            if (!uv && m[i] == 0x04 && m[i + 1] == 0x65) {
                uv = m + i + 2;
            } else if (uv && m[i] == 0x04 && m[i + 1] == 0x6D) {
                pos = m + i + 2;
                break;
            }
        }
        if (!uv || !pos) return false;
        q->u0 = q->v0 = 1e9f, q->u1 = q->v1 = -1e9f;
        q->py0 = q->px0 = 1 << 30, q->py1 = -(1 << 30);
        for (int k = 0; k < 4; ++k) {
            const float u = U16(uv + 4 * k) / 16.0f, v = U16(uv + 4 * k + 2) / 16.0f;
            q->u0 = std::min(q->u0, u), q->u1 = std::max(q->u1, u);
            q->v0 = std::min(q->v0, v), q->v1 = std::max(q->v1, v);
            const int px = std::int16_t(U16(pos + 8 * k)), py = std::int16_t(U16(pos + 8 * k + 2));
            q->px0 = std::min(q->px0, px);
            q->py0 = std::min(q->py0, py), q->py1 = std::max(q->py1, py);
        }
        return true;
    };
    // Position units per atlas pixel: the boxes' heights against their UVs' (one pixel more: the half-pixel inset).
    std::vector<float> ratios;
    for (u32 g = 0; g < count; ++g) {
        Quad q;
        if (quad(part_of[g], &q) && q.v1 - q.v0 > 5.0f) ratios.push_back(float(q.py1 - q.py0) / (q.v1 - q.v0 + 1.0f));
    }
    if (ratios.empty()) return false;
    std::nth_element(ratios.begin(), ratios.begin() + ratios.size() / 2, ratios.end());
    const float upp = ratios[ratios.size() / 2];
    auto place = [&](u32 cp, u32 g) {
        Glyph out;
        out.advance = U16(f + advances + 2 * g) * style_.advance_scale * style_.units_per_pixel / upp;
        Quad q;
        if (cp != ' ' && quad(part_of[g], &q) && q.u1 > q.u0) {
            out.x0 = int(std::floor(q.u0)), out.x1 = int(std::ceil(q.u1));
            out.y0 = int(std::floor(q.v0)), out.y1 = int(std::ceil(q.v1));
            out.top = int(std::lround(q.py0 / upp)) + style_.small_top;
            out.dx = int(std::lround(q.px0 / upp));
            out.ink = true;
        }
        glyphs_.push_back({cp, out});
    };
    if (flags & 1) {
        for (u32 c = 0; c < 256; ++c)
            if (const u32 g = U16(f + codes + 2 * c); g < count) place(c, g);
    } else {
        for (u32 g = 0; g < count; ++g) place(U16(f + codes + 2 * g), g);
    }
    std::stable_sort(glyphs_.begin(), glyphs_.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::fprintf(stderr, "[menu] font: the game's menu lettering from %s (%u glyphs, %.1f units a pixel)\n", s.wad,
                 count, double(upp));
    loaded_ = true;
    return true;
}

const MenuFont::Glyph* MenuFont::Find(u32 cp) const {
    auto look = [&](u32 c) -> const Glyph* {
        auto it = std::lower_bound(glyphs_.begin(), glyphs_.end(), c,
                                   [](const auto& e, u32 v) { return e.first < v; });
        return it != glyphs_.end() && it->first == c ? &it->second : nullptr;
    };
    if (const Glyph* g = look(cp)) return g;
    for (const Fold& f : style_.folds)
        if (f.from == cp) return look(f.to);
    return nullptr;
}

void MenuFont::SetSqueeze(float squeeze, bool centred) {
    centre_ = centred ? squeeze : 1.0f;
    squeeze_ = centred ? 1.0f : squeeze;
}

float MenuFont::Width(const std::string& text, float scale) const {
    float pen = 0.0f;
    for (u32 cp : Utf8Codes(text))
        if (const Glyph* g = Find(cp)) pen += g->advance;
    return pen * style_.atlas_to_frame_x * squeeze_ * scale;
}

bool MenuFont::Covers(const std::string& text) const {
    if (!loaded_) return true;
    for (u32 cp : Utf8Codes(text)) {
        if (cp == ' ') continue;
        const Glyph* g = Find(cp);
        if (!g || !g->ink) return false;
    }
    return true;
}

void MenuFont::Text(std::vector<GameText>& out, const std::string& text, float x, float y, u32 colour, bool right,
                    float scale) const {
    const FontStyle& st = style_;
    if (!loaded_) {
        GameText t;
        t.text = text;
        t.x = x / st.frame_width;
        t.y = (y - 4.0f * scale) / st.frame_lines;
        t.height = st.fallback_height * scale / st.frame_lines;
        t.colour = colour;
        t.right = right;
        out.push_back(t);
        return;
    }
    float pen = 0.0f;
    std::vector<std::pair<int, const Glyph*>> placed;
    for (u32 cp : Utf8Codes(text)) {
        const Glyph* g = Find(cp);
        if (!g) continue;
        if (g->ink) placed.push_back({int(std::lround(pen)) + g->dx, g});
        pen += g->advance;
    }
    int width = int(std::ceil(pen)) + 8;
    for (const auto& [px, g] : placed) width = std::max(width, px + (g->x1 - g->x0) + 1);
    const int rows = st.rows;
    std::vector<u8> mask(std::size_t(width) * rows, 0);
    for (const auto& [px, g] : placed) {
        const int top = st.above + g->top;
        for (int yy = g->y0; yy < g->y1; ++yy) {
            const int my = top + yy - g->y0;
            if (my < 0 || my >= rows || yy < 0 || yy >= atlas_h_) continue;
            for (int xx = g->x0; xx < g->x1; ++xx) {
                const int mx = px + xx - g->x0;
                if (mx < 0 || mx >= width || xx < 0 || xx >= atlas_w_) continue;
                u8& m = mask[std::size_t(my) * width + mx];
                m = std::max(m, alpha_[std::size_t(yy) * atlas_w_ + xx]);
            }
        }
    }
    const float w = width * st.atlas_to_frame_x * squeeze_ * scale, h = rows * scale;
    const float left = right ? x - pen * st.atlas_to_frame_x * squeeze_ * scale : x;
    const float top = y - st.above * scale;
    GameText g;
    g.mask = std::move(mask);
    g.mask_w = u32(width);
    g.mask_h = u32(rows);
    g.width = w / st.frame_width;
    g.height = h / st.frame_lines;
    if (st.shadow_x != 0.0f || st.shadow_y != 0.0f) {
        GameText shadow = g;
        shadow.x = (left + st.shadow_x * squeeze_ * scale) / st.frame_width;
        shadow.y = (top + st.shadow_y * scale) / st.frame_lines;
        shadow.colour = st.shadow_colour;
        out.push_back(std::move(shadow));
    }
    g.x = left / st.frame_width;
    g.y = top / st.frame_lines;
    g.colour = colour;
    out.push_back(std::move(g));
}

void MenuFont::Icon(std::vector<GameText>& out, const prompts::Icon& icon, float x, float y, float size) const {
    const float side = size * 1.6f, w = side * squeeze_;
    GameText g;
    g.image = icon.rgba;
    g.image_w = icon.width;
    g.image_h = icon.height;
    g.x = (x - w / 2) / style_.frame_width;
    g.y = (y - side / 2) / style_.frame_lines;
    g.width = w / style_.frame_width;
    g.height = side / style_.frame_lines;
    out.push_back(std::move(g));
}

void MenuFont::Button(std::vector<GameText>& out, unsigned button, float x, float y, float size) const {
    int input = 0;
    while (input < 16 && (button >> input) != 1u) ++input;
    if (const prompts::Icon* icon = input < 16 ? prompts::IconFor(input) : nullptr) {
        Icon(out, *icon, x, y, size);
        return;
    }
    constexpr u32 n = 32;
    std::vector<u8> disc(n * n, 0), symbol(n * n, 0);
    const float c = (n - 1) / 2.0f;
    auto set = [&](std::vector<u8>& m, float fx, float fy, float a) {
        const int ix = int(std::lround(fx)), iy = int(std::lround(fy));
        if (ix >= 0 && iy >= 0 && ix < int(n) && iy < int(n))
            m[std::size_t(iy) * n + ix] = std::max<u8>(m[std::size_t(iy) * n + ix], u8(a));
    };
    for (u32 yy = 0; yy < n; ++yy)
        for (u32 xx = 0; xx < n; ++xx) {
            const float d = std::hypot(float(xx) - c, float(yy) - c);
            disc[yy * n + xx] = u8(std::clamp((c + 0.5f - d) * 255.0f, 0.0f, 255.0f));
        }
    auto line = [&](float x0, float y0, float x1, float y1) {
        const int steps = 64;
        for (int i = 0; i <= steps; ++i) {
            const float t = float(i) / steps, px = x0 + (x1 - x0) * t, py = y0 + (y1 - y0) * t;
            for (float ox = -1.1f; ox <= 1.1f; ox += 0.5f)
                for (float oy = -1.1f; oy <= 1.1f; oy += 0.5f) set(symbol, px + ox, py + oy, 255.0f);
        }
    };
    const float r = n * 0.25f;
    u32 colour = 0xFFFFFF;
    if (button == 0x4000u) {
        line(c - r, c - r, c + r, c + r);
        line(c - r, c + r, c + r, c - r);
        colour = 0x7C9CE0;
    } else if (button == 0x1000u) {
        const float h = r * 1.1f;
        line(c, c - h, c - h, c + h * 0.7f);
        line(c, c - h, c + h, c + h * 0.7f);
        line(c - h, c + h * 0.7f, c + h, c + h * 0.7f);
        colour = 0x40C8A0;
    } else if (button == 0x8000u) {
        line(c - r, c - r, c + r, c - r);
        line(c + r, c - r, c + r, c + r);
        line(c + r, c + r, c - r, c + r);
        line(c - r, c + r, c - r, c - r);
        colour = 0xE07CB0;
    } else {
        for (int i = 0; i < 64; ++i) {
            const float a0 = 6.2831853f * i / 64, a1 = 6.2831853f * (i + 1) / 64;
            line(c + r * std::cos(a0), c + r * std::sin(a0), c + r * std::cos(a1), c + r * std::sin(a1));
        }
        colour = 0xE07C5C;
    }
    const float w = size * squeeze_;
    for (int part = 0; part < 2; ++part) {
        GameText g;
        g.mask = part == 0 ? disc : symbol;
        g.mask_w = n;
        g.mask_h = n;
        g.x = (x - w / 2) / style_.frame_width;
        g.y = (y - size / 2) / style_.frame_lines;
        g.width = w / style_.frame_width;
        g.height = size / style_.frame_lines;
        g.colour = part == 0 ? 0x3A3E46 : colour;
        out.push_back(std::move(g));
    }
}

void MenuFont::Legend(std::vector<GameText>& out, const std::vector<std::pair<unsigned, std::string>>& items, float y,
                      u32 colour) const {
    constexpr float kScale = 0.75f, kIcon = 14.0f, kGap = 28.0f;
    std::vector<float> widths;
    float total = 0;
    for (const auto& [button, word] : items) {
        widths.push_back(kIcon * squeeze_ + 3.0f + Width("= " + word, kScale));
        total += widths.back();
    }
    total += kGap * float(items.empty() ? 0 : items.size() - 1);
    float x = style_.frame_width / 2 - total / 2;
    for (std::size_t i = 0; i < items.size(); ++i) {
        Button(out, items[i].first, x + kIcon * squeeze_ / 2, y + 3.0f, kIcon);
        Text(out, "= " + items[i].second, x + kIcon * squeeze_ + 3.0f, y, colour, false, kScale);
        x += widths[i] + kGap;
    }
}

void MenuFont::Show(std::vector<GameText> texts) const {
    if (centre_ < 1.0f)
        for (GameText& t : texts) {
            t.x = wide::Place(t.x, wide::Anchor::kCentre, centre_, 1.0f);    // (x a fraction: frame 1)
            t.width *= centre_;
        }
    SetGameTexts(texts);
}

}  // namespace flp
}  // namespace ps2host
