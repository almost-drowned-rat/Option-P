/*
 * The GPU GS renderer's tests: draw into a target, read it back, check pixels
 * as the software GS (engine/host/src/gs_draw.cpp) would have them.
 */

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#include "ps2gpu/gs_renderer.h"
#include "ps2gpu/present_reuse.h"

namespace {

int g_failures = 0;

void Check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

std::uint32_t Rgba(std::uint8_t r, std::uint8_t g, std::uint8_t b, std::uint8_t a) {
    return std::uint32_t(r) | std::uint32_t(g) << 8 | std::uint32_t(b) << 16 | std::uint32_t(a) << 24;
}

/* Each channel within `slack` of the expected value: blending on the GPU
   rounds where the GS truncates. */
bool Near(std::uint32_t got, std::uint32_t want, int slack = 1) {
    for (int shift = 0; shift < 32; shift += 8) {
        const int g = int((got >> shift) & 0xFF), w = int((want >> shift) & 0xFF);
        if (g - w > slack || w - g > slack) return false;
    }
    return true;
}

ps2gpu::GsDrawState Target(std::uint32_t fbp) {
    ps2gpu::GsDrawState state;
    state.fbp = fbp;
    state.fbw = 1;
    state.width = 64;
    state.height = 64;
    state.scissor_x1 = 63;
    state.scissor_y1 = 63;
    return state;
}

/* A rectangle as two triangles, texture coordinates 0..1 across it. */
void Rect(ps2gpu::GsRenderer& r, const ps2gpu::GsDrawState& state, float x0, float y0, float x1, float y1,
          std::uint32_t rgba) {
    const std::uint8_t cr = rgba & 0xFF, cg = (rgba >> 8) & 0xFF, cb = (rgba >> 16) & 0xFF, ca = rgba >> 24;
    const ps2gpu::GsVertex v[6] = {
        {x0, y0, 0, cr, cg, cb, ca, 0, 0, 1}, {x1, y0, 0, cr, cg, cb, ca, 1, 0, 1},
        {x0, y1, 0, cr, cg, cb, ca, 0, 1, 1}, {x1, y0, 0, cr, cg, cb, ca, 1, 0, 1},
        {x1, y1, 0, cr, cg, cb, ca, 1, 1, 1}, {x0, y1, 0, cr, cg, cb, ca, 0, 1, 1}};
    r.DrawTriangles(state, v, 6);
}

std::uint32_t Pixel(ps2gpu::GsRenderer& r, std::uint32_t fbp, int x, int y) {
    std::vector<std::uint32_t> pixels;
    std::uint32_t w = 0, h = 0;
    if (!r.ReadTarget(fbp, 1, 0, &pixels, &w, &h) || pixels.size() != std::size_t(w) * h) return 0xDEADBEEF;
    return pixels[std::size_t(y) * w + x];
}

void Untextured(ps2gpu::GsRenderer& renderer) {
    ps2gpu::GsDrawState state = Target(0x10);
    state.gouraud = false;
    // A flat right triangle covering the top-left half of 0..32.
    const ps2gpu::GsVertex flat[3] = {{0, 0, 0, 0, 0, 0, 0x80, 0, 0, 1},
                                      {32, 0, 0, 0, 0, 0, 0x80, 0, 0, 1},
                                      {0, 32, 0, 0x40, 0x80, 0xFF, 0x80, 0, 0, 1}};
    renderer.DrawTriangles(state, flat, 3);
    // Scissored away entirely.
    ps2gpu::GsDrawState clipped = state;
    clipped.scissor_x0 = 60;
    clipped.scissor_y0 = 60;
    const ps2gpu::GsVertex hidden[3] = {{0, 40, 0, 0xFF, 0, 0, 0x80, 0, 0, 1},
                                        {20, 40, 0, 0xFF, 0, 0, 0x80, 0, 0, 1},
                                        {0, 60, 0, 0xFF, 0, 0, 0x80, 0, 0, 1}};
    renderer.DrawTriangles(clipped, hidden, 3);

    std::vector<std::uint32_t> pixels;
    std::uint32_t w = 0, h = 0;
    Check(renderer.ReadTarget(0x10, 1, 0, &pixels, &w, &h) && w == 64 && h == 64, "the target reads back");
    if (pixels.size() == 64 * 64) {
        Check(pixels[5 * 64 + 5] == Rgba(0x40, 0x80, 0xFF, 0x80), "flat shading takes the last vertex's colour");
        Check(pixels[40 * 64 + 40] == 0, "outside the triangle stays as local memory was (zero)");
        Check(pixels[45 * 64 + 5] == 0, "a scissored triangle draws nothing");
        Check(pixels[0] == Rgba(0x40, 0x80, 0xFF, 0x80), "the GS samples pixel (0,0) at its corner");
    }
}

void Textured(ps2gpu::GsRenderer& renderer) {
    // 2x2: red, green / blue, white at half alpha.
    const std::uint32_t texels[4] = {Rgba(0xFF, 0, 0, 0x80), Rgba(0, 0xFF, 0, 0x80), Rgba(0, 0, 0xFF, 0x80),
                                     Rgba(0xFF, 0xFF, 0xFF, 0x40)};
    renderer.UploadTexture(7, texels, 2, 2);
    ps2gpu::GsDrawState state = Target(0x20);
    state.textured = true;
    state.texture = 7;
    state.wms = state.wmt = 1;                     // CLAMP

    Rect(renderer, state, 0, 0, 32, 32, Rgba(0x80, 0x80, 0x80, 0x80));
    Check(Pixel(renderer, 0x20, 4, 4) == Rgba(0xFF, 0, 0, 0x80), "MODULATE by 0x80 is the texel");
    Check(Pixel(renderer, 0x20, 20, 4) == Rgba(0, 0xFF, 0, 0x80), "the texel to the right");
    Check(Pixel(renderer, 0x20, 20, 20) == Rgba(0xFF, 0xFF, 0xFF, 0x40), "the texel below and right");

    Rect(renderer, state, 32, 0, 64, 32, Rgba(0x40, 0x40, 0x40, 0x40));
    Check(Pixel(renderer, 0x20, 36, 4) == Rgba(0x7F, 0, 0, 0x40), "MODULATE by 0x40 halves, truncating");

    ps2gpu::GsDrawState decal = state;
    decal.tfx = ps2gpu::TextureFunction::Decal;
    Rect(renderer, decal, 0, 32, 32, 64, Rgba(0x10, 0x10, 0x10, 0x10));
    Check(Pixel(renderer, 0x20, 4, 36) == Rgba(0xFF, 0, 0, 0x80), "DECAL ignores the vertex colour");

    ps2gpu::GsDrawState no_tcc = decal;
    no_tcc.tcc = false;
    Rect(renderer, no_tcc, 32, 32, 64, 64, Rgba(0x10, 0x10, 0x10, 0x22));
    Check(Pixel(renderer, 0x20, 36, 36) == Rgba(0xFF, 0, 0, 0x22), "without TCC the alpha is the vertex's");
}

void Blended(ps2gpu::GsRenderer& renderer) {
    ps2gpu::GsDrawState state = Target(0x30);
    Rect(renderer, state, 0, 0, 64, 64, Rgba(0xFF, 0xFF, 0xFF, 0x80));

    // (Cs - Cd) * As + Cd: the usual transparency, As 0x40 is a quarter... of
    // 0x80 = 1.0, so half.
    ps2gpu::GsDrawState over = state;
    over.blend = true;
    over.a = ps2gpu::BlendColour::Source;
    over.b = ps2gpu::BlendColour::Dest;
    over.c = ps2gpu::BlendAlpha::Source;
    over.d = ps2gpu::BlendColour::Dest;
    Rect(renderer, over, 0, 0, 32, 32, Rgba(0, 0, 0xFF, 0x40));
    Check(Near(Pixel(renderer, 0x30, 4, 4), Rgba(0x80, 0x80, 0xFF, 0x40)),
          "(Cs - Cd) * As + Cd blends half way at As 0x40, and writes As");

    // (Cs - 0) * FIX + Cd: additive.
    Rect(renderer, state, 32, 0, 64, 32, Rgba(10, 20, 30, 0x80));
    ps2gpu::GsDrawState add = state;
    add.blend = true;
    add.a = ps2gpu::BlendColour::Source;
    add.b = ps2gpu::BlendColour::Zero;
    add.c = ps2gpu::BlendAlpha::Fix;
    add.d = ps2gpu::BlendColour::Dest;
    add.fix = 0x80;
    Rect(renderer, add, 32, 0, 64, 32, Rgba(5, 6, 7, 0x80));
    Check(Near(Pixel(renderer, 0x30, 36, 4), Rgba(15, 26, 37, 0x80)), "(Cs - 0) * FIX + Cd adds");

    // (Cd - Cs) * FIX + 0 with FIX 0x80: subtracts, clamped at zero.
    Rect(renderer, state, 0, 32, 32, 64, Rgba(100, 100, 100, 0x80));
    ps2gpu::GsDrawState sub = add;
    sub.a = ps2gpu::BlendColour::Dest;
    sub.b = ps2gpu::BlendColour::Source;
    sub.d = ps2gpu::BlendColour::Zero;
    Rect(renderer, sub, 0, 32, 32, 64, Rgba(30, 120, 0, 0x80));
    Check(Near(Pixel(renderer, 0x30, 4, 36), Rgba(70, 0, 100, 0x80)), "(Cd - Cs) * FIX subtracts, clamped");
}

void AlphaTested(ps2gpu::GsRenderer& renderer) {
    ps2gpu::GsDrawState state = Target(0x40);
    state.alpha_test = true;
    state.atst = 5;                                 // GEQUAL
    state.aref = 0x80;
    Rect(renderer, state, 0, 0, 32, 32, Rgba(0xFF, 0, 0, 0x40));
    Rect(renderer, state, 32, 0, 64, 32, Rgba(0, 0xFF, 0, 0x80));
    Check(Pixel(renderer, 0x40, 4, 4) == 0, "alpha 0x40 fails GEQUAL 0x80: nothing is written");
    Check(Pixel(renderer, 0x40, 36, 4) == Rgba(0, 0xFF, 0, 0x80), "alpha 0x80 passes GEQUAL 0x80");

    // NEVER with AFAIL FB_ONLY: the frame buffer is written all the same
    // (Burnout 3 copies its frame this way, leaving depth alone).
    ps2gpu::GsDrawState never = state;
    never.atst = 0;
    never.afail = 1;
    Rect(renderer, never, 0, 32, 32, 64, Rgba(0, 0, 0xFF, 0x80));
    Check(Pixel(renderer, 0x40, 4, 36) == Rgba(0, 0, 0xFF, 0x80), "a failed test with AFAIL FB_ONLY writes colour");
}

/* A rectangle at one depth. */
void DepthRect(ps2gpu::GsRenderer& r, const ps2gpu::GsDrawState& state, float x0, float y0, float x1, float y1,
               std::uint32_t z, std::uint32_t rgba) {
    const std::uint8_t cr = rgba & 0xFF, cg = (rgba >> 8) & 0xFF, cb = (rgba >> 16) & 0xFF, ca = rgba >> 24;
    const ps2gpu::GsVertex v[6] = {
        {x0, y0, z, cr, cg, cb, ca, 0, 0, 1}, {x1, y0, z, cr, cg, cb, ca, 1, 0, 1},
        {x0, y1, z, cr, cg, cb, ca, 0, 1, 1}, {x1, y0, z, cr, cg, cb, ca, 1, 0, 1},
        {x1, y1, z, cr, cg, cb, ca, 1, 1, 1}, {x0, y1, z, cr, cg, cb, ca, 0, 1, 1}};
    r.DrawTriangles(state, v, 6);
}

void DepthTested(ps2gpu::GsRenderer& renderer) {
    ps2gpu::GsDrawState state = Target(0x50);
    state.depth = true;
    state.zbp = 0x60;
    state.ztst = 2;                                 // GEQUAL: the larger Z wins
    // Near then far: the far one is hidden.
    DepthRect(renderer, state, 0, 0, 32, 32, 0x200000, Rgba(0xFF, 0, 0, 0x80));
    DepthRect(renderer, state, 0, 0, 32, 32, 0x100000, Rgba(0, 0xFF, 0, 0x80));
    Check(Pixel(renderer, 0x50, 4, 4) == Rgba(0xFF, 0, 0, 0x80), "GEQUAL keeps the nearer (larger) Z");
    // Far then near: the near one covers it.
    DepthRect(renderer, state, 32, 0, 64, 32, 0x100000, Rgba(0, 0xFF, 0, 0x80));
    DepthRect(renderer, state, 32, 0, 64, 32, 0x200000, Rgba(0xFF, 0, 0, 0x80));
    Check(Pixel(renderer, 0x50, 36, 4) == Rgba(0xFF, 0, 0, 0x80), "a nearer Z draws over a farther one");
    // Equal Z: GEQUAL passes, GREATER does not.
    DepthRect(renderer, state, 0, 32, 32, 64, 0x300000, Rgba(0, 0, 0xFF, 0x80));
    DepthRect(renderer, state, 0, 32, 32, 64, 0x300000, Rgba(0xFF, 0xFF, 0, 0x80));
    Check(Pixel(renderer, 0x50, 4, 36) == Rgba(0xFF, 0xFF, 0, 0x80), "GEQUAL passes an equal Z");
    ps2gpu::GsDrawState greater = state;
    greater.ztst = 3;
    DepthRect(renderer, greater, 0, 32, 32, 64, 0x300000, Rgba(0, 0xFF, 0xFF, 0x80));
    Check(Pixel(renderer, 0x50, 4, 36) == Rgba(0xFF, 0xFF, 0, 0x80), "GREATER fails an equal Z");
    // ZMSK: tested, not written.
    ps2gpu::GsDrawState masked = state;
    masked.depth_write = false;
    DepthRect(renderer, masked, 32, 32, 64, 64, 0x500000, Rgba(0xFF, 0, 0xFF, 0x80));
    DepthRect(renderer, state, 32, 32, 64, 64, 0x400000, Rgba(0, 0, 0xFF, 0x80));
    Check(Pixel(renderer, 0x50, 36, 36) == Rgba(0, 0, 0xFF, 0x80), "with ZMSK the Z is not written");
    // What local memory held: uploaded depth hides a farther draw.
    std::vector<std::uint32_t> z(64 * 64, 0x800000);
    renderer.UploadDepth(0x61, 64, 64, z.data());
    ps2gpu::GsDrawState uploaded = state;
    uploaded.fbp = 0x51;
    uploaded.zbp = 0x61;
    DepthRect(renderer, uploaded, 0, 0, 64, 64, 0x700000, Rgba(0xFF, 0, 0, 0x80));
    Check(Pixel(renderer, 0x51, 10, 10) == 0, "an uploaded depth buffer hides what is behind it");
    // Read back: what was uploaded, and what a draw wrote, as the GS's Z.
    DepthRect(renderer, uploaded, 0, 0, 16, 16, 0x900000, Rgba(0xFF, 0, 0, 0x80));
    std::vector<std::uint32_t> back;
    Check(renderer.ReadDepth(0x61, 64, 64, &back) && back.size() == 64 * 64, "a depth buffer reads back");
    Check(back[40 * 64 + 40] == 0x800000, "...uploaded Z as it was");
    Check(back[4 * 64 + 4] == 0x900000, "...drawn Z as the GS's Z");
    Check(!renderer.ReadDepth(0x62, 64, 64, &back), "...and a buffer never made does not");
}

void AlphaFailWrites(ps2gpu::GsRenderer& renderer) {
    ps2gpu::GsDrawState state = Target(0x7A);
    state.depth = true;
    state.zbp = 0x7B;
    state.ztst = 2;                                 // GEQUAL
    ps2gpu::GsDrawState failing = state;
    failing.alpha_test = true;
    failing.atst = 5;                               // GEQUAL 0x80: alpha 0x40 fails
    failing.aref = 0x80;
    // FB_ONLY: the colour is written, the depth is not - a farther draw still lands.
    failing.afail = 1;
    DepthRect(renderer, failing, 0, 0, 16, 16, 0x500000, Rgba(0xFF, 0, 0, 0x40));
    Check(Pixel(renderer, 0x7A, 4, 4) == Rgba(0xFF, 0, 0, 0x40), "FB_ONLY: a failing pixel's colour is written");
    DepthRect(renderer, state, 0, 0, 16, 16, 0x100000, Rgba(0, 0xFF, 0, 0x80));
    Check(Pixel(renderer, 0x7A, 4, 4) == Rgba(0, 0xFF, 0, 0x80), "FB_ONLY: ...and its depth is not");
    // ZB_ONLY: the depth is written, the colour is not.
    failing.afail = 2;
    DepthRect(renderer, failing, 16, 0, 32, 16, 0x500000, Rgba(0xFF, 0, 0, 0x40));
    Check(Pixel(renderer, 0x7A, 20, 4) == 0, "ZB_ONLY: a failing pixel's colour is not written");
    DepthRect(renderer, state, 16, 0, 32, 16, 0x100000, Rgba(0, 0xFF, 0, 0x80));
    Check(Pixel(renderer, 0x7A, 20, 4) == 0, "ZB_ONLY: ...but its depth is, and hides a farther draw");
    // RGB_ONLY: colour without alpha (and no depth).
    DepthRect(renderer, state, 32, 0, 48, 16, 0x100000, Rgba(0, 0, 0xFF, 0x22));
    failing.afail = 3;
    DepthRect(renderer, failing, 32, 0, 48, 16, 0x500000, Rgba(0xFF, 0xFF, 0, 0x40));
    Check(Pixel(renderer, 0x7A, 36, 4) == Rgba(0xFF, 0xFF, 0, 0x22), "RGB_ONLY: colour written, alpha kept");
    DepthRect(renderer, state, 32, 0, 48, 16, 0x200000, Rgba(0, 0xFF, 0xFF, 0x80));
    Check(Pixel(renderer, 0x7A, 36, 4) == Rgba(0, 0xFF, 0xFF, 0x80), "RGB_ONLY: ...and no depth");
}

void DestinationAlphaTested(ps2gpu::GsRenderer& renderer) {
    ps2gpu::GsDrawState state = Target(0x7C);
    Rect(renderer, state, 0, 0, 32, 64, Rgba(0x10, 0x10, 0x10, 0x80));    // alpha bit 1
    Rect(renderer, state, 32, 0, 64, 64, Rgba(0x20, 0x20, 0x20, 0x7F));   // alpha bit 0
    ps2gpu::GsDrawState date = state;
    date.date = true;
    date.datm = 1;
    Rect(renderer, date, 0, 0, 64, 32, Rgba(0xFF, 0, 0, 0x80));
    Check(Pixel(renderer, 0x7C, 4, 4) == Rgba(0xFF, 0, 0, 0x80), "DATM 1 draws where the alpha bit is 1");
    Check(Pixel(renderer, 0x7C, 36, 4) == Rgba(0x20, 0x20, 0x20, 0x7F), "...and not where it is 0");
    date.datm = 0;
    Rect(renderer, date, 0, 32, 64, 64, Rgba(0, 0xFF, 0, 0x80));
    Check(Pixel(renderer, 0x7C, 4, 36) == Rgba(0x10, 0x10, 0x10, 0x80), "DATM 0 does not draw where the bit is 1");
    Check(Pixel(renderer, 0x7C, 36, 36) == Rgba(0, 0xFF, 0, 0x80), "...and draws where it is 0");
}

void Addressed(ps2gpu::GsRenderer& renderer) {
    // 4x1: texels 0..3 with red 10, 20, 30, 40.
    const std::uint32_t texels[4] = {Rgba(10, 0, 0, 0x80), Rgba(20, 0, 0, 0x80), Rgba(30, 0, 0, 0x80),
                                     Rgba(40, 0, 0, 0x80)};
    renderer.UploadTexture(9, texels, 4, 1);
    ps2gpu::GsDrawState state = Target(0x7F);
    state.textured = true;
    state.texture = 9;
    state.tfx = ps2gpu::TextureFunction::Decal;
    // REGION_CLAMP to texels 1..2: the left quarter of the rectangle clamps up to 1.
    state.wms = 2;
    state.minu = 1;
    state.maxu = 2;
    Rect(renderer, state, 0, 0, 64, 8, 0);
    Check(Pixel(renderer, 0x7F, 4, 4) == Rgba(20, 0, 0, 0x80), "REGION_CLAMP raises texel 0 to MINU");
    Check(Pixel(renderer, 0x7F, 60, 4) == Rgba(30, 0, 0, 0x80), "...and lowers texel 3 to MAXU");
    // REGION_REPEAT: (u & MINU) | MAXU - MINU 1, MAXU 2 maps 0, 1, 2, 3 to 2, 3, 2, 3.
    state.wms = 3;
    Rect(renderer, state, 0, 8, 64, 16, 0);
    Check(Pixel(renderer, 0x7F, 4, 12) == Rgba(30, 0, 0, 0x80), "REGION_REPEAT: texel 0 reads texel 2");
    Check(Pixel(renderer, 0x7F, 20, 12) == Rgba(40, 0, 0, 0x80), "REGION_REPEAT: texel 1 reads texel 3");
    // Bilinear, clamped: between texels 1 and 2 at u = 2.0 the mix is half way, 25.
    state.wms = 1;
    state.bilinear = true;
    Rect(renderer, state, 0, 16, 64, 24, 0);
    Check(Pixel(renderer, 0x7F, 32, 20) == Rgba(25, 0, 0, 0x80), "bilinear mixes the two texels around u - 0.5");
}

void RenderToTexture(ps2gpu::GsRenderer& renderer) {
    // Draw into target 0x90, then sample it into 0x91.
    ps2gpu::GsDrawState a = Target(0x90);
    Rect(renderer, a, 0, 0, 32, 64, Rgba(0x11, 0x22, 0x33, 0x80));
    Rect(renderer, a, 32, 0, 64, 64, Rgba(0x44, 0x55, 0x66, 0x10));
    ps2gpu::GsDrawState b = Target(0x91);
    b.textured = true;
    b.tfx = ps2gpu::TextureFunction::Decal;
    b.texture_target = true;
    b.tex_fbp = 0x90;
    b.tex_fbw = 1;
    b.tex_target_psm = 0;
    b.tw = b.th = 64;
    Rect(renderer, b, 0, 0, 64, 64, 0);
    Check(Pixel(renderer, 0x91, 4, 4) == Rgba(0x11, 0x22, 0x33, 0x80), "a target sampled as a texture");
    Check(Pixel(renderer, 0x91, 40, 4) == Rgba(0x44, 0x55, 0x66, 0x10), "...all of it");
    // Read as 16-bit texels: 5 bits a channel, alpha TA1 or TA0 by the alpha bit.
    ps2gpu::GsDrawState b16 = b;
    b16.tex_format = 2;
    b16.ta0 = 0x20;
    b16.ta1 = 0x70;
    Rect(renderer, b16, 0, 0, 64, 32, 0);
    Check(Pixel(renderer, 0x91, 4, 4) == Rgba(0x10, 0x20, 0x30, 0x70), "16-bit texels: 5 bits, TA1 for the bit");
    Check(Pixel(renderer, 0x91, 40, 4) == Rgba(0x40, 0x50, 0x60, 0x20), "...TA0 without it");
    // Sampling the target being drawn: a copy is taken first.
    ps2gpu::GsDrawState self = b;
    self.fbp = 0x90;
    self.texture_target = true;
    self.tex_fbp = 0x90;
    Rect(renderer, self, 0, 0, 32, 64, 0);                        // left half reads itself: unchanged
    Check(Pixel(renderer, 0x90, 4, 4) == Rgba(0x11, 0x22, 0x33, 0x80), "a target drawing itself reads a copy");
}

// FBMSK masking part of a channel keeps exactly those bits: Burnout 3's race
// writes two bits of each half of its frame's pixels through a 16-bit view.
void PartlyMaskedChannels(ps2gpu::GsRenderer& renderer) {
    ps2gpu::GsDrawState state = Target(0x94);
    Rect(renderer, state, 0, 0, 16, 16, 0x12345678u);
    state.fbmsk = 0x0F0F0F0Fu;
    Rect(renderer, state, 0, 0, 8, 16, 0xFFFFFFFFu);
    Check(Pixel(renderer, 0x94, 2, 2) == 0xF2F4F6F8u, "a partly masked channel keeps its masked bits");
    Check(Pixel(renderer, 0x94, 12, 2) == 0x12345678u, "...and nothing outside the draw changes");
    // A 16-bit target: FBMSK in RGBA32 bit positions all the same, as the GS
    // masks the colour before making it 16-bit (KeptBits): 0x3FFF keeps R and
    // G's low six bits; G's top two, B and A are written.
    ps2gpu::GsDrawState sixteen = Target(0x95);
    sixteen.psm = 0x02;
    Rect(renderer, sixteen, 0, 0, 16, 16, 0x00102030u);        // A 0, B 0x10, G 0x20, R 0x30
    sixteen.fbmsk = 0x3FFF;
    Rect(renderer, sixteen, 0, 0, 16, 16, 0x80F8F8F8u);
    std::vector<std::uint32_t> pixels;
    std::uint32_t w = 0, h = 0;
    renderer.ReadTarget(0x95, 1, 0x02, &pixels, &w, &h);
    Check(!pixels.empty() && pixels[0] == 0x80F8E030u, "a 16-bit target's FBMSK in RGBA32 bit positions");
}

void TargetFromMemory(ps2gpu::GsRenderer& renderer) {
    std::vector<std::uint32_t> pixels(64 * 64);
    for (std::uint32_t i = 0; i < pixels.size(); ++i) pixels[i] = Rgba(std::uint8_t(i), std::uint8_t(i >> 6), 7, 0x80);
    renderer.UploadTarget(0x92, 1, 0, pixels.data(), 64, 64);
    Check(Pixel(renderer, 0x92, 5, 3) == pixels[3 * 64 + 5], "a target loaded from memory reads back the same");
    ps2gpu::GsDrawState state = Target(0x92);
    Rect(renderer, state, 0, 0, 8, 8, Rgba(1, 2, 3, 4));
    Check(Pixel(renderer, 0x92, 2, 2) == Rgba(1, 2, 3, 4) && Pixel(renderer, 0x92, 20, 20) == pixels[20 * 64 + 20],
          "drawing over it keeps the rest");
}

void PerPixelBlending(ps2gpu::GsRenderer& renderer) {
    ps2gpu::GsDrawState state = Target(0x7E);
    Rect(renderer, state, 0, 0, 64, 64, Rgba(0xFF, 0xFF, 0xFF, 0x80));
    ps2gpu::GsDrawState pabe = state;
    pabe.blend = true;                              // (Cs - Cd) * FIX + Cd, FIX half
    pabe.c = ps2gpu::BlendAlpha::Fix;
    pabe.fix = 0x40;
    pabe.pabe = true;
    Rect(renderer, pabe, 0, 0, 32, 32, Rgba(0, 0, 0, 0x80));
    Rect(renderer, pabe, 32, 0, 64, 32, Rgba(0, 0, 0, 0x40));
    Check(Near(Pixel(renderer, 0x7E, 4, 4), Rgba(0x80, 0x80, 0x80, 0x80)), "PABE: As 0x80 blends");
    Check(Pixel(renderer, 0x7E, 36, 4) == Rgba(0, 0, 0, 0x40), "PABE: As below 0x80 does not");
}

void Masked(ps2gpu::GsRenderer& renderer) {
    ps2gpu::GsDrawState state = Target(0x78);
    Rect(renderer, state, 0, 0, 32, 32, Rgba(0x10, 0x20, 0x30, 0x40));
    ps2gpu::GsDrawState masked = state;
    masked.fbmsk = 0xFF000000u;                     // alpha kept, as Burnout 3 draws
    Rect(renderer, masked, 0, 0, 32, 32, Rgba(0xA0, 0xB0, 0xC0, 0x80));
    Check(Pixel(renderer, 0x78, 4, 4) == Rgba(0xA0, 0xB0, 0xC0, 0x40), "FBMSK 0xFF000000 keeps the frame's alpha");
    masked.fbmsk = 0x0000FF00u;
    Rect(renderer, masked, 0, 0, 32, 32, Rgba(1, 2, 3, 4));
    Check(Pixel(renderer, 0x78, 4, 4) == Rgba(1, 0xB0, 3, 4), "FBMSK 0x0000FF00 keeps green");
}

void Fogged(ps2gpu::GsRenderer& renderer) {
    ps2gpu::GsDrawState state = Target(0x70);
    state.fog = true;
    state.fogcol = 0x0000FF;                        // red
    ps2gpu::GsVertex v[6];
    const float corners[6][2] = {{0, 0}, {32, 0}, {0, 32}, {32, 0}, {32, 32}, {0, 32}};
    for (int i = 0; i < 6; ++i) v[i] = {corners[i][0], corners[i][1], 0, 0xFF, 0xFF, 0xFF, 0x80, 0, 0, 1, 0x80};
    renderer.DrawTriangles(state, v, 6);
    Check(Pixel(renderer, 0x70, 4, 4) == Rgba(0xFE, 0x7F, 0x7F, 0x80),
          "fog F 0x80: (128 * C + 127 * FOGCOL) >> 8, as the software GS");
}

/* DrawTrianglesSame: a run of one state - its primitives' alpha tests folded each way (all passing, all failing with
   FB_ONLY) and not at all, in turn - draws what the same run of DrawTriangles does, pixel for pixel. */
void SameStateHint(ps2gpu::GsRenderer& renderer) {
    auto run = [&](std::uint32_t fbp, bool hinted) {
        ps2gpu::GsDrawState state = Target(fbp);
        state.alpha_test = true;
        state.atst = 5;                             // GEQUAL 0x80
        state.aref = 0x80;
        state.afail = 1;                            // FB_ONLY
        state.blend = true;                         // (Cs - Cd) * As + Cd: the order shows
        state.a = ps2gpu::BlendColour::Source;
        state.b = ps2gpu::BlendColour::Dest;
        state.c = ps2gpu::BlendAlpha::Source;
        state.d = ps2gpu::BlendColour::Dest;
        std::uint32_t seed = 12345;
        auto next = [&] { return seed = seed * 1664525u + 1013904223u, seed >> 8; };
        for (int i = 0; i < 300; ++i) {
            const float x = float(next() % 56), y = float(next() % 56), s = float(4 + next() % 12);
            const std::uint32_t kind = next() % 3;  // all pass, all fail, both
            ps2gpu::GsVertex v[3] = {{x, y, 0, 0, 0, 0, 0, 0, 0, 1},
                                     {x + s, y, 0, 0, 0, 0, 0, 1, 0, 1},
                                     {x, y + s, 0, 0, 0, 0, 0, 0, 1, 1}};
            for (int k = 0; k < 3; ++k) {
                v[k].r = std::uint8_t(next()), v[k].g = std::uint8_t(next()), v[k].b = std::uint8_t(next());
                v[k].a = std::uint8_t(kind == 0 ? 0x80 + next() % 0x40 : kind == 1 ? next() % 0x40
                                                                                   : (k ? 0x20 : 0xA0));
            }
            if (hinted && i > 0) renderer.DrawTrianglesSame(state, v, 3);
            else renderer.DrawTriangles(state, v, 3);
        }
        std::vector<std::uint32_t> pixels;
        std::uint32_t w = 0, h = 0;
        renderer.ReadTarget(fbp, 1, 0, &pixels, &w, &h);
        return pixels;
    };
    const std::vector<std::uint32_t> plain = run(0xA0, false), hinted = run(0xA2, true);
    Check(!plain.empty() && plain == hinted, "DrawTrianglesSame draws a run as DrawTriangles does");
}

/* PRESENT REUSE's decision (present_reuse.h): the same inputs reuse, any one input changed does not, and a picture
   whose serial is not known never does. No GPU. */
void PresentInputsCompared() {
    ps2gpu::PresentInputs kept;
    kept.serial = 41;
    kept.image = 0x1234;
    kept.width = 3200;
    kept.height = 2240;
    kept.crop_x = kept.crop_y = 3;
    kept.shown_w = 1440;
    kept.shown_h = 1080;
    kept.anti_aliasing = 2;
    kept.bloom = 4;
    kept.sharpening = 0.5f;
    kept.upscaling = 1;
    kept.label_generation = 7;
    kept.failed = 0;
    kept.chain_epoch = 9;
    Check(ps2gpu::SamePresentInputs(kept, kept), "the same picture and settings: the kept result shown again");
    auto changed = [&](void (*change)(ps2gpu::PresentInputs&), const char* what) {
        ps2gpu::PresentInputs now = kept;
        change(now);
        Check(!ps2gpu::SamePresentInputs(now, kept), what);
    };
    changed([](ps2gpu::PresentInputs& p) { ++p.serial; }, "drawn into since: the chain runs");
    changed([](ps2gpu::PresentInputs& p) { ++p.image; }, "another image: the chain runs");
    changed([](ps2gpu::PresentInputs& p) { --p.width; }, "another size: the chain runs");
    changed([](ps2gpu::PresentInputs& p) { --p.height; }, "another height: the chain runs");
    changed([](ps2gpu::PresentInputs& p) { p.crop_x = 0; }, "another crop: the chain runs");
    changed([](ps2gpu::PresentInputs& p) { p.crop_y = 0; }, "another crop (rows): the chain runs");
    changed([](ps2gpu::PresentInputs& p) { p.shown_w = 1920; }, "a window resized: the chain runs");
    changed([](ps2gpu::PresentInputs& p) { p.shown_h = 800; }, "a letterbox changed: the chain runs");
    changed([](ps2gpu::PresentInputs& p) { p.anti_aliasing = 1; }, "another anti-aliasing: the chain runs");
    changed([](ps2gpu::PresentInputs& p) { p.bloom = 5; }, "another bloom strength: the chain runs");
    changed([](ps2gpu::PresentInputs& p) { p.sharpening = 0.25f; }, "another sharpening: the chain runs");
    changed([](ps2gpu::PresentInputs& p) { p.upscaling = 0; }, "another upscaling: the chain runs");
    changed([](ps2gpu::PresentInputs& p) { ++p.label_generation; }, "a new label: the chain runs");
    changed([](ps2gpu::PresentInputs& p) { p.failed = 4; }, "an effect failed since: the chain runs");
    changed([](ps2gpu::PresentInputs& p) { ++p.chain_epoch; }, "the post images made again: the chain runs");
    ps2gpu::PresentInputs unknown = kept;
    unknown.serial = 0;
    Check(!ps2gpu::SamePresentInputs(unknown, unknown), "a picture whose serial is not known never reuses");
}

/* DisplayedSerial (PRESENT REUSE's view of a picture): the same while nothing writes into the image shown, another
   after a draw into it or an upload into it, unchanged by a draw into another target. */
void DisplayedSerials(ps2gpu::GsRenderer& renderer) {
    std::uint64_t image = 0;
    int layout = 0;
    std::uint32_t w = 0, h = 0;
    auto serial = [&](std::uint32_t fbp) {
        return renderer.DisplayTarget(fbp, 1, 0, &image, &layout, &w, &h) ? renderer.DisplayedSerial() : 0;
    };
    const ps2gpu::GsDrawState shown = Target(0xB0), other = Target(0xB4);
    Rect(renderer, shown, 0, 0, 16, 16, Rgba(9, 8, 7, 0x80));
    const std::uint64_t first = serial(0xB0);
    Check(first != 0, "a target shown has a serial");
    Check(serial(0xB0) == first, "shown again with nothing drawn: the same serial");
    Rect(renderer, other, 0, 0, 16, 16, Rgba(1, 1, 1, 0x80));
    Check(serial(0xB0) == first, "a draw into another target: the same serial");
    Rect(renderer, shown, 16, 16, 32, 32, Rgba(2, 2, 2, 0x80));
    const std::uint64_t drawn = serial(0xB0);
    Check(drawn != 0 && drawn != first, "a draw into it: another serial");
    std::vector<std::uint32_t> pixels(64 * 64, Rgba(3, 3, 3, 0x80));
    renderer.UploadTarget(0xB0, 1, 0, pixels.data(), 64, 64);
    const std::uint64_t uploaded = serial(0xB0);
    Check(uploaded != 0 && uploaded != drawn, "an upload into it: another serial");
    Check(serial(0xB4) != uploaded, "no two images share a serial");
}

/* THE SHUFFLE DRAWS (PS2HOST_GPU_SHUFFLE_DRAWS, P 2026-12-15): each kind of 16-bit shuffle the renderer can record as a
   fragment draw - a move within one image (God of War II's comb: G into A), a move from another image, a move from
   the depth buffer's same pixel (its Z16 view over a Z24 buffer: the low half into A / B), and the whole swap a
   triplet of shuffles fuses into - run through the compute passes and through the draws, on the same pictures, at 1x,
   2x and a fractional 1.5x: the images read back (every image pixel) byte for byte the same. 384 GS pixels wide, so
   the targets are drawn at the scale (ScaleOf: 320 or narrower stays native). */
void ShuffleDraws(ps2gpu::GsRenderer& renderer) {
    if (!renderer.CanShuffle16()) {
        std::printf("shuffle draws: no 16-bit shuffles on this renderer (skipped)\n");
        return;
    }
    constexpr std::uint32_t kW = 384, kH = 64, kFbw = 6;
    // (THE ZERO SHUFFLES' part below: each picture then cleared to 0 over its upper rows, as God of War II clears its.)
    bool zero_clear = false;
    // A picture with every channel varying across it (Gouraud), and a depth buffer with Z sloping (ZTST ALWAYS).
    auto picture = [&](std::uint32_t fbp, std::uint32_t zbp) {
        ps2gpu::GsDrawState state;
        state.fbp = fbp;
        state.fbw = kFbw;
        state.width = kW;
        state.height = kH;
        state.scissor_x1 = kW - 1;
        state.scissor_y1 = kH - 1;
        state.depth = zbp != 0;
        state.zbp = zbp;
        state.ztst = 1;                             // ALWAYS
        const ps2gpu::GsVertex v[6] = {
            {0, 0, 0x123456, 0x10, 0xF0, 0x37, 0x05, 0, 0, 1}, {kW, 0, 0xABCDEF, 0xE3, 0x21, 0x90, 0xFF, 0, 0, 1},
            {0, kH, 0x00FFFF, 0x7A, 0x66, 0x01, 0x80, 0, 0, 1}, {kW, 0, 0xABCDEF, 0xE3, 0x21, 0x90, 0xFF, 0, 0, 1},
            {kW, kH, 0x7F0001, 0x02, 0xB5, 0xEE, 0x3C, 0, 0, 1}, {0, kH, 0x00FFFF, 0x7A, 0x66, 0x01, 0x80, 0, 0, 1}};
        renderer.DrawTriangles(state, v, 6);
        if (zero_clear) {
            // 0 over rows 0-47 (of 64): 16 rectangles 24 wide, each two triangles - colour 0, no depth, no texture.
            ps2gpu::GsDrawState clear = state;
            clear.depth = false;
            clear.scissor_y1 = kH - 2;              // (another scissor: a batch of its own, as the game's clear is)
            ps2gpu::GsVertex q[16 * 6];
            for (int i = 0; i < 16; ++i) {
                const float x0 = float(24 * i), x1 = float(24 * i + 24), y0 = 0, y1 = 48;
                const float corner[6][2] = {{x0, y0}, {x1, y0}, {x0, y1}, {x1, y0}, {x1, y1}, {x0, y1}};
                for (int k = 0; k < 6; ++k) q[6 * i + k] = {corner[k][0], corner[k][1], 0, 0, 0, 0, 0, 0, 0, 1};
            }
            renderer.DrawTriangles(clear, q, 16 * 6);
        }
    };
    // A 16-bit shuffle's sprites: `run` columns every 16 from x0 over the CT16 view's 384 x 128.
    auto sprites = [&](ps2gpu::GsShuffle s, std::int32_t x0) {
        for (std::int32_t x = x0; x + 8 <= std::int32_t(kW); x += 16) {
            s.x0 = x;
            s.x1 = x + 8;
            renderer.ChannelShuffle(s);
        }
    };
    auto view = [&](std::uint32_t fbp, std::uint32_t tex_fbp, std::uint32_t write16) {
        ps2gpu::GsShuffle s;
        s.fbp = fbp;
        s.fbw = kFbw;
        s.view_fbp = fbp;
        s.view_psm = 0x02;                          // CT16
        s.y0 = 0;
        s.y1 = 2 * kH;
        s.tbp = tex_fbp * 32;
        s.tbw = kFbw;
        s.tex_psm = 0x02;
        s.write16 = write16;
        s.ta0 = 0x00;
        s.ta1 = 0x80;                               // TEXA giving the alpha bit back as it is
        s.src_kind = 1;
        s.img_fbp = tex_fbp;
        s.img_fbw = kFbw;
        s.img_psm = 0x00;
        s.img_width = kW;
        s.img_height = kH;
        return s;
    };
    auto read = [&](std::uint32_t fbp) {
        std::vector<std::uint32_t> pixels;
        std::uint32_t w = 0, h = 0;
        if (!renderer.ReadTargetFull(fbp, kFbw, 0, &pixels, &w, &h)) pixels.clear();
        return pixels;
    };
    // One kind, both ways: the picture(s) made, the shuffle(s) given, the target read back.
    // (FBPs: each kind's images at `base` - the source +0x20, the depth +0x40, the 16-bit scratch +0x60, each 12 or 24
    // pages - all within the GS's 512; the kinds reuse them, each drawing its pictures whole first.)
    struct Kind {
        const char* name;
        bool depth;                                 // needs CanShuffle16Depth
        void (*make)(std::uint32_t base, decltype(picture)&, decltype(sprites)&, decltype(view)&,
                     ps2gpu::GsRenderer&);
    };
    const Kind kinds[] = {
        {"a move within one image (G into A)", false,
         [](std::uint32_t base, decltype(picture)& pic, decltype(sprites)& spr, decltype(view)& v, ps2gpu::GsRenderer&) {
             pic(base, 0);
             ps2gpu::GsShuffle s = v(base, base, 0xFF00);
             s.du = -8;                             // a word's high half <- its low half
             spr(s, 8);
         }},
        {"a move within one image (R, G into B, A; TEXA setting the alpha bit)", false,
         [](std::uint32_t base, decltype(picture)& pic, decltype(sprites)& spr, decltype(view)& v, ps2gpu::GsRenderer&) {
             pic(base, 0);
             ps2gpu::GsShuffle s = v(base, base, 0xFFFF);
             s.du = -8;
             s.ta0 = 0x80;
             spr(s, 8);
         }},
        {"a move within one image (A into G)", false,
         [](std::uint32_t base, decltype(picture)& pic, decltype(sprites)& spr, decltype(view)& v, ps2gpu::GsRenderer&) {
             pic(base, 0);
             ps2gpu::GsShuffle s = v(base, base, 0xFF00);
             s.du = 8;                              // a word's low half <- its high half
             spr(s, 0);
         }},
        {"a move with FRAME's mask not whole bytes (the compute pass both ways)", false,
         [](std::uint32_t base, decltype(picture)& pic, decltype(sprites)& spr, decltype(view)& v, ps2gpu::GsRenderer&) {
             pic(base, 0);
             ps2gpu::GsShuffle s = v(base, base, 0x7FF0);
             s.du = -8;
             spr(s, 8);
         }},
        {"a move from another image (R into B)", false,
         [](std::uint32_t base, decltype(picture)& pic, decltype(sprites)& spr, decltype(view)& v, ps2gpu::GsRenderer&) {
             pic(base, 0);
             pic(base + 0x20, 0);                   // the source, drawn the same
             ps2gpu::GsShuffle s = v(base, base + 0x20, 0x00FF);
             s.du = -8;
             spr(s, 8);
         }},
        {"a move from the depth buffer's same pixel (Z16 over Z24: its low half into B, A)", true,
         [](std::uint32_t base, decltype(picture)& pic, decltype(sprites)& spr, decltype(view)& v,
            ps2gpu::GsRenderer&) {
             const std::uint32_t zbp = base + 0x40;
             pic(base, zbp);
             ps2gpu::GsShuffle s = v(base, zbp, 0xFFFF);
             s.du = -8;
             s.tex_psm = 0x32;                      // PSMZ16 over the depth buffer
             s.src_kind = 3;
             s.zbp = zbp;
             s.zwidth = kW;
             s.zheight = kH;
             s.img_psm = 0x31;                      // PSMZ24
             spr(s, 8);
         }},
        {"a whole swap (a triplet through a 16-bit scratch, fused: G and A swapped)", false,
         [](std::uint32_t base, decltype(picture)& pic, decltype(sprites)& spr, decltype(view)& v,
            ps2gpu::GsRenderer& r) {
             pic(base, 0);
             const std::uint32_t scratch = base + 0x60;
             ps2gpu::GsDrawState sc;                // the scratch: a 16-bit image as large as the view
             sc.fbp = scratch;
             sc.fbw = kFbw;
             sc.psm = 0x02;
             sc.width = kW;
             sc.height = 2 * kH;
             sc.scissor_x1 = kW - 1;
             sc.scissor_y1 = 2 * kH - 1;
             const ps2gpu::GsVertex q[6] = {
                 {0, 0, 0, 1, 2, 3, 0x80, 0, 0, 1}, {kW, 0, 0, 1, 2, 3, 0x80, 0, 0, 1},
                 {0, 2 * kH, 0, 1, 2, 3, 0x80, 0, 0, 1}, {kW, 0, 0, 1, 2, 3, 0x80, 0, 0, 1},
                 {kW, 2 * kH, 0, 1, 2, 3, 0x80, 0, 0, 1}, {0, 2 * kH, 0, 1, 2, 3, 0x80, 0, 0, 1}};
             r.DrawTriangles(sc, q, 6);
             // a: the scratch's even groups <- the picture's view's (the low halves).
             ps2gpu::GsShuffle a = v(scratch, base, 0xFF00);
             a.view_fbp = scratch;
             a.dst16 = true;
             spr(a, 0);
             // b: the view's low halves <- their words' high halves.
             ps2gpu::GsShuffle b = v(base, base, 0xFF00);
             b.du = 8;
             spr(b, 0);
             // c: the view's high halves <- the scratch (the old low halves).
             ps2gpu::GsShuffle c = v(base, scratch, 0xFF00);
             c.du = -8;
             c.src_kind = 2;
             c.img_psm = 0x02;
             c.img_height = 2 * kH;
             spr(c, 8);
         }},
    };
    const ps2gpu::GsScale scales[3] = {{}, {2048, 2048}, {1536, 1536}};
    std::uint64_t drawn_before = ps2gpu::SetShuffleDrawsForTests(-1);
    const std::uint64_t self_reads_before = ps2gpu::SetTargetUsageForTests(-2);
    // PS2HOST_GPU_TARGET_STORAGE: upscaled, each kind both ways once more on targets that are no storage images (the
    // compute pass on twins, the draw as it is) - the same bytes as on storage targets.
    for (const ps2gpu::GsScale& scale : scales) {
        for (const Kind& kind : kinds) {
            if (kind.depth && !renderer.CanShuffle16Depth()) continue;
            std::vector<std::uint32_t> got[2][2], before;
            for (int storage = 1; storage >= 0; --storage) {
                if (storage == 0 && !scale.Upscaled()) continue;   // (native targets keep STORAGE either way)
                ps2gpu::SetTargetStorageForTests(storage);
                renderer.SetScale(ps2gpu::GsScale{4096, 4096});     // (every target dropped: made again as set)
                renderer.SetScale(scale);
                picture(0x1E0, 0);                  // (the picture before any shuffle, to see one did something)
                before = read(0x1E0);
                for (int mode = 0; mode < 2; ++mode) {
                    ps2gpu::SetShuffleDrawsForTests(mode);
                    const std::uint32_t at = 0x100 + std::uint32_t(mode) * 0x80;
                    kind.make(at, picture, sprites, view, renderer);
                    got[storage][mode] = read(at);
                }
                ps2gpu::SetShuffleDrawsForTests(-1);
            }
            // PS2HOST_GPU_TARGET_USAGE: upscaled, the draw once more on targets with each usage choice - plain and
            // storage (a draw reading its own target from a snapshot), input (through an input attachment where the
            // device has it, else a snapshot) - the same bytes as the compute pass's on storage targets.
            const int usages[3] = {0, 2, 3};
            std::vector<std::uint32_t> by_usage[3];
            if (scale.Upscaled()) {
                ps2gpu::SetTargetStorageForTests(0);
                for (int u = 0; u < 3; ++u) {
                    ps2gpu::SetTargetUsageForTests(usages[u]);
                    renderer.SetScale(ps2gpu::GsScale{4096, 4096});
                    renderer.SetScale(scale);
                    picture(0x1E0, 0);
                    ps2gpu::SetShuffleDrawsForTests(1);
                    kind.make(0x100, picture, sprites, view, renderer);
                    by_usage[u] = read(0x100);
                    ps2gpu::SetShuffleDrawsForTests(-1);
                }
                ps2gpu::SetTargetUsageForTests(-2);
            }
            ps2gpu::SetTargetStorageForTests(-1);
            char what[200];
            for (int u = 0; u < 3 && scale.Upscaled(); ++u) {
                std::snprintf(what, sizeof what, "shuffle draws: %s at scale %u/1024 - targets made for usage %d "
                              "byte for byte as the compute pass on storage targets", kind.name, unsigned(scale.x),
                              usages[u]);
                Check(by_usage[u] == got[1][0], what);
            }
            std::snprintf(what, sizeof what, "shuffle draws: %s at scale %u/1024 - draw and compute byte for byte the "
                          "same", kind.name, unsigned(scale.x));
            Check(!got[1][0].empty() && got[1][0] == got[1][1], what);
            std::snprintf(what, sizeof what, "shuffle draws: %s at scale %u/1024 - the shuffle changed the picture",
                          kind.name, unsigned(scale.x));
            Check(got[1][0].size() != before.size() || got[1][0] != before, what);
            if (scale.Upscaled()) {
                std::snprintf(what, sizeof what, "shuffle draws: %s at scale %u/1024 - targets without STORAGE (compute "
                              "on twins, and drawn) byte for byte as with it", kind.name, unsigned(scale.x));
                Check(got[0][0] == got[1][0] && got[0][1] == got[1][0], what);
            }
        }
    }
    // PS2HOST_GPU_ZERO_SHUFFLES (P 2026-12-15): the move within one image and the whole swap drawn over a picture
    // cleared to 0 over its upper rows (16 rectangles, as God of War II's clear) - drawn only outside the 0 pixels (the
    // border the clear leaves upscaled, the rows below it) and over the whole rectangle: byte for byte the same, upscaled
    // 2x and 1.5x; and the cut taken (where the shuffles are drawn at all).
    {
        const std::uint64_t cut_before = ps2gpu::SetZeroShufflesForTests(-1);
        const ps2gpu::GsScale zero_scales[2] = {{2048, 2048}, {1536, 1536}};
        const Kind* const zero_kinds[2] = {&kinds[0], &kinds[6]};
        zero_clear = true;
        for (const ps2gpu::GsScale& scale : zero_scales) {
            for (const Kind* kind : zero_kinds) {
                std::vector<std::uint32_t> got[2];
                for (int on = 0; on < 2; ++on) {
                    ps2gpu::SetZeroShufflesForTests(on);
                    renderer.SetScale(ps2gpu::GsScale{4096, 4096});
                    renderer.SetScale(scale);
                    ps2gpu::SetShuffleDrawsForTests(1);
                    kind->make(0x100, picture, sprites, view, renderer);
                    got[on] = read(0x100);
                    ps2gpu::SetShuffleDrawsForTests(-1);
                }
                char what[200];
                std::snprintf(what, sizeof what, "zero shuffles: %s at scale %u/1024 over a picture cleared to 0 in "
                              "part - cut and whole byte for byte the same", kind->name, unsigned(scale.x));
                Check(!got[0].empty() && got[0] == got[1], what);
            }
        }
        zero_clear = false;
        const std::uint64_t cut = ps2gpu::SetZeroShufflesForTests(-1) - cut_before;
        ps2gpu::SetZeroShufflesForTests(-1);
        // PS2HOST_GPU_SHUFFLE_IN_PASS (P 2026-12-15): the self moves and the whole swap on targets with the input
        // usage, each way - 0 as before (the shuffle a pass of its own, the draws' passes in the attachment layout), 2
        // the draws' passes in the local-read layout, 1 the shuffle drawn in the draws' open pass - byte for byte the
        // same, at 1x, 1.5x, 2x and 5x; with the 0 clear too (the strips: several scissors in the pass). And taken
        // where the device has local read.
        const std::uint64_t in_pass_before = ps2gpu::SetShuffleInPassForTests(-1);
        const ps2gpu::GsScale in_pass_scales[4] = {{}, {1536, 1536}, {2048, 2048}, {5120, 5120}};
        const Kind* const in_pass_kinds[4] = {&kinds[0], &kinds[1], &kinds[2], &kinds[6]};
        for (const ps2gpu::GsScale& scale : in_pass_scales) {
            for (const Kind* kind : in_pass_kinds) {
                for (int clear = 0; clear < 2; ++clear) {
                    zero_clear = clear != 0;
                    std::vector<std::uint32_t> got[3];
                    for (int mode = 0; mode < 3; ++mode) {
                        ps2gpu::SetShuffleInPassForTests(mode);
                        ps2gpu::SetTargetStorageForTests(0);
                        ps2gpu::SetTargetUsageForTests(2);          // input (a snapshot where the device lacks it)
                        renderer.SetScale(ps2gpu::GsScale{4096, 4096});
                        renderer.SetScale(scale);
                        ps2gpu::SetShuffleDrawsForTests(1);
                        kind->make(0x100, picture, sprites, view, renderer);
                        got[mode] = read(0x100);
                        ps2gpu::SetShuffleDrawsForTests(-1);
                    }
                    char what[220];
                    std::snprintf(what, sizeof what, "shuffle in the pass: %s at scale %u/1024%s - in the draws' pass, "
                                  "the local-read layout alone and as before byte for byte the same", kind->name,
                                  unsigned(scale.x), clear ? " (cleared to 0 in part)" : "");
                    Check(!got[0].empty() && got[0] == got[1] && got[0] == got[2], what);
                }
            }
        }
        zero_clear = false;
        ps2gpu::SetShuffleInPassForTests(-1);
        ps2gpu::SetTargetUsageForTests(-2);
        ps2gpu::SetTargetStorageForTests(-1);
        const std::uint64_t in_pass = ps2gpu::SetShuffleInPassForTests(-1) - in_pass_before;
        std::printf("shuffle in the pass: %llu of the shuffles above drawn in the draws' pass\n",
                    (unsigned long long)in_pass);
        if (ps2gpu::HasLocalReadForTests() && ps2gpu::SetShuffleDrawsForTests(-1) != drawn_before)
            Check(in_pass > 0, "shuffle in the pass: taken (the device has local read)");
        // PS2HOST_GPU_SHUFFLE_CHAIN (P 2026-12-15, G21): shuffles one after another into one picture, recorded together
        // - (0) a move G into A, the depth's low half into B, A, a move A into G; (1) the swap triplet (fused into a
        // whole swap), a move G into A, the depth move; (2) the two moves alone; (3) a move, the swap triplet, the
        // other move - drawn as one chain and each its own: byte for byte the same at 1x, 1.5x, 2x and 5x, plain and
        // over a picture cleared to 0 in part. And chains taken where the device has local read.
        const std::uint64_t chained_before = ps2gpu::SetShuffleChainForTests(-1);
        auto sequence = [&](std::uint32_t base, int which) {
            const std::uint32_t zbp = base + 0x40, scratch = base + 0x60;
            ps2gpu::GsDrawState sc;                 // the swap triplet's 16-bit scratch (drawn first: its own batch)
            sc.fbp = scratch;
            sc.fbw = kFbw;
            sc.psm = 0x02;
            sc.width = kW;
            sc.height = 2 * kH;
            sc.scissor_x1 = kW - 1;
            sc.scissor_y1 = 2 * kH - 1;
            const ps2gpu::GsVertex q[6] = {
                {0, 0, 0, 1, 2, 3, 0x80, 0, 0, 1}, {kW, 0, 0, 1, 2, 3, 0x80, 0, 0, 1},
                {0, 2 * kH, 0, 1, 2, 3, 0x80, 0, 0, 1}, {kW, 0, 0, 1, 2, 3, 0x80, 0, 0, 1},
                {kW, 2 * kH, 0, 1, 2, 3, 0x80, 0, 0, 1}, {0, 2 * kH, 0, 1, 2, 3, 0x80, 0, 0, 1}};
            renderer.DrawTriangles(sc, q, 6);
            picture(base, which == 2 ? 0 : zbp);
            auto move_ga = [&] {
                ps2gpu::GsShuffle s = view(base, base, 0xFF00);
                s.du = -8;
                sprites(s, 8);
            };
            auto move_ag = [&] {
                ps2gpu::GsShuffle s = view(base, base, 0xFF00);
                s.du = 8;
                s.ta0 = 0x80;                       // (TEXA setting the alpha bit: another step's TEXA)
                sprites(s, 0);
            };
            auto depth_move = [&] {
                ps2gpu::GsShuffle s = view(base, zbp, 0xFFFF);
                s.du = -8;
                s.tex_psm = 0x32;
                s.src_kind = 3;
                s.zbp = zbp;
                s.zwidth = kW;
                s.zheight = kH;
                s.img_psm = 0x31;
                sprites(s, 8);
            };
            auto swap = [&] {
                ps2gpu::GsShuffle a = view(scratch, base, 0xFF00);
                a.view_fbp = scratch;
                a.dst16 = true;
                sprites(a, 0);
                ps2gpu::GsShuffle b = view(base, base, 0xFF00);
                b.du = 8;
                sprites(b, 0);
                ps2gpu::GsShuffle c = view(base, scratch, 0xFF00);
                c.du = -8;
                c.src_kind = 2;
                c.img_psm = 0x02;
                c.img_height = 2 * kH;
                sprites(c, 8);
            };
            if (which == 0) move_ga(), depth_move(), move_ag();
            else if (which == 1) swap(), move_ga(), depth_move();
            else if (which == 2) move_ga(), move_ag();
            else move_ga(), swap(), move_ag();
        };
        const ps2gpu::GsScale chain_scales[4] = {{}, {1536, 1536}, {2048, 2048}, {5120, 5120}};
        for (const ps2gpu::GsScale& scale : chain_scales) {
            for (int which = 0; which < 4; ++which) {
                if ((which == 0 || which == 1) && !renderer.CanShuffle16Depth()) continue;
                for (int clear = 0; clear < 2; ++clear) {
                    zero_clear = clear != 0;
                    std::vector<std::uint32_t> got[2];
                    for (int on = 0; on < 2; ++on) {
                        ps2gpu::SetShuffleChainForTests(on);
                        ps2gpu::SetTargetStorageForTests(0);
                        ps2gpu::SetTargetUsageForTests(2);          // input (a snapshot where the device lacks it)
                        renderer.SetScale(ps2gpu::GsScale{4096, 4096});
                        renderer.SetScale(scale);
                        ps2gpu::SetShuffleDrawsForTests(1);
                        sequence(0x100, which);
                        got[on] = read(0x100);
                        ps2gpu::SetShuffleDrawsForTests(-1);
                    }
                    char what[220];
                    std::snprintf(what, sizeof what, "shuffle chains: sequence %d at scale %u/1024%s - one chain and "
                                  "each its own byte for byte the same", which, unsigned(scale.x),
                                  clear ? " (cleared to 0 in part)" : "");
                    Check(!got[0].empty() && got[0] == got[1], what);
                }
            }
        }
        zero_clear = false;
        ps2gpu::SetShuffleChainForTests(-1);
        ps2gpu::SetTargetUsageForTests(-2);
        ps2gpu::SetTargetStorageForTests(-1);
        const std::uint64_t chained = ps2gpu::SetShuffleChainForTests(-1) - chained_before;
        std::printf("shuffle chains: %llu of the shuffles above drawn in chains\n", (unsigned long long)chained);
        if (ps2gpu::HasLocalReadForTests() && ps2gpu::SetShuffleDrawsForTests(-1) != drawn_before)
            Check(chained > 0, "shuffle chains: taken (the device has local read)");
        std::printf("zero shuffles: %llu of the shuffles above cut to strips or left out\n", (unsigned long long)cut);
        if (ps2gpu::SetShuffleDrawsForTests(-1) != drawn_before)
            Check(cut > 0, "zero shuffles: the cut taken over the cleared pictures");
    }
    renderer.SetScale(ps2gpu::GsScale{});
    const std::uint64_t drawn = ps2gpu::SetShuffleDrawsForTests(-1) - drawn_before;
    // (How many took the draw: none where the device lacks what they need - the compute pass both ways then.)
    std::printf("shuffle draws: %llu of the shuffles above drawn\n", (unsigned long long)drawn);
    // (Drawn reading their own target through an input attachment or a snapshot: the usage choices above.)
    const std::uint64_t self_reads = ps2gpu::SetTargetUsageForTests(-2) - self_reads_before;
    std::printf("shuffle draws: %llu of them read their own target from a snapshot or an input attachment\n",
                (unsigned long long)self_reads);
    if (drawn) Check(self_reads > 0, "shuffle draws: the usage choices' self-reading draws taken (snapshot / input)");
}

/* PS2HOST_GPU_TARGET_STORAGE (P 2026-12-15): the compute passes on colour targets other than the 16-bit shuffles
   (ShuffleDraws runs those both ways) - colour from memory (whole, rows and columns, keeping colour, 16-bit), colour
   to memory (32, 24 and 16-bit), the Z16 shuffle, view conversions, depth into a colour target (Z24, Z32) - on targets
   that are storage images (1) and on upscaled ones that are not (0: on twins, sampled, drawn), at 2x and a fractional
   1.5x: the targets (every image pixel) and memory read back byte for byte the same. 384 GS pixels wide, so the
   targets are drawn at the scale. */
void StorageLessTargets(ps2gpu::GsRenderer& renderer) {
    constexpr std::uint32_t kW = 384, kH = 64, kFbw = 6, kPages = 12;      // CT32: 6 x 2 pages of 64 x 32
    constexpr std::uint32_t kB = 0x100, kZ = 0x120;                         // the target's FBP, a depth buffer's ZBP
    using Bytes = std::vector<std::uint8_t>;
    // A picture with every channel varying across it (Gouraud) into (fbp, psm); with a depth buffer at zbp (not 0),
    // Z sloping (ZTST ALWAYS). `flip`: the colours the other way round (another picture over the same pixels).
    auto picture = [&](std::uint32_t fbp, std::uint32_t psm, std::uint32_t zbp, bool flip = false) {
        ps2gpu::GsDrawState state;
        state.fbp = fbp;
        state.fbw = kFbw;
        state.psm = psm;
        state.width = kW;
        state.height = kH;
        state.scissor_x1 = kW - 1;
        state.scissor_y1 = kH - 1;
        state.depth = zbp != 0;
        state.zbp = zbp;
        state.ztst = 1;                             // ALWAYS
        const float l = flip ? float(kW) : 0.0f, r = flip ? 0.0f : float(kW);
        const ps2gpu::GsVertex v[6] = {
            {l, 0, 0x123456, 0x10, 0xF0, 0x37, 0x05, 0, 0, 1}, {r, 0, 0xABCDEF, 0xE3, 0x21, 0x90, 0xFF, 0, 0, 1},
            {l, kH, 0x00FFFF, 0x7A, 0x66, 0x01, 0x80, 0, 0, 1}, {r, 0, 0xABCDEF, 0xE3, 0x21, 0x90, 0xFF, 0, 0, 1},
            {r, kH, 0x7F0001, 0x02, 0xB5, 0xEE, 0x3C, 0, 0, 1}, {l, kH, 0x00FFFF, 0x7A, 0x66, 0x01, 0x80, 0, 0, 1}};
        renderer.DrawTriangles(state, v, 6);
    };
    // GS memory over the target's pages: a pattern of its own (`seed`), the same both ways.
    auto fill = [&](std::uint32_t fbp, std::uint32_t seed) {
        Bytes bytes(std::size_t(kPages) * 32 * 256);
        std::uint32_t x = seed * 2654435761u + 1u;
        for (std::uint8_t& b : bytes) {
            x = x * 1664525u + 1013904223u;
            b = std::uint8_t(x >> 24);
        }
        renderer.MemoryWrite(fbp * 32, (fbp + kPages) * 32, bytes.data());
    };
    auto memory = [&](std::uint32_t fbp) {
        Bytes bytes(std::size_t(kPages) * 32 * 256);
        renderer.MemoryRead(fbp * 32, (fbp + kPages) * 32, bytes.data());
        return bytes;
    };
    auto image = [&](std::uint32_t fbp, std::uint32_t psm) {
        std::vector<std::uint32_t> pixels;
        std::uint32_t w = 0, h = 0;
        if (!renderer.ReadTargetFull(fbp, kFbw, psm, &pixels, &w, &h)) return Bytes{};
        const std::uint8_t* at = reinterpret_cast<const std::uint8_t*>(pixels.data());
        return Bytes(at, at + pixels.size() * 4);
    };
    // A Z16 shuffle's sprites (src_kind 0: the depth buffer's Z16 view into the target's CT16 view): 8 columns every
    // 16 from x0, over the view's 384 x 128.
    auto z16 = [&](std::uint32_t fbp, std::uint32_t zbp, std::uint32_t write16, std::int32_t du, std::int32_t x0) {
        ps2gpu::GsShuffle s;
        s.fbp = fbp;
        s.fbw = kFbw;
        s.view_fbp = fbp;
        s.view_psm = 0x02;                          // CT16
        s.y0 = 0;
        s.y1 = 2 * kH;
        s.du = du;
        s.tbp = zbp * 32;
        s.tbw = kFbw;
        s.tex_psm = 0x32;                           // PSMZ16
        s.zbp = zbp;
        s.zwidth = kW;
        s.zheight = kH;
        s.write16 = write16;
        s.src_kind = 0;
        for (std::int32_t x = x0; x + 8 <= std::int32_t(kW); x += 16) {
            s.x0 = x;
            s.x1 = x + 8;
            renderer.ChannelShuffle(s);
        }
    };
    struct Case {
        const char* name;
        std::function<Bytes()> run;
    };
    const Case cases[] = {
        {"colour from memory, whole (CT32)", [&] {
             fill(kB, 1);
             renderer.TargetFromMemory(kB, kFbw, 0x00, kW, kH);
             return image(kB, 0x00);
         }},
        {"colour from memory, rows 10-29 and columns 37-299 (CT32)", [&] {
             fill(kB, 2);
             picture(kB, 0x00, 0);
             renderer.TargetRowsFromMemory(kB, kFbw, 0x00, kW, kH, 10, 20, 37, 300);
             return image(kB, 0x00);
         }},
        {"colour from memory keeping colour where memory differs in alpha alone (CT32)", [&] {
             fill(kB, 3);
             picture(kB, 0x00, 0);
             renderer.TargetToMemory(kB, kFbw, 0x00, kW, kH);
             Bytes m = memory(kB);
             for (std::size_t i = 3; i < m.size(); i += 8) m[i] ^= 0x40;    // every other word's alpha
             renderer.MemoryWrite(kB * 32, (kB + kPages) * 32, m.data());
             renderer.ReloadKeepsColour(true);
             renderer.TargetFromMemory(kB, kFbw, 0x00, kW, kH);
             renderer.ReloadKeepsColour(false);
             return image(kB, 0x00);
         }},
        {"colour from memory, whole (CT16)", [&] {
             fill(kB, 4);
             renderer.TargetFromMemory(kB, kFbw, 0x02, kW, kH);
             return image(kB, 0x02);
         }},
        {"colour to memory, whole (CT32)", [&] {
             fill(kB, 5);
             picture(kB, 0x00, 0);
             renderer.TargetToMemory(kB, kFbw, 0x00, kW, kH);
             return memory(kB);
         }},
        {"colour to memory, rows 5-49 and columns 17-299 (CT24: memory's top bytes kept)", [&] {
             fill(kB, 6);
             picture(kB, 0x01, 0);
             renderer.TargetToMemory(kB, kFbw, 0x01, 300, 50, 5, 17);
             return memory(kB);
         }},
        {"colour to memory, whole (CT16: two pixels a word)", [&] {
             fill(kB, 7);
             picture(kB, 0x02, 0);
             renderer.TargetToMemory(kB, kFbw, 0x02, kW, kH);
             return memory(kB);
         }},
        {"a Z16 shuffle (the depth's Z16 view into the high halves)", [&] {
             fill(kB, 8);
             picture(kB, 0x00, kZ);
             z16(kB, kZ, 0xFF00, -8, 8);
             return image(kB, 0x00);
         }},
        {"a view conversion (CT32 into CT24, rows 8-47)", [&] {
             fill(kB, 9);
             picture(kB, 0x01, 0, true);
             picture(kB, 0x00, 0);
             renderer.ConvertTarget(kB, kFbw, 0x01, kW, kH, 8, 40, 0x00, kFbw);
             return image(kB, 0x01);
         }},
        {"a view conversion (CT32 into its CT16 view)", [&] {
             fill(kB, 10);
             picture(kB, 0x00, 0);
             ps2gpu::GsDrawState view;              // the 16-bit view made (drawn once): 384 x 128
             view.fbp = kB;
             view.fbw = kFbw;
             view.psm = 0x02;
             view.width = kW;
             view.height = 2 * kH;
             view.scissor_x1 = kW - 1;
             view.scissor_y1 = 2 * kH - 1;
             const ps2gpu::GsVertex q[6] = {
                 {0, 0, 0, 9, 8, 7, 0x80, 0, 0, 1}, {kW, 0, 0, 9, 8, 7, 0x80, 0, 0, 1},
                 {0, 2 * kH, 0, 9, 8, 7, 0x80, 0, 0, 1}, {kW, 0, 0, 9, 8, 7, 0x80, 0, 0, 1},
                 {kW, 2 * kH, 0, 9, 8, 7, 0x80, 0, 0, 1}, {0, 2 * kH, 0, 9, 8, 7, 0x80, 0, 0, 1}};
             renderer.DrawTriangles(view, q, 6);
             renderer.ConvertTarget(kB, kFbw, 0x02, kW, 2 * kH, 0, 2 * kH, 0x00, kFbw);
             return image(kB, 0x02);
         }},
        {"depth into a colour target (Z24 through CT32: the target's top byte kept, rows 4-53)", [&] {
             fill(kB, 11);
             picture(kB, 0x00, kB);                 // (the colour target and the depth buffer at one base)
             renderer.ConvertDepthToTarget(kB, kFbw, 0x00, kW, kH, 4, 50, 0x31, kW, kH, kFbw);
             return image(kB, 0x00);
         }},
        {"depth into a colour target (Z32 through CT32)", [&] {
             fill(kB, 12);
             picture(kB, 0x00, kB);
             renderer.ConvertDepthToTarget(kB, kFbw, 0x00, kW, kH, 0, kH, 0x30, kW, kH, kFbw);
             return image(kB, 0x00);
         }},
        {"depth into a colour target (Z24 through CT24)", [&] {
             fill(kB, 13);
             picture(kB, 0x01, kB);
             renderer.ConvertDepthToTarget(kB, kFbw, 0x01, kW, kH, 0, kH, 0x31, kW, kH, kFbw);
             return image(kB, 0x01);
         }},
    };
    const ps2gpu::GsScale scales[2] = {{2048, 2048}, {1536, 1536}};
    const std::uint64_t twins_before = ps2gpu::SetTargetStorageForTests(-1);
    for (const ps2gpu::GsScale& scale : scales)
        for (const Case& c : cases) {
            Bytes got[2];
            for (int storage = 1; storage >= 0; --storage) {
                ps2gpu::SetTargetStorageForTests(storage);
                renderer.SetScale(ps2gpu::GsScale{4096, 4096});     // (every target dropped: made again as set)
                renderer.SetScale(scale);
                got[storage] = c.run();
            }
            char what[200];
            std::snprintf(what, sizeof what, "targets without STORAGE: %s at scale %u/1024 - byte for byte as with it",
                          c.name, unsigned(scale.x));
            Check(!got[1].empty() && got[0] == got[1], what);
        }
    renderer.SetScale(ps2gpu::GsScale{});
    const std::uint64_t twins = ps2gpu::SetTargetStorageForTests(-1) - twins_before;
    // (Some passes need no twin any more - read sampled, or drawn - but those from memory and the conversions do.)
    std::printf("targets without STORAGE: %llu twins used\n", (unsigned long long)twins);
    Check(twins > 0, "targets without STORAGE: the twins were taken (the storage-less targets were made)");
}

/* PS2HOST_GPU_ZOP_ROWS_IN_PASS (P 2026-12-15): PointwiseDepth (God of War II's depth "invert" through its CT24 view)
   over part of a depth buffer's rows, twice (the second reading the image the first drew - the ping-pong's swap) -
   the rows outside drawn in the pass as they were, or copied across first: the depth read back the same, at 1x, 1.5x,
   2x and 5x. */
void ZopRowsInPass(ps2gpu::GsRenderer& renderer) {
    if (!renderer.CanPointwiseDepth()) {
        std::printf("zop rows in pass: no PointwiseDepth on this renderer (skipped)\n");
        return;
    }
    constexpr std::uint32_t kW = 384, kH = 64, kFbw = 6, kFbp = 0x100, kZbp = 0x140;
    const std::uint64_t before = ps2gpu::SetZopRowsInPassForTests(-1);
    const ps2gpu::GsScale scales[4] = {{}, {1536, 1536}, {2048, 2048}, {5120, 5120}};
    for (const ps2gpu::GsScale& scale : scales) {
        std::vector<std::uint32_t> got[2];
        for (int on = 0; on < 2; ++on) {
            ps2gpu::SetZopRowsInPassForTests(on);
            renderer.SetScale(ps2gpu::GsScale{4096, 4096});
            renderer.SetScale(scale);
            ps2gpu::GsDrawState state;              // Z sloping both ways (ZTST ALWAYS), every byte varying
            state.fbp = kFbp;
            state.fbw = kFbw;
            state.width = kW;
            state.height = kH;
            state.scissor_x1 = kW - 1;
            state.scissor_y1 = kH - 1;
            state.depth = true;
            state.zbp = kZbp;
            state.ztst = 1;
            const ps2gpu::GsVertex v[6] = {
                {0, 0, 0x123456, 9, 9, 9, 0x80, 0, 0, 1}, {kW, 0, 0xABCDEF, 9, 9, 9, 0x80, 0, 0, 1},
                {0, kH, 0x00FF7F, 9, 9, 9, 0x80, 0, 0, 1}, {kW, 0, 0xABCDEF, 9, 9, 9, 0x80, 0, 0, 1},
                {kW, kH, 0xF0E1D2, 9, 9, 9, 0x80, 0, 0, 1}, {0, kH, 0x00FF7F, 9, 9, 9, 0x80, 0, 0, 1}};
            renderer.DrawTriangles(state, v, 6);
            renderer.Flush();
            // Cs - Cd (A Cs, B Cd, D zero) with Cs all ones, rows 8-39; then Cs (A Cs, B Cd, D Cd), rows 20-51.
            renderer.PointwiseDepth(kZbp, kW, kH, 8, 32, 0x84u | kFbw << 16, 0xFFFFFFu);
            renderer.PointwiseDepth(kZbp, kW, kH, 20, 32, 0x44u | kFbw << 16, 0x010203u);
            if (!renderer.ReadDepth(kZbp, kW, kH, &got[on])) got[on].clear();
        }
        char what[160];
        std::snprintf(what, sizeof what, "zop rows in pass: PointwiseDepth on rows of a depth buffer at scale %u/1024 - "
                      "the other rows drawn in the pass, or copied, the same", unsigned(scale.x ? scale.x : 1024));
        Check(!got[0].empty() && got[0] == got[1], what);
    }
    renderer.SetScale(ps2gpu::GsScale{});
    const std::uint64_t taken = ps2gpu::SetZopRowsInPassForTests(-1) - before;
    std::printf("zop rows in pass: %llu passes drew the other rows themselves\n", (unsigned long long)taken);
    Check(taken > 0, "zop rows in pass: taken (a ping-pong on part of the image)");
}

/* THE 1:1 COPY ADDRESS (PS2HOST_GPU_COPY11, P 2026-12-18): sprites copying a target texel for texel (S = X + 0.5,
   T = Y + 0.5, Q = 1) onto another at the same scale, each case drawn both ways - the GS-exact address (off) and,
   where the batch qualifies, the image pixel itself (on): every image pixel read back byte for byte the same, and
   the 1:1 way taken exactly where the renderer's terms say (counted). The source: 1-GS-pixel-wide rectangles, each
   ramping its colour across its image pixels (every image pixel of a GS pixel different: a read one pixel off
   shows), alpha up to 0xFF, at a high FBP. 384 GS pixels wide, so the targets are drawn at the scale. */
void Copy11(ps2gpu::GsRenderer& renderer) {
    constexpr std::uint32_t kW = 384, kH = 64, kFbw = 6, kSrc = 0x1C0, kDst = 0x100;
    struct Sprite { float x0, y0, x1, y1, ds, dt; };
    struct Case {
        const char* name;
        std::uint32_t scale;
        bool expect;                    // the 1:1 way taken
        std::vector<Sprite> sprites;
        std::uint32_t tw = 512, th = 64, wms = 1, wmt = 1, tex_format = 0;
        bool bilinear = false;
    };
    auto strip = [](float y0, float y1, float x0, float x1, float w) {
        std::vector<Sprite> s;
        for (float x = x0; x < x1; x += w) s.push_back({x, y0, std::min(x + w, x1), y1, 0, 0});
        return s;
    };
    auto column = [](float x0, float x1, float y0, float y1, float h) {
        std::vector<Sprite> s;
        for (float y = y0; y < y1; y += h) s.push_back({x0, y, x1, std::min(y + h, y1), 0, 0});
        return s;
    };
    std::vector<Case> cases;
    for (std::uint32_t q : {2048u, 3072u, 4096u, 5120u})
        cases.push_back({"a strip of sprites edge to edge over the whole target", q, true, strip(0, kH, 0, kW, 32)});
    cases.push_back({"an isolated sprite inside (5x column 160: 156 the GS's way, 157 by the pixel)", 5120, false,
                     {{150, 0, 170, kH, 0, 0}}});
    cases.push_back({"an isolated sprite at the target's right edge", 5120, true, {{352, 0, kW, kH, 0, 0}}});
    {
        Case mixed{"a batch of copies and one sprite three texels over", 5120, false, strip(0, kH, 0, 192, 32)};
        mixed.sprites.push_back({224, 0, 256, kH, 3, 0});
        cases.push_back(mixed);
    }
    cases.push_back({"a row edge to edge, its rows inside (T's ends isolated)", 5120, false, strip(8, 40, 0, kW, 32)});
    cases.push_back({"a column edge to edge, its columns inside (S's ends isolated)", 5120, false,
                     column(160, 192, 0, kH, 16)});
    cases.push_back({"a column edge to edge at the right edge", 5120, true, column(352, kW, 0, kH, 16)});
    {
        Case narrow{"TEX0 256 wide, the copy reaching past its end (CLAMP's last pixel)", 5120, false,
                    strip(0, kH, 0, kW, 32)};
        narrow.tw = 256;
        cases.push_back(narrow);
        Case low{"TEX0 32 high under rows 0-63", 5120, false, strip(0, kH, 0, kW, 32)};
        low.th = 32;
        cases.push_back(low);
    }
    cases.push_back({"a fractional scale 2.8125x", 2880, false, strip(0, kH, 0, kW, 32)});
    cases.push_back({"misaligned GS ends (half a pixel)", 5120, false, strip(0, kH, 0.5f, kW, 32)});
    {
        Case quarter{"S a quarter texel off", 5120, false, strip(0, kH, 0, kW, 32)};
        for (Sprite& s : quarter.sprites) s.ds = 0.25f;
        cases.push_back(quarter);
        Case linear{"bilinear", 5120, false, strip(0, kH, 0, kW, 32)};
        linear.bilinear = true;
        cases.push_back(linear);
        Case repeat{"REPEAT", 5120, false, strip(0, kH, 0, kW, 32)};
        repeat.wms = 0;
        cases.push_back(repeat);
        Case sixteen{"16-bit texels (TEXA)", 5120, true, strip(0, kH, 0, kW, 32)};
        sixteen.tex_format = 2;
        cases.push_back(sixteen);
    }
    // One case drawn with SetCopy11ForTests(mode): the destination's image pixels; the 1:1 batches drawn.
    auto run = [&](const Case& c, int mode, std::vector<std::uint32_t>* got) {
            renderer.SetScale(ps2gpu::GsScale{4096, 4096});     // (every target dropped: made again)
            renderer.SetScale(ps2gpu::GsScale{c.scale, c.scale});
            const std::uint64_t before = ps2gpu::SetCopy11ForTests(mode);
            ps2gpu::GsDrawState src;
            src.fbp = kSrc;
            src.fbw = kFbw;
            src.width = kW;
            src.height = kH;
            src.scissor_x1 = kW - 1;
            src.scissor_y1 = kH - 1;
            std::vector<ps2gpu::GsVertex> v;
            for (std::uint32_t x = 0; x < kW; ++x) {
                const float x0 = float(x), x1 = float(x + 1);
                const std::uint8_t g = std::uint8_t(x * 37), b0 = std::uint8_t(x * 11), b1 = std::uint8_t(x * 11 + 200);
                const ps2gpu::GsVertex tl{x0, 0, 0, 0, g, b0, 0x00, 0, 0, 1}, tr{x1, 0, 0, 0xFF, g, b0, 0xFF, 0, 0, 1};
                const ps2gpu::GsVertex bl{x0, kH, 0, 0, g, b1, 0x10, 0, 0, 1}, br{x1, kH, 0, 0xFF, g, b1, 0xEF, 0, 0, 1};
                for (const ps2gpu::GsVertex& p : {tl, tr, bl, tr, br, bl}) v.push_back(p);
            }
            renderer.DrawTriangles(src, v.data(), v.size());
            ps2gpu::GsDrawState dst = src;
            dst.fbp = kDst;
            dst.textured = true;
            dst.tfx = ps2gpu::TextureFunction::Decal;
            dst.texture_target = true;
            dst.tex_fbp = kSrc;
            dst.tex_fbw = kFbw;
            dst.tex_target_psm = 0;
            dst.tw = c.tw;
            dst.th = c.th;
            dst.wms = c.wms;
            dst.wmt = c.wmt;
            dst.bilinear = c.bilinear;
            dst.tex_format = c.tex_format;
            dst.ta0 = 0x20;
            dst.ta1 = 0x70;
            dst.sprite = dst.sprite_prim = true;
            for (const Sprite& s : c.sprites) {
                auto at = [&](float x, float y) {
                    return ps2gpu::GsVertex{x, y, 0, 0x80, 0x80, 0x80, 0x80, (x + 0.5f + s.ds) / float(c.tw),
                                            (y + 0.5f + s.dt) / float(c.th), 1};
                };
                const ps2gpu::GsVertex q[6] = {at(s.x0, s.y0), at(s.x1, s.y0), at(s.x0, s.y1),
                                               at(s.x1, s.y0), at(s.x1, s.y1), at(s.x0, s.y1)};
                renderer.DrawTriangles(dst, q, 6);
            }
            std::uint32_t w = 0, h = 0;
            if (!renderer.ReadTargetFull(kDst, kFbw, 0, got, &w, &h)) got->clear();
            return ps2gpu::SetCopy11ForTests(-1) - before;
    };
    int cases_taken = 0;
    for (const Case& c : cases) {
        std::vector<std::uint32_t> got[2];
        std::uint64_t taken[2] = {};
        for (int on = 0; on < 2; ++on) taken[on] = run(c, on, &got[on]);
        char what[240];
        std::snprintf(what, sizeof what, "1:1 copy address: %s at %u/1024 - byte for byte the GS-exact way", c.name,
                      unsigned(c.scale));
        Check(!got[0].empty() && got[0] == got[1], what);
        std::snprintf(what, sizeof what, "1:1 copy address: %s at %u/1024 - %s (off %llu, on %llu batches)", c.name,
                      unsigned(c.scale), c.expect ? "taken" : "not taken", (unsigned long long)taken[0],
                      (unsigned long long)taken[1]);
        Check(taken[0] == 0 && (c.expect ? taken[1] > 0 : taken[1] == 0), what);
        if (taken[1] > 0) ++cases_taken;
    }
    // The comparison sees the counter case: the isolated sprite inside forced the 1:1 way (mode 2, its vertices not
    // looked at) reads other image pixels than the GS-exact way - 5x column 160's GS texel 31 there, 30 by the pixel.
    {
        const Case& isolated = cases[4];
        std::vector<std::uint32_t> exact, forced;
        run(isolated, 0, &exact);
        const std::uint64_t taken = run(isolated, 2, &forced);
        std::size_t apart = 0;
        for (std::size_t i = 0; i < exact.size() && i < forced.size(); ++i) apart += exact[i] != forced[i];
        std::printf("1:1 copy address: the isolated sprite forced the 1:1 way - %zu image pixels apart\n", apart);
        Check(taken > 0 && !exact.empty() && exact.size() == forced.size() && apart > 0,
              "1:1 copy address: the counter case (an isolated sprite inside, forced) differs - the check sees it");
    }
    renderer.SetScale(ps2gpu::GsScale{});
    ps2gpu::SetCopy11ForTests(-1);
    std::printf("1:1 copy address: %zu cases, %d of them taken the 1:1 way\n", cases.size(), cases_taken);
}

/* ZOP OWN (corrected 12-18): PointwiseDepth's source by formula (zop.frag's OwnAxis) against the table, every image
   pixel's D32 bits read back after the first and after the second operation - 384 x 96 (FBW 6) and 512 x 512 (FBW 8),
   1x / 2x / 3x / 4x / 5x and 1.5x (the table there: not taken), rows whole, whole pages in part, the 448 of 512 the
   game changes, and not whole pages (the table: not taken). The depth sloping both ways - every image pixel's
   neighbours different, in the edge strips too. Then the old counter cases on the CPU, from the depth before: at 5x
   512 x 512 (2400, 82) takes the invert of (2399, 82) - not of its own (the first ZOP OWN's identity) - and
   (0, 82) / (2400, 1) / (5, 2480) those of (2, 82) / (2399, 2) / (5, 2479); 384 x 96 (1760, 82) that of (1759, 82). */
void ZopOwnSame(ps2gpu::GsRenderer& renderer) {
    if (!renderer.CanPointwiseDepth()) {
        std::printf("zop own: no PointwiseDepth on this renderer (skipped)\n");
        return;
    }
    struct Buffer { std::uint32_t w, h, fbw; };
    const Buffer buffers[2] = {{384, 96, 6}, {512, 512, 8}};
    const std::uint32_t scales[6] = {1024, 2048, 3072, 4096, 5120, 1536};
    const std::uint64_t before_all = ps2gpu::SetZopOwnForTests(-1);
    std::uint32_t area = 0;     // (a depth buffer of its own for each case: a kept copy at another scale not taken)
    // The invert's result for depth bits `d` (zop.frag: Cs - Cd with Cs all ones, COLCLAMP), as D32 bits.
    auto invert = [](std::uint32_t bits) {
        float d;
        std::memcpy(&d, &bits, 4);
        const std::uint32_t z = d >= 1.0f ? 0xFFFFFFFFu : std::uint32_t(d * 4294967296.0f);
        const std::uint32_t r = (0xFFFFFFu - (z & 0xFFFFFFu)) & 0xFFFFFFu;
        const float out = float(r) * (1.0f / 4294967296.0f);
        std::uint32_t o;
        std::memcpy(&o, &out, 4);
        return o;
    };
    int taken_cases = 0, cases = 0;
    for (const Buffer& b : buffers)
        for (std::uint32_t q : scales) {
            const std::uint32_t row_sets[4][2] = {{0, b.h}, {32, 32}, {0, b.h == 512 ? 448u : 64u}, {8, 32}};
            for (const auto& rows : row_sets) {
                const std::uint32_t kFbp = 0x4000 + area * 0x100, kZbp = kFbp + 0x80;   // (pages; wrapping)
                ++area;
                ++cases;
                const std::uint32_t k = q / 1024;
                const bool whole_pages = rows[0] % 32 == 0 && ((rows[0] + rows[1]) % 32 == 0 || rows[0] + rows[1] >= b.h);
                const bool expect = q % 1024 == 0 && k >= 2 && k <= 5 && whole_pages;
                std::vector<std::uint32_t> first[2], second[2], start;
                std::uint64_t taken[2] = {};
                for (int on = 0; on < 2; ++on) {
                    renderer.SetScale(ps2gpu::GsScale{4096, 4096});
                    renderer.SetScale(ps2gpu::GsScale{q, q});
                    const std::uint64_t at = ps2gpu::SetZopOwnForTests(on);
                    ps2gpu::GsDrawState state;      // Z sloping both ways (ZTST ALWAYS)
                    state.fbp = kFbp;
                    state.fbw = b.fbw;
                    state.width = b.w;
                    state.height = b.h;
                    state.scissor_x1 = b.w - 1;
                    state.scissor_y1 = b.h - 1;
                    state.depth = true;
                    state.zbp = kZbp;
                    state.ztst = 1;
                    const float W = float(b.w), H = float(b.h);
                    const ps2gpu::GsVertex v[6] = {
                        {0, 0, 0x012345, 9, 9, 9, 0x80, 0, 0, 1}, {W, 0, 0xFEDCBA, 9, 9, 9, 0x80, 0, 0, 1},
                        {0, H, 0x7F00FF, 9, 9, 9, 0x80, 0, 0, 1}, {W, 0, 0xFEDCBA, 9, 9, 9, 0x80, 0, 0, 1},
                        {W, H, 0x31F2A7, 9, 9, 9, 0x80, 0, 0, 1}, {0, H, 0x7F00FF, 9, 9, 9, 0x80, 0, 0, 1}};
                    renderer.DrawTriangles(state, v, 6);
                    renderer.Flush();
                    ps2gpu::SetDepthReadFullForTests(true);
                    if (on == 1 && !renderer.ReadDepth(kZbp, b.w, b.h, &start)) start.clear();
                    // God of War II's invert (Cs - Cd, Cs all ones, COLCLAMP), then Cs + Cd.
                    renderer.PointwiseDepth(kZbp, b.w, b.h, rows[0], rows[1], 0x184u | b.fbw << 16, 0xFFFFFFu);
                    if (!renderer.ReadDepth(kZbp, b.w, b.h, &first[on])) first[on].clear();
                    renderer.PointwiseDepth(kZbp, b.w, b.h, rows[0], rows[1], 0x44u | b.fbw << 16, 0x010203u);
                    if (!renderer.ReadDepth(kZbp, b.w, b.h, &second[on])) second[on].clear();
                    ps2gpu::SetDepthReadFullForTests(false);
                    taken[on] = ps2gpu::SetZopOwnForTests(-1) - at;
                }
                char what[240];
                std::snprintf(what, sizeof what, "zop own: %ux%u rows %u+%u at %u/1024 - after the first operation every "
                              "image pixel's D32 bits as the table's", b.w, b.h, rows[0], rows[1], q);
                Check(!first[0].empty() && first[0] == first[1], what);
                std::snprintf(what, sizeof what, "zop own: %ux%u rows %u+%u at %u/1024 - after the second operation "
                              "every image pixel's D32 bits as the table's", b.w, b.h, rows[0], rows[1], q);
                Check(!second[0].empty() && second[0] == second[1], what);
                std::snprintf(what, sizeof what, "zop own: %ux%u rows %u+%u at %u/1024 - %s (off %llu, on %llu passes)",
                              b.w, b.h, rows[0], rows[1], q, expect ? "taken" : "the table (not taken)",
                              (unsigned long long)taken[0], (unsigned long long)taken[1]);
                Check(taken[0] == 0 && (expect ? taken[1] == 2 : taken[1] == 0), what);
                if (taken[1]) ++taken_cases;
                // The counter cases (5x, the whole buffer): the source the table and the formula must take.
                if (q == 5120 && rows[0] == 0 && rows[1] == b.h && !start.empty() && !first[1].empty()) {
                    const std::uint32_t pw = b.w * 5;
                    struct Probe { std::uint32_t x, y, sx, sy; };
                    const std::vector<Probe> probes = b.w == 512
                        ? std::vector<Probe>{{2400, 82, 2399, 82}, {2401, 82, 2399, 82}, {0, 82, 2, 82},
                                             {2400, 1, 2399, 2}, {5, 2480, 5, 2479}, {5, 2481, 5, 2479}}
                        : std::vector<Probe>{{1760, 82, 1759, 82}, {1761, 82, 1759, 82}, {1, 0, 2, 2}};
                    for (const Probe& p : probes) {
                        const std::uint32_t own = start[std::size_t(p.y) * pw + p.x];
                        const std::uint32_t src = start[std::size_t(p.sy) * pw + p.sx];
                        const std::uint32_t got = first[1][std::size_t(p.y) * pw + p.x];
                        std::snprintf(what, sizeof what, "zop own: %ux%u at 5x - (%u, %u) takes (%u, %u)'s depth, not "
                                      "its own (the neighbours differ, the identity would show)", b.w, b.h, p.x, p.y,
                                      p.sx, p.sy);
                        Check(own != src && got == invert(src) && got != invert(own), what);
                    }
                }
            }
        }
    renderer.SetScale(ps2gpu::GsScale{});
    const std::uint64_t taken = ps2gpu::SetZopOwnForTests(-1) - before_all;
    std::printf("zop own: %d cases, %d of them by formula (%llu passes)\n", cases, taken_cases,
                (unsigned long long)taken);
    Check(taken > 0, "zop own: taken (a whole scale, whole pages)");
}

/* ZOP PAIR (P 2026-12-18): God of War II's invert of its Z24 depth buffer and back, the second over the strips ZOP OWN
   moves alone where nothing was written between them and the first pass's check found every pixel left on its own
   coming back the same. Each case run with the switch off and on: every image pixel's D32 bits after each step the
   same, the seconds over the strips counted, the check's flag read. Cases: the game's depths (0x800A18-0x853135:
   whole numbers in a float - flag clear) at 5x / 4x / 2x, the rows 0-448 of 512 (in the pass), a depth test without a
   write between (still a pair); depths with fractions (0x012345 up: the flag - the whole image), 1.0 (0xFFFFFFFF in
   the corner: flag); a depth writer between, the second an addition, rows not whole pages, 1.5x (no pair); and
   invert - writer - invert - invert: the third with the second a pair, not the first (an unpaired one does not carry). */
void ZopPairSame(ps2gpu::GsRenderer& renderer) {
    if (!renderer.CanPointwiseDepth()) {
        std::printf("zop pair: no PointwiseDepth on this renderer (skipped)\n");
        return;
    }
    enum Step { kInvert, kAdd, kReader, kWriter };
    struct Case {
        const char* what;
        std::uint32_t w, h, fbw, q, row0, rows, z0, z1;
        std::vector<Step> steps;
        std::uint64_t pairs;    // expected seconds over the strips
        int flag;               // the last check's flag expected (-2: not looked at)
    };
    const std::uint32_t kGame0 = 0x800A18, kGame1 = 0x853135;
    const Case cases[] = {
        {"game depths 512x512 at 5x", 512, 512, 8, 5120, 0, 512, kGame0, kGame1, {kInvert, kInvert}, 1, 0},
        {"game depths 512x512 at 4x", 512, 512, 8, 4096, 0, 512, kGame0, kGame1, {kInvert, kInvert}, 1, 0},
        {"game depths 384x96 at 2x", 384, 96, 6, 2048, 0, 96, kGame0, kGame1, {kInvert, kInvert}, 1, 0},
        {"game depths rows 0-448 of 512 at 5x", 512, 512, 8, 5120, 0, 448, kGame0, kGame1, {kInvert, kInvert}, 1, 0},
        {"game depths, a depth test between", 512, 512, 8, 5120, 0, 512, kGame0, kGame1,
         {kInvert, kReader, kInvert}, 1, 0},
        {"depths with fractions (flag: the whole image)", 512, 512, 8, 5120, 0, 512, 0x012345, 0x7F00FF,
         {kInvert, kInvert}, 1, 1},
        {"depth 1.0 in a corner (flag)", 512, 512, 8, 5120, 0, 512, kGame0, 0xFFFFFFFF, {kInvert, kInvert}, 1, 1},
        {"a depth writer between", 512, 512, 8, 5120, 0, 512, kGame0, kGame1, {kInvert, kWriter, kInvert}, 0, -2},
        {"the second an addition", 512, 512, 8, 5120, 0, 512, kGame0, kGame1, {kInvert, kAdd}, 0, -2},
        {"rows not whole pages", 512, 512, 8, 5120, 8, 32, kGame0, kGame1, {kInvert, kInvert}, 0, -2},
        {"1.5x", 512, 512, 8, 1536, 0, 512, kGame0, kGame1, {kInvert, kInvert}, 0, -2},
        {"invert, writer, invert, invert", 512, 512, 8, 5120, 0, 512, kGame0, kGame1,
         {kInvert, kWriter, kInvert, kInvert}, 1, 0},
    };
    std::uint32_t area = 0;
    int checks = 0, strips_cases = 0;
    for (const Case& c : cases) {
        const std::uint32_t kFbp = 0x8000 + area * 0x100, kZbp = kFbp + 0x80;   // (a depth buffer of its own)
        ++area;
        std::vector<std::vector<std::uint32_t>> steps_read[2];
        std::uint64_t pairs[2] = {};
        int flag = -1;
        for (int on = 0; on < 2; ++on) {
            renderer.SetScale(ps2gpu::GsScale{4096, 4096});
            renderer.SetScale(ps2gpu::GsScale{c.q, c.q});
            ps2gpu::SetZopOwnForTests(1);
            const std::uint64_t at = ps2gpu::SetZopPairForTests(on);
            ps2gpu::GsDrawState state;
            state.fbp = kFbp;
            state.fbw = c.fbw;
            state.width = c.w;
            state.height = c.h;
            state.scissor_x1 = c.w - 1;
            state.scissor_y1 = c.h - 1;
            state.depth = true;
            state.depth_write = true;
            state.zbp = kZbp;
            state.ztst = 1;
            const float W = float(c.w), H = float(c.h);
            const std::uint32_t zm = c.z0 + (std::min(c.z1, 0xFFFFFFu) - c.z0) / 3;
            const ps2gpu::GsVertex v[6] = {
                {0, 0, c.z0, 9, 9, 9, 0x80, 0, 0, 1}, {W, 0, zm, 9, 9, 9, 0x80, 0, 0, 1},
                {0, H, zm + 0x1234, 9, 9, 9, 0x80, 0, 0, 1}, {W, 0, zm, 9, 9, 9, 0x80, 0, 0, 1},
                {W, H, c.z1, 9, 9, 9, 0x80, 0, 0, 1}, {0, H, zm + 0x1234, 9, 9, 9, 0x80, 0, 0, 1}};
            renderer.DrawTriangles(state, v, 6);
            renderer.Flush();
            ps2gpu::SetDepthReadFullForTests(true);
            for (Step s : c.steps) {
                if (s == kInvert)
                    renderer.PointwiseDepth(kZbp, c.w, c.h, c.row0, c.rows, 0x184u | c.fbw << 16, 0xFFFFFFu);
                else if (s == kAdd)
                    renderer.PointwiseDepth(kZbp, c.w, c.h, c.row0, c.rows, 0x44u | c.fbw << 16, 0x010203u);
                else {
                    // A small square: a depth test (GEQUAL) without a write, or ALWAYS with one.
                    ps2gpu::GsDrawState d = state;
                    d.ztst = s == kReader ? 2 : 1;
                    d.depth_write = s == kWriter;
                    const ps2gpu::GsVertex q[6] = {
                        {40, 40, 0x7FFFFF, 200, 9, 9, 0x80, 0, 0, 1}, {80, 40, 0x7FFFFF, 200, 9, 9, 0x80, 0, 0, 1},
                        {40, 80, 0x7FFFFF, 200, 9, 9, 0x80, 0, 0, 1}, {80, 40, 0x7FFFFF, 200, 9, 9, 0x80, 0, 0, 1},
                        {80, 80, 0x7FFFFF, 200, 9, 9, 0x80, 0, 0, 1}, {40, 80, 0x7FFFFF, 200, 9, 9, 0x80, 0, 0, 1}};
                    renderer.DrawTriangles(d, q, 6);
                    renderer.Flush();
                }
                std::vector<std::uint32_t> read;
                if (!renderer.ReadDepth(kZbp, c.w, c.h, &read)) read.clear();
                steps_read[on].push_back(std::move(read));
                // (The flag of the check before the pair's second: read once the first inversion's work is done.)
                if (on == 1 && s == kInvert && flag == -1) flag = ps2gpu::ZopPairFlagForTests();
            }
            ps2gpu::SetDepthReadFullForTests(false);
            pairs[on] = ps2gpu::SetZopPairForTests(-1) - at;
            ps2gpu::SetZopOwnForTests(-1);
        }
        char what[240];
        for (std::size_t i = 0; i < c.steps.size(); ++i) {
            std::snprintf(what, sizeof what, "zop pair: %s - after step %zu every image pixel's D32 bits as the whole "
                          "image's", c.what, i + 1);
            Check(!steps_read[0][i].empty() && steps_read[0][i] == steps_read[1][i], what);
            ++checks;
        }
        std::snprintf(what, sizeof what, "zop pair: %s - seconds over the strips off %llu, on %llu (expected %llu)",
                      c.what, (unsigned long long)pairs[0], (unsigned long long)pairs[1],
                      (unsigned long long)c.pairs);
        Check(pairs[0] == 0 && pairs[1] == c.pairs, what);
        ++checks;
        if (c.flag != -2) {
            std::snprintf(what, sizeof what, "zop pair: %s - the check's flag %d (expected %d)", c.what, flag, c.flag);
            Check(flag == c.flag, what);
            ++checks;
        }
        if (pairs[1] && flag == 0) ++strips_cases;
    }
    /* The slot ring: X inverted with fractions (its flag set) and left open, 64 pairs on Y (64 new checks - the last
       takes X's slot back and clears it), then X's second. It must not be a pair any more: every D32 bit as off. */
    {
        const std::uint32_t kX = 0x8000 + area * 0x100 + 0x80, kY = kX + 0x100;
        area += 2;
        std::vector<std::uint32_t> x_before[2], x_after[2], x_end[2], y_end[2];
        std::uint64_t pairs[2] = {}, checks_y = 0, checks_x2 = 0;
        int flag_x = -1, flag_x_after = -1;
        for (int on = 0; on < 2; ++on) {
            renderer.SetScale(ps2gpu::GsScale{4096, 4096});
            renderer.SetScale(ps2gpu::GsScale{2048, 2048});
            ps2gpu::SetZopOwnForTests(1);
            const std::uint64_t at = ps2gpu::SetZopPairForTests(on);
            auto fill = [&](std::uint32_t zbp, std::uint32_t z0, std::uint32_t z1) {
                ps2gpu::GsDrawState state;
                state.fbp = zbp - 0x80;
                state.fbw = 6;
                state.width = 384;
                state.height = 96;
                state.scissor_x1 = 383;
                state.scissor_y1 = 95;
                state.depth = true;
                state.depth_write = true;
                state.zbp = zbp;
                state.ztst = 1;
                const std::uint32_t zm = z0 + (z1 - z0) / 3;
                const ps2gpu::GsVertex v[6] = {
                    {0, 0, z0, 9, 9, 9, 0x80, 0, 0, 1}, {384, 0, zm, 9, 9, 9, 0x80, 0, 0, 1},
                    {0, 96, zm + 0x1234, 9, 9, 9, 0x80, 0, 0, 1}, {384, 0, zm, 9, 9, 9, 0x80, 0, 0, 1},
                    {384, 96, z1, 9, 9, 9, 0x80, 0, 0, 1}, {0, 96, zm + 0x1234, 9, 9, 9, 0x80, 0, 0, 1}};
                renderer.DrawTriangles(state, v, 6);
                renderer.Flush();
            };
            auto invert = [&](std::uint32_t zbp) {
                renderer.PointwiseDepth(zbp, 384, 96, 0, 96, 0x184u | 6u << 16, 0xFFFFFFu);
            };
            fill(kX, 0x012345, 0x7F00FF);
            fill(kY, kGame0, kGame1);
            ps2gpu::SetDepthReadFullForTests(true);
            invert(kX);
            if (!renderer.ReadDepth(kX, 384, 96, &x_before[on])) x_before[on].clear();
            if (on == 1) flag_x = ps2gpu::ZopPairFlagForTests();
            const std::uint64_t c0 = ps2gpu::ZopPairChecksForTests();
            for (int i = 0; i < 64; ++i) {
                invert(kY);
                invert(kY);
            }
            if (on == 1) checks_y = ps2gpu::ZopPairChecksForTests() - c0;
            if (!renderer.ReadDepth(kX, 384, 96, &x_after[on])) x_after[on].clear();
            if (on == 1) flag_x_after = ps2gpu::ZopPairFlagForTests();
            const std::uint64_t c1 = ps2gpu::ZopPairChecksForTests();
            invert(kX);
            if (on == 1) checks_x2 = ps2gpu::ZopPairChecksForTests() - c1;
            if (!renderer.ReadDepth(kX, 384, 96, &x_end[on])) x_end[on].clear();
            if (!renderer.ReadDepth(kY, 384, 96, &y_end[on])) y_end[on].clear();
            ps2gpu::SetDepthReadFullForTests(false);
            pairs[on] = ps2gpu::SetZopPairForTests(-1) - at;
            ps2gpu::SetZopOwnForTests(-1);
        }
        char what[240];
        std::snprintf(what, sizeof what, "zop pair ring: X's first check sets its flag (%d)", flag_x);
        Check(flag_x == 1, what);
        std::snprintf(what, sizeof what, "zop pair ring: Y's 64 pairs - 64 new checks (%llu), the last one's flag "
                      "clear (%d, X's slot)", (unsigned long long)checks_y, flag_x_after);
        Check(checks_y == 64 && flag_x_after == 0, what);
        Check(!x_after[1].empty() && x_after[1] == x_before[1] && x_after[0] == x_before[0],
              "zop pair ring: X unchanged by Y's 64 pairs");
        std::snprintf(what, sizeof what, "zop pair ring: X's second with its slot taken - checked again (%llu), "
                      "seconds over the strips off %llu, on %llu (expected 64)", (unsigned long long)checks_x2,
                      (unsigned long long)pairs[0], (unsigned long long)pairs[1]);
        Check(checks_x2 == 1 && pairs[0] == 0 && pairs[1] == 64, what);
        Check(!x_end[0].empty() && x_end[0] == x_end[1], "zop pair ring: X after its second - every D32 bit as off");
        Check(!y_end[0].empty() && y_end[0] == y_end[1], "zop pair ring: Y after 64 pairs - every D32 bit as off");
        checks += 6;
    }
    renderer.SetScale(ps2gpu::GsScale{});
    std::printf("zop pair: %zu cases, %d over the strips alone (flag clear), %d checks\n", std::size(cases),
                strips_cases, checks);
    Check(strips_cases > 0, "zop pair: a second over the strips alone");
}

/* ALPHA ZERO SKIP (P 2026-12-18): particles under (Cs - Cd) * As + Cd (ALPHA 0x44), MODULATE with TCC, drawn with the
   switch off and on - every image pixel of the target (colour and alpha) and of the depth read back bit for bit the
   same, the triangles collapsed counted against what the terms allow. Over a target filled with every pixel's colour,
   alpha and depth different. The texture: its left half alpha 0-118, its right half 128-200 (a triangle reading it
   changes pixels). At 1x and 4x. Cases: Av 1 over At <= 118 (skipped), the game's draw (ATE GEQUAL 96 RGB_ONLY,
   ZMSK; skipped), a bound of 127 (1 x 128 = 128: not), Av 2 over At <= 64 (2 x 65 >= 128: not), the bound unknown,
   alpha written, depth written, mixed Av 0 / 1 / 3 in one call (the 3s not), and one batch of two calls of the same
   state but their bounds (a CLUT changing between them): the first's 118, the second's unknown reading the high
   half - never the first's bound for its neighbour. Each refused case's off picture differs from the fill (the
   check sees an effect); each skipped case's equals it. */
void AlphaZeroSkip(ps2gpu::GsRenderer& renderer) {
    constexpr std::uint32_t kW = 128, kH = 64, kFbw = 2, kTex = 0xA2A2;
    std::vector<std::uint32_t> texels(16 * 16);
    for (std::uint32_t y = 0; y < 16; ++y)
        for (std::uint32_t x = 0; x < 16; ++x) {
            const std::uint32_t i = y * 16 + x;
            const std::uint8_t a = x < 8 ? std::uint8_t((i * 37) % 119) : std::uint8_t(128 + (i * 13) % 73);
            texels[i] = Rgba(std::uint8_t(40 + i * 7), std::uint8_t(255 - i * 3), std::uint8_t(i * 11), a);
        }
    renderer.UploadTexture(kTex, texels.data(), 16, 16);
    struct Call {
        int lo, hi;                 // the call's bound (lo > hi unknown)
        bool high;                  // reads the right half (alpha 128-200)
        std::vector<std::uint8_t> av;   // a triangle each
    };
    struct Case {
        const char* name;
        std::vector<Call> calls;
        bool game = false;          // ATE GEQUAL 96 AFAIL RGB_ONLY, FBMSK 0 (as God of War II's)
        bool alpha_written = false, depth_written = false;
        int skipped;                // triangles collapsed, a scale
        bool changes;               // the off picture differs from the fill
        bool span = false;          // through DrawTrianglesSpan (the quick ways, DrawQuickMany), each call after the
                                    // first said to be of the same state
    };
    const std::vector<std::uint8_t> ones(8, 1);
    const std::vector<Case> cases = {
        {"Av 1, At <= 118", {{0, 118, false, ones}}, false, false, false, 8, false},
        {"the game's draw (GEQUAL 96 RGB_ONLY)", {{0, 118, false, ones}}, true, false, false, 8, false},
        {"bound 127 (product 128)", {{0, 127, true, ones}}, false, false, false, 0, true},
        {"Av 2, At <= 64 (product 130)", {{0, 64, false, std::vector<std::uint8_t>(8, 2)}}, false, false, false, 0, true},
        {"bound unknown", {{1, 0, false, ones}}, false, false, false, 0, false},
        {"alpha written", {{0, 118, false, ones}}, false, true, false, 0, true},
        {"depth written (the colour Cd, the depth not)", {{0, 118, false, ones}}, false, false, true, 0, false},
        {"Av 0 / 1 / 3 mixed", {{0, 118, false, {0, 1, 3, 1, 0, 3, 1, 1}}}, false, false, false, 6, true},
        {"one batch, bounds 118 then unknown (CLUT changed)", {{0, 118, false, ones}, {1, 0, true, ones}}, false, false,
         false, 8, true},
        {"Av 1, At <= 118, through a span", {{0, 118, false, ones}}, false, false, false, 8, false, true},
        {"one span batch, bounds 118 then unknown", {{0, 118, false, ones}, {1, 0, true, ones}, {0, 118, false, ones}},
         false, false, false, 16, true, true},
    };
    const std::uint32_t scales[2] = {1024, 4096};
    std::uint32_t area = 0;
    int failures_before = g_failures, skipped_cases = 0;
    for (const Case& c : cases)
        for (std::uint32_t q : scales) {
            std::vector<std::uint32_t> colour[2], depth[2], fill, fill_depth;
            std::uint64_t skipped[2] = {};
            for (int on = 0; on < 2; ++on) {
                const std::uint32_t fbp = 0x2000 + area * 0x10, zbp = fbp + 0x8;   // (pages of 2048 words: 8 each)
                ++area;
                renderer.SetScale(ps2gpu::GsScale{q, q});
                const std::uint64_t at = ps2gpu::SetAlphaZeroSkipForTests(on);
                // The fill: colour, alpha and depth sloping, every pixel its own (ZTST ALWAYS).
                ps2gpu::GsDrawState fs;
                fs.fbp = fbp;
                fs.fbw = kFbw;
                fs.width = kW;
                fs.height = kH;
                fs.scissor_x1 = kW - 1;
                fs.scissor_y1 = kH - 1;
                fs.depth = true;
                fs.zbp = zbp;
                fs.ztst = 1;
                const float W = float(kW), H = float(kH);
                const ps2gpu::GsVertex f[6] = {
                    {0, 0, 0x1000, 0x10, 0xF0, 0x33, 0x05, 0, 0, 1}, {W, 0, 0x7F00, 0xF0, 0x20, 0x99, 0x7A, 0, 0, 1},
                    {0, H, 0x3456, 0x60, 0x80, 0xEE, 0xFE, 0, 0, 1}, {W, 0, 0x7F00, 0xF0, 0x20, 0x99, 0x7A, 0, 0, 1},
                    {W, H, 0xBEEF, 0x22, 0x44, 0x11, 0x40, 0, 0, 1}, {0, H, 0x3456, 0x60, 0x80, 0xEE, 0xFE, 0, 0, 1}};
                renderer.DrawTriangles(fs, f, 6);
                if (on == 0) {
                    std::uint32_t w = 0, h = 0;
                    if (!renderer.ReadTargetFull(fbp, kFbw, 0, &fill, &w, &h)) fill.clear();
                    ps2gpu::SetDepthReadFullForTests(true);
                    if (!renderer.ReadDepth(zbp, kW, kH, &fill_depth)) fill_depth.clear();
                    ps2gpu::SetDepthReadFullForTests(false);
                }
                ps2gpu::GsDrawState ps = fs;        // the particles
                ps.ztst = 2;                        // GEQUAL (their Z above the fill's)
                ps.depth_write = c.depth_written;
                ps.textured = true;
                ps.texture = kTex;
                ps.tfx = ps2gpu::TextureFunction::Modulate;
                ps.tcc = true;
                ps.bilinear = true;
                ps.wms = ps.wmt = 1;
                ps.tw = ps.th = 16;
                ps.blend = true;
                ps.a = ps2gpu::BlendColour::Source;
                ps.b = ps2gpu::BlendColour::Dest;
                ps.c = ps2gpu::BlendAlpha::Source;
                ps.d = ps2gpu::BlendColour::Dest;
                ps.fbmsk = c.alpha_written || c.game ? 0u : 0xFF000000u;
                if (c.game) ps.alpha_test = true, ps.atst = 5, ps.aref = 96, ps.afail = 3;
                ps.tex_alpha_direct = true;
                int n = 0, calls = 0;
                for (const Call& call : c.calls) {
                    ps.tex_alpha_lo = call.lo;
                    ps.tex_alpha_hi = call.hi;
                    std::vector<ps2gpu::GsVertex> v;
                    const float u0 = call.high ? 0.55f : 0.03f, u1 = call.high ? 0.97f : 0.45f;
                    for (std::uint8_t av : call.av) {
                        // Overlapping triangles over the target, the edge strips too.
                        const float x0 = float((n * 29) % 96) - 8.0f, y0 = float((n * 17) % 40) - 4.0f;
                        const std::uint8_t r = std::uint8_t(0x30 + n * 20), g = std::uint8_t(0xC0 - n * 9);
                        v.push_back({x0, y0, 0xFFFFFF, r, g, 0x80, av, u0, 0.05f, 1});
                        v.push_back({x0 + 52, y0 + 6, 0xFFFFFF, r, g, 0x80, av, u1, 0.30f, 1});
                        v.push_back({x0 + 14, y0 + 44, 0xFFFFFF, r, g, 0x80, av, u0 + 0.1f, 0.95f, 1});
                        ++n;
                    }
                    if (c.span) renderer.DrawTrianglesSpan(ps, v.data(), v.size() / 3, calls > 0);
                    else renderer.DrawTriangles(ps, v.data(), v.size());
                    ++calls;
                }
                std::uint32_t w = 0, h = 0;
                if (!renderer.ReadTargetFull(fbp, kFbw, 0, &colour[on], &w, &h)) colour[on].clear();
                ps2gpu::SetDepthReadFullForTests(true);
                if (!renderer.ReadDepth(zbp, kW, kH, &depth[on])) depth[on].clear();
                ps2gpu::SetDepthReadFullForTests(false);
                skipped[on] = ps2gpu::SetAlphaZeroSkipForTests(-1) - at;
            }
            char what[260];
            std::snprintf(what, sizeof what, "alpha zero skip: %s at %u/1024 - every image pixel's colour and alpha "
                          "the same off and on", c.name, q);
            Check(!colour[0].empty() && colour[0] == colour[1], what);
            std::snprintf(what, sizeof what, "alpha zero skip: %s at %u/1024 - every depth image pixel's D32 bits the "
                          "same", c.name, q);
            Check(!depth[0].empty() && depth[0] == depth[1], what);
            std::snprintf(what, sizeof what, "alpha zero skip: %s at %u/1024 - %d triangles skipped (off %llu, on %llu)",
                          c.name, q, c.skipped, (unsigned long long)skipped[0], (unsigned long long)skipped[1]);
            Check(skipped[0] == 0 && skipped[1] == std::uint64_t(c.skipped), what);
            std::snprintf(what, sizeof what, "alpha zero skip: %s at %u/1024 - the draw %s the fill", c.name, q,
                          c.changes ? "changes" : "leaves");
            Check(!fill.empty() && (c.changes ? fill != colour[0] : fill == colour[0]), what);
            std::snprintf(what, sizeof what, "alpha zero skip: %s at %u/1024 - the depth %s", c.name, q,
                          c.depth_written ? "changed by the draw" : "left as filled");
            Check(!fill_depth.empty() && (c.depth_written ? fill_depth != depth[0] : fill_depth == depth[0]), what);
            if (skipped[1]) ++skipped_cases;
        }
    renderer.SetScale(ps2gpu::GsScale{});
    ps2gpu::SetAlphaZeroSkipForTests(-1);
    std::printf("alpha zero skip: %zu cases x 2 scales, %d with triangles skipped, %d checks failed\n", cases.size(),
                skipped_cases, g_failures - failures_before);
}

/* BLACK ADD SKIP (P 2026-12-18): additive particles (Cs * As + Cd, ALPHA 0x48), MODULATE, over a bright target with
   every pixel's colour, alpha and depth different - switch off and on, every image pixel's colour, alpha and depth
   bits the same, the triangles collapsed counted exactly. The texture's alpha 128-200 (no alpha bound: ALPHA ZERO
   SKIP never applies). At 1x and 4x. Taken: RGB 0 with Av 60 and the game's GEQUAL 96 RGB_ONLY (the fold masks the
   alpha), RGB 0 with the alpha masked by FBMSK, the same with ALPHA ZERO SKIP off, through a span, flat triangles
   whose last vertex is black. Not taken (and the draw visibly changes something): one vertex with one colour byte 1,
   0x44 (black darkens), alpha written, depth written, fog, flat triangles whose last vertex is coloured. */
void BlackAddSkip(ps2gpu::GsRenderer& renderer) {
    constexpr std::uint32_t kW = 128, kH = 64, kFbw = 2, kTex = 0xB1B1;
    std::vector<std::uint32_t> texels(16 * 16);
    for (std::uint32_t i = 0; i < 256; ++i)
        texels[i] = Rgba(std::uint8_t(60 + i * 7), std::uint8_t(250 - i * 5), std::uint8_t(i * 13),
                         std::uint8_t(128 + (i * 29) % 73));
    renderer.UploadTexture(kTex, texels.data(), 16, 16);
    enum Kind { kGame, kMasked, kNoAlphaZero, kSpan, kFlatBlackLast, kOneByte, kNormalBlend, kAlphaWritten,
                kDepthWritten, kFog, kFlatColourLast };
    struct Case { const char* name; Kind kind; int skipped; bool colour_changes, depth_changes; };
    const std::vector<Case> cases = {
        {"RGB 0, Av 60, GEQUAL 96 RGB_ONLY (the game's)", kGame, 8, false, false},
        {"RGB 0, alpha masked by FBMSK", kMasked, 8, false, false},
        {"RGB 0, ALPHA ZERO SKIP off", kNoAlphaZero, 8, false, false},
        {"RGB 0 through a span", kSpan, 8, false, false},
        {"flat, last vertex black (others coloured)", kFlatBlackLast, 8, false, false},
        {"one vertex's red 1 in every second triangle", kOneByte, 4, true, false},
        {"ALPHA 0x44 (black darkens)", kNormalBlend, 0, true, false},
        {"alpha written", kAlphaWritten, 0, true, false},
        {"depth written", kDepthWritten, 0, false, true},
        {"fog", kFog, 0, true, false},
        {"flat, last vertex coloured (others black)", kFlatColourLast, 0, true, false},
    };
    const std::uint32_t scales[2] = {1024, 4096};
    std::uint32_t area = 0;
    const int failures_before = g_failures;
    int taken_cases = 0;
    for (const Case& c : cases)
        for (std::uint32_t q : scales) {
            std::vector<std::uint32_t> colour[2], depth[2], fill, fill_depth;
            std::uint64_t skipped[2] = {};
            for (int on = 0; on < 2; ++on) {
                const std::uint32_t fbp = 0x3000 + area * 0x10, zbp = fbp + 0x8;
                ++area;
                renderer.SetScale(ps2gpu::GsScale{q, q});
                const std::uint64_t at = ps2gpu::SetBlackAddSkipForTests(on);
                ps2gpu::SetAlphaZeroSkipForTests(c.kind == kNoAlphaZero ? 0 : 1);
                ps2gpu::GsDrawState fs;     // a bright fill, every pixel its own (ZTST ALWAYS)
                fs.fbp = fbp;
                fs.fbw = kFbw;
                fs.width = kW;
                fs.height = kH;
                fs.scissor_x1 = kW - 1;
                fs.scissor_y1 = kH - 1;
                fs.depth = true;
                fs.zbp = zbp;
                fs.ztst = 1;
                const float W = float(kW), H = float(kH);
                const ps2gpu::GsVertex f[6] = {
                    {0, 0, 0x1000, 0xE0, 0xF0, 0xC3, 0x05, 0, 0, 1}, {W, 0, 0x7F00, 0xF0, 0xA0, 0xD9, 0x7A, 0, 0, 1},
                    {0, H, 0x3456, 0xB0, 0xE0, 0xEE, 0xFE, 0, 0, 1}, {W, 0, 0x7F00, 0xF0, 0xA0, 0xD9, 0x7A, 0, 0, 1},
                    {W, H, 0xBEEF, 0xC2, 0xC4, 0xF1, 0x40, 0, 0, 1}, {0, H, 0x3456, 0xB0, 0xE0, 0xEE, 0xFE, 0, 0, 1}};
                renderer.DrawTriangles(fs, f, 6);
                if (on == 0) {
                    std::uint32_t w = 0, h = 0;
                    if (!renderer.ReadTargetFull(fbp, kFbw, 0, &fill, &w, &h)) fill.clear();
                    ps2gpu::SetDepthReadFullForTests(true);
                    if (!renderer.ReadDepth(zbp, kW, kH, &fill_depth)) fill_depth.clear();
                    ps2gpu::SetDepthReadFullForTests(false);
                }
                ps2gpu::GsDrawState ps = fs;
                ps.ztst = 2;
                ps.depth_write = c.kind == kDepthWritten;
                ps.textured = true;
                ps.texture = kTex;
                ps.tfx = ps2gpu::TextureFunction::Modulate;
                ps.tcc = true;
                ps.bilinear = true;
                ps.wms = ps.wmt = 1;
                ps.tw = ps.th = 16;
                ps.blend = true;
                ps.a = ps2gpu::BlendColour::Source;
                ps.b = c.kind == kNormalBlend ? ps2gpu::BlendColour::Dest : ps2gpu::BlendColour::Zero;
                ps.c = ps2gpu::BlendAlpha::Source;
                ps.d = ps2gpu::BlendColour::Dest;
                ps.tex_alpha_lo = 128;      // (the texture's alpha range as the bridge would know it: the fold's)
                ps.tex_alpha_hi = 200;
                ps.tex_alpha_direct = true;
                if (c.kind == kGame) {
                    ps.alpha_test = true, ps.atst = 5, ps.aref = 96, ps.afail = 3;
                    ps.tex_alpha_lo = ps.tex_alpha_hi = 128;     // (128 x 60 / 128 = 60 < 96: every pixel fails)
                }
                ps.fbmsk = c.kind == kGame || c.kind == kAlphaWritten ? 0u : 0xFF000000u;
                if (c.kind == kFog) ps.fog = true, ps.fogcol = 0x40C0F0;
                const bool flat = c.kind == kFlatBlackLast || c.kind == kFlatColourLast;
                ps.gouraud = !flat;
                std::vector<ps2gpu::GsVertex> v;
                for (int n = 0; n < 8; ++n) {
                    const float x0 = float((n * 29) % 96) - 8.0f, y0 = float((n * 17) % 40) - 4.0f;
                    ps2gpu::GsVertex t[3] = {{x0, y0, 0xFFFFFF, 0, 0, 0, 60, 0.05f, 0.05f, 1},
                                             {x0 + 52, y0 + 6, 0xFFFFFF, 0, 0, 0, 60, 0.95f, 0.30f, 1},
                                             {x0 + 14, y0 + 44, 0xFFFFFF, 0, 0, 0, 60, 0.20f, 0.95f, 1}};
                    if (c.kind == kOneByte && n % 2 == 1) t[1].r = 1;
                    if (c.kind == kFlatBlackLast) t[0].r = 0xFF, t[1].g = 0xFF;
                    if (c.kind == kFlatColourLast) t[2].r = 0xFF, t[2].b = 0x80;
                    if (c.kind == kFog) for (auto& p : t) p.fog = 0x40;
                    for (const auto& p : t) v.push_back(p);
                }
                if (c.kind == kSpan) {
                    renderer.DrawTrianglesSpan(ps, v.data(), 4, false);
                    renderer.DrawTrianglesSpan(ps, v.data() + 12, 4, true);
                } else {
                    renderer.DrawTriangles(ps, v.data(), v.size());
                }
                std::uint32_t w = 0, h = 0;
                if (!renderer.ReadTargetFull(fbp, kFbw, 0, &colour[on], &w, &h)) colour[on].clear();
                ps2gpu::SetDepthReadFullForTests(true);
                if (!renderer.ReadDepth(zbp, kW, kH, &depth[on])) depth[on].clear();
                ps2gpu::SetDepthReadFullForTests(false);
                skipped[on] = ps2gpu::SetBlackAddSkipForTests(-1) - at;
                ps2gpu::SetAlphaZeroSkipForTests(-1);
            }
            char what[260];
            std::snprintf(what, sizeof what, "black add skip: %s at %u/1024 - every image pixel's colour and alpha the "
                          "same off and on", c.name, q);
            Check(!colour[0].empty() && colour[0] == colour[1], what);
            std::snprintf(what, sizeof what, "black add skip: %s at %u/1024 - every depth image pixel's D32 bits the "
                          "same", c.name, q);
            Check(!depth[0].empty() && depth[0] == depth[1], what);
            std::snprintf(what, sizeof what, "black add skip: %s at %u/1024 - %d triangles skipped (off %llu, on %llu)",
                          c.name, q, c.skipped, (unsigned long long)skipped[0], (unsigned long long)skipped[1]);
            Check(skipped[0] == 0 && skipped[1] == std::uint64_t(c.skipped), what);
            std::snprintf(what, sizeof what, "black add skip: %s at %u/1024 - the colour %s, the depth %s", c.name, q,
                          c.colour_changes ? "changed" : "as filled", c.depth_changes ? "changed" : "as filled");
            Check(!fill.empty() && !fill_depth.empty() && (fill != colour[0]) == c.colour_changes &&
                      (fill_depth != depth[0]) == c.depth_changes, what);
            if (skipped[1]) ++taken_cases;
        }
    renderer.SetScale(ps2gpu::GsScale{});
    ps2gpu::SetBlackAddSkipForTests(-1);
    std::printf("black add skip: %zu cases x 2 scales, %d with triangles skipped, %d checks failed\n", cases.size(),
                taken_cases, g_failures - failures_before);
}

/* BLACK ALPHA SKIP (P 2026-12-18): black additive particles (Cs * As + Cd, MODULATE, RGB 0) whose alpha is written
   (FRAME's mask 0), then God of War II's alpha from the depth buffer over the whole picture (a 16-bit shuffle from its
   Z16 view, the high halves' high byte: A alone) - switch off and on, every image pixel's colour and alpha and the
   depth's D32 bits AFTER the overwrite the same, the triangles collapsed counted. At 2x and 5x (384 wide: upscaled).
   Taken: two pictures' alphas (a gradient, all FF), GEQUAL RGB_ONLY with some pixels passing, two batches. Not taken:
   a draw reading the target's alpha (Ad) between, the overwrite over half the picture, a coloured vertex, a read-back
   (a submission) between, the overwrite writing B and A, no overwrite. And the reader case with a wrong skip forced
   (SetBlackAlphaSkipForTests(2)): its colour must differ - the test sees a wrong skip. */
void BlackAlphaSkip(ps2gpu::GsRenderer& renderer) {
    if (!renderer.CanShuffle16() || !renderer.CanShuffle16Depth()) {
        std::printf("black alpha skip: no depth shuffles on this renderer (skipped)\n");
        return;
    }
    constexpr std::uint32_t kW = 384, kH = 64, kFbw = 6, kTex = 0xB2B2;
    std::vector<std::uint32_t> texels(16 * 16);
    for (std::uint32_t i = 0; i < 256; ++i)
        texels[i] = Rgba(std::uint8_t(60 + i * 7), std::uint8_t(250 - i * 5), std::uint8_t(i * 13),
                         std::uint8_t(128 + (i * 29) % 73));
    renderer.UploadTexture(kTex, texels.data(), 16, 16);
    enum Kind { kGradient, kAllFF, kRgbOnly, kTwoBatches, kOtherToMemory, kReader, kHalf, kColoured, kSubmit, kBA, kNone,
                kSameToMemory, kForced, kChainControl, kChain, kChainForced, kScissorLeft };
    struct Case { const char* name; Kind kind; int skipped; bool differs; };
    const std::vector<Case> cases = {
        {"alpha written over a gradient alpha", kGradient, 8, false},
        {"alpha written over alpha FF", kAllFF, 8, false},
        {"GEQUAL 80 RGB_ONLY, some pixels passing", kRgbOnly, 8, false},
        {"two batches", kTwoBatches, 16, false},
        {"another target to memory between", kOtherToMemory, 8, false},
        {"a draw reading the alpha (Ad) between", kReader, 0, false},
        {"the overwrite over half the picture", kHalf, 0, false},
        {"a coloured vertex", kColoured, 0, false},
        {"a read-back between", kSubmit, 0, false},
        {"the overwrite writing B and A", kBA, 0, false},
        {"no overwrite", kNone, 0, false},
        {"the target itself to memory between", kSameToMemory, 0, false},
        {"the reader with a wrong skip forced (must show)", kForced, 8, true},
        // THE SHUFFLE CHAINS on, in the draws' pass (input usage): no self steps (taken); A into G and G into A over
        // the upper half as one chain before the overwrite (the alpha read into G: not taken); the same forced.
        {"chains on, in the pass, no self steps", kChainControl, 8, false},
        {"a chain A into G, G into A between (in the pass)", kChain, 0, false},
        {"the chain with a wrong skip forced (must show)", kChainForced, 8, true},
        // The scissor's left edge -1 (the renderer's interface is signed; the draw clamps it to 0), the overwrite
        // beginning further right: the left strip's alpha not overwritten - not taken.
        {"scissor x0 -1, the overwrite from the 16-bit view's x 136", kScissorLeft, 0, false},
    };
    std::uint64_t chains_in_pass = 0;
    const std::uint32_t scales[2] = {2048, 5120};
    std::uint32_t area = 0;
    const int failures_before = g_failures;
    int taken_cases = 0;
    for (const Case& c : cases)
        for (std::uint32_t q : scales) {
            std::vector<std::uint32_t> colour[2], depth[2];
            std::uint64_t skipped[2] = {}, noted[2] = {};
            for (int on = 0; on < 2; ++on) {
                const std::uint32_t fbp = 0x100 + (area % 2) * 0x80, zbp = fbp + 0x40;     // (pages, within 512)
                ++area;
                renderer.SetScale(ps2gpu::GsScale{4096, 4096});
                renderer.SetScale(ps2gpu::GsScale{q, q});
                ps2gpu::SetShuffleDrawsForTests(1);
                const bool chain_case = c.kind == kChainControl || c.kind == kChain || c.kind == kChainForced;
                if (chain_case) {
                    ps2gpu::SetShuffleInPassForTests(1);
                    ps2gpu::SetTargetStorageForTests(0);
                    ps2gpu::SetTargetUsageForTests(2);          // input (a snapshot where the device lacks it)
                }
                std::uint64_t chain_in_pass_at = 0;
                ps2gpu::SetShuffleChainForTests(chain_case ? 1 : 0, &chain_in_pass_at);
                std::uint64_t noted_at = 0;
                const std::uint64_t at = ps2gpu::SetBlackAlphaSkipForTests(
                    on == 0 ? 0 : (c.kind == kForced || c.kind == kChainForced) ? 2 : 1, &noted_at);
                ps2gpu::GsDrawState fs;     // the picture: every channel and Z varying (ZTST ALWAYS)
                fs.fbp = fbp;
                fs.fbw = kFbw;
                fs.width = kW;
                fs.height = kH;
                fs.scissor_x1 = kW - 1;
                fs.scissor_y1 = kH - 1;
                fs.depth = true;
                fs.zbp = zbp;
                fs.ztst = 1;
                const std::uint8_t a0 = c.kind == kAllFF ? 0xFF : 0x05, a1 = c.kind == kAllFF ? 0xFF : 0xFE;
                const float W = float(kW), H = float(kH);
                const ps2gpu::GsVertex f[6] = {
                    {0, 0, 0x123456, 0x10, 0xF0, 0x37, a0, 0, 0, 1}, {W, 0, 0xABCDEF, 0xE3, 0x21, 0x90, a1, 0, 0, 1},
                    {0, H, 0x00FFFF, 0x7A, 0x66, 0x01, 0x80, 0, 0, 1}, {W, 0, 0xABCDEF, 0xE3, 0x21, 0x90, a1, 0, 0, 1},
                    {W, H, 0x7F0001, 0x02, 0xB5, 0xEE, 0x3C, 0, 0, 1}, {0, H, 0x00FFFF, 0x7A, 0x66, 0x01, 0x80, 0, 0, 1}};
                renderer.DrawTriangles(fs, f, 6);
                if (c.kind == kOtherToMemory) {
                    ps2gpu::GsDrawState other = fs;
                    other.fbp = fbp + 0x20;
                    other.depth = false;
                    renderer.DrawTriangles(other, f, 6);
                }
                // The particles: RGB 0, Av 60, the texture's alpha 128-200 - As 60-93 written (FRAME's mask 0).
                ps2gpu::GsDrawState ps = fs;
                ps.ztst = 2;
                ps.depth_write = false;
                ps.textured = true;
                ps.texture = kTex;
                ps.tfx = ps2gpu::TextureFunction::Modulate;
                ps.tcc = true;
                ps.bilinear = true;
                ps.wms = ps.wmt = 1;
                ps.tw = ps.th = 16;
                ps.blend = true;
                ps.a = ps2gpu::BlendColour::Source;
                ps.b = ps2gpu::BlendColour::Zero;
                ps.c = ps2gpu::BlendAlpha::Source;
                ps.d = ps2gpu::BlendColour::Dest;
                ps.tex_alpha_lo = 128;
                ps.tex_alpha_hi = 200;
                ps.tex_alpha_direct = true;
                ps.fbmsk = 0;
                if (c.kind == kRgbOnly) ps.alpha_test = true, ps.atst = 5, ps.aref = 80, ps.afail = 3;
                if (c.kind == kScissorLeft) ps.scissor_x0 = -1;
                auto particles = [&](const ps2gpu::GsDrawState& st, float dx) {
                    std::vector<ps2gpu::GsVertex> v;
                    for (int n = 0; n < 8; ++n) {
                        const float x0 = dx + float((n * 41) % 300), y0 = float((n * 17) % 40) - 4.0f;
                        ps2gpu::GsVertex t[3] = {{x0, y0, 0xFFFFFF, 0, 0, 0, 60, 0.05f, 0.05f, 1},
                                                 {x0 + 52, y0 + 6, 0xFFFFFF, 0, 0, 0, 60, 0.95f, 0.30f, 1},
                                                 {x0 + 14, y0 + 44, 0xFFFFFF, 0, 0, 0, 60, 0.20f, 0.95f, 1}};
                        if (c.kind == kColoured && n == 3) t[1].r = 1;
                        for (const auto& p : t) v.push_back(p);
                    }
                    renderer.DrawTriangles(st, v.data(), v.size());
                };
                particles(ps, 0);
                if (c.kind == kTwoBatches) {
                    ps2gpu::GsDrawState ps2 = ps;
                    ps2.scissor_x1 = kW - 9;        // (another scissor: a batch of its own)
                    particles(ps2, 30);
                }
                if (c.kind == kReader || c.kind == kForced) {
                    // RGB = Cs * Ad + Cd over the particles: the alpha they wrote goes into the colour.
                    ps2gpu::GsDrawState rd = fs;
                    rd.depth = false;
                    rd.blend = true;
                    rd.a = ps2gpu::BlendColour::Source;
                    rd.b = ps2gpu::BlendColour::Zero;
                    rd.c = ps2gpu::BlendAlpha::Dest;
                    rd.d = ps2gpu::BlendColour::Dest;
                    rd.fbmsk = 0xFF000000u;
                    const ps2gpu::GsVertex r[6] = {
                        {0, 0, 0, 0x30, 0x20, 0x10, 0x80, 0, 0, 1}, {W, 0, 0, 0x30, 0x20, 0x10, 0x80, 0, 0, 1},
                        {0, H, 0, 0x30, 0x20, 0x10, 0x80, 0, 0, 1}, {W, 0, 0, 0x30, 0x20, 0x10, 0x80, 0, 0, 1},
                        {W, H, 0, 0x30, 0x20, 0x10, 0x80, 0, 0, 1}, {0, H, 0, 0x30, 0x20, 0x10, 0x80, 0, 0, 1}};
                    renderer.DrawTriangles(rd, r, 6);
                }
                if (c.kind == kOtherToMemory || c.kind == kSameToMemory) {
                    // A target's pixels written to local memory (TargetToMemory): another picture's, or this one's.
                    // (The other picture drawn before the particles: made then - making a target is no safe Record.)
                    const std::uint32_t which = c.kind == kSameToMemory ? fbp : fbp + 0x20;
                    renderer.TargetToMemory(which, kFbw, 0, kW, kH, 0, 0);
                }
                if (c.kind == kChain || c.kind == kChainForced) {
                    // A into G, then G into A: self moves through the CT16 view over its upper 64 rows (the 32-bit
                    // picture's upper half - not the overwrite's rectangle, so not in its chain), one chain.
                    auto self = [&](std::int32_t du, std::int32_t from, std::uint32_t write16) {
                        ps2gpu::GsShuffle s;
                        s.fbp = fbp;
                        s.fbw = kFbw;
                        s.view_fbp = fbp;
                        s.view_psm = 0x02;
                        s.y0 = 0;
                        s.y1 = kH;
                        s.tbp = fbp * 32;
                        s.tbw = kFbw;
                        s.tex_psm = 0x02;
                        s.write16 = write16;
                        s.ta0 = 0x00;
                        s.ta1 = 0x80;
                        s.src_kind = 1;
                        s.img_fbp = fbp;
                        s.img_fbw = kFbw;
                        s.img_psm = 0x00;
                        s.img_width = kW;
                        s.img_height = kH;
                        s.du = du;
                        for (std::int32_t x = from; x + 8 <= std::int32_t(kW); x += 16) {
                            s.x0 = x;
                            s.x1 = x + 8;
                            renderer.ChannelShuffle(s);
                        }
                    };
                    self(8, 0, 0xFF00);         // A (the high halves' high bytes) into G (the low halves' high bytes)
                    self(-8, 8, 0xFF00);        // G into A
                }
                if (c.kind == kSubmit) {
                    std::vector<std::uint32_t> mid;
                    std::uint32_t w = 0, h = 0;
                    renderer.ReadTargetFull(fbp, kFbw, 0, &mid, &w, &h);
                }
                if (c.kind != kNone) {
                    // The overwrite: the depth's Z16 view's low halves into the words' high halves, A alone (B too).
                    ps2gpu::GsShuffle s;
                    s.fbp = fbp;
                    s.fbw = kFbw;
                    s.view_fbp = fbp;
                    s.view_psm = 0x02;
                    s.y0 = 0;
                    s.y1 = 2 * kH;
                    s.tbp = zbp * 32;
                    s.tbw = kFbw;
                    s.tex_psm = 0x32;
                    s.write16 = c.kind == kBA ? 0xFFFFu : 0xFF00u;
                    s.ta0 = 0x00;
                    s.ta1 = 0x80;
                    s.src_kind = 3;
                    s.zbp = zbp;
                    s.zwidth = kW;
                    s.zheight = kH;
                    s.img_fbp = zbp;
                    s.img_fbw = kFbw;
                    s.img_psm = 0x31;
                    s.img_width = kW;
                    s.img_height = kH;
                    s.du = -8;
                    const std::int32_t end = c.kind == kHalf ? std::int32_t(kW / 2) : std::int32_t(kW);
                    for (std::int32_t x = c.kind == kScissorLeft ? 136 : 8; x + 8 <= end; x += 16) {
                        s.x0 = x;
                        s.x1 = x + 8;
                        renderer.ChannelShuffle(s);
                    }
                }
                std::uint32_t w = 0, h = 0;
                if (!renderer.ReadTargetFull(fbp, kFbw, 0, &colour[on], &w, &h)) colour[on].clear();
                ps2gpu::SetDepthReadFullForTests(true);
                if (!renderer.ReadDepth(zbp, kW, kH, &depth[on])) depth[on].clear();
                ps2gpu::SetDepthReadFullForTests(false);
                std::uint64_t noted_now = 0;
                skipped[on] = ps2gpu::SetBlackAlphaSkipForTests(-1, &noted_now) - at;
                noted[on] = noted_now - noted_at;
                std::uint64_t chain_in_pass_now = 0;
                ps2gpu::SetShuffleChainForTests(-1, &chain_in_pass_now);
                if (c.kind == kChain) chains_in_pass += chain_in_pass_now - chain_in_pass_at;
                ps2gpu::SetShuffleDrawsForTests(-1);
                if (chain_case) {
                    ps2gpu::SetShuffleInPassForTests(-1);
                    ps2gpu::SetTargetUsageForTests(-2);
                    ps2gpu::SetTargetStorageForTests(-1);
                }
            }
            char what[260];
            std::snprintf(what, sizeof what, "black alpha skip: %s at %u/1024 - every image pixel's colour and alpha "
                          "after the overwrite %s off and on", c.name, q, c.differs ? "DIFFERENT" : "the same");
            Check(!colour[0].empty() && !colour[1].empty() && (colour[0] != colour[1]) == c.differs, what);
            std::snprintf(what, sizeof what, "black alpha skip: %s at %u/1024 - every depth image pixel's D32 bits the "
                          "same", c.name, q);
            Check(!depth[0].empty() && depth[0] == depth[1], what);
            std::snprintf(what, sizeof what, "black alpha skip: %s at %u/1024 - %d triangles left out (off %llu, on "
                          "%llu; noted on %llu)", c.name, q, c.skipped, (unsigned long long)skipped[0],
                          (unsigned long long)skipped[1], (unsigned long long)noted[1]);
            Check(skipped[0] == 0 && noted[0] == 0 && skipped[1] == std::uint64_t(c.skipped), what);
            if (skipped[1] && !c.differs) ++taken_cases;
        }
    renderer.SetScale(ps2gpu::GsScale{});
    ps2gpu::SetBlackAlphaSkipForTests(-1);
    if (ps2gpu::HasLocalReadForTests())
        Check(chains_in_pass > 0, "black alpha skip: the chain case's A into G, G into A drawn as a chain in the pass");
    else
        std::printf("black alpha skip: no local read on this device - the chain in the pass NOT covered\n");
    std::printf("black alpha skip: %zu cases x 2 scales, %d with triangles left out, %llu chains in the pass (chain "
                "case), %d checks failed\n", cases.size(), taken_cases, (unsigned long long)chains_in_pass,
                g_failures - failures_before);
}

}  // namespace

int main() {
    PresentInputsCompared();            // (no GPU needed)
    std::string error;
    auto gpu = ps2gpu::CreateGpu(&error);
    if (!gpu) {
        std::printf("no GPU: %s (skipped)\n", error.c_str());
        return g_failures ? EXIT_FAILURE : 0;      // (the checks without a GPU still count)
    }
    auto renderer = ps2gpu::CreateGsRenderer(*gpu, &error);
    if (!renderer) {
        std::printf("FAIL: renderer: %s\n", error.c_str());
        return 1;
    }
    Untextured(*renderer);
    Textured(*renderer);
    Blended(*renderer);
    AlphaTested(*renderer);
    DepthTested(*renderer);
    Fogged(*renderer);
    Masked(*renderer);
    AlphaFailWrites(*renderer);
    DestinationAlphaTested(*renderer);
    PerPixelBlending(*renderer);
    Addressed(*renderer);
    RenderToTexture(*renderer);
    TargetFromMemory(*renderer);
    PartlyMaskedChannels(*renderer);
    SameStateHint(*renderer);
    DisplayedSerials(*renderer);
    ShuffleDraws(*renderer);                // (last: it changes the scale, and back)
    StorageLessTargets(*renderer);          // (the same)
    ZopRowsInPass(*renderer);               // (the same)
    Copy11(*renderer);                      // (the same)
    ZopOwnSame(*renderer);                  // (the same)
    ZopPairSame(*renderer);
    AlphaZeroSkip(*renderer);               // (the same)
    BlackAddSkip(*renderer);                // (the same)
    BlackAlphaSkip(*renderer);              // (the same)
    if (g_failures) std::printf("gpu renderer tests: %d failed\n", g_failures);
    else std::printf("gpu renderer tests: all passed (%s)\n", gpu->Describe().c_str());
    return g_failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
