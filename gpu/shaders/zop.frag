#version 450
#extension GL_GOOGLE_include_directive : require
// A Z24 depth buffer's bytes changed in place as a colour draw through its CT24 view would change them
// (GsRenderer::PointwiseDepth): one blend of a constant source over every byte - where the batch covers whole pages of
// that view, the result is the same whichever layout holds the bytes. God of War II takes its depth buffer through a
// CT24 view and back twice a picture for this (Z -> C, strips of Cs - Cd, C -> Z: three full-size passes each trip).
// Drawn over the depth buffer (date.vert's triangle), its depth before sampled from a copy (set 0).
//
// At an internal resolution each image pixel takes the depth the round trip would have given it: the view's image
// pixel zload.frag would read for it (C -> Z), and the depth's image pixel zconvert.comp filled that view pixel from
// (Z -> C) - not always its own where a GS pixel's square is not the same size in both layouts (a fractional scale:
// P1 12-04, 5x 0/63 with the image pixel's own, ~8 k pixels a picture).

layout(set = 0, binding = 0) uniform sampler2D depth;      // Z / 2^32, as before this pass
#ifdef ZOP_TABLE
// The mapping below worked out once (zop_table.comp): each image pixel's source x | y << 16, ~0 left as it was.
layout(set = 1, binding = 0, r32ui) uniform readonly uimage2D table;
#endif
#ifdef ZOP_CHECK
// ZOP PAIR's check (zop_pair.vert): this pair's flag, set where a pixel left on its own would not come back the same.
layout(set = 1, binding = 0) buffer Flags { uint flag[]; } flags;
#endif

layout(push_constant) uniform Params {
    uint ops;       // the blend's A (bits 0-1), B (2-3), D (6-7): 0 Cs, 1 Cd, 2 zero; bit 8 COLCLAMP
    uint cs;        // the source's RGB (low three bytes)
    uint bp, bw;    // the depth buffer's base (blocks) and FBW - its CT24 view's the same
    uint w, h;      // its size in GS pixels - the view's the same
    uint scale_x, scale_y;      // the internal resolution (scale.glsl)
    // The image rows [row0, row1) the batch changes; every other row drawn as it was (PointwiseDepth's
    // PS2HOST_GPU_ZOP_ROWS_IN_PASS: the rows a ping-pong's copy brought across before, in this pass).
    uint row0, row1;
#ifdef ZOP_CHECK
    uint slot;      // this pair's flag
#endif
} p;

#include "scale.glsl"
#include "zviews.glsl"

uint Pick(uint sel, uint cs, uint cd) { return sel == 0u ? cs : sel == 1u ? cd : 0u; }

#if defined(ZOP_OWN)
// One axis of ZOP_OWN's source (main below): image coordinate i, whole scale k, the buffer's full size n in GS pixels,
// the Z24 <-> CT24 offset b (32 across, 16 down).
uint OwnAxis(uint i, uint k, uint n, uint b) {
    const uint h = k / 2u, c = (n - b) * k;
    return i < h ? h : (i >= c && i < c + h) ? c - 1u : i;
}
#endif

void main() {
    const uvec2 i = uvec2(gl_FragCoord.xy);
    if (i.y < p.row0 || i.y >= p.row1) {
        // (A row the batch leaves: its depth as it was - the same bits a depth copy would bring, D32_SFLOAT both.)
        gl_FragDepth = texelFetch(depth, ivec2(i), 0).r;
        return;
    }
#if defined(ZOP_OWN)
    // (A whole scale k (2-5) over a buffer of whole pages: the round trip lands every image pixel on itself but for
    // two strips an axis (P 2026-12-18, corrected - the first ZOP OWN took the pixel's own everywhere: wrong at the
    // edges, e.g. 512 x 512 at 5x (2400, 82) reads (2399, 82)). Block XOR 24 swaps X bit 5 and Y bit 4 within a page
    // and back; each local sample interval is k pixels wide. The first h = floor(k / 2) pixels fall onto sample h; in
    // the GS column / row that maps onto the other view's last element, c = (N - B) k with N the FULL buffer size and
    // B = 32 across, 16 down, the h pixels from c on are clamped to c - 1. PointwiseDepth checks the layout; the
    // table's own mapping (zop_table.comp) checked against this: 32 cases, 32,060,928 positions, 0 apart.)
    const ivec2 at_depth = ivec2(OwnAxis(i.x, p.scale_x / 1024u, p.w, 32u), OwnAxis(i.y, p.scale_y / 1024u, p.h, 16u));
#elif defined(ZOP_TABLE)
    const uint entry = imageLoad(table, ivec2(i)).r;
    if (entry == 0xFFFFFFFFu) {
        gl_FragDepth = texelFetch(depth, ivec2(i), 0).r;
        return;
    }
    const ivec2 at_depth = ivec2(int(entry & 0xFFFFu), int(entry >> 16u));
#else
    const uvec2 q = uvec2(max(p.scale_x, 1024u), max(p.scale_y, 1024u));
    const ivec2 size = textureSize(depth, 0);
    const uvec2 limit = uvec2(p.w, p.h);
    // C -> Z (zload.frag): the view's image pixel for this one.
    const uvec2 pixel = ScaleBack(i, q);
    uvec2 sub, span;
    ScaleCore(i, pixel, q, sub, span);
    const uvec2 v = PixelOf(WordOf(p.bp, p.bw, PSMZ24, pixel), p.bp, p.bw, 0x01u);
    ivec2 at_view;
    if (!SquareAt(v, sub, span, q, limit, size, at_view)) {
        // (zload.frag leaves it alone: the depth as it was.)
        gl_FragDepth = texelFetch(depth, ivec2(i), 0).r;
        return;
    }
    // Z -> C (zconvert.comp): the depth's image pixel that view pixel was filled from.
    const uvec2 view_pixel = ScaleBack(uvec2(at_view), q);
    uvec2 sub2, span2;
    ScaleCore(uvec2(at_view), view_pixel, q, sub2, span2);
    const uvec2 s = PixelOf(WordOf(p.bp, p.bw, 0x01u, view_pixel), p.bp, p.bw, PSMZ24);
    ivec2 at_depth;
    if (!SquareAt(s, sub2, span2, q, limit, size, at_depth)) at_depth = ivec2(i);
#endif
    const float d = texelFetch(depth, at_depth, 0).r;
    const uint z = d >= 1.0 ? 0xFFFFFFFFu : uint(d * 4294967296.0);
#ifdef ZOP_CHECK
    // (A pixel on its own: the pair's second keeps its depth as it is - only where the 24 bits this pass keeps give
    // the same D32 bits back, as the second's float(z24) / 2^32 would write. Not so - a fraction below the 24 bits,
    // 1.0, below 0 or not a number: the flag, and the second draws the whole image.)
    if (at_depth == ivec2(i) &&
        (!(d >= 0.0) || floatBitsToUint(float(z & 0xFFFFFFu) * (1.0 / 4294967296.0)) != floatBitsToUint(d)))
        atomicOr(flags.flag[p.slot], 1u);   // (many pixels, one word: only where it fails)
#endif
    uint result = 0u;
    for (uint k = 0u; k < 3u; ++k) {
        const uint cd = (z >> (8u * k)) & 0xFFu, cs = (p.cs >> (8u * k)) & 0xFFu;
        // (A - B) * FIX 0x80 >> 7 + D: (A - B) + D, then COLCLAMP's clamp or the low byte.
        int r = int(Pick(p.ops & 3u, cs, cd)) - int(Pick((p.ops >> 2) & 3u, cs, cd)) +
                int(Pick((p.ops >> 6) & 3u, cs, cd));
        r = (p.ops & 256u) != 0u ? clamp(r, 0, 255) : (r & 255);
        result |= uint(r) << (8u * k);
    }
    gl_FragDepth = float(result) * (1.0 / 4294967296.0);
}
