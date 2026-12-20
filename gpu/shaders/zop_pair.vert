#version 450
// ZOP PAIR (gs_renderer.cpp PointwiseDepth, P 2026-12-18): the second of two inversions of the same Z24 depth buffer
// with nothing written into either image between them, drawn into the image the first one read (its contents kept,
// LOAD) - zop.frag's ZOP_OWN on the strips its formula moves (OwnAxis: the first h = floor(k / 2) image pixels of
// each axis and the h from c = (N - B) k on), the pixel's own everywhere else being the depth as it was there. The
// first pass checked that for every pixel it left on its own (zop.frag's ZOP_CHECK): where the 24 bits it keeps do
// not give the same D32 bits back, its flag set - then the whole image too (the first triangle), as before.
// Vertices 0-2: the whole image (only with the flag); 3-26: the four strips, two triangles each.

layout(set = 1, binding = 0) readonly buffer Flags { uint flag[]; } flags;
layout(push_constant) uniform Pair {
    layout(offset = 40) uint slot;      // this pair's flag
    uint pw, ph;                        // the image's size in its pixels
    uint h, cx, cy;                     // the strips: [0, h) and [cx, cx + h) across, [0, h) and [cy, cy + h) down
} p;

void main() {
    const uint v = uint(gl_VertexIndex);
    if (v < 3u) {
        // (Without the flag all three at one point: no pixel.)
        const vec2 corner = flags.flag[p.slot] != 0u ? vec2(float((v << 1) & 2u), float(v & 2u)) : vec2(0.0);
        gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
        return;
    }
    const uint r = (v - 3u) / 6u, c = (v - 3u) % 6u;
    const vec2 size = vec2(float(p.pw), float(p.ph));
    vec2 lo = vec2(0.0), hi = size;
    if (r == 0u) hi.x = float(p.h);
    else if (r == 1u) { lo.x = float(p.cx); hi.x = float(p.cx + p.h); }
    else if (r == 2u) hi.y = float(p.h);
    else { lo.y = float(p.cy); hi.y = float(p.cy + p.h); }
    // (Two triangles: corners (0,0) (1,0) (0,1), (1,0) (1,1) (0,1).)
    const vec2 t = vec2(c == 1u || c == 3u || c == 4u ? 1.0 : 0.0, c == 2u || c == 4u || c == 5u ? 1.0 : 0.0);
    gl_Position = vec4(mix(lo, hi, t) / size * 2.0 - 1.0, 0.0, 1.0);
}
