// CUTSCENE ENHANCEMENT (POST PROCESSING; God of War II, the maintainer 2026-12-13: "so ist es super"): the movies'
// baked stair steps smoothed in the decoded picture, before its colour conversion. A PS2 movie is a render without
// antialiasing, MPEG-smeared - soft steps that pattern antialiasing (SMAA, FXAA, xBR) does not find (P1's tests on
// God of War II's TRANSLATOR1DEATH.PSS). Instead each plane is smoothed ALONG its edges: the edge's direction from the
// structure tensor (Sobel gradients summed over a 5x5 Gaussian), the pixel averaged with its neighbours along that
// direction (linear taps, +-3 luma / +-2 chroma pixels), weighted by how clean the edge is (coherence) - flat areas
// and texture stay as they are. Own code (P1 2026-12-13, its shader form: build\pss\sweep2\shaders\tensor_aa.tmpl).
// Row bands on up to 4 threads (the movie's decode thread waits for them).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

#include "mpeg2_video.h"

namespace ps2host {
namespace mpeg {
namespace {

constexpr int kMaxBands = 4;

// fn(first row, end row, band) over [0, h) in bands, the last band on the calling thread.
void Bands(int h, const std::function<void(int, int, int)>& fn) {
    static const int threads = std::clamp(int(std::thread::hardware_concurrency()) / 2, 1, kMaxBands);
    if (threads == 1 || h < 64) {
        fn(0, h, 0);
        return;
    }
    std::vector<std::thread> pool;
    const int step = (h + threads - 1) / threads;
    for (int t = 0; t + 1 < threads; ++t) {
        const int a = t * step, b = std::min(h, a + step);
        if (a < b) pool.emplace_back(fn, a, b, t);
    }
    fn(std::min(h, (threads - 1) * step), h, threads - 1);
    for (auto& t : pool) t.join();
}

// Working memory kept from picture to picture (fresh megabytes each picture cost more than the arithmetic: page
// faults). SmoothEdges runs on one thread at a time - the movie's decode thread.
std::vector<float> g_band[kMaxBands][6];
std::vector<float> g_src[3];

float* Grown(std::vector<float>& v, std::size_t n) {
    if (v.size() < n) v.resize(n);
    return v.data();
}

// Planes `planes` (w x h bytes each, `count` of them) smoothed in place along the edges of `scalar` (w x h floats,
// 0..1 scale: the plane's own luma, or the chroma's distance from grey). Each band of rows does all of it on its own
// (the tensor over its rows and two more each side), so a picture starts its threads once.
void SmoothPlanes(int w, int h, const std::vector<float>& scalar, std::vector<std::uint8_t>* const* planes, int count,
                  int radius) {
    const std::size_t n = std::size_t(w) * h;
    const float* s = scalar.data();
    // The planes as floats: the taps' source (read by every band; the result goes back into the bytes).
    const float* src[3] = {};
    for (int p = 0; p < count; ++p) {
        float* f = Grown(g_src[p], n);
        const std::uint8_t* b = planes[p]->data();
        for (std::size_t i = 0; i < n; ++i) f[i] = b[i];
        src[p] = f;
    }
    float kw[8];
    float kw_sum = 1.0f;
    for (int r = 1; r <= radius; ++r) {
        kw[r] = 1.0f - float(r) / float(radius + 1);
        kw_sum += 2.0f * kw[r];
    }
    const float inv_sum = 1.0f / kw_sum;
    // The 5x5 Gaussian, exp(-(x*x + y*y) / 4.5), as two passes of exp(-t*t / 4.5).
    static const float kW0 = 1.0f, kW1 = 0.80074f, kW2 = 0.41111f;
    Bands(h, [&](int y0, int y1, int band) {
        // Rows [ya, yb): the band and the blur's two each side.
        const int ya = std::max(y0 - 2, 0), yb = std::min(y1 + 2, h), rows = yb - ya;
        const std::size_t bn = std::size_t(rows) * w;
        std::vector<float>* m = g_band[band];
        float* jxx = Grown(m[0], bn);
        float* jyy = Grown(m[1], bn);
        float* jxy = Grown(m[2], bn);
        float* txx = Grown(m[3], bn);
        float* tyy = Grown(m[4], bn);
        float* txy = Grown(m[5], bn);
        // Sobel gradients -> the tensor's three terms.
        for (int y = ya; y < yb; ++y) {
            const float* up = s + std::size_t(std::max(y - 1, 0)) * w;
            const float* mid = s + std::size_t(y) * w;
            const float* down = s + std::size_t(std::min(y + 1, h - 1)) * w;
            const std::size_t row = std::size_t(y - ya) * w;
            for (int x = 0; x < w; ++x) {
                const int l = x > 0 ? x - 1 : 0, r = x + 1 < w ? x + 1 : w - 1;
                const float gx = (up[r] + 2.0f * mid[r] + down[r]) - (up[l] + 2.0f * mid[l] + down[l]);
                const float gy = (down[l] + 2.0f * down[x] + down[r]) - (up[l] + 2.0f * up[x] + up[r]);
                jxx[row + x] = gx * gx;
                jyy[row + x] = gy * gy;
                jxy[row + x] = gx * gy;
            }
        }
        // Across into t*.
        for (int y = 0; y < rows; ++y) {
            const std::size_t row = std::size_t(y) * w;
            for (int x = 0; x < w; ++x) {
                const int a = std::max(x - 2, 0), b = std::max(x - 1, 0), d = std::min(x + 1, w - 1),
                          e = std::min(x + 2, w - 1);
                const std::size_t k = row + x;
                txx[k] = kW0 * jxx[k] + kW1 * (jxx[row + b] + jxx[row + d]) + kW2 * (jxx[row + a] + jxx[row + e]);
                tyy[k] = kW0 * jyy[k] + kW1 * (jyy[row + b] + jyy[row + d]) + kW2 * (jyy[row + a] + jyy[row + e]);
                txy[k] = kW0 * jxy[k] + kW1 * (jxy[row + b] + jxy[row + d]) + kW2 * (jxy[row + a] + jxy[row + e]);
            }
        }
        // Down (the picture's rows clamped at its edges), then each pixel of the band.
        auto band_row = [&](int y) { return std::size_t(std::clamp(y, 0, h - 1) - ya) * w; };
        for (int y = y0; y < y1; ++y) {
            const std::size_t ra = band_row(y - 2), rb = band_row(y - 1), rc = band_row(y), rd = band_row(y + 1),
                              re = band_row(y + 2);
            const bool inner_row = y > radius && y < h - radius - 1;
            for (int x = 0; x < w; ++x) {
                const float xx = kW0 * txx[rc + x] + kW1 * (txx[rb + x] + txx[rd + x]) + kW2 * (txx[ra + x] + txx[re + x]);
                const float yy = kW0 * tyy[rc + x] + kW1 * (tyy[rb + x] + tyy[rd + x]) + kW2 * (tyy[ra + x] + tyy[re + x]);
                const float xy = kW0 * txy[rc + x] + kW1 * (txy[rb + x] + txy[rd + x]) + kW2 * (txy[ra + x] + txy[re + x]);
                const float tr = xx + yy;
                if (tr < 1e-4f) continue;
                const float disc = std::sqrt((xx - yy) * (xx - yy) + 4.0f * xy * xy);
                const float coh = disc / tr;                         // 0 no direction, 1 one clean edge
                if (coh <= 0.35f) continue;
                const float e = std::min((coh - 0.35f) * 4.0f, 1.0f);
                const float weight = e * e * (3.0f - 2.0f * e);       // smoothstep(0.35, 0.60, coh)
                float nx, ny;
                if (std::fabs(xy) > 1e-6f) {
                    nx = 0.5f * (tr + disc) - yy;
                    ny = xy;
                    const float len = 1.0f / std::sqrt(nx * nx + ny * ny);
                    nx *= len;
                    ny *= len;
                } else if (xx >= yy) {
                    nx = 1.0f, ny = 0.0f;
                } else {
                    nx = 0.0f, ny = 1.0f;
                }
                const float tx = -ny, ty = nx;                       // along the edge
                const bool inner = inner_row && x > radius && x < w - radius - 1;
                const std::size_t k = std::size_t(y) * w + x;
                for (int p = 0; p < count; ++p) {
                    const float* sp = src[p];
                    auto tap = [&](float fx, float fy) {
                        if (!inner) {
                            fx = std::clamp(fx, 0.0f, float(w - 1) - 0.001f);
                            fy = std::clamp(fy, 0.0f, float(h - 1) - 0.001f);
                        }
                        const int ix = int(fx), iy = int(fy);       // (never below 0: a cut is the floor)
                        const float ax = fx - float(ix), ay = fy - float(iy);
                        const float* q = sp + std::size_t(iy) * w + ix;
                        const float top = q[0] + (q[1] - q[0]) * ax;
                        const float bottom = q[w] + (q[w + 1] - q[w]) * ax;
                        return top + (bottom - top) * ay;
                    };
                    const float here = sp[k];
                    float sum = here;
                    for (int r = 1; r <= radius; ++r)
                        sum += kw[r] * (tap(x + tx * r, y + ty * r) + tap(x - tx * r, y - ty * r));
                    const float out = here + (sum * inv_sum - here) * weight;
                    (*planes[p])[k] = std::uint8_t(std::clamp(int(out + 0.5f), 0, 255));
                }
            }
        }
    });
}

}  // namespace

void SmoothEdges(Picture* picture) {
    const int w = picture->width, h = picture->height;
    if (w < 16 || h < 16 || picture->y.size() < std::size_t(w) * h) return;
    static std::vector<float> luma, colour;
    luma.resize(std::size_t(w) * h);
    for (std::size_t i = 0; i < luma.size(); ++i) luma[i] = picture->y[i] * (1.0f / 255.0f);
    std::vector<std::uint8_t>* y_plane[1] = {&picture->y};
    SmoothPlanes(w, h, luma, y_plane, 1, 3);
    const int cw = w / 2, ch = h / 2;
    if (picture->cb.size() < std::size_t(cw) * ch || picture->cr.size() < std::size_t(cw) * ch) return;
    colour.resize(std::size_t(cw) * ch);
    for (std::size_t i = 0; i < colour.size(); ++i) {
        const float u = (picture->cb[i] - 128) * (1.0f / 255.0f), v = (picture->cr[i] - 128) * (1.0f / 255.0f);
        colour[i] = 4.0f * std::sqrt(u * u + v * v);
    }
    std::vector<std::uint8_t>* c_planes[2] = {&picture->cb, &picture->cr};
    SmoothPlanes(cw, ch, colour, c_planes, 2, 2);
}

}  // namespace mpeg
}  // namespace ps2host
