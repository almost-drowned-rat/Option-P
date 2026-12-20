/*
 * A 4:3 game in a wide picture (wide_picture.h).
 */

#include "ps2host/wide_picture.h"

#include <cmath>

#include "ps2host/run.h"
#include "ps2host/scene_state.h"
#include "ps2host/settings.h"

namespace ps2host::wide {

float HorizontalScale(float aspect) {
    return aspect > 4.0f / 3.0f ? (4.0f / 3.0f) / aspect : 1.0f;
}

float HorPlusZoom(float aspect) {
    return 1.0f / HorizontalScale(aspect);
}

float FovZoom(float stock_half, int extra_degrees) {
    if (extra_degrees <= 0) return 1.0f;
    return std::tan(stock_half) / std::tan(stock_half + float(extra_degrees) * 3.14159265f / 360.0f);
}

bool WideRule(bool game_wide, bool movie_showing, bool stretch_cutscenes) {
    return game_wide && (!movie_showing || stretch_cutscenes);
}

bool ShowsWide(bool game_wide, unsigned tail_blanks) {
    return WideRule(game_wide, scene::MoviePlaying(tail_blanks), SettingOn("stretch_cutscenes", false));
}

float Place(float x, Anchor anchor, float s, float frame) {
    switch (anchor) {
        case Anchor::kLeft: return s * x;
        case Anchor::kRight: return frame - s * (frame - x);
        case Anchor::kCentre:
        default: return frame * 0.5f + s * (x - frame * 0.5f);
    }
}

Zone ZoneOf(float left, float right, const Zones& z) {
    if (right - left >= z.whole * z.frame) return Zone::kWhole;
    const float centre = (left + right) * 0.5f;
    if (left < z.edge_left || (right <= z.edge_right && centre < z.centre_low)) return Zone::kLeft;
    if (right > z.edge_right || centre >= z.centre_high) return Zone::kRight;
    return Zone::kCentre;
}

}  // namespace ps2host::wide
