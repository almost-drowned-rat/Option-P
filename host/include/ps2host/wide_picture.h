/*
 * A 4:3 game in a wide picture: the maths ZOE's and God of War II's ports each wrote (consolidation C.6 - ZOE
 * overrides.cpp Factors / WideS / ZoneOffset / HudSprite / ShowsWide, God of War II overrides.cpp CameraProjection and
 * its UI centring's k, options_page.cpp's SetWidescreen rule). Pure functions; the hooks, the cameras' fields and the
 * HUD's objects stay the ports' (their addresses differ). menu::Squeeze (menu_draw.h) is Place(.., kCentre) for a
 * page's GameTexts.
 */

#ifndef PS2HOST_WIDE_PICTURE_H
#define PS2HOST_WIDE_PICTURE_H

namespace ps2host::wide {

/* S = (4/3) / aspect: how much narrower a 4:3 thing is in the wide picture (16:9 0.75, 21:9 ~0.57, 32:9 0.375);
   1 at 4:3 or narrower. ZOE's camera factor and its HUD's S, God of War II's UI k. */
float HorizontalScale(float aspect);

/* Hor+ by the camera's zoom (God of War II: a zoom of 1 widened to aspect x 0.75 for the projection's call, so the
   vertical extent stays 4:3's and the sides show more): 1 / HorizontalScale. */
float HorPlusZoom(float aspect);

/* FIELD OF VIEW's zoom out: `extra_degrees` more on a horizontal view whose stock half angle is `stock_half` (radians;
   ZOE: atan(256 / 500), 54.2 degrees whole) - tan(half) / tan(half + extra / 2), 1 at 0. Both camera axes take it. */
float FovZoom(float stock_half, int extra_degrees);

/* "The picture is wide, except while a movie plays, unless STRETCH CUTSCENES is on": ZOE's ShowsWide and God of War
   II's SetWidescreen rule (issue #4 there: the setting was never read). `game_wide` the game's own picture is the
   wide one (God of War II's wide flag; ZOE always). */
bool WideRule(bool game_wide, bool movie_showing, bool stretch_cutscenes);
/* The same with STRETCH CUTSCENES read and the movie told by the scene registry (scene::MoviePlaying, the native
   decoder's pictures): showing until `tail_blanks` blanks after the last (ZOE 10). */
bool ShowsWide(bool game_wide, unsigned tail_blanks = 10);

/* Where a 4:3 piece goes in the wide picture, narrowed by `s` (HorizontalScale) and kept to its edge or the middle:
   kLeft x' = s x, kRight x' = W - s (W - x), kCentre x' = W/2 + s (x - W/2); `frame` W the 4:3 frame's width. */
enum class Anchor { kLeft, kCentre, kRight };
float Place(float x, Anchor anchor, float s, float frame = 512.0f);

/* Which edge a HUD piece keeps to, by where it is in the 4:3 frame (ZOE's HudSprite zones, 512 wide): a piece from the
   left edge (left < edge_left) or left of the centre band stays left, one reaching the right edge (right > edge_right)
   or right of it right, else the centre - so a bar's frame, fill and name, whose centre moves as it shrinks, stay
   together. A piece nearly the whole width (>= whole x frame) is not moved at all: kWhole. */
struct Zones {
    float edge_left = 128.0f, edge_right = 384.0f;
    float centre_low = 215.0f, centre_high = 297.0f;
    float whole = 0.9f;
    float frame = 512.0f;
};
enum class Zone { kLeft, kCentre, kRight, kWhole };
Zone ZoneOf(float left, float right, const Zones& zones = Zones{});

}  // namespace ps2host::wide

#endif
