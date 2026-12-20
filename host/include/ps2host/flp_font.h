#ifndef PS2HOST_FLP_FONT_H
#define PS2HOST_FLP_FONT_H

/* A game's menu lettering for a port's own pages, read from the player's disc (the rule 2026-11-21: a port's menus
   look like its game's) - the FLP movie player's fonts (God of War, God of War II: flp_menu.h). From God of War II's
   port (menu_font.cpp, 2026-11/12), the game-independent part, for God of War's (P, 2026-12-14).

   An FLP font draws its glyphs as textured quads from one PSMT4 atlas (white, a 16-step alpha CLUT): per glyph a
   mesh part (its UVs in atlas pixels x 16 and its corners' positions) and an advance, and a char -> glyph table
   (flags 1: 256 entries by Latin-1; else one Unicode code per glyph). What a port gives: where the atlas, CLUT, mesh
   and FLP are in a WAD (and their hashes: a release that differs gets the engine's lettering), its colours and the
   numbers measured on its screens (FontStyle). */

#include <ps2host/prompts.h>
#include <ps2host/run.h>
#include <ps2host/sm_container.h>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ps2host {
namespace flp {

/* The Santa Monica container (GODOFWAR.TOC naming the files in PART1.PAK / PART2.PAK): its two table layouts are
   sm_container.h's - God of War II's (the default) and God of War's (ContainerLayout::GodOfWar()). (Until C.3,
   2026-12-14, God of War's was read as {name[16], size, sector} - its part ignored, a PART2 file read from PART1 -
   and God of War II's +28 as a part where it is the copies' count; both fixed by the one walk.)
   PART2's start: its PAK on the disc where the image lists it, else `part2_lsn` (God of War II's layer 1, as SMPD
   maps it: 2,081,163 on the EU disc - the port's own number), else only PART1's copies are read. */
struct ContainerLayout {
    const char* toc = "GODOFWAR.TOC";
    const char* pak = "PART1.PAK";
    const char* pak2 = "PART2.PAK";
    smc::Layout layout = smc::Layout::kGodOfWarII;
    std::uint32_t part2_lsn = 0;
    static ContainerLayout GodOfWar() {
        ContainerLayout l;
        l.layout = smc::Layout::kGodOfWar;
        return l;
    }
};

/* A file of the container: its bytes from `from` to `to` (file offsets), read whole sectors from its first copy on
   a part whose start is known (PART1's first); `*at` indexes them by file offset. False (a log line) when the disc
   has no such file or it is shorter. */
bool ReadContainerFile(const char* name, std::uint32_t from, std::uint32_t to, std::vector<std::uint8_t>* part,
                       const std::uint8_t** at, const ContainerLayout& layout = ContainerLayout());

/* Where a font's parts are in a WAD (offsets) and the FNV-1a of [atlas_at, mesh_at + mesh_size) and of the FLP.
   The atlas as uploaded (linear): 4 bits a texel (PSMT4, a 16-entry CLUT: God of War II) or 8 (PSMT8, 256 entries
   in the GS's CSM1 order - God of War's textures are 8-bit, P2 2026-12-14); its alpha the CLUT's, doubled. */
struct FontSource {
    const char* wad = nullptr;
    std::uint32_t atlas_at = 0, clut_at = 0, mesh_at = 0, mesh_size = 0, flp_at = 0, flp_size = 0;
    std::uint32_t atlas_mesh_hash = 0, flp_hash = 0;
    int bits = 4;                       // 4 or 8
    int atlas_width = 256, atlas_height = 256;
    ContainerLayout container;
};

/* A letter the font lacks drawn as another (God of War II's Russian font writes А В Е ... with the Latin glyphs). */
struct Fold {
    std::uint32_t from, to;
};

/* The numbers measured on a game's screens (God of War II's as defaults). */
struct FontStyle {
    float advance_scale = 0.0222f / 0.75f;  // atlas pixels per advance unit
    float units_per_pixel = 33.0f;          // the mesh's position units per atlas pixel (the reference for advances)
    float atlas_to_frame_x = 0.75f;         // atlas pixels -> the frame's (512 wide)
    float frame_width = 512.0f, frame_lines = 512.0f;
    int small_top = 15;                     // the small letters' top above the baseline, atlas pixels
    int above = 10, rows = 42;              // a line's mask: rows from `above` over the small letters' top
    float shadow_x = 1.8f, shadow_y = 2.5f; // the game's shadow, frame pixels (0, 0: none)
    std::uint32_t shadow_colour = 0x06080C;
    float fallback_height = 19.0f;          // the engine's lettering's height without the font, frame pixels
    std::vector<Fold> folds;
};

/* A loaded font and the drawing in it. Without a font (not loaded, or another release) Text gives the engine's
   lettering in the same places and colours. */
class MenuFont {
public:
    bool Load(const FontSource& source, const FontStyle& style);
    bool Loaded() const { return loaded_; }
    const FontStyle& Style() const { return style_; }

    /* The 4:3 UI in a wide picture: `squeeze` (16:9: 0.75); centred (the default) lays out as in 4:3 and presses the
       whole layout into the middle in Show, else every letter is squeezed in place. */
    void SetSqueeze(float squeeze, bool centred = true);
    float Squeeze() const { return squeeze_; }

    /* A line: `x` its left edge (its right edge with `right`), `y` the small letters' top, in frame pixels; `scale`
       1 = the font's size. The shadow, then the letters. */
    void Text(std::vector<GameText>& out, const std::string& utf8, float x, float y, std::uint32_t colour,
              bool right = false, float scale = 1.0f) const;
    float Width(const std::string& utf8, float scale = 1.0f) const;
    bool Covers(const std::string& utf8) const;   // every letter in the font (true without one)

    /* A DualShock 2 face button (0x4000 cross, 0x1000 triangle, 0x8000 square, else circle): a dark disc, the symbol
       in its colour - or the bound key's icon with keyboard and mouse (prompts::IconFor). Its middle at x, y. */
    void Button(std::vector<GameText>& out, unsigned button, float x, float y, float size) const;
    void Icon(std::vector<GameText>& out, const prompts::Icon& icon, float x, float y, float size) const;
    /* "<button> = <word>" pairs centred on the line whose small letters' top is `y` (0.75 of the font's size).
       (A known overlap, kept on purpose - C.3, P 2026-12-14: menu_draw.h's ButtonSign / Legend draw the same kind of
       legend for ports whose lettering is not an FLP font; the two draw their discs and words by different paths, so
       one replacing the other needs a pixel compare on both ports first.) */
    void Legend(std::vector<GameText>& out, const std::vector<std::pair<unsigned, std::string>>& items, float y,
                std::uint32_t colour) const;

    /* The texts to the engine (SetGameTexts), pressed into the middle where SetSqueeze centred them. */
    void Show(std::vector<GameText> texts) const;

private:
    struct Glyph {
        int x0 = 0, y0 = 0, x1 = 0, y1 = 0, top = 0, dx = 0;
        float advance = 0.0f;
        bool ink = false;
    };
    const Glyph* Find(std::uint32_t code) const;

    bool loaded_ = false;
    FontStyle style_;
    std::vector<std::uint8_t> alpha_;                   // atlas_w_ x atlas_h_
    int atlas_w_ = 256, atlas_h_ = 256;
    std::vector<std::pair<std::uint32_t, Glyph>> glyphs_;   // by code, sorted
    float squeeze_ = 1.0f, centre_ = 1.0f;
};

/* UTF-8 to Unicode codes (a broken sequence dropped). */
std::vector<std::uint32_t> Utf8Codes(const std::string& s);

}  // namespace flp
}  // namespace ps2host

#endif
