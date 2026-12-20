/*
 * What is on the screen now, as the port's hooks report it (consolidation C / Z13): ZOE's and God of War II's ports
 * each kept "seen within the last N blanks / game steps" trackers by hand - a 3D object drawn, the HUD drawn, a menu
 * frame, a movie picture, an in-engine scene (ZOE overrides.cpp Object3d / Shows3d / SelectAllowed / TitleActive,
 * God of War II options_page.h MenuMovieSeen / GameplayHud / EngineScene, HudRanRecently). The registry only keeps
 * what is reported and answers from it; finding the state (which draw is 3D, which is the HUD) stays in the ports'
 * hooks.
 *
 * Time is LastVblankNs's (one blank: 16683334 ns at 59.94 Hz); a port may also give its game's own step counter with
 * a mark, so a hitch or a load (blanks passing, the game not stepping) is not taken for a change of screen - ZOE's
 * 3D sign. Any thread.
 */

#ifndef PS2HOST_SCENE_STATE_H
#define PS2HOST_SCENE_STATE_H

#include <atomic>
#include <cstdint>

namespace ps2host::scene {

enum Mark : int {
    k3d = 0,          // a 3D draw of the game's world
    kHud,             // the gameplay HUD drawn / updated
    kMenu,            // a menu screen ran this frame (the game's or ours)
    kMovie,           // a movie picture handed to the game (the toolkit's decoder marks it: NoteMoviePicture)
    kEngineScene,     // an in-engine scene plays
    kPortFirst,       // a port's own marks from here (kPortFirst + n, below kMarks)
    kMarks = 16,
};

constexpr std::uint64_t kBlankNs = 16683334u;

/* The registry itself, on a given clock (the tests'; the free functions below use the toolkit's one). */
class Registry {
public:
    /* `step` the game's own step counter (0 none). */
    void Note(int mark, std::uint64_t now_ns, std::uint32_t step = 0);
    /* When last marked (0 never - or marked at clock 0: SeenWithin tells them apart). */
    std::uint64_t LastNs(int mark) const;
    /* Marked within the last `blanks` blanks of `now_ns` (never: false). */
    bool SeenWithin(int mark, unsigned blanks, std::uint64_t now_ns) const;
    /* Marked within the last `steps` of the game's step counter, `step` being now (a mark without a step: false). */
    bool StepsWithin(int mark, unsigned steps, std::uint32_t step) const;
    void Clear();

private:
    std::atomic<std::uint64_t> ns_[kMarks] = {};
    std::atomic<std::uint64_t> step_[kMarks] = {};   // the step + 1 (0: no step given)
};

/* The toolkit's registry (LastVblankNs's clock). */
void Note(int mark, std::uint32_t step = 0);
std::uint64_t LastNs(int mark);
bool SeenWithin(int mark, unsigned blanks);
bool StepsWithin(int mark, unsigned steps, std::uint32_t step);

/* The answers both ports asked for, from the marks:
   MoviePlaying: a movie picture within `tail` blanks (ZOE 10).
   InGameplay: the 3D world and the HUD within `blanks`, no movie (ZOE's SELECT; God of War II's HUD EDGES).
   In2dScreen: no 3D within `blanks` (title, menus on black - their pieces placed about the centre). */
bool MoviePlaying(unsigned tail = 10);
bool InGameplay(unsigned blanks = 10);
bool In2dScreen(unsigned blanks = 30);

}  // namespace ps2host::scene

#endif
