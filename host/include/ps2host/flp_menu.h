#ifndef PS2HOST_FLP_MENU_H
#define PS2HOST_FLP_MENU_H

/* The game-independent part of a port's menu work on an FLP movie player (Sony Santa Monica's: God of War, God of War
   II - the same player by pattern, P2 2026-12-14): the movies as loaded in guest memory, their string pool and
   keyframes, and the game's own set-variable and label-to-frame calls. Taken out of God of War II's port
   (options_page.cpp, 2026-11/12) for God of War's (P, 2026-12-14). What stays in a port: which movie, which rows and
   variables, its pages' logic - the addresses and names come in here as parameters.

   The FLP format (as loaded: the WAD's bytes with their pointer slots filled): a header (magic 0x1B; +4 = its own
   address + 0x5C), counts at +0x38..+0x56, the string pool's size at +0x58, then graphics handles, meshes, fonts,
   static labels, dynamic labels, sprite timelines and the root timeline, colours and the pool (gow2 FINDINGS).
   God of War's form has the same sections, but a 0x60 header of count / pointer pairs (magic 0x21, its graphics at
   +0x60; flp_menu.cpp WalkPaired) - both walk into the same Movie. */

#include <ps2rt/lifted.h>
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ps2host {
namespace flp {

using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

/* One keyframe: where it is in guest memory (its colour field at +6) and its own colour index. */
struct Key {
    u32 at = 0;
    u16 colour = 0;
    std::string name;           // its name from the pool ("" if none)
};

/* A timeline's elements, each a list of keyframes. Sprites first (index = the sprite's number), the root last. */
using Timeline = std::vector<std::vector<Key>>;

struct Movie {
    u32 base = 0;               // the header
    u32 pool = 0, pool_size = 0;
    u16 transparent = 0xFFFF;   // the colour index of (256, 256, 256, 0): a keyframe set to it is not drawn
    u32 graphics = 0;           // the graphics handle table (4 bytes each: kind u16, index u16; kind 7 = a sprite)
    u32 graphic_count = 0;
    std::vector<Timeline> timelines;    // sprites 0..n-1, then the root
};

/* Walks the movie at `base` (a header there: God of War II's magic 0x1B with +4 = base + 0x5C, or God of War's 0x21
   with +0x10 = base + 0x60) into `out`: false where the counts or the layout are not a movie's. Reads guest memory
   only. */
bool Walk(u32 base, Movie& out);

/* The first movie in main RAM (0x00100000..0x02000000) whose walk succeeds and that `wanted` accepts - a scan of
   every word; call it when a screen opens, not every picture. `hint` (a base found before, 0 none) is tried first: a
   screen that reopens finds its movie where it was without the scan. */
bool Find(const std::function<bool(const Movie&)>& wanted, Movie& out, u32 hint = 0);

/* Does the pool hold `text` (a variable's or a label's name)? Its address in the pool, or 0. */
u32 PoolString(const Movie& m, const char* text);
/* Every pool string that ends in `tail` (a whole string: "_level0/:X" and "_Level0/:X" for "/:X" - God of War has
   both, P2 2026-12-14), in pool order. */
std::vector<u32> PoolStringsEndingWith(const Movie& m, const std::string& tail);
/* Does `text` occur anywhere in the pool, also inside a longer string (God of War II's FindMovie: the screen's
   cursor variable, "ShellOptions_State" within "/:ShellOptions_State" - its PoolHas, C.3)? */
bool PoolContains(const Movie& m, const char* text);

/* The keyframes named `name` in any timeline, with the index of the timeline holding each (in `holders`, if given). */
std::vector<Key> KeysNamed(const Movie& m, const std::string& name, std::vector<std::size_t>* holders = nullptr);
/* The distinct keyframe names of one timeline, in order (God of War II logs its rows' timeline's once a movie, to
   find a page's parts - C.3). */
std::vector<std::string> KeyNames(const Movie& m, std::size_t timeline);

/* The sprite a keyframe named `name` places (graphics kind 7), or -1. */
int SpriteNamed(const Movie& m, const std::string& name);

/* Show or hide keyframes: hidden = their colour set to the movie's transparent one; shown = their own colour back. */
void ShowKeys(const Movie& m, const std::vector<Key>& keys, bool show);

/* The game's own functions this works through - a port's addresses (lifted functions):
     set_variable(instance, name, type, value)  God of War 0x00144C30, God of War II 0x00151FB0
     label_to_frame(label, instance) -> frame   God of War 0x00144D68, God of War II 0x001520E8
   string_type: the type word of a string value, as the game passes it (seen in its own set-variable calls; 0 is a
   real value - God of War's strings have it - never "unset").
   GotoLabel's instance fields: where the frame goes and the state that says "go there", and that state's width as
   the game stores it (God of War II: +0x14, +0x18 = 0x82 a halfword, `sh` at 0x1531A0; God of War: the same, but a
   word - `sw` at 0x145D64, P2 2026-12-14: set goto_state_bytes = 4). */
struct GameCalls {
    void (*set_variable)(lifted::Context&) = nullptr;
    void (*label_to_frame)(lifted::Context&) = nullptr;
    u32 string_type = 0;
    u32 frame_offset = 0x14;
    u32 state_offset = 0x18;
    u16 goto_state = 0x82;
    u8 goto_state_bytes = 2;        // 2 or 4
};

/* A game function called from a port's hook on the running thread's own context, its registers put back after -
   but not its run state: the loop budget and the blank timer's attention stay as the call left them (a copy of the
   context is not the scheduler's current thread: God of War II stopped on a spent budget, 2026-12-06). v0. */
u64 CallGame(lifted::Context& c, const std::function<void(lifted::Context&)>& setup,
             void (*callee)(lifted::Context&));

/* The game's set-variable on `instance`: name and value are pool strings (PoolString). */
void SetVar(lifted::Context& c, const GameCalls& calls, u32 instance, u32 name, u32 value);
/* The same by text, the name as the pool spells it: rooted first ("/:Name" itself, else the first pool string
   ending in "/:Name" - God of War's "_level0/:Name", "_Level0/:Name"), else bare - God of War II's title scripts read only "/:ShellOptions_State", a set by the bare name did
   nothing (2026-12-06). False (and a log line) where the name, the value or the instance is missing.
   NameForm::kBare: the bare name only - God of War II's pause movie, whose sets work by it (options_page.cpp's
   SetVarText; a rooted spelling there would be another pool string, C.3). */
enum class NameForm { kRootedFirst, kBare };
bool SetVarText(lifted::Context& c, const GameCalls& calls, const Movie& m, u32 instance, const char* name,
                const char* value, NameForm form = NameForm::kRootedFirst);
/* The game's label-to-frame on `instance`, then the instance sent there (GameCalls' frame and state fields). */
bool GotoLabel(lifted::Context& c, const GameCalls& calls, const Movie& m, u32 instance, const char* label);

/* A set-variable call as the game makes it, decoded for a port's hook on set_variable (a0 instance, a1 name,
   a3 value): the name without its root - everything up to and including "/:" ("/:Name", "_level0/:Name"), kept in
   `root` - and the value as text (only meaningful where `type` is the string type: numbers come as other types). */
struct SetVarCall {
    u32 instance = 0;
    std::string name;
    std::string root;           // "" (bare), "/:", "_level0/:", ...
    bool rooted = false;
    std::string value;
    u32 type = 0;               // a2: the value's type word (the first string one seen is GameCalls::string_type)
};
SetVarCall DecodeSetVar(const lifted::Context& c);

/* The set-variable log a port's hook writes under its setting (log_setvar=1: every menu variable the game sets, to
   map a menu - God of War's pause, God of War II's options): "[setvar] frame F inst I type T "root/name" = "value"",
   the first 3000 calls, through the log queue (no blocking write on the game's thread). Nothing without the
   setting. */
void LogSetVar(const SetVarCall& call);

/* The menu variables a port follows, as both God of War ports' `Tracked` lists did (God of War II's pause:
   PauseMenu_State, PauseRestart_State, ...; God of War's: PauseMenu_State, PauseOptions_State, ...; A.5): by their
   bare name (any root), the value as an integer. Note() takes each set-variable call; a change of a followed
   variable logs "[menu] <label> <name> = <v> (frame F, inst I, root "R")" through the log queue and comes back as a
   Change, so the port's own reactions (a row hidden as the pause closes) stay in the port. Value() may be read from
   any thread (God of War II reads PSMPause_Check on the VIF1 worker). At most kMaxVars names. */
class VarTracker {
public:
    static constexpr int kMaxVars = 32;
    struct Change {
        int index = -1;                 // which followed variable (Follow's order), -1: not followed
        int before = 0, now = 0;
        bool changed = false;
    };
    explicit VarTracker(const char* label) : label_(label) {}
    /* Follows `name` (bare); its index, or -1 when full. Values start at 0. */
    int Follow(const char* name);
    Change Note(const SetVarCall& call);
    int Value(int index) const;
    int Value(const char* name) const;  // 0 for a name not followed
    int Index(const char* name) const;

private:
    const char* label_;
    int count_ = 0;
    const char* names_[kMaxVars] = {};
    std::atomic<int> values_[kMaxVars] = {};
};

/* A zero-terminated guest string (at most `max` bytes), "" where unreadable. */
std::string GuestString(u32 address, std::size_t max = 96);

}  // namespace flp
}  // namespace ps2host

#endif
