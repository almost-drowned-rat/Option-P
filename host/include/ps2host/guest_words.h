/*
 * Guest words set for one call and put back after it (toolkit rule 1; the collection's G36, 2026-12-14).
 *
 * A port that changes what the game sees for one call only - a pad's words so the game's QTE check reads the asked
 * button as pressed (God of War II QteCheck / MashGrab), a flag the game's "spend magic" honours (INFINITE MAGIC) -
 * sets the words, calls the game's function and restores them, so nothing else sees the change, nothing goes into a
 * save and switching the option off is immediate. God of War II wrote that by hand three times
 * (overrides.cpp: QteCheck, MashGrab, WithInfiniteMagic).
 *
 *     ps2host::GuestWords words;
 *     words.Set32(pad + 0x2C, before & ~asked);
 *     words.Set32(pad + 0x28, (before & ~asked) | asked);
 *     F_001A9F10(c);
 *     // words.~GuestWords(): 0x28 and 0x2C have their values from before Set32 again
 *
 * Restored in reverse order, so a word set twice ends at its first value. Only for the EE thread's own call: a word
 * another thread writes meanwhile is overwritten by the restore - never use it on what a game's interrupt changes.
 */
#ifndef PS2HOST_GUEST_WORDS_H
#define PS2HOST_GUEST_WORDS_H

#include <cstdint>
#include <vector>

#include "ps2rt/generated.h"

namespace ps2host {

class GuestWords {
public:
    using u32 = std::uint32_t;
    using u64 = std::uint64_t;

    GuestWords() = default;
    GuestWords(const GuestWords&) = delete;
    GuestWords& operator=(const GuestWords&) = delete;
    ~GuestWords() { Restore(); }

    /* kAlways: the old value back whatever happened. kIfUnchanged: only if the word still holds what Set wrote - a
       value the game wrote there meanwhile stays (ZOE's camera scale pair, struct Changed, 2026-11). */
    enum Back { kAlways, kIfUnchanged };

    /* Write the word (32 bits) at `address`, remembering the value it had. */
    void Set32(u32 address, u32 value, Back back = kAlways) {
        saved_.push_back({address, generated::ReadU32(address), value, 4, back});
        generated::Write32(address, value);
    }
    /* The same for a doubleword. */
    void Set64(u32 address, u64 value, Back back = kAlways) {
        saved_.push_back({address, generated::ReadU64(address), value, 8, back});
        generated::Write64(address, value);
    }
    /* Put every word back now (the destructor does it otherwise); the object can be used again. */
    void Restore() {
        for (auto it = saved_.rbegin(); it != saved_.rend(); ++it) {
            if (it->size == 8) {
                if (it->back == kAlways || generated::ReadU64(it->address) == it->written)
                    generated::Write64(it->address, it->value);
            } else if (it->back == kAlways || u32(generated::ReadU32(it->address)) == u32(it->written)) {
                generated::Write32(it->address, u32(it->value));
            }
        }
        saved_.clear();
    }

private:
    struct Saved {
        u32 address;
        u64 value;      // before Set
        u64 written;    // what Set wrote
        int size;
        Back back;
    };
    std::vector<Saved> saved_;
};

/* One call with the words set: `fn(c)` sees them, the caller does not. */
template <typename Context, typename Fn>
void WithGuestWord(Context& c, std::uint32_t address, std::uint32_t value, Fn fn) {
    GuestWords words;
    words.Set32(address, value);
    fn(c);
}

}  // namespace ps2host

#endif
