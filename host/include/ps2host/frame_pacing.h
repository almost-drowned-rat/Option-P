/*
 * Frame pacing building blocks: a game's own picture-end wait asleep, its Timer0 frame clock, and a movie's own
 * picture rate on the guest blanks. Shaped by God of War II's and God of War's ports (their FrameEnd,
 * PictureEndWait and MovieBlank, 2026-11-26 / 12-02 / 11-23 and 2026-12-14: the same bodies at other addresses).
 * The port keeps the game's own calls around them (each game's frame end calls its own functions); these are the
 * parts both games share, driven by addresses.
 *
 * Settings (all ports): frame_end_sleep = 1 (default) | 0 (the game's own spin, for comparing).
 * log_movie_cadence = 1: per 600 blanks the pictures a movie showed and the blanks with none queued.
 */

#ifndef PS2HOST_FRAME_PACING_H
#define PS2HOST_FRAME_PACING_H

#include <atomic>
#include <cstdint>

#include "ps2rt/lifted.h"

namespace ps2host::frame_pacing {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

/* frame_end_sleep: the waits asleep (default) or the game's own spin. Read at run time (a run's --setting values
   are in only after the overrides' registration). */
bool SleepOn();

/* `while (*(u32*)flag == 1) for (n = spin; n; --n);` - a busy wait for the previous picture's end (the game's
   timing interrupt stores 2): asleep until the next interrupt while the flag is 1. Returns the flag's value it left
   on, or 1 when the flag was not 1 at all (the original's v1 keeps the compared 1 then). */
u32 WaitWhileOne(u32 flag_address);

/* The same wait as a leaf function of its own (God of War II 0x18ABC8, God of War 0x183968, 15 instructions): the
   wait, then the registers as the original leaves them - v0 = spin, v1 = WaitWhileOne's value, a0 = the flag's
   upper half as its lui built it ((flag + 0x8000) & 0xFFFF0000). With frame_end_sleep=0, `original` runs. */
void PictureEndWait(lifted::Context& c, u32 flag_address, u32 spin, void (*original)(lifted::Context&));

/* The frame clock a game keeps from Timer0 (16 bits) at its frame end: `last` the count at the last frame, `high`
   a u64 that gains 0x10000 each time the count wrapped since, `stamp` the 32-bit time (clock - *base) the game
   reads. God of War II: last 0x2FCCF8, high 0x336920, stamp 0x2D7A74, base 0x36A098. God of War: last 0x2C9988,
   high 0x3056A8, stamp 0x29D2A8, base 0x3370CC. */
struct FrameClock {
    u32 last;
    u32 high;
    u32 stamp;
    u32 base;
};
/* One frame end's step with Timer0's count given (the tests); returns the clock (high + count). */
u64 AdvanceFrameClock(const FrameClock& clock, u32 timer0_count);
/* The same with Timer0's count read now. */
u64 AdvanceFrameClock(const FrameClock& clock);

/* A movie's own picture rate on the guest blanks. A PAL game's movie player shows the next decoded picture when its
   blank counter was >= 2 and then sets it to 1: one picture every 2 blanks - 25 fps at 50 Hz, but 30 fps on
   Option P's 59.94-Hz blanks (20 % ahead of the movie's audio). Instead: movie_fps / GuestHz of a picture each blank,
   a picture shown when a whole one is due and one is queued (2 or 3 blanks at 59.94, 4 or 5 at 119.88); a blank
   with nothing queued keeps at most one picture's credit (the console shows a late picture at once). The counter is
   set (2 show, 0 hold) so the game's own handler shows or holds. God of War II: queued 0x33E240, counter 0x33E264
   (handlers 0x2A8930 / 0x2A8A58); God of War: 0x30C5C0, 0x30C5E4 (0x26DB20 / 0x26DC48). One object for all of a
   player's handlers. */
class MovieCadence {
public:
    MovieCadence(u32 queued_address, u32 counter_address, double movie_fps = 25.0)
        : queued_(queued_address), counter_(counter_address), fps_(movie_fps) {}
    /* One blank's decision with the queue's count and the guest rate given (the tests): show a picture? */
    bool Step(int32_t queued, double guest_hz);
    /* A movie begun: a picture's credit, so its first picture shows on the blank it is queued, as the console
       shows it. Blank calls it on a handler's first blank in half a second or more - before, the credit began at
       0 and God of War I's SEMO01 showed its first picture 4 blanks after its audio's key-on (25 / 59.94 a blank:
       3 blanks to a whole picture), ~67 ms behind the voice (P2 2026-12-20). */
    void Restart() { credit_ = 1.0; }
    /* In a handler's override, before the game's own handler: reads the queue, sets the counter, logs the cadence
       (log_movie_cadence=1), then runs `original`. */
    void Blank(lifted::Context& c, void (*original)(lifted::Context&));
    /* The guest blank a handler last ran at (LastVblankNs's clock; 0 never) - a port's "a movie is showing". */
    u64 LastBlankNs() const;

private:
    u32 queued_, counter_;
    double fps_;
    double credit_ = 0.0;
    std::atomic<u64> last_blank_ns_{0};   // read by other threads (a port's "a movie is showing")
    unsigned blanks_ = 0, shown_ = 0, empty_ = 0, window_ = 0;
};

}  // namespace ps2host::frame_pacing

#endif
