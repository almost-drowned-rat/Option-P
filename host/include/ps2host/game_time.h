/*
 * The game's own time against the guest's and the real clock (consolidation A.4: God of War II's [gametime] line,
 * God of War's "game time" note - the same check written twice).
 *
 * A game that keeps its step in a word (seconds a picture as a float: God of War II 0x2D7A68, God of War 0x29D28C)
 * shows its speed directly: the steps summed over a window, against the guest time (the blanks over GuestHz) - 1.000
 * is the console's pace, 1.20 an unpatched PAL logic on NTSC blanks - and against the real seconds (100 % = the
 * console's pace on the player's clock, whatever the FPS). The port calls Picture once a picture from its hook on the
 * game's timing code, after the original; with log_game_time=1 each window prints one line through the log queue:
 *
 *   [gametime] guest 1.001 s real 0.998 s: game 1.000 s (x0.999 guest, 100.2 % real), 60 blanks, 60 pictures,
 *              measured blanks a picture 1.00-1.00, last step 0.016683 (1/59.94)
 *
 * log_game_time_window = guest seconds a window (default 1; God of War's M3 check used 10). A virtual-time run's
 * real column means nothing: its guest column is the check. "measured blanks a picture" only where the port names
 * the game's Timer0 ticks a picture (God of War II 0x2D7A7C); else left out.
 */

#ifndef PS2HOST_GAME_TIME_H
#define PS2HOST_GAME_TIME_H

#include <cstdint>
#include <string>

namespace ps2host::game_time {

struct Spec {
    std::uint32_t step_address = 0;      // the picture's step: seconds, a float
    std::uint32_t ticks_address = 0;     // the Timer0 ticks the game measured for the picture (576 kHz), or 0
};

/* Once a picture, after the game's own timing code ran. Nothing without log_game_time=1. */
void Picture(const Spec& spec);

/* The sums of one window - the part the tests drive (Picture feeds it the guest clock and the real one). */
class Meter {
public:
    /* Opens the first window at these clocks (guest ns: LastVblankNs's; real seconds: any steady clock). */
    void Start(std::uint64_t guest_ns, std::uint64_t blank, double real_s);
    /* One picture: its step (s) and the blanks the game measured for it (< 0: not known). True when the window
       (`window_s` guest seconds) closed: Line() then has it, and the next window is open. */
    bool Add(float step, double measured_blanks, std::uint64_t guest_ns, std::uint64_t blank, double real_s,
             double window_s, double guest_hz);
    const std::string& Line() const { return line_; }
    bool Started() const { return started_; }

private:
    bool started_ = false;
    std::uint64_t guest_from_ = 0, blank_from_ = 0;
    double real_from_ = 0, game_ = 0, measured_min_ = 0, measured_max_ = 0;
    unsigned pictures_ = 0;
    bool measured_ = false;
    std::string line_;
};

}  // namespace ps2host::game_time

#endif
