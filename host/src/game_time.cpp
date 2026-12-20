/*
 * The game's own time against the guest's and the real clock (game_time.h).
 */

#include "ps2host/game_time.h"

#include <ps2rt/generated.h>

#include "ps2host/log_queue.h"
#include "ps2host/run.h"
#include "ps2host/settings.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ps2host::game_time {

void Meter::Start(std::uint64_t guest_ns, std::uint64_t blank, double real_s) {
    started_ = true;
    guest_from_ = guest_ns;
    blank_from_ = blank;
    real_from_ = real_s;
    game_ = 0;
    pictures_ = 0;
    measured_ = false;
    measured_min_ = 1e9;
    measured_max_ = 0;
}

bool Meter::Add(float step, double measured_blanks, std::uint64_t guest_ns, std::uint64_t blank, double real_s,
                double window_s, double guest_hz) {
    if (!started_) {
        Start(guest_ns, blank, real_s);
        return false;
    }
    game_ += double(step);
    ++pictures_;
    if (measured_blanks >= 0) {
        measured_ = true;
        measured_min_ = std::min(measured_min_, measured_blanks);
        measured_max_ = std::max(measured_max_, measured_blanks);
    }
    const double guest = double(guest_ns - guest_from_) / 1e9;
    if (guest < window_s) return false;
    const double real = real_s - real_from_;
    char text[320];
    int n = std::snprintf(text, sizeof text,
                          "[gametime] guest %.3f s real %.3f s: game %.3f s (x%.4f guest, %.1f %% real), %llu blanks "
                          "(%.2f Hz), %u pictures",
                          guest, real, game_, guest > 0 ? game_ / guest : 0.0, real > 0 ? 100.0 * game_ / real : 0.0,
                          (unsigned long long)(blank - blank_from_), guest_hz, pictures_);
    if (measured_ && n > 0 && n < int(sizeof text))
        n += std::snprintf(text + n, sizeof text - std::size_t(n), ", measured blanks a picture %.2f-%.2f",
                           measured_min_, measured_max_);
    if (n > 0 && n < int(sizeof text))
        std::snprintf(text + n, sizeof text - std::size_t(n), ", last step %.6f (1/%.2f)", double(step),
                      step > 0 ? 1.0 / double(step) : 0.0);
    line_ = text;
    Start(guest_ns, blank, real_s);
    return true;
}

void Picture(const Spec& spec) {
    static const bool on = SettingOn("log_game_time");
    if (!on || !spec.step_address) return;
    static const double window = [] {
        const double w = std::atof(Setting("log_game_time_window", "1").c_str());
        return w > 0 ? w : 1.0;
    }();
    static Meter meter;
    static const auto t0 = std::chrono::steady_clock::now();
    const double real = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const std::uint32_t bits = std::uint32_t(generated::ReadU32(spec.step_address));
    float step;
    std::memcpy(&step, &bits, sizeof step);
    const double hz = GuestHz();
    const double measured =
        spec.ticks_address ? double(std::uint32_t(generated::ReadU32(spec.ticks_address))) / (576000.0 / hz) : -1.0;
    if (meter.Add(step, measured, LastVblankNs(), GuestFrame(), real, window, hz))
        LogQueued("%s", meter.Line().c_str());
}

}  // namespace ps2host::game_time
