// Frame pacing building blocks (frame_pacing.h), shaped by God of War II's and God of War's ports.

#include "ps2host/frame_pacing.h"

#include <atomic>
#include <cstdio>
#include <string>

#include "ps2host/host.h"
#include "ps2host/run.h"
#include "ps2host/settings.h"
#include "ps2rt/generated.h"

namespace ps2host::frame_pacing {

bool SleepOn() { return Setting("frame_end_sleep", "1") != "0"; }

u32 WaitWhileOne(u32 flag_address) {
    u32 flag = static_cast<u32>(generated::ReadU32(flag_address));
    if (flag != 1u) return 1u;
    InterruptWait wait;
    while ((flag = static_cast<u32>(generated::ReadU32(flag_address))) == 1u) SleepUntilNextInterrupt();
    return flag;
}

void PictureEndWait(lifted::Context& c, u32 flag_address, u32 spin, void (*original)(lifted::Context&)) {
    static const bool sleep = SleepOn();
    if (!sleep) {
        original(c);
        return;
    }
    const u32 flag = WaitWhileOne(flag_address);
    c.r[2] = spin;
    c.r[3] = static_cast<u64>(static_cast<std::int64_t>(static_cast<std::int32_t>(flag)));
    c.r[4] = (flag_address + 0x8000u) & 0xFFFF0000u;
}

u64 AdvanceFrameClock(const FrameClock& clock, u32 timer0_count) {
    if (timer0_count < static_cast<u32>(generated::ReadU32(clock.last)))   // Timer0 wrapped since the last frame
        generated::Write64(clock.high, generated::ReadU64(clock.high) + 0x10000u);
    const u64 now = generated::ReadU64(clock.high) + u64(timer0_count);
    generated::Write32(clock.last, timer0_count);
    generated::Write32(clock.stamp, static_cast<u32>(static_cast<std::int32_t>(static_cast<u32>(now)) -
                                                     static_cast<std::int32_t>(static_cast<u32>(generated::ReadU32(clock.base)))));
    return now;
}

u64 AdvanceFrameClock(const FrameClock& clock) {
    return AdvanceFrameClock(clock, static_cast<u32>(generated::ReadU32(0x10000000u)));   // Timer0's count
}

bool MovieCadence::Step(int32_t queued, double guest_hz) {
    credit_ += fps_ / guest_hz;
    if (queued > 0 && credit_ >= 1.0) {
        credit_ -= 1.0;
        return true;
    }
    if (queued <= 0 && credit_ > 1.0) credit_ = 1.0;
    return false;
}

void MovieCadence::Blank(lifted::Context& c, void (*original)(lifted::Context&)) {
    const u64 now = LastVblankNs(), before = last_blank_ns_.exchange(now);
    if (before == 0 || now < before || now - before >= 500000000ull) Restart();   // a movie begun
    const int32_t queued = static_cast<int32_t>(static_cast<u32>(generated::ReadU32(queued_)));
    const bool show = Step(queued, GuestHz());
    generated::Write32(counter_, show ? 2u : 0u);
    static const bool log_cadence = SettingOn("log_movie_cadence");
    if (log_cadence) {
        ++blanks_;
        shown_ += show ? 1u : 0u;
        empty_ += queued <= 0 ? 1u : 0u;
        if (blanks_ == 600) {
            char line[128];
            std::snprintf(line, sizeof line, "movie cadence: %u pictures in 600 blanks, %u blanks with none queued",
                          shown_, empty_);
            Note("movie cadence " + std::to_string(window_++), line);
            blanks_ = shown_ = empty_ = 0;
        }
    }
    original(c);
}

u64 MovieCadence::LastBlankNs() const { return last_blank_ns_.load(); }

}  // namespace ps2host::frame_pacing
