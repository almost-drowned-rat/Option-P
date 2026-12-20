// The logic rate (logic_rate.h): a PAL game's 50-Hz logic at 60 or 120 per second. Shaped by God of War II's and
// God of War's ports (their MainRoutine / ApplyLogicRate, 2026-11-23 and 2026-12-14); host_tests.cpp feeds both
// games' site tables through it and gets their values.

#include "ps2host/logic_rate.h"

#include <cstdlib>
#include <cstring>
#include <string>

#include "ps2host/run.h"
#include "ps2host/settings.h"
#include "ps2rt/generated.h"
#include "ps2rt/lifted.h"

namespace ps2host::logic_rate {

namespace {

u32 FloatBits(double value) {
    const float f = static_cast<float>(value);
    u32 bits = 0;
    std::memcpy(&bits, &f, sizeof bits);
    return bits;
}

double QuantityAt(const Site& site, int hz) {
    switch (site.quantity) {
        case Quantity::Rate: return hz + site.fraction;
        case Quantity::Recip: return 1.0 / hz;
        case Quantity::RecipSq: return 1.0 / (double(hz) * double(hz));
        case Quantity::Timer0: return 96.1 * 60.0 / hz;
        default: return 0.0;
    }
}

}  // namespace

int Hz() {
    const std::string v = Setting("logic_hz", "60");
    return v == "50" ? 50 : v == "120" ? 120 : 60;
}

u64 SiteValue(const Site& site, int hz) {
    if (hz != 60 && hz != 120) return kKeep;
    switch (site.quantity) {
        case Quantity::Keep: return kKeep;
        case Quantity::Fixed: return hz == 120 ? site.at120 : site.at60;
        default: break;
    }
    const double q = QuantityAt(site, hz);
    switch (site.part) {
        // addiu: the sign-extended immediate as the instruction adds it.
        case Part::Int: return static_cast<u64>(static_cast<std::int64_t>(static_cast<std::int32_t>(q)));
        // lui: the register's value (imm << 16, sign-extended to 64 bits as the EE does).
        case Part::Hi:
            return static_cast<u64>(static_cast<std::int64_t>(static_cast<std::int32_t>(FloatBits(q) & 0xFFFF0000u)));
        // ori: the zero-extended low half.
        case Part::Lo: return FloatBits(q) & 0xFFFFu;
    }
    return kKeep;
}

Plan MakePlan(const Spec& spec, int hz, u64 keep_pal_mask, bool keep_pal_data) {
    Plan plan;
    plan.hz = hz;
    plan.immediates.reserve(std::size_t(spec.site_count));
    for (int k = 0; k < spec.site_count; ++k) {
        u64 v = SiteValue(spec.sites[k], hz);
        if (k < 64 && ((keep_pal_mask >> k) & 1u)) v = kKeep;
        plan.immediates.push_back(v);
    }
    if (hz != 50 && !keep_pal_data)
        for (int i = 0; i < spec.word_count; ++i) {
            const DataWord& w = spec.words[i];
            plan.words.emplace_back(w.address, w.kind == Word::Rate ? u32(hz) : FloatBits(1.0 / hz));
        }
    return plan;
}

int Apply(const Spec& spec) {
    const int hz = Hz();
    const u64 keep_pal = std::strtoull(Setting("logic_keep_pal", "0").c_str(), nullptr, 16);
    const Plan plan = MakePlan(spec, hz, keep_pal, SettingOn("logic_keep_pal_data"));
    for (int k = 0; k < int(plan.immediates.size()) && k < 64; ++k) {
        if (plan.immediates[std::size_t(k)] == kKeep) lifted::ResetImmediate(k);
        else lifted::SetImmediate(k, plan.immediates[std::size_t(k)]);
    }
    // Timer reads at the slice's own time, a slice ending on the blank: a game that measures its pictures with Timer0
    // counted 7-/8-ms readings as a whole blank under virtual time (+3.7 % game time at 120 Hz, God of War II M3).
    SetVirtualTimerFine(true);
    // 120 needs 120-Hz guest blanks (twice NTSC's 59.94, so the Timer0 site's 48.05 matches). guest_hz or
    // PS2HOST_GUEST_HZ given for the run win.
    if (hz == 120 && Setting("guest_hz", "").empty() && std::getenv("PS2HOST_GUEST_HZ") == nullptr) SetGuestHz(119.88);
    for (const auto& [address, value] : plan.words) generated::Write32(address, value);
    Note("logic rate", std::to_string(hz) + " Hz");
    // The performance overlay's SPEED: the pictures a second the game is made for at this rate (one a blank).
    if (hz == 120) SetGamePictureRate(119.88);
    else if (hz == 50) SetGamePictureRate(50.0);
    return hz;
}

}  // namespace ps2host::logic_rate
