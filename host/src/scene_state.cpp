/*
 * What is on the screen now, as the ports report it (scene_state.h).
 */

#include "ps2host/scene_state.h"

#include "ps2host/run.h"

namespace ps2host::scene {

namespace {
bool Valid(int mark) { return mark >= 0 && mark < kMarks; }
Registry& Global() {
    static Registry registry;
    return registry;
}
}  // namespace

void Registry::Note(int mark, std::uint64_t now_ns, std::uint32_t step) {
    if (!Valid(mark)) return;
    step_[mark].store(step ? std::uint64_t(step) + 1u : 0u, std::memory_order_relaxed);
    ns_[mark].store(now_ns + 1u, std::memory_order_relaxed);             // the time + 1 (0: never)
}

std::uint64_t Registry::LastNs(int mark) const {
    const std::uint64_t at = Valid(mark) ? ns_[mark].load(std::memory_order_relaxed) : 0u;
    return at ? at - 1u : 0u;
}

bool Registry::SeenWithin(int mark, unsigned blanks, std::uint64_t now_ns) const {
    const std::uint64_t at = Valid(mark) ? ns_[mark].load(std::memory_order_relaxed) : 0u;
    return at && now_ns + 1u >= at && now_ns + 1u - at <= std::uint64_t(blanks) * kBlankNs;
}

bool Registry::StepsWithin(int mark, unsigned steps, std::uint32_t step) const {
    if (!Valid(mark)) return false;
    const std::uint64_t at = step_[mark].load(std::memory_order_relaxed);
    return at && std::uint32_t(step - std::uint32_t(at - 1u)) < steps;     // the counter may wrap
}

void Registry::Clear() {
    for (int i = 0; i < kMarks; ++i) {
        ns_[i].store(0, std::memory_order_relaxed);
        step_[i].store(0, std::memory_order_relaxed);
    }
}

void Note(int mark, std::uint32_t step) { Global().Note(mark, LastVblankNs(), step); }
std::uint64_t LastNs(int mark) { return Global().LastNs(mark); }
bool SeenWithin(int mark, unsigned blanks) { return Global().SeenWithin(mark, blanks, LastVblankNs()); }
bool StepsWithin(int mark, unsigned steps, std::uint32_t step) { return Global().StepsWithin(mark, steps, step); }

bool MoviePlaying(unsigned tail) { return SeenWithin(kMovie, tail); }
bool InGameplay(unsigned blanks) {
    return SeenWithin(k3d, blanks) && SeenWithin(kHud, blanks) && !MoviePlaying(blanks);
}
bool In2dScreen(unsigned blanks) { return !SeenWithin(k3d, blanks); }

}  // namespace ps2host::scene
