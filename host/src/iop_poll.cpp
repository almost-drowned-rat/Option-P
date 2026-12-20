/*
 * EE spins on an IOP answer, given IOP slices inside the loop (run.h AddIopPollSite, consolidation A.23).
 */

#include "ps2host/run.h"

#include "ps2host/host.h"
#include "ps2host/log_queue.h"
#include "ps2host/memory.h"
#include "ps2host/settings.h"

#include <array>
#include <atomic>
#include <utility>

namespace ps2host {
namespace {

struct Site {
    IopPollSite spec;
    GuestFunction original = nullptr;
    std::atomic<u64> slices{0};
};
std::array<Site, kMaxIopPollSites> g_sites;
int g_site_count = 0;

bool SlicesOn() {
    static const bool on = Setting("iop_poll_slice", "1") != "0";
    return on;
}

void Slice(Site& site) {
    if (site.slices.fetch_add(1, std::memory_order_relaxed) == 0)
        LogQueued("[iop] poll site %08X: the first IOP slice in the EE's wait", unsigned(site.spec.address));
    RunIopBetweenSteps();
}

void Run(Site& site, lifted::Context& c) {
    const IopPollSite& s = site.spec;
    const bool on = SlicesOn() && (!s.gate || s.gate());
    if (s.status_offset < 0) {
        if (on) Slice(site);
        site.original(c);
        return;
    }
    site.original(c);
    if (on && (u32(GuestMemory().Read(u32(c.r[2]) + u32(s.status_offset), 4)) & s.mask)) Slice(site);
}

template <int N>
void Trampoline(lifted::Context& c) {
    Run(g_sites[N], c);
}

template <int... N>
constexpr std::array<GuestFunction, sizeof...(N)> Trampolines(std::integer_sequence<int, N...>) {
    return {&Trampoline<N>...};
}
constexpr std::array<GuestFunction, kMaxIopPollSites> kTrampolines =
    Trampolines(std::make_integer_sequence<int, kMaxIopPollSites>{});

}  // namespace

bool AddIopPollSite(const IopPollSite& site) {
    for (int i = 0; i < g_site_count; ++i)
        if (g_sites[i].spec.address == site.address) return false;
    if (g_site_count >= kMaxIopPollSites) return false;
    GuestFunction original = site.original ? site.original : TranslatedFunction(site.address);
    if (!original) return false;
    Site& s = g_sites[g_site_count];
    s.spec = site;
    s.original = original;
    s.slices.store(0, std::memory_order_relaxed);
    Override(site.address, kTrampolines[g_site_count], "IOP poll site: an IOP slice in the EE's wait (A.23)");
    ++g_site_count;
    return true;
}

u64 IopPollSlices(u32 address) {
    for (int i = 0; i < g_site_count; ++i)
        if (g_sites[i].spec.address == address) return g_sites[i].slices.load(std::memory_order_relaxed);
    return 0;
}

}  // namespace ps2host
