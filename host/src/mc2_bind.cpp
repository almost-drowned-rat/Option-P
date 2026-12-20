/*
 * libmc2's command handlers bound to the host's card (mc2.h, BindHandlers): the God of War ports' Mc2Logged /
 * Mc2Unbound, once, driven by each game's table.
 */

#include "ps2host/mc2.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>

#include "ps2host/host.h"
#include "ps2host/run.h"
#include "ps2host/settings.h"
#include "ps2rt/generated.h"

namespace ps2host {
namespace mc2 {
namespace {

using u32 = std::uint32_t;

std::atomic<u32> g_at[kCommands];   // the bound game's handler per command (Unbound's message)

template <void (*Handler)(lifted::Context&), u32 Command>
void Logged(lifted::Context& c) {
    static const bool on = SettingOn("log_mc2");
    if (!on) { Handler(c); return; }
    static std::atomic<u32> logged{0};
    std::string name;
    const u32 at = static_cast<u32>(c.r[5]);
    if (Command != 0x02 && at != 0)
        for (u32 i = 0; i < 0x80; ++i) {
            const char ch = char(generated::ReadU8(at + i));
            if (!ch) break;
            name += (ch >= 0x20 && ch < 0x7F) ? ch : '?';
        }
    const std::uint64_t a0 = c.r[4], a2 = c.r[6], a3 = c.r[7], t0 = c.r[8], t1 = c.r[9];
    Handler(c);
    if (logged.fetch_add(1) >= 400) return;
    std::fprintf(stderr, "[mc2] frame %llu cmd 0x%02X socket %u name \"%s\" a2=%08X a3=%08X t0=%08X t1=%08X -> %08X\n",
                 (unsigned long long)GuestFrame(), unsigned(Command), unsigned(a0), name.c_str(), unsigned(a2),
                 unsigned(a3), unsigned(t0), unsigned(t1), unsigned(c.r[2]));
    if (Command == 0x0A && t1 != 0)
        std::fprintf(stderr, "[mc2]   GetDir count %u\n", unsigned(generated::ReadU32(static_cast<u32>(t1))));
}

template <u32 Command>
void Unbound(lifted::Context&) {
    char what[112];
    std::snprintf(what, sizeof what, "libmc2 command 0x%02X's handler 0x%08X (not bound to ps2host::mc2 yet)",
                  unsigned(Command), unsigned(g_at[Command].load()));
    throw Unimplemented{what};
}

struct Entry {
    void (*function)(lifted::Context&);
    const char* name;
};
// By command; the names are the overrides' (as the ports had them). The guessed ones keep their "?".
const Entry kTable[kCommands] = {
    {nullptr, nullptr},
    {Unbound<0x01>, "libmc2 command 0x01 - unbound, stops"},
    {Logged<GetInfo, 0x02>, "libmc2 command 0x02 GetInfo: the host's card"},
    {Logged<Format, 0x03>, "libmc2 command 0x03 Format: the host's card"},
    {Unbound<0x04>, "libmc2 command 0x04 (Unformat?) - unbound, stops"},
    {Logged<ReadFile, 0x05>, "libmc2 command 0x05 ReadFile: the host's card"},
    {Logged<WriteFile, 0x06>, "libmc2 command 0x06 WriteFile: the host's card"},
    {Logged<Create, 0x07>, "libmc2 commands 0x07/0x0B Create/Mkdir: the host's card"},
    {Unbound<0x08>, "libmc2 command 0x08 (Delete?) - unbound, stops"},
    {Unbound<0x09>, "libmc2 command 0x09 (Rename?) - unbound, stops"},
    {Logged<GetDir, 0x0A>, "libmc2 command 0x0A GetDir: the host's card"},
    {Logged<Create, 0x07>, "libmc2 commands 0x07/0x0B Create/Mkdir: the host's card"},
    {Unbound<0x0C>, "libmc2 command 0x0C (Chdir?) - unbound, stops"},
    {Unbound<0x0D>, "libmc2 command 0x0D (ChgAttr?) - unbound, stops"},
    {Logged<Lookup, 0x0E>, "libmc2 command 0x0E SearchFile's lookup: the host's card"},
    {Unbound<0x0F>, "libmc2 command 0x0F (GetEntSpace?) - unbound, stops"},
    {Unbound<0x10>, "libmc2 command 0x10 (raw read?) - unbound, stops"},
    {Unbound<0x11>, "libmc2 command 0x11 (raw write?) - unbound, stops"},
};

}  // namespace

void BindHandlers(const std::uint32_t (&at)[kCommands], Register reg) {
    if (!reg) reg = &ps2host::Override;
    for (u32 command = 1; command < kCommands; ++command) {
        const u32 address = at[command];
        if (!address) continue;
        // 0x0B (Mkdir) is Create's own handler in the games seen: one override for both.
        if (command == 0x0B && address == at[0x07]) continue;
        g_at[command] = address;
        reg(address, kTable[command].function, kTable[command].name);
    }
}

}  // namespace mc2
}  // namespace ps2host
