/*
 * libkernel's COP0 / eret sites (libkernel_bindings.h): the God of War ports' bodies, once.
 */

#include "ps2host/libkernel_bindings.h"

#include "ps2host/host.h"
#include "ps2rt/generated.h"

namespace ps2host::libkernel {
namespace {

void SetTimer2Count(lifted::Context& c) { generated::Write32(0x10001000u, static_cast<u32>(c.r[4])); }
void SetTimer2Mode(lifted::Context& c) { generated::Write32(0x10001010u, static_cast<u32>(c.r[4])); }
void SetTimer2Comp(lifted::Context& c) { generated::Write32(0x10001020u, static_cast<u32>(c.r[4])); }

}  // namespace

void InterruptsDisabled(lifted::Context& c) { c.r[2] = 0; }
void DisableIntr(lifted::Context& c) { c.r[2] = c.interrupts_off ? 0 : 1; c.interrupts_off = 1; }
void EnableIntr(lifted::Context& c) { c.r[2] = c.interrupts_off ? 0 : 1; c.interrupts_off = 0; }
void KernelStore(lifted::Context& c) {
    generated::Write32(static_cast<u32>(c.r[4]) & 0x1FFFFFFFu, static_cast<u32>(c.r[5]));
}

void Bind(const Sites& s, Register reg) {
    if (!reg) reg = &ps2host::Override;
    struct One { u32 at; void (*function)(lifted::Context&); const char* name; };
    const One all[] = {
        {s.interrupts_disabled, InterruptsDisabled, "libkernel: Status.IE clear? (mfc0 reads 0 in translation)"},
        {s.disable_intr, DisableIntr, "libkernel DisableIntr: EIE from the host's di/ei state"},
        {s.enable_intr, EnableIntr, "libkernel EnableIntr: EIE from the host's di/ei state"},
        {s.kernel_store, KernelStore, "libkernel kernel-mode store (sw a1,(a0) + eret): one word stored"},
        {s.timer2_count, SetTimer2Count, "libkernel Timer 2 COUNT store via the kernel-mode store (eret)"},
        {s.timer2_mode, SetTimer2Mode, "libkernel Timer 2 MODE store via the kernel-mode store (eret)"},
        {s.timer2_comp, SetTimer2Comp, "libkernel Timer 2 COMP store via the kernel-mode store (eret)"},
    };
    for (const One& o : all)
        if (o.at) reg(o.at, o.function, o.name);
}

}  // namespace ps2host::libkernel
