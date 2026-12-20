/*
 * libkernel's sites the translation cannot run as they are: COP0 Status reads (every mfc0 reads 0 in translation)
 * and the kernel-mode register store that ends in eret. Found in God of War II's bring-up (2026-11-24) and again in
 * God of War's (2026-12-14): with Status read as 0, libkernel's start-a-thread routine saw "interrupts off" and
 * returned -1 before StartThread - libmc2's worker never ran, and the memory card never answered. On the console a
 * thread runs with Status.IE = 1, and EIE follows di/ei, which the host keeps as Context::interrupts_off.
 *
 * The addresses are the game's data (its port), not the toolkit's: a site the game does not have stays 0 and is not
 * bound. Finding them: by masked pattern from a port that has them (God of War from God of War II's);
 * signatures/library.json holds only SLUS_210.50's names today, neither God of War port has exported its names yet.
 */

#ifndef PS2HOST_LIBKERNEL_BINDINGS_H
#define PS2HOST_LIBKERNEL_BINDINGS_H

#include <cstdint>

#include "ps2rt/lifted.h"

namespace ps2host::libkernel {

using u32 = std::uint32_t;

struct Sites {
    /* v0 = !(Status & IE), "interrupts are disabled": 0 (a thread). GoW II 0x2CFC08, GoW 0x295258. */
    u32 interrupts_disabled = 0;
    /* DisableIntr / EnableIntr: v0 = whether EIE was set, then off / on. GoW II 0x2D4718 / 0x2D4768, GoW 0x299E70 /
       0x299EC0. */
    u32 disable_intr = 0;
    u32 enable_intr = 0;
    /* The kernel-mode store: waits for EIE clear (di), sets EXL/ERL, `sw $a1, 0($a0)`, EPC = $ra, eret - one word
       stored ($a0 uncached KSEG1, stored at its physical address). GoW II 0x2D4D08, GoW 0x29A460. */
    u32 kernel_store = 0;
    /* Its callers for EE Timer 2 COUNT / MODE / COMP (0xB0001000 / 10 / 20, the value in $a0). GoW II 0x2D4D78 /
       0x2D4D88 / 0x2D4D98, GoW 0x29A4D0 / 0x29A4E0 / 0x29A4F0. */
    u32 timer2_count = 0;
    u32 timer2_mode = 0;
    u32 timer2_comp = 0;
};

using Register = void (*)(u32 address, void (*function)(lifted::Context&), const char* name);
/* Binds every site given. `reg`: ps2host::Override when null (the tests pass their own). */
void Bind(const Sites& sites, Register reg = nullptr);

/* The bodies, for a port that calls them from an override of its own. */
void InterruptsDisabled(lifted::Context& c);
void DisableIntr(lifted::Context& c);
void EnableIntr(lifted::Context& c);
void KernelStore(lifted::Context& c);

}  // namespace ps2host::libkernel

#endif
