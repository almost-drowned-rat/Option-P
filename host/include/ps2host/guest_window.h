/*
 * The guest window (PS2RT_HOST_FASTMEM; generated.h's accessors; P 2026-12-15): the EE's 4 GB address space as
 * one reservation of the host's, made once at start.
 *
 *   views  RAM's 32 MB at 0x00000000 and, the same pages, at 0x20000000, 0x30000000, 0x80000000 and 0xA0000000
 *          (one shared memory object: a section on Windows, a memfd on Linux and Android), the scratchpad's 16 KB
 *          at 0x70000000; every other page inaccessible. The host's own view of both (Memory::rdram(),
 *          scratchpad(), generated::ram_base) is a further view of the same object, always writable.
 *   trap   the views could not be made (or PS2HOST_FASTMEM=0): the window all inaccessible, RAM and the scratchpad
 *          the host's own memory - every access of the lifted code through the fault path, the checked accessors'
 *          results at a fault's cost each (slow: a check of the fault path, not a speed arm; the speed arm is the
 *          build without the window, PS2_FASTMEM=off).
 *
 * The lifted code's access to an inaccessible page faults; the handler (a vectored exception handler on Windows,
 * SIGSEGV on Linux and Android, passing on what is not its own) decodes the instruction, makes the access as the
 * checked accessors make it - generated::ReadMiss / WriteMiss: RamLoad / RamStore, then PortRead / PortWrite - and
 * resumes after it. An exception thrown there (a MemoryFault, a run's end) is thrown again from the faulting
 * instruction, as from the checked accessor's call.
 */

#ifndef PS2HOST_GUEST_WINDOW_H
#define PS2HOST_GUEST_WINDOW_H

#include <string>

#include "ps2rt/types.h"

namespace ps2host {

enum class WindowKind { kViews, kTrap };

struct GuestWindow {
    u8* window = nullptr;        // guest address 0 (generated::guest_window)
    u8* ram = nullptr;           // the host's view: RAM's 32 MB ...
    u8* scratchpad = nullptr;    // ... and the scratchpad's 16 KB
    WindowKind kind = WindowKind::kTrap;
    const char* why = "";        // kTrap: why not the views
    bool reserved = false;       // kTrap: `window` a reservation of its own (else an address that faults)
};

/* A window. `refuse`: as if the views could not be made (PS2HOST_FASTMEM=0; a test injects it). Its handler is
   installed with the first. */
GuestWindow MakeGuestWindow(bool refuse);
/* A trap window's own memory and reservation given back (the tests'). */
void ReleaseGuestWindow(GuestWindow& window);
/* The port's window: made with the first call (Memory's constructor), generated::guest_window set to it. */
const GuestWindow& TheGuestWindow();
/* Write watches (Memory::WatchWrites): the window's RAM and scratchpad views read-only while any store is watched,
   so that every store of the lifted code takes the fault path, as the checked accessors' did (to PortWrite). */
void ProtectWindowStores(bool read_only);
/* Accesses the handler made: the run's report. */
u64 WindowFaults();
/* The window's kind, for the run's log. */
std::string WindowSummary();
/* The handler again, first, passing on to what is there now (Linux, Android: after the crash report's). */
void InstallWindowHandler();

}  // namespace ps2host

#endif
