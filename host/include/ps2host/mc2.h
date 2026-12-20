/*
 * A memory card the host keeps as a directory, for games that use libmc2.
 *
 * libmc2 (the SDK's second memory card library) takes one request at a time
 * on a worker thread of its own and hands each to a handler for its command;
 * the handlers speak to the card through DBCMAN and MC2_S1 on the IOP, which
 * drives the SIO2 and authenticates the card (MagicGate). The host stands in
 * one level up: these are the handlers, over a directory (--memcard DIR) -
 * the game's queue, worker and polling stay as they are. A port binds them
 * to the addresses its libmc2 has them at (games/burnout3/port/overrides.cpp;
 * the contracts are in games/burnout3/docs/FINDINGS.md, "Memory cards").
 *
 * Each takes the worker's arguments in $a0, $a1, ... ($a0 the socket) and
 * leaves the result word in $v0: 0 or a count for success, else 0x8101xxxx
 * (0x81010000 | errno, libmc2's own at 0x81019xxx). Paths are relative to
 * the card's root (no game here changes directory); a path that would leave
 * the directory is refused.
 */

#ifndef PS2HOST_MC2_H
#define PS2HOST_MC2_H

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "ps2rt/lifted.h"

namespace ps2host {
namespace mc2 {

/* The card's directory; empty when no card was given (the game then finds
   none, through its own handlers). Socket 0 is slot 1 (--memcard), socket 1
   slot 2 (--memcard2, or set by the port: God of War II moves a full card
   there, the maintainer 2026-12-09); slot 2 without a directory answers "no
   card" (0x81010013) as libmc2's own handler does with the slot empty. */
const std::string& CardDirectory(int socket = 0);
void SetCardDirectory(const std::string& directory, int socket = 0);

/* (socket, SceMc2InfoParam*): type 2 (a PS2 card), formatted, free KB. */
void GetInfo(lifted::Context& c);
/* (socket): the directory is the card, always formatted; nothing is erased. */
void Format(lifted::Context& c);
/* (socket, name, buffer, offset, size): bytes read; size 0 reads to the end. */
void ReadFile(lifted::Context& c);
/* (socket, name, buffer, offset, size): the file must exist; never truncates. */
void WriteFile(lifted::Context& c);
/* (socket, name, mode): a file, or a directory when mode has 0x20. */
void Create(lifted::Context& c);
/* (socket, name, offset, maxent, SceMc2DirParam*, int* count): `name` is a
   directory and a pattern (* and ?); entries from the offset-th on. */
void GetDir(lifted::Context& c);
/* (socket, name, entry*): the raw directory entry libmc2's lookup fills (mode
   +0, size +4, created +8, modified +0x18, name +0x40); 0x81010011 when found,
   as libmc2's has it. SearchFile is made of it. */
void Lookup(lifted::Context& c);

/* A full card moves on (Option P, the maintainer 2026-12-09: every port - "es
   ist hilfreich und hat für kein spiel einen nachteil"). At the game's start,
   before it boots, never in play: when slot 1's card is full, the card in slot
   2 goes to the archive (a folder of its own there, named by the time; kept,
   never deleted - he renames one back to slot 2's name to load it), slot 1's
   card moves to slot 2, and slot 1 gets a new empty card. Full: `saves` (the
   game's own limit, found at bring-up: God of War II 10) reached, counted by
   `count` (none: the card's top-level directories, one a save for most
   games), or less free than `save_kb` (one save of the game), whichever
   first; 0 leaves that test out. Slot 2's place: SetCardDirectory(dir, 1), or
   else beside slot 1's, its name with "2" (memcard -> memcard2); the archive
   beside them, "<slot 1's name>_archive". True when the cards moved. */
struct CardLimits {
    int saves = 0;
    int (*count)(const std::string& card) = nullptr;
    unsigned save_kb = 0;
};
bool RotateIfFull(const CardLimits& limits);
/* The port's limits, given when it registers (before the host has the
   cards): the host then calls RotateIfFull itself, once the cards are set and
   before the game boots. Without them nothing rotates. */
void SetCardLimits(const CardLimits& limits);
/* (host.cpp, after --memcard / --memcard2: the rotation with the port's limits.) */
void RotateAtStart();

/* Binding the handlers above to a game's libmc2 (God of War II's and God of
   War's ports, 2026-11-24 / 2026-12-14: the same table at other addresses -
   God of War's every handler 0x3AE10 below God of War II's). libmc2's worker
   dispatches each request through a table by its command; `at[command]` is
   that command's handler in the game (0 = the game has none, or the port
   leaves it to the game). Bound: 0x02 GetInfo, 0x03 Format, 0x05 ReadFile,
   0x06 WriteFile, 0x07 / 0x0B Create (Mkdir is Create with mode 0x20, one
   handler), 0x0A GetDir, 0x0E Lookup. Every other command given an address
   stops the run cleanly (ps2host::Unimplemented naming command and address)
   at its first use, rather than running the IOP side the host does not have.
   log_mc2=1 logs each bound command (socket, the name at a1, a2..t1, the
   result; GetDir's count) - the first 400 calls.
   The addresses are the game's data (its port), not the toolkit's. Finding
   them: the worker's table (the GoW ports matched GoW II's handlers by masked
   pattern). signatures/library.json holds only SLUS_210.50's names today;
   neither God of War port has exported its names into it yet. */
constexpr unsigned kCommands = 0x12;
using Register = void (*)(std::uint32_t address, void (*function)(lifted::Context&), const char* name);
/* `reg`: ps2host::Override when null (the tests pass their own). */
void BindHandlers(const std::uint32_t (&at)[kCommands], Register reg = nullptr);

/* The storage test's kill mid-save (tools/storage_test.py; the Xbox kit's
   RECOMP_SAVE_CRASH_TEST): PS2HOST_SAVE_CRASH_TEST=<a part of a file name>
   makes the first write to a matching card file (libmc2's WriteFile and
   mcserv's write, both card paths) write only its first half and end the
   process at once (exit 86, no cleanup) - a save cut as a power loss would
   cut it. Called with the file's name and the write's size; returns the bytes
   to write (all, when the test is off or the name does not match) and sets
   *end when the process must end after them. */
inline std::size_t SaveCrashTest(const std::string& name, std::size_t size, bool* end) {
    static const char* const part = std::getenv("PS2HOST_SAVE_CRASH_TEST");
    *end = part && *part && name.find(part) != std::string::npos;
    return *end ? size / 2 : size;
}
/* After the half written and flushed: the line the tool looks for, then the end. */
[[noreturn]] inline void SaveCrashEnd(const std::string& name, std::size_t written) {
    std::fprintf(stderr, "save crash test: killed mid-save of %s after %zu bytes\n", name.c_str(), written);
    std::fflush(stderr);
    std::_Exit(86);
}

}  // namespace mc2
}  // namespace ps2host

#endif  /* PS2HOST_MC2_H */
