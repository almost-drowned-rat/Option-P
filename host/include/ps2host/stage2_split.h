/*
 * PS2HOST_STAGE2_SPLIT=1 (a measurement, 2026-12-15): where VIF1's stage 2 (vif1_worker.cpp: VU1, the applies and
 * the XGKICKs) spends its time, by what it is doing - and how often.
 *
 * God of War II's first fight: stage 2 busy 9.4-9.8 ms a picture, of which the VU bench on the fight's snapshots
 * explains 6.1-6.8 ms. The rest was never told apart: the kick path (the tag walk, the copy into the GS feed's
 * ring, the port's PATH1 filter, the ring's publish, its waits), the applies of unpacked data, MPG words and the
 * program lookups after them, the record loop itself, the driver between blocks.
 *
 * One category is open at a time on the stage-2 thread; a change of category reads the time-stamp counter once and
 * adds the ticks since the last change to the category left (so the categories are exclusive and add up to the
 * thread's whole time, idle included). Nothing is formatted or written on that thread: the sums are read at the
 * run's end (SayVif1Stage2) and per frame line (devices.cpp) by whoever prints.
 *
 * Off (the default): the thread's pointer is null - a load and a branch at each hook, none inside the blocks.
 * On: a counter read is ~7-10 ns; the report says how many were made and what one cost here, to take off.
 */

#ifndef PS2HOST_STAGE2_SPLIT_H
#define PS2HOST_STAGE2_SPLIT_H

#include <atomic>
#include <cstdint>
#include <string>

#include "ps2rt/fp_mode.h"

namespace ps2host {

struct Stage2Split {
    using u64 = std::uint64_t;
    // What the thread is doing (exclusive: the innermost counts).
    enum Cat : int {
        kIdle,          // no records: spinning or asleep
        kLoop,          // the record loop itself: headers, the tail's publish, the prefetch
        kApply,         // kApply records: the shadow's fields into VU1's data memory
        kUnpack,        // kUnpack records: packed UNPACK data unpacked into data memory
        kMicro,         // kMicro records: MPG words compared and stored
        kDirect,        // kDirect records: DIRECT / DIRECTHL words to the GS feed
        kFunction,      // kFunction records: anything else forwarded (the frame's end, registers...)
        kRun,           // Vu::Run outside RunCompiled / Interpret: the section clock, the rounding mode, LandAll
        kLookup,        // RunCompiled finding the program for a pc (the table by pc, or the hash and the compare)
        kDriver,        // RunCompiled's loop between blocks
        kBlocks,        // compiled blocks (chained ones included)
        kSteady,        // steady-loop functions the blocks call
        kInterpret,     // the interpreter
        kKick,          // Vu::Kick: the tag walk and the copy out of data memory
        kKickReserve,   // on_kick_reserve: room in the GS feed's ring (without its waits)
        kKickFilter,    // the port's PATH1 filter
        kKickCommit,    // the ring's publish (and the early-event scan), or the old path's GsWords
        kGsWait,        // waiting for the GS thread: its ring full
        kCats
    };
    // How often.
    enum Count : int {
        kRecords, kApplyWords, kUnpackWords, kMicroWords, kMicroChanged, kDirectWords,
        kRuns,              // Vu::Run calls
        kPairs,             // pairs they ran
        kProgramEntries,    // RunCompiled: a program taken up at a pc (the outer loop)
        kSlowLookups,       // ...of those, not by the table (the hash, maybe a compare of the code)
        kBlockEntries,      // blocks called by the driver's loop
        kDriverReturns,     // ...of those, after the run's first: a block came back with the run not over
        kNotStarted,        // a block that would not start (the limit, or no block there): the interpreter's
        kJumpsOn,           // programs a block went straight on into (PS2HOST_VU_JUMP): no return, no entry here
        kInterpretRuns, kInterpretPairs,
        kSteadyCalls,
        kKicks, kKickWords,
        kKicksOldPath,      // kicks not through on_kick_reserve (no filter, too long, the switch off)
        kGsWaits,
        kSwitches,          // counter reads (category changes)
        kCounts
    };
    static constexpr int kPcs = 2048;       // VU1's pair addresses

    std::atomic<u64> ticks[kCats] = {};
    std::atomic<u64> counts[kCounts] = {};
    // Blocks the driver called, by pair address, and of those the ones after a run's first (where a block came
    // back to the driver: a jump to a register's address, a branch pending, an unchained build's every hand-on).
    std::atomic<u64> entered_at[kPcs] = {};
    std::atomic<u64> returned_at[kPcs] = {};
    int cat = kIdle;                        // (the stage-2 thread's own)
    u64 last = 0;

    static void Bump(std::atomic<u64>& x, u64 by) {
        x.store(x.load(std::memory_order_relaxed) + by, std::memory_order_relaxed);     // (one writer: no lock prefix)
    }
    void Add(Count what, u64 by = 1) { Bump(counts[what], by); }
    /* To category `to`; returns the one left (for the way back). */
    int Switch(int to) {
        const u64 now = ps2rt::Ticks();
        Bump(ticks[cat], now - last);
        Bump(counts[kSwitches], 1);
        last = now;
        const int was = cat;
        cat = to;
        return was;
    }
};

/* The calling thread's split: stage 2's with PS2HOST_STAGE2_SPLIT=1, null on every other thread and without it.
   (An inline variable with a constant start: a plain thread-local load wherever it is read.) */
inline thread_local Stage2Split* t_stage2_split = nullptr;
inline Stage2Split* Stage2SplitHere() { return t_stage2_split; }
/* A category for a scope, on the stage-2 thread; nothing elsewhere. */
class Stage2Scope {
public:
    explicit Stage2Scope(int cat) : split_(Stage2SplitHere()) {
        if (split_) was_ = split_->Switch(cat);
    }
    ~Stage2Scope() {
        if (split_) split_->Switch(was_);
    }
    Stage2Scope(const Stage2Scope&) = delete;
    Stage2Scope& operator=(const Stage2Scope&) = delete;
    Stage2Split* split() const { return split_; }

private:
    Stage2Split* split_;
    int was_ = 0;
};

/* Whether PS2HOST_STAGE2_SPLIT is set (read once). */
bool Stage2SplitOn();
/* Stage 2's thread, as it starts: its split made and put in place (when the switch is on). */
void StartStage2Split();
/* The whole run's split as lines for stderr ("" when off): each category's time and share, the counts, the
   blocks the driver entered most. Not for the stage-2 thread. */
std::string Stage2SplitReport();
/* The same since the last call, one line (the frame lines': devices.cpp); "" when off or nothing ran. */
std::string Stage2SplitWindow();

}  // namespace ps2host

#endif  /* PS2HOST_STAGE2_SPLIT_H */
