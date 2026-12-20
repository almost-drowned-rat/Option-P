/*
 * The vector units' steps, for microprograms compiled ahead of time.
 *
 * engine/tools/vurecomp.py turns the microprograms a game runs into C++: each
 * instruction pair one block of straight-line code, its registers, fields and
 * operations constants. That code works the Vu's state through VuCore, whose
 * steps are the interpreter's (vu.cpp: Run, Lower, Upper) taken apart - the
 * stalls and the pipelines included, so that a compiled program and the
 * interpreter end in the same state, to the cycle. The interpreter stays the
 * reference: VuCompiledIsTheInterpreter (host tests) runs random programs
 * both ways and compares everything.
 */

#ifndef PS2HOST_VU_CORE_H
#define PS2HOST_VU_CORE_H

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "ps2host/stage2_split.h"
#include "ps2host/vu.h"
#include "ps2rt/vu_math.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(_MSC_VER)
#define PS2HOST_VU_INLINE __forceinline
#else
#define PS2HOST_VU_INLINE inline __attribute__((always_inline))
#endif

#ifndef PS2_VU_WHATIF_NOPIPE
#define PS2_VU_WHATIF_NOPIPE 0
#endif

namespace ps2host {

#if PS2_VU_ENTRY_STATS
void VuNoteEntry(const void* block, std::uint32_t pairs, std::uint32_t pc, bool quiet,
                 std::uint64_t state);      // (vu.cpp)
/* A steady loop's call (vurecomp.py's emit_steady): which check left it to the blocks (`check`: 0 its counters
   or the limit - the loop's last pass -, 1 a field not ready, 2 Q, 3 P, 4 the flags / SteadyEnter), or (-1) the
   passes it ran. */
void VuNoteSteady(const char* name, int check, std::uint64_t passes);
#define PS2HOST_VU_STEADY_NO(check) ::ps2host::VuNoteSteady(__func__, check, 0)
#define PS2HOST_VU_STEADY_RAN(passes) ::ps2host::VuNoteSteady(__func__, -1, passes)
/* An arm loop's pass, by its arm (0-7, steady_arms' order): how often each way runs. */
void VuNoteSteadyArm(const char* name, int arm);
#define PS2HOST_VU_STEADY_ARM(arm) ::ps2host::VuNoteSteadyArm(__func__, arm)
/* An arm loop's guard that rolled a pass back, by its number in the function (0-7, emit order; the pc in a
   comment there). */
#define PS2HOST_VU_STEADY_GUARD(guard) ::ps2host::VuNoteSteadyArm(__func__, 8 + (guard))
#else
#define PS2HOST_VU_STEADY_ARM(arm) ((void)0)
#define PS2HOST_VU_STEADY_GUARD(guard) ((void)0)
#define PS2HOST_VU_STEADY_NO(check) ((void)0)
#define PS2HOST_VU_STEADY_RAN(passes) ((void)0)
#endif

/* A block's call of a steady loop's function (vurecomp.py's add_steady_calls). PS2HOST_STAGE2_SPLIT times it apart
   from the blocks (stage2_split.h); without the switch a thread-local load and a branch a call - a call runs a
   loop's passes, not a pair. */
#define PS2HOST_VU_STEADY_CALL(call)                                                \
    do {                                                                            \
        ::ps2host::Stage2Scope steady_split(::ps2host::Stage2Split::kSteady);       \
        if (steady_split.split()) steady_split.split()->Add(::ps2host::Stage2Split::kSteadyCalls); \
        call;                                                                       \
    } while (0)

/* What the lower instruction of a pair leaves for the end of the pair. */
struct Vu::Pending {
    PS2HOST_VU_INLINE Pending() {}  // (MSVC called the implicit one, not inlined)
    int vf = -1;                    // a vector register the lower writes
    u32 lanes = 0, value[4] = {};
    bool vc = false;                // the lower changed control registers
    u32 vc_after[32];               // ...to these (only when vc: a pair is not worth zeroing 128 bytes)
    bool p = false;
    u32 p_value = 0;
    int p_latency = 0;              // the EFU op's, in cycles
    int q_latency = 0;              // DIV, SQRT, RSQRT's
    bool q_set = false;             // compiled code: Q's next value (q_value), not through vc_after
    u32 q_value = 0;
    bool clean = false;             // compiled code: every field of `value` as Clean leaves it
    int vi = 0;                     // compiled code: MTIR's one VI (1-15) and its value, not through vc_after
    u32 vi_value = 0;               // (128 bytes copied in and back out for one register: 3.6 % of stage 2, 12-09)
};

inline void Vu::LandNow() {
    if (q_busy_ && q_ready_ <= cycle_) { regs.vc[lifted::kRegQ] = q_next_; q_busy_ = false; }
    if (p_busy_ && p_ready_ <= cycle_) { p = p_next_; p_busy_ = false; }
    qp_due_ = std::min(q_busy_ ? q_ready_ : ~u64(0), p_busy_ ? p_ready_ : ~u64(0));
    while (flag_count_ && flag_queue_[flag_head_].ready <= cycle_) {
        const FlagWrite& f = flag_queue_[flag_head_];
        if (f.sets_mac) { mac = f.mac; status = (status & ~0x3u) | (f.status & 0x3u); status |= f.status & 0xC0u; }
        if (f.sets_clip) clip = f.clip;
        flag_head_ = (flag_head_ + 1) & 7;
        --flag_count_;
    }
}

PS2HOST_VU_INLINE void Vu::PushFlags(const FlagWrite& write) {
    if (flag_count_ < 8) {
        flag_queue_[(flag_head_ + flag_count_++) & 7] = write;
        if (write.sets_clip) SortLastFlag();
    }
}

/* A CLIP's entry, queued with a shorter wait than the FMAC entries before it (g_vu_clip_latency < 4), moved before
   those landing later - the queue stays in landing order, as LandFlags and ClipAt take it. With the default 4 every
   entry lands no earlier than the one before: nothing moves. */
PS2HOST_VU_INLINE void Vu::SortLastFlag() {
    for (int k = flag_count_ - 1; k > 0; --k) {
        FlagWrite& later = flag_queue_[(flag_head_ + k) & 7];
        FlagWrite& before = flag_queue_[(flag_head_ + k - 1) & 7];
        if (before.ready <= later.ready) break;
        const FlagWrite moved = later;
        later = before;
        before = moved;
    }
}

PS2HOST_VU_INLINE void Vu::Land() {
    // The flags land inline: nearly every pair has an FMAC's flags arriving,
    // and a call for each was 5% of a race. (Q, P and the flags are apart:
    // the order they land in within a cycle changes nothing.)
    while (flag_count_ && flag_queue_[flag_head_].ready <= cycle_) {
        const FlagWrite& f = flag_queue_[flag_head_];
        if (f.sets_mac) { mac = f.mac; status = (status & ~0x3u) | (f.status & 0x3u); status |= f.status & 0xC0u; }
        if (f.sets_clip) clip = f.clip;
        flag_head_ = (flag_head_ + 1) & 7;
        --flag_count_;
    }
    if (qp_due_ <= cycle_) LandNow();
}

/* Where a run stands between pairs. */
struct VuRunState {
    std::uint32_t pc = 0;
    std::uint32_t delayed = ~0u;    // a branch the pair before took: where the next pair goes after it
    bool stopping = false;          // the pair before had E: this one is the last
    std::uint64_t count = 0;        // pairs run
    bool done = false;              // the program has ended
    /* For a block that goes straight on at a jump to a register's address (PS2HOST_VU_JUMP, VuCoreT::JumpOn):
       the block table of the program the run is in (Vu::RunCompiled sets it as it enters one), and what
       RunCompiled must know of the programs entered without it - how many, and where and at which pair count
       the last began - to count and to end the run as if it had entered each itself. */
    const void* table = nullptr;    // const VuBlock*, a block (or none) for each pair address
    const void* program = nullptr;  // const VuCompiled*
    std::uint32_t hops = 0;         // programs entered straight on since RunCompiled last looked
    std::uint32_t hop_pc = 0;       // the last of them: where it was entered...
    std::uint64_t hop_count = 0;    // ...and the pairs run by then
};

/* A block of a compiled program: pairs run in a line from its first, the
   run's state then left where it goes next (s.pc), or done. With clang a
   block saves no registers for its caller (preserve_none): Windows' own
   convention had every block save eight general and ten vector registers
   and put them back, for the one small loop that calls it (Vu::RunCompiled),
   which keeps its few values itself. */
#if defined(__clang__) && defined(__x86_64__)
#define PS2HOST_VU_BLOCK __attribute__((preserve_none, no_stack_protector))
#else
#define PS2HOST_VU_BLOCK
#endif
using VuBlock = void (PS2HOST_VU_BLOCK*)(Vu& vu, VuRunState& state, std::uint64_t limit);
/* How a block goes on to the next where the generator knows which it is (the
   pair after it, a branch's target): straight into it, as Vu::RunCompiled's
   loop would have called it next - it starts only with as many pairs left
   as it has, and returns to that loop otherwise. 2.5 frames of a race's VU1
   work entered 700,000 blocks, each through the loop and a call it could
   not foresee. Without clang the loop calls it (PS2HOST_VU_NO_CHAIN defined
   where the blocks are compiled: with clang too - the other builds' way,
   for a test on this one). */
#if defined(__clang__) && defined(__x86_64__) && !defined(PS2HOST_VU_NO_CHAIN)
#define PS2HOST_VU_NEXT(block) [[clang::musttail]] return block(v, s, limit)
#else
#define PS2HOST_VU_NEXT(block) return
#endif
/* Before PS2HOST_VU_NEXT into a block's variant made for a pipeline state (vurecomp.py's Region): what a build
   that does not go straight on must do first - the driver's loop calls the plain block there, which knows
   nothing of that state, so the ready cycles the state stood for are stored (C::StampReady). Nothing where the
   variant is entered. */
#if defined(__clang__) && defined(__x86_64__) && !defined(PS2HOST_VU_NO_CHAIN)
#define PS2HOST_VU_UNCHAINED(...)
#else
#define PS2HOST_VU_UNCHAINED(...) __VA_ARGS__
#endif
/* Where a block returns to Vu::RunCompiled's loop with the run not over and the target not known at generation
   - after the delay slot of a jump to a register's address (JR, JALR), or of a branch pending from before the
   block: straight on into the block the loop would have called next (VuCoreT::JumpOn finds it as the loop
   does, or says no - then the loop does everything, as ever). God of War II's renderers call their routines by
   JALR and each target was recorded as a program of its own: 22 returns to the loop and program lookups a run
   (stage 2's split, 2026-12-15). After the block's state is written back, before its `return`. Builds that do
   not go straight on (PS2HOST_VU_NEXT): nothing - the loop, as ever. */
#if defined(__clang__) && defined(__x86_64__) && !defined(PS2HOST_VU_NO_CHAIN)
#define PS2HOST_VU_JUMP() \
    do { if (const ::ps2host::VuBlock on = C::JumpOn(v, s, limit)) [[clang::musttail]] return on(v, s, limit); } while (0)
#else
#define PS2HOST_VU_JUMP() ((void)0)
#endif

/* A microprogram compiled ahead of time. `code` is what it was compiled
   from, as runs: a count of runs, then for each its byte address in
   instruction memory, its length in words and the words. Its blocks start at
   `starts` (byte addresses, ascending); a run goes from block to block while
   the next starts one of them, and to the interpreter otherwise. */
struct VuCompiled {
    int unit;                       // 0: VU0, 1: VU1
    std::uint32_t entry;            // where a run it was recorded from started
    const std::uint32_t* code;
    const std::uint32_t* starts;
    const VuBlock* blocks;
    std::uint32_t block_count;
    const VuBlock* fast_blocks = nullptr;   // the same without MAC and STATUS (--vu-fast), or none
    // An image from the game's files (vu_static.py), enterable at every pair: each pair a block of its own, a
    // run's block entered and left at every one (God of War II: 10-20 ns a pair against 3-4 in a recorded
    // program's, 2026-11-26). --vu-record records a run that goes into one, for a program of its own.
    bool every_pair = false;
};
/* Adds one to those Vu::Run looks for (the generated file does, as it starts). */
void RegisterVuProgram(const VuCompiled* program);
/* VU FLOAT (2026-12-05; the maintainer: the PCSX2-like float a player's option, on by default where a game has
   it): the same generated files compiled a second time with PS2HOST_VU_RELAXED_VARIANT=1 (ps2_add_port, game.json
   "vu_float_option": true) - VuCoreT<1>'s FMACs in plain IEEE arithmetic, no clamps (vu_math.h's RELAXED), in a
   namespace of their own. Their VU1 programs are registered here; UseRelaxedVuPrograms (at start, before any run:
   the setting vu_float, a restart to change it) puts them in place of the exact ones. VU0's stay exact (its
   programs' results may reach the game's logic). */
void RegisterVuProgramRelaxed(const VuCompiled* program);

#ifndef PS2HOST_VU_RELAXED_VARIANT
#define PS2HOST_VU_RELAXED_VARIANT 0
#endif
#if PS2HOST_VU_RELAXED_VARIANT
#define PS2HOST_VU_GENERATED vu_generated_relaxed
#else
#define PS2HOST_VU_GENERATED vu_generated
#endif
/* The generated code's VuCore: the exact one, or (VU FLOAT's second compile, or the PS2_VU_RELAXED test build) the
   relaxed. A template, so the two are two types and their inline steps two sets of functions. */
#define PS2HOST_VU_CORE ps2host::VuCoreT<(PS2HOST_VU_RELAXED_VARIANT || PS2_VU_RELAXED) ? 1 : 0>

/* The host tests' choice of JumpsMode (VuJumpsStraightOn: fast runs with and without the straight-on jumps side by
   side); -1, never set outside the tests: the environment's. */
inline int g_vu_jumps_for_tests = -1;

template <int Relaxed>
struct VuCoreT {
    using u32 = Vu::u32;
    using u64 = Vu::u64;
    using Pending = Vu::Pending;    // what the generated code holds a pair's lower writes in
    static constexpr u32 kNone = ~0u;
    static constexpr int kFmacLatency = 4;

    // ------------------------------------------------------------ stalls
    static PS2HOST_VU_INLINE u64& Cycle(Vu& v) { return v.cycle_; }
    /* A block's start (PS2_VU_ENTRY_STATS, a measurement; nothing otherwise): whether the pipeline is quiet here -
       every VF/ACC write landed by `cycle`, no Q or P result due later, no flags waiting to land - counted per
       block for --vu-bench (VuEntryStats, vu.cpp). */
    static PS2HOST_VU_INLINE void NoteEntry(const Vu& v, u64 cycle, const void* block, u32 pairs, u32 pc) {
#if PS2_VU_ENTRY_STATS
        // The entry state: what is still in flight and in how many cycles it lands (a microVU-like block variant
        // would be compiled for one) - hashed, FNV-1a.
        u64 state = 1469598103934665603ull;
        const auto mix = [&state](u64 x) { state = (state ^ x) * 1099511628211ull; };
        bool quiet = true;
        if (v.q_busy_ && v.q_ready_ > cycle) quiet = false, mix(0x10000 | (v.q_ready_ - cycle));
        if (v.p_busy_ && v.p_ready_ > cycle) quiet = false, mix(0x20000 | (v.p_ready_ - cycle));
        for (u32 i = 0; i < v.flag_count_; ++i) {
            const auto& f = v.flag_queue_[(v.flag_head_ + i) & 7];
            if (f.ready > cycle) quiet = false, mix(0x30000 | (u64(i) << 8) | (f.ready - cycle));
        }
        for (int r = 0; r < 32; ++r)
            for (int lane = 0; lane < 4; ++lane)
                if (v.vf_ready_[r][lane] > cycle) quiet = false, mix((u64(r) << 12) | (u64(lane) << 8) | (v.vf_ready_[r][lane] - cycle));
        VuNoteEntry(block, pairs, pc, quiet, quiet ? 0 : state);
#else
        (void)v, (void)cycle, (void)block, (void)pairs, (void)pc;
#endif
    }
    /* PS2_VU_WHATIF_NOPIPE (a measurement build, host/CMakeLists.txt; WRONG timing and flag timing - an upper bound
       only): no VF stall waits, no ready cycles stored, flags landed at once instead of queued - what a static
       pipeline resolved at compile time could save at most (B2, 2026-12-06). */
    static PS2HOST_VU_INLINE void Wait(u64& t, const Vu& v, int reg, int lane) {
#if PS2_VU_WHATIF_NOPIPE
        (void)t, (void)v, (void)reg, (void)lane;
#else
        t = std::max(t, v.vf_ready_[reg][lane]);
#endif
    }
    /* The stalls vurecomp.py works out itself (stall_plan, 2026-12-15) - the same waits as Wait's, without the
       look at vf_ready_. Stall: the pair waits `cycles` for certain - a field (or Q, or P) the block's own pair
       set a known number of cycles before. WaitUntil: a field the block's pair N wrote, against that pair's issue
       cycle kept in a local (`ready` = it + 4), where a stall in between leaves the distance open. */
    static PS2HOST_VU_INLINE void Stall(u64& t, int cycles) {
#if PS2_VU_WHATIF_NOPIPE
        (void)t, (void)cycles;
#else
        t += u64(cycles);
#endif
    }
    static PS2HOST_VU_INLINE void WaitUntil(u64& t, u64 ready) {
#if PS2_VU_WHATIF_NOPIPE
        (void)t, (void)ready;
#else
        t = std::max(t, ready);
#endif
    }
    /* A field's ready cycle put back into the Vu (vurecomp.py's Region, PS2_VU_ENTRY_STATES): a block entered
       with a pipeline state the generator worked out has no ready cycle here for the fields that state lists in
       flight - where it leaves that knowledge behind (to the driver, a steady loop, a block made without it, or
       before it returns without starting) it stores what the pair that wrote the field left out. */
    static PS2HOST_VU_INLINE void StampReady(Vu& v, int reg, u32 dest, u64 ready) {
#if PS2_VU_WHATIF_NOPIPE
        (void)v, (void)reg, (void)dest, (void)ready;
#else
        for (int lane = 0; lane < 4; ++lane)
            if (dest & (8u >> lane)) v.vf_ready_[reg][lane] = ready;
#endif
    }
    static PS2HOST_VU_INLINE void WaitQ(u64& t, const Vu& v) { if (v.q_busy_) t = std::max(t, v.q_ready_); }
    static PS2HOST_VU_INLINE void WaitP(u64& t, const Vu& v) { if (v.p_busy_) t = std::max(t, v.p_ready_); }
    /* Compiled code lands the flags lazily: an FMAC's flags arrive four
       cycles after it, and landing them at every pair (as the interpreter
       does) was a loop of thirty instructions a pair. Nothing sees the
       landed flags but the lower instructions that read or write them
       (Mac, Status, Clip below), and they land first whatever has arrived
       by now - so they see what eager landing would have left, in the same
       order. A full queue lands what has arrived before taking more, and a
       run lands everything as it ends (Run's LandAll). Q and P still land
       here. */
    /* The cycle is the block's own (a local the generated code keeps, and
       writes back to cycle_ as it leaves): MSVC read cycle_ again after every
       store otherwise. LandNow reads cycle_, so it is written back first. */
    static PS2HOST_VU_INLINE void Issue(Vu& v, u64& cycle, u64 t) {
        cycle = t;
        if (v.qp_due_ <= t) {
            v.cycle_ = t;
            v.LandNow();
        }
    }
    /* Issue for a pair that neither reads Q or P nor starts what sets them
       (vurecomp.py: they land at the next pair that does - the same values
       wherever they are read). */
    static PS2HOST_VU_INLINE void IssueAt(u64& cycle, u64 t) { cycle = t; }
    static PS2HOST_VU_INLINE void LandFlags(Vu& v, u64 cycle) {
#if PS2_VU_WHATIF_NOPIPE
        (void)v, (void)cycle;
        return;
#endif
        while (v.flag_count_ && v.flag_queue_[v.flag_head_].ready <= cycle) {
            const Vu::FlagWrite& f = v.flag_queue_[v.flag_head_];
            if (f.sets_mac) {
                v.mac = f.mac;
                v.status = (v.status & ~0x3u) | (f.status & 0x3u);
                v.status |= f.status & 0xC0u;
            }
            if (f.sets_clip) v.clip = f.clip;
            v.flag_head_ = (v.flag_head_ + 1) & 7;
            --v.flag_count_;
        }
    }

    // ------------------------------------------------------------ lower
    static PS2HOST_VU_INLINE u32 Vi(const Vu& v, u32 r) { return v.regs.vc[r]; }
    /* setvi: only VI1-VI15 (the generator leaves out the others). */
    static PS2HOST_VU_INLINE void SetVi(Vu& v, u32 r, u32 value) { v.regs.vc[r] = value & 0xFFFF; }
    static PS2HOST_VU_INLINE u32* Quad(Vu& v, u32 address) {
        return reinterpret_cast<u32*>(v.data.data() + std::size_t(address & v.data_mask_) * 16);
    }
    static PS2HOST_VU_INLINE void Load(Vu& v, Vu::Pending& out, u32 address, int it, u32 dest) {
        const u32* q = Quad(v, address);
        out.vf = it;
        out.lanes = dest;
        std::memcpy(out.value, q, 16);
    }
    /* LQ / LQI / LQD straight into VF `it` where the pair's upper neither reads nor writes it (vurecomp.py's
       direct_loads): held to the pair's end (Load, Finish) it would land the same - the same fields, ready at
       the issue cycle + 4 as Finish stamps them - without the Pending and its blend (2026-11-23). VF0 stays. */
    static PS2HOST_VU_INLINE void LoadNow(Vu& v, u64 cycle, u32 address, int it, u32 dest) {
        if (it <= 0) return;
        const u32* q = Quad(v, address);
        const u64 ready = cycle + kFmacLatency;
#if PS2RT_VU_SSE
        // The register whole, as Finish writes it: fields stored one by one and the register then read whole by
        // the next operation is a store the processor cannot forward (God of War II's 0x0CD8: LQ.xyz, then ITOF of
        // the whole VF, every vertex - 8.8 % of VU1's steps, P1 2026-12-05).
        __m128i* to = reinterpret_cast<__m128i*>(v.regs.vf[it]);
        const __m128i value = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
        if (dest == 15) {
            _mm_storeu_si128(to, value);
#if defined(__AVX2__)
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(v.vf_ready_[it]),
                                _mm256_set1_epi64x(static_cast<long long>(ready)));
            return;
#endif
        } else {
            _mm_storeu_si128(to, Blend(LaneMask(dest), value, _mm_loadu_si128(to)));
        }
        for (int lane = 0; lane < 4; ++lane)
            if (dest & (8u >> lane)) v.vf_ready_[it][lane] = ready;
        return;
#endif
        for (int lane = 0; lane < 4; ++lane)
            if (dest & (8u >> lane)) {
                v.regs.vf[it][lane] = q[lane];
                v.vf_ready_[it][lane] = ready;
            }
    }
    /* LoadNow without the ready cycles: where vurecomp.py finds that nothing can check them before the fields
       have landed (ready_stores with a stall_plan: no check on memory within three pairs, no way out of the
       block) - an older ready cycle left in place is a landed one too. */
    static PS2HOST_VU_INLINE void LoadOnly(Vu& v, u32 address, int it, u32 dest) {
        if (it <= 0) return;
        const u32* q = Quad(v, address);
#if PS2RT_VU_SSE
        __m128i* to = reinterpret_cast<__m128i*>(v.regs.vf[it]);
        const __m128i value = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
        _mm_storeu_si128(to, dest == 15 ? value : Blend(LaneMask(dest), value, _mm_loadu_si128(to)));
#else
        for (int lane = 0; lane < 4; ++lane)
            if (dest & (8u >> lane)) v.regs.vf[it][lane] = q[lane];
#endif
    }
    /* Whether Clean leaves all four fields as they are: no infinity or NaN
       exponent, and no denormal (a zero exponent with a mantissa). */
    static PS2HOST_VU_INLINE bool Clean4(const u32* q) {
#if PS2RT_VU_SSE
        const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
        const __m128i exponent = _mm_and_si128(x, _mm_set1_epi32(0x7F800000));
        const __m128i zero = _mm_setzero_si128();
        const __m128i huge = _mm_cmpeq_epi32(exponent, _mm_set1_epi32(0x7F800000));
        const __m128i denormal = _mm_andnot_si128(
            _mm_cmpeq_epi32(_mm_and_si128(x, _mm_set1_epi32(0x007FFFFF)), zero), _mm_cmpeq_epi32(exponent, zero));
        return _mm_movemask_epi8(_mm_or_si128(huge, denormal)) == 0;
#else
        for (int lane = 0; lane < 4; ++lane)
            if (lifted::Clean(q[lane]) != q[lane]) return false;
        return true;
#endif
    }
    template <u32 Dest>
    static PS2HOST_VU_INLINE void Store(Vu& v, u32 address, int fs) {
        u32* q = Quad(v, address);
        const u32* from = v.regs.vf[fs];
#if PS2RT_VU_SSE
        if constexpr (Dest == 15) {             // the quadword in one move (MSVC made four of the fields)
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q), _mm_loadu_si128(reinterpret_cast<const __m128i*>(from)));
            return;
        }
#endif
        if constexpr ((Dest & 8) != 0) q[0] = from[0];
        if constexpr ((Dest & 4) != 0) q[1] = from[1];
        if constexpr ((Dest & 2) != 0) q[2] = from[2];
        if constexpr ((Dest & 1) != 0) q[3] = from[3];
    }
    /* ILW, ILWR: the first lane dest names (the generator gives it). */
    static PS2HOST_VU_INLINE u32 Word(Vu& v, u32 address, int lane) { return Quad(v, address)[lane]; }
    template <u32 Dest>
    static PS2HOST_VU_INLINE void StoreVi(Vu& v, u32 address, u32 it) {     // ISW, ISWR
        u32* q = Quad(v, address);
        const u32 value = v.regs.vc[it] & 0xFFFF;
        if constexpr ((Dest & 8) != 0) q[0] = value;
        if constexpr ((Dest & 4) != 0) q[1] = value;
        if constexpr ((Dest & 2) != 0) q[2] = value;
        if constexpr ((Dest & 1) != 0) q[3] = value;
    }
    /* StoreVi with the VI's value given (a steady function's VI in a local: vurecomp's steady_vi_locals). */
    template <u32 Dest>
    static PS2HOST_VU_INLINE void StoreViValue(Vu& v, u32 address, u32 vi) {
        u32* q = Quad(v, address);
        const u32 value = vi & 0xFFFF;
        if constexpr ((Dest & 8) != 0) q[0] = value;
        if constexpr ((Dest & 4) != 0) q[1] = value;
        if constexpr ((Dest & 2) != 0) q[2] = value;
        if constexpr ((Dest & 1) != 0) q[3] = value;
    }
    static PS2HOST_VU_INLINE void Mfp(Vu& v, Vu::Pending& out, int it, u32 dest) {
        out.vf = it;
        out.lanes = dest;
        for (u32& x : out.value) x = v.p;
    }
    static PS2HOST_VU_INLINE u32 Top(const Vu& v) { return v.top; }
    static PS2HOST_VU_INLINE u32 Itop(const Vu& v) { return v.itop; }
    static void Kick(Vu& v, u32 address) { v.Kick(address); }
    /* Through macro mode's COP2 (MOVE, MR32, MTIR, MFIR, the R register, DIV,
       SQRT, RSQRT), its writes held back to the pair's end. */
    static void ThroughCop2(Vu& v, Vu::Pending& out, u32 word, int it, u32 dest) {
        u32 before_vc[32], before_vf[4];
        std::memcpy(before_vc, v.regs.vc, sizeof before_vc);
        std::memcpy(before_vf, v.regs.vf[it], sizeof before_vf);
        lifted::Cop2(v.regs, 0x4A000000u | (word & 0x01FFFFFF));
        if (std::memcmp(before_vf, v.regs.vf[it], sizeof before_vf) != 0) {
            out.vf = it;
            out.lanes = dest;
            std::memcpy(out.value, v.regs.vf[it], 16);
            std::memcpy(v.regs.vf[it], before_vf, sizeof before_vf);
        }
        if (std::memcmp(before_vc, v.regs.vc, sizeof before_vc) != 0) {
            out.vc = true;
            std::memcpy(out.vc_after, v.regs.vc, sizeof out.vc_after);
            std::memcpy(v.regs.vc, before_vc, sizeof before_vc);
        }
    }
    /* The lower operations macro mode shares, as ThroughCop2 would leave
       them: a vector write held back only if it changes the register, a VI
       write only if it changes the VI, Q's next value set. */
#if PS2RT_VU_SSE
    /* Dest's fields as a lane mask (x the first lane). Registers are read
       and written whole, as 16 bytes: a field stored alone and the register
       then read whole is a store the processor cannot forward (a stall of a
       dozen cycles or more, every time). */
    static PS2HOST_VU_INLINE __m128i LaneMask(u32 dest) {
        return _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32(int(dest)), _mm_set_epi32(1, 2, 4, 8)),
                               _mm_set_epi32(1, 2, 4, 8));
    }
    static PS2HOST_VU_INLINE __m128i Blend(__m128i mask, __m128i taken, __m128i kept) {
        return _mm_or_si128(_mm_and_si128(mask, taken), _mm_andnot_si128(mask, kept));
    }
    static PS2HOST_VU_INLINE void HoldVf(Vu& v, Vu::Pending& out, int it, u32 dest, __m128i value) {
        if (it == 0) return;
        const __m128i before = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v.regs.vf[it]));
        const __m128i after = Blend(LaneMask(dest), value, before);
        if (_mm_movemask_epi8(_mm_cmpeq_epi32(after, before)) == 0xFFFF) return;
        out.vf = it;
        out.lanes = dest;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out.value), after);
    }
    static PS2HOST_VU_INLINE void Move(Vu& v, Vu::Pending& out, int it, int fs, u32 dest) {
        HoldVf(v, out, it, dest, _mm_loadu_si128(reinterpret_cast<const __m128i*>(v.regs.vf[fs])));
    }
    static PS2HOST_VU_INLINE void Mr32(Vu& v, Vu::Pending& out, int it, int fs, u32 dest) {
        HoldVf(v, out, it, dest, _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v.regs.vf[fs])),
                                                   _MM_SHUFFLE(0, 3, 2, 1)));
    }
#else
    static PS2HOST_VU_INLINE void HoldVf(Vu& v, Vu::Pending& out, int it, u32 dest, const u32 value[4]) {
        if (it == 0) return;
        u32 after[4];
        std::memcpy(after, v.regs.vf[it], 16);
        for (int lane = 0; lane < 4; ++lane)
            if (dest & (8u >> lane)) after[lane] = value[lane];
        if (std::memcmp(after, v.regs.vf[it], 16) == 0) return;
        out.vf = it;
        out.lanes = dest;
        std::memcpy(out.value, after, 16);
    }
    static PS2HOST_VU_INLINE void Move(Vu& v, Vu::Pending& out, int it, int fs, u32 dest) {
        const u32 value[4] = {v.regs.vf[fs][0], v.regs.vf[fs][1], v.regs.vf[fs][2], v.regs.vf[fs][3]};
        HoldVf(v, out, it, dest, value);
    }
    static PS2HOST_VU_INLINE void Mr32(Vu& v, Vu::Pending& out, int it, int fs, u32 dest) {
        const u32* a = v.regs.vf[fs];
        const u32 value[4] = {a[1], a[2], a[3], a[0]};
        HoldVf(v, out, it, dest, value);
    }
#endif
    /* An upper write of Dest's fields into `reg`, clean or not: nothing to
       note now (the FMACs clamp whatever they do not know clean: Fmac). */
    template <u32 Dest>
    static PS2HOST_VU_INLINE void Wrote(Vu&, int, bool) {}
    static PS2HOST_VU_INLINE void Mfir(Vu& v, Vu::Pending& out, int it, int is, u32 dest) {
        u32 x = v.regs.vc[is] & 0xFFFF;
        if (x & 0x8000) x |= 0xFFFF0000u;
#if PS2RT_VU_SSE
        HoldVf(v, out, it, dest, _mm_set1_epi32(int(x)));
#else
        const u32 value[4] = {x, x, x, x};
        HoldVf(v, out, it, dest, value);
#endif
    }
    /* MTIR: VI1-VI15 only (the generator leaves out the others). */
    static PS2HOST_VU_INLINE void Mtir(Vu& v, Vu::Pending& out, int it, int fs, int fsf) {
        const u32 value = v.regs.vf[fs][fsf] & 0xFFFF;
        if (value == v.regs.vc[it]) return;
        out.vi = it;
        out.vi_value = value;
    }
    static PS2HOST_VU_INLINE void Divide(Vu::Pending& out, u32 q, int latency) {
        out.q_set = true;
        out.q_value = q;
        out.q_latency = latency;
    }
#if PS2RT_VU_SSE
    /* DIV and SQRT in single precision: one operation on clean operands,
       rounded once to single precision, is the model's double one narrowed
       (53 bits >= 2 x 24 + 2 for the nearest; toward zero, twice is once),
       and the result cleaned as Result does. Clamp: Clean of an operand
       going into arithmetic under DAZ (a VU run: VuRounding). */
    static PS2HOST_VU_INLINE u32 Clamp(u32 bits) {
        return (bits & 0x7F800000u) == 0x7F800000u ? (bits & lifted::kSign) | lifted::kMax : bits;
    }
    static PS2HOST_VU_INLINE u32 Div(const Vu& v, int fs, int fsf, int ft, int ftf) {
        const u32 num = v.regs.vf[fs][fsf], den = v.regs.vf[ft][ftf];
        if ((den & 0x7F800000u) == 0) return ((num ^ den) & lifted::kSign) | lifted::kMax;   // Value(den) == 0
        const __m128 q = _mm_div_ss(_mm_castsi128_ps(_mm_cvtsi32_si128(int(Clamp(num)))),
                                    _mm_castsi128_ps(_mm_cvtsi32_si128(int(Clamp(den)))));
        return lifted::Clean(u32(_mm_cvtsi128_si32(_mm_castps_si128(q))));
    }
    static PS2HOST_VU_INLINE u32 Sqrt(const Vu& v, int ft, int ftf) {
        const u32 x = Clamp(v.regs.vf[ft][ftf]) & ~lifted::kSign;
        const __m128 root = _mm_sqrt_ss(_mm_castsi128_ps(_mm_cvtsi32_si128(int(x))));
        return lifted::Clean(u32(_mm_cvtsi128_si32(_mm_castps_si128(root))));
    }
#else
    static PS2HOST_VU_INLINE u32 Div(const Vu& v, int fs, int fsf, int ft, int ftf) {
        const u32 num = v.regs.vf[fs][fsf], den = v.regs.vf[ft][ftf];
        return lifted::Value(den) == 0.0 ? ((num ^ den) & lifted::kSign) | lifted::kMax
                                         : lifted::Result(lifted::Value(num) / lifted::Value(den));
    }
    static PS2HOST_VU_INLINE u32 Sqrt(const Vu& v, int ft, int ftf) {
        return lifted::Result(std::sqrt(std::fabs(lifted::Value(v.regs.vf[ft][ftf]))));
    }
#endif
    static PS2HOST_VU_INLINE u32 Rsqrt(const Vu& v, int fs, int fsf, int ft, int ftf) {
        const u32 num = v.regs.vf[fs][fsf];
        const double root = std::sqrt(std::fabs(lifted::Value(v.regs.vf[ft][ftf])));
        return root == 0.0 ? (num & lifted::kSign) | lifted::kMax : lifted::Result(lifted::Value(num) / root);
    }
    static PS2HOST_VU_INLINE void Efu(Vu::Pending& out, double value, int latency) {
        out.p = true;
        out.p_value = lifted::Result(value);
        out.p_latency = latency;
    }
    static PS2HOST_VU_INLINE void EfuBits(Vu::Pending& out, u32 value, int latency) {
        out.p = true;
        out.p_value = value;
        out.p_latency = latency;
    }
    static PS2HOST_VU_INLINE double Value(const Vu& v, int reg, int lane) {
        return lifted::Value(v.regs.vf[reg][lane]);
    }
    // The flag instructions read and set these (landed first: see Issue).
    static PS2HOST_VU_INLINE u32& Clip(Vu& v, u64 cycle) { LandFlags(v, cycle); return v.clip; }
    static PS2HOST_VU_INLINE u32& ClipLatest(Vu& v) { return v.clip_latest_; }
    static PS2HOST_VU_INLINE u32& Status(Vu& v, u64 cycle) { LandFlags(v, cycle); return v.status; }
    static PS2HOST_VU_INLINE u32& StatusLatest(Vu& v) { return v.status_latest_; }
    static PS2HOST_VU_INLINE u32 Mac(Vu& v, u64 cycle) { LandFlags(v, cycle); return v.mac; }
    /* The landed flags where the queue is known empty (vurecomp.py: Flags). */
    static PS2HOST_VU_INLINE u32& ClipNow(Vu& v) { return v.clip; }
    static PS2HOST_VU_INLINE u32& StatusNow(Vu& v) { return v.status; }
    static PS2HOST_VU_INLINE u32 MacNow(Vu& v) { return v.mac; }
    static PS2HOST_VU_INLINE u32 MacLatest(Vu& v) { return v.mac_latest_; }

    /* The flags as the generator follows them within a block (vurecomp.py:
       Flags). A pair's flags are held in its locals, not queued: the block
       knows which have landed where it reads them. These land them - after
       everything still queued, which is older and has landed too (LandAll
       Flags) - or queue them as the block leaves, those that may not have
       landed yet. */
    static PS2HOST_VU_INLINE void LandAllFlags(Vu& v) { LandFlags(v, ~u64(0)); }
    /* A pair's MAC and STATUS, landed (`status`'s sticky bits with every
       one's before it). */
    static PS2HOST_VU_INLINE void LandMac(Vu& v, u32 mac, u32 status) {
        v.mac = mac;
        v.status = (v.status & ~0x3u) | (status & 0xC3u);
    }
    static PS2HOST_VU_INLINE void LandClip(Vu& v, u32 clip) { v.clip = clip; }
    /* Queued as FinishUpper would have at the pair's issue cycle `at`. */
    static PS2HOST_VU_INLINE void QueueFlags(Vu& v, u64 at, u32 mac, u32 status, u32 clip, bool sets_mac,
                                             bool sets_clip) {
#if PS2_VU_WHATIF_NOPIPE
        (void)at;
        if (sets_mac) LandMac(v, mac, status);
        if (sets_clip) LandClip(v, clip);
        return;
#endif
        if (v.flag_count_ == 8) LandFlags(v, at);
        if (v.flag_count_ < 8) {
            Vu::FlagWrite& f = v.flag_queue_[(v.flag_head_ + v.flag_count_++) & 7];
            f.ready = at + (sets_clip ? u64(g_vu_clip_latency) : u64(kFmacLatency));
            f.mac = mac;
            f.status = status;
            f.clip = clip;
            f.sets_mac = sets_mac;
            f.sets_clip = sets_clip;
            if (sets_clip && g_vu_clip_latency != kFmacLatency) v.SortLastFlag();
        }
    }

    // ------------------------------------------------------------ upper
#if PS2RT_VU_SSE
    /* An FMAC operation: Op (vu_math.h's), Operand (0-3 a lane of ft, 4 Q,
       5 I, 6 ft), into To (-1 ACC; 0 VF0, which stays: the result goes to
       discarded_, for the flags). Flags 1 sets the flags as Flags<To, Dest>
       would after it, 2 as StickyFlags<To, Dest> - from the result as it
       is, not read back from where it went. */
    template <int Op, int Operand, int To, u32 Dest, int Known = 0, int SetFlags = 0>
    static PS2HOST_VU_INLINE void Fmac(Vu& v, int fs, int ft) {
        lifted::Context& c = v.regs;
        __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c.vf[fs]));
        __m128i b;
        if constexpr (Operand == 6) b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c.vf[ft]));
        else if constexpr (Operand == 4) b = _mm_set1_epi32(int(c.vc[lifted::kRegQ]));
        else if constexpr (Operand == 5) b = _mm_set1_epi32(int(c.vc[lifted::kRegI]));
        else b = _mm_set1_epi32(int(c.vf[ft][Operand]));
        // Cleaned here where the block does not know them clean; LanesSse
        // then cleans neither. A run has DAZ and FTZ on (VuRounding): clamped
        // is clean enough (ClampLanes, four instructions), here and for the
        // result - and a clean field clamped is the field itself, so every
        // operand not known clean is clamped, with no record kept of which
        // registers a run has found clean (testing and keeping that record
        // in memory, operand by operand, cost more than the clamps: 12% of
        // the VU bench). MAX and MINI take their operands as they are.
        // (Relaxed - VU FLOAT's PCSX2-like code: no clamps, vu_math.h's plain IEEE lanes.)
        constexpr bool kRaw = Op == lifted::kMax_ || Op == lifted::kMini || Relaxed != 0;
        if constexpr ((Known & 1) == 0 && !kRaw) a = lifted::ClampLanes(a);
        if constexpr ((Known & 2) == 0 && !kRaw) b = lifted::ClampLanes(b);
        // ACC as the operands (MADD, MSUB read it): the same.
        __m128i acc = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c.vacc));
        if constexpr ((Known & 4) == 0 && (Op == lifted::kMadd || Op == lifted::kMsub) && Relaxed == 0)
            acc = lifted::ClampLanes(acc);
        const __m128i result = lifted::LanesSse<Op, Known | 7, true, false, Relaxed>(a, b, acc);
        if constexpr (SetFlags == 1) FlagsOf<Dest>(v, result);
        else if constexpr (SetFlags == 2) StickyFlagsOf<Dest>(v, result);
        else if constexpr (SetFlags == 3) MacFlagsOf<Dest>(v, result);
        if constexpr (To == 0) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(v.discarded_), result);
            return;
        } else if constexpr (Dest == 0) {
            return;
        } else {
            u32* to = To < 0 ? c.vacc : c.vf[To];
            if constexpr (Dest == 15) {             // all four: no blend (MSVC kept it, a mask of all ones)
                _mm_storeu_si128(reinterpret_cast<__m128i*>(to), result);
                return;
            }
            const __m128i mask = _mm_set_epi32((Dest & 1) ? -1 : 0, (Dest & 2) ? -1 : 0, (Dest & 4) ? -1 : 0,
                                               (Dest & 8) ? -1 : 0);
            const __m128i old = _mm_loadu_si128(reinterpret_cast<const __m128i*>(to));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(to),
                             _mm_or_si128(_mm_and_si128(mask, result), _mm_andnot_si128(mask, old)));
        }
    }
#else
    template <int Op, int Operand, int To, u32 Dest, int Known = 0, int SetFlags = 0>
    static void Fmac(Vu& v, int fs, int ft) {
        lifted::FmacOp f;
        f.op = Op;
        f.operand = Operand;
        f.to_acc = To < 0;
        f.fd = To > 0 ? u32(To) : 0;
        f.fs = u32(fs);
        f.ft = u32(ft);
        f.dest = Dest;
        if constexpr (To == 0) lifted::FmacResult(v.regs, f, v.discarded_);
        else lifted::RunFmac(v.regs, f);
        if constexpr (SetFlags == 1) Flags<To, Dest>(v);
        else if constexpr (SetFlags == 2) StickyFlags<To, Dest>(v);
        else if constexpr (SetFlags == 3) MacFlags<To, Dest>(v);
    }
#endif
    /* Macro mode's COP2 operations, as it runs them (vu0.cpp's Cop2), without
       finding which each time. */
    template <u32 Dest>
    static PS2HOST_VU_INLINE void Opmula(Vu& v, int fs, int ft) {
#if PS2RT_VU_SSE
        const __m128i a = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v.regs.vf[fs])),
                                            _MM_SHUFFLE(3, 0, 2, 1));
        const __m128i b = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v.regs.vf[ft])),
                                            _MM_SHUFFLE(3, 1, 0, 2));
        __m128i* acc = reinterpret_cast<__m128i*>(v.regs.vacc);
        const __m128i product = lifted::LanesSse<lifted::kMul, 0, true, false, Relaxed>(a, b, _mm_setzero_si128());
        _mm_storeu_si128(acc, Blend(LaneMask(Dest & 14), product, _mm_loadu_si128(acc)));
#else
        const u32 *a = v.regs.vf[fs], *b = v.regs.vf[ft];
        const u32 out[3] = {lifted::Result(lifted::Value(a[1]) * lifted::Value(b[2])),
                            lifted::Result(lifted::Value(a[2]) * lifted::Value(b[0])),
                            lifted::Result(lifted::Value(a[0]) * lifted::Value(b[1]))};
        if constexpr ((Dest & 8) != 0) v.regs.vacc[0] = out[0];
        if constexpr ((Dest & 4) != 0) v.regs.vacc[1] = out[1];
        if constexpr ((Dest & 2) != 0) v.regs.vacc[2] = out[2];
#endif
    }
#if PS2RT_VU_SSE
    /* The same lanes at once: a.yzx times b.zxy, from ACC (LanesSse's MSUB,
       the model's number; lane w is worked and dropped). */
    template <u32 Dest>
    static PS2HOST_VU_INLINE void Opmsub(Vu& v, int fd, int fs, int ft) {
        const __m128i a = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v.regs.vf[fs])),
                                            _MM_SHUFFLE(3, 0, 2, 1));
        const __m128i b = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v.regs.vf[ft])),
                                            _MM_SHUFFLE(3, 1, 0, 2));
        const __m128i acc = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v.regs.vacc));
        const __m128i result = lifted::LanesSse<lifted::kMsub, 0, true, false, Relaxed>(a, b, acc);
        if (fd == 0) {                                  // the flags' alone
            _mm_storeu_si128(reinterpret_cast<__m128i*>(v.discarded_),
                             _mm_and_si128(result, _mm_set_epi32(0, -1, -1, -1)));
            return;
        }
        u32* to = v.regs.vf[fd];
        const __m128i mask = _mm_set_epi32(0, (Dest & 2) ? -1 : 0, (Dest & 4) ? -1 : 0, (Dest & 8) ? -1 : 0);
        const __m128i old = _mm_loadu_si128(reinterpret_cast<const __m128i*>(to));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(to),
                         _mm_or_si128(_mm_and_si128(mask, result), _mm_andnot_si128(mask, old)));
    }
#else
    template <u32 Dest>
    static PS2HOST_VU_INLINE void Opmsub(Vu& v, int fd, int fs, int ft) {
        const u32 *a = v.regs.vf[fs], *b = v.regs.vf[ft];
        const u32* acc = v.regs.vacc;
        const u32 out[3] = {lifted::Binary(lifted::kMsub, a[1], b[2], acc[0]),
                            lifted::Binary(lifted::kMsub, a[2], b[0], acc[1]),
                            lifted::Binary(lifted::kMsub, a[0], b[1], acc[2])};
        if (fd == 0) {                                  // the flags' alone
            for (int lane = 0; lane < 3; ++lane) v.discarded_[lane] = out[lane];
            v.discarded_[3] = 0;
            return;
        }
        if constexpr ((Dest & 8) != 0) v.regs.vf[fd][0] = out[0];
        if constexpr ((Dest & 4) != 0) v.regs.vf[fd][1] = out[1];
        if constexpr ((Dest & 2) != 0) v.regs.vf[fd][2] = out[2];
    }
#endif
    /* ITOF0/4/12/15 (Shift 0-3), FTOI the same, ABS: into ft (VF0 stays). */
    template <u32 Dest, int Shift>
    static PS2HOST_VU_INLINE void Itof(Vu& v, int ft, int fs) {
#if PS2RT_VU_SSE && !PS2RT_VU_SSE2NEON
        // The four at once: the integer to a float (one rounding, MXCSR's - VuRounding's, as the double path's
        // narrowing), then times 2^-0/4/12/15, exact (a 32-bit integer so scaled is never past the largest
        // float nor below the smallest normal one) - the same bits as lifted::Result's, with no infinity and no
        // denormal for it to clamp, and 0 as +0. Lane by lane through doubles it was 12 instructions and two
        // branches a field (God of War II's 0x3580 renderer, 2026-11-26).
        static constexpr float kInverse[4] = {1.0f, 1.0f / 16.0f, 1.0f / 4096.0f, 1.0f / 32768.0f};
        if (ft == 0) return;
        const __m128 x = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v.regs.vf[fs])));
        const __m128i value = _mm_castps_si128(_mm_mul_ps(x, _mm_set1_ps(kInverse[Shift])));
        __m128i* to = reinterpret_cast<__m128i*>(v.regs.vf[ft]);
        if constexpr (Dest == 15) _mm_storeu_si128(to, value);
        else _mm_storeu_si128(to, Blend(LaneMask(Dest), value, _mm_loadu_si128(to)));
        Wrote<Dest>(v, ft, true);
        return;
#endif
        static constexpr double kScale[4] = {1.0, 16.0, 4096.0, 32768.0};
        const u32* a = v.regs.vf[fs];
        u32 out[4];
        for (int lane = 0; lane < 4; ++lane) out[lane] = lifted::Result(double(std::int32_t(a[lane])) / kScale[Shift]);
        WriteVf<Dest>(v, ft, out);
        Wrote<Dest>(v, ft, true);
    }
    template <u32 Dest, int Shift>
    static PS2HOST_VU_INLINE void Ftoi(Vu& v, int ft, int fs) {
#if PS2RT_VU_SSE
        // Clean, times a power of two (exact, or an infinity past the
        // largest), truncated; cvttps2dq gives 0x80000000 for anything past
        // 32 bits, right for negatives, and turned to 0x7FFFFFFF for the
        // positives - lifted::FloatToInt's saturation.
        static constexpr float kScaleF[4] = {1.0f, 16.0f, 4096.0f, 32768.0f};
        if (ft == 0) return;
        const __m128 x = _mm_mul_ps(
            _mm_castsi128_ps(lifted::CleanLanes(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v.regs.vf[fs])))),
            _mm_set1_ps(kScaleF[Shift]));
#if PS2RT_VU_SSE2NEON
        // (NEON's conversion saturates by itself: 0x7FFFFFFF for the positives, 0x80000000 for the negatives -
        // the x86 fix-up below turned the positives back to 0x80000000)
        const __m128i value = _mm_cvttps_epi32(x);
#else
        const __m128i over = _mm_castps_si128(_mm_cmpge_ps(x, _mm_set1_ps(2147483648.0f)));
        const __m128i value = _mm_xor_si128(_mm_cvttps_epi32(x), over);
#endif
        __m128i* to = reinterpret_cast<__m128i*>(v.regs.vf[ft]);
        if constexpr (Dest == 15) _mm_storeu_si128(to, value);
        else _mm_storeu_si128(to, Blend(LaneMask(Dest), value, _mm_loadu_si128(to)));
        Wrote<Dest>(v, ft, false);                      // integers
        return;
#endif
        static constexpr double kScale[4] = {1.0, 16.0, 4096.0, 32768.0};
        const u32* a = v.regs.vf[fs];
        u32 out[4];
        for (int lane = 0; lane < 4; ++lane) out[lane] = lifted::FloatToInt(lifted::Value(a[lane]) * kScale[Shift]);
        WriteVf<Dest>(v, ft, out);
        Wrote<Dest>(v, ft, false);                      // integers
    }
    template <u32 Dest>
    static PS2HOST_VU_INLINE void Abs(Vu& v, int ft, int fs) {
        const u32* a = v.regs.vf[fs];
        u32 out[4];
        for (int lane = 0; lane < 4; ++lane) out[lane] = lifted::Clean(a[lane]) & ~lifted::kSign;
        WriteVf<Dest>(v, ft, out);
        Wrote<Dest>(v, ft, true);
    }
    template <u32 Dest>
    static PS2HOST_VU_INLINE void WriteVf(Vu& v, int reg, const u32 out[4]) {
        if (reg == 0) return;
#if PS2RT_VU_SSE
        __m128i* to = reinterpret_cast<__m128i*>(v.regs.vf[reg]);
        const __m128i value = _mm_set_epi32(int(out[3]), int(out[2]), int(out[1]), int(out[0]));
        if constexpr (Dest == 15) _mm_storeu_si128(to, value);
        else _mm_storeu_si128(to, Blend(LaneMask(Dest), value, _mm_loadu_si128(to)));
#else
        if constexpr ((Dest & 8) != 0) v.regs.vf[reg][0] = out[0];
        if constexpr ((Dest & 4) != 0) v.regs.vf[reg][1] = out[1];
        if constexpr ((Dest & 2) != 0) v.regs.vf[reg][2] = out[2];
        if constexpr ((Dest & 1) != 0) v.regs.vf[reg][3] = out[3];
#endif
    }
    /* Any other upper operation, as macro mode's COP2 runs it. */
    static void Cop2(Vu& v, u32 word) {
        // As Vu::Upper: macro mode's flags in vc[16..17] are not a VU's (it keeps its own).
        const u32 status = v.regs.vc[16], mac = v.regs.vc[17];
        lifted::Cop2(v.regs, 0x4A000000u | (word & 0x01FFFFFF));
        v.regs.vc[16] = status;
        v.regs.vc[17] = mac;
    }
    /* CLIP: fs.xyz against |ft.w| - compared as Clean leaves them: the
       magnitudes of clean floats are in the order of their bits (a
       denormal's is zero, an infinity's or NaN's the largest), and x > |w|
       (x < -|w|) is x positive (negative) with the larger magnitude. */
    static PS2HOST_VU_INLINE u32 CleanMagnitude(u32 bits) {
        const u32 exponent = bits & 0x7F800000u;
        return exponent == 0 ? 0 : exponent == 0x7F800000u ? lifted::kMax : bits & 0x7FFFFFFFu;
    }
#if PS2RT_VU_SSE
    /* CleanMagnitude on four lanes, and the judgement of fs.xyz against ft.w as bits (x the lowest pair: +x 1,
       -x 2, +y 4 ...) - no branches, no store and reload (ClipJudge and the steady loops' ClipJudgeV were 11 % of
       God of War II's clipping loop 0CD8, P1's profile 2026-12-13). The magnitudes are at most 0x7F800000:
       compared as signed. */
    static PS2HOST_VU_INLINE __m128i CleanMagnitudeV(__m128i bits) {
        const __m128i exponent = _mm_and_si128(bits, _mm_set1_epi32(0x7F800000));
        const __m128i magnitude = _mm_and_si128(bits, _mm_set1_epi32(0x7FFFFFFF));
        const __m128i zero = _mm_cmpeq_epi32(exponent, _mm_setzero_si128());
        const __m128i top = _mm_cmpeq_epi32(exponent, _mm_set1_epi32(0x7F800000));
        const __m128i clean = _mm_andnot_si128(zero, magnitude);
        return _mm_or_si128(_mm_andnot_si128(top, clean), _mm_and_si128(top, _mm_set1_epi32(int(lifted::kMax))));
    }
    static PS2HOST_VU_INLINE u32 JudgementV(__m128i fs, __m128i ft) {
        const __m128i w = _mm_shuffle_epi32(CleanMagnitudeV(ft), _MM_SHUFFLE(3, 3, 3, 3));
        const u32 out = u32(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(CleanMagnitudeV(fs), w)))) & 7u;
        const u32 sign = u32(_mm_movemask_ps(_mm_castsi128_ps(fs))) & 7u;
        const auto spread = [](u32 x) { return (x & 1u) | (x & 2u) << 1 | (x & 4u) << 2; };
        return spread(out & ~sign) | spread(out & sign) << 1;
    }
    static PS2HOST_VU_INLINE void ClipJudge(Vu& v, int fs, int ft) {
        const u32 judgement =
            JudgementV(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v.regs.vf[fs])),
                       _mm_loadu_si128(reinterpret_cast<const __m128i*>(v.regs.vf[ft])));
        v.clip_latest_ = ((v.clip_latest_ << 6) | judgement) & 0xFFFFFF;
    }
#else
    static PS2HOST_VU_INLINE void ClipJudge(Vu& v, int fs, int ft) {
        const u32* f = v.regs.vf[fs];
        const u32 w = CleanMagnitude(v.regs.vf[ft][3]);
        u32 judgement = 0;
        for (int lane = 0; lane < 3; ++lane)
            if (CleanMagnitude(f[lane]) > w) judgement |= (f[lane] >> 31 ? 2u : 1u) << (2 * lane);
        v.clip_latest_ = ((v.clip_latest_ << 6) | judgement) & 0xFFFFFF;
    }
#endif
    /* MAC: zero (bits 3-0) and sign (7-4) of each written field, x highest;
       `out` the register the upper wrote (Target: -1 ACC, 0 VF0 - the result
       itself, which VF0 does not keep). */
#if PS2RT_VU_SSE
    /* The four lanes at once: which are zero and which negative, lane x
       the highest bit as the MAC flag has it (the lanes turned round before
       the mask is taken). No Clean, as the interpreter has: every operation
       that sets the flags leaves its fields clean (the FMAC through
       LanesSse, the rest through lifted::Result) - Clean would hand back the
       same bits. */
    template <u32 Dest>
    static PS2HOST_VU_INLINE void FlagsOf(Vu& v, __m128i bits) {
        bits = _mm_shuffle_epi32(bits, _MM_SHUFFLE(0, 1, 2, 3));
        const __m128i magnitude = _mm_and_si128(bits, _mm_set1_epi32(0x7FFFFFFF));
        const u32 zero = u32(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(magnitude, _mm_setzero_si128()))));
        const u32 sign = u32(_mm_movemask_ps(_mm_castsi128_ps(bits)));
        const u32 m = (zero & Dest) | (sign & Dest) << 4;
        const u32 low = ((m & 0xF) ? 1u : 0u) | ((m & 0xF0) ? 2u : 0u);
        v.mac_latest_ = m;
        v.status_latest_ = (v.status_latest_ & ~0x3u) | low | low << 6;
    }
    template <u32 Dest>
    static PS2HOST_VU_INLINE void StickyFlagsOf(Vu& v, __m128i bits) {
        const __m128i magnitude = _mm_and_si128(bits, _mm_set1_epi32(0x7FFFFFFF));
        constexpr u32 kLanes = ((Dest & 8) ? 1u : 0u) | ((Dest & 4) ? 2u : 0u) | ((Dest & 2) ? 4u : 0u) |
                               ((Dest & 1) ? 8u : 0u);
        const u32 zero = u32(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(magnitude, _mm_setzero_si128())))) & kLanes;
        const u32 sign = u32(_mm_movemask_ps(_mm_castsi128_ps(bits))) & kLanes;
        v.status_latest_ |= ((zero ? 1u : 0u) | (sign ? 2u : 0u)) << 6;
    }
    /* MAC alone, for the fast blocks of a program that never reads STATUS
       (vurecomp.py: no_status): STATUS is left as it was - its bits, sticky
       ones and all, were a read and a write of status_latest_ chaining every
       FMAC to the one before. */
    template <u32 Dest>
    static PS2HOST_VU_INLINE void MacFlagsOf(Vu& v, __m128i bits) {
        bits = _mm_shuffle_epi32(bits, _MM_SHUFFLE(0, 1, 2, 3));
        const __m128i magnitude = _mm_and_si128(bits, _mm_set1_epi32(0x7FFFFFFF));
        const u32 zero = u32(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(magnitude, _mm_setzero_si128()))));
        const u32 sign = u32(_mm_movemask_ps(_mm_castsi128_ps(bits)));
        v.mac_latest_ = (zero & Dest) | (sign & Dest) << 4;
    }
#endif
    /* The same for an upper that is not an FMAC (MacFlagsOf). */
    template <int Target, u32 Dest>
    static PS2HOST_VU_INLINE void MacFlags(Vu& v) {
        const u32* out = Target > 0 ? v.regs.vf[Target] : Target == 0 ? v.discarded_ : v.regs.vacc;
#if PS2RT_VU_SSE
        MacFlagsOf<Dest>(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(out)));
#else
        u32 m = 0;
        for (int lane = 0; lane < 4; ++lane) {
            if (!(Dest & (8u >> lane))) continue;
            const u32 bits = lifted::Clean(out[lane]);
            if ((bits & 0x7FFFFFFFu) == 0) m |= 8u >> lane;
            if (bits & 0x80000000u) m |= 0x80u >> lane;
        }
        v.mac_latest_ = m;
#endif
    }
    template <int Target, u32 Dest>
    static PS2HOST_VU_INLINE void Flags(Vu& v) {
        const u32* out = Target > 0 ? v.regs.vf[Target] : Target == 0 ? v.discarded_ : v.regs.vacc;
#if PS2RT_VU_SSE
        FlagsOf<Dest>(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(out)));
#else
        u32 m = 0;
        for (int lane = 0; lane < 4; ++lane) {
            if (!(Dest & (8u >> lane))) continue;
            const u32 bits = lifted::Clean(out[lane]);
            if ((bits & 0x7FFFFFFFu) == 0) m |= 8u >> lane;
            if (bits & 0x80000000u) m |= 0x80u >> lane;
        }
        v.mac_latest_ = m;
        v.status_latest_ = (v.status_latest_ & ~0x3u) | ((m & 0xF) ? 1u : 0u) | ((m & 0xF0) ? 2u : 0u);
        v.status_latest_ |= (v.status_latest_ & 3u) << 6;
#endif
    }

    /* Flags no one can see (vurecomp.py, dead_flags): a later FMAC of the
       block sets them over these before any flag instruction or the block's
       end - but STATUS's sticky bits (6, 7) gather every result's, so those
       are kept. */
    template <int Target, u32 Dest>
    static PS2HOST_VU_INLINE void StickyFlags(Vu& v) {
        const u32* out = Target > 0 ? v.regs.vf[Target] : Target == 0 ? v.discarded_ : v.regs.vacc;
#if PS2RT_VU_SSE
        StickyFlagsOf<Dest>(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(out)));
#else
        u32 zero = 0, sign = 0;
        for (int lane = 0; lane < 4; ++lane) {
            if (!(Dest & (8u >> lane))) continue;
            if ((out[lane] & 0x7FFFFFFFu) == 0) zero = 1;
            if (out[lane] & 0x80000000u) sign = 1;
        }
        v.status_latest_ |= ((zero ? 1u : 0u) | (sign ? 2u : 0u)) << 6;
#endif
    }

    // ------------------------------------------------------------ the pair's end
    /* As Run after the two halves: the lower's held writes (giving way to the
       upper's fields), when the fields land, the flags on their way, Q and P. */
    static PS2HOST_VU_INLINE void Finish(Vu& v, u64& cycle, Vu::Pending& pending, int written, u32 lanes,
                                         bool set_flags, bool sets_mac, bool sets_clip, bool vi0 = true) {
        const u64 ready = cycle + kFmacLatency;
        if (pending.vf > 0) {
            const u32 landing = pending.lanes & ~(written == pending.vf ? lanes : 0u);
#if PS2RT_VU_SSE
            __m128i* to = reinterpret_cast<__m128i*>(v.regs.vf[pending.vf]);
            _mm_storeu_si128(to, Blend(LaneMask(landing),
                                       _mm_loadu_si128(reinterpret_cast<const __m128i*>(pending.value)),
                                       _mm_loadu_si128(to)));
#endif
            for (int lane = 0; lane < 4; ++lane) {
                if (landing & (8u >> lane)) {
#if !PS2RT_VU_SSE
                    v.regs.vf[pending.vf][lane] = pending.value[lane];
#endif
#if !PS2_VU_WHATIF_NOPIPE
                    v.vf_ready_[pending.vf][lane] = ready;
#endif
                }
            }
            (void)ready;
        }
        FinishUpper(v, cycle, written, lanes, set_flags, sets_mac, sets_clip);
        if (pending.q_latency) {
            v.q_next_ = pending.q_set ? pending.q_value
                      : pending.vc    ? pending.vc_after[lifted::kRegQ] : v.regs.vc[lifted::kRegQ];
            v.q_ready_ = cycle + u64(pending.q_latency);
            v.q_busy_ = true;
            v.qp_due_ = std::min(v.qp_due_, v.q_ready_);
            if (pending.vc) pending.vc_after[lifted::kRegQ] = v.regs.vc[lifted::kRegQ];
        }
        if (pending.vc) std::memcpy(v.regs.vc, pending.vc_after, sizeof pending.vc_after);
        if (pending.vi) v.regs.vc[pending.vi] = pending.vi_value;   // (MTIR: never Q, so after Q's as vc's was)
        if (pending.p) {
            v.p_next_ = pending.p_value;
            v.p_ready_ = cycle + u64(pending.p_latency ? pending.p_latency : 1);
            v.p_busy_ = true;
            v.qp_due_ = std::min(v.qp_due_, v.p_ready_);
        }
        if (vi0) End(v, cycle);
        else Next(cycle);
    }
    /* The same for a pair whose lower left nothing (FinishUpper, then End). */
    static PS2HOST_VU_INLINE void FinishUpper(Vu& v, u64 cycle, int written, u32 lanes, bool set_flags,
                                              bool sets_mac, bool sets_clip) {
        const u64 ready = cycle + kFmacLatency;
#if PS2_VU_WHATIF_NOPIPE
        (void)ready, (void)written, (void)lanes;
        if (set_flags && sets_mac) LandMac(v, v.mac_latest_, v.status_latest_);
        if (set_flags && sets_clip) LandClip(v, v.clip_latest_);
        return;
#endif
#if defined(__AVX2__)
        if (written > 0 && lanes == 15)         // all four in a store
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(v.vf_ready_[written]), _mm256_set1_epi64x(static_cast<long long>(ready)));
        else
#endif
        if (written > 0)
            for (int lane = 0; lane < 4; ++lane)
                if (lanes & (8u >> lane)) v.vf_ready_[written][lane] = ready;
        if (set_flags && v.flag_count_ == 8) LandFlags(v, cycle);   // as eager landing would have, at this issue
        if (set_flags && v.flag_count_ < 8) {
            // Straight into the queue's slot (PushFlags, without the copy).
            Vu::FlagWrite& f = v.flag_queue_[(v.flag_head_ + v.flag_count_++) & 7];
            f.ready = ready;
            f.mac = v.mac_latest_;
            f.status = v.status_latest_;
            f.clip = v.clip_latest_;
            f.sets_mac = sets_mac;
            f.sets_clip = sets_clip;
            // A CLIP lands g_vu_clip_latency cycles after its issue (vu.h), to its place in the queue.
            if (sets_clip && g_vu_clip_latency != kFmacLatency) {
                f.ready = cycle + u64(g_vu_clip_latency);
                v.SortLastFlag();
            }
        }
    }
    static PS2HOST_VU_INLINE void End(Vu& v, u64& cycle) {
        v.regs.vc[0] = 0;
        ++cycle;
    }
    /* End where VI0 is known 0 still: a pair after a block's first (which
       ends with End) whose lower is not one of macro mode's COP2 operations
       - nothing else writes VI0 (SetVi leaves it out, Mtir copies it). */
    static PS2HOST_VU_INLINE void Next(u64& cycle) { ++cycle; }

    /* PS2HOST_VU_JUMP's: the block Vu::RunCompiled's loop would call next for the state a block has just written
       back, or null where the loop must do it. As that loop, in its order:
       - the run goes on only with pairs left under the limit;
       - the program the run is in has a block at s.pc: that one (whatever is pending - its first pair sees to
         a branch or an E bit from before it, as when the loop calls it);
       - else another program, where the loop would look one up - nothing pending - and only by what the loop
         itself keeps per address (entered_): found before, instruction memory unchanged since, the same kind
         (fast or not). No entry there, a stale one, none compiled, no block: the loop's (its lookup, the
         recording, the interpreter).
       A program entered at every pair (every_pair: an image from the game's files, a recording with several
       entries) is looked up again by the loop after each of its blocks with no branch pending - a program
       recorded from that address is found before the image. The same here: from such a program, nothing
       pending, its own table is not asked first; with a branch pending, its own table alone (the loop goes on
       in it, and ends the compiled part where it has no block).
       What the loop counts per program entered is left in the state (hops, hop_pc, hop_count) for it.
       PS2HOST_VU_JUMPS=0: always null (every such return to the loop, as before 2026-12-15); =1: null from and
       into a program entered at every pair (the first form of 2026-12-15, to measure the rest apart). */
    static int JumpsMode() {
        static const int mode = [] {
            const char* e = std::getenv("PS2HOST_VU_JUMPS");
            return e && *e == '0' ? 0 : e && *e == '1' ? 1 : 2;
        }();
        const int test = g_vu_jumps_for_tests;
        return test >= 0 ? test : mode;
    }
    static PS2HOST_VU_INLINE VuBlock JumpOn(Vu& v, VuRunState& s, u64 limit) {
        const int mode = JumpsMode();
        if (!mode || s.done || s.count >= limit) return nullptr;
        const u32 size = u32(v.micro.size());
        const u32 index = (s.pc & (size - 1)) / 8;
        const bool pending = s.delayed != kNone;
        const bool everywhere = static_cast<const VuCompiled*>(s.program)->every_pair;
        if (everywhere && mode < 2) return nullptr;
        if (pending || !everywhere)
            if (const VuBlock here = static_cast<const VuBlock*>(s.table)[index]) return here;
        if (pending || s.stopping || s.pc >= size) return nullptr;
        const Vu::Entered& entered = v.entered_[s.pc / 8];
        if (entered.generation != v.micro_generation_ || entered.fast != v.fast || !entered.program) return nullptr;
        const VuCompiled* program = static_cast<const VuCompiled*>(entered.program);
        if (program->every_pair && mode < 2) return nullptr;
        const VuBlock* table = static_cast<const std::vector<VuBlock>*>(entered.table)->data();
        const VuBlock on = table[index];
        if (!on) return nullptr;
        ++s.hops;
        s.hop_pc = s.pc;
        s.hop_count = s.count;
        s.program = program;
        s.table = table;
        return on;
    }
    /* A loop whose pass goes one of several ways (vurecomp.py's steady_arms: God of War II's clipping loop 0x0CD8,
       P1 2026-12-13): PS2HOST_VU_STEADY_ARMS=0 runs its one-path steady function instead (as before), or none.
       Outside the SSE gate: the generated dispatcher calls it on every build; on ARM (sse2neon) the steady
       functions are empty, so the blocks run the loop (agent L 2026-12-13). */
    static bool SteadyArmsOn() {
        static const bool on = [] {
            const char* e = std::getenv("PS2HOST_VU_STEADY_ARMS");
            return !(e && *e == '0');
        }();
        return on;
    }
#if PS2RT_VU_SSE && !PS2RT_VU_SSE2NEON
    // ------------------------------------------------------------ steady loops
    /* A loop's passes after the first as one (vurecomp.py's steady_loops; VU FLOAT fast only): the pass found
       stall-free at generation, its VF registers, ACC, Q and I in locals, its VI ones where they are. These are
       what that code uses: the same lane arithmetic as the blocks' (Fmac's relaxed path, Itof, Ftoi, Div...),
       on values, and the pipeline state read at the start and written as the last pass leaves it.
       PS2HOST_VU_STEADY=0: off (the blocks run every pass, as before). */
    static bool SteadyOn() {
        static const bool on = [] {
            const char* e = std::getenv("PS2HOST_VU_STEADY");
            return !(e && *e == '0');
        }();
        return on;
    }
    static PS2HOST_VU_INLINE __m128i Reg(const Vu& v, int r) {
        return _mm_loadu_si128(reinterpret_cast<const __m128i*>(v.regs.vf[r]));
    }
    static PS2HOST_VU_INLINE void Put(Vu& v, int r, __m128i x) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(v.regs.vf[r]), x);
    }
    static PS2HOST_VU_INLINE __m128i AccReg(const Vu& v) {
        return _mm_loadu_si128(reinterpret_cast<const __m128i*>(v.regs.vacc));
    }
    static PS2HOST_VU_INLINE void PutAcc(Vu& v, __m128i x) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(v.regs.vacc), x);
    }
    template <int Lane>
    static PS2HOST_VU_INLINE __m128i Bc(__m128i x) { return _mm_shuffle_epi32(x, Lane * 0x55); }
    template <int Op>
    static PS2HOST_VU_INLINE __m128i FmacV(__m128i a, __m128i b, __m128i acc) {
        return lifted::LanesSse<Op, 7, true, false, Relaxed>(a, b, acc);
    }
    template <int Shift>
    static PS2HOST_VU_INLINE __m128i ItofV(__m128i x) {
        static constexpr float kInverse[4] = {1.0f, 1.0f / 16.0f, 1.0f / 4096.0f, 1.0f / 32768.0f};
        return _mm_castps_si128(_mm_mul_ps(_mm_cvtepi32_ps(x), _mm_set1_ps(kInverse[Shift])));
    }
    template <int Shift>
    static PS2HOST_VU_INLINE __m128i FtoiV(__m128i x) {
        static constexpr float kScaleF[4] = {1.0f, 16.0f, 4096.0f, 32768.0f};
        const __m128 y = _mm_mul_ps(_mm_castsi128_ps(lifted::CleanLanes(x)), _mm_set1_ps(kScaleF[Shift]));
        const __m128i over = _mm_castps_si128(_mm_cmpge_ps(y, _mm_set1_ps(2147483648.0f)));
        return _mm_xor_si128(_mm_cvttps_epi32(y), over);
    }
    static PS2HOST_VU_INLINE u32 Field(__m128i x, int lane) {
        alignas(16) u32 f[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(f), x);
        return f[lane];
    }
    static PS2HOST_VU_INLINE u32 DivBits(u32 num, u32 den) {
        if ((den & 0x7F800000u) == 0) return ((num ^ den) & lifted::kSign) | lifted::kMax;
        const __m128 q = _mm_div_ss(_mm_castsi128_ps(_mm_cvtsi32_si128(int(Clamp(num)))),
                                    _mm_castsi128_ps(_mm_cvtsi32_si128(int(Clamp(den)))));
        return lifted::Clean(u32(_mm_cvtsi128_si32(_mm_castps_si128(q))));
    }
    static PS2HOST_VU_INLINE u32 SqrtBits(u32 bits) {
        const u32 x = Clamp(bits) & ~lifted::kSign;
        const __m128 root = _mm_sqrt_ss(_mm_castsi128_ps(_mm_cvtsi32_si128(int(x))));
        return lifted::Clean(u32(_mm_cvtsi128_si32(_mm_castps_si128(root))));
    }
    static PS2HOST_VU_INLINE u32 RsqrtBits(u32 num, u32 bits) {
        const double root = std::sqrt(std::fabs(lifted::Value(bits)));
        return root == 0.0 ? (num & lifted::kSign) | lifted::kMax : lifted::Result(lifted::Value(num) / root);
    }
    static PS2HOST_VU_INLINE __m128i* QuadV(Vu& v, u32 address) { return reinterpret_cast<__m128i*>(Quad(v, address)); }
    static PS2HOST_VU_INLINE u32 IWord(const Vu& v, u32 at) {
        u32 word;
        std::memcpy(&word, v.micro.data() + at, 4);
        return word;
    }
    /* The state a steady loop starts from: nothing in flight it cannot follow (P, the flags it lands - older
       than anything the loop's passes would set, in a program that never reads them). */
    static PS2HOST_VU_INLINE bool SteadyEnter(Vu& v, bool p_followed = false) {
        if (v.p_busy_ && !p_followed) return false;                 // (a pass with EFU ops follows P: PBusy...)
        if (v.flag_count_) LandFlags(v, ~u64(0));
        return true;
    }
    /* A guarded steady loop (a pass with data branches - guards - or CLIP): may roll its first pass back and leave
       nothing changed, so it lands the queued flags only once a pass is done (SteadyLand), not as it starts.
       PS2HOST_VU_STEADY_GUARDS=0: those loops off (the blocks run them, as before 2026-12-13). */
    static bool SteadyGuardsOn() {
        static const bool on = [] {
            const char* e = std::getenv("PS2HOST_VU_STEADY_GUARDS");
            return !(e && *e == '0');
        }();
        return on;
    }
    /* A guarded loop's own count (one per steady function): where its guards fail most passes - the data going
       another way every pass or two (God of War II's 0CD8: 81 % failed the first pass, 1.7 passes a run, P
       2026-12-13) - the rollbacks cost more than the passes save; after kGaugeCalls calls that came past the
       checks, fewer than kGaugeMin passes a call turns it off for the run. Exact either way: speed only. */
    struct SteadyGauge {
        std::atomic<u32> calls{0};
        std::atomic<u64> passes{0};
        std::atomic<bool> off{false};
    };
    static constexpr u32 kGaugeCalls = 1024;
    static constexpr u64 kGaugeMin = 2;
    static PS2HOST_VU_INLINE bool GaugeOff(const SteadyGauge& g) { return g.off.load(std::memory_order_relaxed); }
    static PS2HOST_VU_INLINE void GaugeNote(SteadyGauge& g, u64 passes) {
        const u32 calls = g.calls.load(std::memory_order_relaxed);
        if (calls >= kGaugeCalls) return;
        const u64 total = g.passes.load(std::memory_order_relaxed) + passes;
        g.passes.store(total, std::memory_order_relaxed);
        g.calls.store(calls + 1, std::memory_order_relaxed);
        if (calls + 1 == kGaugeCalls && total < kGaugeMin * kGaugeCalls) g.off.store(true, std::memory_order_relaxed);
    }
    static PS2HOST_VU_INLINE bool SteadyCanEnter(const Vu& v, bool p_followed = false) {
        return !v.p_busy_ || p_followed;
    }
    static PS2HOST_VU_INLINE void SteadyLand(Vu& v) {
        if (v.flag_count_) LandFlags(v, ~u64(0));
    }
    /* CLIP as a reader at `cycle` would find it landed (MacAt's). */
    static PS2HOST_VU_INLINE u32 ClipAt(const Vu& v, u64 cycle) {
        u32 clip = v.clip;
        for (u32 k = 0; k < v.flag_count_; ++k) {
            const Vu::FlagWrite& f = v.flag_queue_[(v.flag_head_ + k) & 7];
            if (f.ready > cycle) break;
            if (f.sets_clip) clip = f.clip;
        }
        return clip;
    }
    /* ClipJudge on values: the latest CLIP after judging fs.xyz against ft.w. */
    static PS2HOST_VU_INLINE u32 ClipJudgeV(u32 latest, __m128i fs, __m128i ft) {
        return ((latest << 6) | JudgementV(fs, ft)) & 0xFFFFFF;
    }
    static PS2HOST_VU_INLINE void SteadyClip(Vu& v, u32 latest) { v.clip_latest_ = latest; }
    static PS2HOST_VU_INLINE u64 Ready(const Vu& v, int r, int lane) { return v.vf_ready_[r][lane]; }
    static PS2HOST_VU_INLINE bool QBusy(const Vu& v) { return v.q_busy_; }
    static PS2HOST_VU_INLINE u64 QReady(const Vu& v) { return v.q_ready_; }
    static PS2HOST_VU_INLINE u32 QNext(const Vu& v) { return v.q_next_; }
    static PS2HOST_VU_INLINE bool PBusy(const Vu& v) { return v.p_busy_; }
    static PS2HOST_VU_INLINE u64 PReady(const Vu& v) { return v.p_ready_; }
    static PS2HOST_VU_INLINE u32 PNow(const Vu& v) { return v.p; }
    static PS2HOST_VU_INLINE u32 PNext(const Vu& v) { return v.p_next_; }
    static PS2HOST_VU_INLINE void SetReady(Vu& v, int r, u32 dest, u64 at) {
        for (int lane = 0; lane < 4; ++lane)
            if (dest & (8u >> lane)) v.vf_ready_[r][lane] = at;
    }
    /* The flags as FlagsOf / MacFlagsOf work them out, on values: an FMAC's MAC, and STATUS's running value
       after it (zero and sign, and their sticky bits). */
    template <u32 Dest>
    static PS2HOST_VU_INLINE u32 MacOf(__m128i bits) {
        bits = _mm_shuffle_epi32(bits, _MM_SHUFFLE(0, 1, 2, 3));
        const __m128i magnitude = _mm_and_si128(bits, _mm_set1_epi32(0x7FFFFFFF));
        const u32 zero = u32(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(magnitude, _mm_setzero_si128()))));
        const u32 sign = u32(_mm_movemask_ps(_mm_castsi128_ps(bits)));
        return (zero & Dest) | (sign & Dest) << 4;
    }
    static PS2HOST_VU_INLINE u32 StatusOf(u32 status_latest, u32 mac) {
        const u32 low = ((mac & 0xF) ? 1u : 0u) | ((mac & 0xF0) ? 2u : 0u);
        return (status_latest & ~0x3u) | low | low << 6;
    }
    /* MAC as a reader at `cycle` would find it landed (the queue as it stands, nothing changed). */
    static PS2HOST_VU_INLINE u32 MacAt(const Vu& v, u64 cycle) {
        u32 mac = v.mac;
        for (u32 k = 0; k < v.flag_count_; ++k) {
            const Vu::FlagWrite& f = v.flag_queue_[(v.flag_head_ + k) & 7];
            if (f.ready > cycle) break;
            if (f.sets_mac) mac = f.mac;
        }
        return mac;
    }
    static PS2HOST_VU_INLINE u32 StatusLatestNow(const Vu& v) { return v.status_latest_; }
    /* The latest flags worked out as the last pass leaves them (the pairs' own are queued: QueueFlags). */
    static PS2HOST_VU_INLINE void SteadyLatest(Vu& v, u32 mac, u32 status, bool with_status) {
        v.mac_latest_ = mac;
        if (with_status) v.status_latest_ = status;
    }
    /* As the last pass leaves them: Q landed or (busy) its DIV in flight to `q_ready`, the cycle at its last
       pair's issue. */
    static PS2HOST_VU_INLINE void SteadyLeave(Vu& v, u32 q, u32 q_next, bool busy, u64 q_ready, u64 last_issue) {
        v.regs.vc[lifted::kRegQ] = q;
        v.q_next_ = q_next;
        v.q_busy_ = busy;
        v.q_ready_ = q_ready;
        v.qp_due_ = busy ? q_ready : ~u64(0);
        v.cycle_ = last_issue;
    }
    /* P as a pass with EFU ops leaves it, as SteadyLeave Q (after it: Q's due cycle set there). */
    static PS2HOST_VU_INLINE void SteadyLeaveP(Vu& v, u32 p, u32 p_next, bool busy, u64 p_ready) {
        v.p = p;
        v.p_next_ = p_next;
        v.p_busy_ = busy;
        v.p_ready_ = p_ready;
        if (busy) v.qp_due_ = std::min(v.qp_due_, p_ready);
    }
#endif
};
using VuCore = VuCoreT<PS2_VU_RELAXED ? 1 : 0>;

}  // namespace ps2host

#endif  /* PS2HOST_VU_CORE_H */
