// The guest window (guest_window.h; generated.h's accessors under PS2RT_HOST_FASTMEM; P 2026-12-15).
//
// Its structure is the one PCSX2's fastmem has (ideas only, no code: GPL-3): the guest's address space reserved
// whole, RAM and its mirrors views of one shared object, a fault for everything else. What differs is the slow
// path: PCSX2 patches the faulting site of its own generated code into a call; the lifted code here is the
// compiler's, so nothing is patched - the handler makes that one access itself, each time, through the same
// functions the checked accessors call (generated::ReadMiss / WriteMiss), and resumes after the instruction.
//
// Why exact: the window's accessible pages are those RamPointer reaches without a miss - RAM at 0 and in its four
// mirrors (RamPointerElsewhere's windows 0 / 2 / 3 and kseg0 / kseg1), the scratchpad's 16 KB at 0x70000000 -
// holding the same bytes (views of one object; the host's view is RamPointer's ram_base); an access there is the
// load or store RamLoad / RamStore make. Every other access faults and the handler calls ReadMiss / WriteMiss with
// the address (decoded from the instruction's registers, not the page the fault names: an access across RAM's end
// faults on the next page), the size and signedness of the instruction and, for a store, the whole register (what
// the checked forms passed on: Write8's whole u32) - the same calls, with the same arguments, in the same order
// (one instruction at a time). While a write is watched the views are read-only: every store faults, and
// WriteMiss's RamStore declines (ram_watched), so they reach PortWrite as before. The floating-point mode the
// faulting code had (MXCSR / FPCR) is the hooks' while they run, and what they leave is the code's after: as
// across the checked accessor's call.

#include "ps2host/guest_window.h"

#if PS2RT_HOST_FASTMEM

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>

#include "ps2host/memory.h"
#include "ps2rt/generated.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifndef MEM_RESERVE_PLACEHOLDER
#define MEM_RESERVE_PLACEHOLDER 0x00040000
#endif
#ifndef MEM_REPLACE_PLACEHOLDER
#define MEM_REPLACE_PLACEHOLDER 0x00004000
#endif
#ifndef MEM_PRESERVE_PLACEHOLDER
#define MEM_PRESERVE_PLACEHOLDER 0x00000002
#endif
#else
#include <signal.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>
#endif
#if defined(__x86_64__)
#include <xmmintrin.h>
#endif

namespace generated {
u8* guest_window = nullptr;     // TheGuestWindow's, before any guest code runs
}

// Where the handler sends an access whose slow path threw (below): a frame that looks called from the faulting
// instruction, so that the exception unwinds the lifted function as from the checked accessor's call.
extern "C" void ps2host_fault_entry();

namespace ps2host {
namespace {

constexpr u64 kWindowSize = (u64(1) << 32) + 0x10000;    // (the tail: an access at 0xFFFFFFFC running past 4 GB)
constexpr u32 kViews[] = {0x00000000u, 0x20000000u, 0x30000000u, 0x80000000u, 0xA0000000u};
constexpr u64 kObjectSize = u64(kRdramSize) + 0x10000;   // RAM, then the scratchpad (in a 64 KB granule)
// A trap window without a reservation of its own: an address no access reaches (x86-64: not canonical; AArch64:
// above any virtual address size, below the top byte the hardware ignores).
#if defined(__x86_64__)
constexpr u64 kNowhere = u64(1) << 63;
#else
constexpr u64 kNowhere = u64(1) << 52;
#endif

std::atomic<u64> g_faults{0};
thread_local std::exception_ptr t_thrown;

[[noreturn]] void RethrowFault() {
    std::exception_ptr thrown = t_thrown;
    t_thrown = nullptr;
    std::rethrow_exception(thrown);
}

// The faulting instruction: one of generated.h's.
struct Access {
    u64 at = 0;           // the host address it reaches
    int reg = 0;          // the register loaded or stored
    int size = 0;
    bool load = false;
    bool sign = false;    // a load extended by its sign (to 64 bits)
    int length = 0;       // in bytes
};

bool InWindow(u64 at) {
    const u64 base = reinterpret_cast<std::uintptr_t>(generated::guest_window);
    return base && at - base < (u64(1) << 32);
}

// The access as the checked accessors make it. False when it threw (t_thrown holds it).
bool Complete(const Access& a, u64 stored, u64* loaded) {
    const u32 address = u32(a.at - reinterpret_cast<std::uintptr_t>(generated::guest_window));
    g_faults.fetch_add(1, std::memory_order_relaxed);
    try {
        if (a.load) {
            switch (a.size) {
                case 1: *loaded = a.sign ? generated::ReadMiss<s8>(address) : generated::ReadMiss<u8>(address); break;
                case 2: *loaded = a.sign ? generated::ReadMiss<s16>(address) : generated::ReadMiss<u16>(address); break;
                case 4: *loaded = a.sign ? generated::ReadMiss<s32>(address) : generated::ReadMiss<u32>(address); break;
                default: *loaded = generated::ReadMiss<u64>(address); break;
            }
        } else {
            switch (a.size) {
                case 1: generated::WriteMiss<u8>(address, stored); break;
                case 2: generated::WriteMiss<u16>(address, stored); break;
                case 4: generated::WriteMiss<u32>(address, stored); break;
                default: generated::WriteMiss<u64>(address, stored); break;
            }
        }
        return true;
    } catch (...) {
        t_thrown = std::current_exception();
        return false;
    }
}

#if defined(__x86_64__)
// generated.h's x86-64 forms: movsbq / movzbl / movswq / movzwl / movslq / movl / movq loads, movb / movw / movl /
// movq stores, any addressing mode. `r`: the 16 registers in their encoding order. Anything else is not ours.
bool DecodeX86(const u8* p, const u64* r, u64 rip, Access& a) {
    const u8* const start = p;
    bool word = false;                        // 0x66: 16 bits
    if (*p == 0x66) {
        word = true;
        ++p;
    }
    u8 rex = 0;
    if ((*p & 0xF0) == 0x40) rex = *p++;
    const bool wide = rex & 8;
    u8 op = *p++;
    if (op == 0x0F) {
        op = *p++;
        if (word) return false;
        a.load = true;
        if (op == 0xB6 || op == 0xB7) {
            a.size = op == 0xB6 ? 1 : 2;      // zero-extended (to 32 bits, so to 64)
        } else if ((op == 0xBE || op == 0xBF) && wide) {
            a.size = op == 0xBE ? 1 : 2;      // sign-extended to 64 bits
            a.sign = true;
        } else {
            return false;
        }
    } else if (op == 0x8B && !word) {
        a.load = true;
        a.size = wide ? 8 : 4;
    } else if (op == 0x63 && wide && !word) {
        a.load = true;
        a.size = 4;
        a.sign = true;
    } else if (op == 0x89 && !(wide && word)) {
        a.size = wide ? 8 : word ? 2 : 4;
    } else if (op == 0x88 && !wide && !word) {
        a.size = 1;
    } else {
        return false;
    }
    const u8 modrm = *p++;
    const int mod = modrm >> 6, rm = modrm & 7;
    a.reg = ((modrm >> 3) & 7) | (rex & 4 ? 8 : 0);
    if (mod == 3) return false;
    if (op == 0x88 && !rex && a.reg >= 4) return false;     // ah / ch / dh / bh: never generated.h's
    u64 at = 0;
    bool relative = false;
    auto disp32 = [&p]() {
        std::int32_t d;
        std::memcpy(&d, p, 4);
        p += 4;
        return u64(std::int64_t(d));
    };
    if (rm == 4) {
        const u8 sib = *p++;
        const int index = ((sib >> 3) & 7) | (rex & 2 ? 8 : 0);
        if (index != 4) at += r[index] << (sib >> 6);
        if ((sib & 7) == 5 && mod == 0) at += disp32();
        else at += r[(sib & 7) | (rex & 1 ? 8 : 0)];
    } else if (rm == 5 && mod == 0) {
        at = disp32();
        relative = true;
    } else {
        at = r[rm | (rex & 1 ? 8 : 0)];
    }
    if (mod == 1) at += u64(std::int64_t(std::int8_t(*p++)));
    else if (mod == 2) at += disp32();
    a.length = int(p - start);
    a.at = relative ? at + rip + u64(a.length) : at;
    return true;
}
#endif

#if defined(__aarch64__)
// generated.h's AArch64 forms: LDRB / LDRH / LDR (W, X), LDRSB / LDRSH / LDRSW (X), STRB / STRH / STR (W, X) with
// an unsigned offset. `x`: x0-x30, then sp.
bool DecodeArm64(u32 insn, const u64* x, Access& a) {
    if ((insn & 0x3F000000u) != 0x39000000u) return false;    // load / store, unsigned immediate, not SIMD
    const int size = int(insn >> 30), opc = int((insn >> 22) & 3);
    if (opc == 0) {
        a.load = false;
    } else if (opc == 1) {
        a.load = true;
    } else if (opc == 2 && size < 3) {
        a.load = true;                                          // sign-extended to 64 bits
        a.sign = true;
    } else {
        return false;
    }
    a.size = 1 << size;
    a.reg = int(insn & 31);
    a.at = x[(insn >> 5) & 31] + (u64((insn >> 10) & 0xFFF) << size);
    a.length = 4;
    return true;
}
#endif

#if defined(_WIN32)

LONG CALLBACK OnFault(EXCEPTION_POINTERS* pointers) {
    const EXCEPTION_RECORD* record = pointers->ExceptionRecord;
    if (record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
    if (record->NumberParameters >= 1 && record->ExceptionInformation[0] == 8) return EXCEPTION_CONTINUE_SEARCH;
    CONTEXT* c = pointers->ContextRecord;
    DWORD64* const regs[16] = {&c->Rax, &c->Rcx, &c->Rdx, &c->Rbx, &c->Rsp, &c->Rbp, &c->Rsi, &c->Rdi,
                               &c->R8,  &c->R9,  &c->R10, &c->R11, &c->R12, &c->R13, &c->R14, &c->R15};
    u64 r[16];
    for (int i = 0; i < 16; ++i) r[i] = *regs[i];
    Access a;
    if (!DecodeX86(reinterpret_cast<const u8*>(c->Rip), r, c->Rip, a) || !InWindow(a.at))
        return EXCEPTION_CONTINUE_SEARCH;
    _mm_setcsr(c->MxCsr);
    u64 loaded = 0;
    const bool done = Complete(a, r[a.reg], &loaded);
    c->MxCsr = _mm_getcsr();
    c->FltSave.MxCsr = c->MxCsr;
    if (!done) {
        c->Rcx = c->Rip;                  // the "return address": the access (Windows looks it up as it is)
        c->Rax = reinterpret_cast<DWORD64>(&RethrowFault);
        c->Rip = reinterpret_cast<DWORD64>(&ps2host_fault_entry);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (a.load) *regs[a.reg] = loaded;
    c->Rip += DWORD64(a.length);
    return EXCEPTION_CONTINUE_EXECUTION;
}

bool InstallHandler() {
    static PVOID handler = AddVectoredExceptionHandler(1, OnFault);     // (before any frame's handler: always)
    return handler != nullptr;
}

#else

struct sigaction g_passed_on;        // SIGSEGV's handler before this one: the crash report's, a runtime's

void Plain(int number) {
    struct sigaction plain {};
    plain.sa_handler = SIG_DFL;
    sigemptyset(&plain.sa_mask);
    sigaction(number, &plain, nullptr);
}

void PassOn(int number, siginfo_t* info, void* context) {
    const struct sigaction& before = g_passed_on;
    if (before.sa_flags & SA_RESETHAND) Plain(number);      // (as the kernel would have, calling it)
    if (before.sa_flags & SA_SIGINFO) {
        if (before.sa_sigaction) {
            before.sa_sigaction(number, info, context);
            return;
        }
    } else if (before.sa_handler != SIG_DFL && before.sa_handler != SIG_IGN) {
        before.sa_handler(number);
        return;
    }
    // None: the default - the instruction runs again and the signal ends the process, as without this handler.
    Plain(number);
}

#if defined(__x86_64__)
bool TakeFault(ucontext_t* uc, siginfo_t* info) {
    greg_t* g = uc->uc_mcontext.gregs;
    const u64 rip = u64(g[REG_RIP]);
    if (reinterpret_cast<std::uintptr_t>(info->si_addr) == rip) return false;     // an instruction fetch
    static constexpr int kSlot[16] = {REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP, REG_RSI, REG_RDI,
                                      REG_R8,  REG_R9,  REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15};
    u64 r[16];
    for (int i = 0; i < 16; ++i) r[i] = u64(g[kSlot[i]]);
    Access a;
    if (!DecodeX86(reinterpret_cast<const u8*>(rip), r, rip, a) || !InWindow(a.at)) return false;
    auto* fp = uc->uc_mcontext.fpregs;
    if (fp) _mm_setcsr(fp->mxcsr);
    u64 loaded = 0;
    const bool done = Complete(a, r[a.reg], &loaded);
    if (fp) fp->mxcsr = _mm_getcsr();
    if (!done) {
        g[REG_RCX] = greg_t(rip + 1);     // the "return address": the unwinder looks up one less, the access
        g[REG_RAX] = greg_t(reinterpret_cast<std::uintptr_t>(&RethrowFault));
        g[REG_RIP] = greg_t(reinterpret_cast<std::uintptr_t>(&ps2host_fault_entry));
        return true;
    }
    if (a.load) g[kSlot[a.reg]] = greg_t(loaded);
    g[REG_RIP] = greg_t(rip + u64(a.length));
    return true;
}
#elif defined(__aarch64__)
// The FPSIMD record in the signal frame (the kernel's struct fpsimd_context): FPSR and FPCR.
struct FpsimdRecord {
    u32 magic, size, fpsr, fpcr;
};

FpsimdRecord* FindFpsimd(mcontext_t& m) {
    u8* const area = reinterpret_cast<u8*>(m.__reserved);
    for (std::size_t at = 0; at + sizeof(FpsimdRecord) <= sizeof m.__reserved;) {
        FpsimdRecord* record = reinterpret_cast<FpsimdRecord*>(area + at);
        if (!record->magic || record->size < 8) break;
        if (record->magic == 0x46508001u) return record;
        at += record->size;
    }
    return nullptr;
}

bool TakeFault(ucontext_t* uc, siginfo_t* info) {
    mcontext_t& m = uc->uc_mcontext;
    const u64 pc = u64(m.pc);
    if (reinterpret_cast<std::uintptr_t>(info->si_addr) == pc) return false;      // an instruction fetch
    u32 insn;
    std::memcpy(&insn, reinterpret_cast<const void*>(pc), 4);
    u64 x[32];
    for (int i = 0; i < 31; ++i) x[i] = u64(m.regs[i]);
    x[31] = u64(m.sp);
    Access a;
    if (!DecodeArm64(insn, x, a) || !InWindow(a.at)) return false;
    FpsimdRecord* fp = FindFpsimd(m);
    if (fp) {
        const u64 fpcr = fp->fpcr, fpsr = fp->fpsr;
        __asm__ volatile("msr fpcr, %0" : : "r"(fpcr));
        __asm__ volatile("msr fpsr, %0" : : "r"(fpsr));
    }
    u64 loaded = 0;
    const bool done = Complete(a, a.reg == 31 ? 0 : x[a.reg], &loaded);    // (register 31: zero)
    if (fp) {
        u64 fpcr = 0, fpsr = 0;
        __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
        __asm__ volatile("mrs %0, fpsr" : "=r"(fpsr));
        fp->fpcr = u32(fpcr);
        fp->fpsr = u32(fpsr);
    }
    if (!done) {
        m.regs[16] = pc + 4;              // the "return address" (ps2host_fault_entry's frame; one less: the access)
        m.regs[17] = reinterpret_cast<std::uintptr_t>(&RethrowFault);
        m.pc = reinterpret_cast<std::uintptr_t>(&ps2host_fault_entry);
        return true;
    }
    if (a.load && a.reg != 31) m.regs[a.reg] = loaded;
    m.pc = pc + 4;
    return true;
}
#endif

void OnFault(int number, siginfo_t* info, void* context) {
    const int saved_errno = errno;
    // (si_code > 0: raised by the processor, not sent by kill / raise.)
    const bool ours = info && info->si_code > 0 && TakeFault(static_cast<ucontext_t*>(context), info);
    errno = saved_errno;
    if (!ours) PassOn(number, info, context);
}

// SA_NODEFER: a hook the handler runs may switch to another guest thread's fiber, whose own accesses fault
// before this one returns. No SA_ONSTACK: on the signal stack such a switch would leave this frame there, for
// the next fault to overwrite (so a stack overflow is no longer reported by the crash report's handler).
bool InstallHandler() {
    struct sigaction mine {};
    mine.sa_sigaction = OnFault;
    mine.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&mine.sa_mask);
    struct sigaction before {};
    if (sigaction(SIGSEGV, &mine, &before) != 0) return false;
    if (!((before.sa_flags & SA_SIGINFO) && before.sa_sigaction == OnFault)) g_passed_on = before;
    return true;
}

#endif

void InstallOnce() {
    static const bool installed = InstallHandler();
    if (!installed) {
        std::fprintf(stderr, "[fastmem] no fault handler could be installed: the lifted code cannot run "
                             "(a build with PS2_FASTMEM=off can)\n");
        std::abort();
    }
}

GuestWindow Trap(const char* why) {
    GuestWindow w;
    w.kind = WindowKind::kTrap;
    w.why = why;
    w.ram = new u8[kObjectSize]();
    w.scratchpad = w.ram + kRdramSize;
#if defined(_WIN32)
    void* at = VirtualAlloc(nullptr, kWindowSize, MEM_RESERVE, PAGE_NOACCESS);
#else
    void* at = mmap(nullptr, kWindowSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (at == MAP_FAILED) at = nullptr;
#endif
    w.reserved = at != nullptr;
    w.window = at ? static_cast<u8*>(at) : reinterpret_cast<u8*>(std::uintptr_t(kNowhere));
    return w;
}

#if defined(_WIN32)

using VirtualAlloc2Fn = PVOID(WINAPI*)(HANDLE, PVOID, SIZE_T, ULONG, ULONG, void*, ULONG);
using MapViewOfFile3Fn = PVOID(WINAPI*)(HANDLE, HANDLE, PVOID, ULONG64, SIZE_T, ULONG, ULONG, void*, ULONG);

GuestWindow Views(const char** why) {
    HMODULE kernel = GetModuleHandleW(L"kernelbase.dll");
    const auto alloc2 = kernel ? reinterpret_cast<VirtualAlloc2Fn>(
                                     reinterpret_cast<void*>(GetProcAddress(kernel, "VirtualAlloc2")))
                               : nullptr;
    const auto map3 = kernel ? reinterpret_cast<MapViewOfFile3Fn>(
                                   reinterpret_cast<void*>(GetProcAddress(kernel, "MapViewOfFile3")))
                             : nullptr;
    if (!alloc2 || !map3) {
        *why = "no VirtualAlloc2 / MapViewOfFile3 (Windows 10 1803 and later)";
        return {};
    }
    HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, DWORD(kObjectSize >> 32),
                                        DWORD(kObjectSize), nullptr);
    if (!section) {
        *why = "no shared memory object (CreateFileMapping)";
        return {};
    }
    u8* host = static_cast<u8*>(MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, kObjectSize));
    u8* window = static_cast<u8*>(
        alloc2(nullptr, nullptr, kWindowSize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, nullptr, 0));
    if (!host || !window) {
        if (host) UnmapViewOfFile(host);
        if (window) VirtualFree(window, 0, MEM_RELEASE);
        CloseHandle(section);
        *why = "the 4 GB reservation refused";
        return {};
    }
    // Each view: its part of the placeholder split off, the section mapped in its place.
    auto view = [&](u64 at, u64 offset, u64 size) {
        return VirtualFree(window + at, size, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) &&
               map3(section, GetCurrentProcess(), window + at, offset, size, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE,
                    nullptr, 0) == window + at;
    };
    bool made = true;
    for (u32 at : kViews) made = made && view(at, 0, kRdramSize);
    // The scratchpad: a 64 KB view (the views' granule), its pages past 16 KB inaccessible.
    made = made && view(kScratchpadBase, kRdramSize, 0x10000);
    DWORD before = 0;
    made = made && VirtualProtect(window + kScratchpadBase + kScratchpadSize, 0x10000 - kScratchpadSize,
                                  PAGE_NOACCESS, &before);
    CloseHandle(section);                 // (the views keep it)
    if (!made) {
        *why = "a view refused (MapViewOfFile3)";   // (what was made stays: address space, once)
        return {};
    }
    GuestWindow w;
    w.window = window;
    w.ram = host;
    w.scratchpad = host + kRdramSize;
    w.kind = WindowKind::kViews;
    return w;
}

void Protect(u8* at, u64 size, bool read_only) {
    DWORD before = 0;
    VirtualProtect(at, size, read_only ? PAGE_READONLY : PAGE_READWRITE, &before);
}

#else

GuestWindow Views(const char** why) {
#if defined(SYS_memfd_create)
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || kScratchpadSize % u64(page)) {
        *why = "pages larger than the scratchpad's 16 KB";
        return {};
    }
    const int fd = int(syscall(SYS_memfd_create, "ps2-guest-memory", 1u /* MFD_CLOEXEC */));
    if (fd < 0) {
        *why = "no shared memory object (memfd_create)";
        return {};
    }
    if (ftruncate(fd, off_t(kObjectSize)) != 0) {
        close(fd);
        *why = "no shared memory object (ftruncate)";
        return {};
    }
    void* host = mmap(nullptr, kObjectSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    void* window = mmap(nullptr, kWindowSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (host == MAP_FAILED || window == MAP_FAILED) {
        if (host != MAP_FAILED) munmap(host, kObjectSize);
        if (window != MAP_FAILED) munmap(window, kWindowSize);
        close(fd);
        *why = "the 4 GB reservation refused";
        return {};
    }
    u8* const base = static_cast<u8*>(window);
    auto view = [&](u64 at, u64 offset, u64 size) {
        return mmap(base + at, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, off_t(offset)) == base + at;
    };
    bool made = true;
    for (u32 at : kViews) made = made && view(at, 0, kRdramSize);
    made = made && view(kScratchpadBase, kRdramSize, kScratchpadSize);
    close(fd);                            // (the mappings keep it)
    if (!made) {
        munmap(window, kWindowSize);
        munmap(host, kObjectSize);
        *why = "a view refused (mmap)";
        return {};
    }
    GuestWindow w;
    w.window = base;
    w.ram = static_cast<u8*>(host);
    w.scratchpad = w.ram + kRdramSize;
    w.kind = WindowKind::kViews;
    return w;
#else
    *why = "no memfd_create";
    return {};
#endif
}

void Protect(u8* at, u64 size, bool read_only) {
    mprotect(at, size, read_only ? PROT_READ : PROT_READ | PROT_WRITE);
}

#endif

}  // namespace

GuestWindow MakeGuestWindow(bool refuse) {
    InstallOnce();
    const char* why = "refused (PS2HOST_FASTMEM=0, or a test)";
    if (!refuse) {
        GuestWindow w = Views(&why);
        if (w.window) return w;
    }
    return Trap(why);
}

void ReleaseGuestWindow(GuestWindow& w) {
    if (w.kind != WindowKind::kTrap) return;      // (views: the port's, for its whole run)
    if (w.reserved) {
#if defined(_WIN32)
        VirtualFree(w.window, 0, MEM_RELEASE);
#else
        munmap(w.window, kWindowSize);
#endif
    }
    delete[] w.ram;
    w = GuestWindow{};
}

const GuestWindow& TheGuestWindow() {
    static const GuestWindow window = [] {
        const char* setting = std::getenv("PS2HOST_FASTMEM");
        GuestWindow w = MakeGuestWindow(setting && setting[0] == '0');
        generated::guest_window = w.window;
        return w;
    }();
    return window;
}

void ProtectWindowStores(bool read_only) {
    const GuestWindow& w = TheGuestWindow();
    if (w.kind != WindowKind::kViews) return;     // (a trap window: every store faults already)
    for (u32 at : kViews) Protect(w.window + at, kRdramSize, read_only);
    Protect(w.window + kScratchpadBase, kScratchpadSize, read_only);
}

u64 WindowFaults() { return g_faults.load(std::memory_order_relaxed); }

std::string WindowSummary() {
    const GuestWindow& w = TheGuestWindow();
    if (w.kind == WindowKind::kViews)
        return "views (RAM at 0 and its four mirrors, the scratchpad; the rest through the fault path)";
    return std::string("trap - every access through the fault path, slow (") + w.why + ")";
}

void InstallWindowHandler() {
#if defined(_WIN32)
    InstallOnce();                        // (a vectored handler comes before every other: nothing to redo)
#else
    InstallOnce();
    InstallHandler();                     // first again, passing on to what was installed since
#endif
}

}  // namespace ps2host

// ps2host_fault_entry: entered (from the handler) with the faulting instruction's registers but these - x86-64:
// rcx the "return address", rax RethrowFault; AArch64: x16 the "return address", x17 RethrowFault - and from it
// a frame the unwinder reads as called from that instruction: its return address the one given, the registers a
// callee keeps (rbp; x29, x30) as they were. RethrowFault throws from there.
#if defined(_WIN32) && defined(__x86_64__)
// (clang-cl reads file-scope asm as Intel syntax: AT&T asked here and Intel given back after.)
__asm__(
    ".att_syntax prefix\n"
    ".text\n"
    ".globl ps2host_fault_entry\n"
    ".def ps2host_fault_entry; .scl 2; .type 32; .endef\n"
    ".p2align 4\n"
    "ps2host_fault_entry:\n"
    "    pushq %rcx\n"
    "    jmp ps2host_fault_frame\n"
    ".def ps2host_fault_frame; .scl 3; .type 32; .endef\n"
    ".p2align 4\n"
    "ps2host_fault_frame:\n"
    ".seh_proc ps2host_fault_frame\n"
    "    pushq %rbp\n"
    ".seh_pushreg %rbp\n"
    "    movq %rsp, %rbp\n"
    ".seh_setframe %rbp, 0\n"
    ".seh_endprologue\n"
    "    andq $-16, %rsp\n"
    "    subq $32, %rsp\n"
    "    callq *%rax\n"
    "    int3\n"
    ".seh_endproc\n"
    ".intel_syntax noprefix\n");
#elif defined(__x86_64__)
__asm__(
    ".text\n"
    ".globl ps2host_fault_entry\n"
    ".hidden ps2host_fault_entry\n"
    ".type ps2host_fault_entry, @function\n"
    ".p2align 4\n"
    "ps2host_fault_entry:\n"
    "    pushq %rcx\n"
    "    .cfi_startproc\n"
    "    pushq %rbp\n"
    "    .cfi_adjust_cfa_offset 8\n"
    "    .cfi_offset %rbp, -16\n"
    "    movq %rsp, %rbp\n"
    "    .cfi_def_cfa_register %rbp\n"
    "    andq $-16, %rsp\n"
    "    callq *%rax\n"
    "    ud2\n"
    "    .cfi_endproc\n"
    ".size ps2host_fault_entry, .-ps2host_fault_entry\n");
#elif defined(__aarch64__)
// (The "return address" in x16, the return column of this frame's CIE: x30 keeps the faulting code's own, saved
// here for the unwinder to give back.)
__asm__(
    ".text\n"
    ".globl ps2host_fault_entry\n"
    ".hidden ps2host_fault_entry\n"
    ".type ps2host_fault_entry, %function\n"
    ".p2align 2\n"
    "ps2host_fault_entry:\n"
    "    sub sp, sp, #32\n"
    "    stp x29, x16, [sp]\n"
    "    str x30, [sp, #16]\n"
    "    .cfi_startproc\n"
    "    .cfi_return_column 16\n"
    "    .cfi_def_cfa sp, 32\n"
    "    .cfi_offset 29, -32\n"
    "    .cfi_offset 16, -24\n"
    "    .cfi_offset 30, -16\n"
    "    mov x29, sp\n"
    "    blr x17\n"
    "    brk #1\n"
    "    .cfi_endproc\n"
    ".size ps2host_fault_entry, .-ps2host_fault_entry\n");
#endif

#endif  // PS2RT_HOST_FASTMEM
