/*
 * Typed guest memory for port code (toolkit rule 1; the collection's Z9, 2026-12-14): floats as the game stores
 * them, a guest C string, and a pointer check before following a guest pointer. ZOE (overrides.cpp F32 / Bits /
 * CameraOk), God of War II (AsFloat / AsBits) and the FLP helper (GuestString) each had their own.
 */
#ifndef PS2HOST_GUEST_TYPES_H
#define PS2HOST_GUEST_TYPES_H

#include <cstdint>
#include <cstring>
#include <string>

#include "ps2rt/generated.h"

namespace ps2host {
namespace guest {

using u32 = std::uint32_t;

/* A float's bits and back (the guest's floats are IEEE singles; no conversion, NaNs and all). */
inline float AsFloat(u32 bits) {
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
inline u32 AsBits(float f) {
    u32 bits;
    std::memcpy(&bits, &f, 4);
    return bits;
}

inline float ReadF32(u32 address) { return AsFloat(u32(generated::ReadU32(address))); }
inline void WriteF32(u32 address, float value) { generated::Write32(address, AsBits(value)); }

/* `size` bytes at `address` lie in the game's part of main RAM (0x00100000..0x02000000: above the kernel's
   megabyte) - a guest pointer worth following, not null, not a small number, not past the end. */
inline bool InGameRam(u32 address, u32 size = 4) {
    return address >= 0x00100000u && address < 0x02000000u && size <= 0x02000000u - address;
}

/* The NUL-terminated string at `address`, at most `max` bytes. printable: bytes outside 32..126 become '?' (for a
   log line). Stops at the end of main RAM. */
inline std::string String(u32 address, std::size_t max, bool printable = false) {
    std::string s;
    for (std::size_t i = 0; i < max && InGameRam(address + u32(i), 1); ++i) {
        char ch = char(generated::ReadU8(address + u32(i)));
        if (!ch) break;
        if (printable && (ch < 32 || ch > 126)) ch = '?';
        s += ch;
    }
    return s;
}

}  // namespace guest
}  // namespace ps2host

#endif
