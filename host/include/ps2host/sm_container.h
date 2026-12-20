/*
 * Sony Santa Monica's disc container: GODOFWAR.TOC naming the files inside PART1.PAK / PART2.PAK (God of War, God of
 * War II). One walk for both games' tables (consolidation C.3 / G19: God of War II's port read it twice - its menu
 * font and SetSpeechSectors - and the toolkit's font once, each with its own loop); the Python twin is
 * ps2decomp/sm_container.py.
 *
 * Two layouts:
 *   God of War II: u32 count, then `count` 36-byte entries {char name[24]; u32 size; u32 copies; u32 index} and after
 *     them a u32 location per copy - entry i's copies are locations[index .. index + copies); a location below
 *     10,000,000 is a sector of PART1.PAK, else (location - 10,000,000) one of PART2 (layer 1, as SMPD maps it).
 *   God of War: no count; 24-byte records {char name[12]; u32 part; u32 size; u32 sector} up to the first whose name
 *     starts with a zero byte; part 0 = PART1.PAK, 1 = PART2.PAK (decoded from SCES_531.33's disc, P 2026-12-13). A
 *     name stored several times (R_SAVEPT.WAD 7x) is the same file in several places: one entry per record.
 * Every copy is (part, sector), the sector counted from that part's PAK start.
 */

#ifndef PS2HOST_SM_CONTAINER_H
#define PS2HOST_SM_CONTAINER_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace ps2host::smc {

enum class Layout { kGodOfWarII, kGodOfWar };

constexpr std::uint32_t kPart2Base = 10000000u;    // God of War II: a location at or past it lies in PART2

struct Copy {
    int part = 0;                   // 0 PART1, 1 PART2
    std::uint32_t sector = 0;       // from that part's start
};

struct Entry {
    std::string name;
    std::uint32_t size = 0;
    std::vector<Copy> copies;
    std::uint32_t Sectors() const { return (size + 2047u) / 2048u; }
};

/* The table's entries in order; false (and `out` empty) where the bytes are not the layout's. */
bool Parse(const std::uint8_t* data, std::size_t size, Layout layout, std::vector<Entry>* out);

/* The first entry of that name (case ignored), or null. */
const Entry* Find(const std::vector<Entry>& entries, const std::string& name);

/* A copy's absolute sector: its part's PAK start (part_lsns[part]) + its sector. */
inline std::uint32_t Lsn(const Copy& copy, const std::uint32_t (&part_lsns)[2]) {
    return part_lsns[copy.part ? 1 : 0] + copy.sector;
}

/* [first, end) absolute sectors of every copy of every entry `wanted(name)` accepts (God of War II's speech: the
   .VAG / .VA1-5 / .VP1-5 files, VOICE VOLUME). */
std::vector<std::pair<std::uint32_t, std::uint32_t>> SectorRuns(const std::vector<Entry>& entries,
                                                                const std::function<bool(const std::string&)>& wanted,
                                                                const std::uint32_t (&part_lsns)[2]);

}  // namespace ps2host::smc

#endif
