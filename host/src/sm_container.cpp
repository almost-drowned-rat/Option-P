/*
 * Sony Santa Monica's disc container (sm_container.h).
 */

#include "ps2host/sm_container.h"

#include <cctype>
#include <cstring>

namespace ps2host::smc {

namespace {
std::uint32_t U32(const std::uint8_t* p) {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
std::string Name(const std::uint8_t* p, std::size_t length) {
    std::size_t n = 0;
    while (n < length && p[n]) ++n;
    return std::string(reinterpret_cast<const char*>(p), n);
}
}  // namespace

bool Parse(const std::uint8_t* data, std::size_t size, Layout layout, std::vector<Entry>* out) {
    out->clear();
    if (layout == Layout::kGodOfWarII) {
        if (size < 4) return false;
        const std::uint32_t count = U32(data);
        const std::size_t table = 4 + std::size_t(count) * 36;
        if (table > size) return false;
        for (std::uint32_t i = 0; i < count; ++i) {
            const std::uint8_t* e = data + 4 + std::size_t(i) * 36;
            const std::uint32_t copies = U32(e + 28), index = U32(e + 32);
            if (table + (std::size_t(index) + copies) * 4 > size) {
                out->clear();
                return false;
            }
            Entry entry;
            entry.name = Name(e, 24);
            entry.size = U32(e + 24);
            for (std::uint32_t k = 0; k < copies; ++k) {
                const std::uint32_t location = U32(data + table + (std::size_t(index) + k) * 4);
                entry.copies.push_back(location < kPart2Base ? Copy{0, location} : Copy{1, location - kPart2Base});
            }
            out->push_back(std::move(entry));
        }
        return true;
    }
    for (std::size_t at = 0; at + 24 <= size; at += 24) {
        const std::uint8_t* e = data + at;
        if (e[0] == 0) break;
        const std::uint32_t part = U32(e + 12);
        if (part > 1) {
            out->clear();
            return false;
        }
        Entry entry;
        entry.name = Name(e, 12);
        entry.size = U32(e + 16);
        entry.copies.push_back(Copy{int(part), U32(e + 20)});
        out->push_back(std::move(entry));
    }
    return true;
}

const Entry* Find(const std::vector<Entry>& entries, const std::string& name) {
    for (const Entry& e : entries) {
        if (e.name.size() != name.size()) continue;
        bool same = true;
        for (std::size_t i = 0; i < name.size() && same; ++i)
            same = std::toupper(static_cast<unsigned char>(e.name[i])) == std::toupper(static_cast<unsigned char>(name[i]));
        if (same) return &e;
    }
    return nullptr;
}

std::vector<std::pair<std::uint32_t, std::uint32_t>> SectorRuns(const std::vector<Entry>& entries,
                                                                const std::function<bool(const std::string&)>& wanted,
                                                                const std::uint32_t (&part_lsns)[2]) {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> runs;
    for (const Entry& e : entries) {
        if (!wanted(e.name)) continue;
        for (const Copy& c : e.copies) {
            const std::uint32_t first = Lsn(c, part_lsns);
            runs.push_back({first, first + e.Sectors()});
        }
    }
    return runs;
}

}  // namespace ps2host::smc
