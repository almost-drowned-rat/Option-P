/*
 * The toolkit's diagnosis switches and their log lines - one convention (consolidation A.8; the collection's G39,
 * G40, Z27, OC25, 2026-12-14). A switch is a name ("vif_watch"); it is set either for one run by
 * `--setting diag.vif_watch=...` (the run's command line, a runkit leg's args) or by the environment variable
 * PS2HOST_VIF_WATCH (the old way, every existing switch keeps it). The setting wins. Never in pc_settings.ini's menu,
 * never a player's switch.
 *
 *     static const bool on = ps2host::DiagOn("gpu_log");                       // read once, kept: hot paths
 *     static const ps2host::DiagList pcs = ps2host::DiagValues("vu_watch_pc", 16);   // "1A0,1B8"
 *     if (pcs.Has(pc) && ps2host::LogLimited("vu_watch", 300)) ps2host::LogQueued("[vuwatch] ...");
 *
 * Lists and ranges are parsed here, once - "a,b,c" and "lo-hi" in the base given (16 for addresses, 10 for
 * frames and counts), a 0x prefix taken in either - not by hand at each switch (Z27: ten hand-written parsers,
 * two of them wrong on a trailing comma). A switch that changes what the game does (a what-if) also logs one
 * line as it is read (DiagNote), so a run's log says what it ran with.
 *
 * LogLimited(key, max): true for the first `max` calls with that key, then one "[diag] <key>: further lines
 * dropped" line and false - a repeated message cannot fill the disk or stall the run (OC25).
 */
#ifndef PS2HOST_DIAG_H
#define PS2HOST_DIAG_H

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ps2host {

/* The switch's text: the setting diag.<name>, else the environment's PS2HOST_<NAME>, else "" (off). */
std::string Diag(const char* name);
bool DiagOn(const char* name);
/* Its number (base 10, or a 0x prefix), or `fallback` when not set or not a number. */
long long DiagInt(const char* name, long long fallback);

/* A switch's values and ranges ("1A0,200-2FF"). */
struct DiagList {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;   // inclusive
    bool Empty() const { return ranges.empty(); }
    bool Has(std::uint64_t v) const {
        for (const auto& r : ranges)
            if (v >= r.first && v <= r.second) return true;
        return false;
    }
};
DiagList ParseDiagList(const std::string& text, int base);
DiagList DiagValues(const char* name, int base);

/* True the first `max` times for `key`; then one dropped-lines note and false. Thread-safe. */
bool LogLimited(const char* key, int max);

/* "[diag] <name>=<value>: <what>" once per name, for a switch that changes what runs. */
void DiagNote(const char* name, const char* what);

}  // namespace ps2host

#endif
