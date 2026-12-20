/*
 * system_check.h -- before the player's build: everything the machine lacks, named together (consolidation A.14,
 * rule R45; Option C's lesson: a start check names every missing feature, and a test-only path is never reachable
 * from a player's failure). AVX2 (an x86-64 build's floor), the Vulkan floor (ps2gpu/vk_floor_rule.h - the game's
 * own rule), RAM for the build, free disk for the build and the game.
 */
#ifndef PS_SYSTEM_CHECK_H
#define PS_SYSTEM_CHECK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t need_ram_mb;       /* the machine's RAM, MB (one compile process + the system) */
    uint64_t need_disk_mb;      /* free space where the game is built, MB */
    const char *folder;         /* that folder */
} PsSystemNeeds;

/* The missing things, one line each ("- ...\n") into `out`; their number (0: nothing missing). The log line of
 * each check (what was found) goes to `log` the same way. PS2_LAUNCHER_TEST_MISSING=avx2,vulkan,ram,disk (any of
 * them) reports those as missing - forced_failures' switch; a player never sets it. */
int ps_system_check(const PsSystemNeeds *needs, char *out, size_t out_n, char *log, size_t log_n);

#ifdef __cplusplus
}
#endif

#endif
