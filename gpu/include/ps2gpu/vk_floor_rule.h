#ifndef PS2GPU_VK_FLOOR_RULE_H
#define PS2GPU_VK_FLOOR_RULE_H

/* The Vulkan floor's rule (the maintainer 2026-12-13): a device on Vulkan 1.3 core, or on 1.1 / 1.2 with
   VK_KHR_dynamic_rendering and VK_EXT_extended_dynamic_state (below 1.2 also VK_KHR_depth_stencil_resolve and
   VK_KHR_create_renderpass2), their features on. In C and in one place, so the game (gpu_internal.h VkFloorPath)
   and the release launcher (launcher.c's check before the player's build: consolidation A.14, rule R45) decide
   alike - what the device offers comes in, the path and what it lacks come out. */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define PS2GPU_VK_FLOOR_NONE 0
#define PS2GPU_VK_FLOOR_11 11       /* 1.1 / 1.2 with the extensions */
#define PS2GPU_VK_FLOOR_13 13       /* core 1.3 */

/* What a device offers, as the rule reads it. api_major / api_minor: the lower of the instance's and the device's.
   The two features are read only when the extensions are all there (ask the device only then). */
typedef struct Ps2gpuVkOffer {
    uint32_t api_major, api_minor;
    int dynamic_rendering_ext, extended_dynamic_state_ext, depth_stencil_resolve_ext, create_renderpass2_ext;
    int dynamic_rendering_feature, extended_dynamic_state_feature;
} Ps2gpuVkOffer;

static inline void ps2gpu_vk_floor_add_(char* lack, size_t n, const char* name) {
    const size_t used = strlen(lack);
    if (used + 1 >= n) return;
    snprintf(lack + used, n - used, "%s%s", used ? ", " : "", name);
}

/* The path the device draws on (PS2GPU_VK_FLOOR_13 / _11), or PS2GPU_VK_FLOOR_NONE with `missing` naming what it
   lacks ("Vulkan 1.1", or "Vulkan 1.3, or 1.1 with <the extensions or features>"). */
static inline int ps2gpu_vk_floor(const Ps2gpuVkOffer* o, char* missing, size_t n) {
    char lack[256];
    const uint32_t api = o->api_major * 100u + o->api_minor;
    if (missing && n) missing[0] = 0;
    if (api >= 103u) return PS2GPU_VK_FLOOR_13;
    if (api < 101u) {
        if (missing && n) snprintf(missing, n, "Vulkan 1.1");
        return PS2GPU_VK_FLOOR_NONE;
    }
    lack[0] = 0;
    if (!o->dynamic_rendering_ext) ps2gpu_vk_floor_add_(lack, sizeof lack, "VK_KHR_dynamic_rendering");
    if (!o->extended_dynamic_state_ext) ps2gpu_vk_floor_add_(lack, sizeof lack, "VK_EXT_extended_dynamic_state");
    if (api < 102u) {
        if (!o->depth_stencil_resolve_ext) ps2gpu_vk_floor_add_(lack, sizeof lack, "VK_KHR_depth_stencil_resolve");
        if (!o->create_renderpass2_ext) ps2gpu_vk_floor_add_(lack, sizeof lack, "VK_KHR_create_renderpass2");
    }
    if (!lack[0]) {
        if (!o->dynamic_rendering_feature) ps2gpu_vk_floor_add_(lack, sizeof lack, "dynamicRendering");
        if (!o->extended_dynamic_state_feature) ps2gpu_vk_floor_add_(lack, sizeof lack, "extendedDynamicState");
    }
    if (!lack[0]) return PS2GPU_VK_FLOOR_11;
    if (missing && n) snprintf(missing, n, "Vulkan 1.3, or 1.1 with %s", lack);
    return PS2GPU_VK_FLOOR_NONE;
}

#endif
