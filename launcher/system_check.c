/*
 * system_check.c -- system_check.h: what the machine lacks for the build and the game, all of it at once.
 *
 * The Vulkan side asks the loader as the game will (no window, no device made): the instance at the lower of the
 * loader's version and 1.3, every device's version, the floor's extensions and features - then the game's own rule
 * (ps2gpu/vk_floor_rule.h). One device that passes is enough: the game takes the best one.
 */
#include "system_check.h"

#include <SDL3/SDL.h>

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>

#include "ps2gpu/vk_floor_rule.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/statvfs.h>
#endif

/* Appended to buf (cut at n). */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
static void say(char *buf, size_t n, const char *fmt, ...)
{
    size_t used = strlen(buf);
    va_list ap;
    if (used + 1 >= n)
        return;
    va_start(ap, fmt);
    vsnprintf(buf + used, n - used, fmt, ap);
    va_end(ap);
}

static int forced(const char *what)
{
    const char *t = SDL_getenv("PS2_LAUNCHER_TEST_MISSING");
    return t && SDL_strstr(t, what) != NULL;
}

/* Free MB in `folder` (its drive), or -1 where unknown. */
static long long free_mb(const char *folder)
{
#ifdef _WIN32
    ULARGE_INTEGER avail;
    wchar_t w[1024];
    if (!MultiByteToWideChar(CP_UTF8, 0, folder, -1, w, 1024))
        return -1;
    if (!GetDiskFreeSpaceExW(w, &avail, NULL, NULL))
        return -1;
    return (long long)(avail.QuadPart / (1024ull * 1024ull));
#else
    struct statvfs s;
    if (statvfs(folder, &s) != 0)
        return -1;
    return (long long)((unsigned long long)s.f_bavail * s.f_frsize / (1024ull * 1024ull));
#endif
}

static int has_extension(PFN_vkEnumerateDeviceExtensionProperties list, VkPhysicalDevice gpu, const char *name)
{
    uint32_t count = 0, i;
    VkExtensionProperties *offered;
    int found = 0;
    if (list(gpu, NULL, &count, NULL) != VK_SUCCESS || !count)
        return 0;
    offered = (VkExtensionProperties *)SDL_calloc(count, sizeof *offered);
    if (!offered)
        return 0;
    if (list(gpu, NULL, &count, offered) == VK_SUCCESS)
        for (i = 0; i < count && !found; i++)
            found = !strcmp(offered[i].extensionName, name);
    SDL_free(offered);
    return found;
}

/* 1: a device meets the floor; 0: none (`why` says what the best one lacks, or that Vulkan is not there). */
static int vulkan_floor(char *why, size_t n, char *found, size_t found_n)
{
    SDL_SharedObject *lib;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_vkEnumerateInstanceVersion version_fn;
    PFN_vkCreateInstance create;
    VkApplicationInfo app;
    VkInstanceCreateInfo ici;
    VkInstance instance = VK_NULL_HANDLE;
    uint32_t loader = VK_API_VERSION_1_0, api, count = 0, i;
    VkPhysicalDevice gpus[16];
    int ok = 0, best_api = -1;
#ifdef _WIN32
    lib = SDL_LoadObject("vulkan-1.dll");
#else
    lib = SDL_LoadObject("libvulkan.so.1");
    if (!lib)
        lib = SDL_LoadObject("libvulkan.so");
#endif
    snprintf(why, n, "Vulkan (no Vulkan driver found - update the graphics driver)");
    snprintf(found, found_n, "no Vulkan loader");
    if (!lib)
        return 0;
    gipa = (PFN_vkGetInstanceProcAddr)SDL_LoadFunction(lib, "vkGetInstanceProcAddr");
    if (!gipa) {
        SDL_UnloadObject(lib);
        return 0;
    }
    version_fn = (PFN_vkEnumerateInstanceVersion)gipa(VK_NULL_HANDLE, "vkEnumerateInstanceVersion");
    if (version_fn)
        version_fn(&loader);
    api = VK_MAKE_API_VERSION(0, VK_API_VERSION_MAJOR(loader), VK_API_VERSION_MINOR(loader), 0);
    if (api > VK_API_VERSION_1_3)
        api = VK_API_VERSION_1_3;
    create = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
    memset(&app, 0, sizeof app);
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "launcher check";
    app.apiVersion = api;
    memset(&ici, 0, sizeof ici);
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (!create || create(&ici, NULL, &instance) != VK_SUCCESS) {
        snprintf(found, found_n, "loader %u.%u, no instance", VK_API_VERSION_MAJOR(loader), VK_API_VERSION_MINOR(loader));
        SDL_UnloadObject(lib);
        return 0;
    }
    {
        PFN_vkEnumeratePhysicalDevices devices =
            (PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
        PFN_vkGetPhysicalDeviceProperties props =
            (PFN_vkGetPhysicalDeviceProperties)gipa(instance, "vkGetPhysicalDeviceProperties");
        PFN_vkEnumerateDeviceExtensionProperties exts =
            (PFN_vkEnumerateDeviceExtensionProperties)gipa(instance, "vkEnumerateDeviceExtensionProperties");
        PFN_vkGetPhysicalDeviceFeatures2 features2 =
            (PFN_vkGetPhysicalDeviceFeatures2)gipa(instance, "vkGetPhysicalDeviceFeatures2");
        PFN_vkDestroyInstance destroy = (PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");
        count = 16;
        if (devices && props && exts && devices(instance, &count, gpus) >= 0) {
            found[0] = 0;
            for (i = 0; i < count && !ok; i++) {
                VkPhysicalDeviceProperties p;
                Ps2gpuVkOffer o;
                uint32_t dev_api;
                char lack[320];
                props(gpus[i], &p);
                dev_api = VK_MAKE_API_VERSION(0, VK_API_VERSION_MAJOR(p.apiVersion), VK_API_VERSION_MINOR(p.apiVersion), 0);
                if (dev_api > api)
                    dev_api = api;
                memset(&o, 0, sizeof o);
                o.api_major = VK_API_VERSION_MAJOR(dev_api);
                o.api_minor = VK_API_VERSION_MINOR(dev_api);
                if (dev_api >= VK_API_VERSION_1_1 && dev_api < VK_API_VERSION_1_3) {
                    o.dynamic_rendering_ext = has_extension(exts, gpus[i], VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
                    o.extended_dynamic_state_ext = has_extension(exts, gpus[i], VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME);
                    o.depth_stencil_resolve_ext = has_extension(exts, gpus[i], VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME);
                    o.create_renderpass2_ext = has_extension(exts, gpus[i], VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME);
                    if (features2 && o.dynamic_rendering_ext && o.extended_dynamic_state_ext) {
                        VkPhysicalDeviceExtendedDynamicStateFeaturesEXT eds;
                        VkPhysicalDeviceDynamicRenderingFeaturesKHR dr;
                        VkPhysicalDeviceFeatures2 f2;
                        memset(&eds, 0, sizeof eds);
                        memset(&dr, 0, sizeof dr);
                        memset(&f2, 0, sizeof f2);
                        eds.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT;
                        dr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR;
                        dr.pNext = &eds;
                        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                        f2.pNext = &dr;
                        features2(gpus[i], &f2);
                        o.dynamic_rendering_feature = dr.dynamicRendering == VK_TRUE;
                        o.extended_dynamic_state_feature = eds.extendedDynamicState == VK_TRUE;
                    }
                }
                ok = ps2gpu_vk_floor(&o, lack, sizeof lack) != PS2GPU_VK_FLOOR_NONE;
                say(found, found_n, "%s (Vulkan %u.%u); ", p.deviceName, (unsigned)o.api_major, (unsigned)o.api_minor);
                if (!ok && (int)dev_api > best_api) {
                    best_api = (int)dev_api;
                    snprintf(why, n, "%s (the graphics card \"%s\" has Vulkan %u.%u - a newer driver may bring it)",
                             lack, p.deviceName, o.api_major, o.api_minor);
                }
            }
            if (!count)
                snprintf(found, found_n, "no Vulkan device");
        }
        if (destroy)
            destroy(instance, NULL);
    }
    SDL_UnloadObject(lib);
    return ok;
}

int ps_system_check(const PsSystemNeeds *needs, char *out, size_t out_n, char *log, size_t log_n)
{
    int missing = 0;
    char why[512], found[512];
    long long disk;
    unsigned long long ram;
    int vulkan_ok;
    out[0] = 0;
    log[0] = 0;
#if defined(__x86_64__) || defined(_M_X64)
    if (!SDL_HasAVX2() || forced("avx2")) {
        say(out, out_n, "- a processor with AVX2 (Intel from 2013, AMD from 2015)\n");
        missing++;
    }
    say(log, log_n, "system check: AVX2 %s\n", SDL_HasAVX2() ? "yes" : "no");
#endif
    ram = (unsigned long long)SDL_GetSystemRAM();
    say(log, log_n, "system check: RAM %llu MB (needed %llu MB)\n", ram, (unsigned long long)needs->need_ram_mb);
    if (ram < needs->need_ram_mb || forced("ram")) {
        say(out, out_n, "- %llu MB of RAM (this PC has %llu MB)\n", (unsigned long long)needs->need_ram_mb, ram);
        missing++;
    }
    disk = free_mb(needs->folder);
    say(log, log_n, "system check: free disk on %s - %lld MB free, needed %llu MB\n", needs->folder, disk,
        (unsigned long long)needs->need_disk_mb);
    if ((disk >= 0 && (unsigned long long)disk < needs->need_disk_mb) || forced("disk")) {
        say(out, out_n, "- %llu MB free on the drive of %s (%lld MB free)\n", (unsigned long long)needs->need_disk_mb,
            needs->folder, disk < 0 ? 0 : disk);
        missing++;
    }
    vulkan_ok = vulkan_floor(why, sizeof why, found, sizeof found);
    if (!vulkan_ok || forced("vulkan")) {
        if (vulkan_ok)
            snprintf(why, sizeof why, "Vulkan 1.3, or 1.1 with VK_KHR_dynamic_rendering (a test: "
                                      "PS2_LAUNCHER_TEST_MISSING)");
        say(out, out_n, "- %s\n", why);
        missing++;
    }
    say(log, log_n, "system check: Vulkan: %s\n", found);
    return missing;
}
