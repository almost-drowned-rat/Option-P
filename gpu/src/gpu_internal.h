/* The Vulkan objects behind ps2gpu::Gpu, for the library's own sources. */

#ifndef PS2GPU_GPU_INTERNAL_H
#define PS2GPU_GPU_INTERNAL_H

#include <volk.h>

#include <cstdlib>
#ifndef _WIN32
#include <dlfcn.h>
#endif
/* volkInitialize, or - SDL_VULKAN_LIBRARY set (Android: the app's driver shim, which picks the system driver or the
   player's Turnip) - that library's vkGetInstanceProcAddr, so the game and SDL's surface use the same Vulkan. */
inline VkResult LoadVulkan() {
#ifndef _WIN32
    if (const char* lib = std::getenv("SDL_VULKAN_LIBRARY"); lib && *lib) {
        if (void* h = dlopen(lib, RTLD_NOW | RTLD_LOCAL)) {
            if (auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(h, "vkGetInstanceProcAddr"))) {
                volkInitializeCustom(gipa);
                return VK_SUCCESS;
            }
        }
    }
#endif
    return volkInitialize();
}

#include "ps2gpu/vk_floor_rule.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <string>
#include <utility>
#include <vector>

#include "ps2gpu/gs_renderer.h"

/* The device runs the Vulkan 1.1 / 1.2 + extensions path (VkFloorUse): the shader headers' spirv_<name> pick by it. */
extern bool ps2gpu_vk11;

namespace ps2gpu {

/* SubmitStats: submissions, the time spent waiting for the GPU, and what
   waited (a read-back of which kind, a resize, a full ring). */
inline std::uint64_t g_submits = 0;
/* The one queue the renderer and the display share: Vulkan wants its
   submissions, presents and the device's wait-idle from one thread at a
   time, and the display presents from a thread of its own. */
inline std::mutex g_queue_lock;
/* The renderer's waits for g_queue_lock (its submits; the present thread may hold it), summed - the GPU thread log's. */
inline std::atomic<std::uint64_t> g_queue_wait_ns{0};
/* ...and its waits for the GPU (a recording slot's fence: the ring full, or a sync), summed. */
inline std::atomic<std::uint64_t> g_gpu_wait_ns{0};
/* PS2HOST_GPU_CHUNK_STATS' counters (GpuChunkCounters, P1 2026-12-11): vkQueueSubmit's time, the Flushes, and the
   sync Submits by why (the first kSyncWhys distinct whys, the rest in the last). */
inline std::atomic<std::uint64_t> g_submit_ns{0};
inline std::atomic<std::uint64_t> g_flushes{0};
constexpr int kSyncWhys = 16;
inline const char* g_sync_why[kSyncWhys] = {};
inline std::atomic<std::uint64_t> g_sync_count[kSyncWhys] = {};
inline void CountSync(const char* why) {
    int i = 0;
    for (; i < kSyncWhys - 1; ++i) {
        if (g_sync_why[i] == why) break;
        if (!g_sync_why[i]) {
            g_sync_why[i] = why;
            break;
        }
    }
    g_sync_count[i].fetch_add(1, std::memory_order_relaxed);
}
/* VK_EXT_extended_dynamic_state3's colour blending - enable, equation, write mask - as dynamic state: the GS
   renderer's pipelines then differ by shader only, not by each draw's blending (agent L, 2026-11-22: ZOE's boss
   fight bound a pipeline every third draw, the alpha-blended and opaque passes taking turns; a bind on Turnip
   copies its program state, ~20 % of the renderer's thread). Taken where the device offers all three, unless
   PS2HOST_GPU_DYNAMIC_BLEND=0; set by whoever makes the device (the window's, or VulkanGpu's own). */
inline std::atomic<bool> g_dynamic_blend{false};
/* GPU BLENDING (SetGpuBlending; the maintainer 2026-12-07, report 188076: an RX 6800 on AMD's Windows driver 2.0.353
   drew a black picture, only lights, with dynamic blending - fine with it off): AUTO leaves it off on AMD's
   proprietary driver (every version: the cost is small on the desktop cards it runs on), on elsewhere (RADV,
   NVIDIA, Turnip, ...); FAST on wherever offered; COMPATIBLE off. The renderer's "[gpu] blending:" line says why. */
inline std::atomic<int> g_gpu_blending{int(GpuBlending::kAuto)};
inline std::atomic<const char*> g_dynamic_blend_why{"not offered"};
/* PS2HOST_PIPELINE_STATS=1 (a measurement, P 2026-12-09): the GS pipelines made with the driver's statistics
   captured (VK_KHR_pipeline_executable_properties) and each one's logged - registers, occupancy, instructions as the
   driver names them - to see what the textured gs.frag pipelines cost the GPU in registers (12-04: any early exit
   of a textured draw's shading -0.6 ms at 5x, whichever: its code's size, not its work). Set by whoever makes the
   device (OfferPipelineStats). */
inline std::atomic<bool> g_pipeline_stats{false};
inline bool OfferPipelineStats(VkPhysicalDevice gpu, VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR* f,
                               std::vector<const char*>* extensions) {
    const char* e = std::getenv("PS2HOST_PIPELINE_STATS");
    if (!e || e[0] != '1') return false;
    std::uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> offered(count);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, offered.data());
    for (const VkExtensionProperties& x : offered)
        if (std::strcmp(x.extensionName, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) == 0) {
            f->pipelineExecutableInfo = VK_TRUE;
            extensions->push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
            return true;
        }
    std::fprintf(stderr, "[gpu] PS2HOST_PIPELINE_STATS: the device has no VK_KHR_pipeline_executable_properties\n");
    return false;
}
/* PS2HOST_GPU_SHUFFLE_DRAWS (P 2026-12-15): the 16-bit shuffles' moves and whole swaps as one fragment draw into the
   target, not a compute pass over it (gs_renderer.cpp's RecordShuffle16). 1 (the default): all it can; 2: only those
   that do not read their own target (no feedback loop asked of the device, the targets made as before); 0: none - the
   compute passes as before 12-15 (for the A/B and the pixel comparison). 3: as 1, the targets made for an input
   attachment's read of their own pixel (PS2HOST_GPU_TARGET_USAGE=input's default). Read once. */
inline int ShuffleDrawsEnv() {
    static const int mode = [] {
        const char* e = std::getenv("PS2HOST_GPU_SHUFFLE_DRAWS");
        return !e || !*e ? 1 : *e == '0' ? 0 : *e == '2' ? 2 : 1;
    }();
    return mode;
}
/* PS2HOST_GPU_TARGET_USAGE (P 2026-12-15): which usage bits the upscaled colour targets get besides COLOR_ATTACHMENT,
   SAMPLED and TRANSFER - to measure which a driver lets go free (its compression): plain (none), loop (the feedback
   loop's, where the device has it), input (an input attachment's, where the device has dynamic rendering local read)
   or storage (STORAGE). Unset (P 2026-12-15, the usage matrix at 5x: input 53.2 / 53.5, loop 52.9 / 53.1, plain 51.1 /
   51.3, storage 50.7 / 49.8 pictures a second; plain and input exact 42 of 42): the best the device has - input where
   it has VK_KHR_dynamic_rendering_local_read, else loop where it has VK_EXT_attachment_feedback_loop_layout, else plain
   (Android's system drivers, older Mesa: snapshots) - with SHUFFLE_DRAWS 1 (0 and 2: neither bit); STORAGE only by
   PS2HOST_GPU_TARGET_STORAGE=1. SHUFFLE_DRAWS=3 with it unset: input. The shuffle draws that read their own target read it the way its usage allows - through
   the feedback loop, an input attachment, or else a snapshot of the rectangle (a copy, then sampled): the same pixels
   every way. Native targets keep STORAGE throughout. Read once. */
enum TargetUsageChoice { kUsageDefault = -1, kUsagePlain = 0, kUsageLoop = 1, kUsageInput = 2, kUsageStorage = 3 };
inline int TargetUsageEnv() {
    static const int usage = [] {
        const char* e = std::getenv("PS2HOST_GPU_TARGET_USAGE");
        if (!e || !*e) {
            const char* d = std::getenv("PS2HOST_GPU_SHUFFLE_DRAWS");
            return d && *d == '3' ? int(kUsageInput) : int(kUsageDefault);
        }
        if (std::strcmp(e, "plain") == 0) return int(kUsagePlain);
        if (std::strcmp(e, "loop") == 0) return int(kUsageLoop);
        if (std::strcmp(e, "input") == 0) return int(kUsageInput);
        if (std::strcmp(e, "storage") == 0) return int(kUsageStorage);
        std::fprintf(stderr, "[gpu] PS2HOST_GPU_TARGET_USAGE=%s: not plain, loop, input or storage - as unset\n", e);
        return int(kUsageDefault);
    }();
    return usage;
}
/* VK_EXT_attachment_feedback_loop_layout enabled on the device (OfferFeedbackLoop; whoever makes the device sets it):
   a target can be its own draw's colour attachment and sampled texture at once - the shuffle draws that read the
   target they write (gs_renderer.cpp). */
inline std::atomic<bool> g_feedback_loop{false};
inline bool OfferFeedbackLoop(VkPhysicalDevice gpu, VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT* f,
                              std::vector<const char*>* extensions) {
    // (Only where the targets may get its usage: PS2HOST_GPU_TARGET_USAGE unset or loop.)
    if (ShuffleDrawsEnv() != 1 || (TargetUsageEnv() != kUsageDefault && TargetUsageEnv() != kUsageLoop)) return false;
    std::uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> offered(count);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, offered.data());
    bool has = false;
    for (const VkExtensionProperties& x : offered)
        has = has || std::strcmp(x.extensionName, VK_EXT_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_EXTENSION_NAME) == 0;
    if (!has) return false;
    VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT query{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &query;
    vkGetPhysicalDeviceFeatures2(gpu, &f2);
    if (!query.attachmentFeedbackLoopLayout) return false;
    *f = VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT};
    f->attachmentFeedbackLoopLayout = VK_TRUE;
    extensions->push_back(VK_EXT_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_EXTENSION_NAME);
    return true;
}
/* VK_KHR_dynamic_rendering_local_read enabled on the device (OfferLocalRead; whoever makes the device sets it): a
   target that is its own shuffle draw's colour attachment read as an input attachment at the fragment's own pixel
   (PS2HOST_GPU_TARGET_USAGE unset or input, or SHUFFLE_DRAWS=3) - no feedback-loop usage on the targets then. (Both
   extensions may be enabled at once: the targets' usage takes one, TargetFor's usage_at.) */
inline std::atomic<bool> g_local_read{false};
inline bool OfferLocalRead(VkPhysicalDevice gpu, VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR* f,
                           std::vector<const char*>* extensions) {
    if (ShuffleDrawsEnv() != 1 || (TargetUsageEnv() != kUsageInput && TargetUsageEnv() != kUsageDefault)) return false;
    // (Said only where input was asked for: unset, a device without it simply takes the next way.)
    const bool asked = TargetUsageEnv() == kUsageInput;
    std::uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> offered(count);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, offered.data());
    bool has = false;
    for (const VkExtensionProperties& x : offered)
        has = has || std::strcmp(x.extensionName, VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME) == 0;
    if (!has) {
        if (asked)
            std::fprintf(stderr, "[gpu] PS2HOST_GPU_TARGET_USAGE=input: the device has no %s - snapshots instead\n",
                         VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME);
        return false;
    }
    VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR query{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &query;
    vkGetPhysicalDeviceFeatures2(gpu, &f2);
    if (!query.dynamicRenderingLocalRead) {
        if (asked)
            std::fprintf(stderr, "[gpu] PS2HOST_GPU_TARGET_USAGE=input: dynamicRenderingLocalRead not offered - "
                                 "snapshots instead\n");
        return false;
    }
    *f = VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR};
    f->dynamicRenderingLocalRead = VK_TRUE;
    extensions->push_back(VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME);
    return true;
}
/* The device's offer: true with `f3` filled in (all three on) and the extension's name added to `extensions` - the
   caller chains `f3` into its features and enables them, then sets g_dynamic_blend. */
inline bool OfferDynamicBlend(VkPhysicalDevice gpu, VkPhysicalDeviceExtendedDynamicState3FeaturesEXT* f3,
                              std::vector<const char*>* extensions) {
    if (const char* e = std::getenv("PS2HOST_GPU_DYNAMIC_BLEND"); e && e[0] == '0') {
        g_dynamic_blend_why = "PS2HOST_GPU_DYNAMIC_BLEND=0";
        return false;
    }
    const GpuBlending mode = GpuBlending(g_gpu_blending.load());
    if (mode == GpuBlending::kCompatible) {
        g_dynamic_blend_why = "GPU BLENDING compatible";
        return false;
    }
    if (mode == GpuBlending::kAuto) {
        VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &driver;
        vkGetPhysicalDeviceProperties2(gpu, &p2);
        if (driver.driverID == VK_DRIVER_ID_AMD_PROPRIETARY) {
            g_dynamic_blend_why = "auto: AMD proprietary driver";
            return false;
        }
    }
    g_dynamic_blend_why = mode == GpuBlending::kFast ? "GPU BLENDING fast" : "auto";
    std::uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> offered(count);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, offered.data());
    bool has = false;
    for (const auto& e : offered) has = has || std::string(e.extensionName) == VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME;
    if (!has) {
        g_dynamic_blend_why = "not offered";
        return false;
    }
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &query;
    vkGetPhysicalDeviceFeatures2(gpu, &f2);
    if (!query.extendedDynamicState3ColorBlendEnable || !query.extendedDynamicState3ColorBlendEquation ||
        !query.extendedDynamicState3ColorWriteMask) {
        g_dynamic_blend_why = "not offered";
        return false;
    }
    *f3 = VkPhysicalDeviceExtendedDynamicState3FeaturesEXT{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
    f3->extendedDynamicState3ColorBlendEnable = VK_TRUE;
    f3->extendedDynamicState3ColorBlendEquation = VK_TRUE;
    f3->extendedDynamicState3ColorWriteMask = VK_TRUE;
    extensions->push_back(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
    return true;
}
inline double g_wait_seconds = 0;
inline GpuWaitObserver g_wait_observer = nullptr;      // SetGpuWaitObserver
/* A driver call's time on the profiler's timeline (only with an observer, over 20 us; P1 2026-12-11: does the
   driver block the renderer's thread inside a submit?). */
struct DriverSpan {
    const char* what;
    std::chrono::steady_clock::time_point from = std::chrono::steady_clock::now();
    explicit DriverSpan(const char* w) : what(w) {}
    ~DriverSpan() {
        if (!g_wait_observer) return;
        const auto to = std::chrono::steady_clock::now();
        if (to - from < std::chrono::microseconds(20)) return;
        const auto ns = [](std::chrono::steady_clock::time_point t) {
            return std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count());
        };
        g_wait_observer(what, ns(from), ns(to));
    }
};
/* The GPU's time on the command buffers handed over, in all (timestamps at
   each one's start and end; GpuBusyNanoseconds). */
inline std::atomic<std::uint64_t> g_gpu_ns{0};
/* PS2HOST_GPU_PROFILE: the display's own GPU time, apart from the renderer's (its
   presents' command buffers: clear, AA / FSR, blit, overlay; and the paced copies). */
inline std::atomic<std::uint64_t> g_display_present_ns{0}, g_display_copy_ns{0}, g_display_presents{0};
/* ...of those presents, the ones that showed the post chain's last result again (PRESENT REUSE, present_reuse.h). */
inline std::atomic<std::uint64_t> g_display_reused{0};
/* PS2HOST_GPU_PROFILE: a present's steps, each from the end of the one before (timestamps at the bottom of the pipe:
   the GPU done with all before it): anti-aliasing, bloom, the label, scaling + sharpening, the window's blit +
   overlay (P 2026-12-10: God of War II's post at 1080 ~1.9 ms a picture, by step unknown). */
// (SMAA's in three since 2026-12-12: the copy in + edges, the weights, the blend; FXAA's / none's all in kPostAa.)
enum { kPostAaEdges, kPostAaWeights, kPostAa, kPostBloom, kPostLabel, kPostScale, kPostBlit, kPostSteps };
inline std::atomic<std::uint64_t> g_display_post_ns[kPostSteps] = {};
/* PS2HOST_GPU_PROFILE: the GPU's time by what it did (GpuProfileReport). */
/* (kProfSwizzle: a colour target to memory; from memory, depth out / in, the views' conversions and the channel
   shuffle each apart - P 2026-12-01: GoW II's 16:9 1920x1080 "swizzle" was a fifth of its GPU time, by kind unknown.) */
enum ProfileKind { kProfOther, kProfDraw, kProfSwizzle, kProfLinear, kProfMemory, kProfFeedback, kProfDecode,
                   kProfUpload, kProfClear, kProfDate, kProfReadback, kProfFromMemory, kProfDepthOut, kProfDepthIn,
                   kProfConvert, kProfShuffle, kProfKinds };
inline std::atomic<std::uint64_t> g_profile_ns[kProfKinds] = {};
/* PS2HOST_GPU_COUNT: the marks of each kind recorded (VulkanGpu::CountMark) - the non-draw work by kind, profiled or
   not (RendererCounters' "work by kind"). */
inline std::atomic<std::uint64_t> g_mark_counts[kProfKinds] = {};
/* PS2HOST_GPU_PROFILE: the draws' time by their tag too (MarkDraw: the
   renderer's - its target and what kind of draw), for the report's list of
   the dearest. Only where the slots are retired, under the lock. */
inline std::mutex g_draw_ns_lock;
inline std::unordered_map<std::uint32_t, std::uint64_t> g_draw_ns;
/* The same for the views' conversions (MarkTagged, kProfConvert: which way, the PSMs and widths - P, 2026-12-02:
   13 % of God of War II's GPU at 1080p, by kind unknown), under the same lock. */
inline std::unordered_map<std::uint32_t, std::uint64_t> g_convert_ns;
/* The same for the channel shuffles (MarkTagged, kProfShuffle: ShuffleTag - which way, the target's and source's
   FBP, the image pixels visited - P 12-13: 8.9 % of God of War II's GPU on his PCSX2 fight dump, by kind unknown). */
inline std::unordered_map<std::uint32_t, std::uint64_t> g_shuffle_ns;
struct WaitReason { const char* why; std::uint64_t count; double seconds; };
inline WaitReason g_waits[16] = {};
inline void CountWait(const char* why, double seconds) {
    for (WaitReason& w : g_waits) {
        if (!w.why) w.why = why;
        if (w.why == why || std::string(w.why) == why) {
            ++w.count;
            w.seconds += seconds;
            return;
        }
    }
}

class VulkanGpu final : public Gpu {
public:
    ~VulkanGpu() override;
    bool Init(std::string* error);
    /* On a device someone else made and keeps (a Display's): only the command
       pool, command buffers and fences are this one's own. */
    bool InitShared(VkInstance instance, VkPhysicalDevice gpu, VkDevice device, std::uint32_t family, VkQueue queue,
                    bool dual_source, const std::string& describe, std::string* error);
    std::string Describe() const override { return describe_; }
    /* samplerAnisotropy (enabled where supported) and the device's limit into sampler_anisotropy, max_anisotropy. */
    void NoteAnisotropy(VkPhysicalDevice physical, const VkPhysicalDeviceFeatures& supported);

    std::uint32_t FindMemory(std::uint32_t bits, VkMemoryPropertyFlags wanted) const;
    /* Records into the open command buffer (opening one if none is), to run
       at the next Submit: a frame's work goes to the GPU in one submission.
       A rendering pass left open (RecordInPass) is ended first. */
    template <typename F>
    void Record(F&& record, int line = __builtin_LINE());
    /* The same, leaving a rendering pass a previous call left open: for draws
       that continue it (end_pass says how to end one). */
    template <typename F>
    void RecordInPass(F&& record);
    std::function<void(VkCommandBuffer)> end_pass;
    /* Runs what has been recorded and waits for it, and for everything
       Flush handed over before; then what was waiting for that (AfterSubmit:
       freeing staging buffers, say) runs. */
    bool Submit(const char* why = "other");
    /* Hands what has been recorded to the GPU without waiting for it, so that
       the GPU works while the CPU goes on: the next recording goes into the
       next of kSlots command buffers (waiting only if that one is still
       running). What waited on the work handed over runs once it has run. */
    bool Flush();
    void AfterSubmit(std::function<void()> done) { after_submit_.push_back(std::move(done)); }
    bool recording() const { return open_; }
    /* PS2HOST_GPU_PROFILE: the GPU's time since the last mark (or the command
       buffer's start) counted as `kind` - a timestamp as the work before it
       ends. */
    void Mark(VkCommandBuffer c, int kind) {
        CountMark(kind);
        Stamp(c, kind);
    }
    /* PS2HOST_GPU_COUNT's "work by kind": each mark of a kind other than a draw counted, profiled or not (one load
       and store - the recording thread's alone; read elsewhere only for the counts' line). */
    static void CountMark(int kind) {
        if (kind == kProfDraw || kind < 0 || kind >= kProfKinds) return;
        g_mark_counts[kind].store(g_mark_counts[kind].load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    }
    void Stamp(VkCommandBuffer c, int kind) {
        if (!profile_ || marks_[current_].size() >= kMarks) return;
        vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profile_,
                            std::uint32_t(current_) * kMarks + std::uint32_t(marks_[current_].size()));
        marks_[current_].push_back(kind);
        tags_[current_].push_back(0);
    }
    /* A draw's mark with its tag. */
    void MarkDraw(VkCommandBuffer c, std::uint32_t tag) { MarkTagged(c, kProfDraw, tag); }
    /* Any kind's mark with a tag (draws, conversions: their maps in Retire). */
    void MarkTagged(VkCommandBuffer c, int kind, std::uint32_t tag) {
        CountMark(kind);
        if (!profile_ || marks_[current_].size() >= kMarks) return;
        Stamp(c, kind);
        tags_[current_].back() = tag;
    }
    /* Counts command buffers begun: what was set in one is not in the next. */
    std::uint64_t recording_id() const { return recordings_; }
    /* Record's calls so far: work outside the batches' draws (anything of it may write a target). */
    std::uint64_t records() const { return records_; }
    /* The recording the next recorded work goes into: the open one, or the one the next Record begins - for what
       is placed for it ahead (the GS renderer's CLUT ring, filled as primitives arrive): recording_id() is the
       next one's only once it has begun (agent L, 2026-11-22: what was placed before a frame's first recording
       began was counted for the recording before, and the new one's own entries wrote over it). */
    std::uint64_t filling_id() const { return open_ ? recordings_ : recordings_ + 1; }
    /* The command buffer slots made (kSlots) and used in turn (slots_: PS2HOST_GPU_SLOTS, 2 to kSlots, 5 by
       default - how many submissions may be in flight before Flush waits for the oldest: God of War II's lightning
       waits there ~26 % of its renderer thread while the GPU's stamped work fills about half of the frame, P1's
       samples 2026-12-10). 3 until 2026-12-11: P1's A/B in the fight (2 rounds, interleaved) 89.7/92.7 pictures a
       second at 3, 94.1/94.5 at 5, the worst windows +1 - submissions, not frames (the swapchain still paces those),
       and every slot's resources made anyway. */
    static constexpr int kSlots = 6;
    const int slots_ = [] {
        const char* e = std::getenv("PS2HOST_GPU_SLOTS");
        const int n = e ? std::atoi(e) : 5;
        return n < 2 ? 2 : n > kSlots ? kSlots : n;
    }();
    /* The command buffer recording goes into (or will). */
    int slot() const { return current_; }
    /* Records with `record`, submits, and waits for it to finish. */
    template <typename F>
    bool Run(F&& record, const char* why = "other") {
        Record(std::forward<F>(record));
        return Submit(why);
    }

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    std::uint32_t family = 0;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;           /* the current slot's */
    VkCommandBuffer cmds[kSlots] = {};
    VkFence fences[kSlots] = {};
    bool dual_source = false;       /* dualSrcBlend: the GS's blending */
    bool logic_op = false;          /* logicOp: FBMSK's partly masked channels */
    bool bc = false;                /* textureCompressionBC: texture packs' DDS uploaded as they are */
    bool fragment_stores = false;   /* fragmentStoresAndAtomics: ZOP PAIR's check (PointwiseDepth) */
    /* samplerAnisotropy and its limit: TEXTURE FILTERING FAST's anisotropic filter in the GPU's sampler */
    bool sampler_anisotropy = false;
    float max_anisotropy = 1.0f;
    bool owns_device = true;

private:
    std::string describe_;
    bool open_ = false;
    std::uint64_t recordings_ = 0;
    std::uint64_t records_ = 0;
    // Two timestamps a slot: as its command buffer starts and as it ends.
    VkQueryPool timestamps_ = VK_NULL_HANDLE;
    double timestamp_ns_ = 0;               // a tick, in nanoseconds
    bool stamped_[kSlots] = {};
    void MakeTimestamps();
    // (8,192 cut an explosion picture's profile short: one command buffer holds ~10,000 draws' marks)
    static constexpr std::uint32_t kMarks = 65536;
    VkQueryPool profile_ = VK_NULL_HANDLE;
    std::vector<int> marks_[kSlots];
    std::vector<std::uint32_t> tags_[kSlots];
    std::vector<std::function<void()>> after_submit_;
    int current_ = 0;
    bool in_flight_[kSlots] = {};
    std::vector<std::function<void()>> slot_done_[kSlots];
    /* Waits for a slot's work, if handed over, and runs what waited on it;
       the time it waited goes to `why`. */
    bool Retire(int slot, const char* why);
};

template <typename F>
void VulkanGpu::RecordInPass(F&& record) {
    if (!open_) {
        DriverSpan span("driver: reset + begin a command buffer");
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &begin);
        open_ = true;
        ++recordings_;
        if (timestamps_) {
            vkCmdResetQueryPool(cmd, timestamps_, 2 * std::uint32_t(current_), 2);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timestamps_, 2 * std::uint32_t(current_));
        }
        if (profile_) {
            vkCmdResetQueryPool(cmd, profile_, std::uint32_t(current_) * kMarks, kMarks);
            marks_[current_].clear();
            tags_[current_].clear();
            Mark(cmd, kProfOther);
        }
    }
    record(cmd);
}

// The source line of the Record call that last ended a render pass (counters: which work ends passes).
inline int g_record_line = 0;

template <typename F>
void VulkanGpu::Record(F&& record, int line) {
    g_record_line = line;
    ++records_;
    RecordInPass([&](VkCommandBuffer c) {
        if (end_pass) end_pass(c);
        record(c);
    });
}

inline bool VulkanGpu::Retire(int slot, const char* why) {
    if (!in_flight_[slot]) return true;
    const auto start = std::chrono::steady_clock::now();
    const auto fence_waiting = std::chrono::steady_clock::now();
    const bool ok = vkWaitForFences(device, 1, &fences[slot], VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    g_gpu_wait_ns.fetch_add(std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - fence_waiting).count()), std::memory_order_relaxed);
    const auto end = std::chrono::steady_clock::now();
    const double waited = std::chrono::duration<double>(end - start).count();
    g_wait_seconds += waited;
    if (g_wait_observer && waited > 0.0001)
        g_wait_observer(why, std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count()),
                        std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count()));
    CountWait(why, waited);
    in_flight_[slot] = false;
    if (stamped_[slot]) {
        std::uint64_t ticks[2] = {};
        if (vkGetQueryPoolResults(device, timestamps_, 2 * std::uint32_t(slot), 2, sizeof ticks, ticks,
                                  sizeof ticks[0], VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && ticks[1] > ticks[0])
            g_gpu_ns += std::uint64_t(double(ticks[1] - ticks[0]) * timestamp_ns_);
        stamped_[slot] = false;
    }
    if (profile_ && marks_[slot].size() > 1) {
        std::vector<std::uint64_t> ticks(marks_[slot].size());
        if (vkGetQueryPoolResults(device, profile_, std::uint32_t(slot) * kMarks, std::uint32_t(ticks.size()),
                                  ticks.size() * sizeof ticks[0], ticks.data(), sizeof ticks[0],
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
            for (std::size_t i = 1; i < ticks.size(); ++i)
                if (ticks[i] > ticks[i - 1]) {
                    const std::uint64_t ns = std::uint64_t(double(ticks[i] - ticks[i - 1]) * timestamp_ns_);
                    g_profile_ns[marks_[slot][i]] += ns;
                    if (marks_[slot][i] == kProfDraw) {
                        std::lock_guard<std::mutex> hold(g_draw_ns_lock);
                        g_draw_ns[tags_[slot][i]] += ns;
                    } else if (marks_[slot][i] == kProfConvert) {
                        std::lock_guard<std::mutex> hold(g_draw_ns_lock);
                        g_convert_ns[tags_[slot][i]] += ns;
                    } else if (marks_[slot][i] == kProfShuffle && tags_[slot][i]) {
                        std::lock_guard<std::mutex> hold(g_draw_ns_lock);
                        g_shuffle_ns[tags_[slot][i]] += ns;
                    }
                }
        marks_[slot].clear();
        tags_[slot].clear();
    }
    std::vector<std::function<void()>> done;
    done.swap(slot_done_[slot]);
    for (auto& f : done) f();
    return ok;
}

inline bool VulkanGpu::Flush() {
    if (!open_) return true;
    if (end_pass) end_pass(cmd);
    Mark(cmd, kProfOther);
    open_ = false;
    if (timestamps_) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestamps_, 2 * std::uint32_t(current_) + 1);
        stamped_[current_] = true;
    }
    {
        DriverSpan span("driver: vkEndCommandBuffer");
        vkEndCommandBuffer(cmd);
    }
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    vkResetFences(device, 1, &fences[current_]);
    bool ok;
    {
        const auto waiting = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> hold(g_queue_lock);
        g_queue_wait_ns.fetch_add(std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now() - waiting).count()), std::memory_order_relaxed);
        DriverSpan span("driver: vkQueueSubmit");
        ok = vkQueueSubmit(queue, 1, &submit, fences[current_]) == VK_SUCCESS;
        g_submit_ns.fetch_add(std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now() - span.from).count()), std::memory_order_relaxed);
    }
    g_flushes.fetch_add(1, std::memory_order_relaxed);
    ++g_submits;
    in_flight_[current_] = ok;
    slot_done_[current_].swap(after_submit_);
    if (!ok) {                                      // nothing will run: nothing to wait for
        for (auto& f : slot_done_[current_]) f();
        slot_done_[current_].clear();
    }
    current_ = (current_ + 1) % slots_;
    cmd = cmds[current_];
    return Retire(current_, "a full ring") && ok;
}

inline bool VulkanGpu::Submit(const char* why) {
    CountSync(why);
    bool ok = Flush();
    // Oldest first: current_ is free, the one after it was handed over first.
    for (int i = 1; i <= slots_; ++i) ok = Retire((current_ + i) % slots_, why) && ok;
    std::vector<std::function<void()>> done;        // waited on nothing recorded
    done.swap(after_submit_);
    for (auto& f : done) f();
    return ok;
}

/* The Vulkan floor (the maintainer 2026-12-13, as option-c's of 2026-12-03; L's map of what option-p takes from 1.3):
   a device on Vulkan 1.3 core, or on 1.1 / 1.2 with VK_KHR_dynamic_rendering (below 1.2 also what it builds on,
   VK_KHR_depth_stencil_resolve + VK_KHR_create_renderpass2) and VK_EXT_extended_dynamic_state (the depth and stencil
   test switches the renderer sets per draw), their features on. Older Android and Linux drivers have these without
   all of 1.3. On that path the shaders are the Vulkan 1.1 set (spirv_pair.cmake: a discard is OpKill, not 1.3's demote
   to a helper) and synchronization2 stays off (nothing uses it: the barriers are vkCmdPipelineBarrier's).
   RECOMP_VK_API=1.1 | 1.2 (tests, option-c's switch) caps the instance, so a 1.3 GPU runs the extension path. */
constexpr int kVk13 = 13;       // VkFloorPath: core 1.3
constexpr int kVk11 = 11;       // ...1.1 / 1.2 with the extensions
inline std::uint32_t VkMajorMinor(std::uint32_t v) {
    return VK_MAKE_API_VERSION(0, VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), 0);
}
/* The instance's version: 1.3, or the loader's if older, or RECOMP_VK_API's. */
inline std::uint32_t VkFloorInstanceApi() {
    std::uint32_t loader = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion) vkEnumerateInstanceVersion(&loader);
    std::uint32_t api = VkMajorMinor(loader) < VK_API_VERSION_1_3 ? VkMajorMinor(loader) : VK_API_VERSION_1_3;
    if (const char* cap = std::getenv("RECOMP_VK_API"); cap && *cap) {
        if (std::strcmp(cap, "1.1") == 0 && api > VK_API_VERSION_1_1) api = VK_API_VERSION_1_1;
        if (std::strcmp(cap, "1.2") == 0 && api > VK_API_VERSION_1_2) api = VK_API_VERSION_1_2;
    }
    return api;
}
inline bool VkHasDeviceExtension(VkPhysicalDevice gpu, const char* name) {
    std::uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> offered(count);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, offered.data());
    for (const auto& e : offered)
        if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}
/* The version a device works at under an instance of instance_api: the lower of the two. */
inline std::uint32_t VkFloorDeviceApi(VkPhysicalDevice gpu, std::uint32_t instance_api) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(gpu, &p);
    const std::uint32_t device_api = VkMajorMinor(p.apiVersion);
    return device_api < instance_api ? device_api : instance_api;
}
/* The path a device can draw on under an instance of instance_api: kVk13, kVk11, or 0 (*missing then names what it
   lacks, for the log and the apology). */
inline int VkFloorPath(VkPhysicalDevice gpu, std::uint32_t instance_api, std::string* missing) {
    // The rule is ps2gpu/vk_floor_rule.h's (shared with the release launcher's check): the device's offer read here.
    const std::uint32_t api = VkFloorDeviceApi(gpu, instance_api);
    Ps2gpuVkOffer offer{};
    offer.api_major = VK_API_VERSION_MAJOR(api);
    offer.api_minor = VK_API_VERSION_MINOR(api);
    if (api >= VK_API_VERSION_1_1 && api < VK_API_VERSION_1_3) {
        offer.dynamic_rendering_ext = VkHasDeviceExtension(gpu, VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
        offer.extended_dynamic_state_ext = VkHasDeviceExtension(gpu, VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME);
        offer.depth_stencil_resolve_ext = VkHasDeviceExtension(gpu, VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME);
        offer.create_renderpass2_ext = VkHasDeviceExtension(gpu, VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME);
        const bool below_12 = api < VK_API_VERSION_1_2;
        if (offer.dynamic_rendering_ext && offer.extended_dynamic_state_ext &&
            (!below_12 || (offer.depth_stencil_resolve_ext && offer.create_renderpass2_ext))) {
            VkPhysicalDeviceDynamicRenderingFeaturesKHR dr{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR};
            VkPhysicalDeviceExtendedDynamicStateFeaturesEXT eds{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT};
            dr.pNext = &eds;
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &dr;
            vkGetPhysicalDeviceFeatures2(gpu, &f2);
            offer.dynamic_rendering_feature = dr.dynamicRendering == VK_TRUE;
            offer.extended_dynamic_state_feature = eds.extendedDynamicState == VK_TRUE;
        }
    }
    char lack[320];
    const int path = ps2gpu_vk_floor(&offer, lack, sizeof lack);
    if (!path && missing) *missing = lack;
    return path == PS2GPU_VK_FLOOR_13 ? kVk13 : path == PS2GPU_VK_FLOOR_11 ? kVk11 : 0;
}
/* The features a path turns on, chained for vkCreateDevice (features.pNext = head; Add hangs more structs on), and
   the extensions it enables. Kept where it is made: the chain points into itself. */
struct VkFloorChain {
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceDynamicRenderingFeaturesKHR dr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR};
    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT eds{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT};
    void* head = nullptr;
    void** tail = nullptr;
    VkFloorChain(int path, std::uint32_t api, std::vector<const char*>* extensions) {
        if (path == kVk13) {
            v13.dynamicRendering = VK_TRUE;
            v13.synchronization2 = VK_TRUE;
            // The shaders' discard (gs.frag's alpha test, SPIR-V 1.6) is a demote to a helper invocation: Vulkan 1.3
            // has it, but only enabled is it defined (the validation layer: VUID-VkShaderModuleCreateInfo-pCode-08740).
            // Suspected for 2026-11-20 issue 14 (subtitle glyphs wrong on RADV only) - to be confirmed on RADV.
            v13.shaderDemoteToHelperInvocation = VK_TRUE;
            head = &v13;
            tail = &v13.pNext;
            return;
        }
        dr.dynamicRendering = VK_TRUE;
        eds.extendedDynamicState = VK_TRUE;
        dr.pNext = &eds;
        head = &dr;
        tail = &eds.pNext;
        extensions->push_back(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
        extensions->push_back(VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME);
        if (api < VK_API_VERSION_1_2) {
            extensions->push_back(VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME);
            extensions->push_back(VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME);
        }
    }
    VkFloorChain(const VkFloorChain&) = delete;
    VkFloorChain& operator=(const VkFloorChain&) = delete;
    void Add(void* s, void** s_next) {
        *tail = s;
        tail = s_next;
    }
};
/* After the device is made: which shader set (spirv_<name>), and on the extension path the renderer's 1.3 calls
   through their extension names (the same functions; volk's table is shared by the window's device and ours). */
inline void VkFloorUse(int path, std::uint32_t api) {
    ::ps2gpu_vk11 = path == kVk11;
    if (path != kVk11) return;
    vkCmdBeginRendering = vkCmdBeginRenderingKHR;
    vkCmdEndRendering = vkCmdEndRenderingKHR;
    vkCmdSetDepthTestEnable = vkCmdSetDepthTestEnableEXT;
    vkCmdSetDepthWriteEnable = vkCmdSetDepthWriteEnableEXT;
    vkCmdSetStencilTestEnable = vkCmdSetStencilTestEnableEXT;
    vkCmdSetDepthCompareOp = vkCmdSetDepthCompareOpEXT;
    std::fprintf(stderr, "[gpu] Vulkan %u.%u path: dynamic rendering + extended dynamic state as extensions, the "
                 "Vulkan 1.1 shaders\n", VK_API_VERSION_MAJOR(api), VK_API_VERSION_MINOR(api));
}

}  // namespace ps2gpu

#endif  /* PS2GPU_GPU_INTERNAL_H */
