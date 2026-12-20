/*
 * VulkanGpu: an instance and a device with one graphics queue, no window.
 * Vulkan 1.3 for dynamic rendering (drawing without render pass objects) - or 1.1 / 1.2 with it and extended dynamic
 * state as extensions (the Vulkan floor, gpu_internal.h).
 */

#include "gpu_internal.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <cstring>
#include <vector>

bool ps2gpu_vk11 = false;      // gpu_internal.h: the Vulkan 1.1 / 1.2 + extensions path

namespace ps2gpu {

void SetGpuWaitObserver(GpuWaitObserver observer) { g_wait_observer = observer; }
void GpuChunkCounters(std::uint64_t* fence_ns, std::uint64_t* submit_ns, std::uint64_t* flushes,
                      std::uint64_t syncs[16]) {
    *fence_ns = g_gpu_wait_ns.load(std::memory_order_relaxed);
    *submit_ns = g_submit_ns.load(std::memory_order_relaxed);
    *flushes = g_flushes.load(std::memory_order_relaxed);
    for (int i = 0; i < kSyncWhys; ++i) syncs[i] = g_sync_count[i].load(std::memory_order_relaxed);
}
const char* GpuSyncWhy(int i) { return i >= 0 && i < kSyncWhys && g_sync_why[i] ? g_sync_why[i] : nullptr; }
void NoteGpuWait(const char* why, std::uint64_t from_ns, std::uint64_t to_ns) {
    if (g_wait_observer) g_wait_observer(why, from_ns, to_ns);
}
void SetGpuBlending(GpuBlending mode) { g_gpu_blending.store(int(mode)); }

namespace {
/* A GPU's preference: PS2HOST_GPU=<part of its name> (any case: "intel",
   "4070") first - a laptop's integrated GPU measured beside its discrete
   one - then a discrete GPU. */
int DeviceScore(const VkPhysicalDeviceProperties& p) {
    int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 : 1;
    if (const char* want = std::getenv("PS2HOST_GPU")) {
        std::string name = p.deviceName, part = want;
        for (char& ch : name) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        for (char& ch : part) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        if (!part.empty() && name.find(part) != std::string::npos) score += 10;
    }
    return score;
}
}  // namespace

namespace {
void LogDynamicState3(VkPhysicalDevice gpu, std::uint32_t family) {
    // What the driver offers of VK_EXT_extended_dynamic_state3's colour blending (blending as dynamic state, not a
    // pipeline each - a candidate for fewer pipeline binds, dear on Turnip), and the queue family's queues: logged.
    std::uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> exts(count);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, exts.data());
    bool eds3 = false;
    for (const auto& e : exts) eds3 = eds3 || std::strcmp(e.extensionName, VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME) == 0;
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT f3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    if (eds3) f2.pNext = &f3;
    vkGetPhysicalDeviceFeatures2(gpu, &f2);
    std::uint32_t families = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &families, nullptr);
    std::vector<VkQueueFamilyProperties> fp(families);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &families, fp.data());
    std::fprintf(stderr, "[ps2gpu] extended dynamic state 3: %s (blend enable %d, blend equation %d, write mask %d, "
                 "logic op enable %d); the graphics family's queues: %u\n", eds3 ? "yes" : "no",
                 int(f3.extendedDynamicState3ColorBlendEnable), int(f3.extendedDynamicState3ColorBlendEquation),
                 int(f3.extendedDynamicState3ColorWriteMask), int(f3.extendedDynamicState3LogicOpEnable),
                 family < families ? fp[family].queueCount : 0u);
}
}  // namespace

bool VulkanGpu::Init(std::string* error) {
    auto fail = [&](const char* what, VkResult r) {
        char text[160];
        std::snprintf(text, sizeof text, "%s failed (VkResult %d)", what, int(r));
        if (error) *error = text;
        return false;
    };
    VkResult r = LoadVulkan();
    if (r != VK_SUCCESS) return fail("volkInitialize (is there a Vulkan driver?)", r);
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "ps2gpu";
    const std::uint32_t instance_api = VkFloorInstanceApi();      // the Vulkan floor (gpu_internal.h)
    app.apiVersion = instance_api;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    if ((r = vkCreateInstance(&ici, nullptr, &instance)) != VK_SUCCESS) return fail("vkCreateInstance", r);
    volkLoadInstance(instance);

    std::uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    std::vector<VkPhysicalDevice> list(n);
    vkEnumeratePhysicalDevices(instance, &n, list.data());
    int best = -1;
    int path = 0;
    std::string lacks;
    for (VkPhysicalDevice candidate : list) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(candidate, &p);
        std::string missing;
        const int candidate_path = VkFloorPath(candidate, instance_api, &missing);
        if (!candidate_path) {
            if (lacks.empty()) lacks = std::string(p.deviceName) + ": no " + missing;
            continue;
        }
        std::uint32_t families = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, nullptr);
        std::vector<VkQueueFamilyProperties> props(families);
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, props.data());
        for (std::uint32_t f = 0; f < families; ++f) {
            if (!(props[f].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
            const int score = DeviceScore(p);
            if (score > best) {
                best = score;
                gpu = candidate;
                family = f;
                path = candidate_path;
            }
            break;
        }
    }
    if (!gpu) {
        if (error) *error = lacks.empty() ? "no Vulkan device with a graphics queue"
                                          : "no Vulkan 1.3 (or 1.1 + extensions) device - " + lacks;
        return false;
    }
    const std::uint32_t device_api = VkFloorDeviceApi(gpu, instance_api);
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(gpu, &p);
    describe_ = p.deviceName;
    LogDynamicState3(gpu, family);

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    std::vector<const char*> extensions;
    VkFloorChain chain(path, device_api, &extensions);      // 1.3's features, or the extensions' (gpu_internal.h)
    // Dual-source blending: the GS's blend factor (source alpha or FIX, where
    // 0x80 is 1.0) is a second fragment output, not the alpha written.
    VkPhysicalDeviceFeatures supported;
    vkGetPhysicalDeviceFeatures(gpu, &supported);
    dual_source = supported.dualSrcBlend == VK_TRUE;
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features.features.dualSrcBlend = supported.dualSrcBlend;
    features.features.logicOp = supported.logicOp;      // FBMSK's partly masked channels
    logic_op = supported.logicOp == VK_TRUE;
    features.features.textureCompressionBC = supported.textureCompressionBC;     // texture packs' DDS
    bc = supported.textureCompressionBC == VK_TRUE;
    // A fragment shader's store into a buffer: ZOP PAIR's check (gs_renderer.cpp PointwiseDepth), where offered.
    features.features.fragmentStoresAndAtomics = supported.fragmentStoresAndAtomics;
    fragment_stores = supported.fragmentStoresAndAtomics == VK_TRUE;
    // The sampler's own anisotropic filter (TEXTURE FILTERING FAST): where the device has it.
    features.features.samplerAnisotropy = supported.samplerAnisotropy;
    NoteAnisotropy(gpu, supported);
    features.pNext = chain.head;
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT f3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
    const bool dynamic_blend = OfferDynamicBlend(gpu, &f3, &extensions);
    if (dynamic_blend) chain.Add(&f3, &f3.pNext);
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR stats{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    const bool pipeline_stats = OfferPipelineStats(gpu, &stats, &extensions);
    if (pipeline_stats) chain.Add(&stats, &stats.pNext);
    // The shuffle draws reading their own target (PS2HOST_GPU_SHUFFLE_DRAWS): a feedback-loop layout, where offered.
    VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT loop{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT};
    const bool feedback_loop = OfferFeedbackLoop(gpu, &loop, &extensions);
    if (feedback_loop) chain.Add(&loop, &loop.pNext);
    // ...or an input attachment's read of their own pixel (PS2HOST_GPU_TARGET_USAGE=input), where offered.
    VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR local_read_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR};
    const bool local_read = OfferLocalRead(gpu, &local_read_features, &extensions);
    if (local_read) chain.Add(&local_read_features, &local_read_features.pNext);
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &features;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = std::uint32_t(extensions.size());
    dci.ppEnabledExtensionNames = extensions.data();
    if ((r = vkCreateDevice(gpu, &dci, nullptr, &device)) != VK_SUCCESS) return fail("vkCreateDevice", r);
    VkFloorUse(path, device_api);
    g_dynamic_blend = dynamic_blend;
    g_pipeline_stats = pipeline_stats;
    g_feedback_loop = feedback_loop;
    g_local_read = local_read;
    // Device functions stay the loader's (volkLoadInstance): they dispatch by
    // handle, so the window's device and this one can live side by side. volk
    // keeps one global table; loading a device into it would point the other
    // device's calls at this one's driver entries (--window with --gpu-shadow
    // crashed so).
    vkGetDeviceQueue(device, family, 0, &queue);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family;
    if ((r = vkCreateCommandPool(device, &pci, nullptr, &pool)) != VK_SUCCESS)
        return fail("vkCreateCommandPool", r);
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = kSlots;
    if ((r = vkAllocateCommandBuffers(device, &cai, cmds)) != VK_SUCCESS)
        return fail("vkAllocateCommandBuffers", r);
    cmd = cmds[0];
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    for (VkFence& f : fences)
        if ((r = vkCreateFence(device, &fci, nullptr, &f)) != VK_SUCCESS) return fail("vkCreateFence", r);
    MakeTimestamps();
    return true;
}

void VulkanGpu::NoteAnisotropy(VkPhysicalDevice physical, const VkPhysicalDeviceFeatures& supported) {
    sampler_anisotropy = supported.samplerAnisotropy == VK_TRUE;
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(physical, &properties);
    max_anisotropy = sampler_anisotropy ? std::max(1.0f, properties.limits.maxSamplerAnisotropy) : 1.0f;
}

void VulkanGpu::MakeTimestamps() {
    // Only where the queue keeps time (timestampValidBits) and says how fast.
    std::uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, families.data());
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(gpu, &properties);
    if (family >= count || families[family].timestampValidBits == 0 || properties.limits.timestampPeriod <= 0)
        return;
    VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = 2 * kSlots;
    if (vkCreateQueryPool(device, &qci, nullptr, &timestamps_) != VK_SUCCESS) {
        timestamps_ = VK_NULL_HANDLE;
        return;
    }
    timestamp_ns_ = properties.limits.timestampPeriod;
    if (std::getenv("PS2HOST_GPU_PROFILE")) {
        qci.queryCount = kMarks * kSlots;
        if (vkCreateQueryPool(device, &qci, nullptr, &profile_) != VK_SUCCESS) profile_ = VK_NULL_HANDLE;
    }
}

bool VulkanGpu::InitShared(VkInstance shared_instance, VkPhysicalDevice shared_gpu, VkDevice shared_device,
                           std::uint32_t shared_family, VkQueue shared_queue, bool shared_dual_source,
                           const std::string& describe, std::string* error) {
    owns_device = false;
    instance = shared_instance;
    gpu = shared_gpu;
    device = shared_device;
    family = shared_family;
    queue = shared_queue;
    dual_source = shared_dual_source;
    VkPhysicalDeviceFeatures supported;                 // the Display enables logicOp where there is one
    vkGetPhysicalDeviceFeatures(shared_gpu, &supported);
    logic_op = supported.logicOp == VK_TRUE;
    bc = supported.textureCompressionBC == VK_TRUE;     // (the Display enables it too)
    NoteAnisotropy(shared_gpu, supported);              // (and samplerAnisotropy)
    describe_ = describe;
    LogDynamicState3(shared_gpu, shared_family);
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family;
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateCommandPool(device, &pci, nullptr, &pool) != VK_SUCCESS) {
        if (error) *error = "vkCreateCommandPool failed";
        return false;
    }
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = kSlots;
    bool made = vkAllocateCommandBuffers(device, &cai, cmds) == VK_SUCCESS;
    for (VkFence& f : fences) made = made && vkCreateFence(device, &fci, nullptr, &f) == VK_SUCCESS;
    if (!made) {
        if (error) *error = "no command buffer or fence";
        return false;
    }
    cmd = cmds[0];
    MakeTimestamps();
    return true;
}

std::uint32_t VulkanGpu::FindMemory(std::uint32_t bits, VkMemoryPropertyFlags wanted) const {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
    for (std::uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & wanted) == wanted) return i;
    return ~0u;
}

VulkanGpu::~VulkanGpu() {
    if (device) {
        {
            std::lock_guard<std::mutex> hold(g_queue_lock);
            vkDeviceWaitIdle(device);
        }
        for (VkFence f : fences)
            if (f) vkDestroyFence(device, f, nullptr);
        if (timestamps_) vkDestroyQueryPool(device, timestamps_, nullptr);
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (owns_device) vkDestroyDevice(device, nullptr);
    }
    if (instance && owns_device) vkDestroyInstance(instance, nullptr);
}

std::unique_ptr<Gpu> CreateGpu(std::string* error) {
    auto gpu = std::make_unique<VulkanGpu>();
    if (!gpu->Init(error)) return nullptr;
    return gpu;
}

}  // namespace ps2gpu
