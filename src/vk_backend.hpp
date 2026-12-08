#pragma once

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "common.hpp"

namespace rforge {

#define VK_CHECK(call) do { \
    VkResult _res = (call); \
    if (_res != VK_SUCCESS) { \
        throw std::runtime_error(std::string("Vulkan error ") + std::to_string(int(_res)) + " at " #call); \
    } \
} while (0)

struct VkBuf {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

struct VkPipe {
    VkShaderModule module = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t num_bindings = 0;
    uint32_t push_size = 0;
};

class VulkanBackend {
public:
    HMODULE dll = nullptr;
    PFN_vkGetInstanceProcAddr pfnGetInstanceProcAddr = nullptr;
    PFN_vkCreateInstance pfnCreateInstance = nullptr;
    PFN_vkDestroyInstance pfnDestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices pfnEnumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceProperties pfnGetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 pfnGetPhysicalDeviceProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties pfnGetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties pfnGetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties pfnEnumerateDeviceExtensionProperties = nullptr;
    PFN_vkCreateDevice pfnCreateDevice = nullptr;
    PFN_vkGetDeviceProcAddr pfnGetDeviceProcAddr = nullptr;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR pfnGetCoopMatrixProps = nullptr;

    // Device functions
    PFN_vkDestroyDevice pfnDestroyDevice = nullptr;
    PFN_vkGetDeviceQueue pfnGetDeviceQueue = nullptr;
    PFN_vkCreateCommandPool pfnCreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool pfnDestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers pfnAllocateCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer pfnBeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer pfnEndCommandBuffer = nullptr;
    PFN_vkResetCommandBuffer pfnResetCommandBuffer = nullptr;
    PFN_vkQueueSubmit pfnQueueSubmit = nullptr;
    PFN_vkQueueWaitIdle pfnQueueWaitIdle = nullptr;
    PFN_vkCreateFence pfnCreateFence = nullptr;
    PFN_vkDestroyFence pfnDestroyFence = nullptr;
    PFN_vkWaitForFences pfnWaitForFences = nullptr;
    PFN_vkResetFences pfnResetFences = nullptr;
    PFN_vkCreateBuffer pfnCreateBuffer = nullptr;
    PFN_vkDestroyBuffer pfnDestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements pfnGetBufferMemoryRequirements = nullptr;
    PFN_vkAllocateMemory pfnAllocateMemory = nullptr;
    PFN_vkFreeMemory pfnFreeMemory = nullptr;
    PFN_vkBindBufferMemory pfnBindBufferMemory = nullptr;
    PFN_vkMapMemory pfnMapMemory = nullptr;
    PFN_vkUnmapMemory pfnUnmapMemory = nullptr;
    PFN_vkCreateShaderModule pfnCreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule pfnDestroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout pfnCreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout pfnDestroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout pfnCreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout pfnDestroyPipelineLayout = nullptr;
    PFN_vkCreateComputePipelines pfnCreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline pfnDestroyPipeline = nullptr;
    PFN_vkCreateDescriptorPool pfnCreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool pfnDestroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets pfnAllocateDescriptorSets = nullptr;
    PFN_vkResetDescriptorPool pfnResetDescriptorPool = nullptr;
    PFN_vkUpdateDescriptorSets pfnUpdateDescriptorSets = nullptr;
    PFN_vkCmdBindPipeline pfnCmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets pfnCmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants pfnCmdPushConstants = nullptr;
    PFN_vkCmdDispatch pfnCmdDispatch = nullptr;
    PFN_vkCmdPipelineBarrier pfnCmdPipelineBarrier = nullptr;
    PFN_vkCmdCopyBuffer pfnCmdCopyBuffer = nullptr;
    PFN_vkCmdFillBuffer pfnCmdFillBuffer = nullptr;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkPhysicalDeviceProperties dev_props{};

    std::string device_name;
    bool has_coop_matrix = false;
    bool has_bf16 = false;
    bool has_fp8 = false;
    std::vector<VkCooperativeMatrixPropertiesKHR> coop_props;

    VulkanBackend() { init(); }
    ~VulkanBackend() { shutdown(); }
    VulkanBackend(const VulkanBackend&) = delete;
    VulkanBackend& operator=(const VulkanBackend&) = delete;

    template <typename T>
    T load_inst(const char* name) {
        auto fn = reinterpret_cast<T>(pfnGetInstanceProcAddr(instance, name));
        if (!fn) throw std::runtime_error(std::string("Missing Vulkan instance fn: ") + name);
        return fn;
    }

    template <typename T>
    T load_dev(const char* name) {
        auto fn = reinterpret_cast<T>(pfnGetDeviceProcAddr(device, name));
        if (!fn) throw std::runtime_error(std::string("Missing Vulkan device fn: ") + name);
        return fn;
    }

    void init() {
        dll = LoadLibraryA("vulkan-1.dll");
        if (!dll) throw std::runtime_error("Failed to load vulkan-1.dll");
        pfnGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(dll, "vkGetInstanceProcAddr"));
        if (!pfnGetInstanceProcAddr) throw std::runtime_error("Missing vkGetInstanceProcAddr");
        pfnCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(pfnGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));

        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "radeon-forge";
        app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        app.apiVersion = VK_API_VERSION_1_4;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(pfnCreateInstance(&ici, nullptr, &instance));

        pfnDestroyInstance = load_inst<PFN_vkDestroyInstance>("vkDestroyInstance");
        pfnEnumeratePhysicalDevices = load_inst<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices");
        pfnGetPhysicalDeviceProperties = load_inst<PFN_vkGetPhysicalDeviceProperties>("vkGetPhysicalDeviceProperties");
        pfnGetPhysicalDeviceProperties2 = load_inst<PFN_vkGetPhysicalDeviceProperties2>("vkGetPhysicalDeviceProperties2");
        pfnGetPhysicalDeviceMemoryProperties = load_inst<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
        pfnGetPhysicalDeviceQueueFamilyProperties = load_inst<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
        pfnEnumerateDeviceExtensionProperties = load_inst<PFN_vkEnumerateDeviceExtensionProperties>("vkEnumerateDeviceExtensionProperties");
        pfnCreateDevice = load_inst<PFN_vkCreateDevice>("vkCreateDevice");
        pfnGetDeviceProcAddr = load_inst<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
        pfnGetCoopMatrixProps = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            pfnGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));

        uint32_t dev_count = 0;
        VK_CHECK(pfnEnumeratePhysicalDevices(instance, &dev_count, nullptr));
        if (dev_count == 0) throw std::runtime_error("No Vulkan GPUs found");
        std::vector<VkPhysicalDevice> devs(dev_count);
        VK_CHECK(pfnEnumeratePhysicalDevices(instance, &dev_count, devs.data()));

        // Prefer discrete AMD GPU (RX 9070 XT)
        for (auto d : devs) {
            VkPhysicalDeviceProperties p{};
            pfnGetPhysicalDeviceProperties(d, &p);
            if (p.vendorID == 0x1002 && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                phys = d;
                dev_props = p;
                break;
            }
        }
        if (phys == VK_NULL_HANDLE) {
            phys = devs[0];
            pfnGetPhysicalDeviceProperties(phys, &dev_props);
        }
        device_name = dev_props.deviceName;
        pfnGetPhysicalDeviceMemoryProperties(phys, &mem_props);

        // Find compute queue family (prefer dedicated compute or graphics+compute)
        uint32_t qf_count = 0;
        pfnGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        pfnGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
        bool found_q = false;
        for (uint32_t i = 0; i < qf_count; ++i) {
            if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT)) {
                queue_family = i;
                found_q = true;
                if (!(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) break; // dedicated async compute!
            }
        }
        if (!found_q) throw std::runtime_error("No compute queue family");

        // Enumerate extensions
        uint32_t ext_count = 0;
        VK_CHECK(pfnEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, nullptr));
        std::vector<VkExtensionProperties> exts(ext_count);
        VK_CHECK(pfnEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, exts.data()));
        auto has_ext = [&](const char* name) {
            for (const auto& e : exts) if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        };

        std::vector<const char*> enabled_exts;
        has_coop_matrix = has_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        has_bf16 = has_ext("VK_KHR_shader_bfloat16");
        has_fp8 = has_ext("VK_EXT_shader_float8");
        if (has_coop_matrix) enabled_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        if (has_bf16) enabled_exts.push_back("VK_KHR_shader_bfloat16");

        if (has_coop_matrix && pfnGetCoopMatrixProps) {
            uint32_t cm_count = 0;
            pfnGetCoopMatrixProps(phys, &cm_count, nullptr);
            coop_props.resize(cm_count);
            for (auto& cp : coop_props) cp.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            pfnGetCoopMatrixProps(phys, &cm_count, coop_props.data());
        }

        // Feature chain for Vulkan 1.4 + FP16 + Native BF16 + 16-bit storage + Memory Model + Cooperative Matrix
        VkPhysicalDeviceShaderBfloat16FeaturesKHR bf16_feat{};
        bf16_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;
        bf16_feat.shaderBFloat16Type = VK_TRUE;
        bf16_feat.shaderBFloat16CooperativeMatrix = VK_TRUE;

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat{};
        coop_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        coop_feat.cooperativeMatrix = has_coop_matrix ? VK_TRUE : VK_FALSE;
        coop_feat.pNext = has_bf16 ? &bf16_feat : nullptr;

        VkPhysicalDeviceVulkan12Features v12{};
        v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        v12.shaderFloat16 = VK_TRUE;
        v12.shaderInt8 = VK_TRUE;
        v12.storageBuffer8BitAccess = VK_TRUE;
        v12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
        v12.vulkanMemoryModel = VK_TRUE;
        v12.vulkanMemoryModelDeviceScope = VK_TRUE;
        v12.bufferDeviceAddress = VK_TRUE;
        v12.pNext = has_coop_matrix ? &coop_feat : nullptr;

        VkPhysicalDeviceVulkan11Features v11{};
        v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        v11.storageBuffer16BitAccess = VK_TRUE;
        v11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
        v11.pNext = &v12;

        VkPhysicalDeviceVulkan13Features v13{};
        v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        v13.subgroupSizeControl = VK_TRUE;
        v13.computeFullSubgroups = VK_TRUE;
        v13.pNext = &v11;

        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.features.shaderInt16 = VK_TRUE;
        f2.features.shaderInt64 = VK_TRUE;
        f2.pNext = &v13;

        float q_prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &q_prio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &f2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = uint32_t(enabled_exts.size());
        dci.ppEnabledExtensionNames = enabled_exts.data();
        VK_CHECK(pfnCreateDevice(phys, &dci, nullptr, &device));

        pfnDestroyDevice = load_dev<PFN_vkDestroyDevice>("vkDestroyDevice");
        pfnGetDeviceQueue = load_dev<PFN_vkGetDeviceQueue>("vkGetDeviceQueue");
        pfnCreateCommandPool = load_dev<PFN_vkCreateCommandPool>("vkCreateCommandPool");
        pfnDestroyCommandPool = load_dev<PFN_vkDestroyCommandPool>("vkDestroyCommandPool");
        pfnAllocateCommandBuffers = load_dev<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers");
        pfnBeginCommandBuffer = load_dev<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer");
        pfnEndCommandBuffer = load_dev<PFN_vkEndCommandBuffer>("vkEndCommandBuffer");
        pfnResetCommandBuffer = load_dev<PFN_vkResetCommandBuffer>("vkResetCommandBuffer");
        pfnQueueSubmit = load_dev<PFN_vkQueueSubmit>("vkQueueSubmit");
        pfnQueueWaitIdle = load_dev<PFN_vkQueueWaitIdle>("vkQueueWaitIdle");
        pfnCreateFence = load_dev<PFN_vkCreateFence>("vkCreateFence");
        pfnDestroyFence = load_dev<PFN_vkDestroyFence>("vkDestroyFence");
        pfnWaitForFences = load_dev<PFN_vkWaitForFences>("vkWaitForFences");
        pfnResetFences = load_dev<PFN_vkResetFences>("vkResetFences");
        pfnCreateBuffer = load_dev<PFN_vkCreateBuffer>("vkCreateBuffer");
        pfnDestroyBuffer = load_dev<PFN_vkDestroyBuffer>("vkDestroyBuffer");
        pfnGetBufferMemoryRequirements = load_dev<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements");
        pfnAllocateMemory = load_dev<PFN_vkAllocateMemory>("vkAllocateMemory");
        pfnFreeMemory = load_dev<PFN_vkFreeMemory>("vkFreeMemory");
        pfnBindBufferMemory = load_dev<PFN_vkBindBufferMemory>("vkBindBufferMemory");
        pfnMapMemory = load_dev<PFN_vkMapMemory>("vkMapMemory");
        pfnUnmapMemory = load_dev<PFN_vkUnmapMemory>("vkUnmapMemory");
        pfnCreateShaderModule = load_dev<PFN_vkCreateShaderModule>("vkCreateShaderModule");
        pfnDestroyShaderModule = load_dev<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
        pfnCreateDescriptorSetLayout = load_dev<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout");
        pfnDestroyDescriptorSetLayout = load_dev<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout");
        pfnCreatePipelineLayout = load_dev<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout");
        pfnDestroyPipelineLayout = load_dev<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout");
        pfnCreateComputePipelines = load_dev<PFN_vkCreateComputePipelines>("vkCreateComputePipelines");
        pfnDestroyPipeline = load_dev<PFN_vkDestroyPipeline>("vkDestroyPipeline");
        pfnCreateDescriptorPool = load_dev<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool");
        pfnDestroyDescriptorPool = load_dev<PFN_vkDestroyDescriptorPool>("vkDestroyDescriptorPool");
        pfnAllocateDescriptorSets = load_dev<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets");
        pfnResetDescriptorPool = load_dev<PFN_vkResetDescriptorPool>("vkResetDescriptorPool");
        pfnUpdateDescriptorSets = load_dev<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets");
        pfnCmdBindPipeline = load_dev<PFN_vkCmdBindPipeline>("vkCmdBindPipeline");
        pfnCmdBindDescriptorSets = load_dev<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets");
        pfnCmdPushConstants = load_dev<PFN_vkCmdPushConstants>("vkCmdPushConstants");
        pfnCmdDispatch = load_dev<PFN_vkCmdDispatch>("vkCmdDispatch");
        pfnCmdPipelineBarrier = load_dev<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier");
        pfnCmdCopyBuffer = load_dev<PFN_vkCmdCopyBuffer>("vkCmdCopyBuffer");
        pfnCmdFillBuffer = load_dev<PFN_vkCmdFillBuffer>("vkCmdFillBuffer");

        pfnGetDeviceQueue(device, queue_family, 0, &queue);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family;
        VK_CHECK(pfnCreateCommandPool(device, &cpci, nullptr, &cmd_pool));

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VK_CHECK(pfnAllocateCommandBuffers(device, &cbai, &cmd));

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VK_CHECK(pfnCreateFence(device, &fci, nullptr, &fence));

        VkDescriptorPoolSize dps{};
        dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        dps.descriptorCount = 65536;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 16384;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        VK_CHECK(pfnCreateDescriptorPool(device, &dpci, nullptr, &desc_pool));
    }

    void shutdown() {
        if (device) {
            pfnQueueWaitIdle(queue);
            if (desc_pool) pfnDestroyDescriptorPool(device, desc_pool, nullptr);
            if (fence) pfnDestroyFence(device, fence, nullptr);
            if (cmd_pool) pfnDestroyCommandPool(device, cmd_pool, nullptr);
            pfnDestroyDevice(device, nullptr);
            device = VK_NULL_HANDLE;
        }
        if (instance) {
            pfnDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
        }
        if (dll) { FreeLibrary(dll); dll = nullptr; }
    }

    uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags props) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & props) == props) {
                return i;
            }
        }
        throw std::runtime_error("No matching Vulkan memory type found");
    }

    VkBuf create_buffer(VkDeviceSize size, bool host_visible = false) {
        if (size == 0) size = 16;
        VkBuf b{};
        b.size = size;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(pfnCreateBuffer(device, &bci, nullptr, &b.buffer));

        VkMemoryRequirements req{};
        pfnGetBufferMemoryRequirements(device, b.buffer, &req);

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        VkMemoryPropertyFlags flags = host_visible
            ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        mai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, flags);
        VK_CHECK(pfnAllocateMemory(device, &mai, nullptr, &b.memory));
        VK_CHECK(pfnBindBufferMemory(device, b.buffer, b.memory, 0));
        if (host_visible) {
            VK_CHECK(pfnMapMemory(device, b.memory, 0, size, 0, &b.mapped));
        }
        return b;
    }

    void destroy_buffer(VkBuf& b) {
        if (b.mapped) { pfnUnmapMemory(device, b.memory); b.mapped = nullptr; }
        if (b.buffer) { pfnDestroyBuffer(device, b.buffer, nullptr); b.buffer = VK_NULL_HANDLE; }
        if (b.memory) { pfnFreeMemory(device, b.memory, nullptr); b.memory = VK_NULL_HANDLE; }
        b.size = 0;
    }

    void upload(const VkBuf& dst, const void* src_data, VkDeviceSize bytes, VkDeviceSize dst_offset = 0) {
        if (bytes == 0) return;
        if (dst.mapped) {
            std::memcpy(static_cast<uint8_t*>(dst.mapped) + dst_offset, src_data, bytes);
            return;
        }
        // Chunked staging upload (up to 64 MiB per chunk)
        const VkDeviceSize chunk = std::min<VkDeviceSize>(bytes, 64ull * 1024 * 1024);
        VkBuf stg = create_buffer(chunk, true);
        VkDeviceSize off = 0;
        while (off < bytes) {
            VkDeviceSize cur = std::min(chunk, bytes - off);
            std::memcpy(stg.mapped, static_cast<const uint8_t*>(src_data) + off, cur);
            begin_cmd();
            VkBufferCopy copy{0, dst_offset + off, cur};
            pfnCmdCopyBuffer(cmd, stg.buffer, dst.buffer, 1, &copy);
            submit_and_wait();
            off += cur;
        }
        destroy_buffer(stg);
    }

    void download(const VkBuf& src, void* dst_data, VkDeviceSize bytes, VkDeviceSize src_offset = 0) {
        if (bytes == 0) return;
        if (src.mapped) {
            std::memcpy(dst_data, static_cast<const uint8_t*>(src.mapped) + src_offset, bytes);
            return;
        }
        const VkDeviceSize chunk = std::min<VkDeviceSize>(bytes, 64ull * 1024 * 1024);
        VkBuf stg = create_buffer(chunk, true);
        VkDeviceSize off = 0;
        while (off < bytes) {
            VkDeviceSize cur = std::min(chunk, bytes - off);
            begin_cmd();
            VkBufferCopy copy{src_offset + off, 0, cur};
            pfnCmdCopyBuffer(cmd, src.buffer, stg.buffer, 1, &copy);
            submit_and_wait();
            std::memcpy(static_cast<uint8_t*>(dst_data) + off, stg.mapped, cur);
            off += cur;
        }
        destroy_buffer(stg);
    }

    VkPipe create_pipeline(const fs::path& spv_path, uint32_t num_bindings, uint32_t push_size, uint32_t req_subgroup_size = 0) {
        auto code = read_file_bytes(spv_path);
        if (code.empty() || code.size() % 4 != 0) throw std::runtime_error("Invalid SPIR-V: " + spv_path.string());
        VkPipe p{};
        p.num_bindings = num_bindings;
        p.push_size = push_size;

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = code.size();
        smci.pCode = reinterpret_cast<const uint32_t*>(code.data());
        VK_CHECK(pfnCreateShaderModule(device, &smci, nullptr, &p.module));

        std::vector<VkDescriptorSetLayoutBinding> bindings(num_bindings);
        for (uint32_t i = 0; i < num_bindings; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = num_bindings;
        dslci.pBindings = bindings.data();
        VK_CHECK(pfnCreateDescriptorSetLayout(device, &dslci, nullptr, &p.dsl));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &p.dsl;
        plci.pushConstantRangeCount = push_size ? 1u : 0u;
        plci.pPushConstantRanges = push_size ? &pcr : nullptr;
        VK_CHECK(pfnCreatePipelineLayout(device, &plci, nullptr, &p.layout));

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sgci{};
        sgci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        sgci.requiredSubgroupSize = req_subgroup_size;

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = p.module;
        cpci.stage.pName = "main";
        if (req_subgroup_size > 0) {
            cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            cpci.stage.pNext = &sgci;
        }
        cpci.layout = p.layout;
        VK_CHECK(pfnCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipeline));
        return p;
    }

    void destroy_pipeline(VkPipe& p) {
        if (p.pipeline) pfnDestroyPipeline(device, p.pipeline, nullptr);
        if (p.layout) pfnDestroyPipelineLayout(device, p.layout, nullptr);
        if (p.dsl) pfnDestroyDescriptorSetLayout(device, p.dsl, nullptr);
        if (p.module) pfnDestroyShaderModule(device, p.module, nullptr);
        p = {};
    }

    VkDescriptorSet make_set(const VkPipe& p, const std::vector<VkBuffer>& bufs) {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = desc_pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &p.dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VK_CHECK(pfnAllocateDescriptorSets(device, &ai, &ds));

        std::vector<VkDescriptorBufferInfo> infos(bufs.size());
        std::vector<VkWriteDescriptorSet> writes(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            infos[i] = {bufs[i], 0, VK_WHOLE_SIZE};
            writes[i] = {};
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = uint32_t(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        pfnUpdateDescriptorSets(device, uint32_t(writes.size()), writes.data(), 0, nullptr);
        return ds;
    }

    void reset_descriptors() {
        VK_CHECK(pfnResetDescriptorPool(device, desc_pool, 0));
    }

    void begin_cmd() {
        VK_CHECK(pfnResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(pfnBeginCommandBuffer(cmd, &bi));
    }

    void cmd_dispatch(const VkPipe& p, VkDescriptorSet ds, const void* push_data, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
        pfnCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        pfnCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
        if (p.push_size > 0 && push_data) {
            pfnCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.push_size, push_data);
        }
        pfnCmdDispatch(cmd, gx, gy, gz);
    }

    void cmd_barrier() {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        pfnCmdPipelineBarrier(cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void submit_and_wait() {
        VK_CHECK(pfnEndCommandBuffer(cmd));
        VK_CHECK(pfnResetFences(device, 1, &fence));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(pfnQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(pfnWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
    }
};

} // namespace rforge
