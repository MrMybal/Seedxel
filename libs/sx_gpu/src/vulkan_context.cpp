#ifndef SEEDXEL_HAS_CYVEYL
#define VMA_IMPLEMENTATION
#endif
#include "sx/gpu/vulkan_context.hpp"
#include "sx/core/hash.hpp"
#include "sx/gpu/slang_compiler.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>

namespace sx::gpu {

namespace {

int score_physical_device(VkPhysicalDevice dev, uint32_t& out_queue_family, uint64_t& out_vram) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(dev, &props);

    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(dev, &qcount, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qcount);
    vkGetPhysicalDeviceQueueFamilyProperties(dev, &qcount, qprops.data());

    uint32_t chosen = UINT32_MAX;
    for (uint32_t i = 0; i < qcount; ++i) {
        if ((qprops[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            chosen = i;
            break;
        }
    }
    if (chosen == UINT32_MAX) {
        for (uint32_t i = 0; i < qcount; ++i) {
            if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                chosen = i;
                break;
            }
        }
    }
    if (chosen == UINT32_MAX) {
        return -1;
    }

    VkPhysicalDeviceMemoryProperties mem{};
    vkGetPhysicalDeviceMemoryProperties(dev, &mem);
    uint64_t vram = 0;
    for (uint32_t i = 0; i < mem.memoryHeapCount; ++i) {
        if (mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            vram += mem.memoryHeaps[i].size;
        }
    }

    int score = 0;
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 10000;
    else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 2000;
    else score += 500;
    score += static_cast<int>(vram / (256ull * 1024ull * 1024ull));

    out_queue_family = chosen;
    out_vram = vram;
    return score;
}

} // namespace

GpuBuffer::GpuBuffer(VmaAllocator allocator, VkBuffer buffer, VmaAllocation allocation, std::size_t bytes, uint64_t id)
    : allocator_(allocator), buffer_(buffer), allocation_(allocation), bytes_(bytes), id_(id) {}

GpuBuffer::~GpuBuffer() {
    if (allocator_ && buffer_ != VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator_, buffer_, allocation_);
        buffer_ = VK_NULL_HANDLE;
        allocation_ = nullptr;
    }
}

VulkanContext::~VulkanContext() {
    shutdown();
}

bool VulkanContext::init(const std::vector<const char*>& extra_instance_extensions,
                         bool enable_swapchain_extension,
                         std::string* error_out) {
    shutdown();

    if (volkInitialize() != VK_SUCCESS) {
        info_.init_error = "volkInitialize() failed: Vulkan loader not available";
        if (error_out) *error_out = info_.init_error;
        return false;
    }

    const uint32_t loader_version = volkGetInstanceVersion();
    const uint32_t target_api = (loader_version >= VK_API_VERSION_1_3) ? VK_API_VERSION_1_3 : VK_API_VERSION_1_2;

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "Seedxel";
    app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.pEngineName = "SeedxelEngine";
    app_info.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.apiVersion = target_api;

    VkInstanceCreateInfo inst_ci{};
    inst_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_ci.pApplicationInfo = &app_info;
    inst_ci.enabledExtensionCount = static_cast<uint32_t>(extra_instance_extensions.size());
    inst_ci.ppEnabledExtensionNames = extra_instance_extensions.empty() ? nullptr : extra_instance_extensions.data();

    if (vkCreateInstance(&inst_ci, nullptr, &instance_) != VK_SUCCESS) {
        info_.init_error = "vkCreateInstance failed";
        if (error_out) *error_out = info_.init_error;
        return false;
    }
    volkLoadInstance(instance_);

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(instance_, &dev_count, nullptr);
    if (dev_count == 0) {
        info_.init_error = "No Vulkan-capable GPU detected";
        if (error_out) *error_out = info_.init_error;
        shutdown();
        return false;
    }
    std::vector<VkPhysicalDevice> devices(dev_count);
    vkEnumeratePhysicalDevices(instance_, &dev_count, devices.data());

    int best_score = -1;
    uint32_t best_qf = 0;
    uint64_t best_vram = 0;
    for (VkPhysicalDevice d : devices) {
        uint32_t qf = 0;
        uint64_t vram = 0;
        const int s = score_physical_device(d, qf, vram);
        if (s > best_score) {
            best_score = s;
            physical_device_ = d;
            best_qf = qf;
            best_vram = vram;
        }
    }
    if (physical_device_ == VK_NULL_HANDLE) {
        info_.init_error = "No physical device with compute queue found";
        if (error_out) *error_out = info_.init_error;
        shutdown();
        return false;
    }

    graphics_queue_family_ = best_qf;

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_ci{};
    queue_ci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_ci.queueFamilyIndex = graphics_queue_family_;
    queue_ci.queueCount = 1;
    queue_ci.pQueuePriorities = &priority;

    std::vector<const char*> dev_exts;
    if (enable_swapchain_extension) {
        dev_exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }

    VkDeviceCreateInfo dev_ci{};
    dev_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_ci.queueCreateInfoCount = 1;
    dev_ci.pQueueCreateInfos = &queue_ci;
    dev_ci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
    dev_ci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();

    if (vkCreateDevice(physical_device_, &dev_ci, nullptr, &device_) != VK_SUCCESS) {
        info_.init_error = "vkCreateDevice failed";
        if (error_out) *error_out = info_.init_error;
        shutdown();
        return false;
    }
    volkLoadDevice(device_);
    vkGetDeviceQueue(device_, graphics_queue_family_, 0, &graphics_queue_);

    VkCommandPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_ci.queueFamilyIndex = graphics_queue_family_;
    if (vkCreateCommandPool(device_, &pool_ci, nullptr, &command_pool_) != VK_SUCCESS) {
        info_.init_error = "vkCreateCommandPool failed";
        if (error_out) *error_out = info_.init_error;
        shutdown();
        return false;
    }

    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    vkCreateQueryPool(device_, &qpci, nullptr, &timestamp_pool_);

    VmaVulkanFunctions vma_funcs{};
    vma_funcs.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vma_funcs.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo alloc_ci{};
    alloc_ci.vulkanApiVersion = target_api;
    alloc_ci.physicalDevice = physical_device_;
    alloc_ci.device = device_;
    alloc_ci.instance = instance_;
    alloc_ci.pVulkanFunctions = &vma_funcs;
    if (vmaCreateAllocator(&alloc_ci, &allocator_) != VK_SUCCESS) {
        info_.init_error = "vmaCreateAllocator failed";
        if (error_out) *error_out = info_.init_error;
        shutdown();
        return false;
    }

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physical_device_, &props);
    info_.available = true;
    info_.device_name = props.deviceName;
    info_.api_version_major = VK_VERSION_MAJOR(props.apiVersion);
    info_.api_version_minor = VK_VERSION_MINOR(props.apiVersion);
    info_.api_version_patch = VK_VERSION_PATCH(props.apiVersion);
    info_.vendor_id = props.vendorID;
    info_.device_local_vram_bytes = best_vram;
    info_.graphics_queue_family = graphics_queue_family_;
    info_.compute_queue_family = graphics_queue_family_;
    info_.timestamp_period_ns = props.limits.timestampPeriod;
    info_.init_error.clear();

    ready_ = true;
    return true;
}

void VulkanContext::shutdown() {
    ready_ = false;
#ifdef SEEDXEL_HAS_CYVEYL
    // Python may retain a session after the shared renderer has shut down.
    // Restore the context's own dispatch table before destroying its resources.
    if (instance_ != VK_NULL_HANDLE) volkLoadInstance(instance_);
    if (device_ != VK_NULL_HANDLE) volkLoadDevice(device_);
#endif
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        for (auto& [_, cp] : pipeline_cache_) {
            if (cp.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, cp.pipeline, nullptr);
            if (cp.pipe_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, cp.pipe_layout, nullptr);
            if (cp.ds_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, cp.ds_layout, nullptr);
            if (cp.shader != VK_NULL_HANDLE) vkDestroyShaderModule(device_, cp.shader, nullptr);
        }
        pipeline_cache_.clear();
    }
    if (timestamp_pool_ != VK_NULL_HANDLE) {
        vkDestroyQueryPool(device_, timestamp_pool_, nullptr);
        timestamp_pool_ = VK_NULL_HANDLE;
    }
    if (allocator_) {
        vmaDestroyAllocator(allocator_);
        allocator_ = nullptr;
    }
    if (command_pool_ != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device_, command_pool_, nullptr);
        command_pool_ = VK_NULL_HANDLE;
    }
    if (device_ != VK_NULL_HANDLE) {
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    physical_device_ = VK_NULL_HANDLE;
    graphics_queue_ = VK_NULL_HANDLE;
}

std::shared_ptr<GpuBuffer> VulkanContext::create_device_buffer(std::size_t bytes, std::string* error_out) const {
    if (!ready_ || bytes == 0) {
        if (error_out) *error_out = "Cannot create device buffer: Vulkan not ready or zero size";
        return nullptr;
    }

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    VkBuffer buf = VK_NULL_HANDLE;
    VmaAllocation alloc = nullptr;
    if (vmaCreateBuffer(allocator_, &bci, &aci, &buf, &alloc, nullptr) != VK_SUCCESS) {
        if (error_out) *error_out = "vmaCreateBuffer (device-local) failed";
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    return std::make_shared<GpuBuffer>(allocator_, buf, alloc, bytes, next_buffer_id_++);
}

bool VulkanContext::upload_buffer(const std::shared_ptr<GpuBuffer>& dst,
                                  const void* src,
                                  std::size_t bytes,
                                  uint64_t* pcie_upload_bytes_out,
                                  std::string* error_out) const {
    if (!ready_ || !dst || !src || bytes == 0 || bytes > dst->byte_size()) {
        if (error_out) *error_out = "Invalid upload_buffer arguments";
        return false;
    }

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO;
    aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation staging_alloc = nullptr;
    VmaAllocationInfo staging_info{};
    if (vmaCreateBuffer(allocator_, &bci, &aci, &staging, &staging_alloc, &staging_info) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to allocate upload staging buffer";
        return false;
    }
    std::memcpy(staging_info.pMappedData, src, bytes);
    vmaFlushAllocation(allocator_, staging_alloc, 0, bytes);

    std::lock_guard<std::mutex> lock(mutex_);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = command_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    vkAllocateCommandBuffers(device_, &cbai, &cmd);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    VkBufferCopy region{0, 0, bytes};
    vkCmdCopyBuffer(cmd, staging, dst->vk_buffer(), 1, &region);
    vkEndCommandBuffer(cmd);

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    vkCreateFence(device_, &fci, nullptr, &fence);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    vkQueueSubmit(graphics_queue_, 1, &si, fence);
    vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);

    vkDestroyFence(device_, fence, nullptr);
    vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
    vmaDestroyBuffer(allocator_, staging, staging_alloc);

    if (pcie_upload_bytes_out) *pcie_upload_bytes_out += bytes;
    return true;
}

bool VulkanContext::download_buffer(const std::shared_ptr<GpuBuffer>& src,
                                    void* dst,
                                    std::size_t bytes,
                                    uint64_t* pcie_download_bytes_out,
                                    std::string* error_out) const {
    if (!ready_ || !src || !dst || bytes == 0 || bytes > src->byte_size()) {
        if (error_out) *error_out = "Invalid download_buffer arguments";
        return false;
    }

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO;
    aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation staging_alloc = nullptr;
    VmaAllocationInfo staging_info{};
    if (vmaCreateBuffer(allocator_, &bci, &aci, &staging, &staging_alloc, &staging_info) != VK_SUCCESS) {
        if (error_out) *error_out = "Failed to allocate download staging buffer";
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = command_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    vkAllocateCommandBuffers(device_, &cbai, &cmd);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    VkBufferCopy region{0, 0, bytes};
    vkCmdCopyBuffer(cmd, src->vk_buffer(), staging, 1, &region);
    vkEndCommandBuffer(cmd);

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    vkCreateFence(device_, &fci, nullptr, &fence);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    vkQueueSubmit(graphics_queue_, 1, &si, fence);
    vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);

    vmaInvalidateAllocation(allocator_, staging_alloc, 0, bytes);
    std::memcpy(dst, staging_info.pMappedData, bytes);

    vkDestroyFence(device_, fence, nullptr);
    vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
    vmaDestroyBuffer(allocator_, staging, staging_alloc);

    if (pcie_download_bytes_out) *pcie_download_bytes_out += bytes;
    return true;
}

bool VulkanContext::copy_buffer_gpu(const std::shared_ptr<GpuBuffer>& src,
                                    const std::shared_ptr<GpuBuffer>& dst,
                                    std::size_t bytes,
                                    std::string* error_out) const {
    if (!ready_ || !src || !dst || bytes == 0 || bytes > src->byte_size() || bytes > dst->byte_size()) {
        if (error_out) *error_out = "Invalid copy_buffer_gpu arguments";
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, command_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    vkAllocateCommandBuffers(device_, &cbai, &cmd);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd, &bi);
    VkBufferCopy region{0, 0, bytes};
    vkCmdCopyBuffer(cmd, src->vk_buffer(), dst->vk_buffer(), 1, &region);
    vkEndCommandBuffer(cmd);

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    vkCreateFence(device_, &fci, nullptr, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    vkQueueSubmit(graphics_queue_, 1, &si, fence);
    vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
    vkDestroyFence(device_, fence, nullptr);
    vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
    return true;
}

bool VulkanContext::fill_buffer_gpu(const std::shared_ptr<GpuBuffer>& dst,
                                    uint32_t value,
                                    std::string* error_out) const {
    if (!ready_ || !dst) {
        if (error_out) *error_out = "Invalid fill_buffer_gpu arguments";
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, command_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    vkAllocateCommandBuffers(device_, &cbai, &cmd);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd, &bi);
    vkCmdFillBuffer(cmd, dst->vk_buffer(), 0, dst->byte_size(), value);
    vkEndCommandBuffer(cmd);

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    vkCreateFence(device_, &fci, nullptr, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    vkQueueSubmit(graphics_queue_, 1, &si, fence);
    vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
    vkDestroyFence(device_, fence, nullptr);
    vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
    return true;
}

std::shared_ptr<GpuBuffer> VulkanContext::ensure_layer_on_gpu(const Heightfield& hf,
                                                              const std::string& layer_name,
                                                              uint64_t* pcie_upload_bytes_out,
                                                              std::string* error_out) const {
    const auto* hl = hf.hybrid_layer(layer_name);
    if (!hl) {
        if (error_out) *error_out = "Heightfield missing layer: " + layer_name;
        return nullptr;
    }
    if (hl->has_gpu()) {
        return std::dynamic_pointer_cast<GpuBuffer>(hl->gpu);
    }
    if (!hl->has_cpu() || !hl->cpu || hl->cpu->empty()) {
        if (error_out) *error_out = "Heightfield layer has neither GPU nor CPU data: " + layer_name;
        return nullptr;
    }
    const std::size_t bytes = hl->cpu->size() * sizeof(float);
    auto gpu_buf = create_device_buffer(bytes, error_out);
    if (!gpu_buf) return nullptr;
    if (!upload_buffer(gpu_buf, hl->cpu->data(), bytes, pcie_upload_bytes_out, error_out)) {
        return nullptr;
    }
    hl->gpu = gpu_buf;
    hl->residency = BufferResidency::Synced;
    return gpu_buf;
}

FloatColumnPtr VulkanContext::ensure_layer_on_cpu(const Heightfield& hf,
                                                  const std::string& layer_name,
                                                  uint64_t* pcie_download_bytes_out,
                                                  std::string* error_out) const {
    const auto* hl = hf.hybrid_layer(layer_name);
    if (!hl) {
        if (error_out) *error_out = "Heightfield missing layer: " + layer_name;
        return nullptr;
    }
    if (hl->has_cpu()) {
        return hl->cpu;
    }
    if (!hl->has_gpu()) {
        if (error_out) *error_out = "Heightfield layer has no GPU data to read back: " + layer_name;
        return nullptr;
    }
    auto gpu_buf = std::dynamic_pointer_cast<GpuBuffer>(hl->gpu);
    if (!gpu_buf) {
        if (error_out) *error_out = "Invalid GpuBuffer handle for layer: " + layer_name;
        return nullptr;
    }
    const std::size_t count = hl->element_count > 0 ? hl->element_count : (gpu_buf->byte_size() / sizeof(float));
    auto vec = std::make_shared<std::vector<float>>(count);
    if (!download_buffer(gpu_buf, vec->data(), count * sizeof(float), pcie_download_bytes_out, error_out)) {
        return nullptr;
    }
    hl->cpu = vec;
    hl->residency = BufferResidency::Synced;
    return hl->cpu;
}

const VulkanContext::CachedPipeline* VulkanContext::get_or_create_pipeline(const std::vector<uint32_t>& spirv,
                                                                           const std::string& entry_point,
                                                                           uint32_t binding_count,
                                                                           uint32_t push_constant_size,
                                                                           std::string* error_out) const {
    Hasher h;
    h.update(spirv.data(), spirv.size() * sizeof(uint32_t));
    h.update(entry_point);
    h.update_u64(binding_count);
    h.update_u64(push_constant_size);
    const std::string key = h.finalize().to_hex();

    const auto it = pipeline_cache_.find(key);
    if (it != pipeline_cache_.end()) {
        return &it->second;
    }

    CachedPipeline cp{};
    auto fail = [&](const char* msg) -> const CachedPipeline* {
        if (error_out) *error_out = msg;
        if (cp.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, cp.pipeline, nullptr);
        if (cp.pipe_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, cp.pipe_layout, nullptr);
        if (cp.ds_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, cp.ds_layout, nullptr);
        if (cp.shader != VK_NULL_HANDLE) vkDestroyShaderModule(device_, cp.shader, nullptr);
        return nullptr;
    };

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spirv.size() * sizeof(uint32_t);
    smci.pCode = spirv.data();
    if (vkCreateShaderModule(device_, &smci, nullptr, &cp.shader) != VK_SUCCESS) {
        return fail("vkCreateShaderModule failed");
    }

    std::vector<VkDescriptorSetLayoutBinding> bindings(binding_count);
    for (uint32_t i = 0; i < binding_count; ++i) {
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = binding_count;
    dslci.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &cp.ds_layout) != VK_SUCCESS) {
        return fail("vkCreateDescriptorSetLayout failed");
    }

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_constant_size};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &cp.ds_layout;
    if (push_constant_size > 0) {
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
    }
    if (vkCreatePipelineLayout(device_, &plci, nullptr, &cp.pipe_layout) != VK_SUCCESS) {
        return fail("vkCreatePipelineLayout failed");
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = cp.shader;
    cpci.stage.pName = entry_point.c_str();
    cpci.layout = cp.pipe_layout;
    if (vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &cp.pipeline) != VK_SUCCESS) {
        return fail("vkCreateComputePipelines failed");
    }

    auto [inserted, _] = pipeline_cache_.emplace(key, cp);
    return &inserted->second;
}

bool VulkanContext::dispatch_compute_buffers(const std::vector<uint32_t>& spirv,
                                             const std::string& entry_point,
                                             uint32_t group_x,
                                             uint32_t group_y,
                                             uint32_t group_z,
                                             const void* push_constants,
                                             std::size_t push_constants_size,
                                             const std::vector<std::shared_ptr<GpuBuffer>>& buffers,
                                             double* gpu_ms_out,
                                             std::string* error_out) const {
    if (!ready_ || spirv.empty() || buffers.empty()) {
        if (error_out) *error_out = "Invalid dispatch_compute_buffers arguments";
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const uint32_t bcount = static_cast<uint32_t>(buffers.size());
    const uint32_t pc_size = static_cast<uint32_t>(push_constants ? push_constants_size : 0);
    const CachedPipeline* cp = get_or_create_pipeline(spirv, entry_point, bcount, pc_size, error_out);
    if (!cp) return false;

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bcount};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &dps};
    VkDescriptorPool ds_pool = VK_NULL_HANDLE;
    if (vkCreateDescriptorPool(device_, &dpci, nullptr, &ds_pool) != VK_SUCCESS) {
        if (error_out) *error_out = "vkCreateDescriptorPool failed";
        return false;
    }

    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, ds_pool, 1, &cp->ds_layout};
    if (vkAllocateDescriptorSets(device_, &dsai, &ds) != VK_SUCCESS) {
        vkDestroyDescriptorPool(device_, ds_pool, nullptr);
        if (error_out) *error_out = "vkAllocateDescriptorSets failed";
        return false;
    }

    std::vector<VkDescriptorBufferInfo> infos(bcount);
    std::vector<VkWriteDescriptorSet> writes(bcount);
    for (uint32_t i = 0; i < bcount; ++i) {
        infos[i] = {buffers[i]->vk_buffer(), 0, buffers[i]->byte_size()};
        writes[i] = {};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device_, bcount, writes.data(), 0, nullptr);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, command_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    vkAllocateCommandBuffers(device_, &cbai, &cmd);

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd, &bi);
    if (timestamp_pool_ != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, timestamp_pool_, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timestamp_pool_, 0);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp->pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp->pipe_layout, 0, 1, &ds, 0, nullptr);
    if (push_constants && pc_size > 0) {
        vkCmdPushConstants(cmd, cp->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, push_constants);
    }
    vkCmdDispatch(cmd, group_x, group_y, group_z);
    if (timestamp_pool_ != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestamp_pool_, 1);
    }
    vkEndCommandBuffer(cmd);

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    vkCreateFence(device_, &fci, nullptr, &fence);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    const auto t0 = std::chrono::steady_clock::now();
    const VkResult sub = vkQueueSubmit(graphics_queue_, 1, &si, fence);
    if (sub == VK_SUCCESS) {
        vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
    }
    const auto t1 = std::chrono::steady_clock::now();

    if (gpu_ms_out) {
        bool got_ts = false;
        if (timestamp_pool_ != VK_NULL_HANDLE && info_.timestamp_period_ns > 0.0f) {
            uint64_t ts[2] = {0, 0};
            if (vkGetQueryPoolResults(device_, timestamp_pool_, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
                ts[1] >= ts[0]) {
                *gpu_ms_out = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(info_.timestamp_period_ns) * 1e-6;
                got_ts = true;
            }
        }
        if (!got_ts) {
            *gpu_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
    }

    vkDestroyFence(device_, fence, nullptr);
    vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
    vkDestroyDescriptorPool(device_, ds_pool, nullptr);

    if (sub != VK_SUCCESS) {
        if (error_out) *error_out = "vkQueueSubmit failed";
        return false;
    }
    return true;
}

bool VulkanContext::dispatch_ping_pong_2d(const std::vector<uint32_t>& spirv,
                                          const std::string& entry_point,
                                          uint32_t width,
                                          uint32_t height,
                                          uint32_t iterations,
                                          const void* push_constants,
                                          std::size_t push_constants_size,
                                          const std::shared_ptr<GpuBuffer>& buf_a,
                                          const std::shared_ptr<GpuBuffer>& buf_b,
                                          const std::vector<std::shared_ptr<GpuBuffer>>& extra_buffers,
                                          double* gpu_ms_out,
                                          std::string* error_out) const {
    if (!ready_ || spirv.empty() || !buf_a || !buf_b || iterations == 0) {
        if (error_out) *error_out = "Invalid dispatch_ping_pong_2d arguments";
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const uint32_t bcount = 2u + static_cast<uint32_t>(extra_buffers.size());
    const uint32_t pc_size = static_cast<uint32_t>(push_constants ? push_constants_size : 0);
    const CachedPipeline* cp = get_or_create_pipeline(spirv, entry_point, bcount, pc_size, error_out);
    if (!cp) return false;

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bcount * 2u};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 1, &dps};
    VkDescriptorPool ds_pool = VK_NULL_HANDLE;
    vkCreateDescriptorPool(device_, &dpci, nullptr, &ds_pool);

    VkDescriptorSetLayout layouts[2] = {cp->ds_layout, cp->ds_layout};
    VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, ds_pool, 2, layouts};
    vkAllocateDescriptorSets(device_, &dsai, sets);

    auto bind_set = [&](VkDescriptorSet set, const std::shared_ptr<GpuBuffer>& in_b, const std::shared_ptr<GpuBuffer>& out_b) {
        std::vector<VkDescriptorBufferInfo> infos(bcount);
        std::vector<VkWriteDescriptorSet> writes(bcount);
        infos[0] = {in_b->vk_buffer(), 0, in_b->byte_size()};
        infos[1] = {out_b->vk_buffer(), 0, out_b->byte_size()};
        for (std::size_t i = 0; i < extra_buffers.size(); ++i) {
            infos[2 + i] = {extra_buffers[i]->vk_buffer(), 0, extra_buffers[i]->byte_size()};
        }
        for (uint32_t i = 0; i < bcount; ++i) {
            writes[i] = {};
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(device_, bcount, writes.data(), 0, nullptr);
    };
    bind_set(sets[0], buf_a, buf_b);
    bind_set(sets[1], buf_b, buf_a);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, command_pool_, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    vkAllocateCommandBuffers(device_, &cbai, &cmd);

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd, &bi);
    if (timestamp_pool_ != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, timestamp_pool_, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timestamp_pool_, 0);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp->pipeline);
    if (push_constants && pc_size > 0) {
        vkCmdPushConstants(cmd, cp->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, push_constants);
    }

    const uint32_t gx = (width + 15u) / 16u;
    const uint32_t gy = (height + 15u) / 16u;
    VkMemoryBarrier mem_barrier{
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};

    for (uint32_t it = 0; it < iterations; ++it) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp->pipe_layout, 0, 1, &sets[it & 1u], 0, nullptr);
        vkCmdDispatch(cmd, gx, gy, 1u);
        if (it + 1u < iterations) {
            vkCmdPipelineBarrier(cmd,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mem_barrier, 0, nullptr, 0, nullptr);
        }
    }

    if (timestamp_pool_ != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestamp_pool_, 1);
    }
    vkEndCommandBuffer(cmd);

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    vkCreateFence(device_, &fci, nullptr, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    const auto t0 = std::chrono::steady_clock::now();
    const VkResult sub = vkQueueSubmit(graphics_queue_, 1, &si, fence);
    if (sub == VK_SUCCESS) {
        vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
    }
    const auto t1 = std::chrono::steady_clock::now();

    if (gpu_ms_out) {
        bool got_ts = false;
        if (timestamp_pool_ != VK_NULL_HANDLE && info_.timestamp_period_ns > 0.0f) {
            uint64_t ts[2] = {0, 0};
            if (vkGetQueryPoolResults(device_, timestamp_pool_, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
                ts[1] >= ts[0]) {
                *gpu_ms_out = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(info_.timestamp_period_ns) * 1e-6;
                got_ts = true;
            }
        }
        if (!got_ts) {
            *gpu_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
    }

    vkDestroyFence(device_, fence, nullptr);
    vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
    vkDestroyDescriptorPool(device_, ds_pool, nullptr);
    return sub == VK_SUCCESS;
}

bool VulkanContext::dispatch_compute_2d(const std::vector<uint32_t>& spirv,
                                        const std::string& entry_point,
                                        uint32_t width,
                                        uint32_t height,
                                        const void* push_constants,
                                        std::size_t push_constants_size,
                                        const void* input_data,
                                        std::size_t input_bytes,
                                        void* output_data,
                                        std::size_t output_bytes,
                                        double* gpu_ms_out,
                                        std::string* error_out) const {
    auto out_gpu = create_device_buffer(output_bytes, error_out);
    if (!out_gpu) return false;

    std::vector<std::shared_ptr<GpuBuffer>> bindings;
    if (input_data && input_bytes > 0) {
        auto in_gpu = create_device_buffer(input_bytes, error_out);
        if (!in_gpu || !upload_buffer(in_gpu, input_data, input_bytes, nullptr, error_out)) return false;
        bindings.push_back(in_gpu);
    }
    bindings.push_back(out_gpu);

    const uint32_t gx = (width + 15u) / 16u;
    const uint32_t gy = (height + 15u) / 16u;
    if (!dispatch_compute_buffers(spirv, entry_point, gx, gy, 1u,
                                  push_constants, push_constants_size, bindings, gpu_ms_out, error_out)) {
        return false;
    }
    return download_buffer(out_gpu, output_data, output_bytes, nullptr, error_out);
}

bool VulkanContext::run_terrain_height_gpu_resident(const TerrainGpuParams& params,
                                                    std::shared_ptr<GpuBuffer>& out_height_gpu,
                                                    double* gpu_ms_out,
                                                    std::string* error_out) const {
    const std::filesystem::path spv = std::filesystem::path(SlangCompiler::default_shader_dir()) / "terrain_height.comp.spv";
    std::vector<uint32_t> spirv;
    if (!SlangCompiler::load_spirv_file(spv.string(), spirv, error_out)) return false;

    const std::size_t bytes = static_cast<std::size_t>(params.width) * params.height * sizeof(float);
    out_height_gpu = create_device_buffer(bytes, error_out);
    if (!out_height_gpu) return false;

    const uint32_t gx = (params.width + 15u) / 16u;
    const uint32_t gy = (params.height + 15u) / 16u;
    return dispatch_compute_buffers(spirv, "computeMain", gx, gy, 1u,
                                    &params, sizeof(params), {out_height_gpu}, gpu_ms_out, error_out);
}

bool VulkanContext::run_terrain_erosion_gpu_resident(uint32_t width,
                                                     uint32_t height,
                                                     float cell_size,
                                                     uint32_t thermal_iterations,
                                                     float talus_angle_deg,
                                                     float thermal_rate,
                                                     uint32_t hydraulic_iterations,
                                                     float rain_rate,
                                                     float sediment_capacity,
                                                     const std::shared_ptr<GpuBuffer>& in_height_gpu,
                                                     std::shared_ptr<GpuBuffer>& out_height_gpu,
                                                     std::shared_ptr<GpuBuffer>& out_flow_gpu,
                                                     double* gpu_ms_out,
                                                     std::string* error_out) const {
    const std::size_t bytes = static_cast<std::size_t>(width) * height * sizeof(float);
    auto ping = create_device_buffer(bytes, error_out);
    auto pong = create_device_buffer(bytes, error_out);
    auto flow = create_device_buffer(bytes, error_out);
    if (!ping || !pong || !flow) return false;

    if (!copy_buffer_gpu(in_height_gpu, ping, bytes, error_out)) return false;
    if (!fill_buffer_gpu(flow, 0u, error_out)) return false;

    double total_ms = 0.0;
    std::shared_ptr<GpuBuffer> current = ping;
    std::shared_ptr<GpuBuffer> other = pong;

    if (thermal_iterations > 0) {
        const std::filesystem::path spv = std::filesystem::path(SlangCompiler::default_shader_dir()) / "terrain_thermal_erosion.comp.spv";
        std::vector<uint32_t> spirv;
        if (!SlangCompiler::load_spirv_file(spv.string(), spirv, error_out)) return false;

        ThermalErosionGpuParams tp{};
        tp.width = width;
        tp.height = height;
        tp.cell_size = cell_size;
        tp.talus_tan = std::tan(talus_angle_deg * 3.14159265f / 180.0f);
        tp.rate = thermal_rate;

        double ms = 0.0;
        if (!dispatch_ping_pong_2d(spirv, "computeMain", width, height, thermal_iterations,
                                   &tp, sizeof(tp), current, other, {flow}, &ms, error_out)) {
            return false;
        }
        total_ms += ms;
        if ((thermal_iterations & 1u) != 0u) {
            std::swap(current, other);
        }
    }

    if (hydraulic_iterations > 0) {
        const std::filesystem::path spv = std::filesystem::path(SlangCompiler::default_shader_dir()) / "terrain_hydraulic_erosion.comp.spv";
        std::vector<uint32_t> spirv;
        if (!SlangCompiler::load_spirv_file(spv.string(), spirv, error_out)) return false;

        HydraulicErosionGpuParams hp{};
        hp.width = width;
        hp.height = height;
        hp.cell_size = cell_size;
        hp.rain_rate = rain_rate;
        hp.sediment_capacity = sediment_capacity;

        // The hydraulic state is three planes (bed height, water discharge, suspended sediment) so that
        // each pass can gather its neighbours' water and sediment from the previous pass.
        auto state_a = create_device_buffer(bytes * 3u, error_out);
        auto state_b = create_device_buffer(bytes * 3u, error_out);
        if (!state_a || !state_b) return false;
        if (!fill_buffer_gpu(state_a, 0u, error_out)) return false;
        if (!fill_buffer_gpu(state_b, 0u, error_out)) return false;
        if (!copy_buffer_gpu(current, state_a, bytes, error_out)) return false;

        double ms = 0.0;
        if (!dispatch_ping_pong_2d(spirv, "computeMain", width, height, hydraulic_iterations,
                                   &hp, sizeof(hp), state_a, state_b, {flow}, &ms, error_out)) {
            return false;
        }
        total_ms += ms;
        if ((hydraulic_iterations & 1u) != 0u) {
            std::swap(state_a, state_b);
        }

        // Final pass: drop the sediment still in suspension so that no bed material is lost.
        hp.settle = 1u;
        ms = 0.0;
        if (!dispatch_ping_pong_2d(spirv, "computeMain", width, height, 1u,
                                   &hp, sizeof(hp), state_a, state_b, {flow}, &ms, error_out)) {
            return false;
        }
        total_ms += ms;

        // Hand back a plain width*height height buffer (plane 0 of the final state).
        if (!copy_buffer_gpu(state_b, current, bytes, error_out)) return false;
    }

    out_height_gpu = current;
    out_flow_gpu = flow;
    if (gpu_ms_out) *gpu_ms_out = total_ms;
    return true;
}

bool VulkanContext::run_terrain_masks_gpu_resident(const TerrainMasksGpuParams& params,
                                                   const std::shared_ptr<GpuBuffer>& in_height_gpu,
                                                   std::shared_ptr<GpuBuffer>& out_slope_gpu,
                                                   std::shared_ptr<GpuBuffer>& out_curvature_gpu,
                                                   double* gpu_ms_out,
                                                   std::string* error_out) const {
    const std::filesystem::path spv = std::filesystem::path(SlangCompiler::default_shader_dir()) / "terrain_masks.comp.spv";
    std::vector<uint32_t> spirv;
    if (!SlangCompiler::load_spirv_file(spv.string(), spirv, error_out)) return false;

    const std::size_t bytes = static_cast<std::size_t>(params.width) * params.height * sizeof(float);
    out_slope_gpu = create_device_buffer(bytes, error_out);
    out_curvature_gpu = create_device_buffer(bytes, error_out);
    if (!out_slope_gpu || !out_curvature_gpu) return false;

    const uint32_t gx = (params.width + 15u) / 16u;
    const uint32_t gy = (params.height + 15u) / 16u;
    return dispatch_compute_buffers(spirv, "computeMain", gx, gy, 1u,
                                    &params, sizeof(params),
                                    {in_height_gpu, out_slope_gpu, out_curvature_gpu},
                                    gpu_ms_out, error_out);
}

bool VulkanContext::run_heightfield_preview_gpu_resident(const PreviewGpuParams& params,
                                                         const std::shared_ptr<GpuBuffer>& primary_gpu,
                                                         std::vector<uint8_t>& out_rgba8,
                                                         uint64_t* pcie_download_bytes_out,
                                                         double* gpu_ms_out,
                                                         std::string* error_out) const {
    const std::filesystem::path spv = std::filesystem::path(SlangCompiler::default_shader_dir()) / "heightfield_preview.comp.spv";
    std::vector<uint32_t> spirv;
    if (!SlangCompiler::load_spirv_file(spv.string(), spirv, error_out)) return false;

    const std::size_t out_bytes = static_cast<std::size_t>(params.width) * params.height * 4u;
    auto rgba_gpu = create_device_buffer(out_bytes, error_out);
    if (!rgba_gpu) return false;

    const uint32_t gx = (params.width + 15u) / 16u;
    const uint32_t gy = (params.height + 15u) / 16u;
    if (!dispatch_compute_buffers(spirv, "computeMain", gx, gy, 1u,
                                  &params, sizeof(params), {primary_gpu, rgba_gpu}, gpu_ms_out, error_out)) {
        return false;
    }

    out_rgba8.resize(out_bytes);
    return download_buffer(rgba_gpu, out_rgba8.data(), out_bytes, pcie_download_bytes_out, error_out);
}

} // namespace sx::gpu
