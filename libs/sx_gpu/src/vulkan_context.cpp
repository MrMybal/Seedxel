#ifndef SEEDXEL_HAS_CYVEYL
#define VMA_IMPLEMENTATION
#endif
#include "sx/gpu/vulkan_context.hpp"
#include "sx/core/hash.hpp"
#include "sx/core/paths.hpp"
#include "sx/gpu/slang_compiler.hpp"

#include <algorithm>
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

GpuBuffer::GpuBuffer(std::shared_ptr<GpuDevice> device, VkBuffer buffer, VmaAllocation allocation, std::size_t bytes,
                     uint64_t id)
    : device_(std::move(device)), buffer_(buffer), allocation_(allocation), bytes_(bytes), id_(id) {}

GpuBuffer::~GpuBuffer() {
    if (device_ && buffer_ != VK_NULL_HANDLE) vmaDestroyBuffer(device_->allocator, buffer_, allocation_);
}

VulkanContext::~VulkanContext() {
    shutdown();
}

bool VulkanContext::init(const std::vector<const char*>& extra_instance_extensions,
                         bool enable_swapchain_extension,
                         std::string* error_out) {
    if (is_ready() && (swapchain_enabled_ || !enable_swapchain_extension) &&
        std::all_of(extra_instance_extensions.begin(), extra_instance_extensions.end(), [&](const char* name) {
            return std::find(instance_extensions_.begin(), instance_extensions_.end(), name) !=
                   instance_extensions_.end();
        })) {
        return true;
    }
    shutdown();
    info_ = GpuDeviceInfo{};

    // Built aside and published only when complete: on failure its destructor releases what exists.
    auto dev = std::make_shared<GpuDevice>();
    const auto fail = [&](const std::string& message) {
        info_.init_error = message;
        if (error_out) *error_out = message;
        return false;
    };

    std::lock_guard volk_lock(volk_mutex());
    if (volkInitialize() != VK_SUCCESS) return fail("volkInitialize() failed: Vulkan loader not available");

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

    std::string error;
    if (!dev->check(vkCreateInstance(&inst_ci, nullptr, &dev->instance), "vkCreateInstance", &error)) return fail(error);
    volkLoadInstance(dev->instance);
    dev->destroy_instance = vkDestroyInstance;

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(dev->instance, &dev_count, nullptr);
    if (dev_count == 0) return fail("No Vulkan-capable GPU detected");
    std::vector<VkPhysicalDevice> devices(dev_count);
    vkEnumeratePhysicalDevices(dev->instance, &dev_count, devices.data());

    int best_score = -1;
    uint64_t best_vram = 0;
    for (VkPhysicalDevice d : devices) {
        uint32_t qf = 0;
        uint64_t vram = 0;
        const int s = score_physical_device(d, qf, vram);
        if (s > best_score) {
            best_score = s;
            dev->physical_device = d;
            dev->queue_family = qf;
            best_vram = vram;
        }
    }
    if (dev->physical_device == VK_NULL_HANDLE) return fail("No physical device with compute queue found");
    vkGetPhysicalDeviceProperties(dev->physical_device, &dev->properties);

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_ci{};
    queue_ci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_ci.queueFamilyIndex = dev->queue_family;
    queue_ci.queueCount = 1;
    queue_ci.pQueuePriorities = &priority;

    std::vector<const char*> dev_exts;
    if (enable_swapchain_extension) dev_exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);

    // SV_InstanceID compiles to gl_InstanceIndex - gl_BaseInstance, which needs shaderDrawParameters.
    VkPhysicalDeviceShaderDrawParametersFeatures draw_parameters{};
    draw_parameters.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES;
    VkPhysicalDeviceFeatures2 supported{};
    supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    supported.pNext = &draw_parameters;
    vkGetPhysicalDeviceFeatures2(dev->physical_device, &supported);
    VkPhysicalDeviceFeatures2 enabled{};
    enabled.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    enabled.pNext = &draw_parameters;
    enabled.features.drawIndirectFirstInstance = supported.features.drawIndirectFirstInstance;
    enabled.features.multiDrawIndirect = supported.features.multiDrawIndirect;
    enabled.features.samplerAnisotropy = supported.features.samplerAnisotropy;
    info_.shader_draw_parameters = draw_parameters.shaderDrawParameters == VK_TRUE;
    info_.draw_indirect_first_instance = supported.features.drawIndirectFirstInstance == VK_TRUE;

    VkDeviceCreateInfo dev_ci{};
    dev_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_ci.pNext = &enabled;
    dev_ci.queueCreateInfoCount = 1;
    dev_ci.pQueueCreateInfos = &queue_ci;
    dev_ci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
    dev_ci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();

    VkDevice device = VK_NULL_HANDLE;
    if (!dev->check(vkCreateDevice(dev->physical_device, &dev_ci, nullptr, &device), "vkCreateDevice", &error)) {
        return fail(error);
    }
#define SX_VK_LOAD(name) dev->vk.name = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(device, #name));
    SX_VK_DEVICE_FUNCTIONS(SX_VK_LOAD)
#undef SX_VK_LOAD
    dev->device = device;
    dev->publish();
    dev->vk.vkGetDeviceQueue(device, dev->queue_family, 0, &dev->queue);

    if (!dev->create_command_objects(&error)) return fail(error);

    VmaVulkanFunctions vma_funcs{};
    vma_funcs.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vma_funcs.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo alloc_ci{};
    alloc_ci.vulkanApiVersion = target_api;
    alloc_ci.physicalDevice = dev->physical_device;
    alloc_ci.device = dev->device;
    alloc_ci.instance = dev->instance;
    alloc_ci.pVulkanFunctions = &vma_funcs;
    if (!dev->check(vmaCreateAllocator(&alloc_ci, &dev->allocator), "vmaCreateAllocator", &error)) return fail(error);
    dev->load_pipeline_cache();

    const VkPhysicalDeviceProperties& props = dev->properties;
    info_.available = true;
    info_.device_name = props.deviceName;
    info_.api_version_major = VK_VERSION_MAJOR(props.apiVersion);
    info_.api_version_minor = VK_VERSION_MINOR(props.apiVersion);
    info_.api_version_patch = VK_VERSION_PATCH(props.apiVersion);
    info_.vendor_id = props.vendorID;
    info_.device_local_vram_bytes = best_vram;
    info_.graphics_queue_family = dev->queue_family;
    info_.compute_queue_family = dev->queue_family;
    info_.timestamp_period_ns = props.limits.timestampPeriod;

    instance_extensions_.assign(extra_instance_extensions.begin(), extra_instance_extensions.end());
    swapchain_enabled_ = enable_swapchain_extension;
    device_ = std::move(dev);
    return true;
}

void VulkanContext::destroy_pipelines() {
    std::lock_guard<std::mutex> lock(mutex_);
    const DeviceFunctions& vk = device_->vk;
    for (auto& [_, cp] : pipeline_cache_) {
        vk.vkDestroyPipeline(device_->device, cp.pipeline, nullptr);
        vk.vkDestroyPipelineLayout(device_->device, cp.pipe_layout, nullptr);
        vk.vkDestroyDescriptorSetLayout(device_->device, cp.ds_layout, nullptr);
        vk.vkDestroyShaderModule(device_->device, cp.shader, nullptr);
    }
    pipeline_cache_.clear();
}

void VulkanContext::shutdown() {
    if (!device_) return;
    {
        std::lock_guard<std::mutex> lock(device_->queue_mutex());
        device_->vk.vkDeviceWaitIdle(device_->device);
    }
    destroy_pipelines();
    device_->clear_attachments();
    device_.reset(); // the device itself goes with the last GpuBuffer that uses it
    instance_extensions_.clear();
    swapchain_enabled_ = false;
}

std::shared_ptr<const std::vector<uint32_t>> VulkanContext::load_shader(const std::string& file_name,
                                                                        std::string* error_out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& entry = shader_cache_[file_name];
    if (!entry) {
        auto spirv = std::make_shared<std::vector<uint32_t>>();
        const auto path = path_from_utf8(SlangCompiler::default_shader_dir()) / path_from_utf8(file_name);
        if (!SlangCompiler::load_spirv_file(path_to_utf8(path), *spirv, error_out)) return nullptr;
        entry = std::move(spirv);
    }
    return entry;
}

bool VulkanContext::on_this_device(const std::shared_ptr<GpuBuffer>& buffer, const char* what,
                                   std::string* error_out) const {
    if (buffer && buffer->device() == device_) return true;
    if (error_out) {
        *error_out = std::string(what) + (buffer ? ": buffer belongs to another Vulkan device" : ": null buffer");
    }
    return false;
}

std::shared_ptr<GpuBuffer> VulkanContext::create_device_buffer(std::size_t bytes, std::string* error_out) const {
    if (!is_ready() || bytes == 0) {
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
    if (!device_->check(vmaCreateBuffer(device_->allocator, &bci, &aci, &buf, &alloc, nullptr),
                        "vmaCreateBuffer (device-local)", error_out)) {
        return nullptr;
    }
    return std::make_shared<GpuBuffer>(device_, buf, alloc, bytes, next_buffer_id_++);
}

namespace {

// Host-visible buffer for one transfer.
class StagingBuffer {
public:
    StagingBuffer(GpuDevice& device, std::size_t bytes, bool readback, std::string* error_out) : device_(device) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = bytes;
        bci.usage = readback ? VK_BUFFER_USAGE_TRANSFER_DST_BIT : VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO;
        aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                    (readback ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
                              : VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        VmaAllocationInfo info{};
        if (device_.check(vmaCreateBuffer(device_.allocator, &bci, &aci, &buffer, &allocation, &info),
                          "vmaCreateBuffer (staging)", error_out)) {
            mapped = info.pMappedData;
        }
    }
    ~StagingBuffer() {
        if (buffer != VK_NULL_HANDLE) vmaDestroyBuffer(device_.allocator, buffer, allocation);
    }
    StagingBuffer(const StagingBuffer&) = delete;
    StagingBuffer& operator=(const StagingBuffer&) = delete;

    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    void* mapped = nullptr;

private:
    GpuDevice& device_;
};

// Every earlier write of this queue becomes visible to later transfers and shaders.
void full_barrier(const DeviceFunctions& vk, VkCommandBuffer cmd) {
    constexpr VkPipelineStageFlags stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    const VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                  VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                  VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vk.vkCmdPipelineBarrier(cmd, stages, stages, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

bool download_from(GpuDevice& device, VkBuffer src, void* dst, std::size_t bytes, std::string* error_out) {
    StagingBuffer staging(device, bytes, true, error_out);
    if (!staging.mapped) return false;
    const DeviceFunctions& vk = device.vk;
    if (!device.run_commands([&](VkCommandBuffer cmd) {
            full_barrier(vk, cmd);
            const VkBufferCopy region{0, 0, bytes};
            vk.vkCmdCopyBuffer(cmd, src, staging.buffer, 1, &region);
            const VkMemoryBarrier to_host{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
                                          VK_ACCESS_HOST_READ_BIT};
            vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &to_host, 0,
                                    nullptr, 0, nullptr);
        }, nullptr, error_out)) {
        return false;
    }
    if (!device.check(vmaInvalidateAllocation(device.allocator, staging.allocation, 0, bytes),
                      "vmaInvalidateAllocation", error_out)) {
        return false;
    }
    std::memcpy(dst, staging.mapped, bytes);
    return true;
}

} // namespace

bool VulkanContext::upload_buffer(const std::shared_ptr<GpuBuffer>& dst,
                                  const void* src,
                                  std::size_t bytes,
                                  uint64_t* pcie_upload_bytes_out,
                                  std::string* error_out) const {
    if (!is_ready() || !dst || !src || bytes == 0 || bytes > dst->byte_size()) {
        if (error_out) *error_out = "Invalid upload_buffer arguments";
        return false;
    }
    if (!on_this_device(dst, "upload_buffer", error_out)) return false;

    StagingBuffer staging(*device_, bytes, false, error_out);
    if (!staging.mapped) return false;
    std::memcpy(staging.mapped, src, bytes);
    if (!device_->check(vmaFlushAllocation(device_->allocator, staging.allocation, 0, bytes), "vmaFlushAllocation",
                        error_out)) {
        return false;
    }
    const DeviceFunctions& vk = device_->vk;
    if (!device_->run_commands([&](VkCommandBuffer cmd) {
            full_barrier(vk, cmd);
            const VkBufferCopy region{0, 0, bytes};
            vk.vkCmdCopyBuffer(cmd, staging.buffer, dst->vk_buffer(), 1, &region);
        }, nullptr, error_out)) {
        return false;
    }
    if (pcie_upload_bytes_out) *pcie_upload_bytes_out += bytes;
    return true;
}

bool VulkanContext::download_buffer(const std::shared_ptr<GpuBuffer>& src,
                                    void* dst,
                                    std::size_t bytes,
                                    uint64_t* pcie_download_bytes_out,
                                    std::string* error_out) const {
    if (!src || !dst || bytes == 0 || bytes > src->byte_size()) {
        if (error_out) *error_out = "Invalid download_buffer arguments";
        return false;
    }
    if (!download_from(*src->device(), src->vk_buffer(), dst, bytes, error_out)) return false;
    if (pcie_download_bytes_out) *pcie_download_bytes_out += bytes;
    return true;
}

bool VulkanContext::copy_buffer_gpu(const std::shared_ptr<GpuBuffer>& src,
                                    const std::shared_ptr<GpuBuffer>& dst,
                                    std::size_t bytes,
                                    std::string* error_out) const {
    if (!is_ready() || !src || !dst || bytes == 0 || bytes > src->byte_size() || bytes > dst->byte_size()) {
        if (error_out) *error_out = "Invalid copy_buffer_gpu arguments";
        return false;
    }
    if (!on_this_device(src, "copy_buffer_gpu", error_out) || !on_this_device(dst, "copy_buffer_gpu", error_out)) {
        return false;
    }
    const DeviceFunctions& vk = device_->vk;
    return device_->run_commands([&](VkCommandBuffer cmd) {
        full_barrier(vk, cmd);
        const VkBufferCopy region{0, 0, bytes};
        vk.vkCmdCopyBuffer(cmd, src->vk_buffer(), dst->vk_buffer(), 1, &region);
    }, nullptr, error_out);
}

bool VulkanContext::fill_buffer_gpu(const std::shared_ptr<GpuBuffer>& dst,
                                    uint32_t value,
                                    std::string* error_out) const {
    if (!is_ready() || !dst) {
        if (error_out) *error_out = "Invalid fill_buffer_gpu arguments";
        return false;
    }
    if (!on_this_device(dst, "fill_buffer_gpu", error_out)) return false;
    const DeviceFunctions& vk = device_->vk;
    return device_->run_commands([&](VkCommandBuffer cmd) {
        full_barrier(vk, cmd);
        vk.vkCmdFillBuffer(cmd, dst->vk_buffer(), 0, VK_WHOLE_SIZE, value);
    }, nullptr, error_out);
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
        auto resident = std::dynamic_pointer_cast<GpuBuffer>(hl->gpu);
        if (!resident) {
            if (error_out) *error_out = "Invalid GpuBuffer handle for layer: " + layer_name;
            return nullptr;
        }
        if (resident->device() == device_) return resident;
        // Cooked on a previous device: bring the values back before uploading them to this one.
        if (!hl->has_cpu() && !ensure_layer_on_cpu(hf, layer_name, nullptr, error_out)) return nullptr;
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
    std::lock_guard<std::mutex> lock(mutex_);
    const DeviceFunctions& vk = device_->vk;
    VkDevice device = device_->device;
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
        if (cp.pipeline != VK_NULL_HANDLE) vk.vkDestroyPipeline(device, cp.pipeline, nullptr);
        if (cp.pipe_layout != VK_NULL_HANDLE) vk.vkDestroyPipelineLayout(device, cp.pipe_layout, nullptr);
        if (cp.ds_layout != VK_NULL_HANDLE) vk.vkDestroyDescriptorSetLayout(device, cp.ds_layout, nullptr);
        if (cp.shader != VK_NULL_HANDLE) vk.vkDestroyShaderModule(device, cp.shader, nullptr);
        return nullptr;
    };

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spirv.size() * sizeof(uint32_t);
    smci.pCode = spirv.data();
    if (vk.vkCreateShaderModule(device, &smci, nullptr, &cp.shader) != VK_SUCCESS) {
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
    if (vk.vkCreateDescriptorSetLayout(device, &dslci, nullptr, &cp.ds_layout) != VK_SUCCESS) {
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
    if (vk.vkCreatePipelineLayout(device, &plci, nullptr, &cp.pipe_layout) != VK_SUCCESS) {
        return fail("vkCreatePipelineLayout failed");
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = cp.shader;
    cpci.stage.pName = entry_point.c_str();
    cpci.layout = cp.pipe_layout;
    if (vk.vkCreateComputePipelines(device, device_->pipeline_cache, 1, &cpci, nullptr, &cp.pipeline) != VK_SUCCESS) {
        return fail("vkCreateComputePipelines failed");
    }

    auto [inserted, _] = pipeline_cache_.emplace(key, cp);
    return &inserted->second;
}

// Collects transfers and dispatches into command buffers. A command buffer is submitted when it holds
// `max_dispatches`, so the GPU never works on one submission for long.
class VulkanContext::Recorder {
public:
    Recorder(const VulkanContext& context, uint32_t max_dispatches) : context_(context), limit_(max_dispatches) {}
    ~Recorder() {
        if (pool_ != VK_NULL_HANDLE) vk().vkDestroyDescriptorPool(device(), pool_, nullptr);
    }
    Recorder(const Recorder&) = delete;
    Recorder& operator=(const Recorder&) = delete;

    bool reserve_sets(uint32_t sets, uint32_t buffers, std::string* error_out) {
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, buffers};
        const VkDescriptorPoolCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, sets, 1, &size};
        return context_.device_->check(vk().vkCreateDescriptorPool(device(), &ci, nullptr, &pool_),
                                       "vkCreateDescriptorPool", error_out);
    }

    bool bind(const CachedPipeline& pipeline, const std::vector<const GpuBuffer*>& buffers, VkDescriptorSet& set,
              std::string* error_out) {
        const VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool_, 1,
                                             &pipeline.ds_layout};
        if (!context_.device_->check(vk().vkAllocateDescriptorSets(device(), &ai, &set), "vkAllocateDescriptorSets",
                                     error_out)) {
            return false;
        }
        std::vector<VkDescriptorBufferInfo> infos(buffers.size());
        std::vector<VkWriteDescriptorSet> writes(buffers.size());
        for (std::size_t i = 0; i < buffers.size(); ++i) {
            infos[i] = {buffers[i]->vk_buffer(), 0, buffers[i]->byte_size()};
            writes[i] = {};
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vk().vkUpdateDescriptorSets(device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        return true;
    }

    void copy(const GpuBuffer& src, const GpuBuffer& dst, std::size_t bytes) {
        steps_.push_back([this, s = src.vk_buffer(), d = dst.vk_buffer(), bytes](VkCommandBuffer cmd) {
            const VkBufferCopy region{0, 0, bytes};
            vk().vkCmdCopyBuffer(cmd, s, d, 1, &region);
        });
    }

    void fill(const GpuBuffer& dst, uint32_t value) {
        steps_.push_back([this, d = dst.vk_buffer(), value](VkCommandBuffer cmd) {
            vk().vkCmdFillBuffer(cmd, d, 0, VK_WHOLE_SIZE, value);
        });
    }

    // `push_constants` must stay valid until the next flush().
    bool dispatch(const CachedPipeline& pipeline, VkDescriptorSet set, const void* push_constants, uint32_t push_size,
                  uint32_t gx, uint32_t gy, uint32_t gz, std::string* error_out) {
        steps_.push_back([=, this, &pipeline](VkCommandBuffer cmd) {
            vk().vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline);
            vk().vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipe_layout, 0, 1, &set, 0,
                                         nullptr);
            if (push_size > 0) {
                vk().vkCmdPushConstants(cmd, pipeline.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size,
                                        push_constants);
            }
            vk().vkCmdDispatch(cmd, gx, gy, gz);
        });
        return ++dispatches_ < limit_ || flush(error_out);
    }

    bool flush(std::string* error_out) {
        if (steps_.empty()) return true;
        double ms = 0.0;
        const bool ok = context_.device_->run_commands([&](VkCommandBuffer cmd) {
            for (const auto& step : steps_) {
                full_barrier(vk(), cmd);
                step(cmd);
            }
        }, &ms, error_out);
        gpu_ms += ms;
        steps_.clear();
        dispatches_ = 0;
        return ok;
    }

    double gpu_ms = 0.0;

private:
    const DeviceFunctions& vk() const { return context_.device_->vk; }
    VkDevice device() const { return context_.device_->device; }

    const VulkanContext& context_;
    uint32_t limit_;
    uint32_t dispatches_ = 0;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::vector<std::function<void(VkCommandBuffer)>> steps_;
};

namespace {

// Fewer iterations per submission above 4096 x 4096 cells.
uint32_t ping_pong_batch(uint32_t width, uint32_t height) {
    const uint64_t cells = std::max<uint64_t>(1u, static_cast<uint64_t>(width) * height);
    const uint64_t batch = VulkanContext::kPingPongBatch * (4096ull * 4096ull) / cells;
    return static_cast<uint32_t>(std::clamp<uint64_t>(batch, 1u, VulkanContext::kPingPongBatch));
}

} // namespace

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
    if (!is_ready() || spirv.empty() || buffers.empty()) {
        if (error_out) *error_out = "Invalid dispatch_compute_buffers arguments";
        return false;
    }
    std::vector<const GpuBuffer*> bound;
    for (const auto& b : buffers) {
        if (!on_this_device(b, "dispatch_compute_buffers", error_out)) return false;
        bound.push_back(b.get());
    }
    const uint32_t bcount = static_cast<uint32_t>(buffers.size());
    const uint32_t pc_size = static_cast<uint32_t>(push_constants ? push_constants_size : 0);
    const CachedPipeline* cp = get_or_create_pipeline(spirv, entry_point, bcount, pc_size, error_out);
    if (!cp) return false;

    Recorder recorder(*this, 1);
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (!recorder.reserve_sets(1, bcount, error_out) || !recorder.bind(*cp, bound, set, error_out) ||
        !recorder.dispatch(*cp, set, push_constants, pc_size, group_x, group_y, group_z, error_out)) {
        return false;
    }
    if (gpu_ms_out) *gpu_ms_out = recorder.gpu_ms;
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
    if (!is_ready() || spirv.empty() || !buf_a || !buf_b || iterations == 0) {
        if (error_out) *error_out = "Invalid dispatch_ping_pong_2d arguments";
        return false;
    }
    std::vector<const GpuBuffer*> forward{buf_a.get(), buf_b.get()};
    std::vector<const GpuBuffer*> backward{buf_b.get(), buf_a.get()};
    if (!on_this_device(buf_a, "dispatch_ping_pong_2d", error_out) ||
        !on_this_device(buf_b, "dispatch_ping_pong_2d", error_out)) {
        return false;
    }
    for (const auto& b : extra_buffers) {
        if (!on_this_device(b, "dispatch_ping_pong_2d", error_out)) return false;
        forward.push_back(b.get());
        backward.push_back(b.get());
    }

    const uint32_t bcount = static_cast<uint32_t>(forward.size());
    const uint32_t pc_size = static_cast<uint32_t>(push_constants ? push_constants_size : 0);
    const CachedPipeline* cp = get_or_create_pipeline(spirv, entry_point, bcount, pc_size, error_out);
    if (!cp) return false;

    Recorder recorder(*this, ping_pong_batch(width, height));
    VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    if (!recorder.reserve_sets(2, bcount * 2u, error_out) || !recorder.bind(*cp, forward, sets[0], error_out) ||
        !recorder.bind(*cp, backward, sets[1], error_out)) {
        return false;
    }
    const uint32_t gx = (width + 15u) / 16u;
    const uint32_t gy = (height + 15u) / 16u;
    for (uint32_t it = 0; it < iterations; ++it) {
        if (!recorder.dispatch(*cp, sets[it & 1u], push_constants, pc_size, gx, gy, 1u, error_out)) return false;
    }
    if (!recorder.flush(error_out)) return false;
    if (gpu_ms_out) *gpu_ms_out = recorder.gpu_ms;
    return true;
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
    const auto spirv = load_shader("terrain_height.comp.spv", error_out);
    if (!spirv) return false;

    const std::size_t bytes = static_cast<std::size_t>(params.width) * params.height * sizeof(float);
    out_height_gpu = create_device_buffer(bytes, error_out);
    if (!out_height_gpu) return false;

    const uint32_t gx = (params.width + 15u) / 16u;
    const uint32_t gy = (params.height + 15u) / 16u;
    return dispatch_compute_buffers(*spirv, "computeMain", gx, gy, 1u,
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
    if (!is_ready() || !in_height_gpu) {
        if (error_out) *error_out = "Invalid run_terrain_erosion_gpu_resident arguments";
        return false;
    }
    if (!on_this_device(in_height_gpu, "run_terrain_erosion_gpu_resident", error_out)) return false;

    const std::size_t bytes = static_cast<std::size_t>(width) * height * sizeof(float);
    auto current = create_device_buffer(bytes, error_out);
    auto other = create_device_buffer(bytes, error_out);
    auto flow = create_device_buffer(bytes, error_out);
    if (!current || !other || !flow) return false;

    const CachedPipeline* thermal = nullptr;
    const CachedPipeline* hydraulic = nullptr;
    ThermalErosionGpuParams tp{};
    HydraulicErosionGpuParams hp{};
    if (thermal_iterations > 0) {
        const auto spirv = load_shader("terrain_thermal_erosion.comp.spv", error_out);
        if (spirv) thermal = get_or_create_pipeline(*spirv, "computeMain", 3, sizeof(tp), error_out);
        if (!thermal) return false;
    }
    if (hydraulic_iterations > 0) {
        const auto spirv = load_shader("terrain_hydraulic_erosion.comp.spv", error_out);
        if (spirv) hydraulic = get_or_create_pipeline(*spirv, "computeMain", 3, sizeof(hp), error_out);
        if (!hydraulic) return false;
    }

    const uint32_t gx = (width + 15u) / 16u;
    const uint32_t gy = (height + 15u) / 16u;
    std::shared_ptr<GpuBuffer> state_a, state_b; // released after the recorder's last submission
    Recorder recorder(*this, ping_pong_batch(width, height));
    if (!recorder.reserve_sets(4, 12, error_out)) return false;
    recorder.copy(*in_height_gpu, *current, bytes);
    recorder.fill(*flow, 0u);

    if (thermal) {
        tp.width = width;
        tp.height = height;
        tp.cell_size = cell_size;
        tp.talus_tan = std::tan(talus_angle_deg * 3.14159265f / 180.0f);
        tp.rate = thermal_rate;
        VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
        if (!recorder.bind(*thermal, {current.get(), other.get(), flow.get()}, sets[0], error_out) ||
            !recorder.bind(*thermal, {other.get(), current.get(), flow.get()}, sets[1], error_out)) {
            return false;
        }
        for (uint32_t it = 0; it < thermal_iterations; ++it) {
            if (!recorder.dispatch(*thermal, sets[it & 1u], &tp, sizeof(tp), gx, gy, 1u, error_out)) return false;
        }
        if ((thermal_iterations & 1u) != 0u) std::swap(current, other);
    }

    HydraulicErosionGpuParams settle{};
    if (hydraulic) {
        hp.width = width;
        hp.height = height;
        hp.cell_size = cell_size;
        hp.rain_rate = rain_rate;
        hp.sediment_capacity = sediment_capacity;
        settle = hp;
        settle.settle = 1u;

        // The hydraulic state is three planes (bed height, water discharge, suspended sediment) so that
        // each pass can gather its neighbours' water and sediment from the previous pass.
        state_a = create_device_buffer(bytes * 3u, error_out);
        state_b = create_device_buffer(bytes * 3u, error_out);
        if (!state_a || !state_b) return false;
        recorder.fill(*state_a, 0u);
        recorder.fill(*state_b, 0u);
        recorder.copy(*current, *state_a, bytes);
        VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
        if (!recorder.bind(*hydraulic, {state_a.get(), state_b.get(), flow.get()}, sets[0], error_out) ||
            !recorder.bind(*hydraulic, {state_b.get(), state_a.get(), flow.get()}, sets[1], error_out)) {
            return false;
        }
        // The extra pass drops the sediment still in suspension so that no bed material is lost.
        for (uint32_t it = 0; it <= hydraulic_iterations; ++it) {
            const auto& params = it < hydraulic_iterations ? hp : settle;
            if (!recorder.dispatch(*hydraulic, sets[it & 1u], &params, sizeof(params), gx, gy, 1u, error_out)) {
                return false;
            }
        }
        // Hand back a plain width*height height buffer (plane 0 of the final state).
        recorder.copy((hydraulic_iterations & 1u) != 0u ? *state_a : *state_b, *current, bytes);
    }
    if (!recorder.flush(error_out)) return false;

    out_height_gpu = current;
    out_flow_gpu = flow;
    if (gpu_ms_out) *gpu_ms_out = recorder.gpu_ms;
    return true;
}

bool VulkanContext::run_terrain_masks_gpu_resident(const TerrainMasksGpuParams& params,
                                                   const std::shared_ptr<GpuBuffer>& in_height_gpu,
                                                   std::shared_ptr<GpuBuffer>& out_slope_gpu,
                                                   std::shared_ptr<GpuBuffer>& out_curvature_gpu,
                                                   double* gpu_ms_out,
                                                   std::string* error_out) const {
    const auto spirv = load_shader("terrain_masks.comp.spv", error_out);
    if (!spirv) return false;

    const std::size_t bytes = static_cast<std::size_t>(params.width) * params.height * sizeof(float);
    out_slope_gpu = create_device_buffer(bytes, error_out);
    out_curvature_gpu = create_device_buffer(bytes, error_out);
    if (!out_slope_gpu || !out_curvature_gpu) return false;

    const uint32_t gx = (params.width + 15u) / 16u;
    const uint32_t gy = (params.height + 15u) / 16u;
    return dispatch_compute_buffers(*spirv, "computeMain", gx, gy, 1u,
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
    const auto spirv = load_shader("heightfield_preview.comp.spv", error_out);
    if (!spirv) return false;

    const std::size_t out_bytes = static_cast<std::size_t>(params.width) * params.height * 4u;
    auto rgba_gpu = create_device_buffer(out_bytes, error_out);
    if (!rgba_gpu) return false;

    const uint32_t gx = (params.width + 15u) / 16u;
    const uint32_t gy = (params.height + 15u) / 16u;
    if (!dispatch_compute_buffers(*spirv, "computeMain", gx, gy, 1u,
                                  &params, sizeof(params), {primary_gpu, rgba_gpu}, gpu_ms_out, error_out)) {
        return false;
    }

    out_rgba8.resize(out_bytes);
    return download_buffer(rgba_gpu, out_rgba8.data(), out_bytes, pcie_download_bytes_out, error_out);
}

} // namespace sx::gpu
