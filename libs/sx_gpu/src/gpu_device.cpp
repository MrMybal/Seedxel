#include "sx/gpu/gpu_device.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <vector>

namespace sx::gpu {

namespace {

std::filesystem::path pipeline_cache_path(const VkPhysicalDeviceProperties& props) {
    char name[96];
    std::snprintf(name, sizeof(name), "pipelines_%08x_%08x_%08x.bin", props.vendorID, props.deviceID,
                  props.driverVersion);
    std::error_code ec;
    const auto temp = std::filesystem::temp_directory_path(ec);
    return ec ? std::filesystem::path{} : temp / "seedxel_slang_cache" / name;
}

} // namespace

std::mutex& volk_mutex() {
    // Never destroyed: a device may outlive the static objects of this library.
    static auto* const mutex = new std::mutex;
    return *mutex;
}

const char* vk_result_name(VkResult result) {
    switch (result) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_NOT_READY: return "VK_NOT_READY";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
    case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
    case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
    case VK_ERROR_SURFACE_LOST_KHR: return "VK_ERROR_SURFACE_LOST_KHR";
    case VK_ERROR_OUT_OF_DATE_KHR: return "VK_ERROR_OUT_OF_DATE_KHR";
    case VK_SUBOPTIMAL_KHR: return "VK_SUBOPTIMAL_KHR";
    default: return "VkResult error";
    }
}

namespace {
// Guarded by volk_mutex(), and never destroyed for the same reason.
std::vector<GpuDevice*>& live_devices() {
    static auto* const devices = new std::vector<GpuDevice*>;
    return *devices;
}
} // namespace

GpuDevice::~GpuDevice() {
    if (device != VK_NULL_HANDLE) {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            vk.vkDeviceWaitIdle(device);
        }
        clear_attachments();
        save_pipeline_cache();
        if (pipeline_cache != VK_NULL_HANDLE) vk.vkDestroyPipelineCache(device, pipeline_cache, nullptr);
        if (fence_ != VK_NULL_HANDLE) vk.vkDestroyFence(device, fence_, nullptr);
        if (timestamp_pool_ != VK_NULL_HANDLE) vk.vkDestroyQueryPool(device, timestamp_pool_, nullptr);
        if (command_pool_ != VK_NULL_HANDLE) vk.vkDestroyCommandPool(device, command_pool_, nullptr);
        if (allocator) vmaDestroyAllocator(allocator);
        vk.vkDestroyDevice(device, nullptr);
    }
    if (instance != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(volk_mutex());
        auto& live = live_devices();
        std::erase(live, this);
        if (volkGetLoadedInstance() == instance) {
            // Without a successor the null instance empties the globals instead of leaving them on a dead one.
            volkLoadInstance(live.empty() ? VK_NULL_HANDLE : live.back()->instance);
            if (!live.empty()) volkLoadDevice(live.back()->device);
        }
        if (destroy_instance) destroy_instance(instance, nullptr);
    }
}

void GpuDevice::publish() {
    volkLoadInstance(instance);
    volkLoadDevice(device);
    live_devices().push_back(this);
}

bool GpuDevice::check(VkResult result, const char* what, std::string* error_out) {
    if (result == VK_SUCCESS) return true;
    if (result == VK_ERROR_DEVICE_LOST) lost_.store(true, std::memory_order_release);
    if (error_out) {
        *error_out = std::string(what) + " failed: " + vk_result_name(result);
        if (result == VK_ERROR_DEVICE_LOST) {
            *error_out += " (the GPU driver was reset or stopped responding; the GPU must be initialised again)";
        }
    }
    return false;
}

bool GpuDevice::create_command_objects(std::string* error_out) {
    VkCommandPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool_ci.queueFamilyIndex = queue_family;
    if (!check(vk.vkCreateCommandPool(device, &pool_ci, nullptr, &command_pool_), "vkCreateCommandPool", error_out)) {
        return false;
    }
    const VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    if (!check(vk.vkCreateFence(device, &fci, nullptr, &fence_), "vkCreateFence", error_out)) return false;

    // Timestamps only feed the profiler: the context works without them.
    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    if (vk.vkCreateQueryPool(device, &qpci, nullptr, &timestamp_pool_) != VK_SUCCESS) timestamp_pool_ = VK_NULL_HANDLE;
    return true;
}

bool GpuDevice::run_commands(const std::function<void(VkCommandBuffer)>& record,
                             double* gpu_ms_out,
                             std::string* error_out) {
    std::lock_guard<std::mutex> commands_lock(commands_mutex_);
    if (lost()) return check(VK_ERROR_DEVICE_LOST, "GPU submission", error_out);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    const VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, command_pool_,
                                           VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    if (!check(vk.vkAllocateCommandBuffers(device, &cbai, &cmd), "vkAllocateCommandBuffers", error_out)) return false;

    const auto finish = [&](bool ok) {
        vk.vkFreeCommandBuffers(device, command_pool_, 1, &cmd);
        return ok;
    };
    const VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                      VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    if (!check(vk.vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer", error_out)) return finish(false);

    const bool timed = gpu_ms_out && timestamp_pool_ != VK_NULL_HANDLE && properties.limits.timestampPeriod > 0.0f;
    if (timed) {
        vk.vkCmdResetQueryPool(cmd, timestamp_pool_, 0, 2);
        vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timestamp_pool_, 0);
    }
    record(cmd);
    if (timed) vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestamp_pool_, 1);
    if (!check(vk.vkEndCommandBuffer(cmd), "vkEndCommandBuffer", error_out)) return finish(false);

    if (!check(vk.vkResetFences(device, 1, &fence_), "vkResetFences", error_out)) return finish(false);
    const VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    VkResult submitted = VK_SUCCESS;
    {
        std::lock_guard<std::mutex> queue_lock(queue_mutex_);
        submitted = vk.vkQueueSubmit(queue, 1, &si, fence_);
    }
    if (!check(submitted, "vkQueueSubmit", error_out)) return finish(false);
    if (!check(vk.vkWaitForFences(device, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences", error_out)) {
        return finish(false);
    }

    if (gpu_ms_out) *gpu_ms_out = 0.0;
    if (timed) {
        uint64_t ts[2] = {0, 0};
        if (vk.vkGetQueryPoolResults(device, timestamp_pool_, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                     VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
            ts[1] >= ts[0]) {
            *gpu_ms_out = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(properties.limits.timestampPeriod) * 1e-6;
        }
    }
    return finish(true);
}

void GpuDevice::load_pipeline_cache() {
    std::vector<char> bytes;
    const VkPhysicalDeviceProperties& props = properties;
    const auto path = pipeline_cache_path(props);
    if (!path.empty()) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        const auto size = in ? static_cast<std::streamoff>(in.tellg()) : std::streamoff{0};
        if (size > static_cast<std::streamoff>(sizeof(VkPipelineCacheHeaderVersionOne))) {
            bytes.resize(static_cast<std::size_t>(size));
            in.seekg(0);
            VkPipelineCacheHeaderVersionOne header{};
            if (in.read(bytes.data(), size)) std::memcpy(&header, bytes.data(), sizeof(header));
            if (header.vendorID != props.vendorID || header.deviceID != props.deviceID ||
                std::memcmp(header.pipelineCacheUUID, props.pipelineCacheUUID, VK_UUID_SIZE) != 0) {
                bytes.clear();
            }
        }
    }
    VkPipelineCacheCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    ci.initialDataSize = bytes.size();
    ci.pInitialData = bytes.empty() ? nullptr : bytes.data();
    if (vk.vkCreatePipelineCache(device, &ci, nullptr, &pipeline_cache) != VK_SUCCESS) {
        ci.initialDataSize = 0;
        ci.pInitialData = nullptr;
        if (vk.vkCreatePipelineCache(device, &ci, nullptr, &pipeline_cache) != VK_SUCCESS) {
            pipeline_cache = VK_NULL_HANDLE;
        }
    }
    saved_cache_bytes_ = bytes.size();
}

void GpuDevice::save_pipeline_cache() {
    if (pipeline_cache == VK_NULL_HANDLE || lost()) return;
    std::size_t size = 0;
    if (vk.vkGetPipelineCacheData(device, pipeline_cache, &size, nullptr) != VK_SUCCESS || size <= saved_cache_bytes_) {
        return;
    }
    std::vector<char> bytes(size);
    if (vk.vkGetPipelineCacheData(device, pipeline_cache, &size, bytes.data()) != VK_SUCCESS) return;
    const VkPhysicalDeviceProperties& props = properties;
    const auto path = pipeline_cache_path(props);
    if (path.empty()) return;

    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    auto temporary = path;
    temporary += "." + std::to_string(reinterpret_cast<std::uintptr_t>(this)) + ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(size));
        if (!out.flush()) {
            out.close();
            std::filesystem::remove(temporary, ec);
            return;
        }
    }
    std::filesystem::rename(temporary, path, ec);
    if (ec) std::filesystem::remove(temporary, ec);
    else saved_cache_bytes_ = size;
}

std::shared_ptr<void> GpuDevice::attachment(const std::string& key) const {
    std::lock_guard<std::mutex> lock(attachments_mutex_);
    const auto it = attachments_.find(key);
    return it == attachments_.end() ? nullptr : it->second;
}

void GpuDevice::set_attachment(const std::string& key, std::shared_ptr<void> object) {
    std::lock_guard<std::mutex> lock(attachments_mutex_);
    attachments_[key] = std::move(object);
}

void GpuDevice::clear_attachments() {
    std::unordered_map<std::string, std::shared_ptr<void>> released;
    {
        std::lock_guard<std::mutex> lock(attachments_mutex_);
        released.swap(attachments_);
    }
}

} // namespace sx::gpu
