#pragma once

#include <volk.h>
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4100 4127 4189 4324 4505)
#endif
#include <vk_mem_alloc.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace sx::gpu {

// Device-level entry points used by Seedxel, resolved for one VkDevice. The volk globals hold a single
// device at a time and Cyveyl creates its own, so nothing that records or submits may go through them.
#define SX_VK_DEVICE_FUNCTIONS(X)   \
    X(vkAllocateCommandBuffers)     \
    X(vkAllocateDescriptorSets)     \
    X(vkBeginCommandBuffer)         \
    X(vkCmdBeginRenderPass)         \
    X(vkCmdBindDescriptorSets)      \
    X(vkCmdBindIndexBuffer)         \
    X(vkCmdBindPipeline)            \
    X(vkCmdBindVertexBuffers)       \
    X(vkCmdBlitImage)               \
    X(vkCmdCopyBuffer)              \
    X(vkCmdCopyBufferToImage)       \
    X(vkCmdCopyImageToBuffer)       \
    X(vkCmdDispatch)                \
    X(vkCmdDraw)                    \
    X(vkCmdDrawIndexed)             \
    X(vkCmdDrawIndexedIndirect)     \
    X(vkCmdEndRenderPass)           \
    X(vkCmdFillBuffer)              \
    X(vkCmdPipelineBarrier)         \
    X(vkCmdPushConstants)           \
    X(vkCmdResetQueryPool)          \
    X(vkCmdSetScissor)              \
    X(vkCmdSetViewport)             \
    X(vkCmdUpdateBuffer)            \
    X(vkCmdWriteTimestamp)          \
    X(vkCreateCommandPool)          \
    X(vkCreateComputePipelines)     \
    X(vkCreateDescriptorPool)       \
    X(vkCreateDescriptorSetLayout)  \
    X(vkCreateFence)                \
    X(vkCreateFramebuffer)          \
    X(vkCreateGraphicsPipelines)    \
    X(vkCreateImageView)            \
    X(vkCreatePipelineCache)        \
    X(vkCreatePipelineLayout)       \
    X(vkCreateQueryPool)            \
    X(vkCreateRenderPass)           \
    X(vkCreateSampler)              \
    X(vkCreateSemaphore)            \
    X(vkCreateShaderModule)         \
    X(vkDestroyCommandPool)         \
    X(vkDestroyDescriptorPool)      \
    X(vkDestroyDescriptorSetLayout) \
    X(vkDestroyDevice)              \
    X(vkDestroyFence)               \
    X(vkDestroyFramebuffer)         \
    X(vkDestroyImageView)           \
    X(vkDestroyPipeline)            \
    X(vkDestroyPipelineCache)       \
    X(vkDestroyPipelineLayout)      \
    X(vkDestroyQueryPool)           \
    X(vkDestroyRenderPass)          \
    X(vkDestroySampler)             \
    X(vkDestroySemaphore)           \
    X(vkDestroyShaderModule)        \
    X(vkDeviceWaitIdle)             \
    X(vkEndCommandBuffer)           \
    X(vkFreeCommandBuffers)         \
    X(vkGetDeviceQueue)             \
    X(vkGetFenceStatus)             \
    X(vkGetPipelineCacheData)       \
    X(vkGetQueryPoolResults)        \
    X(vkQueueSubmit)                \
    X(vkQueueWaitIdle)              \
    X(vkResetCommandBuffer)         \
    X(vkResetCommandPool)           \
    X(vkResetDescriptorPool)        \
    X(vkResetFences)                \
    X(vkUpdateDescriptorSets)       \
    X(vkWaitForFences)

struct DeviceFunctions {
#define SX_VK_DECLARE(name) PFN_##name name = nullptr;
    SX_VK_DEVICE_FUNCTIONS(SX_VK_DECLARE)
#undef SX_VK_DECLARE
};

const char* vk_result_name(VkResult result);

// Protects the volk globals. Cyveyl and Dear ImGui call Vulkan through them although they describe one device at a
// time: Cyveyl holds this lock while they point to its own device and restores them before releasing it. A user
// interface that renders on another thread must hold it around its Vulkan calls.
std::mutex& volk_mutex();

// Instance, device, queue and allocator behind a VulkanContext. Every GpuBuffer shares it, so a layer cooked
// before the context was shut down or re-created stays valid and can still be read back.
class GpuDevice {
public:
    GpuDevice() = default;
    ~GpuDevice();

    // Points the volk globals to this device; they move on to another live device when it is destroyed. The caller
    // holds volk_mutex().
    void publish();
    GpuDevice(const GpuDevice&) = delete;
    GpuDevice& operator=(const GpuDevice&) = delete;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VmaAllocator allocator = nullptr;
    VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties{};
    DeviceFunctions vk;

    // Records one command buffer, submits it and waits for it. Returns false and names the failing call
    // otherwise; a lost device is remembered (see lost()).
    bool run_commands(const std::function<void(VkCommandBuffer)>& record,
                      double* gpu_ms_out = nullptr,
                      std::string* error_out = nullptr);

    // Success test for any other Vulkan call on this device.
    bool check(VkResult result, const char* what, std::string* error_out);

    bool lost() const { return lost_.load(std::memory_order_acquire); }

    // VkQueue is externally synchronised: hold this around vkQueueSubmit, vkQueuePresentKHR and wait-idle calls.
    std::mutex& queue_mutex() { return queue_mutex_; }

    bool create_command_objects(std::string* error_out);
    void load_pipeline_cache();
    void save_pipeline_cache();

    // Objects created on this device by other libraries (viewport pipelines, targets). They are released
    // before the device, and hold no reference back to it.
    std::shared_ptr<void> attachment(const std::string& key) const;
    void set_attachment(const std::string& key, std::shared_ptr<void> object);
    void clear_attachments();

    PFN_vkDestroyInstance destroy_instance = nullptr;

private:
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkQueryPool timestamp_pool_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    std::size_t saved_cache_bytes_ = 0;
    std::mutex commands_mutex_;
    std::mutex queue_mutex_;
    std::atomic<bool> lost_{false};
    mutable std::mutex attachments_mutex_;
    std::unordered_map<std::string, std::shared_ptr<void>> attachments_;
};

} // namespace sx::gpu
