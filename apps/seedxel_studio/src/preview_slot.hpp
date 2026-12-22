#pragma once

#include "sx/gpu/gpu_device.hpp"

#include <imgui.h>
#include <imgui_impl_vulkan.h>

#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace sx::studio {

// An RGBA8 image shown by the interface. The renderer fills the hidden slot while the other one stays on screen.
struct PreviewSlot {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VkImageView view = VK_NULL_HANDLE;
    VkDescriptorSet descriptor = VK_NULL_HANDLE;
    uint32_t width = 0;
    uint32_t height = 0;

    // Interface thread, no frame in flight may use the slot.
    void destroy(gpu::GpuDevice& device) {
        if (descriptor != VK_NULL_HANDLE) {
            std::lock_guard volk(gpu::volk_mutex());
            ImGui_ImplVulkan_RemoveTexture(descriptor);
        }
        if (view != VK_NULL_HANDLE) device.vk.vkDestroyImageView(device.device, view, nullptr);
        if (image != VK_NULL_HANDLE) vmaDestroyImage(device.allocator, image, allocation);
        *this = {};
    }

    // Interface thread. Keeps the image when it already has this size.
    bool resize(gpu::GpuDevice& device, uint32_t w, uint32_t h, std::string* error) {
        if (image != VK_NULL_HANDLE && width == w && height == h) return true;
        if (image != VK_NULL_HANDLE) {
            std::lock_guard queue(device.queue_mutex());
            if (!device.check(device.vk.vkQueueWaitIdle(device.queue), "vkQueueWaitIdle", error)) return false;
        }
        destroy(device);

        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent = {w, h, 1};
        ici.mipLevels = ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = ici.format;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        bool ok = device.check(vmaCreateImage(device.allocator, &ici, &aci, &image, &allocation, nullptr), "preview image", error);
        vci.image = image;
        ok = ok && device.check(device.vk.vkCreateImageView(device.device, &vci, nullptr, &view), "preview view", error);
        if (!ok) {
            destroy(device);
            return false;
        }
        std::lock_guard volk(gpu::volk_mutex());
        descriptor = ImGui_ImplVulkan_AddTexture(view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        width = w;
        height = h;
        return descriptor != VK_NULL_HANDLE;
    }

    // Any thread. `rgba8` holds width x height pixels.
    bool upload(gpu::GpuDevice& device, const std::vector<uint8_t>& rgba8, std::string* error) const {
        if (image == VK_NULL_HANDLE || rgba8.size() != std::size_t{width} * height * 4u) {
            if (error) *error = "the picture does not have the size of the preview";
            return false;
        }
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = rgba8.size();
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO;
        aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VkBuffer staging = VK_NULL_HANDLE;
        VmaAllocation memory = nullptr;
        VmaAllocationInfo mapped{};
        if (!device.check(vmaCreateBuffer(device.allocator, &bci, &aci, &staging, &memory, &mapped), "preview staging buffer", error)) {
            return false;
        }
        std::memcpy(mapped.pMappedData, rgba8.data(), rgba8.size());
        vmaFlushAllocation(device.allocator, memory, 0, VK_WHOLE_SIZE);
        const bool ok = device.run_commands([&](VkCommandBuffer cmd) {
            VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = image;
            barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            // Waits for the frames that still show the previous content.
            device.vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                           nullptr, 0, nullptr, 1, &barrier);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {width, height, 1};
            device.vk.vkCmdCopyBufferToImage(cmd, staging, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            device.vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
                                           nullptr, 0, nullptr, 1, &barrier);
        }, nullptr, error);
        vmaDestroyBuffer(device.allocator, staging, memory);
        return ok;
    }
};

} // namespace sx::studio
