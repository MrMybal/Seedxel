#pragma once

#include "sx/core/geometry.hpp"
#include "sx/gpu/gpu_device.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sx::gpu {

struct GpuDeviceInfo {
    bool available = false;
    std::string device_name;
    uint32_t api_version_major = 0;
    uint32_t api_version_minor = 0;
    uint32_t api_version_patch = 0;
    uint32_t vendor_id = 0;
    uint64_t device_local_vram_bytes = 0;
    uint32_t graphics_queue_family = 0;
    uint32_t compute_queue_family = 0;
    float timestamp_period_ns = 0.0f;
    bool shader_draw_parameters = false;       // instanced vertex shaders that use SV_InstanceID
    bool draw_indirect_first_instance = false; // indirect draws that start at a non-zero instance
    std::string init_error;
};

struct TerrainGpuParams {
    uint32_t width = 512;
    uint32_t height = 512;
    uint32_t seed = 1337;
    uint32_t octaves = 6;
    float frequency = 4.0f;
    float amplitude = 120.0f;
    float lacunarity = 2.0f;
    float gain = 0.5f;
    float ridge_weight = 0.35f;
    float warp_strength = 0.35f;
    float world_size = 1024.0f;
    float ref_world_size = 1024.0f;
    float origin_x = 0.0f;
    float origin_z = 0.0f;
    int32_t origin_cell_x = 0;   // integer lattice offset of column 0, in cells (tiled worlds)
    int32_t origin_cell_z = 0;
};

struct ThermalErosionGpuParams {
    uint32_t width = 512;
    uint32_t height = 512;
    float cell_size = 2.0f;
    float talus_tan = 0.7f; // tan(35 deg)
    float rate = 0.35f;
    uint32_t iteration = 0;
    float pad0 = 0.0f;
    float pad1 = 0.0f;
};

struct HydraulicErosionGpuParams {
    uint32_t width = 512;
    uint32_t height = 512;
    float cell_size = 2.0f;
    float rain_rate = 0.015f;
    float evaporation = 0.01f;       // fraction of routed water lost per cell travelled
    float sediment_capacity = 2.5f;
    float dissolve_rate = 0.18f;
    float deposit_rate = 0.18f;
    uint32_t settle = 0;             // 1 on the final pass: all suspended sediment is deposited
    uint32_t pad0 = 0;
};

struct TerrainMasksGpuParams {
    uint32_t width = 512;
    uint32_t height = 512;
    float cell_size = 2.0f;
    float min_height = 0.0f;
    float max_height = 120.0f;
    float pad0 = 0.0f;
    float pad1 = 0.0f;
    float pad2 = 0.0f;
};

struct PreviewGpuParams {
    uint32_t width = 512;
    uint32_t height = 512;
    float min_height = 0.0f;
    float max_height = 120.0f;
    float cell_size = 2.0f;
    float sun_azimuth = 0.75f;
    float sun_elevation = 0.65f;
    uint32_t viz_mode = 0; // 0=shaded, 1=height, 2=slope, 3=flow, 4=curvature
};

// Device-local VRAM storage buffer with RAII lifetime. It keeps its device alive.
class GpuBuffer final : public sx::IGpuBuffer {
public:
    GpuBuffer(std::shared_ptr<GpuDevice> device, VkBuffer buffer, VmaAllocation allocation, std::size_t bytes, uint64_t id);
    ~GpuBuffer() override;

    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;

    std::size_t byte_size() const override { return bytes_; }
    uint64_t handle_id() const override { return id_; }
    VkBuffer vk_buffer() const { return buffer_; }
    const std::shared_ptr<GpuDevice>& device() const { return device_; }

private:
    std::shared_ptr<GpuDevice> device_;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VmaAllocation allocation_ = nullptr;
    std::size_t bytes_ = 0;
    uint64_t id_ = 0;
};

// Headless-capable Vulkan 1.3 context with device-local VRAM HybridBuffer management,
// cached compute pipelines, and hardware GPU timestamp profiling.
class VulkanContext {
public:
    VulkanContext() = default;
    ~VulkanContext();

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    // Does nothing when the running device already has what is asked for. Otherwise (more extensions, lost
    // device) a new device is created; layers that live on the previous one are copied over when next used.
    bool init(const std::vector<const char*>& extra_instance_extensions = {},
              bool enable_swapchain_extension = false,
              std::string* error_out = nullptr);
    void shutdown();

    // False once the device is lost: operators then use their CPU path until init() is called again.
    bool is_ready() const { return device_ && !device_->lost(); }
    bool device_lost() const { return device_ && device_->lost(); }
    const GpuDeviceInfo& info() const { return info_; }

    // Shared owner of the Vulkan objects; null before init().
    const std::shared_ptr<GpuDevice>& shared_device() const { return device_; }
    VkInstance instance() const { return device_ ? device_->instance : VK_NULL_HANDLE; }
    VkPhysicalDevice physical_device() const { return device_ ? device_->physical_device : VK_NULL_HANDLE; }
    VkDevice device() const { return device_ ? device_->device : VK_NULL_HANDLE; }
    VkQueue graphics_queue() const { return device_ ? device_->queue : VK_NULL_HANDLE; }
    uint32_t graphics_queue_family() const { return device_ ? device_->queue_family : 0u; }
    VmaAllocator allocator() const { return device_ ? device_->allocator : nullptr; }

    // Precompiled shader of the shader directory, read from disk once.
    std::shared_ptr<const std::vector<uint32_t>> load_shader(const std::string& file_name,
                                                             std::string* error_out = nullptr) const;

    // Device-local VRAM buffer lifecycle + explicit PCIe staging transfers.
    std::shared_ptr<GpuBuffer> create_device_buffer(std::size_t bytes, std::string* error_out = nullptr) const;
    bool upload_buffer(const std::shared_ptr<GpuBuffer>& dst,
                       const void* src,
                       std::size_t bytes,
                       uint64_t* pcie_upload_bytes_out = nullptr,
                       std::string* error_out = nullptr) const;
    bool download_buffer(const std::shared_ptr<GpuBuffer>& src,
                         void* dst,
                         std::size_t bytes,
                         uint64_t* pcie_download_bytes_out = nullptr,
                         std::string* error_out = nullptr) const;
    bool copy_buffer_gpu(const std::shared_ptr<GpuBuffer>& src,
                         const std::shared_ptr<GpuBuffer>& dst,
                         std::size_t bytes,
                         std::string* error_out = nullptr) const;
    bool fill_buffer_gpu(const std::shared_ptr<GpuBuffer>& dst,
                         uint32_t value = 0,
                         std::string* error_out = nullptr) const;

    // Lazy CPU <-> GPU residency helpers for Heightfield layers (tracks PCIe bytes!).
    std::shared_ptr<GpuBuffer> ensure_layer_on_gpu(const Heightfield& hf,
                                                   const std::string& layer_name,
                                                   uint64_t* pcie_upload_bytes_out = nullptr,
                                                   std::string* error_out = nullptr) const;
    FloatColumnPtr ensure_layer_on_cpu(const Heightfield& hf,
                                       const std::string& layer_name,
                                       uint64_t* pcie_download_bytes_out = nullptr,
                                       std::string* error_out = nullptr) const;

    // Zero-PCIe compute dispatch over already GPU-resident device-local SSBOs (with cached pipelines & timestamps).
    bool dispatch_compute_buffers(const std::vector<uint32_t>& spirv,
                                  const std::string& entry_point,
                                  uint32_t group_x,
                                  uint32_t group_y,
                                  uint32_t group_z,
                                  const void* push_constants,
                                  std::size_t push_constants_size,
                                  const std::vector<std::shared_ptr<GpuBuffer>>& buffers,
                                  double* gpu_ms_out = nullptr,
                                  std::string* error_out = nullptr) const;

    // Multi-iteration ping-pong dispatch for iterative erosion / PDE solvers. Iterations are submitted in groups
    // of kPingPongBatch at most, so that a long solve cannot exceed the driver's watchdog on a slow GPU.
    static constexpr uint32_t kPingPongBatch = 32;
    bool dispatch_ping_pong_2d(const std::vector<uint32_t>& spirv,
                               const std::string& entry_point,
                               uint32_t width,
                               uint32_t height,
                               uint32_t iterations,
                               const void* push_constants,
                               std::size_t push_constants_size,
                               const std::shared_ptr<GpuBuffer>& buf_a,
                               const std::shared_ptr<GpuBuffer>& buf_b,
                               const std::vector<std::shared_ptr<GpuBuffer>>& extra_buffers,
                               double* gpu_ms_out = nullptr,
                               std::string* error_out = nullptr) const;

    // Convenience host-buffer wrapper (Phase 0 API compatibility).
    bool dispatch_compute_2d(const std::vector<uint32_t>& spirv,
                             const std::string& entry_point,
                             uint32_t width,
                             uint32_t height,
                             const void* push_constants,
                             std::size_t push_constants_size,
                             const void* input_data,
                             std::size_t input_bytes,
                             void* output_data,
                             std::size_t output_bytes,
                             double* gpu_ms_out = nullptr,
                             std::string* error_out = nullptr) const;

    // High-level GPU-resident terrain pipelines (0 PCIe copies between chained GPU nodes!).
    bool run_terrain_height_gpu_resident(const TerrainGpuParams& params,
                                         std::shared_ptr<GpuBuffer>& out_height_gpu,
                                         double* gpu_ms_out = nullptr,
                                         std::string* error_out = nullptr) const;

    bool run_terrain_erosion_gpu_resident(uint32_t width,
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
                                          double* gpu_ms_out = nullptr,
                                          std::string* error_out = nullptr) const;

    bool run_terrain_masks_gpu_resident(const TerrainMasksGpuParams& params,
                                        const std::shared_ptr<GpuBuffer>& in_height_gpu,
                                        std::shared_ptr<GpuBuffer>& out_slope_gpu,
                                        std::shared_ptr<GpuBuffer>& out_curvature_gpu,
                                        double* gpu_ms_out = nullptr,
                                        std::string* error_out = nullptr) const;

    bool run_heightfield_preview_gpu_resident(const PreviewGpuParams& params,
                                              const std::shared_ptr<GpuBuffer>& primary_gpu,
                                              std::vector<uint8_t>& out_rgba8,
                                              uint64_t* pcie_download_bytes_out = nullptr,
                                              double* gpu_ms_out = nullptr,
                                              std::string* error_out = nullptr) const;

private:
    struct CachedPipeline {
        VkShaderModule shader = VK_NULL_HANDLE;
        VkDescriptorSetLayout ds_layout = VK_NULL_HANDLE;
        VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
    };

    class Recorder;

    const CachedPipeline* get_or_create_pipeline(const std::vector<uint32_t>& spirv,
                                                 const std::string& entry_point,
                                                 uint32_t binding_count,
                                                 uint32_t push_constant_size,
                                                 std::string* error_out) const;
    void destroy_pipelines();
    bool on_this_device(const std::shared_ptr<GpuBuffer>& buffer, const char* what, std::string* error_out) const;

    GpuDeviceInfo info_;
    std::shared_ptr<GpuDevice> device_;
    std::vector<std::string> instance_extensions_;
    bool swapchain_enabled_ = false;

    mutable std::mutex mutex_; // pipeline_cache_ and shader_cache_
    mutable std::atomic<uint64_t> next_buffer_id_{1};
    mutable std::unordered_map<std::string, CachedPipeline> pipeline_cache_;
    mutable std::unordered_map<std::string, std::shared_ptr<const std::vector<uint32_t>>> shader_cache_;
};

} // namespace sx::gpu
