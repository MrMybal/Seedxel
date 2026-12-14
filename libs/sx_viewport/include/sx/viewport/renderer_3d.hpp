#pragma once

#include "sx/core/geometry.hpp"
#include "sx/gpu/vulkan_context.hpp"
#include "sx/graph/graph.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace sx::viewport {

struct Camera3D {
    Vec3f target{512.0f, 50.0f, 512.0f};
    float distance = 650.0f;
    float yaw_rad = 0.65f;
    float pitch_rad = 0.52f; // Radians above horizon
    float fov_deg = 45.0f;
    float near_plane = 1.0f;
    float far_plane = 8000.0f;

    Vec3f eye_position() const;
    void frame_bounds(const Bounds3f& bounds);
};

enum class RenderBackend : uint32_t {
    Auto = 0,         // Uses Cyveyl 2.4.0 when available, falls back to Seedxel Native Vulkan
    NativeVulkan = 1, // Built-in lightweight Vulkan 1.3 + Slang forward renderer
    Cyveyl = 2,       // Read-only Cyveyl 2.4.0 AAA Vulkan/OpenPBR/VisibilityBuffer/RT engine
};

enum class CyveylMode : uint32_t {
    RasterPure = 0,        // Clustered Visibility Buffer + OpenPBR + 4-Cascade CSM + GTAO + AgX
    RasterForward = 1,     // Forward+ tiled lighting + MSAA
    Hybrid = 2,            // Visibility Buffer + Ray-Traced Shadows/Reflections/DDGI
    PathTraceRealtime = 3, // Wavefront + ReSTIR DI/GI + SVGF real-time path tracing
    PathTraceOffline = 4,  // Progressive multi-SPP ground-truth path tracing
};

struct Render3DOptions {
    uint32_t width = 1024;
    uint32_t height = 768;
    uint32_t mode = 0; // 0=Lit, 1=World Normals, 2=Depth
    bool auto_frame = true;
    bool enable_shadows = true;
    uint32_t shadow_map_size = 3072;
    uint32_t terrain_stride = 1;
    float distance_scale = 1.0f;
    float target_y_bias = 0.0f;
    uint32_t time_of_day = 0;  // 0=Day, 1=Sunset/GoldenHour, 2=NightCity
    float rain_wetness = 0.0f; // 0..1 wet asphalt puddles & reflections
    RenderBackend backend = RenderBackend::Auto;
    CyveylMode cyveyl_mode = CyveylMode::RasterPure;
    uint32_t pathtrace_spp = 8; // Progressive samples when cyveyl_mode == PathTraceOffline
    bool enable_volumetric_fog = false;
    bool enable_volumetric_clouds = false;
    bool enable_ddgi = false;
    Camera3D camera;
};

struct Render3DStats {
    bool ok = false;
    uint32_t width = 0;
    uint32_t height = 0;
    std::size_t vertices = 0;
    std::size_t triangles = 0;
    std::size_t instances_submitted = 0;
    std::size_t instances_visible = 0;
    bool used_shadows = false;
    bool used_indirect_instancing = false;
    bool used_cyveyl = false;
    bool used_ray_tracing = false;
    bool cache_hit = false;
    uint32_t bound_pbr_textures = 0;
    std::size_t cyprisme_meshlets = 0;
    std::string backend_name;
    std::string cyveyl_mode_name;
    double gpu_ms = 0.0;
    Camera3D used_camera;
    std::string error;
};

// Headless-capable Vulkan 1.3 3D perspective renderer powered by Cyveyl 2.4.0 (OpenPBR,
// Cyprisme Visibility Buffer, Hybrid & Path Tracing) with native Vulkan 1.3 fallback.
class Vulkan3DRenderer {
public:
    static bool is_cyveyl_available();
    static void shutdown_backends();

    static Render3DStats render_scene_rgba8(const GeometryContainer& geo,
                                            const graph::EvalContext& ctx,
                                            const Render3DOptions& opts,
                                            std::vector<uint8_t>& out_rgba8);

    // Exports the complete high-detail AAA 3D procedural scene (terrain, 3D roads, intersections,
    // bridges, L-towers, balconies, roofs, streetlamps, vehicles, plaza fountain) to a GLB file!
    static bool export_scene_glb(const GeometryContainer& geo,
                                 const graph::EvalContext& ctx,
                                 const std::string& glb_path,
                                 uint32_t terrain_stride = 2,
                                 std::size_t* out_vertices = nullptr,
                                 std::size_t* out_triangles = nullptr,
                                 std::string* out_error = nullptr);
};

} // namespace sx::viewport
