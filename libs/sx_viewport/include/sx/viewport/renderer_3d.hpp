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

struct Render3DOptions {
    uint32_t width = 1024;
    uint32_t height = 768;
    uint32_t mode = 0; // 0=Lit, 1=World Normals, 2=Depth
    bool auto_frame = true;
    bool enable_shadows = true;
    uint32_t shadow_map_size = 2048;
    uint32_t terrain_stride = 2;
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
    double gpu_ms = 0.0;
    Camera3D used_camera;
    std::string error;
};

// Headless-capable Vulkan 1.3 3D perspective renderer (used identically by CLI/MCP AI captures
// and interactively by Seedxel Studio's 3D Viewport!).
class Vulkan3DRenderer {
public:
    static Render3DStats render_scene_rgba8(const GeometryContainer& geo,
                                            const graph::EvalContext& ctx,
                                            const Render3DOptions& opts,
                                            std::vector<uint8_t>& out_rgba8);
};

} // namespace sx::viewport
