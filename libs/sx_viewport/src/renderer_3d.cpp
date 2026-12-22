#include "sx/viewport/renderer_3d.hpp"
#include "viewport_internal.hpp"

#include <algorithm>
#include <cmath>

namespace sx::viewport {

namespace {

Camera3D resolve_camera(const Render3DOptions& opts, const Bounds3f& bounds) {
    Camera3D cam = opts.camera;
    if (opts.auto_frame) {
        cam.frame_bounds(bounds);
        cam.distance *= std::clamp(opts.distance_scale, 0.08f, 4.0f);
        cam.target.y += opts.target_y_bias;
    }
    return cam;
}

detail::SceneBuildOptions scene_options(const Render3DOptions& opts) {
    detail::SceneBuildOptions scene;
    scene.terrain_stride = opts.terrain_stride;
    scene.section_height_m = opts.section_height_m;
    return scene;
}

} // namespace

Vec3f Camera3D::eye_position() const {
    const float cp = std::cos(pitch_rad);
    const float sp = std::sin(pitch_rad);
    return {
        target.x + distance * cp * std::sin(yaw_rad),
        target.y + distance * sp,
        target.z + distance * cp * std::cos(yaw_rad),
    };
}

void Camera3D::frame_bounds(const Bounds3f& bounds) {
    if (!bounds.valid) return;
    target = (bounds.min_pt + bounds.max_pt) * 0.5f;
    const Vec3f ext = bounds.max_pt - bounds.min_pt;
    const float diag = std::sqrt(ext.x * ext.x + ext.y * ext.y + ext.z * ext.z);
    distance = std::max(15.0f, diag * 0.62f);
    near_plane = std::max(0.2f, distance * 0.004f);
    far_plane = std::max(1000.0f, distance * 8.0f);
}

bool Vulkan3DRenderer::is_cyveyl_available() {
    return detail::cyveyl_compiled_in();
}

void Vulkan3DRenderer::shutdown_backends() {
    detail::clear_scene_mesh_cache();
    detail::shutdown_cyveyl_runtime();
}

Render3DStats Vulkan3DRenderer::render_scene_rgba8(const GeometryContainer& geo,
                                                   const graph::EvalContext& ctx,
                                                   const Render3DOptions& opts,
                                                   std::vector<uint8_t>& out_rgba8) {
    const bool native_ready = ctx.gpu && ctx.gpu->is_ready();
    const bool use_cyveyl = opts.backend == RenderBackend::Cyveyl ||
                            (opts.backend == RenderBackend::Auto && detail::cyveyl_compiled_in());

    bool scene_hit = false;
    const auto scene = detail::acquire_scene_mesh(geo, ctx, scene_options(opts), &scene_hit);
    if (scene->empty()) {
        Render3DStats stats;
        stats.width = opts.width;
        stats.height = opts.height;
        stats.error = "Scene contains no 3D renderable geometry";
        return stats;
    }
    const Camera3D cam = resolve_camera(opts, scene->bounds);

    Render3DStats stats;
    if (use_cyveyl) {
        stats = detail::render_scene_cyveyl_rgba8(*scene, cam, opts, out_rgba8);
        // Auto falls back to the native renderer when Cyveyl cannot run on this machine.
        if (!stats.ok && opts.backend == RenderBackend::Auto && native_ready) {
            stats = detail::render_scene_native(scene, ctx, cam, opts, &out_rgba8, VK_NULL_HANDLE);
        }
    } else {
        stats = detail::render_scene_native(scene, ctx, cam, opts, &out_rgba8, VK_NULL_HANDLE);
    }
    stats.scene_cache_hit = scene_hit;
    return stats;
}

Render3DStats Vulkan3DRenderer::render_scene_to_image(const GeometryContainer& geo,
                                                      const graph::EvalContext& ctx,
                                                      const Render3DOptions& opts,
                                                      VkImage image) {
    bool scene_hit = false;
    const auto scene = detail::acquire_scene_mesh(geo, ctx, scene_options(opts), &scene_hit);
    if (scene->empty()) {
        Render3DStats stats;
        stats.width = opts.width;
        stats.height = opts.height;
        stats.error = "Scene contains no 3D renderable geometry";
        return stats;
    }
    Render3DStats stats = detail::render_scene_native(scene, ctx, resolve_camera(opts, scene->bounds), opts, nullptr, image);
    stats.scene_cache_hit = scene_hit;
    return stats;
}

std::optional<float> Vulkan3DRenderer::section_base(const GeometryContainer& geo) {
    std::optional<float> ground;
    if (!geo.city) return ground;
    for (const auto& b : geo.city->buildings) {
        if (!b.is_destroyed) ground = ground ? std::min(*ground, b.center.y) : b.center.y;
    }
    return ground;
}

bool Vulkan3DRenderer::export_scene_glb(const GeometryContainer& geo,
                                        const graph::EvalContext& ctx,
                                        const std::string& glb_path,
                                        uint32_t terrain_stride,
                                        std::size_t* out_vertices,
                                        std::size_t* out_triangles,
                                        std::string* out_error) {
    detail::SceneBuildOptions options;
    options.terrain_stride = terrain_stride;
    return detail::write_scene_glb(*detail::acquire_scene_mesh(geo, ctx, options), glb_path, out_vertices, out_triangles, out_error);
}

} // namespace sx::viewport
