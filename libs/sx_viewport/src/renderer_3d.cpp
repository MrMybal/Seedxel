#include "sx/viewport/renderer_3d.hpp"
#include "sx/gpu/slang_compiler.hpp"
#include "sx/io/exchange.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>

namespace sx::viewport {

namespace {

struct Vertex3D {
    float px, py, pz;
    float nx, ny, nz;
    float r, g, b;
};

struct alignas(16) InstanceData {
    float px, py, pz, scale;
    float r, g, b, yaw;
};

struct Mat4 {
    float m[16]{}; // Column-major for Vulkan/Slang
};

struct alignas(16) SceneUniforms {
    Mat4 view_proj;
    Mat4 light_view_proj;
    float sun_and_mode[4];
    float cam_and_fog[4];
    float shadow_params[4]; // x=enabled, y=bias, z=texelSize, w=strength
};

struct alignas(16) CullUniforms {
    float planes[6][4];
    float cam_pos_and_max[4];
    uint32_t total_instances;
    uint32_t mesh_index_count;
    float bounding_radius;
    uint32_t pad0;
};

Mat4 mat4_mul(const Mat4& a, const Mat4& b) {
    Mat4 o{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            o.m[col * 4 + row] =
                a.m[0 * 4 + row] * b.m[col * 4 + 0] +
                a.m[1 * 4 + row] * b.m[col * 4 + 1] +
                a.m[2 * 4 + row] * b.m[col * 4 + 2] +
                a.m[3 * 4 + row] * b.m[col * 4 + 3];
        }
    }
    return o;
}

Vec3f cross3(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

float dot3(const Vec3f& a, const Vec3f& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Mat4 look_at(const Vec3f& eye, const Vec3f& target, const Vec3f& up) {
    const Vec3f f = normalize(target - eye);
    const Vec3f s = normalize(cross3(f, up));
    const Vec3f u = cross3(s, f);

    Mat4 r{};
    r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -dot3(s, eye);
    r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -dot3(u, eye);
    r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] =  dot3(f, eye);
    r.m[3] = 0.0f; r.m[7] = 0.0f; r.m[11] = 0.0f; r.m[15] = 1.0f;
    return r;
}

Mat4 perspective_vulkan(float fov_deg, float aspect, float zn, float zf) {
    const float rad = fov_deg * 3.14159265f / 180.0f;
    const float f = 1.0f / std::tan(rad * 0.5f);
    Mat4 r{};
    r.m[0] = f / std::max(0.01f, aspect);
    r.m[5] = -f; // Flip Y for Vulkan clip space
    r.m[10] = zf / (zn - zf);
    r.m[11] = -1.0f;
    r.m[14] = (zf * zn) / (zn - zf);
    return r;
}

// Orthographic projection in Vulkan [0, 1] Z range with Y flipped matching clip space
Mat4 ortho_vulkan(float l, float r_val, float b, float t, float zn, float zf) {
    Mat4 o{};
    o.m[0]  = 2.0f / (r_val - l);
    o.m[5]  = -2.0f / (t - b);
    o.m[10] = -1.0f / (zf - zn);
    o.m[12] = -(r_val + l) / (r_val - l);
    o.m[13] = (t + b) / (t - b);
    o.m[14] = -zn / (zf - zn);
    o.m[15] = 1.0f;
    return o;
}

// Extract 6 inward-pointing frustum planes from column-major Vulkan VP matrix (Z in [0, 1])
void extract_frustum_planes(const Mat4& vp, float out_planes[6][4]) {
    auto row = [&](int r) -> std::array<float, 4> {
        return {vp.m[0 * 4 + r], vp.m[1 * 4 + r], vp.m[2 * 4 + r], vp.m[3 * 4 + r]};
    };
    const auto r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
    float raw[6][4] = {
        {r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]}, // Left
        {r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]}, // Right
        {r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]}, // Bottom
        {r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]}, // Top
        {r2[0],         r2[1],         r2[2],         r2[3]},         // Near (z >= 0)
        {r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]}, // Far (z <= w)
    };
    for (int i = 0; i < 6; ++i) {
        const float len = std::sqrt(raw[i][0] * raw[i][0] + raw[i][1] * raw[i][1] + raw[i][2] * raw[i][2]);
        const float inv = (len > 1e-6f) ? (1.0f / len) : 1.0f;
        for (int k = 0; k < 4; ++k) out_planes[i][k] = raw[i][k] * inv;
    }
}

Vec3f terrain_color(float norm_h, float max_h, float ny, float road_mask, float water_mask, float snow_mask) {
    if (water_mask > 0.35f) {
        const float deep = std::clamp((water_mask - 0.35f) * 1.6f, 0.0f, 1.0f);
        return {0.06f + 0.08f * (1.0f - deep), 0.28f + 0.14f * (1.0f - deep), 0.48f + 0.16f * deep}; // Deep alpine water
    }
    if (road_mask > 0.42f) {
        return {0.14f, 0.15f, 0.18f}; // Crisp dark paved asphalt
    }
    auto lerp3 = [](const Vec3f& a, const Vec3f& b, float t) -> Vec3f {
        return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
    };
    const Vec3f grass{0.20f, 0.38f, 0.16f};
    const Vec3f meadow{0.34f, 0.42f, 0.21f};
    const Vec3f rock{0.42f, 0.39f, 0.36f};
    const Vec3f snow{0.88f, 0.91f, 0.96f};

    Vec3f c = norm_h < 0.55f ? lerp3(grass, meadow, norm_h / 0.55f)
                             : lerp3(meadow, rock, (norm_h - 0.55f) / 0.45f);
    if (max_h > 95.0f && norm_h > 0.84f) {
        c = lerp3(c, snow, (norm_h - 0.84f) / 0.16f);
    }
    const float cliff = std::clamp((0.86f - ny) * 3.8f, 0.0f, 1.0f);
    c = lerp3(c, rock, cliff);
    if (snow_mask > 0.05f) {
        c = lerp3(c, snow, std::clamp(snow_mask, 0.0f, 0.95f));
    }
    return c;
}

void append_box_colored(std::vector<Vertex3D>& verts,
                        std::vector<uint32_t>& inds,
                        const Vec3f& center,
                        float yaw_rad,
                        float sx,
                        float sy,
                        float sz,
                        const Vec3f& col) {
    const float hx = sx * 0.5f, hy = sy * 0.5f, hz = sz * 0.5f;
    const float c = std::cos(yaw_rad), s = std::sin(yaw_rad);
    auto xp = [&](float x, float y, float z) -> Vec3f {
        return {center.x + x * c - z * s, center.y + y, center.z + x * s + z * c};
    };
    auto xd = [&](float x, float y, float z) -> Vec3f {
        return {x * c - z * s, y, x * s + z * c};
    };
    struct Face { Vec3f n; Vec3f v[4]; };
    const Face faces[6] = {
        {{0, 0, 1},  {{-hx, -hy, hz}, {hx, -hy, hz}, {hx, hy, hz}, {-hx, hy, hz}}},
        {{0, 0, -1}, {{hx, -hy, -hz}, {-hx, -hy, -hz}, {-hx, hy, -hz}, {hx, hy, -hz}}},
        {{1, 0, 0},  {{hx, -hy, hz}, {hx, -hy, -hz}, {hx, hy, -hz}, {hx, hy, hz}}},
        {{-1, 0, 0}, {{-hx, -hy, -hz}, {-hx, -hy, hz}, {-hx, hy, hz}, {-hx, hy, -hz}}},
        {{0, 1, 0},  {{-hx, hy, hz}, {hx, hy, hz}, {hx, hy, -hz}, {-hx, hy, -hz}}},
        {{0, -1, 0}, {{-hx, -hy, -hz}, {hx, -hy, -hz}, {hx, -hy, hz}, {-hx, -hy, hz}}},
    };
    for (const auto& f : faces) {
        const uint32_t base = static_cast<uint32_t>(verts.size());
        const Vec3f wn = xd(f.n.x, f.n.y, f.n.z);
        for (int k = 0; k < 4; ++k) {
            const Vec3f wp = xp(f.v[k].x, f.v[k].y, f.v[k].z);
            verts.push_back({wp.x, wp.y, wp.z, wn.x, wn.y, wn.z, col.x, col.y, col.z});
        }
        inds.push_back(base + 0); inds.push_back(base + 1); inds.push_back(base + 2);
        inds.push_back(base + 0); inds.push_back(base + 2); inds.push_back(base + 3);
    }
}

// Reusable 3D foliage prototype mesh (trunk + 2-tier layered pine crown) rendered via GPU indirect instancing
void build_tree_prototype_mesh(std::vector<Vertex3D>& verts, std::vector<uint32_t>& inds) {
    // Trunk
    append_box_colored(verts, inds, {0.0f, 1.4f, 0.0f}, 0.0f, 0.8f, 2.8f, 0.8f, {0.42f, 0.28f, 0.18f});

    auto add_cone_tier = [&](float y_base, float y_top, float rad, const Vec3f& base_col, const Vec3f& tip_col) {
        constexpr int kSides = 6;
        const Vec3f apex{0.0f, y_top, 0.0f};
        for (int i = 0; i < kSides; ++i) {
            const float a0 = static_cast<float>(i) * 6.2831853f / static_cast<float>(kSides);
            const float a1 = static_cast<float>(i + 1) * 6.2831853f / static_cast<float>(kSides);
            const Vec3f p0{std::cos(a0) * rad, y_base, std::sin(a0) * rad};
            const Vec3f p1{std::cos(a1) * rad, y_base, std::sin(a1) * rad};
            const Vec3f n = normalize(cross3(p1 - p0, apex - p0));
            const uint32_t base = static_cast<uint32_t>(verts.size());
            verts.push_back({p0.x, p0.y, p0.z, n.x, n.y, n.z, base_col.x, base_col.y, base_col.z});
            verts.push_back({p1.x, p1.y, p1.z, n.x, n.y, n.z, base_col.x, base_col.y, base_col.z});
            verts.push_back({apex.x, apex.y, apex.z, n.x, n.y, n.z, tip_col.x, tip_col.y, tip_col.z});
            inds.push_back(base); inds.push_back(base + 1); inds.push_back(base + 2);
        }
    };
    add_cone_tier(2.2f, 7.8f, 3.0f, {0.82f, 0.86f, 0.82f}, {1.0f, 1.0f, 1.0f});
    add_cone_tier(5.2f, 11.2f, 2.2f, {0.88f, 0.92f, 0.88f}, {1.0f, 1.0f, 1.0f});
}

void build_scene_geometry(const GeometryContainer& geo,
                          const graph::EvalContext& ctx,
                          uint32_t terrain_stride,
                          std::vector<Vertex3D>& verts,
                          std::vector<uint32_t>& inds,
                          std::vector<InstanceData>& gpu_instances,
                          Bounds3f& out_bounds) {
    // 1. Heightfield terrain mesh (colored by elevation + cliff rock + road asphalt)
    if (geo.heightfield && !geo.heightfield->empty()) {
        const auto& hf = *geo.heightfield;
        if (auto hcol = graph::resolve_heightfield_cpu(hf, "height", ctx)) {
            auto road_mask = hf.layer("road_mask");
            auto water_mask = hf.layer("water_mask");
            auto snow_mask = hf.layer("snow_mask");
            const auto stats = hf.compute_stats("height");
            const float inv_span = 1.0f / std::max(1e-3f, stats.max_value - stats.min_value);
            auto tmesh = io::heightfield_to_polymesh(hf, *hcol, std::max(1u, terrain_stride));
            const uint32_t base = static_cast<uint32_t>(verts.size());
            const auto& pos = *tmesh->positions;
            const auto& nrm = *tmesh->normals;
            verts.reserve(verts.size() + pos.size());
            for (std::size_t i = 0; i < pos.size(); ++i) {
                const float norm_h = std::clamp((pos[i].y - stats.min_value) * inv_span, 0.0f, 1.0f);
                float rm = 0.0f, wm = 0.0f, sm = 0.0f;
                if (road_mask || water_mask || snow_mask) {
                    const uint32_t gx = static_cast<uint32_t>(std::clamp(pos[i].x / hf.world_size_x, 0.0f, 1.0f) * static_cast<float>(hf.width - 1u));
                    const uint32_t gy = static_cast<uint32_t>(std::clamp(pos[i].z / hf.world_size_z, 0.0f, 1.0f) * static_cast<float>(hf.height - 1u));
                    const std::size_t gidx = static_cast<std::size_t>(gy) * hf.width + gx;
                    if (road_mask) rm = (*road_mask)[gidx];
                    if (water_mask) wm = (*water_mask)[gidx];
                    if (snow_mask) sm = (*snow_mask)[gidx];
                }
                const Vec3f c = terrain_color(norm_h, stats.max_value, nrm[i].y, rm, wm, sm);
                verts.push_back({pos[i].x, pos[i].y, pos[i].z, nrm[i].x, nrm[i].y, nrm[i].z, c.x, c.y, c.z});
                out_bounds.expand(pos[i]);
            }
            for (uint32_t id : *tmesh->indices) inds.push_back(base + id);
        }
    }

    // 2. City Buildings (exterior facades + contrasting roofs + foundations colored by zone)
    if (geo.city && !geo.city->empty()) {
        for (const auto& b : geo.city->buildings) {
            Vec3f wall_col{0.82f, 0.62f, 0.48f};   // Warm residential stucco/terracotta
            Vec3f roof_col{0.46f, 0.22f, 0.17f};   // Terracotta tile roof
            if (b.zone == BuildingZone::Downtown) {
                wall_col = {0.42f, 0.56f, 0.74f};  // Blue-steel glass tower
                roof_col = {0.20f, 0.24f, 0.30f};
            } else if (b.zone == BuildingZone::Commercial) {
                wall_col = {0.84f, 0.74f, 0.52f};  // Warm limestone commercial
                roof_col = {0.26f, 0.28f, 0.32f};
            }

            const float h = static_cast<float>(b.floors) * b.floor_height_m;
            append_box_colored(verts, inds,
                               {b.center.x, b.center.y + h * 0.5f - 1.0f, b.center.z},
                               b.yaw_rad, b.width_m, h + 2.0f, b.depth_m, wall_col);
            append_box_colored(verts, inds,
                               {b.center.x, b.center.y + h + 0.45f, b.center.z},
                               b.yaw_rad, b.width_m + 0.7f, 0.9f, b.depth_m + 0.7f, roof_col);
            out_bounds.expand({b.center.x, b.center.y + h, b.center.z});
        }
    }

    // 3. GPU-Driven Indirect Instanced Foliage & Shrubs (zero per-instance CPU vertex duplication!)
    if (geo.instances && !geo.instances->empty()) {
        const auto& inst = *geo.instances;
        gpu_instances.reserve(inst.count());
        for (std::size_t i = 0; i < inst.count(); ++i) {
            const uint32_t pid = inst.prototype_ids[i];
            if (pid > 2u) continue; // Canopy trees (0, 1) + understory shrubs (2)
            float s = inst.scales[i];
            Vec3f col{0.12f, 0.34f, 0.15f};
            if (pid == 1u) col = {0.20f, 0.44f, 0.14f};
            else if (pid == 2u) { col = {0.24f, 0.38f, 0.14f}; s *= 0.34f; }
            const float yaw = (i < inst.yaw_radians.size()) ? inst.yaw_radians[i] : 0.0f;
            const Vec3f& p = inst.positions[i];
            gpu_instances.push_back({p.x, p.y, p.z, s, col.x, col.y, col.z, yaw});
            out_bounds.expand({p.x, p.y + 10.0f * s, p.z});
        }
    } else if (geo.points && geo.points->positions && !geo.points->positions->empty()) {
        const auto& pts = *geo.points->positions;
        gpu_instances.reserve(pts.size());
        for (std::size_t i = 0; i < pts.size(); ++i) {
            const float s = (geo.points->pscale && i < geo.points->pscale->size()) ? (*geo.points->pscale)[i] : 1.0f;
            const Vec3f& p = pts[i];
            gpu_instances.push_back({p.x, p.y, p.z, std::clamp(s, 0.3f, 2.5f), 0.15f, 0.38f, 0.16f, static_cast<float>(i % 64) * 0.1f});
            out_bounds.expand(p);
        }
    }

    // 4. Standalone PolyMesh (SDF cave arches, Destruction ruins, Road mesh, MeshShade GLB!)
    if (geo.mesh && geo.mesh->vertex_count() > 0 && geo.mesh->indices && !geo.mesh->indices->empty()) {
        const uint32_t base = static_cast<uint32_t>(verts.size());
        const auto& pos = *geo.mesh->positions;
        const bool has_nrm = geo.mesh->normals && geo.mesh->normals->size() == pos.size();
        const bool is_ruins = geo.mesh->material_name.find("Ruins") != std::string::npos;
        const bool is_sdf = geo.mesh->material_name.find("Sdf") != std::string::npos;
        const Vec3f col = is_ruins ? Vec3f{0.62f, 0.58f, 0.52f}
                                   : (is_sdf ? Vec3f{0.62f, 0.47f, 0.36f} : Vec3f{0.68f, 0.70f, 0.74f});
        for (std::size_t i = 0; i < pos.size(); ++i) {
            const Vec3f n = has_nrm ? (*geo.mesh->normals)[i] : Vec3f{0.0f, 1.0f, 0.0f};
            verts.push_back({pos[i].x, pos[i].y, pos[i].z, n.x, n.y, n.z, col.x, col.y, col.z});
            out_bounds.expand(pos[i]);
        }
        for (uint32_t id : *geo.mesh->indices) inds.push_back(base + id);
    }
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
    distance = std::max(15.0f, diag * 0.70f);
    near_plane = std::max(0.2f, distance * 0.005f);
    far_plane = std::max(1000.0f, distance * 8.0f);
}

Render3DStats Vulkan3DRenderer::render_scene_rgba8(const GeometryContainer& geo,
                                                   const graph::EvalContext& ctx,
                                                   const Render3DOptions& opts,
                                                   std::vector<uint8_t>& out_rgba8) {
    Render3DStats stats;
    stats.width = opts.width;
    stats.height = opts.height;

    if (!ctx.gpu || !ctx.gpu->is_ready()) {
        stats.error = "Vulkan3DRenderer requires an active VulkanContext";
        return stats;
    }

    std::vector<Vertex3D> verts;
    std::vector<uint32_t> inds;
    std::vector<InstanceData> gpu_instances;
    Bounds3f bounds;
    build_scene_geometry(geo, ctx, opts.terrain_stride, verts, inds, gpu_instances, bounds);
    if ((verts.empty() || inds.empty()) && gpu_instances.empty()) {
        stats.error = "Scene contains no 3D renderable geometry";
        return stats;
    }

    std::vector<Vertex3D> inst_verts;
    std::vector<uint32_t> inst_inds;
    build_tree_prototype_mesh(inst_verts, inst_inds);
    const bool has_static = !verts.empty() && !inds.empty();
    const bool has_instances = !gpu_instances.empty();

    Camera3D cam = opts.camera;
    if (opts.auto_frame) {
        cam.frame_bounds(bounds);
    }
    stats.used_camera = cam;
    stats.instances_submitted = gpu_instances.size();
    stats.used_shadows = opts.enable_shadows && (opts.mode == 0);
    stats.used_indirect_instancing = has_instances;

    // Load compiled Slang SPIR-V shaders (static + instanced + shadows + compute cull)
    const auto shader_dir = std::filesystem::path(gpu::SlangCompiler::default_shader_dir());
    std::vector<uint32_t> vs_spv, vs_inst_spv, fs_spv, sh_vs_spv, sh_inst_vs_spv, cull_cs_spv;
    if (!gpu::SlangCompiler::load_spirv_file((shader_dir / "viewport_3d.vert.spv").string(), vs_spv, &stats.error) ||
        !gpu::SlangCompiler::load_spirv_file((shader_dir / "viewport_3d_instanced.vert.spv").string(), vs_inst_spv, &stats.error) ||
        !gpu::SlangCompiler::load_spirv_file((shader_dir / "viewport_3d.frag.spv").string(), fs_spv, &stats.error) ||
        !gpu::SlangCompiler::load_spirv_file((shader_dir / "shadow_depth.vert.spv").string(), sh_vs_spv, &stats.error) ||
        !gpu::SlangCompiler::load_spirv_file((shader_dir / "shadow_depth_instanced.vert.spv").string(), sh_inst_vs_spv, &stats.error) ||
        !gpu::SlangCompiler::load_spirv_file((shader_dir / "instance_cull.comp.spv").string(), cull_cs_spv, &stats.error)) {
        return stats;
    }

    VkDevice dev = ctx.gpu->device();
    VmaAllocator alloc = ctx.gpu->allocator();
    const uint32_t W = opts.width;
    const uint32_t H = opts.height;
    const uint32_t S = std::clamp(opts.shadow_map_size, 512u, 4096u);

    VkRenderPass main_rp = VK_NULL_HANDLE, shadow_rp = VK_NULL_HANDLE;
    VkImage color_img = VK_NULL_HANDLE, depth_img = VK_NULL_HANDLE, shadow_img = VK_NULL_HANDLE;
    VmaAllocation color_alloc = nullptr, depth_alloc = nullptr, shadow_alloc = nullptr;
    VkImageView color_view = VK_NULL_HANDLE, depth_view = VK_NULL_HANDLE, shadow_view = VK_NULL_HANDLE;
    VkSampler shadow_sampler = VK_NULL_HANDLE;
    VkFramebuffer main_fb = VK_NULL_HANDLE, shadow_fb = VK_NULL_HANDLE;

    VkShaderModule vs_mod = VK_NULL_HANDLE, vs_inst_mod = VK_NULL_HANDLE, fs_mod = VK_NULL_HANDLE;
    VkShaderModule sh_vs_mod = VK_NULL_HANDLE, sh_inst_vs_mod = VK_NULL_HANDLE, cull_cs_mod = VK_NULL_HANDLE;

    VkDescriptorSetLayout scene_dsl = VK_NULL_HANDLE, cull_dsl = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet scene_ds = VK_NULL_HANDLE, cull_ds = VK_NULL_HANDLE;

    VkPipelineLayout scene_pl = VK_NULL_HANDLE, cull_pl = VK_NULL_HANDLE;
    VkPipeline main_pipe = VK_NULL_HANDLE, main_inst_pipe = VK_NULL_HANDLE;
    VkPipeline shadow_pipe = VK_NULL_HANDLE, shadow_inst_pipe = VK_NULL_HANDLE;
    VkPipeline cull_pipe = VK_NULL_HANDLE;

    struct BufRes { VkBuffer buf = VK_NULL_HANDLE; VmaAllocation al = nullptr; void* mapped = nullptr; };
    BufRes vb_static, ib_static, vb_inst_mesh, ib_inst_mesh;
    BufRes ssbo_in_inst, ssbo_vis_inst, ssbo_indirect, ubo_scene, ubo_cull, rb_color;

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    auto destroy_buf = [&](BufRes& b) {
        if (b.buf) vmaDestroyBuffer(alloc, b.buf, b.al);
        b = {};
    };

    auto cleanup = [&]() {
        if (fence) vkDestroyFence(dev, fence, nullptr);
        if (pool) vkDestroyCommandPool(dev, pool, nullptr);
        destroy_buf(rb_color); destroy_buf(ubo_cull); destroy_buf(ubo_scene);
        destroy_buf(ssbo_indirect); destroy_buf(ssbo_vis_inst); destroy_buf(ssbo_in_inst);
        destroy_buf(ib_inst_mesh); destroy_buf(vb_inst_mesh);
        destroy_buf(ib_static); destroy_buf(vb_static);
        if (cull_pipe) vkDestroyPipeline(dev, cull_pipe, nullptr);
        if (shadow_inst_pipe) vkDestroyPipeline(dev, shadow_inst_pipe, nullptr);
        if (shadow_pipe) vkDestroyPipeline(dev, shadow_pipe, nullptr);
        if (main_inst_pipe) vkDestroyPipeline(dev, main_inst_pipe, nullptr);
        if (main_pipe) vkDestroyPipeline(dev, main_pipe, nullptr);
        if (cull_pl) vkDestroyPipelineLayout(dev, cull_pl, nullptr);
        if (scene_pl) vkDestroyPipelineLayout(dev, scene_pl, nullptr);
        if (desc_pool) vkDestroyDescriptorPool(dev, desc_pool, nullptr);
        if (cull_dsl) vkDestroyDescriptorSetLayout(dev, cull_dsl, nullptr);
        if (scene_dsl) vkDestroyDescriptorSetLayout(dev, scene_dsl, nullptr);
        if (cull_cs_mod) vkDestroyShaderModule(dev, cull_cs_mod, nullptr);
        if (sh_inst_vs_mod) vkDestroyShaderModule(dev, sh_inst_vs_mod, nullptr);
        if (sh_vs_mod) vkDestroyShaderModule(dev, sh_vs_mod, nullptr);
        if (fs_mod) vkDestroyShaderModule(dev, fs_mod, nullptr);
        if (vs_inst_mod) vkDestroyShaderModule(dev, vs_inst_mod, nullptr);
        if (vs_mod) vkDestroyShaderModule(dev, vs_mod, nullptr);
        if (shadow_fb) vkDestroyFramebuffer(dev, shadow_fb, nullptr);
        if (main_fb) vkDestroyFramebuffer(dev, main_fb, nullptr);
        if (shadow_sampler) vkDestroySampler(dev, shadow_sampler, nullptr);
        if (shadow_view) vkDestroyImageView(dev, shadow_view, nullptr);
        if (depth_view) vkDestroyImageView(dev, depth_view, nullptr);
        if (color_view) vkDestroyImageView(dev, color_view, nullptr);
        if (shadow_img) vmaDestroyImage(alloc, shadow_img, shadow_alloc);
        if (depth_img) vmaDestroyImage(alloc, depth_img, depth_alloc);
        if (color_img) vmaDestroyImage(alloc, color_img, color_alloc);
        if (shadow_rp) vkDestroyRenderPass(dev, shadow_rp, nullptr);
        if (main_rp) vkDestroyRenderPass(dev, main_rp, nullptr);
    };

    // 1. Render Passes (Shadow Depth Pass + Main Color/Depth Pass)
    {
        VkAttachmentDescription satt{};
        satt.format = VK_FORMAT_D32_SFLOAT;
        satt.samples = VK_SAMPLE_COUNT_1_BIT;
        satt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        satt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        satt.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        satt.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkAttachmentReference sref{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription ssub{};
        ssub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        ssub.pDepthStencilAttachment = &sref;
        VkRenderPassCreateInfo srpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 1, &satt, 1, &ssub, 0, nullptr};
        if (vkCreateRenderPass(dev, &srpci, nullptr, &shadow_rp) != VK_SUCCESS) {
            stats.error = "vkCreateRenderPass(shadow) failed"; cleanup(); return stats;
        }

        VkAttachmentDescription atts[2]{};
        atts[0] = {0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                   VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
        atts[1] = {0, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                   VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription msub{};
        msub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        msub.colorAttachmentCount = 1; msub.pColorAttachments = &cref; msub.pDepthStencilAttachment = &dref;
        VkRenderPassCreateInfo mrpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, atts, 1, &msub, 0, nullptr};
        if (vkCreateRenderPass(dev, &mrpci, nullptr, &main_rp) != VK_SUCCESS) {
            stats.error = "vkCreateRenderPass(main) failed"; cleanup(); return stats;
        }
    }

    // 2. Color, Depth & Shadow Map Images + Framebuffers
    auto make_img = [&](uint32_t iw, uint32_t ih, VkFormat fmt, VkImageUsageFlags usage, VkImage& img, VmaAllocation& al) -> bool {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D; ici.format = fmt; ici.extent = {iw, ih, 1};
        ici.mipLevels = 1; ici.arrayLayers = 1; ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL; ici.usage = usage;
        VmaAllocationCreateInfo aci{}; aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        return vmaCreateImage(alloc, &ici, &aci, &img, &al, nullptr) == VK_SUCCESS;
    };

    if (!make_img(W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, color_img, color_alloc) ||
        !make_img(W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, depth_img, depth_alloc) ||
        !make_img(S, S, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, shadow_img, shadow_alloc)) {
        stats.error = "Failed to allocate 3D render target / shadow images"; cleanup(); return stats;
    }

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.image = color_img; ivci.format = VK_FORMAT_R8G8B8A8_UNORM; ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCreateImageView(dev, &ivci, nullptr, &color_view);
    ivci.image = depth_img; ivci.format = VK_FORMAT_D32_SFLOAT; ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vkCreateImageView(dev, &ivci, nullptr, &depth_view);
    ivci.image = shadow_img; ivci.format = VK_FORMAT_D32_SFLOAT; ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vkCreateImageView(dev, &ivci, nullptr, &shadow_view);

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST; sci.minFilter = VK_FILTER_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    vkCreateSampler(dev, &sci, nullptr, &shadow_sampler);

    VkImageView mviews[2] = {color_view, depth_view};
    VkFramebufferCreateInfo mfbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, main_rp, 2, mviews, W, H, 1};
    vkCreateFramebuffer(dev, &mfbci, nullptr, &main_fb);
    VkFramebufferCreateInfo sfbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, shadow_rp, 1, &shadow_view, S, S, 1};
    vkCreateFramebuffer(dev, &sfbci, nullptr, &shadow_fb);

    // 3. Descriptor Set Layouts, Pool & Pipelines
    VkDescriptorSetLayoutBinding scene_binds[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo sdslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, scene_binds};
    vkCreateDescriptorSetLayout(dev, &sdslci, nullptr, &scene_dsl);

    VkDescriptorSetLayoutBinding cull_binds[4] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo cdslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, cull_binds};
    vkCreateDescriptorSetLayout(dev, &cdslci, nullptr, &cull_dsl);

    VkDescriptorPoolSize psizes[3] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 4, 3, psizes};
    vkCreateDescriptorPool(dev, &dpci, nullptr, &desc_pool);

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool, 1, &scene_dsl};
    vkAllocateDescriptorSets(dev, &dsai, &scene_ds);
    dsai.pSetLayouts = &cull_dsl;
    vkAllocateDescriptorSets(dev, &dsai, &cull_ds);

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &scene_dsl, 0, nullptr};
    vkCreatePipelineLayout(dev, &plci, nullptr, &scene_pl);
    plci.pSetLayouts = &cull_dsl;
    vkCreatePipelineLayout(dev, &plci, nullptr, &cull_pl);

    auto make_sm = [&](const std::vector<uint32_t>& code, VkShaderModule& mod) {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size() * 4, code.data()};
        vkCreateShaderModule(dev, &ci, nullptr, &mod);
    };
    make_sm(vs_spv, vs_mod);
    make_sm(vs_inst_spv, vs_inst_mod);
    make_sm(fs_spv, fs_mod);
    make_sm(sh_vs_spv, sh_vs_mod);
    make_sm(sh_inst_vs_spv, sh_inst_vs_mod);
    make_sm(cull_cs_spv, cull_cs_mod);

    // Compute culling pipeline
    {
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, cull_cs_mod, "computeMain", nullptr};
        cpci.layout = cull_pl;
        if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &cull_pipe) != VK_SUCCESS) {
            stats.error = "vkCreateComputePipelines(cull) failed"; cleanup(); return stats;
        }
    }

    // Graphics pipelines helper
    auto make_gfx_pipe = [&](VkShaderModule vm, const char* ventry, VkShaderModule fm, VkRenderPass rp,
                             uint32_t vp_w, uint32_t vp_h, bool depth_only, VkPipeline& out_p) -> bool {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, ventry, nullptr};
        uint32_t stage_cnt = 1;
        if (!depth_only) {
            stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "fragmentMain", nullptr};
            stage_cnt = 2;
        }
        VkVertexInputBindingDescription vbind{0, sizeof(Vertex3D), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vattrs[3] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12},
            {2, 0, VK_FORMAT_R32G32B32_SFLOAT, 24},
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &vbind, 3, vattrs};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkViewport vp{0.0f, 0.0f, static_cast<float>(vp_w), static_cast<float>(vp_h), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {vp_w, vp_h}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};

        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.depthBiasEnable = depth_only ? VK_TRUE : VK_FALSE;
        rs.depthBiasConstantFactor = depth_only ? 1.5f : 0.0f;
        rs.depthBiasSlopeFactor = depth_only ? 1.75f : 0.0f;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT, VK_FALSE, 0, nullptr, VK_FALSE, VK_FALSE};
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE; ds.depthCompareOp = VK_COMPARE_OP_LESS;

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, depth_only ? 0u : 1u, depth_only ? nullptr : &cba, {0, 0, 0, 0}};

        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = stage_cnt; gpci.pStages = stages;
        gpci.pVertexInputState = &vi; gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vps; gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms; gpci.pDepthStencilState = &ds;
        gpci.pColorBlendState = &cb; gpci.layout = scene_pl; gpci.renderPass = rp;
        return vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &out_p) == VK_SUCCESS;
    };

    if (!make_gfx_pipe(vs_mod, "vertexMain", fs_mod, main_rp, W, H, false, main_pipe) ||
        !make_gfx_pipe(vs_inst_mod, "vertexInstancedMain", fs_mod, main_rp, W, H, false, main_inst_pipe) ||
        !make_gfx_pipe(sh_vs_mod, "vertexMain", VK_NULL_HANDLE, shadow_rp, S, S, true, shadow_pipe) ||
        !make_gfx_pipe(sh_inst_vs_mod, "vertexInstancedMain", VK_NULL_HANDLE, shadow_rp, S, S, true, shadow_inst_pipe)) {
        stats.error = "vkCreateGraphicsPipelines failed"; cleanup(); return stats;
    }

    // 4. Allocate & Upload Buffers (Static mesh, Prototype mesh, Instance SSBOs, Indirect Cmd, Uniforms, Readback)
    auto make_buf = [&](std::size_t bytes, VkBufferUsageFlags usage, bool host_read, BufRes& out) -> bool {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = std::max<std::size_t>(bytes, 64u);
        bci.usage = usage;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO;
        aci.flags = (host_read ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT : VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT) |
                    VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo info{};
        if (vmaCreateBuffer(alloc, &bci, &aci, &out.buf, &out.al, &info) != VK_SUCCESS) return false;
        out.mapped = info.pMappedData;
        return true;
    };

    const std::size_t inst_cap = std::max<std::size_t>(1u, gpu_instances.size());
    const std::size_t rb_bytes = static_cast<std::size_t>(W) * H * 4u;

    if (!make_buf(verts.size() * sizeof(Vertex3D), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, false, vb_static) ||
        !make_buf(inds.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, false, ib_static) ||
        !make_buf(inst_verts.size() * sizeof(Vertex3D), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, false, vb_inst_mesh) ||
        !make_buf(inst_inds.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, false, ib_inst_mesh) ||
        !make_buf(inst_cap * sizeof(InstanceData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, ssbo_in_inst) ||
        !make_buf(inst_cap * sizeof(InstanceData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, ssbo_vis_inst) ||
        !make_buf(sizeof(VkDrawIndexedIndirectCommand), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, true, ssbo_indirect) ||
        !make_buf(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, false, ubo_scene) ||
        !make_buf(sizeof(CullUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, false, ubo_cull) ||
        !make_buf(rb_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, rb_color)) {
        stats.error = "Failed to allocate 3D Vulkan buffers"; cleanup(); return stats;
    }

    if (has_static) {
        std::memcpy(vb_static.mapped, verts.data(), verts.size() * sizeof(Vertex3D));
        std::memcpy(ib_static.mapped, inds.data(), inds.size() * sizeof(uint32_t));
    }
    std::memcpy(vb_inst_mesh.mapped, inst_verts.data(), inst_verts.size() * sizeof(Vertex3D));
    std::memcpy(ib_inst_mesh.mapped, inst_inds.data(), inst_inds.size() * sizeof(uint32_t));
    if (has_instances) {
        std::memcpy(ssbo_in_inst.mapped, gpu_instances.data(), gpu_instances.size() * sizeof(InstanceData));
    }

    VkDrawIndexedIndirectCommand init_cmd{};
    init_cmd.indexCount = static_cast<uint32_t>(inst_inds.size());
    init_cmd.instanceCount = 0; // Filled atomically on GPU by instance_cull.comp.spv!
    std::memcpy(ssbo_indirect.mapped, &init_cmd, sizeof(init_cmd));

    // Compute camera & sun shadow matrices
    const Vec3f eye = cam.eye_position();
    const Vec3f sun_dir = normalize({0.58f, 0.72f, 0.38f});
    const Mat4 view = look_at(eye, cam.target, {0.0f, 1.0f, 0.0f});
    const Mat4 proj = perspective_vulkan(cam.fov_deg, static_cast<float>(W) / static_cast<float>(H), cam.near_plane, cam.far_plane);
    const Mat4 view_proj = mat4_mul(proj, view);

    const Vec3f bcenter = bounds.valid ? (bounds.min_pt + bounds.max_pt) * 0.5f : cam.target;
    const Vec3f bext = bounds.valid ? (bounds.max_pt - bounds.min_pt) : Vec3f{200.0f, 100.0f, 200.0f};
    const float bradius = std::max(25.0f, std::sqrt(bext.x * bext.x + bext.y * bext.y + bext.z * bext.z) * 0.56f);
    const Vec3f light_eye = bcenter + sun_dir * (bradius * 2.2f);
    const Mat4 light_view = look_at(light_eye, bcenter, {0.0f, 1.0f, 0.0f});
    const Mat4 light_proj = ortho_vulkan(-bradius, bradius, -bradius, bradius, 1.0f, bradius * 4.8f);
    const Mat4 light_vp = mat4_mul(light_proj, light_view);

    SceneUniforms sc_u{};
    sc_u.view_proj = view_proj;
    sc_u.light_view_proj = light_vp;
    sc_u.sun_and_mode[0] = sun_dir.x; sc_u.sun_and_mode[1] = sun_dir.y; sc_u.sun_and_mode[2] = sun_dir.z;
    sc_u.sun_and_mode[3] = static_cast<float>(opts.mode);
    sc_u.cam_and_fog[0] = eye.x; sc_u.cam_and_fog[1] = eye.y; sc_u.cam_and_fog[2] = eye.z;
    sc_u.cam_and_fog[3] = std::max(120.0f, cam.distance * 2.8f);
    sc_u.shadow_params[0] = stats.used_shadows ? 1.0f : 0.0f;
    sc_u.shadow_params[1] = 0.0022f;
    sc_u.shadow_params[2] = 1.0f / static_cast<float>(S);
    sc_u.shadow_params[3] = 0.62f;
    std::memcpy(ubo_scene.mapped, &sc_u, sizeof(sc_u));

    CullUniforms cu{};
    extract_frustum_planes(view_proj, cu.planes);
    cu.cam_pos_and_max[0] = eye.x; cu.cam_pos_and_max[1] = eye.y; cu.cam_pos_and_max[2] = eye.z;
    cu.cam_pos_and_max[3] = std::max(500.0f, cam.far_plane * 0.9f);
    cu.total_instances = static_cast<uint32_t>(gpu_instances.size());
    cu.mesh_index_count = static_cast<uint32_t>(inst_inds.size());
    cu.bounding_radius = 12.0f;
    std::memcpy(ubo_cull.mapped, &cu, sizeof(cu));

    // Update Descriptor Sets
    VkDescriptorImageInfo dimg{shadow_sampler, shadow_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorBufferInfo db_vis{ssbo_vis_inst.buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo db_sc{ubo_scene.buf, 0, sizeof(SceneUniforms)};
    VkDescriptorBufferInfo db_in{ssbo_in_inst.buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo db_ind{ssbo_indirect.buf, 0, sizeof(VkDrawIndexedIndirectCommand)};
    VkDescriptorBufferInfo db_cu{ubo_cull.buf, 0, sizeof(CullUniforms)};

    VkWriteDescriptorSet writes[7]{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dimg, nullptr, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &db_vis, nullptr};
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &db_sc, nullptr};
    writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, cull_ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &db_in, nullptr};
    writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, cull_ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &db_vis, nullptr};
    writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, cull_ds, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &db_ind, nullptr};
    writes[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, cull_ds, 3, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &db_cu, nullptr};
    vkUpdateDescriptorSets(dev, 7, writes, 0, nullptr);

    // 5. Record GPU Compute Cull -> Shadow Pass -> Main Lit+PCF+Indirect Pass -> Readback
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, ctx.gpu->graphics_queue_family()};
    vkCreateCommandPool(dev, &cpci, nullptr, &pool);
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    vkAllocateCommandBuffers(dev, &cbai, &cmd);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(dev, &fci, nullptr, &fence);

    const auto t0 = std::chrono::steady_clock::now();
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    vkBeginCommandBuffer(cmd, &bi);

    // Pass A: GPU Compute Frustum Culling -> populates ssbo_vis_inst & ssbo_indirect
    if (has_instances) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull_pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull_pl, 0, 1, &cull_ds, 0, nullptr);
        const uint32_t groups = (static_cast<uint32_t>(gpu_instances.size()) + 63u) / 64u;
        vkCmdDispatch(cmd, groups, 1, 1);

        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT,
                           VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    // Pass B: Directional Sun Shadow Map (2048x2048 D32_SFLOAT)
    {
        VkClearValue sclear{};
        sclear.depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo srpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, shadow_rp, shadow_fb, {{0, 0}, {S, S}}, 1, &sclear};
        vkCmdBeginRenderPass(cmd, &srpbi, VK_SUBPASS_CONTENTS_INLINE);
        if (stats.used_shadows) {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_ds, 0, nullptr);
            VkDeviceSize off = 0;
            if (has_static) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipe);
                vkCmdBindVertexBuffers(cmd, 0, 1, &vb_static.buf, &off);
                vkCmdBindIndexBuffer(cmd, ib_static.buf, 0, VK_INDEX_TYPE_UINT32);
                vkCmdDrawIndexed(cmd, static_cast<uint32_t>(inds.size()), 1, 0, 0, 0);
            }
            if (has_instances) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_inst_pipe);
                vkCmdBindVertexBuffers(cmd, 0, 1, &vb_inst_mesh.buf, &off);
                vkCmdBindIndexBuffer(cmd, ib_inst_mesh.buf, 0, VK_INDEX_TYPE_UINT32);
                vkCmdDrawIndexedIndirect(cmd, ssbo_indirect.buf, 0, 1, sizeof(VkDrawIndexedIndirectCommand));
            }
        }
        vkCmdEndRenderPass(cmd);

        VkMemoryBarrier smb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 1, &smb, 0, nullptr, 0, nullptr);
    }

    // Pass C: Main 3D Perspective Render Pass (PCF Shadows + GPU-Driven Indirect Instancing!)
    {
        VkClearValue clears[2]{};
        clears[0].color = {{0.54f, 0.70f, 0.89f, 1.0f}};
        clears[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo mrpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, nullptr, main_rp, main_fb, {{0, 0}, {W, H}}, 2, clears};
        vkCmdBeginRenderPass(cmd, &mrpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene_pl, 0, 1, &scene_ds, 0, nullptr);
        VkDeviceSize off = 0;
        if (has_static) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, main_pipe);
            vkCmdBindVertexBuffers(cmd, 0, 1, &vb_static.buf, &off);
            vkCmdBindIndexBuffer(cmd, ib_static.buf, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, static_cast<uint32_t>(inds.size()), 1, 0, 0, 0);
        }
        if (has_instances) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, main_inst_pipe);
            vkCmdBindVertexBuffers(cmd, 0, 1, &vb_inst_mesh.buf, &off);
            vkCmdBindIndexBuffer(cmd, ib_inst_mesh.buf, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexedIndirect(cmd, ssbo_indirect.buf, 0, 1, sizeof(VkDrawIndexedIndirectCommand));
        }
        vkCmdEndRenderPass(cmd);
    }

    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {W, H, 1};
    vkCmdCopyImageToBuffer(cmd, color_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_color.buf, 1, &copy);

    vkEndCommandBuffer(cmd);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
    vkQueueSubmit(ctx.gpu->graphics_queue(), 1, &si, fence);
    vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    const auto t1 = std::chrono::steady_clock::now();

    // Read GPU-written visible instance count from ssbo_indirect!
    VkDrawIndexedIndirectCommand final_cmd{};
    vmaInvalidateAllocation(alloc, ssbo_indirect.al, 0, sizeof(final_cmd));
    std::memcpy(&final_cmd, ssbo_indirect.mapped, sizeof(final_cmd));
    stats.instances_visible = final_cmd.instanceCount;
    stats.vertices = verts.size() + static_cast<std::size_t>(final_cmd.instanceCount) * inst_verts.size();
    stats.triangles = (inds.size() / 3) + static_cast<std::size_t>(final_cmd.instanceCount) * (inst_inds.size() / 3);

    vmaInvalidateAllocation(alloc, rb_color.al, 0, rb_bytes);
    out_rgba8.resize(rb_bytes);
    std::memcpy(out_rgba8.data(), rb_color.mapped, rb_bytes);

    stats.gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.ok = true;
    cleanup();
    return stats;
}

} // namespace sx::viewport
